//! Chat Completions, Models and health on a made-up format and an engine that follows a script: the exact reply bytes, and every
//! refusal as its status and body before the engine runs.

use std::{
    num::NonZeroUsize,
    sync::mpsc,
    time::{Duration, Instant},
};

use axum::{
    Router,
    body::{self, Body},
    http::{Request, StatusCode},
};
use futures_util::StreamExt as _;
use rheon_chat::{
    Conversation, Format as _, Settings,
    made::{Made, Scripted, script},
};
use rheon_sample::{Chooser, Limit, Pick, Read, TokenEngine};
use rheon_serve::{Config, Stamps, Telemetry, router};
use serde_json::{Value, json};
use tower::ServiceExt as _;

/// When every reply is made, in Unix seconds.
const CREATED: u64 = 1_700_000_000;

/// The longest any request may take.
const WAIT: Duration = Duration::from_secs(10);

/// The most ids any test's reply may have, so a reply that never ends fails instead of growing.
const BOUND: u64 = 64;

fn config() -> Config {
    Config {
        stamps: Stamps::counted(CREATED),
        ..Config::new("made")
    }
}

/// A server whose model wants to write `text`, each request going on where the last left off.
fn serving(text: &str, config: Config) -> Router {
    let script = script(text);
    router(config, Made::new(), move || Ok(Scripted::new(script)))
}

async fn send(server: &Router, request: Request<Body>) -> (StatusCode, String) {
    let response = tokio::time::timeout(WAIT, server.clone().oneshot(request))
        .await
        .expect("a request that didn't end")
        .unwrap();
    let status = response.status();
    let bytes = body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    (status, String::from_utf8(bytes.to_vec()).unwrap())
}

async fn post(server: &Router, body: &Value) -> (StatusCode, String) {
    post_raw(server, body.to_string()).await
}

async fn post_raw(server: &Router, body: String) -> (StatusCode, String) {
    let request = Request::post("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(body))
        .unwrap();
    send(server, request).await
}

async fn get(server: &Router, path: &str) -> (StatusCode, String) {
    send(server, Request::get(path).body(Body::empty()).unwrap()).await
}

fn hi_message() -> Value {
    json!({"role": "user", "content": "hi"})
}

fn hi() -> Vec<Value> {
    vec![hi_message()]
}

/// A request for `messages`, bounded.
fn asking(messages: &[Value]) -> Value {
    json!({"model": "made", "messages": messages, "max_completion_tokens": BOUND})
}

/// The ids of `messages` and `tools` in the made-up format.
fn prompt_len(messages: &[Value], tools: &[Value]) -> usize {
    let conversation = Conversation::from_openai(messages, tools).unwrap();
    Made::new()
        .encode(&conversation, &Settings::default())
        .unwrap()
        .ids
        .len()
}

fn usage(prompt: usize, completion: usize, reasoning: usize) -> Value {
    json!({
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
        "prompt_tokens_details": {"cached_tokens": 0},
        "completion_tokens_details": {"reasoning_tokens": reasoning},
    })
}

fn tools() -> Vec<Value> {
    vec![
        json!({"type": "function", "function": {"name": "find", "parameters": {"type": "object"}}}),
    ]
}

#[tokio::test]
async fn a_whole_reply_is_the_published_object_byte_for_byte() {
    let server = serving("why</think>Hello.<end>", config());
    let (status, body) = post(&server, &asking(&hi())).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    // One id a byte: `why`, `</think>`, `Hello.`, `<end>`; reasoning's closing tag is reasoning's.
    let expected = json!({
        "id": "chatcmpl-0",
        "object": "chat.completion",
        "created": CREATED,
        "model": "made",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": "Hello.", "refusal": null, "reasoning_content": "why"},
            "logprobs": null,
            "finish_reason": "stop",
        }],
        "usage": usage(prompt_len(&hi(), &[]), 3 + 1 + 6 + 1, 4),
    });
    assert_eq!(body, expected.to_string());
}

#[tokio::test]
async fn a_call_then_an_end_token_is_a_tool_turn() {
    let server = serving("</think><call>find q=1</call><end>", config());
    let mut request = asking(&hi());
    request["tools"] = Value::Array(tools());
    let (status, body) = post(&server, &request).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let reply: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(
        reply["choices"][0]["message"],
        json!({
            "role": "assistant",
            "content": null,
            "refusal": null,
            "reasoning_content": null,
            "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "find", "arguments": "{\"q\": 1}"}}],
        })
    );
    assert_eq!(reply["choices"][0]["finish_reason"], "tool_calls");
}

#[tokio::test]
async fn a_call_the_limit_cuts_short_is_text_and_ends_as_length() {
    let server = serving("</think>see <call>find q=1</call><end>", config());
    let mut request = asking(&hi());
    request["tools"] = Value::Array(tools());
    // `</think>`, `see `, `<call>`, `find`: 1 + 4 + 1 + 4 ids.
    request["max_completion_tokens"] = json!(10);
    let (status, body) = post(&server, &request).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let reply: Value = serde_json::from_str(&body).unwrap();
    let choice = &reply["choices"][0];
    assert_eq!(choice["message"]["content"], "see <call>find");
    assert_eq!(choice["message"].get("tool_calls"), None);
    assert_eq!(choice["finish_reason"], "length");
}

#[tokio::test]
async fn several_choices_count_the_prompt_once_and_every_reply() {
    let server = serving("</think>a<end></think>bc<end>", config());
    let mut request = asking(&hi());
    request["n"] = json!(2);
    let (status, body) = post(&server, &request).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let reply: Value = serde_json::from_str(&body).unwrap();
    let contents: Vec<&Value> = (0..2)
        .map(|i| &reply["choices"][i]["message"]["content"])
        .collect();
    assert_eq!(contents, [&json!("a"), &json!("bc")]);
    assert_eq!(reply["choices"][1]["index"], 1);
    assert_eq!(reply["usage"], usage(prompt_len(&hi(), &[]), 3 + 4, 2));
}

#[tokio::test]
async fn unknown_and_ignored_fields_change_nothing() {
    let server = serving("</think>ok<end>", config());
    let mut request = asking(&hi());
    request["some_other_server_s_field"] = json!({"x": 1});
    request["user"] = json!("someone");
    request["metadata"] = json!({"k": "v"});
    request["stream"] = json!(false);
    request["logit_bias"] = json!({});
    request["max_tokens"] = json!(BOUND);
    let (status, body) = post(&server, &request).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let reply: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(reply["choices"][0]["message"]["content"], "ok");
}

/// A refused request: what changes in a valid one, then the status, `param` and `code` of the error.
struct Refusal {
    what: &'static str,
    change: fn(&mut Value),
    status: StatusCode,
    param: Option<&'static str>,
    code: Option<&'static str>,
}

const REFUSALS: &[Refusal] = &[
    Refusal {
        what: "unknown model",
        change: |r| r["model"] = json!("other"),
        status: StatusCode::NOT_FOUND,
        param: Some("model"),
        code: Some("model_not_found"),
    },
    Refusal {
        what: "no model",
        change: |r| r["model"] = Value::Null,
        status: StatusCode::BAD_REQUEST,
        param: Some("model"),
        code: None,
    },
    Refusal {
        what: "no messages",
        change: |r| r["messages"] = json!([]),
        status: StatusCode::BAD_REQUEST,
        param: Some("messages"),
        code: None,
    },
    Refusal {
        what: "an image part",
        change: |r| r["messages"] = json!([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}]),
        status: StatusCode::BAD_REQUEST,
        param: Some("messages[0].content[0].type"),
        code: Some("unsupported_value"),
    },
    Refusal {
        what: "a role",
        change: |r| r["messages"] = json!([{"role": "function", "content": "x", "name": "f"}]),
        status: StatusCode::BAD_REQUEST,
        param: Some("messages[0].role"),
        code: Some("unsupported_value"),
    },
    Refusal {
        what: "a tool result without its call's id",
        change: |r| r["messages"] = json!([{"role": "tool", "content": "x"}]),
        status: StatusCode::BAD_REQUEST,
        param: Some("messages[0].tool_call_id"),
        code: None,
    },
    Refusal {
        what: "a strict tool",
        change: |r| {
            r["tools"] =
                json!([{"type": "function", "function": {"name": "find", "strict": true}}]);
        },
        status: StatusCode::BAD_REQUEST,
        param: Some("tools[0].function.strict"),
        code: Some("unsupported_value"),
    },
    Refusal {
        what: "a custom tool",
        change: |r| r["tools"] = json!([{"type": "custom", "custom": {"name": "x"}}]),
        status: StatusCode::BAD_REQUEST,
        param: Some("tools[0].type"),
        code: Some("unsupported_value"),
    },
    Refusal {
        what: "a tool choice with no tools",
        change: |r| r["tool_choice"] = json!("auto"),
        status: StatusCode::BAD_REQUEST,
        param: Some("tool_choice"),
        code: None,
    },
    Refusal {
        what: "a named tool not offered",
        change: |r| {
            r["tools"] = Value::Array(tools());
            r["tool_choice"] = json!({"type": "function", "function": {"name": "other"}});
        },
        status: StatusCode::BAD_REQUEST,
        param: Some("tool_choice"),
        code: None,
    },
    Refusal {
        what: "an allowed tool not offered",
        change: |r| {
            r["tools"] = Value::Array(tools());
            r["tool_choice"] = json!({"type": "allowed_tools", "allowed_tools": {"mode": "auto", "tools": [
                {"type": "function", "function": {"name": "other"}}
            ]}});
        },
        status: StatusCode::BAD_REQUEST,
        param: Some("tool_choice"),
        code: None,
    },
    Refusal {
        what: "logit bias",
        change: |r| r["logit_bias"] = json!({"1": 5}),
        status: StatusCode::BAD_REQUEST,
        param: Some("logit_bias"),
        code: Some("unsupported_parameter"),
    },
    Refusal {
        what: "audio",
        change: |r| r["audio"] = json!({"voice": "x"}),
        status: StatusCode::BAD_REQUEST,
        param: Some("audio"),
        code: Some("unsupported_parameter"),
    },
    Refusal {
        what: "functions",
        change: |r| r["functions"] = json!([]),
        status: StatusCode::BAD_REQUEST,
        param: Some("functions"),
        code: Some("unsupported_parameter"),
    },
    Refusal {
        what: "stored",
        change: |r| r["store"] = json!(true),
        status: StatusCode::BAD_REQUEST,
        param: Some("store"),
        code: Some("unsupported_value"),
    },
    Refusal {
        what: "a JSON format",
        change: |r| r["response_format"] = json!({"type": "json_object"}),
        status: StatusCode::BAD_REQUEST,
        param: Some("response_format"),
        code: Some("unsupported_value"),
    },
    Refusal {
        what: "audio out",
        change: |r| r["modalities"] = json!(["text", "audio"]),
        status: StatusCode::BAD_REQUEST,
        param: Some("modalities"),
        code: Some("unsupported_value"),
    },
    Refusal {
        what: "five stops",
        change: |r| r["stop"] = json!(["a", "b", "c", "d", "e"]),
        status: StatusCode::BAD_REQUEST,
        param: Some("stop"),
        code: None,
    },
    Refusal {
        what: "no choices",
        change: |r| r["n"] = json!(0),
        status: StatusCode::BAD_REQUEST,
        param: Some("n"),
        code: None,
    },
    Refusal {
        what: "a hot temperature",
        change: |r| r["temperature"] = json!(2.5),
        status: StatusCode::BAD_REQUEST,
        param: Some("temperature"),
        code: None,
    },
    Refusal {
        what: "two limits",
        change: |r| r["max_tokens"] = json!(3),
        status: StatusCode::BAD_REQUEST,
        param: Some("max_tokens"),
        code: None,
    },
    Refusal {
        what: "top log probabilities alone",
        change: |r| r["top_logprobs"] = json!(2),
        status: StatusCode::BAD_REQUEST,
        param: Some("top_logprobs"),
        code: None,
    },
    Refusal {
        what: "stream options without a stream",
        change: |r| r["stream_options"] = json!({"include_usage": true}),
        status: StatusCode::BAD_REQUEST,
        param: Some("stream_options"),
        code: None,
    },
    Refusal {
        what: "stream options that aren't an object",
        change: |r| {
            r["stream"] = json!(true);
            r["stream_options"] = json!(true);
        },
        status: StatusCode::BAD_REQUEST,
        param: Some("stream_options"),
        code: None,
    },
    Refusal {
        what: "a usage flag that isn't a boolean",
        change: |r| {
            r["stream"] = json!(true);
            r["stream_options"] = json!({"include_usage": "yes"});
        },
        status: StatusCode::BAD_REQUEST,
        param: Some("stream_options.include_usage"),
        code: None,
    },
    Refusal {
        what: "more alternatives than the reference allows",
        change: |r| {
            r["logprobs"] = json!(true);
            r["top_logprobs"] = json!(21);
        },
        status: StatusCode::BAD_REQUEST,
        param: Some("top_logprobs"),
        code: None,
    },
    Refusal {
        what: "a null response format",
        change: |r| r["response_format"] = Value::Null,
        status: StatusCode::BAD_REQUEST,
        param: Some("response_format"),
        code: None,
    },
    Refusal {
        what: "no content parts",
        change: |r| r["messages"] = json!([{"role": "user", "content": []}]),
        status: StatusCode::BAD_REQUEST,
        param: Some("messages[0].content"),
        code: None,
    },
    Refusal {
        what: "reasoning that isn't text",
        change: |r| {
            r["messages"] = json!([hi_message(), {"role": "assistant", "content": "x", "reasoning_content": 1}, hi_message()]);
        },
        status: StatusCode::BAD_REQUEST,
        param: Some("messages[1].reasoning_content"),
        code: None,
    },
    Refusal {
        what: "moderation",
        change: |r| r["moderation"] = json!({"block": true}),
        status: StatusCode::BAD_REQUEST,
        param: Some("moderation"),
        code: Some("unsupported_parameter"),
    },
    Refusal {
        what: "a participant's name",
        change: |r| r["messages"] = json!([{"role": "user", "content": "hi", "name": "someone"}]),
        status: StatusCode::BAD_REQUEST,
        param: Some("messages[0].name"),
        code: Some("unsupported_parameter"),
    },
    Refusal {
        what: "an assistant's refusal",
        change: |r| {
            r["messages"] = json!([hi_message(), {"role": "assistant", "content": null, "refusal": "no"}, hi_message()]);
        },
        status: StatusCode::BAD_REQUEST,
        param: Some("messages[1].refusal"),
        code: Some("unsupported_parameter"),
    },
    Refusal {
        what: "an empty assistant turn",
        change: |r| {
            r["messages"] =
                json!([hi_message(), {"role": "assistant", "content": null}, hi_message()]);
        },
        status: StatusCode::BAD_REQUEST,
        param: Some("messages[1].content"),
        code: None,
    },
    Refusal {
        what: "calls that aren't a list",
        change: |r| {
            r["messages"] = json!([hi_message(), {"role": "assistant", "tool_calls": {"id": "c"}}, hi_message()]);
        },
        status: StatusCode::BAD_REQUEST,
        param: Some("messages[1].tool_calls"),
        code: None,
    },
    Refusal {
        what: "a call without an id",
        change: |r| {
            r["messages"] = json!([hi_message(), {"role": "assistant", "tool_calls": [
                {"type": "function", "function": {"name": "find", "arguments": "{}"}}
            ]}, hi_message()]);
        },
        status: StatusCode::BAD_REQUEST,
        param: Some("messages[1].tool_calls[0].id"),
        code: None,
    },
    Refusal {
        what: "a call's arguments as a mapping",
        change: |r| {
            r["messages"] = json!([hi_message(), {"role": "assistant", "tool_calls": [
                {"id": "c", "type": "function", "function": {"name": "find", "arguments": {}}}
            ]}, hi_message()]);
        },
        status: StatusCode::BAD_REQUEST,
        param: Some("messages[1].tool_calls[0].function.arguments"),
        code: None,
    },
    Refusal {
        what: "parallel calls as null",
        change: |r| r["parallel_tool_calls"] = Value::Null,
        status: StatusCode::BAD_REQUEST,
        param: Some("parallel_tool_calls"),
        code: None,
    },
    Refusal {
        what: "strict as text",
        change: |r| {
            r["tools"] =
                json!([{"type": "function", "function": {"name": "find", "strict": "no"}}]);
        },
        status: StatusCode::BAD_REQUEST,
        param: Some("tools[0].function.strict"),
        code: None,
    },
    Refusal {
        what: "a seed beyond 64 signed bits",
        change: |r| r["seed"] = json!(9_223_372_036_854_775_808_u64),
        status: StatusCode::BAD_REQUEST,
        param: Some("seed"),
        code: None,
    },
    Refusal {
        what: "no stops",
        change: |r| r["stop"] = json!([]),
        status: StatusCode::BAD_REQUEST,
        param: Some("stop"),
        code: None,
    },
    Refusal {
        what: "a call required from an empty set",
        change: |r| {
            r["tools"] = Value::Array(tools());
            r["tool_choice"] = json!({"type": "allowed_tools", "allowed_tools": {"mode": "required", "tools": []}});
        },
        status: StatusCode::BAD_REQUEST,
        param: Some("tool_choice.allowed_tools.tools"),
        code: None,
    },
];

#[tokio::test]
async fn refusals_name_their_field_before_the_engine_runs() {
    // An engine that never starts: a request that reached it would hang, so each refusal is made before.
    let (_never, wait) = mpsc::channel::<()>();
    let server = router(config(), Made::new(), move || {
        let _ = wait.recv();
        Err::<Scripted, _>("never".to_owned())
    });
    for &Refusal {
        what,
        change,
        status,
        param,
        code,
    } in REFUSALS
    {
        let mut request = asking(&hi());
        change(&mut request);
        let (got, body) = post(&server, &request).await;
        assert_eq!(got, status, "{what}: {body}");
        let error: Value = serde_json::from_str(&body).unwrap();
        let error = &error["error"];
        assert_eq!(
            (error["param"].as_str(), error["code"].as_str()),
            (param, code),
            "{what}: {body}"
        );
        assert!(
            error["message"].is_string() && error["type"].is_string(),
            "{what}: {body}"
        );
    }
    let (got, body) = post_raw(&server, "{not json".to_owned()).await;
    assert_eq!(got, StatusCode::BAD_REQUEST, "{body}");
    assert_eq!(
        serde_json::from_str::<Value>(&body).unwrap()["error"]["type"],
        "invalid_request_error"
    );
}

#[tokio::test]
async fn a_prompt_longer_than_the_context_is_refused() {
    let server = serving(
        "</think>ok<end>",
        Config {
            context: Some(prompt_len(&hi(), &[]) - 1),
            ..config()
        },
    );
    let (status, body) = post(&server, &asking(&hi())).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    let error: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(error["error"]["code"], "context_length_exceeded");
}

#[tokio::test]
async fn a_body_over_the_limit_is_refused_with_the_error_body() {
    let server = serving(
        "</think>ok<end>",
        Config {
            body_limit: Some(16),
            ..config()
        },
    );
    let (status, body) = post(&server, &asking(&hi())).await;
    assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE, "{body}");
    assert!(serde_json::from_str::<Value>(&body).unwrap()["error"]["message"].is_string());
}

/// Waits until the health body satisfies `ready`.
async fn health_until(server: &Router, ready: impl Fn(&Value) -> bool) -> Value {
    let deadline = Instant::now() + WAIT;
    loop {
        let (_, body) = get(server, "/health").await;
        let body: Value = serde_json::from_str(&body).unwrap();
        if ready(&body) {
            return body;
        }
        assert!(
            Instant::now() < deadline,
            "health never became ready: {body}"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

/// A server configured by `config` whose engine waits for word to start (`true`) or fail to (`false`), and whose model wants to
/// write `text`.
fn held(text: &str, config: Config) -> (Router, mpsc::Sender<bool>) {
    let (start, wait) = mpsc::channel::<bool>();
    let text = script(text);
    let server = router(config, Made::new(), move || {
        if wait.recv().unwrap() {
            Ok(Scripted::new(text))
        } else {
            Err("told to fail".to_owned())
        }
    });
    (server, start)
}

/// A config that bounds the queue at `bound`.
fn bounded(bound: usize) -> Config {
    Config {
        queue: NonZeroUsize::new(bound),
        ..config()
    }
}

/// A config whose telemetry lines come to the receiver.
fn traced() -> (Config, mpsc::Receiver<Value>) {
    let (lines, receiver) = mpsc::channel();
    let config = Config {
        telemetry: Telemetry::To(lines),
        ..config()
    };
    (config, receiver)
}

#[tokio::test]
async fn a_full_queue_answers_503_and_the_waiting_request_is_served() {
    let (server, start) = held("</think>ok<end>", bounded(1));
    // The first waits in the queue while the engine starts; the second finds it full.
    let first = tokio::spawn({
        let server = server.clone();
        async move { post(&server, &asking(&hi())).await }
    });
    let health = health_until(&server, |body| body["waiting"] == 1).await;
    assert_eq!(health["status"], "starting");
    let (status, body) = post(&server, &asking(&hi())).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{body}");
    assert_eq!(
        serde_json::from_str::<Value>(&body).unwrap()["error"]["type"],
        "server_error"
    );
    start.send(true).unwrap();
    let (status, body) = first.await.unwrap();
    assert_eq!(status, StatusCode::OK, "{body}");
    health_until(&server, |body| {
        body["waiting"] == 0 && body["status"] == "ready"
    })
    .await;
}

#[tokio::test]
async fn a_request_whose_client_left_while_queued_is_skipped() {
    let (config, lines) = traced();
    let (server, start) = held("</think>a<end></think>b<end>", config);
    // Sampled, with a negative seed, which its telemetry gives back as sent.
    let mut sampled = asking(&hi());
    sampled["temperature"] = json!(1.0);
    sampled["seed"] = json!(-1);
    let left = tokio::spawn({
        let server = server.clone();
        async move { post(&server, &sampled).await }
    });
    health_until(&server, |body| body["waiting"] == 1).await;
    left.abort();
    let _ = left.await;
    // Its telemetry says so, once.
    let line = lines.recv_timeout(WAIT).unwrap();
    assert_eq!(
        (&line["endpoint"], &line["status"]),
        (&json!("chat.completions"), &json!("cancelled"))
    );
    assert!(
        line["id"].is_string() && line["encoded_s"].is_number(),
        "{line}"
    );
    assert_eq!(line["seed"], -1, "{line}");
    start.send(true).unwrap();
    // The engine skipped the first, so the next gets the script's first reply.
    let (status, body) = post(&server, &asking(&hi())).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(
        serde_json::from_str::<Value>(&body).unwrap()["choices"][0]["message"]["content"],
        "a"
    );
    let line = lines.recv_timeout(WAIT).unwrap();
    assert_eq!(line["status"], 200, "{line}");
    assert!(lines.try_recv().is_err(), "a second line for one request");
}

#[tokio::test]
async fn a_waiter_whose_engine_fails_to_start_gets_500_and_leaves_the_count() {
    let (server, start) = held("</think>ok<end>", bounded(2));
    let waiter = tokio::spawn({
        let server = server.clone();
        async move { post(&server, &asking(&hi())).await }
    });
    health_until(&server, |body| body["waiting"] == 1).await;
    start.send(false).unwrap();
    let (status, body) = waiter.await.unwrap();
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR, "{body}");
    health_until(&server, |body| {
        body["status"] == "stopped" && body["waiting"] == 0
    })
    .await;
}

#[tokio::test]
async fn a_refusal_writes_its_telemetry_line() {
    let (config, lines) = traced();
    let server = serving("</think>ok<end>", config);
    let mut request = asking(&hi());
    request["store"] = json!(true);
    request["an_extension"] = json!(1);
    let (status, _) = post(&server, &request).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let line = lines.recv_timeout(WAIT).unwrap();
    assert_eq!(line["status"], 400);
    assert_eq!(
        line["error"],
        json!({"param": "store", "code": "unsupported_value"})
    );
    assert_eq!(line["unknown"], json!(["an_extension"]));
}

#[tokio::test]
async fn an_empty_reply_is_empty_text_and_goes_back_as_history() {
    let server = serving("<end></think>again<end>", config());
    let (status, body) = post(&server, &asking(&hi())).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let reply: Value = serde_json::from_str(&body).unwrap();
    let message = reply["choices"][0]["message"].clone();
    assert_eq!(message["content"], "");
    let (status, body) = post(&server, &asking(&[hi_message(), message, hi_message()])).await;
    assert_eq!(status, StatusCode::OK, "{body}");
}

/// An engine that panics when it reads.
struct Panics;

impl TokenEngine for Panics {
    fn read(&mut self, _: &[u32], _: &Chooser, _: &Limit) -> rheon_core::Result<Read> {
        panic!("an engine that fails mid-request");
    }

    fn decode(&mut self, _: &Chooser, _: &Limit) -> rheon_core::Result<Pick> {
        panic!("an engine that fails mid-request");
    }

    fn ends(&self) -> &[u32] {
        &[]
    }
}

#[tokio::test]
async fn an_engine_that_panics_answers_500_and_every_later_request_too() {
    let server = router(config(), Made::new(), || Ok(Panics));
    let (status, body) = post(&server, &asking(&hi())).await;
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR, "{body}");
    health_until(&server, |body| {
        body["status"] == "stopped" && body["waiting"] == 0
    })
    .await;
    // Requests after it, at once, are each answered, none left waiting.
    let later: Vec<_> = (0..4)
        .map(|_| {
            let server = server.clone();
            tokio::spawn(async move { post(&server, &asking(&hi())).await })
        })
        .collect();
    for request in later {
        let (status, body) = request.await.unwrap();
        assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR, "{body}");
    }
}

#[tokio::test]
async fn an_engine_that_fails_to_start_is_unhealthy_and_answers_500() {
    let server = router(config(), Made::new(), || {
        Err::<Scripted, _>("no model".to_owned())
    });
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        let (status, body) = get(&server, "/health").await;
        if body.contains("stopped") {
            assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
            break;
        }
        assert!(Instant::now() < deadline, "{body}");
        tokio::task::yield_now().await;
    }
    let (status, body) = post(&server, &asking(&hi())).await;
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR, "{body}");
}

#[tokio::test]
async fn models_lists_the_served_model_and_health_turns_ready() {
    let server = serving(
        "</think>ok<end>",
        Config {
            aliases: vec!["alias".to_owned()],
            ..config()
        },
    );
    let (status, body) = get(&server, "/v1/models").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        body,
        json!({"object": "list", "data": [{"id": "made", "object": "model", "created": CREATED, "owned_by": "rheon"}]})
            .to_string()
    );
    let deadline = Instant::now() + Duration::from_secs(10);
    while get(&server, "/health").await.0 != StatusCode::OK {
        assert!(Instant::now() < deadline, "never ready");
        tokio::task::yield_now().await;
    }
    // An alias names the model; the reply gives its id.
    let mut request = asking(&hi());
    request["model"] = json!("alias");
    let (status, body) = post(&server, &request).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(
        serde_json::from_str::<Value>(&body).unwrap()["model"],
        "made"
    );
}

// ---- Streaming, log probabilities, back-pressure and cancellation ------------------------------------------------------------

/// The data of each event of a streamed reply, comment lines skipped.
fn events_of(body: &str) -> Vec<String> {
    body.split("\n\n")
        .filter_map(|event| {
            let data: Vec<&str> = event
                .lines()
                .filter_map(|line| line.strip_prefix("data: "))
                .collect();
            (!data.is_empty()).then(|| data.join("\n"))
        })
        .collect()
}

/// `request`, streamed, ending with usage.
fn streamed(request: &Value) -> Value {
    let mut request = request.clone();
    request["stream"] = json!(true);
    request["stream_options"] = json!({"include_usage": true});
    request
}

/// A streamed reply's chunks joined per choice into the whole reply's choices, and its usage.
fn assembled(events: &[String]) -> (Vec<Value>, Value) {
    assert_eq!(
        events.last().map(String::as_str),
        Some("[DONE]"),
        "{events:?}"
    );
    let mut choices: Vec<Value> = Vec::new();
    let mut usage = Value::Null;
    for data in &events[..events.len() - 1] {
        let chunk: Value = serde_json::from_str(data).unwrap();
        let Some(choice) = chunk["choices"]
            .as_array()
            .and_then(|choices| choices.first())
        else {
            usage = chunk["usage"].clone();
            continue;
        };
        let index = usize::try_from(choice["index"].as_u64().unwrap()).unwrap();
        if choices.len() <= index {
            choices.push(json!({
                "index": index,
                "message": {"role": "assistant", "content": null, "refusal": null, "reasoning_content": null},
                "logprobs": null,
                "finish_reason": null,
            }));
        }
        let whole = &mut choices[index];
        let delta = &choice["delta"];
        for key in ["content", "reasoning_content"] {
            if let Some(more) = delta[key].as_str() {
                let text = whole["message"][key]
                    .as_str()
                    .unwrap_or_default()
                    .to_owned()
                    + more;
                whole["message"][key] = json!(text);
            }
        }
        for call in delta["tool_calls"].as_array().into_iter().flatten() {
            let mut call = call.clone();
            call.as_object_mut().unwrap().remove("index");
            let calls = whole["message"]
                .as_object_mut()
                .unwrap()
                .entry("tool_calls")
                .or_insert_with(|| json!([]));
            calls.as_array_mut().unwrap().push(call);
        }
        if let Some(entries) = choice["logprobs"]["content"].as_array() {
            if whole["logprobs"].is_null() {
                whole["logprobs"] = json!({"content": [], "refusal": null});
            }
            (whole["logprobs"]["content"].as_array_mut().unwrap()).extend(entries.iter().cloned());
        }
        if !choice["finish_reason"].is_null() {
            whole["finish_reason"] = choice["finish_reason"].clone();
        }
    }
    (choices, usage)
}

#[tokio::test]
async fn a_streamed_reply_is_the_published_chunks_byte_for_byte() {
    let server = serving("why</think>Hi<end>", config());
    let (status, body) = post(&server, &streamed(&asking(&hi()))).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let chunk = |delta: Value, finish: Value| {
        json!({
            "id": "chatcmpl-0",
            "object": "chat.completion.chunk",
            "created": CREATED,
            "model": "made",
            "choices": [{"index": 0, "delta": delta, "logprobs": null, "finish_reason": finish}],
            "usage": null,
        })
        .to_string()
    };
    let mut want = vec![chunk(json!({"role": "assistant"}), Value::Null)];
    want.extend(["w", "h", "y"].map(|text| chunk(json!({"reasoning_content": text}), Value::Null)));
    want.extend(["H", "i"].map(|text| chunk(json!({"content": text}), Value::Null)));
    want.push(chunk(json!({}), json!("stop")));
    want.push(
        json!({
            "id": "chatcmpl-0",
            "object": "chat.completion.chunk",
            "created": CREATED,
            "model": "made",
            "choices": [],
            "usage": usage(prompt_len(&hi(), &[]), 3 + 1 + 2 + 1, 4),
        })
        .to_string(),
    );
    want.push("[DONE]".to_owned());
    assert_eq!(events_of(&body), want);
}

/// A request with `tools` offered.
fn with_tools(mut request: Value) -> Value {
    request["tools"] = Value::Array(tools());
    request
}

#[tokio::test]
async fn streamed_chunks_join_to_the_whole_reply() {
    let mut several = asking(&hi());
    several["n"] = json!(2);
    several["logprobs"] = json!(true);
    several["top_logprobs"] = json!(2);
    let mut cut = with_tools(asking(&hi()));
    cut["max_completion_tokens"] = json!(10);
    let mut scored = asking(&hi());
    scored["logprobs"] = json!(true);
    scored["top_logprobs"] = json!(2);
    let cases = [
        (
            "why</think>Hello.<end>",
            asking(&hi()),
            json!(["Hello."]),
            Value::Null,
        ),
        (
            "</think><call>find q=1</call><end>",
            with_tools(asking(&hi())),
            json!([null]),
            json!(["find"]),
        ),
        (
            "</think>a<call>find q=1</call>b<call>find q=2</call><end>",
            with_tools(asking(&hi())),
            json!(["ab"]),
            json!(["find", "find"]),
        ),
        (
            "</think>see <call>find q=1</call><end>",
            cut,
            json!(["see <call>find"]),
            Value::Null,
        ),
        (
            "</think>a<end></think>bc<end>",
            several,
            json!(["a", "bc"]),
            Value::Null,
        ),
        ("why</think>hi<end>", scored, json!(["hi"]), Value::Null),
    ];
    for (text, request, content, calls) in cases {
        // Two servers in the same state: one answers whole, the other streams.
        let (status, whole) = post(&serving(text, config()), &request).await;
        assert_eq!(status, StatusCode::OK, "{whole}");
        let whole: Value = serde_json::from_str(&whole).unwrap();
        let (status, body) = post(&serving(text, config()), &streamed(&request)).await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let (choices, usage) = assembled(&events_of(&body));
        assert_eq!(Value::Array(choices), whole["choices"], "{text}");
        assert_eq!(usage, whole["usage"], "{text}");
        // And each against what the script says.
        let contents: Vec<&Value> = (whole["choices"].as_array().into_iter().flatten())
            .map(|choice| &choice["message"]["content"])
            .collect();
        assert_eq!(json!(contents), content, "{text}");
        let message = &whole["choices"][0]["message"];
        let names: Vec<&Value> = (message["tool_calls"].as_array().into_iter().flatten())
            .map(|call| &call["function"]["name"])
            .collect();
        assert_eq!(
            json!(names),
            if calls.is_null() { json!([]) } else { calls },
            "{text}"
        );
    }
}

/// A log probability entry of `token` at `logprob`, with its alternatives: the token at `logprob`, then the next at negative
/// infinity, as the scripted engine makes them.
fn entry(token: u8, logprob: f64) -> Value {
    let likely = |token: u8, logprob: f64| json!({"token": char::from(token).to_string(), "bytes": [token], "logprob": logprob});
    let mut entry = likely(token, logprob);
    entry["top_logprobs"] = json!([likely(token, logprob), likely(token + 1, -9999.0)]);
    entry
}

#[tokio::test]
async fn log_probabilities_are_those_of_visible_text_ids() {
    let scored = |mut request: Value| {
        request["logprobs"] = json!(true);
        request["top_logprobs"] = json!(2);
        request
    };
    // `w h y </think> h i <end>`: the `k`th pick's log probability is `-k / 4`; only `h` and `i` are visible text.
    let (status, body) = post(
        &serving("why</think>hi<end>", config()),
        &scored(asking(&hi())),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let reply: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(
        reply["choices"][0]["logprobs"],
        json!({"content": [entry(b'h', -1.0), entry(b'i', -1.25)], "refusal": null})
    );
    // Two choices, each with its own: `</think> a <end>`, then `</think> b c <end>`.
    let mut several = scored(asking(&hi()));
    several["n"] = json!(2);
    let (status, body) = post(
        &serving("</think>a<end></think>bc<end>", config()),
        &several,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let reply: Value = serde_json::from_str(&body).unwrap();
    let entries: Vec<&Value> = (0..2)
        .map(|i| &reply["choices"][i]["logprobs"]["content"])
        .collect();
    assert_eq!(
        entries,
        [
            &json!([entry(b'a', -0.25)]),
            &json!([entry(b'b', -1.0), entry(b'c', -1.25)])
        ]
    );
    // Two ids spelling a stop string at the start: no text, and their two entries.
    let mut stopped = scored(asking(&hi()));
    stopped["stop"] = json!(["ab"]);
    let (status, body) = post(&serving("</think>ab<end>", config()), &stopped).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let reply: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(reply["choices"][0]["message"]["content"], "");
    assert_eq!(
        reply["choices"][0]["logprobs"]["content"],
        json!([entry(b'a', -0.25), entry(b'b', -0.5)])
    );
    // An unfinished call's text is shown; its ids are markup, with no entries.
    let mut cut = scored(with_tools(asking(&hi())));
    cut["max_completion_tokens"] = json!(9);
    let (status, body) = post(
        &serving("</think><call>find q=1</call><end>", config()),
        &cut,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let reply: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(reply["choices"][0]["message"]["content"], "<call>find q=");
    assert_eq!(reply["choices"][0]["logprobs"]["content"], json!([]));
}

#[tokio::test]
async fn an_engine_failure_mid_stream_is_an_error_event_with_no_done() {
    let (config, lines) = traced();
    let text = script("</think>abcdef<end>");
    let server = router(config, Made::new(), move || {
        Ok(Scripted::new(text).failing_after(3))
    });
    let (status, body) = post(&server, &streamed(&asking(&hi()))).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let events = events_of(&body);
    let last: Value = serde_json::from_str(events.last().unwrap()).unwrap();
    assert_eq!(last["error"]["type"], "server_error", "{events:?}");
    assert!(!events.iter().any(|event| event == "[DONE]"), "{events:?}");
    // What was made before it was sent.
    assert_eq!(
        serde_json::from_str::<Value>(&events[2]).unwrap()["choices"][0]["delta"],
        json!({"content": "b"})
    );
    let line = lines.recv_timeout(WAIT).unwrap();
    assert_eq!(line["status"], 500, "{line}");
}

/// A server whose replies wait in a buffer of `buffer` chunks, with `budget` to wait for room, whose model writes many `x`s.
fn buffered(buffer: usize, budget: Option<Duration>) -> (Router, mpsc::Receiver<Value>) {
    let (config, lines) = traced();
    let config = Config {
        buffer: NonZeroUsize::new(buffer).unwrap(),
        send_budget: budget,
        ..config
    };
    let text = format!("</think>{}<end></think>ok<end>", "x".repeat(40));
    (serving(&text, config), lines)
}

/// A streamed reply's body, opened.
async fn open(server: &Router, body: &Value) -> axum::body::BodyDataStream {
    let request = Request::post("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let response = tokio::time::timeout(WAIT, server.clone().oneshot(request))
        .await
        .expect("a request that didn't end")
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    response.into_body().into_data_stream()
}

/// The rest of a streamed body, as text.
async fn rest(mut body: axum::body::BodyDataStream) -> String {
    let mut text = String::new();
    while let Some(frame) = tokio::time::timeout(WAIT, body.next())
        .await
        .expect("a stream that didn't end")
    {
        text.push_str(std::str::from_utf8(&frame.unwrap()).unwrap());
    }
    text
}

#[tokio::test]
async fn a_one_chunk_buffer_loses_nothing_to_a_slow_reader() {
    let (server, _lines) = buffered(1, None);
    let mut body = open(&server, &streamed(&asking(&hi()))).await;
    let mut text = String::new();
    while let Some(frame) = tokio::time::timeout(WAIT, body.next()).await.unwrap() {
        text.push_str(std::str::from_utf8(&frame.unwrap()).unwrap());
        tokio::time::sleep(Duration::from_millis(2)).await;
    }
    let (fast, _lines) = buffered(64, None);
    let (status, whole) = post(&fast, &streamed(&asking(&hi()))).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(events_of(&text), events_of(&whole));
}

#[tokio::test]
async fn a_reader_behind_past_the_send_budget_is_cancelled_and_the_next_request_served() {
    let (server, lines) = buffered(1, Some(Duration::from_millis(50)));
    let mut body = open(&server, &streamed(&asking(&hi()))).await;
    body.next().await.unwrap().unwrap();
    tokio::time::sleep(Duration::from_millis(400)).await;
    let events = events_of(&rest(body).await);
    let last: Value = serde_json::from_str(events.last().unwrap()).unwrap();
    assert_eq!(last["error"]["code"], "send_budget", "{events:?}");
    assert!(!events.iter().any(|event| event == "[DONE]"), "{events:?}");
    let line = lines.recv_timeout(WAIT).unwrap();
    assert_eq!(line["status"], 503, "{line}");
    assert!(line["blocked_s"].as_f64().unwrap() >= 0.05, "{line}");
    // The engine took the next request.
    let (status, body) = post(&server, &asking(&hi())).await;
    assert_eq!(status, StatusCode::OK, "{body}");
}

#[tokio::test]
async fn the_send_budget_counts_every_wait_of_a_request() {
    let (server, lines) = buffered(1, Some(Duration::from_millis(100)));
    let mut body = open(&server, &streamed(&asking(&hi()))).await;
    let next = tokio::spawn({
        let server = server.clone();
        async move { post(&server, &asking(&hi())).await }
    });
    // A reader that never waits as long as the budget, but often: the waits add up past it, and the queued request is served while
    // this one is still being read.
    let deadline = Instant::now() + WAIT;
    while !next.is_finished() {
        assert!(
            Instant::now() < deadline,
            "the queued request was never served"
        );
        body.next().await.unwrap().unwrap();
        tokio::time::sleep(Duration::from_millis(30)).await;
    }
    let (status, reply) = next.await.unwrap();
    assert_eq!(status, StatusCode::OK, "{reply}");
    // Dropped unread, its line still says the engine spent its budget.
    drop(body);
    let mut lines: Vec<Value> = (0..2).map(|_| lines.recv_timeout(WAIT).unwrap()).collect();
    lines.sort_by_key(|line| line["id"].as_str().map(str::to_owned));
    assert_eq!(
        (&lines[0]["status"], &lines[0]["error"]["code"]),
        (&json!(503), &json!("send_budget")),
        "{lines:?}"
    );
    assert!(lines[0]["blocked_s"].as_f64().unwrap() >= 0.1, "{lines:?}");
    assert_eq!(lines[1]["status"], 200, "{lines:?}");
}

#[tokio::test]
async fn a_client_gone_while_decoding_cancels_its_reply() {
    let (server, lines) = buffered(1, None);
    let mut body = open(&server, &streamed(&asking(&hi()))).await;
    body.next().await.unwrap().unwrap();
    body.next().await.unwrap().unwrap();
    drop(body);
    let line = lines.recv_timeout(WAIT).unwrap();
    assert_eq!(line["status"], "cancelled", "{line}");
    // The engine stops the reply and takes the next request, which goes on where the cut reply stopped: the rest of its `x`s,
    // read as reasoning as a reply starts there, not the script's second reply.
    let (status, body) = post(&server, &asking(&hi())).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let reply: Value = serde_json::from_str(&body).unwrap();
    let message = &reply["choices"][0]["message"];
    assert!(
        message["reasoning_content"]
            .as_str()
            .is_some_and(|text| text.starts_with('x'))
            && message["content"].is_null(),
        "{body}"
    );
    assert!(lines.recv_timeout(WAIT).is_ok());
    assert!(lines.try_recv().is_err(), "a second line for one request");
}

#[tokio::test]
async fn a_client_gone_during_its_prompt_stops_the_read_between_chunks() {
    let (config, lines) = traced();
    let (gate, chunks) = mpsc::channel();
    let text = script("</think>a<end>");
    let server = router(config, Made::new(), move || {
        Ok(Scripted::new(text).chunked(1, chunks))
    });
    let body = open(&server, &streamed(&asking(&hi()))).await;
    // The engine has taken it, and waits to read its first chunk.
    health_until(&server, |health| {
        health["status"] == "ready" && health["waiting"] == 0
    })
    .await;
    gate.send(()).unwrap();
    drop(body);
    drop(gate);
    let line = lines.recv_timeout(WAIT).unwrap();
    assert_eq!(line["status"], "cancelled", "{line}");
    // The read stopped before its pick: the next request gets the script's first reply.
    let (status, body) = post(&server, &asking(&hi())).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let reply: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(reply["choices"][0]["message"]["content"], "a");
}
