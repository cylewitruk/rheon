//! What the server's tests share: a server on the made-up format, requests to it, and its replies read back.
#![allow(dead_code, reason = "each test uses a part of it")]

use std::{
    sync::mpsc,
    time::{Duration, Instant},
};

use axum::{
    Router,
    body::{self, Body},
    http::{Request, StatusCode},
};
use rheon_chat::testing::{Made, Scripted, script};
use rheon_chat::{Conversation, Format as _, Settings};
use rheon_serve::{Config, Lines, Stamps, router};
use serde_json::{Value, json};
use tower::ServiceExt as _;

/// When every reply is made, in Unix seconds.
pub const CREATED: u64 = 1_700_000_000;

/// The longest any request may take.
pub const WAIT: Duration = Duration::from_secs(10);

/// The most ids any test's reply may have, so a reply that never ends fails instead of growing.
pub const BOUND: u64 = 64;

pub fn config() -> Config {
    Config {
        stamps: Stamps::counted(CREATED),
        ..Config::new("made")
    }
}

/// A server whose model wants to write `text`, each request going on where the last left off.
pub fn serving(text: &str, config: Config) -> Router {
    let script = script(text);
    router(config, Made::new(), move || Ok(Scripted::new(script))).unwrap()
}

pub async fn send(server: &Router, request: Request<Body>) -> (StatusCode, String) {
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

pub async fn post(server: &Router, body: &Value) -> (StatusCode, String) {
    post_raw(server, body.to_string()).await
}

pub async fn post_raw(server: &Router, body: String) -> (StatusCode, String) {
    post_at(server, "/v1/chat/completions", body).await
}

/// `body` posted to `path`.
pub async fn post_at(server: &Router, path: &str, body: String) -> (StatusCode, String) {
    let request = Request::post(path)
        .header("content-type", "application/json")
        .body(Body::from(body))
        .unwrap();
    send(server, request).await
}

pub async fn get(server: &Router, path: &str) -> (StatusCode, String) {
    send(server, Request::get(path).body(Body::empty()).unwrap()).await
}

pub fn hi_message() -> Value {
    json!({"role": "user", "content": "hi"})
}

pub fn hi() -> Vec<Value> {
    vec![hi_message()]
}

/// A request for `messages`, bounded.
pub fn asking(messages: &[Value]) -> Value {
    json!({"model": "made", "messages": messages, "max_completion_tokens": BOUND})
}

/// The ids of `messages` and `tools` in the made-up format.
pub fn prompt_len(messages: &[Value], tools: &[Value]) -> usize {
    let conversation = Conversation::from_openai(messages, tools).unwrap();
    Made::new()
        .encode(&conversation, &Settings::default())
        .unwrap()
        .ids
        .len()
}

pub fn usage(prompt: usize, completion: usize, reasoning: usize) -> Value {
    json!({
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
        "prompt_tokens_details": {"cached_tokens": 0},
        "completion_tokens_details": {"reasoning_tokens": reasoning},
    })
}

/// The tools offered: `find` and `finder`.
pub fn tools() -> Vec<Value> {
    let tool = |name: &str| json!({"type": "function", "function": {"name": name, "parameters": {"type": "object"}}});
    vec![tool("find"), tool("finder")]
}

/// A config whose telemetry lines come to the receiver.
pub fn traced() -> (Config, mpsc::Receiver<Value>) {
    let (lines, receiver) = mpsc::channel();
    let config = Config {
        telemetry: Lines::To(lines),
        ..config()
    };
    (config, receiver)
}

/// The data of each event of a streamed reply, comment lines skipped.
pub fn events_of(body: &str) -> Vec<String> {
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
pub fn streamed(request: &Value) -> Value {
    let mut request = request.clone();
    request["stream"] = json!(true);
    request["stream_options"] = json!({"include_usage": true});
    request
}

/// A streamed reply's chunks joined per choice into the whole reply's choices, and its usage.
pub fn assembled(events: &[String]) -> (Vec<Value>, Value) {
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

/// A request with `tools` offered.
pub fn with_tools(mut request: Value) -> Value {
    request["tools"] = Value::Array(tools());
    request
}

/// The reply to `request` of a model that wants to write `text`, whole, from a fresh server; the same request streamed to another,
/// joined, must be the same.
pub async fn both(text: &str, request: &Value) -> Value {
    let (status, whole) = post(&serving(text, config()), request).await;
    assert_eq!(status, StatusCode::OK, "{whole}");
    let whole: Value = serde_json::from_str(&whole).unwrap();
    let (status, body) = post(&serving(text, config()), &streamed(request)).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let (choices, usage) = assembled(&events_of(&body));
    assert_eq!(Value::Array(choices), whole["choices"], "{text}");
    assert_eq!(usage, whole["usage"], "{text}");
    whole
}

/// Waits until the health body satisfies `ready`.
pub async fn health_until(server: &Router, ready: impl Fn(&Value) -> bool) -> Value {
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

/// Wait for a scripted engine to begin reading without blocking the HTTP task.
pub async fn reading<T>(read: &mpsc::Receiver<T>) {
    tokio::time::timeout(WAIT, async {
        while read.try_recv().is_err() {
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
    })
    .await
    .unwrap();
}

/// An in-flight stream whose HTTP status is still pending.
pub fn pending_stream(server: &Router) -> tokio::task::JoinHandle<(StatusCode, String)> {
    let server = server.clone();
    tokio::spawn(async move { post(&server, &streamed(&asking(&hi()))).await })
}

/// A streamed reply's body, opened.
pub async fn open(server: &Router, body: &Value) -> axum::body::BodyDataStream {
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
