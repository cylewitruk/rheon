//! Text completions on a made-up format and an engine that follows a script: a raw prompt read as it is, the exact reply bytes
//! whole and streamed, legacy log probabilities with their text offsets, and every refusal before the engine runs.

mod common;

use rheon_core::{Error, error::Cause};
use std::sync::mpsc;

use axum::{Router, http::StatusCode};
use common::{BOUND, CREATED, WAIT, config, events_of, post_at, serving, traced, usage};
use rheon_chat::testing::{END, Made, Scripted, THINK, script};
use rheon_serve::{Config, router};
use serde_json::{Value, json};

/// A completions request for `prompt`, bounded.
fn asking(prompt: impl Into<Value>) -> Value {
    json!({"model": "made", "prompt": prompt.into(), "max_tokens": BOUND})
}

async fn post(server: &Router, body: &Value) -> (StatusCode, String) {
    post_at(server, "/v1/completions", body.to_string()).await
}

/// `request`, streamed, ending with usage.
fn streamed(request: &Value) -> Value {
    let mut request = request.clone();
    request["stream"] = json!(true);
    request["stream_options"] = json!({"include_usage": true});
    request
}

/// A server whose model wants to write `text`, telling each prompt it reads.
fn telling(text: &str) -> (Router, mpsc::Receiver<Vec<u32>>) {
    let (prompts, told) = mpsc::channel();
    let script = script(text);
    let server = router(config(), Made::new(), move || {
        Ok(Scripted::new(script).telling(prompts))
    })
    .unwrap();
    (server, told)
}

#[tokio::test]
async fn a_whole_reply_is_the_published_object_byte_for_byte() {
    let (server, told) = telling("Hello.<end>");
    let (status, body) = post(&server, &asking(json!("hi"))).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let expected = json!({
        "id": "cmpl-0",
        "object": "text_completion",
        "created": CREATED,
        "model": "made",
        "choices": [{"text": "Hello.", "index": 0, "logprobs": null, "finish_reason": "stop"}],
        "usage": usage(2, 6 + 1, 0),
    });
    assert_eq!(body, expected.to_string());
    // Read as it is: no template, no generation prefix.
    assert_eq!(told.recv_timeout(WAIT).unwrap(), script("hi"));
}

#[tokio::test]
async fn a_prompt_of_ids_and_control_tokens_spelled_in_text_read_the_same() {
    let (server, told) = telling("ok<end>ok<end>");
    let ids = script("a<think>b");
    assert_eq!(ids[1], THINK);
    for prompt in [json!("a<think>b"), json!(ids)] {
        let (status, body) = post(&server, &asking(prompt)).await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(told.recv_timeout(WAIT).unwrap(), ids);
    }
}

#[tokio::test]
async fn the_reply_is_plain_text_control_tokens_included() {
    // Reasoning's and calls' tags are text here, and nothing is a call.
    let server = serving("a<think>b</think><call>f q=1</call><end>", config());
    let (status, body) = post(&server, &asking(json!("hi"))).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let reply: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(
        reply["choices"][0]["text"],
        "a<think>b</think><call>f q=1</call>"
    );
    assert_eq!(reply["choices"][0]["finish_reason"], "stop");
}

#[tokio::test]
async fn a_reply_without_a_limit_ends_at_sixteen_ids() {
    let server = serving("abcdefghijklmnopqrstuvwxyz<end>", config());
    let (status, body) = post(&server, &json!({"model": "made", "prompt": "hi"})).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let reply: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(reply["choices"][0]["text"], "abcdefghijklmnop");
    assert_eq!(reply["choices"][0]["finish_reason"], "length");
    assert_eq!(reply["usage"]["completion_tokens"], 16);
}

#[tokio::test]
async fn a_stop_string_ends_the_text_before_it() {
    let server = serving("Hello world<end>", config());
    let mut request = asking(json!("hi"));
    request["stop"] = json!("wor");
    let (status, body) = post(&server, &request).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let reply: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(
        (
            &reply["choices"][0]["text"],
            &reply["choices"][0]["finish_reason"]
        ),
        (&json!("Hello "), &json!("stop"))
    );
}

#[tokio::test]
async fn a_streamed_reply_is_the_published_chunks_byte_for_byte() {
    let server = serving("Hi<end>", config());
    let (status, body) = post(&server, &streamed(&asking(json!("hi")))).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let chunk = |choices: Value, usage: Value| {
        json!({
            "id": "cmpl-0",
            "object": "text_completion",
            "created": CREATED,
            "model": "made",
            "choices": choices,
            "usage": usage,
        })
        .to_string()
    };
    let piece = |text: &str, finish: Value| json!([{"text": text, "index": 0, "logprobs": null, "finish_reason": finish}]);
    let want = vec![
        chunk(piece("H", Value::Null), Value::Null),
        chunk(piece("i", Value::Null), Value::Null),
        chunk(piece("", json!("stop")), Value::Null),
        chunk(json!([]), usage(2, 3, 0)),
        "[DONE]".to_owned(),
    ];
    assert_eq!(events_of(&body), want);
}

/// A streamed reply's pieces joined per choice into the whole reply's choices, and its usage.
fn assembled(events: &[String]) -> (Vec<Value>, Value) {
    assert_eq!(events.last().map(String::as_str), Some("[DONE]"));
    let mut choices: Vec<Value> = Vec::new();
    let mut usage = Value::Null;
    for data in &events[..events.len() - 1] {
        let chunk: Value = serde_json::from_str(data).unwrap();
        let Some(piece) = chunk["choices"]
            .as_array()
            .and_then(|choices| choices.first())
        else {
            usage = chunk["usage"].clone();
            continue;
        };
        let index = usize::try_from(piece["index"].as_u64().unwrap()).unwrap();
        if choices.len() <= index {
            choices.push(piece.clone());
            continue;
        }
        let whole = &mut choices[index];
        whole["text"] =
            json!(whole["text"].as_str().unwrap().to_owned() + piece["text"].as_str().unwrap());
        for key in ["tokens", "token_logprobs", "top_logprobs", "text_offset"] {
            if let Some(more) = piece["logprobs"][key].as_array() {
                (whole["logprobs"][key].as_array_mut().unwrap()).extend(more.iter().cloned());
            }
        }
        if !piece["finish_reason"].is_null() {
            whole["finish_reason"] = piece["finish_reason"].clone();
        }
    }
    (choices, usage)
}

/// The whole reply to `request` and the streamed one joined, from fresh servers whose model wants to write `text`: they must
/// agree. Returns the whole reply.
async fn both(text: &str, request: &Value) -> Value {
    let (status, body) = post(&serving(text, config()), request).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let whole: Value = serde_json::from_str(&body).unwrap();
    let (status, body) = post(&serving(text, config()), &streamed(request)).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let (choices, usage) = assembled(&events_of(&body));
    assert_eq!(json!(choices), whole["choices"], "{text}");
    assert_eq!(usage, whole["usage"], "{text}");
    whole
}

#[tokio::test]
async fn streamed_pieces_join_to_the_whole_reply() {
    let mut several = asking(json!("hi"));
    several["n"] = json!(2);
    several["logprobs"] = json!(2);
    let mut stopped = asking(json!("hi"));
    stopped["stop"] = json!(["wor"]);
    stopped["logprobs"] = json!(1);
    let cases = [
        ("Hello.<end>", asking(json!("hi")), json!(["Hello."])),
        ("a<end>bc<end>", several, json!(["a", "bc"])),
        ("Hello world<end>", stopped, json!(["Hello "])),
        ("aéb<end>", scored(2), json!(["aéb"])),
    ];
    for (text, request, texts) in cases {
        let whole = both(text, &request).await;
        let got: Vec<&Value> = (whole["choices"].as_array().into_iter().flatten())
            .map(|choice| &choice["text"])
            .collect();
        assert_eq!(json!(got), texts, "{text}");
    }
}

/// A request asking for `n` alternatives' log probabilities.
fn scored(n: u8) -> Value {
    let mut request = asking(json!("hi"));
    request["logprobs"] = json!(n);
    request
}

#[tokio::test]
async fn log_probabilities_are_legacy_with_offsets_in_characters() {
    // `a`, `é` in two ids, `b`: the `k`th pick's log probability is `-k / 4`, its alternatives the pick and the next id, the last
    // negative infinity. A byte that isn't text alone is spelled escaped, and starts where its character does.
    let (status, body) = post(&serving("aéb<end>", config()), &scored(2)).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let reply: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(reply["choices"][0]["text"], "aéb");
    assert_eq!(
        reply["choices"][0]["logprobs"],
        json!({
            "tokens": ["a", "bytes:\\xc3", "bytes:\\xa9", "b"],
            "token_logprobs": [0.0, -0.25, -0.5, -0.75],
            "top_logprobs": [
                {"a": 0.0, "b": -9999.0},
                {"bytes:\\xc3": -0.25, "bytes:\\xc4": -9999.0},
                {"bytes:\\xa9": -0.5, "bytes:\\xaa": -9999.0},
                {"b": -0.75, "c": -9999.0},
            ],
            "text_offset": [0, 1, 1, 2],
        })
    );
    // Offsets are the ids' own, not where text was released: `aba` is held as the start of the stop string `ababx` until `z`.
    let mut held = scored(0);
    held["stop"] = json!("ababx");
    for request in [held.clone(), streamed(&held)] {
        let (status, body) = post(&serving("ababaz<end>", config()), &request).await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let whole = if request["stream"] == true {
            assembled(&events_of(&body)).0.remove(0)
        } else {
            serde_json::from_str::<Value>(&body).unwrap()["choices"][0].clone()
        };
        assert_eq!(whole["text"], "ababaz");
        assert_eq!(whole["logprobs"]["text_offset"], json!([0, 1, 2, 3, 4, 5]));
    }
    // A byte that can't begin a character, or a character cut short by the next id, is one replaced character, and what follows it
    // the next; whole and streamed.
    for lead in [0xff, 0xc3] {
        for stream in [false, true] {
            let invalid = vec![lead, u32::from(b'a'), END];
            let server = router(config(), Made::new(), move || Ok(Scripted::new(invalid))).unwrap();
            let request = if stream {
                streamed(&scored(0))
            } else {
                scored(0)
            };
            let (status, body) = post(&server, &request).await;
            assert_eq!(status, StatusCode::OK, "{body}");
            let choice = if stream {
                assembled(&events_of(&body)).0.remove(0)
            } else {
                serde_json::from_str::<Value>(&body).unwrap()["choices"][0].clone()
            };
            assert_eq!(choice["text"], "\u{fffd}a");
            assert_eq!(
                (
                    &choice["logprobs"]["tokens"],
                    &choice["logprobs"]["text_offset"]
                ),
                (
                    &json!([format!("bytes:\\x{lead:02x}"), "a"]),
                    &json!([0, 1])
                ),
                "{lead:x}"
            );
        }
    }
    // None asked for: no alternatives.
    let (status, body) = post(&serving("ab<end>", config()), &scored(0)).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let reply: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(
        reply["choices"][0]["logprobs"]["top_logprobs"],
        json!([{}, {}])
    );
}

#[tokio::test]
async fn refusals_name_their_field_before_the_engine_runs() {
    let (config, lines) = traced();
    let server = router(config, Made::new(), || -> Result<Scripted, Cause> {
        Err(Cause::new(Error::WorkerLost))
    })
    .unwrap();
    let with = |key: &str, value: Value| {
        let mut request = asking(json!("hi"));
        request[key] = value;
        request
    };
    let cases = [
        (with("echo", json!(true)), "echo", Some("unsupported_value")),
        (
            with("suffix", json!("x")),
            "suffix",
            Some("unsupported_parameter"),
        ),
        (
            with("best_of", json!(2)),
            "best_of",
            Some("unsupported_value"),
        ),
        (
            json!({"model": "made", "prompt": "hi", "n": 2, "best_of": 1}),
            "best_of",
            None,
        ),
        (
            with("prompt", json!(["a", "b"])),
            "prompt",
            Some("unsupported_value"),
        ),
        (
            with("prompt", json!([[1, 2]])),
            "prompt",
            Some("unsupported_value"),
        ),
        (with("prompt", json!([1, -1])), "prompt", None),
        (with("prompt", json!(["x", 1])), "prompt", None),
        (with("prompt", json!([["x"]])), "prompt", None),
        (
            json!({"model": "made", "prompt": "hi", "n": 21, "best_of": 21}),
            "best_of",
            None,
        ),
        (with("prompt", json!(7)), "prompt", None),
        (json!({"model": "made"}), "prompt", None),
        (with("logprobs", json!(6)), "logprobs", None),
        (with("n", json!(0)), "n", None),
        (
            with("logit_bias", json!({"1": 5})),
            "logit_bias",
            Some("unsupported_parameter"),
        ),
        (with("stream_options", json!({})), "stream_options", None),
        (
            with("model", json!("other")),
            "model",
            Some("model_not_found"),
        ),
    ];
    for (request, param, code) in cases {
        let (status, body) = post(&server, &request).await;
        let body: Value = serde_json::from_str(&body).unwrap();
        assert!(status.is_client_error(), "{request}: {status} {body}");
        assert_eq!(body["error"]["param"], param, "{request}: {body}");
        assert_eq!(body["error"]["code"], json!(code), "{request}: {body}");
        // The engine's own line, that it stopped, comes among them.
        let line = std::iter::from_fn(|| lines.recv_timeout(WAIT).ok())
            .find(|line| line.get("engine").is_none())
            .unwrap();
        assert_eq!(line["endpoint"], "completions");
    }
    // `echo: false`, and as many candidates as choices, are accepted; with no engine, the request fails after them.
    let mut accepted = with("echo", json!(false));
    accepted["best_of"] = json!(1);
    let (status, _) = post(&server, &accepted).await;
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
}

#[tokio::test]
async fn a_prompt_the_engine_cant_read_is_refused_as_the_prompt() {
    let server = serving(
        "x<end>",
        Config {
            context: Some(4),
            ..config()
        },
    );
    let cases = [
        (json!(""), None),
        (json!([]), None),
        (json!([261]), None),
        (json!("hello"), Some("context_length_exceeded")),
    ];
    for (prompt, code) in cases {
        let (status, body) = post(&server, &asking(prompt.clone())).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{prompt}: {body}");
        let body: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(
            (&body["error"]["param"], &body["error"]["code"]),
            (&json!("prompt"), &json!(code)),
            "{prompt}: {body}"
        );
    }
}

#[tokio::test]
async fn an_engine_failure_mid_stream_is_an_error_event_with_no_done() {
    let script = script("abc<end>");
    let server = router(config(), Made::new(), move || {
        Ok(Scripted::new(script).failing_after(1))
    })
    .unwrap();
    let (status, body) = post(&server, &streamed(&asking(json!("hi")))).await;
    assert_eq!(status, StatusCode::OK);
    let events = events_of(&body);
    let last: Value = serde_json::from_str(events.last().unwrap()).unwrap();
    assert_eq!(last["error"]["type"], "server_error", "{events:?}");
    assert!(!events.contains(&"[DONE]".to_owned()));
}
