//! Telemetry on the made-up format: what a request's line says of it, however it ends.

mod common;

use std::{convert::Infallible, num::NonZeroUsize, sync::mpsc, thread, time::Duration};

use axum::{
    Router,
    body::Body,
    http::{Request, StatusCode},
};
use common::{
    WAIT, asking, config, health_until, hi, open, post, prompt_len, send, serving, streamed, tools,
    traced, with_tools,
};
use futures_util::{StreamExt as _, stream};
use rheon_chat::testing::{Made, Scripted, script};
use rheon_serve::{Config, LABEL, router};
use serde_json::{Value, json};

/// `body` posted to `path` labelled `label`, with a bearer token.
async fn labelled(server: &Router, path: &str, label: &str, body: &Value) -> StatusCode {
    let request = Request::post(path)
        .header("content-type", "application/json")
        .header("authorization", "Bearer a-secret")
        .header(LABEL, label)
        .body(Body::from(body.to_string()))
        .unwrap();
    send(server, request).await.0
}

fn seconds(value: &Value) -> f64 {
    value
        .as_f64()
        .unwrap_or_else(|| panic!("not a time: {value}"))
}

/// The ids' gaps of choice `choice`, added up, in seconds.
fn last_id(line: &Value, choice: usize) -> f64 {
    let gaps = line["ids_us"][choice].as_array().unwrap();
    Duration::from_micros(gaps.iter().map(|gap| gap.as_u64().unwrap()).sum()).as_secs_f64()
}

#[tokio::test]
async fn a_line_gives_its_label_settings_counts_and_calls() {
    let (config, lines) = traced();
    // A call that passes, one to a tool not offered, one that can't be read; then a plain answer.
    let first = "</think><call>find q=1</call><call>other q=1</call><call>find q</call><end>";
    let server = serving(&format!("{first}</think>ab<end>"), config);
    let mut request = with_tools(asking(&hi()));
    for (key, value) in [
        ("n", json!(2)),
        ("temperature", json!(0.7)),
        ("top_k", json!(5)),
        ("presence_penalty", json!(0.1)),
        ("seed", json!(3)),
    ] {
        request[key] = value;
    }
    let status = labelled(&server, "/v1/chat/completions", "attempt-1", &request).await;
    assert_eq!(status, StatusCode::OK);
    let line = lines.recv_timeout(WAIT).unwrap();
    assert_eq!(line["label"], "attempt-1", "{line}");
    assert!(!line.to_string().contains("a-secret"), "{line}");
    assert_eq!(
        line["settings"],
        json!({"temperature": 0.7, "top_p": 1.0, "top_k": 5, "min_p": 0.0, "presence_penalty": 0.1,
            "frequency_penalty": 0.0, "max_tokens": common::BOUND})
    );
    assert_eq!(line["seed"], 3);
    assert_eq!(line["prompt"], prompt_len(&hi(), &tools()));
    assert_eq!(line["reply"], json!([script(first).len(), 4]));
    assert_eq!(
        line["calls"],
        json!([
            {"recognized": 2, "malformed": 1, "passed": 1},
            {"recognized": 0, "malformed": 0, "passed": 0},
        ])
    );
    for choice in 0..2 {
        assert_eq!(
            json!(line["ids_us"][choice].as_array().unwrap().len()),
            line["reply"][choice]
        );
    }
}

#[tokio::test]
async fn a_call_passes_the_checks_rheon_makes_not_every_schema_keyword() {
    let (config, lines) = traced();
    let calls = r#"<call>find q="b"</call><call>find q=1</call>"#;
    let server = serving(&format!("</think>{calls}<end>"), config);
    let mut request = asking(&hi());
    request["tools"] = json!([{"type": "function", "function": {"name": "find", "parameters":
        {"type": "object", "properties": {"q": {"type": "string", "pattern": "^a"}}}}}]);
    assert_eq!(post(&server, &request).await.0, StatusCode::OK);
    // `pattern` isn't checked, `type` is.
    assert_eq!(
        lines.recv_timeout(WAIT).unwrap()["calls"],
        json!([{"recognized": 2, "malformed": 0, "passed": 1}])
    );
}

#[tokio::test]
async fn the_first_delta_is_one_that_shows_something() {
    // Both ids spell the stop string: a role, log probabilities and an end are sent, and no text.
    let mut request = asking(&hi());
    request["stop"] = json!("ab");
    request["logprobs"] = json!(true);
    for (text, shows) in [("</think>ab<end>", false), ("</think>b<end>", true)] {
        let (config, lines) = traced();
        let (status, _) = post(&serving(text, config), &streamed(&request)).await;
        assert_eq!(status, StatusCode::OK);
        let line = lines.recv_timeout(WAIT).unwrap();
        assert_eq!(line["first_delta_s"].is_number(), shows, "{line}");
    }
}

#[tokio::test]
async fn a_client_gone_while_the_engine_waits_for_it_leaves_the_wait_on_the_line() {
    let (config, lines) = traced();
    let config = Config {
        buffer: NonZeroUsize::MIN,
        ..config
    };
    let server = serving(&format!("</think>{}<end>", "x".repeat(40)), config);
    let mut body = open(&server, &streamed(&asking(&hi()))).await;
    body.next().await.unwrap().unwrap();
    tokio::time::sleep(Duration::from_millis(200)).await;
    drop(body);
    let line = lines.recv_timeout(WAIT).unwrap();
    assert_eq!(line["status"], "cancelled", "{line}");
    assert!(seconds(&line["blocked_s"]) >= 0.05, "{line}");
}

#[tokio::test]
async fn every_endpoint_takes_a_label_and_a_refusal_keeps_it() {
    let (config, lines) = traced();
    let server = serving("</think>a<end>a<end></think>a<end>", config);
    let requests = [
        ("/v1/chat/completions", asking(&hi())),
        ("/v1/completions", json!({"model": "made", "prompt": "hi"})),
        ("/v1/responses", json!({"model": "made", "input": "hi"})),
    ];
    for (path, request) in &requests {
        assert_eq!(
            labelled(&server, path, "run", request).await,
            StatusCode::OK
        );
        assert_eq!(lines.recv_timeout(WAIT).unwrap()["label"], "run", "{path}");
        let refused = labelled(&server, path, "run", &json!({"model": "other"})).await;
        assert!(refused.is_client_error(), "{path}: {refused}");
        let line = lines.recv_timeout(WAIT).unwrap();
        assert_eq!(line["label"], "run", "{path}");
        assert!(seconds(&line["arrived_s"]) >= 0.0, "{line}");
        assert!(line.get("admitted_s").is_none(), "{line}");
    }
    post(&server, &asking(&hi())).await;
    assert_eq!(lines.recv_timeout(WAIT).unwrap()["label"], Value::Null);
}

#[tokio::test]
async fn times_follow_a_request_from_its_arrival_through_the_queue_to_its_last_id() {
    let (config, lines) = traced();
    let (gate, chunks) = mpsc::channel();
    let (prompts, reading) = mpsc::channel();
    let text = script("</think>abc<end>");
    // The engine starts once told to, its request waiting; then its prompt's one chunk waits for word too.
    let (start, wait) = mpsc::channel::<()>();
    let server = router(config, Made::new(), move || {
        wait.recv().unwrap();
        Ok(Scripted::new(text)
            .chunked(usize::MAX, chunks)
            .telling(prompts))
    })
    .unwrap();
    let reply = tokio::spawn({
        let server = server.clone();
        async move { post(&server, &asking(&hi())).await }
    });
    health_until(&server, |health| health["waiting"] == 1).await;
    let held = Duration::from_millis(40);
    thread::sleep(held);
    start.send(()).unwrap();
    reading.recv_timeout(WAIT).unwrap();
    thread::sleep(held);
    gate.send(()).unwrap();
    assert_eq!(reply.await.unwrap().0, StatusCode::OK);
    let line = lines.recv_timeout(WAIT).unwrap();
    let [received, encoding, encoded, admitted, ended] = [
        "received_s",
        "encoding_s",
        "encoded_s",
        "admitted_s",
        "ended_s",
    ]
    .map(|key| seconds(&line[key]));
    let [started, read, run] = ["started_s", "read_s", "run_s"].map(|key| seconds(&line[key][0]));
    let held = held.as_secs_f64();
    assert!(
        received + encoding <= encoded && encoded <= admitted && admitted + held <= started,
        "{line}"
    );
    assert!(held <= read, "{line}");
    // Each id comes after the read, and the last before the run's end; gaps are whole microseconds.
    let first = seconds(&line["ids_us"][0][0]) / 1e6;
    assert!(read <= first + 1e-6, "{line}");
    assert!(
        first <= last_id(&line, 0) && last_id(&line, 0) <= run,
        "{line}"
    );
    assert!(started + run <= ended, "{line}");
}

#[tokio::test]
async fn a_cancelled_request_s_line_gives_what_the_engine_had_done() {
    let (config, lines) = traced();
    let config = Config {
        buffer: NonZeroUsize::MIN,
        ..config
    };
    let server = serving(&format!("</think>{}<end>", "x".repeat(40)), config);
    let mut body = open(&server, &streamed(&asking(&hi()))).await;
    for _ in 0..2 {
        body.next().await.unwrap().unwrap();
    }
    drop(body);
    let line = lines.recv_timeout(WAIT).unwrap();
    assert_eq!(line["status"], "cancelled", "{line}");
    assert_eq!(line["prompt"], prompt_len(&hi(), &[]));
    let made = line["reply"][0].as_u64().unwrap();
    assert!((2..42).contains(&made), "{line}");
    assert_eq!(line["ids_us"][0].as_array().unwrap().len() as u64, made);
    assert_eq!(line["reused"], 0);
}

#[tokio::test]
async fn a_client_gone_while_sending_its_body_leaves_a_line() {
    let (config, lines) = traced();
    let server = serving("</think>a<end>", config);
    let request = Request::post("/v1/chat/completions")
        .header(LABEL, "left")
        .body(Body::from_stream(stream::pending::<
            Result<Vec<u8>, Infallible>,
        >()))
        .unwrap();
    let sending = tokio::time::timeout(Duration::from_millis(20), send(&server, request)).await;
    assert!(sending.is_err(), "answered without its body");
    let line = lines.recv_timeout(WAIT).unwrap();
    assert_eq!(
        (&line["status"], &line["label"]),
        (&json!("cancelled"), &json!("left")),
        "{line}"
    );
    assert!(line.get("received_s").is_none(), "{line}");
}

#[tokio::test]
async fn a_request_cancelled_in_the_queue_never_started() {
    let (config, lines) = traced();
    let (start, wait) = mpsc::channel::<()>();
    let server = router(config, Made::new(), move || {
        wait.recv().unwrap();
        Ok(Scripted::new(script("</think>a<end>")))
    })
    .unwrap();
    let waiting = common::pending_stream(&server);
    common::health_until(&server, |health| health["waiting"] == 1).await;
    waiting.abort();
    assert!(waiting.await.unwrap_err().is_cancelled());
    let line = lines.recv_timeout(WAIT).unwrap();
    assert_eq!(line["status"], "cancelled", "{line}");
    assert!(seconds(&line["admitted_s"]) >= 0.0, "{line}");
    assert_eq!(
        (&line["started_s"], &line["ids_us"], &line["reused"]),
        (&json!([]), &json!([]), &Value::Null)
    );
    drop(start);
}

#[tokio::test]
async fn a_failed_request_s_line_gives_what_came_before() {
    let (config, lines) = traced();
    let server = router(config, Made::new(), || {
        Ok(Scripted::new(script("</think>abcdef<end>"))
            .reporting(2, 1)
            .failing_after(3))
    })
    .unwrap();
    let (status, _) = post(&server, &asking(&hi())).await;
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
    let line = lines.recv_timeout(WAIT).unwrap();
    assert_eq!(
        (&line["reply"], &line["reused"], &line["again"]),
        (&json!([3]), &json!(2), &json!(1)),
        "{line}"
    );
    assert_eq!(line["finish"], json!(["Failed"]));
    assert!(seconds(&line["read_s"][0]) <= seconds(&line["run_s"][0]));
}

#[tokio::test]
async fn a_greedy_request_s_settings_are_its_temperature_and_penalties() {
    let (lines, read) = mpsc::channel();
    let config = Config {
        telemetry: rheon_serve::Lines::To(lines),
        context: Some(prompt_len(&hi(), &[]) + 5),
        ..config()
    };
    post(&serving("</think>a<end>", config), &asking(&hi())).await;
    // Its limit is what the context leaves.
    assert_eq!(
        read.recv_timeout(WAIT).unwrap()["settings"],
        json!({"temperature": 0.0, "presence_penalty": 0.0, "frequency_penalty": 0.0, "max_tokens": 5})
    );
}
