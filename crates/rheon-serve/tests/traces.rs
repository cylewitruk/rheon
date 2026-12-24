//! Traces on the made-up format: each request's line and the engine's, joined by id, as a replay would read them.

mod common;

use std::{fmt::Write as _, sync::mpsc};

use common::{CREATED, WAIT, asking, hi, post, post_at, post_raw, traced};
use rheon_chat::testing::{END, Made, Scripted, script};
use rheon_serve::{Config, Lines, SealingKey, Stamps, router};
use serde_json::{Value, json};
use sha2::{Digest as _, Sha256};

/// A config whose telemetry and traces each go to a channel of their own.
fn tracing() -> (Config, mpsc::Receiver<Value>, mpsc::Receiver<Value>) {
    let (config, telemetry) = traced();
    let (lines, traces) = mpsc::channel();
    let config = Config {
        traces: Some(Lines::To(lines)),
        ..config
    };
    (config, telemetry, traces)
}

/// The next `n` trace lines, the request's first and the engine's second where both are among them, as a request's line has a body.
fn next(traces: &mpsc::Receiver<Value>, n: usize) -> Vec<Value> {
    let mut lines: Vec<Value> = (0..n).map(|_| traces.recv_timeout(WAIT).unwrap()).collect();
    lines.sort_by_key(|line| line.get("served").is_some());
    lines
}

/// `ids` hashed as the engine's line hashes a prompt: each as 4 little-endian bytes.
fn digest(ids: &[u32]) -> String {
    let mut digest = Sha256::new();
    for id in ids {
        digest.update(id.to_le_bytes());
    }
    digest
        .finalize()
        .iter()
        .fold(String::new(), |mut hex, byte| {
            let _ = write!(hex, "{byte:02x}");
            hex
        })
}

#[tokio::test]
async fn a_request_and_its_run_each_write_a_line_joined_by_its_id() {
    let (config, telemetry, traces) = tracing();
    let (prompts, read) = mpsc::channel();
    let replies = ["</think>hello<end>", "</think>again<end>"];
    let text = script(&replies.concat());
    let server = router(config, Made::new(), move || {
        Ok(Scripted::new(text).telling(prompts))
    })
    .unwrap();
    let body = asking(&hi());
    for (served, reply_text) in replies.iter().enumerate() {
        let (status, reply) = post(&server, &body).await;
        assert_eq!(status.as_u16(), 200, "{reply}");
        let reply: Value = serde_json::from_str(&reply).unwrap();
        let line = telemetry.recv_timeout(WAIT).unwrap();
        let [request, engine] = <[Value; 2]>::try_from(next(&traces, 2)).unwrap();
        assert_eq!(request["id"], reply["id"]);
        assert_eq!(engine["id"], reply["id"]);
        assert_eq!(request["endpoint"], "chat.completions");
        assert_eq!(request["status"], 200);
        assert_eq!(request["body"], body, "as received");
        assert!(request["arrived_s"].as_f64().unwrap() >= 0.0, "{request}");
        assert_eq!(engine["served"], served);
        assert_eq!(
            engine["prompt_sha256"],
            digest(&read.recv_timeout(WAIT).unwrap())
        );
        assert_eq!(engine["seed"], line["seed"]);
        let choice = &engine["replies"][0];
        assert_eq!(choice["ids"], json!(script(reply_text)));
        // The end token's id is in the trace alone.
        assert_eq!(
            (&choice["finish"], &line["finish"][0]),
            (&json!(format!("End({END})")), &json!("End"))
        );
        assert_eq!(
            (&choice["reused"], &choice["again"]),
            (&line["reused"], &json!(0))
        );
        assert_eq!(engine["stopped_at"], Value::Null);
        assert!(engine.get("failed").is_none(), "{engine}");
    }
}

#[tokio::test]
async fn a_refusal_and_a_body_that_isn_t_json_write_the_request_s_line_alone() {
    let (config, _telemetry, traces) = tracing();
    let config = Config {
        body_limit: Some(64),
        ..config
    };
    let server = common::serving("</think>a<end>", config);
    let (status, _) = post_raw(&server, "not json".to_owned()).await;
    assert_eq!(status.as_u16(), 400);
    let line = traces.recv_timeout(WAIT).unwrap();
    assert_eq!(line["body"], "not json");
    assert_eq!((&line["status"], &line["id"]), (&json!(400), &Value::Null));
    let (status, _) = post(&server, &json!({"model": "another", "messages": hi()})).await;
    assert_eq!(status.as_u16(), 404);
    let line = traces.recv_timeout(WAIT).unwrap();
    assert_eq!(line["body"]["model"], "another");
    // A body over the limit isn't read, so the line has none.
    let (status, _) = post_raw(&server, "x".repeat(65)).await;
    assert_eq!(status.as_u16(), 413);
    let line = traces.recv_timeout(WAIT).unwrap();
    assert!(line.get("body").is_none(), "{line}");
    assert_eq!(line["status"], 413);
    // The engine ran none of them.
    assert!(traces.try_recv().is_err());
}

#[tokio::test]
async fn each_choice_traces_the_ids_its_read_reused_and_read_again() {
    let (config, _telemetry, traces) = tracing();
    let text = script("</think>a<end>");
    let server = router(config, Made::new(), move || {
        Ok(Scripted::new(text).reporting(5, 2))
    })
    .unwrap();
    let (status, _) = post(&server, &asking(&hi())).await;
    assert_eq!(status.as_u16(), 200);
    let [_, engine] = <[Value; 2]>::try_from(next(&traces, 2)).unwrap();
    let choice = &engine["replies"][0];
    assert_eq!(
        (&choice["reused"], &choice["again"]),
        (&json!(5), &json!(2)),
        "{engine}"
    );
}

#[tokio::test]
async fn a_client_gone_during_its_prompt_is_traced_as_cancelled_where_its_read_stopped() {
    let (config, _telemetry, traces) = tracing();
    let (gate, chunks) = mpsc::channel();
    let (prompts, read) = mpsc::channel();
    let text = script("</think>a<end>");
    let server = router(config, Made::new(), move || {
        Ok(Scripted::new(text).chunked(1, chunks).telling(prompts))
    })
    .unwrap();
    let request = common::pending_stream(&server);
    // Its read has begun and waits for its first chunk; its client goes, so the read stops there, holding none of the prompt.
    common::reading(&read).await;
    request.abort();
    assert!(request.await.unwrap_err().is_cancelled());
    gate.send(()).unwrap();
    drop(gate);
    let [request, engine] = <[Value; 2]>::try_from(next(&traces, 2)).unwrap();
    assert_eq!(request["status"], "cancelled");
    assert_eq!(engine["stopped_at"], 0, "{engine}");
    assert_eq!(engine["replies"][0]["finish"], "Cancelled");
}

#[tokio::test]
async fn a_read_stopped_during_its_prompt_traces_where_it_stopped() {
    let (config, _telemetry, traces) = tracing();
    let (prompts, read) = mpsc::channel();
    let text = script("</think>a<end>");
    // Its read stops after two chunks of three ids, as a read stops when its client goes.
    let server = router(config, Made::new(), move || {
        Ok(Scripted::new(text)
            .reading_in(3)
            .stopping_after(2)
            .telling(prompts))
    })
    .unwrap();
    let (status, _) = post(&server, &asking(&hi())).await;
    assert_eq!(status.as_u16(), 500);
    assert!(
        read.recv_timeout(WAIT).unwrap().len() > 6,
        "a prompt of more than two chunks"
    );
    let [request, engine] = <[Value; 2]>::try_from(next(&traces, 2)).unwrap();
    assert_eq!(request["status"], 500);
    assert_eq!(engine["stopped_at"], 6, "{engine}");
    assert_eq!(
        engine["replies"],
        json!([{"ids": [], "finish": "Cancelled", "reused": 0, "again": 0}])
    );
}

#[tokio::test]
async fn responses_resolved_from_what_the_server_holds_or_sealed_trace_their_items_in_plain_text() {
    let (config, _telemetry, traces) = tracing();
    let config = Config {
        sealing_key: Some(SealingKey([7; 32])),
        stamps: Stamps::counted(CREATED),
        ..config
    };
    let server = common::serving("why</think>ok<end></think>a<end></think>b<end>", config);
    let respond = |body: Value| {
        let server = server.clone();
        async move {
            let (status, reply) = post_at(&server, "/v1/responses", body.to_string()).await;
            assert_eq!(status.as_u16(), 200, "{reply}");
            serde_json::from_str::<Value>(&reply).unwrap()
        }
    };
    let ask = |input: Value| json!({"model": "made", "max_output_tokens": 64, "input": input});
    let mut first = ask(json!("hi"));
    first["include"] = json!(["reasoning.encrypted_content"]);
    let response = respond(first).await;
    let [request, _] = <[Value; 2]>::try_from(next(&traces, 2)).unwrap();
    assert!(
        request.get("items").is_none(),
        "nothing held or sealed: {request}"
    );
    let sealed = response["output"][0]["encrypted_content"]
        .as_str()
        .unwrap()
        .to_owned();
    let plain = json!([{"type": "reasoning_text", "text": "why"}]);
    // Going on from it: the held items, its reasoning opened.
    let mut next_turn = ask(json!("more"));
    next_turn["previous_response_id"] = response["id"].clone();
    respond(next_turn).await;
    let [request, _] = <[Value; 2]>::try_from(next(&traces, 2)).unwrap();
    let items = request["items"].as_array().unwrap();
    assert_eq!(items.len(), 4, "{items:?}");
    assert_eq!(items[1]["content"], plain);
    assert!(
        items
            .iter()
            .all(|item| item.get("encrypted_content").is_none()),
        "{items:?}"
    );
    assert_eq!(
        items[3],
        json!({"type": "message", "role": "user", "content": "more"})
    );
    // Sent back sealed: opened the same.
    let input = json!([{"role": "user", "content": "hi"},
        {"type": "reasoning", "summary": [], "encrypted_content": sealed}, response["output"][1].clone(),
        {"role": "user", "content": "more"}]);
    respond(ask(input)).await;
    let [request, _] = <[Value; 2]>::try_from(next(&traces, 2)).unwrap();
    assert_eq!(request["items"][1]["content"], plain);
    assert!(request["items"][1].get("encrypted_content").is_none());
    // The body stays as received.
    assert_eq!(request["body"]["input"][1]["encrypted_content"], sealed);
    // Only reasoning items are opened: a message carrying a stray envelope stays as it came.
    let stray = json!([{"role": "user", "content": "hi", "encrypted_content": sealed}]);
    respond(ask(stray)).await;
    let [request, _] = <[Value; 2]>::try_from(next(&traces, 2)).unwrap();
    assert!(request.get("items").is_none(), "{request}");
}

#[tokio::test]
async fn a_raw_prompt_s_read_stopped_traces_its_ids_seed_and_where_it_stopped() {
    let (config, _telemetry, traces) = tracing();
    let text = script("a<end>");
    let server = router(config, Made::new(), move || {
        Ok(Scripted::new(text).reading_in(3).stopping_after(2))
    })
    .unwrap();
    let prompt = script("a raw prompt");
    let body = json!({"model": "made", "prompt": "a raw prompt", "seed": 7});
    let (status, _) = post_at(&server, "/v1/completions", body.to_string()).await;
    assert_eq!(status.as_u16(), 500);
    let [request, engine] = <[Value; 2]>::try_from(next(&traces, 2)).unwrap();
    assert_eq!(request["endpoint"], "completions");
    assert_eq!(
        (
            &engine["prompt_sha256"],
            &engine["seed"],
            &engine["stopped_at"]
        ),
        (&json!(digest(&prompt)), &json!(7), &json!(6)),
        "{engine}"
    );
    assert_eq!(
        engine["replies"],
        json!([{"ids": [], "finish": "Cancelled", "reused": 0, "again": 0}])
    );
}
