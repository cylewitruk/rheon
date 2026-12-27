//! Responses on the made-up format: the exact response and events, items read into turns as Chat Completions reads messages, chains
//! through held responses, sealed reasoning, every refusal, and a send budget spent mid-stream.

mod common;

use std::{num::NonZeroUsize, sync::mpsc, time::Duration};

use axum::{Router, http::StatusCode};
use common::{CREATED, config, hi, post, post_at, prompt_len, tools};
use futures_util::StreamExt as _;
use rheon_chat::testing::{Made, Scripted, script};
use rheon_serve::{Config, SealingKey, router};
use serde_json::{Value, json};

/// `body` posted to `/v1/responses`.
async fn respond(server: &Router, body: &Value) -> (StatusCode, String) {
    post_at(server, "/v1/responses", body.to_string()).await
}

/// A response's body, which must be 200.
async fn ok(server: &Router, body: &Value) -> Value {
    let (status, reply) = respond(server, body).await;
    assert_eq!(status, StatusCode::OK, "{reply}");
    serde_json::from_str(&reply).unwrap()
}

/// A streamed response's events: each one's name and fields.
fn named(body: &str) -> Vec<(String, Value)> {
    body.split("\n\n")
        .filter_map(|event| {
            let name = event
                .lines()
                .find_map(|line| line.strip_prefix("event: "))?;
            let data = event.lines().find_map(|line| line.strip_prefix("data: "))?;
            Some((name.to_owned(), serde_json::from_str(data).unwrap()))
        })
        .collect()
}

/// A request for `input`, bounded.
fn asking(input: Value) -> Value {
    let mut request = json!({"model": "made", "max_output_tokens": 64});
    request["input"] = input;
    request
}

/// A server whose model wants to write `text` and that tells each prompt it reads, configured by `config`.
fn telling(text: &str, config: Config) -> (Router, mpsc::Receiver<Vec<u32>>) {
    let (prompts, read) = mpsc::channel();
    let script = script(text);
    let server = router(config, Made::new(), move || {
        Ok(Scripted::new(script).telling(prompts))
    })
    .unwrap();
    (server, read)
}

/// A server whose model wants to write `text`.
fn serving(text: &str) -> Router {
    common::serving(text, config())
}

/// The response to `request` of a model that wants to write `text`, whole, from a fresh server; streamed to another, its events
/// must build the same response: each event in sequence, its items as `output_item.done` gives them, the terminal response equal.
async fn both(text: &str, request: &Value) -> Value {
    let whole = ok(&serving(text), request).await;
    let mut streamed = request.clone();
    streamed["stream"] = json!(true);
    let (status, body) = respond(&serving(text), &streamed).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let events = named(&body);
    for (i, (name, event)) in events.iter().enumerate() {
        assert_eq!(
            (&event["type"], &event["sequence_number"]),
            (&json!(name), &json!(i)),
            "{name}"
        );
    }
    let (last, terminal) = events.last().unwrap();
    assert!(
        ["response.completed", "response.incomplete"].contains(&last.as_str()),
        "{last}"
    );
    let done: Vec<&Value> = (events.iter())
        .filter(|(name, _)| name == "response.output_item.done")
        .map(|(_, event)| &event["item"])
        .collect();
    assert_eq!(json!(done), terminal["response"]["output"], "{text}");
    // Each item's text and arguments are its deltas joined.
    for item in &done {
        let joined: String = (events.iter())
            .filter(|(name, event)| {
                [
                    "response.output_text.delta",
                    "response.reasoning_text.delta",
                    "response.function_call_arguments.delta",
                ]
                .contains(&name.as_str())
                    && event["item_id"] == item["id"]
            })
            .map(|(_, event)| event["delta"].as_str().unwrap())
            .collect();
        let whole = match item["type"].as_str() {
            Some("function_call") => &item["arguments"],
            _ => &item["content"][0]["text"],
        };
        assert_eq!(json!(joined), *whole, "{text}: {item}");
    }
    assert_eq!(terminal["response"], whole, "{text}");
    whole
}

/// The response a minimal request gets for a reply of `why` reasoned and `Hello.` said, as the made-up format counts it.
fn minimal(status: &str, output: Value, usage: Value) -> Value {
    let mut response = json!({
        "id": "resp_0",
        "object": "response",
        "created_at": CREATED,
        "status": status,
        "completed_at": if status == "completed" { json!(CREATED) } else { Value::Null },
        "error": null,
        "incomplete_details": null,
        "model": "made",
        "output": null,
        "usage": null,
        "background": false,
        "instructions": null,
        "max_output_tokens": null,
        "max_tool_calls": null,
        "metadata": {},
        "parallel_tool_calls": true,
        "previous_response_id": null,
        "prompt_cache_key": null,
        "reasoning": {"effort": null, "summary": null},
        "safety_identifier": null,
        "store": true,
        "temperature": 0.0,
        "text": {"format": {"type": "text"}},
        "tool_choice": "auto",
        "tools": [],
        "top_logprobs": 0,
        "top_p": 1.0,
        "truncation": "disabled",
        "user": null,
    });
    response["output"] = output;
    response["usage"] = usage;
    response
}

#[tokio::test]
async fn a_minimal_request_s_response_and_its_events_byte_for_byte() {
    let request = json!({"model": "made", "input": "hi"});
    let (status, body) = respond(&serving("why</think>Hello.<end>"), &request).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let prompt = prompt_len(&hi(), &[]);
    let output = json!([
        {"id": "rs_1", "type": "reasoning", "status": "completed", "summary": [],
            "content": [{"type": "reasoning_text", "text": "why"}]},
        {"id": "msg_2", "type": "message", "role": "assistant", "status": "completed",
            "content": [{"type": "output_text", "text": "Hello.", "annotations": [], "logprobs": []}]},
    ]);
    let usage = json!({
        "input_tokens": prompt, "input_tokens_details": {"cached_tokens": 0},
        "output_tokens": 11, "output_tokens_details": {"reasoning_tokens": 4}, "total_tokens": prompt + 11,
    });
    assert_eq!(body, minimal("completed", output, usage).to_string());
    // Streamed: its first event, byte for byte, then the events in order.
    let mut streamed = request.clone();
    streamed["stream"] = json!(true);
    let (status, body) = respond(&serving("why</think>Hello.<end>"), &streamed).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let events = named(&body);
    let mut created = json!({"response": minimal("in_progress", json!([]), Value::Null)});
    created["type"] = json!("response.created");
    created["sequence_number"] = json!(0);
    assert_eq!(events[0].1.to_string(), created.to_string());
    let names: Vec<&str> = events.iter().map(|(name, _)| name.as_str()).collect();
    let item = |part: &str, deltas: usize| {
        let mut names = vec![
            "response.output_item.added".to_owned(),
            "response.content_part.added".to_owned(),
        ];
        names.extend((0..deltas).map(|_| format!("response.{part}.delta")));
        names.extend([
            format!("response.{part}.done"),
            "response.content_part.done".to_owned(),
            "response.output_item.done".to_owned(),
        ]);
        names
    };
    let mut want = vec![
        "response.created".to_owned(),
        "response.in_progress".to_owned(),
    ];
    want.extend(item("reasoning_text", 3));
    want.extend(item("output_text", 6));
    want.push("response.completed".to_owned());
    assert_eq!(names, want);
    assert_eq!(
        events[4].1,
        json!({"item_id": "rs_1", "output_index": 0, "content_index": 0, "delta": "w",
            "type": "response.reasoning_text.delta", "sequence_number": 4})
    );
}

/// A streamed response's body, opened.
async fn open_stream(server: &Router, body: &Value) -> axum::body::BodyDataStream {
    let request = axum::http::Request::post("/v1/responses")
        .header("content-type", "application/json")
        .body(axum::body::Body::from(body.to_string()))
        .unwrap();
    let response = tower::ServiceExt::oneshot(server.clone(), request)
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    response.into_body().into_data_stream()
}

/// A request with the tools offered.
fn with_tools(mut request: Value) -> Value {
    request["tools"] = json!([
        {"type": "function", "name": "find", "parameters": {"type": "object"}},
        {"type": "function", "name": "finder", "parameters": {"type": "object"}},
    ]);
    request
}

/// Each output item's type and status.
fn items(response: &Value) -> Vec<(String, String)> {
    (response["output"].as_array().into_iter().flatten())
        .map(|item| {
            let field = |key: &str| item[key].as_str().unwrap().to_owned();
            (field("type"), field("status"))
        })
        .collect()
}

#[tokio::test]
async fn items_follow_the_runner_s_runs_and_a_cut_marks_what_it_cut() {
    let done = |kind: &str| (kind.to_owned(), "completed".to_owned());
    let cut = |kind: &str| (kind.to_owned(), "incomplete".to_owned());
    let mut limited = asking(json!("hi"));
    // `w h y </think>`, then the limit.
    limited["max_output_tokens"] = json!(4);
    let mut mid_call = with_tools(asking(json!("hi")));
    // `</think>`, `<call>`, `find q=`.
    mid_call["max_output_tokens"] = json!(9);
    let cases = [
        (
            "two reasoning regions with nothing between",
            "a</think><think>b</think>ok<end>",
            asking(json!("hi")),
            "completed",
            vec![done("reasoning"), done("message")],
        ),
        (
            "text, reasoning, text",
            "</think>a<think>b</think>c<end>",
            asking(json!("hi")),
            "completed",
            vec![done("message"), done("reasoning"), done("message")],
        ),
        (
            "a call, then the end",
            "</think><call>find q=1</call><end>",
            with_tools(asking(json!("hi"))),
            "completed",
            vec![done("function_call")],
        ),
        (
            "text, a call, text",
            "</think>a<call>find q=1</call>b<end>",
            with_tools(asking(json!("hi"))),
            "completed",
            vec![done("message"), done("function_call"), done("message")],
        ),
        (
            "the limit right after reasoning closes",
            "why</think>Hello.<end>",
            limited,
            "incomplete",
            vec![done("reasoning")],
        ),
        (
            "a call the limit cuts",
            "</think><call>find q=1</call><end>",
            mid_call,
            "incomplete",
            vec![cut("message")],
        ),
    ];
    for (what, text, request, status, want) in cases {
        let response = both(text, &request).await;
        assert_eq!(
            (response["status"].as_str().unwrap(), items(&response)),
            (status, want),
            "{what}"
        );
    }
    let joined = both("a</think><think>b</think>ok<end>", &asking(json!("hi"))).await;
    assert_eq!(joined["output"][0]["content"][0]["text"], "ab");
    let cut = both("</think><call>find q=1</call><end>", &{
        let mut request = with_tools(asking(json!("hi")));
        request["max_output_tokens"] = json!(9);
        request
    })
    .await;
    assert_eq!(cut["output"][0]["content"][0]["text"], "<call>find q=");
    assert_eq!(
        cut["incomplete_details"],
        json!({"reason": "max_output_tokens"})
    );
}

#[tokio::test]
async fn a_call_s_numbers_are_the_ones_written() {
    let text = "</think><call>find a=99999999999999999999 b=[907.3038322028689,-9223372036854775808]</call><end>";
    let mut request = with_tools(asking(json!("hi")));
    request["max_output_tokens"] = json!(256);
    let reply = both(text, &request).await;
    assert_eq!(
        reply["output"][0]["arguments"],
        r#"{"a": "99999999999999999999", "b": [907.3038322028689, -9223372036854775808]}"#
    );
}

#[tokio::test]
async fn a_call_s_item_and_log_probabilities_of_visible_text() {
    let response = both(
        "</think><call>find q=1</call><end>",
        &with_tools(asking(json!("hi"))),
    )
    .await;
    assert_eq!(
        response["output"][0],
        json!({"id": "fc_1", "type": "function_call", "status": "completed", "call_id": "call_2", "name": "find",
            "arguments": "{\"q\": 1}"})
    );
    let mut scored = asking(json!("hi"));
    scored["include"] = json!(["message.output_text.logprobs"]);
    scored["top_logprobs"] = json!(1);
    let response = both("</think>hi<end>", &scored).await;
    // `</think>` is the 0th pick; `h` and `i` the 1st and 2nd, at `-k / 4`.
    let entry = |token: u8, logprob: f64| {
        let likely =
            json!({"token": char::from(token).to_string(), "bytes": [token], "logprob": logprob});
        let mut entry = likely.clone();
        entry["top_logprobs"] = json!([likely]);
        entry
    };
    assert_eq!(
        response["output"][0]["content"][0]["logprobs"],
        json!([entry(b'h', -0.25), entry(b'i', -0.5)])
    );
    assert_eq!(response["top_logprobs"], 1);
    // Settings echoed as given.
    let mut given = asking(json!("hi"));
    given["temperature"] = json!(0);
    given["top_p"] = json!(0.4);
    let response = ok(&serving("</think>ok<end>"), &given).await;
    assert_eq!(
        (&response["temperature"], &response["top_p"]),
        (&json!(0), &json!(0.4))
    );
}

/// The ids the made-up format's server read for its last prompt.
fn last(read: &mpsc::Receiver<Vec<u32>>) -> Vec<u32> {
    read.try_iter().last().expect("no prompt read")
}

#[tokio::test]
async fn items_read_into_the_turns_chat_completions_reads_from_messages() {
    let (server, read) = telling("</think>ok<end></think>ok<end>", config());
    let items = json!([
        {"type": "message", "role": "developer", "content": "be brief"},
        {"role": "user", "content": [{"type": "input_text", "text": "find x"}]},
        {"type": "reasoning", "summary": [], "content": [{"type": "reasoning_text", "text": "look"}]},
        {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Looking."}]},
        {"type": "function_call", "call_id": "c1", "name": "find", "arguments": "{\"q\": \"x\"}"},
        {"type": "function_call", "call_id": "c2", "name": "finder", "arguments": "{\"q\": \"y\"}"},
        {"type": "function_call_output", "call_id": "c2", "output": "two"},
        {"type": "function_call_output", "call_id": "c1", "output": [{"type": "input_text", "text": "one"}]},
    ]);
    ok(&server, &with_tools(asking(items))).await;
    let messages = json!([
        {"role": "developer", "content": "be brief"},
        {"role": "user", "content": [{"type": "text", "text": "find x"}]},
        {"role": "assistant", "reasoning_content": "look", "content": "Looking.", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "find", "arguments": "{\"q\": \"x\"}"}},
            {"id": "c2", "type": "function", "function": {"name": "finder", "arguments": "{\"q\": \"y\"}"}},
        ]},
        {"role": "tool", "tool_call_id": "c2", "content": "two"},
        {"role": "tool", "tool_call_id": "c1", "content": [{"type": "text", "text": "one"}]},
    ]);
    let responses = last(&read);
    let mut chat = json!({"model": "made", "messages": messages, "max_completion_tokens": 64});
    chat["tools"] = Value::Array(tools());
    let (status, body) = post(&server, &chat).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(responses, last(&read));
}

#[tokio::test]
async fn a_chain_of_held_responses_reads_as_its_whole_history() {
    let text =
        "a</think>one<end>b</think>two<end>c</think>three<end>d</think>four<end>e</think>five<end>";
    let (server, read) = telling(text, config());
    let mut first = asking(json!("hi"));
    first["instructions"] = json!("old");
    let first = ok(&server, &first).await;
    let mut second = asking(json!("more"));
    second["previous_response_id"] = first["id"].clone();
    second["instructions"] = json!("new");
    let second = ok(&server, &second).await;
    let mut third = asking(json!("again"));
    third["previous_response_id"] = second["id"].clone();
    let third_response = ok(&server, &third).await;
    let chained = last(&read);
    // The same, sent whole: the earlier instructions aren't carried; each response's output items are.
    let mut history: Vec<Value> = vec![json!({"type": "message", "role": "user", "content": "hi"})];
    history.extend(first["output"].as_array().unwrap().iter().cloned());
    history.push(json!({"type": "message", "role": "user", "content": "more"}));
    history.extend(second["output"].as_array().unwrap().iter().cloned());
    history.push(json!({"type": "message", "role": "user", "content": "again"}));
    ok(&server, &asking(Value::Array(history.clone()))).await;
    assert_eq!(chained, last(&read));
    assert_eq!(third_response["previous_response_id"], second["id"]);
    // A branch from the first response reads its history, not the second's.
    let mut branch = asking(json!("other"));
    branch["previous_response_id"] = first["id"].clone();
    ok(&server, &branch).await;
    let branched = last(&read);
    let mut sent: Vec<Value> = vec![json!({"type": "message", "role": "user", "content": "hi"})];
    sent.extend(first["output"].as_array().unwrap().iter().cloned());
    sent.push(json!({"type": "message", "role": "user", "content": "other"}));
    ok(&server, &asking(Value::Array(sent))).await;
    assert_eq!(branched, last(&read));
}

#[tokio::test]
async fn held_responses_go_on_at_once_after_a_drop_and_without_being_held() {
    // With one held, a chain goes on after its parent is dropped: the child holds the whole history.
    let config = Config {
        held: 1,
        ..config()
    };
    let (server, read) = telling(
        "a</think><call>find q=1</call><end>b</think>two<end>c</think>three<end>d</think>four<end>",
        config,
    );
    let mut streamed = with_tools(asking(json!("hi")));
    streamed["stream"] = json!(true);
    // Read up to the terminal event, and no further, before going on.
    let mut body = open_stream(&server, &streamed).await;
    let mut text = String::new();
    while !text.contains("event: response.completed") || !text.ends_with("\n\n") {
        text.push_str(std::str::from_utf8(&body.next().await.unwrap().unwrap()).unwrap());
    }
    let parent = named(&text).last().unwrap().1["response"].clone();
    let call_id = parent["output"][1]["call_id"].clone();
    // At once from its terminal event; `store: false`, other tools, a result for the parent's call.
    let mut child =
        asking(json!([{"type": "function_call_output", "call_id": call_id, "output": "found"}]));
    child["previous_response_id"] = parent["id"].clone();
    child["store"] = json!(false);
    child["instructions"] = json!("only these");
    child["tools"] =
        json!([{"type": "function", "name": "other", "parameters": {"type": "object"}}]);
    let unheld = ok(&server, &child).await;
    let read_child = last(&read);
    let mut whole: Vec<Value> = vec![json!({"type": "message", "role": "user", "content": "hi"})];
    whole.extend(parent["output"].as_array().unwrap().iter().cloned());
    whole.push(json!({"type": "function_call_output", "call_id": call_id, "output": "found"}));
    let mut explicit = asking(Value::Array(whole));
    explicit["instructions"] = child["instructions"].clone();
    explicit["tools"] = child["tools"].clone();
    explicit["store"] = json!(false);
    ok(&server, &explicit).await;
    assert_eq!(read_child, last(&read));
    // Not held: going on from it is refused.
    let mut after = asking(json!("next"));
    after["previous_response_id"] = unheld["id"].clone();
    let (status, body) = respond(&server, &after).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    // A held child drops its parent, and still goes on.
    let mut held_child = asking(json!("more"));
    held_child["previous_response_id"] = parent["id"].clone();
    let held_child = ok(&server, &held_child).await;
    let mut gone = asking(json!("x"));
    gone["previous_response_id"] = parent["id"].clone();
    let (status, body) = respond(&server, &gone).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert_eq!(
        serde_json::from_str::<Value>(&body).unwrap()["error"]["param"],
        "previous_response_id"
    );
    let mut on = asking(json!("on"));
    on["previous_response_id"] = held_child["id"].clone();
    ok(&server, &on).await;
}

#[tokio::test]
async fn sealed_reasoning_reads_back_as_its_text_and_only_under_its_key_and_model() {
    let sealing = |key: u8, model: &str| Config {
        sealing_key: Some(SealingKey([key; 32])),
        ..Config::new(model)
    };
    let (server, read) = telling(
        "why</think>ok<end></think>a<end></think>b<end>",
        Config {
            stamps: rheon_serve::Stamps::counted(CREATED),
            ..sealing(7, "made")
        },
    );
    let mut request = asking(json!("hi"));
    request["include"] = json!(["reasoning.encrypted_content"]);
    request["store"] = json!(false);
    let response = ok(&server, &request).await;
    let reasoning = response["output"][0].clone();
    let sealed = reasoning["encrypted_content"].as_str().unwrap().to_owned();
    // Sent back sealed and in plain text, it reads the same.
    let turn = |item: Value| {
        json!([{"role": "user", "content": "hi"}, item, response["output"][1].clone(),
            {"role": "user", "content": "more"}])
    };
    ok(
        &server,
        &asking(turn(
            json!({"type": "reasoning", "summary": [], "encrypted_content": sealed}),
        )),
    )
    .await;
    let from_sealed = last(&read);
    ok(
        &server,
        &asking(turn(
            json!({"type": "reasoning", "summary": [], "content": reasoning["content"]}),
        )),
    )
    .await;
    assert_eq!(from_sealed, last(&read));
    // Under another key, or for another model, it doesn't open.
    for config in [sealing(8, "made"), sealing(7, "other")] {
        let model = config.model.clone();
        let server = router(config, Made::new(), || {
            Ok(Scripted::new(script("</think>ok<end>")))
        })
        .unwrap();
        let mut request = asking(turn(
            json!({"type": "reasoning", "summary": [], "encrypted_content": sealed}),
        ));
        request["model"] = json!(model);
        let (status, body) = respond(&server, &request).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
        assert_eq!(
            serde_json::from_str::<Value>(&body).unwrap()["error"]["param"],
            "input[1].encrypted_content"
        );
    }
}

/// Each refusal: what it is, how it changes a plain request (null removes a field), its status and the field it names.
const REFUSALS: &[(&str, &str, u16, &str)] = &[
    (
        "an unknown model",
        r#"{"model": "other", "input": "hi"}"#,
        404,
        "model",
    ),
    ("no input", r#"{"input": null}"#, 400, "input"),
    ("background", r#"{"background": true}"#, 400, "background"),
    (
        "a conversation",
        r#"{"conversation": "c"}"#,
        400,
        "conversation",
    ),
    ("a prompt", r#"{"prompt": {"id": "p"}}"#, 400, "prompt"),
    (
        "context management",
        r#"{"context_management": []}"#,
        400,
        "context_management",
    ),
    (
        "a JSON format",
        r#"{"text": {"format": {"type": "json_object"}}}"#,
        400,
        "text.format",
    ),
    (
        "verbosity",
        r#"{"text": {"verbosity": "low"}}"#,
        400,
        "text.verbosity",
    ),
    (
        "auto truncation",
        r#"{"truncation": "auto"}"#,
        400,
        "truncation",
    ),
    (
        "a summary",
        r#"{"reasoning": {"summary": "concise"}}"#,
        400,
        "reasoning.summary",
    ),
    (
        "another include",
        r#"{"include": ["file_search_call.results"]}"#,
        400,
        "include",
    ),
    (
        "a strict tool",
        r#"{"tools": [{"type": "function", "name": "f", "strict": true}]}"#,
        400,
        "tools[0].strict",
    ),
    (
        "a hosted tool",
        r#"{"tools": [{"type": "web_search"}]}"#,
        400,
        "tools[0].type",
    ),
    (
        "too many alternatives",
        r#"{"top_logprobs": 21}"#,
        400,
        "top_logprobs",
    ),
    (
        "stream options without a stream",
        r#"{"stream_options": {}}"#,
        400,
        "stream_options",
    ),
    (
        "a response not held",
        r#"{"previous_response_id": "resp_x"}"#,
        400,
        "previous_response_id",
    ),
    (
        "an item reference",
        r#"{"input": [{"type": "item_reference", "id": "x"}]}"#,
        400,
        "input[0].type",
    ),
    (
        "an image",
        r#"{"input": [{"role": "user", "content": [{"type": "input_image", "image_url": "u"}]}]}"#,
        400,
        "input[0].content[0].type",
    ),
    (
        "a result with no call",
        r#"{"input": [{"type": "function_call_output", "call_id": "c", "output": "x"}]}"#,
        400,
        "input[0].call_id",
    ),
    (
        "a result for a later call",
        r#"{"input": [{"type": "function_call_output", "call_id": "c", "output": "x"}, {"type": "function_call", "call_id": "c", "name": "find", "arguments": "{}"}]}"#,
        400,
        "input[0].call_id",
    ),
    (
        "a phase it doesn't know",
        r#"{"input": [{"type": "message", "role": "assistant", "phase": "draft", "content": "x"}]}"#,
        400,
        "input[0].phase",
    ),
    (
        "metadata that isn't strings",
        r#"{"metadata": {"x": 1}}"#,
        400,
        "metadata",
    ),
    ("a user that isn't a string", r#"{"user": 1}"#, 400, "user"),
    (
        "a tool description that isn't a string",
        r#"{"tools": [{"type": "function", "name": "f", "description": 7}]}"#,
        400,
        "tools[0].description",
    ),
    (
        "an output part rheon doesn't take",
        r#"{"input": [{"type": "function_call", "call_id": "c", "name": "find", "arguments": "{}"}, {"type": "function_call_output", "call_id": "c", "output": [{"type": "input_image", "image_url": "u"}]}]}"#,
        400,
        "input[1].output[0].type",
    ),
    (
        "reasoning that doesn't open",
        r#"{"input": [{"type": "reasoning", "summary": [], "encrypted_content": "AAAA"}]}"#,
        400,
        "input[0].encrypted_content",
    ),
];

#[tokio::test]
async fn refusals_name_their_field_before_the_engine_runs() {
    let server = serving("</think>ok<end>");
    for &(what, change, status, param) in REFUSALS {
        let change: Value = serde_json::from_str(change).unwrap();
        let mut request = asking(json!("hi"));
        for (key, value) in change.as_object().unwrap() {
            // Null removes the field.
            if value.is_null() {
                request.as_object_mut().unwrap().remove(key);
            } else {
                request[key] = value.clone();
            }
        }
        let (got, body) = respond(&server, &request).await;
        let error = &serde_json::from_str::<Value>(&body).unwrap()["error"];
        assert_eq!(
            (got.as_u16(), error["param"].as_str()),
            (status, Some(param)),
            "{what}: {body}"
        );
    }
    // None reached the engine: the script's first reply is still there.
    let response = ok(&server, &asking(json!("hi"))).await;
    assert_eq!(response["output"][0]["content"][0]["text"], "ok");
}

#[tokio::test]
async fn a_send_budget_spent_mid_stream_fails_with_what_was_sent() {
    let config = Config {
        buffer: NonZeroUsize::new(1).unwrap(),
        send_budget: Some(Duration::from_millis(50)),
        ..config()
    };
    let server = common::serving(&format!("</think>{}<end>", "x".repeat(40)), config);
    let mut request = asking(json!("hi"));
    request["stream"] = json!(true);
    let mut body = open_stream(&server, &request).await;
    let mut text = String::new();
    // Read up to the first text delta, then stop reading past the budget.
    while !text.contains("response.output_text.delta") {
        text.push_str(std::str::from_utf8(&body.next().await.unwrap().unwrap()).unwrap());
    }
    tokio::time::sleep(Duration::from_millis(300)).await;
    while let Some(frame) = tokio::time::timeout(Duration::from_secs(10), body.next())
        .await
        .unwrap()
    {
        text.push_str(std::str::from_utf8(&frame.unwrap()).unwrap());
    }
    let events = named(&text);
    let (last, failed) = events.last().unwrap();
    assert_eq!(last, "response.failed", "{events:?}");
    let response = &failed["response"];
    assert_eq!(
        (
            &response["status"],
            &response["error"]["code"],
            &response["usage"]
        ),
        (&json!("failed"), &json!("server_error"), &Value::Null)
    );
    // Its output is the message as far as it was sent, incomplete.
    let sent: String = (events.iter())
        .filter(|(name, _)| name == "response.output_text.delta")
        .map(|(_, event)| event["delta"].as_str().unwrap())
        .collect();
    assert_eq!(
        items(response),
        [("message".to_owned(), "incomplete".to_owned())]
    );
    assert_eq!(response["output"][0]["content"][0]["text"], json!(sent));

    // The engine took the next request, which has no reply to make: what ends it always finds room, so it spends none of the budget.
    let mut replyless = asking(json!("hi"));
    replyless["max_output_tokens"] = json!(0);
    ok(&server, &replyless).await;
}

#[tokio::test]
async fn auto_without_tools_is_as_omitted_and_calls_nothing() {
    let markup = "</think><call>find q=1</call><end>";
    for tools in [None, Some(json!([]))] {
        for choice in [None, Some(json!("auto"))] {
            let mut request = asking(json!("hi"));
            if let Some(tools) = &tools {
                request["tools"] = tools.clone();
            }
            if let Some(choice) = &choice {
                request["tool_choice"] = choice.clone();
            }
            let response = both(markup, &request).await;
            let case = format!("tools {tools:?}, tool_choice {choice:?}");
            assert_eq!(response["tool_choice"], "auto", "{case}");
            assert_eq!(
                items(&response),
                [("message".to_owned(), "completed".to_owned())],
                "{case}"
            );
            let text = &response["output"][0]["content"][0]["text"];
            assert_eq!(text, "<call>find q=1</call>", "{case}");
        }
    }

    // A call can't be required, nor a function named, without tools.
    let choices = [
        json!("required"),
        json!({"type": "function", "name": "find"}),
    ];
    for (tools, choice) in [None, Some(json!([]))]
        .into_iter()
        .flat_map(|tools| choices.clone().map(|choice| (tools.clone(), choice)))
    {
        let mut request = asking(json!("hi"));
        if let Some(tools) = tools {
            request["tools"] = tools;
        }
        request["tool_choice"] = choice;
        let (status, body) = respond(&serving(markup), &request).await;
        let error = &serde_json::from_str::<Value>(&body).unwrap()["error"];
        assert_eq!(
            (status, error["param"].as_str()),
            (StatusCode::BAD_REQUEST, Some("tool_choice")),
            "{body}"
        );
    }
}

#[tokio::test]
async fn each_tool_choice_and_how_a_reply_with_calls_ends() {
    let choosing = |choice: Value| {
        let mut request = with_tools(asking(json!("hi")));
        request["tool_choice"] = choice;
        request
    };
    let calls = |response: &Value| -> Vec<(String, String)> {
        (response["output"].as_array().into_iter().flatten())
            .filter(|item| item["type"] == "function_call")
            .map(|item| {
                (
                    item["name"].as_str().unwrap().to_owned(),
                    item["arguments"].as_str().unwrap().to_owned(),
                )
            })
            .collect()
    };
    let find = || vec![("find".to_owned(), "{\"q\": 1}".to_owned())];
    let finder = || vec![("finder".to_owned(), "{\"q\": 1}".to_owned())];
    let calls_find = "</think><call>find q=1</call><end>";
    let calls_finder = "</think><call>finder q=1</call><end>";
    let answers = "think</think>no call<end>";
    let named = json!({"type": "function", "name": "finder"});
    let allowed = |mode: &str| json!({"type": "allowed_tools", "mode": mode, "tools": [{"type": "function", "name": "finder"}]});
    assert_eq!(
        calls(&both(calls_find, &choosing(json!("auto"))).await),
        find()
    );
    assert_eq!(calls(&both(calls_find, &choosing(json!("none"))).await), []);
    let required = calls(&both(answers, &choosing(json!("required"))).await);
    assert!(
        required.len() == 1 && ["find", "finder"].contains(&required[0].0.as_str()),
        "{required:?}"
    );
    assert_eq!(
        calls(&both(calls_finder, &choosing(named.clone())).await),
        finder()
    );
    let held_to = calls(&both(calls_find, &choosing(named)).await);
    assert!(
        held_to.len() == 1 && held_to[0].0 == "finder",
        "{held_to:?}"
    );
    let allowed_required = calls(&both(answers, &choosing(allowed("required"))).await);
    assert!(
        allowed_required.len() == 1 && allowed_required[0].0 == "finder",
        "{allowed_required:?}"
    );
    assert_eq!(
        calls(&both(calls_finder, &choosing(allowed("auto"))).await),
        finder()
    );
    assert!(
        calls(&both(calls_find, &choosing(allowed("auto"))).await)
            .iter()
            .all(|(name, _)| name != "find")
    );
    // Without parallel calls, a first call closing on the limit's last id: completed, with that call.
    // `</think>` 1, `<call>` 1, `find q=1` 8, `</call>` 1.
    let mut first = with_tools(asking(json!("hi")));
    first["parallel_tool_calls"] = json!(false);
    first["max_output_tokens"] = json!(11);
    let response = both(
        "</think><call>find q=1</call><call>finder q=2</call><end>",
        &first,
    )
    .await;
    assert_eq!(
        (response["status"].as_str(), calls(&response)),
        (Some("completed"), find())
    );
    // Several calls, then one the limit cuts: each closed call an item, the cut one text, incomplete.
    let mut several = with_tools(asking(json!("hi")));
    several["max_output_tokens"] = json!(30);
    let response = both(
        "</think><call>find q=1</call><call>finder q=2</call><call>find q=",
        &several,
    )
    .await;
    assert_eq!(
        items(&response),
        [
            ("function_call".to_owned(), "completed".to_owned()),
            ("function_call".to_owned(), "completed".to_owned()),
            ("message".to_owned(), "incomplete".to_owned())
        ]
    );
    // 30 ids: `</think>`, two calls of 11 and 12, then `<call>find q`.
    assert_eq!(response["output"][2]["content"][0]["text"], "<call>find q");
}
