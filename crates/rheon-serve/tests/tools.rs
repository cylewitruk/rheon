//! Tool calls and reasoning over several turns on the made-up format: each way a reply with calls can end and each tool choice,
//! whole and streamed alike, unsolicited call markup as text, and a call, its result and the next reply.

mod common;

use axum::http::StatusCode;
use std::sync::mpsc;

use common::{
    asking, assembled, both, config, events_of, hi, hi_message, post, serving, streamed, tools,
    with_tools,
};
use rheon_chat::testing::{Made, Scripted, script, tokens};
use rheon_chat::{Conversation, Format as _, Settings};
use rheon_serve::router;
use serde_json::{Value, json};

/// A choice's calls, by name and arguments.
fn calls_of(choice: &Value) -> Vec<(String, String)> {
    (choice["message"]["tool_calls"]
        .as_array()
        .into_iter()
        .flatten())
    .map(|call| {
        let function = &call["function"];
        let text = |key: &str| function[key].as_str().unwrap().to_owned();
        (text("name"), text("arguments"))
    })
    .collect()
}

/// A choice's content, the names of its calls, and its finish reason.
fn shown(reply: &Value) -> (Value, Vec<String>, Value) {
    let choice = &reply["choices"][0];
    let names = calls_of(choice).into_iter().map(|(name, _)| name).collect();
    (
        choice["message"]["content"].clone(),
        names,
        choice["finish_reason"].clone(),
    )
}

#[tokio::test]
async fn each_way_a_reply_with_calls_ends_is_its_finish_reason() {
    let find = || vec!["find".to_owned()];
    // `</think>` 1, `<call>` 1, `find q=1` 8, `</call>` 1, `<call>` 1, `find q=` 7.
    let mut cut = with_tools(asking(&hi()));
    cut["max_completion_tokens"] = json!(19);
    let mut stopped = with_tools(asking(&hi()));
    stopped["stop"] = json!(["STOP"]);
    let mut first = with_tools(asking(&hi()));
    first["parallel_tool_calls"] = json!(false);
    first["max_completion_tokens"] = json!(11);
    let cases = [
        (
            "a call, then the end",
            "</think><call>find q=1</call><end>",
            with_tools(asking(&hi())),
            (Value::Null, find(), json!("tool_calls")),
        ),
        (
            "a call, then text",
            "</think><call>find q=1</call>done<end>",
            with_tools(asking(&hi())),
            (json!("done"), find(), json!("tool_calls")),
        ),
        (
            "a closed call, a partial one and the limit",
            "</think><call>find q=1</call><call>find q=2</call><end>",
            cut,
            (json!("<call>find q="), find(), json!("length")),
        ),
        (
            "a partial call cut by the end",
            "</think><call>find q=<end>",
            with_tools(asking(&hi())),
            (json!("<call>find q="), Vec::new(), json!("stop")),
        ),
        (
            "a closed call, then text matching a stop string",
            "</think><call>find q=1</call>ok STOP more<end>",
            stopped,
            (json!("ok "), find(), json!("stop")),
        ),
        (
            "without parallel calls, a first call closing on the limit's last id",
            "</think><call>find q=1</call><call>find q=2</call><end>",
            first,
            (Value::Null, find(), json!("tool_calls")),
        ),
    ];
    for (what, text, request, want) in cases {
        assert_eq!(shown(&both(text, &request).await), want, "{what}");
    }
}

#[tokio::test]
async fn a_call_s_numbers_are_the_ones_written() {
    let mut request = with_tools(asking(&hi()));
    request["max_completion_tokens"] = json!(256);
    // The largest integer held, one past it, alone and inside a list, one that is text, and a float of 16 digits.
    let text = "</think><call>find a=18446744073709551615 b=18446744073709551616 c=[1,-9223372036854775809] \
                d=\"99999999999999999999\" e=907.3038322028689</call><end>";
    let reply = both(text, &request).await;
    let arguments = r#"{"a": 18446744073709551615, "b": "18446744073709551616", "c": "[1,-9223372036854775809]", "d": "99999999999999999999", "e": 907.3038322028689}"#;
    assert_eq!(
        calls_of(&reply["choices"][0]),
        [("find".to_owned(), arguments.to_owned())]
    );
}

#[tokio::test]
async fn call_markup_with_no_tools_offered_stays_text() {
    // A history with a call and its result, and no tools offered now.
    let call = json!({"id": "call_7", "type": "function", "function": {"name": "find", "arguments": "{\"q\": 1}"}});
    let history = [
        hi_message(),
        json!({"role": "assistant", "content": null, "tool_calls": [call]}),
        json!({"role": "tool", "tool_call_id": "call_7", "content": "found"}),
    ];
    for parallel in [true, false] {
        let mut request = asking(&history);
        request["parallel_tool_calls"] = json!(parallel);
        let reply = both("</think><call>find q=1</call>after<end>", &request).await;
        assert_eq!(
            shown(&reply),
            (
                json!("<call>find q=1</call>after"),
                Vec::new(),
                json!("stop")
            ),
            "parallel calls {parallel}"
        );
    }
}

/// What a tool choice must give.
enum Want {
    /// Exactly these calls, by name and arguments.
    Calls(&'static [(&'static str, &'static str)]),
    /// One call, to one of these names; the arguments are the model's, written under the name it was held to.
    OneOf(&'static [&'static str]),
    /// No call, and this text.
    Text(&'static str),
    /// No call to this name; text alone will do.
    Never(&'static str),
}

#[tokio::test]
async fn each_tool_choice_holds() {
    let choosing = |choice: Value| {
        let mut request = with_tools(asking(&hi()));
        request["tool_choice"] = choice;
        request
    };
    let allowed = |mode: &str| {
        json!({"type": "allowed_tools", "allowed_tools": {
            "mode": mode, "tools": [{"type": "function", "function": {"name": "finder"}}],
        }})
    };
    let calls_find = "</think><call>find q=1</call><end>";
    let calls_finder = "</think><call>finder q=1</call><end>";
    let answers = "think</think>no call<end>";
    let named = json!({"type": "function", "function": {"name": "finder"}});
    let cases = [
        (
            "auto, a call",
            json!("auto"),
            calls_find,
            Want::Calls(&[("find", "{\"q\": 1}")]),
        ),
        ("auto, text", json!("auto"), answers, Want::Text("no call")),
        (
            "none",
            json!("none"),
            calls_find,
            Want::Text("</call>find q=1</call>"),
        ),
        (
            "required",
            json!("required"),
            answers,
            Want::OneOf(&["find", "finder"]),
        ),
        (
            "named, its call",
            named.clone(),
            calls_finder,
            Want::Calls(&[("finder", "{\"q\": 1}")]),
        ),
        (
            "named, another wanted",
            named,
            calls_find,
            Want::OneOf(&["finder"]),
        ),
        (
            "allowed, required",
            allowed("required"),
            answers,
            Want::OneOf(&["finder"]),
        ),
        (
            "allowed, auto, an allowed call",
            allowed("auto"),
            calls_finder,
            Want::Calls(&[("finder", "{\"q\": 1}")]),
        ),
        (
            "allowed, auto, another wanted",
            allowed("auto"),
            calls_find,
            Want::Never("find"),
        ),
        (
            "allowed, auto, text",
            allowed("auto"),
            answers,
            Want::Text("no call"),
        ),
    ];
    for (what, choice, text, want) in cases {
        want.check(what, &both(text, &choosing(choice)).await["choices"][0]);
    }
}

impl Want {
    /// Asserts `choice` gives what it should, as `what`.
    fn check(&self, what: &str, choice: &Value) {
        let calls = calls_of(choice);
        let finish = &choice["finish_reason"];
        match self {
            Self::Calls(want) => {
                let want: Vec<(String, String)> = (want.iter())
                    .map(|(name, arguments)| ((*name).to_owned(), (*arguments).to_owned()))
                    .collect();
                assert_eq!(
                    (&calls, finish.as_str()),
                    (&want, Some("tool_calls")),
                    "{what}"
                );
            }
            Self::OneOf(permitted) => assert!(
                calls.len() == 1
                    && permitted.contains(&calls[0].0.as_str())
                    && finish == "tool_calls",
                "{what}: {calls:?} {finish}"
            ),
            Self::Never(name) => assert!(
                calls.iter().all(|(called, _)| called != name),
                "{what}: {calls:?}"
            ),
            Self::Text(text) => assert_eq!(
                (calls.len(), &choice["message"]["content"], finish.as_str()),
                (0, &json!(text), Some("stop")),
                "{what}"
            ),
        }
    }
}

#[tokio::test]
async fn two_calls_stream_with_their_own_indices_and_ids() {
    let (status, body) = post(
        &serving(
            "</think><call>find q=1</call><call>finder q=2</call><end>",
            config(),
        ),
        &streamed(&with_tools(asking(&hi()))),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let deltas: Vec<Value> = events_of(&body)
        .iter()
        .filter_map(|data| serde_json::from_str::<Value>(data).ok())
        .filter_map(|chunk| chunk["choices"].get(0).cloned())
        .collect();
    let calls: Vec<&Value> = deltas
        .iter()
        .flat_map(|choice| {
            choice["delta"]["tool_calls"]
                .as_array()
                .into_iter()
                .flatten()
        })
        .collect();
    let call = |index: u32, id: &str, name: &str, arguments: &str| json!({"index": index, "id": id, "type": "function", "function": {"name": name, "arguments": arguments}});
    assert_eq!(
        calls,
        [
            &call(0, "call_1", "find", "{\"q\": 1}"),
            &call(1, "call_2", "finder", "{\"q\": 2}")
        ]
    );
    assert_eq!(deltas.last().unwrap()["finish_reason"], "tool_calls");
}

#[tokio::test]
async fn a_call_its_result_with_the_same_id_and_the_next_reply() {
    for stream in [false, true] {
        // One server, so the model goes on with its script: a call with its reasoning, then, given the result, an answer.
        let (prompts, read) = mpsc::channel();
        let script =
            script("look it up</think><call>find q=1</call><end></think>It is found.<end>");
        let server = router(config(), Made::new(), move || {
            Ok(Scripted::new(script).telling(prompts))
        })
        .unwrap();
        let ask = |messages: &[Value]| {
            let request = with_tools(asking(messages));
            if stream { streamed(&request) } else { request }
        };
        let reply = |body: &str| {
            if stream {
                let (choices, _) = assembled(&events_of(body));
                json!({"choices": choices})
            } else {
                serde_json::from_str::<Value>(body).unwrap()
            }
        };
        let (status, body) = post(&server, &ask(&hi())).await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let message = reply(&body)["choices"][0]["message"].clone();
        assert_eq!(
            message["reasoning_content"], "look it up",
            "stream {stream}"
        );
        let id = message["tool_calls"][0]["id"].as_str().unwrap().to_owned();
        // The turn goes back as it came, reasoning included, and the result names its call.
        let history = [
            hi_message(),
            message,
            json!({"role": "tool", "tool_call_id": id, "content": "found"}),
        ];
        let (status, body) = post(&server, &ask(&history)).await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let next = reply(&body);
        assert_eq!(
            (
                &next["choices"][0]["message"]["content"],
                &next["choices"][0]["finish_reason"]
            ),
            (&json!("It is found."), &json!("stop")),
            "stream {stream}"
        );
        // What the engine read is the whole history, encoded: the call's id twice, its reasoning, its result.
        let prompts: Vec<Vec<u32>> = read.try_iter().collect();
        assert_eq!(prompts.len(), 2, "stream {stream}");
        assert_eq!(prompts[1], encoded(&history), "stream {stream}");
        let text = tokens().decode(&prompts[1]);
        for part in ["call_1", "look it up", "found"] {
            assert!(text.contains(part), "stream {stream}: {part} not in {text}");
        }
        assert_eq!(text.matches("call_1").count(), 2, "stream {stream}: {text}");
    }
}

/// The ids the made-up format encodes `messages` to, with the tools offered.
fn encoded(messages: &[Value]) -> Vec<u32> {
    let conversation = Conversation::from_openai(messages, &tools()).unwrap();
    Made::new()
        .encode(&conversation, &Settings::default())
        .unwrap()
        .ids
}
