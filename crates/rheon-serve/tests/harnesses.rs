//! Requests that pinned agent harnesses sent to the server, each read and answered: Codex CLI 0.171.0 over Responses, Pi 0.73.1
//! and mini-swe-agent 2.4.6 (through `LiteLLM` 1.112.3) over Chat Completions; each harness's first request and, where its tool output
//! holds nothing private, the follow-up carrying the first tool result. Paths, the user's name, generated
//! ids, times and the host's details are replaced; the rest is as sent.

mod common;

use common::{events_of, post_at, serving, traced};
use rheon_serve::Config;
use serde_json::Value;

/// The fixture `name`, as sent.
fn fixture(name: &str) -> String {
    let path = format!("{}/tests/harnesses/{name}.json", env!("CARGO_MANIFEST_DIR"));
    std::fs::read_to_string(&path).unwrap_or_else(|error| panic!("{path}: {error}"))
}

/// The status, the last event (or the whole body) and the telemetry line of the fixture `name` posted to `path`, on a server that
/// serves the made-up model as the harnesses' `qwen4`.
async fn answered(name: &str, path: &str) -> (u16, Value, Value) {
    let (config, lines) = traced();
    let config = Config {
        aliases: vec!["qwen4".to_owned()],
        ..config
    };
    let server = serving("<think>looking</think>Done.", config);
    let (status, body) = post_at(&server, path, fixture(name)).await;
    let line = lines.recv_timeout(common::WAIT).unwrap();
    let last = match events_of(&body).last() {
        Some(data) if data == "[DONE]" => Value::String(data.clone()),
        Some(data) => serde_json::from_str(data).unwrap(),
        None => serde_json::from_str(&body).unwrap(),
    };
    (status.as_u16(), last, line)
}

#[tokio::test]
async fn codex_cli_first_request_and_tool_result_are_answered() {
    for name in ["codex-first", "codex-result"] {
        let (status, last, line) = answered(name, "/v1/responses").await;
        assert_eq!(status, 200, "{name}: {last}");
        assert_eq!(last["type"], "response.completed", "{name}");
        assert_eq!(
            line["unknown"],
            serde_json::json!(["client_metadata"]),
            "{name}"
        );
    }
}

#[tokio::test]
async fn pi_first_request_and_tool_result_are_answered() {
    for name in ["pi-first", "pi-result"] {
        let (status, last, line) = answered(name, "/v1/chat/completions").await;
        assert_eq!(status, 200, "{name}: {last}");
        assert_eq!(last, "[DONE]", "{name}");
        assert_eq!(line["unknown"], serde_json::json!([]), "{name}");
    }
}

#[tokio::test]
async fn mini_swe_agent_first_request_is_answered() {
    let (status, last, line) = answered("mini-first", "/v1/chat/completions").await;
    assert_eq!(status, 200, "{last}");
    assert_eq!(last["choices"][0]["finish_reason"], "stop");
    assert_eq!(line["unknown"], serde_json::json!([]));
}
