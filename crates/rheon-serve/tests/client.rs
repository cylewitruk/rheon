//! A Rust `OpenAI` client, `async-openai`, against the server over a socket: it reads the whole reply and a streamed one, the model
//! list, and a refusal and a failure mid-stream as errors; it makes a call, sends its result back and reads the answer; in Responses,
//! a response, a call and its continuation, and each terminal event of a stream; a text completion, whole and streamed.

use std::{assert_matches, time::Duration};

use async_openai::{
    Client,
    config::OpenAIConfig,
    error::OpenAIError,
    types::chat::{
        ChatCompletionMessageToolCalls, ChatCompletionNamedToolChoice,
        ChatCompletionRequestAssistantMessageArgs, ChatCompletionRequestToolMessageArgs,
        ChatCompletionRequestUserMessageArgs, ChatCompletionTool, ChatCompletionToolChoiceOption,
        ChatCompletionTools, CompletionFinishReason, CreateChatCompletionRequestArgs, FinishReason,
        FunctionName, FunctionObjectArgs, ToolChoiceOptions,
    },
    types::completions::CreateCompletionRequestArgs,
    types::responses::{CreateResponse, ReasoningEffort, ResponseStreamEvent},
};
use futures_util::StreamExt as _;
use rheon_chat::testing::{Made, Scripted, script};
use rheon_serve::{Config, router};
use serde_json::json;
use tokio::net::TcpListener;

/// The longest any call may take.
const WAIT: Duration = Duration::from_secs(10);

/// A server on a local port whose model wants to write `text`, and a client of it.
async fn serving(text: &str) -> Client<OpenAIConfig> {
    let script = script(text);
    on_a_port(move || Scripted::new(script)).await
}

/// A server on a local port of the engine `make` makes, and a client of it.
async fn on_a_port(make: impl FnOnce() -> Scripted + Send + 'static) -> Client<OpenAIConfig> {
    let server = router(Config::new("made"), Made::new(), move || Ok(make())).unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, server).await.unwrap() });
    Client::with_config(
        OpenAIConfig::new()
            .with_api_base(format!("http://{address}/v1"))
            .with_api_key("unchecked"),
    )
}

fn request(model: &str) -> async_openai::types::chat::CreateChatCompletionRequest {
    CreateChatCompletionRequestArgs::default()
        .model(model)
        .max_completion_tokens(64_u32)
        .messages([ChatCompletionRequestUserMessageArgs::default()
            .content("hi")
            .build()
            .unwrap()
            .into()])
        .build()
        .unwrap()
}

#[tokio::test]
async fn the_client_reads_a_whole_reply() {
    let client = serving("why</think>Hello.<end>").await;
    let reply = tokio::time::timeout(WAIT, client.chat().create(request("made")))
        .await
        .unwrap()
        .unwrap();
    let choice = &reply.choices[0];
    assert_eq!(choice.message.content.as_deref(), Some("Hello."));
    assert_eq!(choice.finish_reason, Some(FinishReason::Stop));
    assert_eq!(reply.model, "made");
    let usage = reply.usage.unwrap();
    assert_eq!(usage.completion_tokens, 11);
    assert_eq!(
        usage
            .completion_tokens_details
            .and_then(|details| details.reasoning_tokens),
        Some(4)
    );
}

#[tokio::test]
async fn the_client_lists_the_model_and_raises_a_refusal() {
    let client = serving("</think>ok<end>").await;
    let models = tokio::time::timeout(WAIT, client.models().list())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        models
            .data
            .iter()
            .map(|model| model.id.as_str())
            .collect::<Vec<_>>(),
        ["made"]
    );
    let error = tokio::time::timeout(WAIT, client.chat().create(request("other")))
        .await
        .unwrap()
        .unwrap_err();
    let OpenAIError::ApiError(error) = error else {
        panic!("not the API's error: {error}");
    };
    assert_eq!(error.status_code.as_u16(), 404);
    assert_eq!(
        (
            error.api_error.param.as_deref(),
            error.api_error.code.as_deref()
        ),
        (Some("model"), Some("model_not_found"))
    );
}

#[tokio::test]
async fn the_client_reads_a_streamed_reply_and_raises_a_failure_in_it() {
    let client = serving("why</think>Hello.<end>").await;
    let mut request = request("made");
    request.stream = Some(true);
    let mut stream = client.chat().create_stream(request.clone()).await.unwrap();
    let (mut content, mut finish) = (String::new(), None);
    while let Some(chunk) = tokio::time::timeout(WAIT, stream.next()).await.unwrap() {
        let chunk = chunk.unwrap();
        for choice in chunk.choices {
            content.push_str(choice.delta.content.as_deref().unwrap_or_default());
            finish = choice.finish_reason.or(finish);
        }
    }
    assert_eq!(
        (content.as_str(), finish),
        ("Hello.", Some(FinishReason::Stop))
    );
    // An engine that fails after two picks: the stream raises the error instead of ending as finished.
    let client = on_a_port(|| Scripted::new(script("</think>Hello.<end>")).failing_after(2)).await;
    let mut stream = client.chat().create_stream(request).await.unwrap();
    let mut raised = None;
    while let Some(chunk) = tokio::time::timeout(WAIT, stream.next()).await.unwrap() {
        if let Err(error) = chunk {
            raised = Some(error);
            break;
        }
    }
    assert!(raised.is_some(), "the failure wasn't raised");
}

/// A function tool named `name`.
fn tool(name: &str) -> ChatCompletionTools {
    ChatCompletionTools::Function(ChatCompletionTool {
        function: FunctionObjectArgs::default()
            .name(name)
            .parameters(json!({"type": "object"}))
            .build()
            .unwrap(),
    })
}

#[tokio::test]
async fn the_client_makes_a_call_sends_its_result_and_reads_the_answer() {
    let client = serving("</think><call>find q=1</call><end></think>It is found.<end>").await;
    let mut ask = request("made");
    ask.tools = Some(vec![tool("find"), tool("finder")]);
    ask.tool_choice = Some(ChatCompletionToolChoiceOption::Mode(
        ToolChoiceOptions::Required,
    ));
    let reply = tokio::time::timeout(WAIT, client.chat().create(ask.clone()))
        .await
        .unwrap()
        .unwrap();
    let choice = &reply.choices[0];
    assert_eq!(choice.finish_reason, Some(FinishReason::ToolCalls));
    let calls = choice.message.tool_calls.clone().unwrap();
    let ChatCompletionMessageToolCalls::Function(call) = &calls[0] else {
        panic!("not a function call: {calls:?}");
    };
    assert_eq!(
        (
            call.function.name.as_str(),
            call.function.arguments.as_str()
        ),
        ("find", "{\"q\": 1}")
    );
    // The call goes back with its result, under its id; the model answers.
    let assistant = ChatCompletionRequestAssistantMessageArgs::default()
        .tool_calls(calls.clone())
        .build()
        .unwrap();
    let result = ChatCompletionRequestToolMessageArgs::default()
        .tool_call_id(call.id.clone())
        .content("found")
        .build()
        .unwrap();
    ask.messages.extend([assistant.into(), result.into()]);
    ask.tool_choice = None;
    let reply = tokio::time::timeout(WAIT, client.chat().create(ask))
        .await
        .unwrap()
        .unwrap();
    let choice = &reply.choices[0];
    assert_eq!(choice.message.content.as_deref(), Some("It is found."));
    assert_eq!(choice.finish_reason, Some(FinishReason::Stop));
}

#[tokio::test]
async fn the_client_reads_a_streamed_call_to_a_named_function() {
    let client = serving("</think><call>finder q=1</call><end>").await;
    let mut ask = request("made");
    ask.stream = Some(true);
    ask.tools = Some(vec![tool("find"), tool("finder")]);
    ask.tool_choice = Some(ChatCompletionToolChoiceOption::Function(
        ChatCompletionNamedToolChoice {
            function: FunctionName {
                name: "finder".to_owned(),
            },
        },
    ));
    let mut stream = client.chat().create_stream(ask).await.unwrap();
    let (mut name, mut arguments, mut id, mut finish) = (String::new(), String::new(), None, None);
    while let Some(chunk) = tokio::time::timeout(WAIT, stream.next()).await.unwrap() {
        for choice in chunk.unwrap().choices {
            for call in choice.delta.tool_calls.into_iter().flatten() {
                id = call.id.or(id);
                if let Some(function) = call.function {
                    name.push_str(function.name.as_deref().unwrap_or_default());
                    arguments.push_str(function.arguments.as_deref().unwrap_or_default());
                }
            }
            finish = choice.finish_reason.or(finish);
        }
    }
    assert_eq!(
        (name.as_str(), arguments.as_str(), finish),
        ("finder", "{\"q\": 1}", Some(FinishReason::ToolCalls))
    );
    assert!(id.is_some_and(|id| !id.is_empty()));
}

#[tokio::test]
async fn the_client_reads_a_response_a_call_and_its_continuation() {
    let client = serving("why</think><call>find q=1</call><end></think>It is found.<end>").await;
    let request: CreateResponse = serde_json::from_value(json!({
        "model": "made",
        "input": "find it",
        "max_output_tokens": 64,
        "reasoning": {"effort": "none"},
        "tools": [{"type": "function", "name": "find", "parameters": {"type": "object"}}],
    }))
    .unwrap();
    let response = tokio::time::timeout(WAIT, client.responses().create(request))
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        response
            .reasoning
            .as_ref()
            .and_then(|reasoning| reasoning.effort.clone()),
        Some(ReasoningEffort::None)
    );
    let response = serde_json::to_value(&response).unwrap();
    assert_eq!(response["status"], "completed");
    let call = &response["output"][1];
    assert_eq!(
        (&call["type"], &call["name"], &call["arguments"]),
        (
            &json!("function_call"),
            &json!("find"),
            &json!("{\"q\": 1}")
        )
    );
    // The result goes back through the held response.
    let next: CreateResponse = serde_json::from_value(json!({
        "model": "made",
        "previous_response_id": response["id"],
        "input": [{"type": "function_call_output", "call_id": call["call_id"], "output": "found"}],
        "max_output_tokens": 64,
    }))
    .unwrap();
    let next = tokio::time::timeout(WAIT, client.responses().create(next))
        .await
        .unwrap()
        .unwrap();
    let next = serde_json::to_value(&next).unwrap();
    assert_eq!(next["output"][0]["content"][0]["text"], "It is found.");
}

/// The events of a streamed response to `input` from a model that wants to write `text`, made by `make`.
async fn events_of(
    make: impl FnOnce() -> Scripted + Send + 'static,
    limit: u32,
) -> Vec<ResponseStreamEvent> {
    let client = on_a_port(make).await;
    let request: CreateResponse = serde_json::from_value(json!({
        "model": "made", "input": "hi", "max_output_tokens": limit, "stream": true,
    }))
    .unwrap();
    let mut stream = client.responses().create_stream(request).await.unwrap();
    let mut events = Vec::new();
    while let Some(event) = tokio::time::timeout(WAIT, stream.next()).await.unwrap() {
        events.push(event.unwrap());
    }
    events
}

#[tokio::test]
async fn the_client_reads_each_terminal_event_of_a_stream() {
    // Completed: the deltas join to the final response's text.
    let events = events_of(|| Scripted::new(script("</think>Hello.<end>")), 64).await;
    let text: String = (events.iter())
        .filter_map(|event| match event {
            ResponseStreamEvent::ResponseOutputTextDelta(delta) => Some(delta.delta.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(text, "Hello.");
    let Some(ResponseStreamEvent::ResponseCompleted(completed)) = events.last() else {
        panic!("not completed: {:?}", events.last());
    };
    assert_eq!(
        serde_json::to_value(&completed.response).unwrap()["output"][0]["content"][0]["text"],
        "Hello."
    );
    // Incomplete, at the limit.
    let events = events_of(|| Scripted::new(script("</think>Hello.<end>")), 3).await;
    assert_matches!(
        events.last(),
        Some(ResponseStreamEvent::ResponseIncomplete(_))
    );
    // Failed, after it started.
    let events = events_of(
        || Scripted::new(script("</think>Hello.<end>")).failing_after(2),
        64,
    )
    .await;
    assert_matches!(events.last(), Some(ResponseStreamEvent::ResponseFailed(_)));
}

#[tokio::test]
async fn the_client_reads_a_text_completion_whole_and_streamed() {
    let client = serving("Hello.<end>Hi<end>").await;
    let request = |stream: bool| {
        CreateCompletionRequestArgs::default()
            .model("made")
            .prompt("hi")
            .max_tokens(64_u32)
            .logprobs(1_u8)
            .stream(stream)
            .build()
            .unwrap()
    };
    let reply = tokio::time::timeout(WAIT, client.completions().create(request(false)))
        .await
        .unwrap()
        .unwrap();
    let choice = &reply.choices[0];
    assert_eq!(choice.text, "Hello.");
    assert_eq!(choice.finish_reason, Some(CompletionFinishReason::Stop));
    let logprobs = choice.logprobs.as_ref().unwrap();
    assert_eq!(logprobs.text_offset, [0, 1, 2, 3, 4, 5]);
    assert_eq!(reply.usage.unwrap().completion_tokens, 7);
    let mut stream = client
        .completions()
        .create_stream(request(true))
        .await
        .unwrap();
    let mut text = String::new();
    let mut finish = None;
    while let Some(chunk) = tokio::time::timeout(WAIT, stream.next()).await.unwrap() {
        for choice in chunk.unwrap().choices {
            text.push_str(&choice.text);
            finish = choice.finish_reason.or(finish);
        }
    }
    assert_eq!(
        (text.as_str(), finish),
        ("Hi", Some(CompletionFinishReason::Stop))
    );
}
