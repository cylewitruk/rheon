//! A Rust `OpenAI` client, `async-openai`, against the server over a socket: it reads the whole reply and a streamed one, the model
//! list, and a refusal and a failure mid-stream as errors.

use std::time::Duration;

use async_openai::{
    Client,
    config::OpenAIConfig,
    error::OpenAIError,
    types::chat::{
        ChatCompletionRequestUserMessageArgs, CreateChatCompletionRequestArgs, FinishReason,
    },
};
use futures_util::StreamExt as _;
use rheon_chat::made::{Made, Scripted, script};
use rheon_serve::{Config, router};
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
    let server = router(Config::new("made"), Made::new(), move || Ok(make()));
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
