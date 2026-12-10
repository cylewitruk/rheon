//! A conversation file: OpenAI-shaped `messages` and `tools`, and optionally `settings` (`thinking`, `reasoning_effort`,
//! `keep_reasoning`, `template_args`), `tool_choice`, `parallel_tool_calls`, `temperature`, `top_p`, `top_k`, `min_p`, `seed`,
//! `presence_penalty`, `frequency_penalty`, `logprobs`, `stop`, `max_tokens` and `mark_prefix`; and `then`, later turns (lists of
//! messages) run after the reply, which is added as an assistant message with calls `call_0`, `call_1`, ….

use rheon::{
    chat::{Choosing, Conversation, Request, Settings, ToolChoice},
    sample::Penalties,
};
use serde_json::Value;

use crate::Failure;

/// The request of a conversation file, and its later turns.
pub fn read(file: &Value) -> Result<(Request, Vec<Vec<Value>>), Failure> {
    let list = |key: &str| file[key].as_array().cloned().unwrap_or_default();
    let conversation = Conversation::from_openai(&list("messages"), &list("tools"))?;
    let given = &file["settings"];
    let settings = Settings {
        thinking: given["thinking"].as_bool(),
        reasoning_effort: given["reasoning_effort"].as_str().map(str::to_owned),
        keep_reasoning: given["keep_reasoning"].as_bool(),
        template_args: given["template_args"]
            .as_object()
            .cloned()
            .unwrap_or_default(),
    };
    #[expect(clippy::cast_possible_truncation, reason = "sampling settings in f32")]
    let float = |key: &str| file[key].as_f64().map(|x| x as f32);
    let choosing = Choosing {
        temperature: float("temperature"),
        top_p: float("top_p"),
        top_k: file["top_k"].as_u64().map(u32::try_from).transpose()?,
        min_p: float("min_p"),
        seed: file["seed"].as_u64(),
        choice: 0,
        penalties: Penalties {
            presence: float("presence_penalty").unwrap_or(0.0),
            frequency: float("frequency_penalty").unwrap_or(0.0),
        },
        logprobs: file["logprobs"].as_u64().map(u8::try_from).transpose()?,
    };
    let tool_choice = match &file["tool_choice"] {
        Value::Null => ToolChoice::Auto,
        Value::String(name) if name == "auto" => ToolChoice::Auto,
        Value::String(name) if name == "none" => ToolChoice::None,
        Value::String(name) if name == "required" => ToolChoice::Required,
        Value::Object(choice) if choice.contains_key("name") => ToolChoice::Named(
            choice["name"]
                .as_str()
                .ok_or("tool_choice.name")?
                .to_owned(),
        ),
        Value::Object(choice) if choice.contains_key("allowed") => ToolChoice::Allowed {
            names: serde_json::from_value(choice["allowed"].clone())?,
            required: choice["required"].as_bool().unwrap_or(false),
        },
        other => return Err(format!("a tool_choice {other}").into()),
    };
    let then = (file["then"].as_array().into_iter().flatten())
        .map(|turn| {
            (turn.as_array().cloned())
                .ok_or_else(|| "a turn of `then` that isn't a list of messages".into())
        })
        .collect::<Result<_, Failure>>()?;
    let request = Request {
        conversation,
        settings,
        choosing,
        tool_choice,
        parallel_tool_calls: file["parallel_tool_calls"].as_bool().unwrap_or(true),
        stop: serde_json::from_value(file["stop"].clone()).unwrap_or_default(),
        max_tokens: file["max_tokens"]
            .as_u64()
            .map(usize::try_from)
            .transpose()?,
        context: None,
        mark_prefix: file["mark_prefix"].as_bool().unwrap_or(false),
    };
    Ok((request, then))
}
