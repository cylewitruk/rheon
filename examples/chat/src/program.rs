//! The program: its arguments, the family's ready-made engine and chat format, the run, and what it prints.

use std::{env, error::Error, fs, path::PathBuf};

use rheon::{
    chat::{
        Arguments, Assistant, Choosing, Conversation, Event, Finish, Format, Message, Piece, Reply,
        Report, Request, Settings, ToolCall, ToolChoice, run,
    },
    ready::{glm5_flash, qwen4},
    safetensors::Checkpoint,
    sample::{Penalties, TokenEngine},
};
use serde_json::{Value, json};

/// The command's arguments.
struct Args {
    family: String,
    model: PathBuf,
    text: Option<PathBuf>,
    experts: Option<PathBuf>,
    conversation: PathBuf,
    settings: Option<PathBuf>,
    changes: Vec<String>,
}

impl Args {
    fn read() -> Result<Self, Box<dyn Error>> {
        let (mut family, mut model, mut text, mut experts, mut conversation) =
            (None, None, None, None, None);
        let (mut settings, mut changes) = (None, Vec::new());
        let mut args = env::args().skip(1);
        while let Some(name) = args.next() {
            let value = args
                .next()
                .ok_or_else(|| format!("{name} without a value"))?;
            match name.as_str() {
                "--family" => family = Some(value),
                "--model" => model = Some(PathBuf::from(value)),
                "--text" => text = Some(PathBuf::from(value)),
                "--experts" => experts = Some(PathBuf::from(value)),
                "--conversation" => conversation = Some(PathBuf::from(value)),
                "--settings" => settings = Some(PathBuf::from(value)),
                "--set" => changes.push(value),
                _ => return Err(format!("an argument {name}").into()),
            }
        }
        Ok(Self {
            family: family.ok_or("--family")?,
            model: model.ok_or("--model")?,
            text,
            experts,
            conversation: conversation.ok_or("--conversation")?,
            settings,
            changes,
        })
    }
}

pub fn main() -> Result<(), Box<dyn Error>> {
    let args = Args::read()?;
    let file: Value = serde_json::from_slice(&fs::read(&args.conversation)?)?;
    let request = request(&file)?;
    let then = file["then"].as_array().cloned().unwrap_or_default();
    let text = args.text.clone().unwrap_or_else(|| args.model.clone());
    // SAFETY: nothing changes the model's files while this runs.
    let checkpoint = unsafe { Checkpoint::map(&args.model) }?;
    match args.family.as_str() {
        "glm5" => {
            let mut layers = glm5_flash::layers();
            if let Some(file) = &args.settings {
                layers = layers.file(file);
            }
            for change in &args.changes {
                layers = layers.change(change)?;
            }
            let settings = glm5_flash::settings(layers)?.settings;
            let folder = glm5_flash::Folder {
                dir: &args.model,
                tensors: &checkpoint,
            };
            let mut single = glm5_flash::alone(&folder, &settings)?;
            talk(
                &rheon::glm5::chat::format(&text)?,
                single.engine(),
                &request,
                &then,
            )
        }
        "qwen4" => {
            let mut layers = qwen4::layers();
            if let Some(file) = &args.settings {
                layers = layers.file(file);
            }
            for change in &args.changes {
                layers = layers.change(change)?;
            }
            let settings = qwen4::settings(layers)?.settings;
            // SAFETY: nor the quantized experts'.
            let experts = args
                .experts
                .as_deref()
                .map(|dir| unsafe { Checkpoint::map(dir) })
                .transpose()?;
            let folder = qwen4::Folder {
                dir: &args.model,
                tensors: &checkpoint,
                experts: args.experts.as_deref().zip(experts.as_ref()),
            };
            let mut single = qwen4::alone(&folder, &settings)?;
            talk(
                &rheon::qwen4::chat::Qwen4::from_folder(&text)?,
                single.engine(),
                &request,
                &then,
            )
        }
        other => Err(format!("a family {other:?}: glm5 or qwen4").into()),
    }
}

/// Runs `request`, printing each event as it comes and the report at the end; then each later turn of `then`, on the same engine:
/// the reply as an assistant message (its calls with ids `call_0`, `call_1`, …), then the turn's messages.
fn talk<F: Format, E: TokenEngine>(
    format: &F,
    engine: &mut E,
    request: &Request,
    then: &[Value],
) -> Result<(), Box<dyn Error>> {
    let mut request = request.clone();
    for turn in std::iter::once(None).chain(then.iter().map(Some)) {
        if let Some(turn) = turn {
            let messages = turn
                .as_array()
                .ok_or("a turn of `then` that isn't a list of messages")?;
            request
                .conversation
                .messages
                .extend(Conversation::from_openai(messages, &[])?.messages);
        }
        let mut events = Vec::new();
        let report = run(format, engine, &request, |event| {
            println!("{}", event_json(&event));
            events.push(event);
        })?;
        println!("{}", report_json(&report));
        request
            .conversation
            .messages
            .push(Message::Assistant(assistant(events)));
    }
    Ok(())
}

/// A reply as an assistant message, its parts in order.
fn assistant(events: Vec<Event>) -> Assistant {
    let mut calls = 0..;
    let parts = Reply::from_events(events)
        .parts
        .into_iter()
        .filter_map(|event| match event {
            Event::Reasoning(text) => Some(Piece::Reasoning(text)),
            Event::Content(text) => Some(Piece::Text { text, phase: None }),
            Event::Call(call) => Some(Piece::Call(ToolCall {
                id: calls.next().map(|n| format!("call_{n}")),
                name: call.name,
                arguments: Arguments::Json(Value::Object(call.arguments)),
            })),
            _ => None,
        })
        .collect();
    Assistant { parts }
}

/// The request in a conversation file.
fn request(file: &Value) -> Result<Request, Box<dyn Error>> {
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
    Ok(Request {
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
    })
}

fn event_json(event: &Event) -> Value {
    match event {
        Event::Reasoning(text) => json!({"reasoning": text}),
        Event::Content(text) => json!({"content": text}),
        Event::Call(call) => {
            json!({"call": {"name": call.name, "arguments": call.arguments, "problems": call.problems}})
        }
        Event::Malformed { raw, reason } => json!({"malformed": raw, "reason": reason}),
        Event::Unfinished(raw) => json!({"unfinished": raw}),
        Event::ReasoningCut => json!({"reasoning_cut": true}),
    }
}

fn report_json(report: &Report) -> Value {
    let finish = match report.finish {
        Finish::End(id) => json!({"end": id}),
        Finish::FirstCall => json!("first_call"),
        Finish::Stop => json!("stop"),
        Finish::Limit => json!("limit"),
    };
    json!({"report": {
        "prompt_tokens": report.prompt.len(), "prefix": report.prefix, "reused": report.reused, "again": report.again,
        "reply_tokens": report.reply.len(), "reasoning_tokens": report.reasoning, "reply": report.reply,
        "chooser": format!("{:?}", report.chooser), "finish": finish,
        "first_s": report.first.as_secs_f64(), "total_s": report.total.as_secs_f64(),
    }})
}
