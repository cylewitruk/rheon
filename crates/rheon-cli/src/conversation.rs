//! A conversation file: OpenAI-shaped `messages` and `tools`, and optionally `settings` (`thinking`, `reasoning_effort`,
//! `keep_reasoning`, `template_args`), `tool_choice`, `parallel_tool_calls`, `temperature`, `top_p`, `top_k`, `min_p`, `seed`,
//! `presence_penalty`, `frequency_penalty`, `logprobs`, `stop` (a string or a list of them), `max_tokens` and `mark_prefix`; and
//! `then`, later turns (lists of messages) run after the reply, which is added as an assistant message with calls `call_0`, `call_1`,
//! …. A field that is present, not null, and not of its kind is refused by its path before anything runs.

use rheon::{
    chat::{Choosing, Conversation, Message, Request, Settings, ToolChoice},
    sample::Penalties,
};
use serde_json::{Map, Value};

use crate::{Failure, InputError};

/// The request of a conversation file, and the messages of its later turns.
pub fn read(file: &Value) -> Result<(Request, Vec<Vec<Message>>), Failure> {
    let file = Fields::of(file, "")?;
    let conversation = Conversation::from_openai(
        file.list("messages")?.unwrap_or_default(),
        file.list("tools")?.unwrap_or_default(),
    )?;

    let given = match file.get("settings") {
        Some(settings) => Fields::of(settings, "settings.")?,
        None => Fields::EMPTY,
    };
    let settings = Settings {
        thinking: given.bool("thinking")?,
        reasoning_effort: given.str("reasoning_effort")?.map(str::to_owned),
        keep_reasoning: given.bool("keep_reasoning")?,
        template_args: (given.field("template_args", "an object", Value::as_object))?
            .cloned()
            .unwrap_or_default(),
    };

    let choosing = Choosing {
        temperature: file.float("temperature")?,
        top_p: file.float("top_p")?,
        top_k: file.uint("top_k")?,
        min_p: file.float("min_p")?,
        seed: file.uint("seed")?,
        choice: 0,
        penalties: Penalties {
            presence: file.float("presence_penalty")?.unwrap_or(0.0),
            frequency: file.float("frequency_penalty")?.unwrap_or(0.0),
        },
        logprobs: file.uint("logprobs")?,
    };
    let tool_choice = match file.get("tool_choice") {
        None => ToolChoice::Auto,
        Some(Value::String(name)) if name == "auto" => ToolChoice::Auto,
        Some(Value::String(name)) if name == "none" => ToolChoice::None,
        Some(Value::String(name)) if name == "required" => ToolChoice::Required,
        Some(other @ Value::Object(_)) => {
            let choice = Fields::of(other, "tool_choice.")?;
            if let Some(name) = choice.str("name")? {
                ToolChoice::Named(name.to_owned())
            } else if let Some(allowed) = choice.get("allowed") {
                let names = match allowed {
                    Value::Array(names) => (names.iter())
                        .map(|name| name.as_str().map(str::to_owned))
                        .collect::<Option<_>>(),
                    _ => None,
                };
                let names = names.ok_or_else(|| choice.not("allowed", "a list of names"))?;
                let required = choice.bool("required")?.unwrap_or(false);
                ToolChoice::Allowed { names, required }
            } else {
                return Err(InputError::Tool(Box::new(other.clone())).into());
            }
        }
        Some(other) => return Err(InputError::Tool(Box::new(other.clone())).into()),
    };
    let stop = match file.get("stop") {
        None => Vec::new(),
        Some(Value::String(stop)) => vec![stop.clone()],
        Some(Value::Array(stops)) => (stops.iter())
            .map(|stop| stop.as_str().map(str::to_owned))
            .collect::<Option<_>>()
            .ok_or_else(|| file.not("stop", "a string or a list of strings"))?,
        Some(_) => return Err(file.not("stop", "a string or a list of strings")),
    };

    // Later turns are read now, so that one that can't be is refused before the first runs.
    let then = (file.list("then")?.unwrap_or_default().iter().enumerate())
        .map(|(n, turn)| {
            let messages = turn
                .as_array()
                .ok_or_else(|| file.not(&format!("then[{n}]"), "a list of messages"))?;
            let read = Conversation::from_openai(messages, &[])
                .map_err(|error| InputError::Turn(n, error))?;
            Ok(read.messages)
        })
        .collect::<Result<_, Failure>>()?;

    let request = Request {
        conversation,
        settings,
        choosing,
        tool_choice,
        parallel_tool_calls: file.bool("parallel_tool_calls")?.unwrap_or(true),
        stop,
        max_tokens: file.uint("max_tokens")?,
        context: None,
        mark_prefix: file.bool("mark_prefix")?.unwrap_or(false),
    };
    Ok((request, then))
}

/// An object's fields, named in failures by `path` and their key. A null field is as if missing.
struct Fields<'a> {
    object: Option<&'a Map<String, Value>>,
    path: &'static str,
}

impl<'a> Fields<'a> {
    const EMPTY: Self = Self {
        object: None,
        path: "",
    };

    fn of(value: &'a Value, path: &'static str) -> Result<Self, Failure> {
        let object = value.as_object().ok_or_else(|| {
            let what = path.strip_suffix('.').unwrap_or("the file");
            InputError::Field {
                path: what.to_owned(),
                expected: "an object",
            }
        })?;
        Ok(Self {
            object: Some(object),
            path,
        })
    }

    fn get(&self, key: &str) -> Option<&'a Value> {
        self.object?.get(key).filter(|value| !value.is_null())
    }

    /// Why field `key` is refused: it isn't `what`.
    fn not(&self, key: &str, what: &'static str) -> Failure {
        InputError::Field {
            path: format!("{}{key}", self.path),
            expected: what,
        }
        .into()
    }

    /// Field `key` as `read` gives it, refused if it doesn't.
    fn field<T>(
        &self,
        key: &str,
        what: &'static str,
        read: impl FnOnce(&'a Value) -> Option<T>,
    ) -> Result<Option<T>, Failure> {
        self.get(key)
            .map(|value| read(value).ok_or_else(|| self.not(key, what)))
            .transpose()
    }

    fn bool(&self, key: &str) -> Result<Option<bool>, Failure> {
        self.field(key, "a boolean", Value::as_bool)
    }

    fn str(&self, key: &str) -> Result<Option<&'a str>, Failure> {
        self.field(key, "a string", Value::as_str)
    }

    fn list(&self, key: &str) -> Result<Option<&'a [Value]>, Failure> {
        self.field(key, "a list", |value| value.as_array().map(Vec::as_slice))
    }

    /// A number, as `f32` holds sampling settings.
    fn float(&self, key: &str) -> Result<Option<f32>, Failure> {
        #[expect(clippy::cast_possible_truncation, reason = "sampling settings in f32")]
        self.field(key, "a number", |value| value.as_f64().map(|x| x as f32))
    }

    /// A whole number from 0 that `T` holds.
    fn uint<T: TryFrom<u64>>(&self, key: &str) -> Result<Option<T>, Failure> {
        let held = |value: &Value| value.as_u64()?.try_into().ok();
        self.field(key, "a whole number from 0, in range", held)
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    /// A file of one user message and `fields`.
    fn file(fields: &Value) -> Value {
        let mut file = json!({"messages": [{"role": "user", "content": "hi"}]});
        file.as_object_mut()
            .unwrap()
            .extend(fields.as_object().unwrap().clone());
        file
    }

    /// The failure a file of `fields` is refused with.
    fn refusal(fields: &Value) -> String {
        read(&file(fields)).map(drop).unwrap_err().to_string()
    }

    #[test]
    fn stops_are_a_string_or_a_list_of_them() {
        let stops = |stop: Value| read(&file(&json!({"stop": stop}))).unwrap().0.stop;
        assert_eq!(stops(json!("END")), ["END"]);
        assert_eq!(stops(json!(["END", "STOP"])), ["END", "STOP"]);
        assert_eq!(stops(json!([])), Vec::<String>::new());
        assert_eq!(stops(Value::Null), Vec::<String>::new());
        for stop in [json!(["END", 1]), json!(7), json!({"END": true})] {
            assert_eq!(
                refusal(&json!({"stop": stop})),
                "stop isn't a string or a list of strings"
            );
        }
    }

    #[test]
    fn a_seed_is_a_whole_number_from_0() {
        let seed = |seed: Value| read(&file(&json!({"seed": seed}))).unwrap().0.choosing.seed;
        assert_eq!(seed(json!(0)), Some(0));
        assert_eq!(seed(json!(u64::MAX)), Some(u64::MAX));
        assert_eq!(seed(Value::Null), None);
        for seed in [json!(-1), json!(1.5), json!("1")] {
            assert!(
                refusal(&json!({"seed": seed})).starts_with("seed isn't"),
                "{seed}"
            );
        }
    }

    #[test]
    fn a_field_of_another_kind_is_refused_by_its_path() {
        for (fields, path) in [
            (json!({"temperature": "hot"}), "temperature"),
            (json!({"top_k": 1_u64 << 40}), "top_k"),
            (json!({"logprobs": 300}), "logprobs"),
            (json!({"max_tokens": -5}), "max_tokens"),
            (json!({"parallel_tool_calls": "no"}), "parallel_tool_calls"),
            (json!({"mark_prefix": 1}), "mark_prefix"),
            (json!({"messages": {}}), "messages"),
            (
                json!({"settings": {"thinking": "yes"}}),
                "settings.thinking",
            ),
            (
                json!({"settings": {"template_args": []}}),
                "settings.template_args",
            ),
            (
                json!({"settings": {"reasoning_effort": 2}}),
                "settings.reasoning_effort",
            ),
            (json!({"settings": true}), "settings"),
            (
                json!({"then": [[{"role": "user", "content": "more"}], "more"]}),
                "then[1]",
            ),
        ] {
            let reason = refusal(&fields);
            assert!(
                reason.starts_with(&format!("{path} isn't")),
                "{fields}: {reason}"
            );
        }
        // A later turn's message that can't be read is refused before the first turn runs.
        let reason = refusal(&json!({"then": [[{"role": "nobody"}]]}));
        assert!(reason.starts_with("then[0]: "), "{reason}");
    }

    #[test]
    fn a_tool_choices_fields_are_refused_by_their_path() {
        let choice = |choice: Value| {
            read(&file(&json!({"tool_choice": choice}))).map(|(request, _)| request.tool_choice)
        };
        let allowed = |required| ToolChoice::Allowed {
            names: vec!["f".to_owned()],
            required,
        };
        assert_eq!(
            choice(json!({"name": "f"})).unwrap(),
            ToolChoice::Named("f".to_owned())
        );
        assert_eq!(choice(json!({"allowed": ["f"]})).unwrap(), allowed(false));
        assert_eq!(
            choice(json!({"allowed": ["f"], "required": null})).unwrap(),
            allowed(false)
        );
        assert_eq!(
            choice(json!({"allowed": ["f"], "required": true})).unwrap(),
            allowed(true)
        );
        for (given, path) in [
            (json!({"name": 1}), "tool_choice.name"),
            (json!({"allowed": "f"}), "tool_choice.allowed"),
            (json!({"allowed": ["f", 2]}), "tool_choice.allowed"),
            (
                json!({"allowed": ["f"], "required": "true"}),
                "tool_choice.required",
            ),
        ] {
            let reason = choice(given.clone()).unwrap_err().to_string();
            assert!(
                reason.starts_with(&format!("{path} isn't")),
                "{given}: {reason}"
            );
        }
    }

    #[test]
    fn omitted_fields_keep_their_defaults() {
        let (request, then) = read(&file(&json!({}))).unwrap();
        assert_eq!(request.choosing, Choosing::default());
        assert_eq!(request.settings, Settings::default());
        assert_eq!(request.tool_choice, ToolChoice::Auto);
        assert!(request.parallel_tool_calls && !request.mark_prefix);
        assert_eq!(
            (request.stop.len(), request.max_tokens, then.len()),
            (0, None, 0)
        );

        // A later turn is read with the file.
        let (_, then) = read(&file(
            &json!({"then": [[{"role": "user", "content": "more"}]]}),
        ))
        .unwrap();
        assert_eq!(then.len(), 1);
        assert_eq!(then[0].len(), 1);
    }
}
