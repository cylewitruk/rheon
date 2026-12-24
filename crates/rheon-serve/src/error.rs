//! The error body of `OpenAI`'s reference, `{"error": {"message", "type", "param", "code"}}`, with its HTTP status.

use axum::{
    Json,
    http::StatusCode,
    response::{IntoResponse, Response},
};
use serde_json::{Value, json};

/// An error before a reply starts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ApiError {
    /// The HTTP status.
    pub status: StatusCode,
    /// What went wrong.
    pub message: String,
    /// The error's type.
    pub kind: &'static str,
    /// The request field it concerns.
    pub param: Option<String>,
    /// A code for it.
    pub code: Option<&'static str>,
}

impl ApiError {
    /// A malformed or invalid field: 400.
    pub fn invalid(param: Option<&str>, message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            message: message.into(),
            kind: "invalid_request_error",
            param: param.map(str::to_owned),
            code: None,
        }
    }

    /// A published field rheon doesn't support: 400, naming it.
    pub fn unsupported(param: &str) -> Self {
        Self {
            code: Some("unsupported_parameter"),
            ..Self::invalid(Some(param), format!("`{param}` isn't supported by rheon"))
        }
    }

    /// A value of a field rheon doesn't support: 400, naming the field.
    pub fn unsupported_value(param: &str, what: impl Into<String>) -> Self {
        Self {
            code: Some("unsupported_value"),
            ..Self::invalid(Some(param), what)
        }
    }

    /// A model that isn't served: 404.
    pub fn model_not_found(model: &str) -> Self {
        Self {
            status: StatusCode::NOT_FOUND,
            code: Some("model_not_found"),
            ..Self::invalid(
                Some("model"),
                format!("the model `{model}` isn't served here"),
            )
        }
    }

    /// A prompt longer than the context: 400.
    pub fn context(message: impl Into<String>) -> Self {
        Self {
            code: Some("context_length_exceeded"),
            ..Self::invalid(Some("messages"), message)
        }
    }

    /// The server can't take the request now: 503, retryable.
    pub fn busy(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::SERVICE_UNAVAILABLE,
            message: message.into(),
            kind: "server_error",
            param: None,
            code: None,
        }
    }

    /// The reply waited on its client longer than the send budget allows: 503.
    pub fn send_budget() -> Self {
        Self {
            code: Some("send_budget"),
            ..Self::busy(
                "the reply was cancelled: its client didn't read it within the send budget",
            )
        }
    }

    /// Public response for a private execution failure.
    pub fn execution() -> Self {
        Self::engine("the engine failed")
    }

    /// The engine failed: 500.
    pub fn engine(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            ..Self::busy(message)
        }
    }

    /// The error body.
    pub fn body(&self) -> Value {
        json!({"error": {
            "message": self.message,
            "type": self.kind,
            "param": self.param,
            "code": self.code,
        }})
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (self.status, Json(self.body())).into_response()
    }
}

impl From<rheon_chat::Error> for ApiError {
    fn from(error: rheon_chat::Error) -> Self {
        use rheon_chat::{Error, RequestError, TemplateError, Unsupported};

        match error {
            Error::Context { prompt, context } => Self::context(format!(
                "the prompt has {prompt} tokens but the context holds {context}"
            )),
            Error::Request(request) => {
                let (param, message) = match request {
                    RequestError::EmptyPrompt => ("prompt", "the prompt is empty"),
                    RequestError::Token(_) => ("prompt", "a token is outside the vocabulary"),
                    RequestError::Role(_) => ("messages", "unknown message role"),
                    RequestError::Text(_) => ("messages", "a message field must be text"),
                    RequestError::Content | RequestError::Part => {
                        ("messages", "expected text or a list of text parts")
                    }
                    RequestError::Tool => ("tools", "expected a tool definition with a name"),
                    RequestError::ArgumentJson
                    | RequestError::ArgumentItem
                    | RequestError::Arguments => ("messages", "invalid tool call arguments"),
                    RequestError::NoTools => ("tool_choice", "this tool choice needs tools"),
                    RequestError::EmptyChoice => (
                        "tool_choice",
                        "a required choice must allow at least one tool",
                    ),
                    RequestError::UnknownTool(_) => {
                        ("tool_choice", "the named tool was not offered")
                    }
                    RequestError::Choice { .. } => (
                        "tool_choice",
                        "this combination of tool settings is unsupported",
                    ),
                };
                Self::invalid(Some(param), message)
            }
            Error::Unsupported(setting) => {
                let (param, message) = match setting {
                    Unsupported::Thinking => ("thinking", "thinking cannot be disabled"),
                    Unsupported::Effort | Unsupported::Level(_) => {
                        ("reasoning_effort", "this reasoning effort is unsupported")
                    }
                    Unsupported::Conflict => (
                        "reasoning_effort",
                        "reasoning effort conflicts with thinking",
                    ),
                };
                Self::unsupported_value(param, message)
            }
            Error::Template(TemplateError::Render(_)) => Self::invalid(
                Some("messages"),
                "the chat format could not render this conversation",
            ),
            Error::Template(_)
            | Error::Config(_)
            | Error::Tokens(_)
            | Error::Settings(_)
            | Error::Engine(_) => Self::execution(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rheon_chat::{
        ConfigError, Conversation, DeveloperAs, Error, RequestError, Settings, Template,
        TemplateError, Unsupported,
    };
    use rheon_tokens::Tokens;
    use serde_json::Map;
    use std::{assert_matches, io, path::Path};

    /// Requests use public field names and fixed explanations, even for echoed input.
    #[test]
    fn public_parameters() {
        let private = "private-payload";
        let invalid = Conversation::from_openai(&[json!({"role":private})], &[]).unwrap_err();
        assert_matches!(&invalid, Error::Request(RequestError::Role(role)) if role == private);

        for (error, param) in [
            (invalid, "messages"),
            (
                RequestError::UnknownTool(private.into()).into(),
                "tool_choice",
            ),
            (
                Unsupported::Level(private.into()).into(),
                "reasoning_effort",
            ),
            (RequestError::Token(7).into(), "prompt"),
        ] {
            let public = ApiError::from(error);
            assert_eq!(public.status, StatusCode::BAD_REQUEST);
            assert_eq!(public.param.as_deref(), Some(param));
            assert!(!public.body().to_string().contains(private));
        }
    }

    /// Checkpoint paths and Jinja diagnostics stop at the HTTP boundary.
    #[test]
    fn private_format_errors() {
        let load = |source| {
            Template::new(
                source,
                Map::new(),
                |_| Ok(Map::new()),
                DeveloperAs::Developer,
            )
        };
        let invalid = load("{{ private + }}").unwrap_err();
        assert_matches!(&invalid, Error::Template(TemplateError::Load(_)));
        let missing = Tokens::from_tokenizer_json(Path::new("private-tokenizer.json")).unwrap_err();
        let malformed = Tokens::from_tokenizer_json_str("private").unwrap_err();
        let config = ConfigError::Read {
            path: "private-template".into(),
            source: io::ErrorKind::InvalidData.into(),
        };
        for error in [invalid, missing.into(), malformed.into(), config.into()] {
            assert_eq!(ApiError::from(error), ApiError::execution());
        }

        let template = load("{{ raise_exception('private-template') }}").unwrap();
        let error = template
            .render(&Conversation::default(), &Settings::default(), true)
            .unwrap_err();
        assert_matches!(&error, Error::Template(TemplateError::Render(_)));
        let public = ApiError::from(error);
        assert_eq!(public.status, StatusCode::BAD_REQUEST);
        assert_eq!(public.param.as_deref(), Some("messages"));
        assert!(!public.body().to_string().contains("private"));
    }
}
