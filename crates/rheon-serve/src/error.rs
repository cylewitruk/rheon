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
        use rheon_chat::Error;
        match &error {
            Error::Context { .. } => Self::context(error.to_string()),
            Error::Request(_) => Self::invalid(None, error.to_string()),
            Error::Template(_) | Error::Encode(_) => {
                Self::invalid(Some("messages"), error.to_string())
            }
            Error::Unsupported { field, .. } => Self::unsupported_value(field, error.to_string()),
            Error::Tokens(_) | Error::Settings(_) | Error::Engine(_) => Self::execution(),
        }
    }
}
