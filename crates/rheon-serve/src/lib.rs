//! An OpenAI-compatible HTTP server for rheon's engines.
//!
//! The engine is synchronous and owned by one thread, which runs one admitted request at a time, in order of arrival; the HTTP side
//! is asynchronous. Every request is read, encoded and checked before it is admitted, so every refusal is an HTTP status before any
//! reply byte. What the model sees and says is `rheon-chat`'s runner's; the server reshapes, counts and sends.

#![forbid(unsafe_code)]

mod chat;
mod engine;
mod error;
mod log;
mod stamp;

use std::{num::NonZeroUsize, sync::Arc, time::Instant};

use axum::{
    Json, Router,
    body::Bytes,
    extract::{DefaultBodyLimit, State, rejection::BytesRejection},
    http::StatusCode,
    response::{IntoResponse as _, Response},
    routing::{get, post},
};
use rheon_chat::{Format, prepare};
use rheon_sample::TokenEngine;
use serde_json::{Value, json};
use tokio::{sync::oneshot, task};

pub use error::ApiError;
pub use log::Telemetry;
pub use stamp::Stamps;

use engine::{Choice, Job, Queue, Refused, Status};
use log::Log;

/// How the server serves.
#[derive(Debug)]
pub struct Config {
    /// The served model's id.
    pub model: String,
    /// Other ids requests may name it by.
    pub aliases: Vec<String>,
    /// The model's context, in ids: a reply ends where it does, and a longer prompt is refused.
    pub context: Option<usize>,
    /// The most requests that may wait for the engine; beyond it, 503. `None` is no bound.
    pub queue: Option<NonZeroUsize>,
    /// The largest request body, in bytes. `None` is no limit.
    pub body_limit: Option<usize>,
    /// Whether each read also saves a point where the generation prefix starts.
    pub mark_prefix: bool,
    /// How ids and times are made.
    pub stamps: Stamps,
    /// Where telemetry goes.
    pub telemetry: Telemetry,
}

impl Config {
    /// Serving `model` by that id alone, with no bounds, random ids and the clock.
    pub fn new(model: impl Into<String>) -> Self {
        Self {
            model: model.into(),
            aliases: Vec::new(),
            context: None,
            queue: None,
            body_limit: None,
            mark_prefix: false,
            stamps: Stamps::Random,
            telemetry: Telemetry::Stderr,
        }
    }

    /// Whether a request may name the model `model`.
    pub fn serves(&self, model: &str) -> bool {
        self.model == model || self.aliases.iter().any(|alias| alias == model)
    }
}

/// What every handler shares.
struct Shared<F: Format> {
    config: Config,
    format: Arc<F>,
    queue: Queue<F>,
    status: Arc<Status>,
    log: Log,
    /// When the server started, as `/v1/models` gives it.
    created: u64,
}

/// The server's routes, with its engine thread started: it makes the engine with `make` and runs requests on it with `format`.
pub fn router<F, E, M>(config: Config, format: F, make: M) -> Router
where
    F: Format + Send + Sync + 'static,
    F::Limits: Send + 'static,
    E: TokenEngine + 'static,
    M: FnOnce() -> Result<E, String> + Send + 'static,
{
    let format = Arc::new(format);
    let (queue, inbox) = engine::queue(config.queue);
    let status = Arc::new(Status::default());
    let log = Log::start(config.telemetry.clone());
    engine::spawn(
        Arc::clone(&format),
        make,
        inbox,
        Arc::clone(&status),
        log.clone(),
    );
    let body_limit = config
        .body_limit
        .map_or_else(DefaultBodyLimit::disable, DefaultBodyLimit::max);
    let shared = Arc::new(Shared {
        created: config.stamps.now(),
        config,
        format,
        queue,
        status,
        log,
    });
    Router::new()
        .route("/v1/chat/completions", post(chat_completions::<F>))
        .route("/v1/models", get(models::<F>))
        .route("/health", get(health::<F>))
        .layer(body_limit)
        .with_state(shared)
}

/// `GET /health`: 200 once the engine is ready, 503 before, and once it stopped; with how many requests wait.
async fn health<F: Format>(State(shared): State<Arc<Shared<F>>>) -> Response {
    let (status, word) = if shared.status.ready() {
        (StatusCode::OK, "ready")
    } else if shared.status.stopped() {
        (StatusCode::SERVICE_UNAVAILABLE, "stopped")
    } else {
        (StatusCode::SERVICE_UNAVAILABLE, "starting")
    };
    let body = json!({"status": word, "waiting": shared.queue.waiting()});
    (status, Json(body)).into_response()
}

/// `GET /v1/models`: the one served model.
async fn models<F: Format>(State(shared): State<Arc<Shared<F>>>) -> Json<Value> {
    Json(json!({"object": "list", "data": [{
        "id": shared.config.model,
        "object": "model",
        "created": shared.created,
        "owned_by": "rheon",
    }]}))
}

/// A request's telemetry line, recorded as the request goes and written once however it ends: if the request is dropped before it
/// ends (its client left), as cancelled.
struct Trace {
    log: Log,
    arrived: Instant,
    line: Value,
    written: bool,
}

impl Trace {
    fn new(log: Log, endpoint: &str) -> Self {
        Self {
            log,
            arrived: Instant::now(),
            line: json!({"endpoint": endpoint, "id": null, "encoded_s": null, "unknown": []}),
            written: false,
        }
    }

    /// Records `value` under `key`.
    fn set(&mut self, key: &str, value: Value) {
        self.line[key] = value;
    }

    /// Writes the line, with how the request ended.
    fn write(&mut self, status: Value) {
        self.line["status"] = status;
        self.line["ended_s"] = json!(self.arrived.elapsed().as_secs_f64());
        self.log.line(self.line.take());
        self.written = true;
    }
}

impl Drop for Trace {
    fn drop(&mut self) {
        if !self.written {
            self.write(json!("cancelled"));
        }
    }
}

/// `POST /v1/chat/completions`, writing one telemetry line however it ends.
async fn chat_completions<F>(
    State(shared): State<Arc<Shared<F>>>,
    body: Result<Bytes, BytesRejection>,
) -> Result<Json<Value>, ApiError>
where
    F: Format + Send + Sync + 'static,
    F::Limits: Send + 'static,
{
    let mut trace = Trace::new(shared.log.clone(), "chat.completions");
    let reply = complete(&shared, body, &mut trace).await;
    match &reply {
        Ok((_, choices)) => {
            let first = choices.first().map(|choice| &choice.report);
            trace.set(
                "prompt",
                json!(first.map_or(0, |report| report.prompt.len())),
            );
            trace.set("reused", json!(first.map_or(0, |report| report.reused)));
            let replies: Vec<usize> = choices
                .iter()
                .map(|choice| choice.report.reply.len())
                .collect();
            trace.set("reply", json!(replies));
            trace.write(json!(200));
        }
        Err(error) => {
            trace.set("error", json!({"param": error.param, "code": error.code}));
            trace.write(json!(error.status.as_u16()));
        }
    }
    reply.map(|(reply, _)| Json(reply))
}

/// Reads, checks, encodes, admits and runs a Chat Completions request: the reply and its choices.
async fn complete<F>(
    shared: &Shared<F>,
    body: Result<Bytes, BytesRejection>,
    trace: &mut Trace,
) -> Result<(Value, Vec<Choice>), ApiError>
where
    F: Format + Send + Sync + 'static,
    F::Limits: Send + 'static,
{
    let body = body.map_err(|rejection| ApiError {
        status: rejection.status(),
        ..ApiError::invalid(None, rejection.body_text())
    })?;
    let body: Value = serde_json::from_slice(&body)
        .map_err(|error| ApiError::invalid(None, format!("the body isn't JSON: {error}")))?;
    trace.set("unknown", json!(chat::unknown(&body)));
    let parsed = chat::parse(&body, &shared.config)?;
    let request = &parsed.request;
    let (choice, parallel) = (&request.tool_choice, request.parallel_tool_calls);
    if !request.conversation.tools.is_empty() && !shared.format.holds(choice, parallel) {
        // The field that goes beyond the family: `parallel_tool_calls` if the choice alone is held.
        let param = if !parallel && shared.format.holds(choice, true) {
            "parallel_tool_calls"
        } else {
            "tool_choice"
        };
        return Err(ApiError::unsupported_value(
            param,
            format!(
                "this model's family can't hold the tool choice {choice:?} with parallel_tool_calls {parallel}"
            ),
        ));
    }
    let id = shared.config.stamps.id("chatcmpl-");
    trace.set("id", json!(id));
    let created = shared.config.stamps.now();
    let prepared = {
        let format = Arc::clone(&shared.format);
        task::spawn_blocking(move || prepare(&*format, &parsed.request))
            .await
            .map_err(|error| ApiError::engine(error.to_string()))??
    };
    trace.set("encoded_s", json!(trace.arrived.elapsed().as_secs_f64()));
    // As a request would give it, so it can be sent again.
    let seed = prepared.request().choosing.seed.map(u64::cast_signed);
    trace.set("seed", json!(seed));
    if shared.status.stopped() {
        return Err(ApiError::engine("the engine has stopped"));
    }
    let (reply, choices) = oneshot::channel();
    shared
        .queue
        .admit(Job {
            prepared,
            n: parsed.n,
            reply,
        })
        .map_err(|refused| match refused {
            Refused::Full => ApiError::busy("the server is busy: its queue is full"),
            Refused::Stopped => ApiError::engine("the engine has stopped"),
        })?;
    let choices = choices
        .await
        .map_err(|_| ApiError::engine("the engine stopped during the request"))?
        .map_err(ApiError::engine)?;
    let reply = chat::whole(
        &id,
        created,
        &shared.config.model,
        &choices,
        &shared.config.stamps,
    );
    Ok((reply, choices))
}
