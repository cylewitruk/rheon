//! An OpenAI-compatible HTTP server for rheon's engines.
//!
//! The engine is synchronous and owned by one thread, which runs one admitted request at a time, in order of arrival; the HTTP side
//! is asynchronous. Every request is read, encoded and checked before it is admitted, so every refusal is an HTTP status before any
//! reply byte. What the model sees and says is `rheon-chat`'s runner's; the server reshapes, counts and sends.

#![forbid(unsafe_code)]

mod chat;
mod completions;
mod engine;
mod error;
mod fields;
mod log;
mod progress;
mod respond;
mod responses;
mod seal;
mod stamp;
mod store;

use std::{
    convert::Infallible,
    marker::PhantomData,
    mem,
    num::NonZeroUsize,
    sync::Arc,
    time::{Duration, Instant},
};

use axum::{
    Json, Router,
    body::Bytes,
    extract::{self, DefaultBodyLimit, FromRequest as _, State, rejection::BytesRejection},
    http::{HeaderValue, StatusCode},
    response::{
        IntoResponse as _, Response,
        sse::{self, KeepAlive, Sse},
    },
    routing::{get, post},
};
use futures_util::{StreamExt as _, stream};
use rheon_chat::{Format, Prepared, Request, prepare, prepare_raw};
use rheon_core::error::Cause;
use rheon_sample::{Mode, TokenEngine};
use serde_json::{Value, json};
use tokio::{
    sync::{
        mpsc,
        oneshot::{self, error::TryRecvError},
    },
    task,
};

pub use engine::{Inspection, State as EngineState};
pub use error::ApiError;
pub use log::Lines;
pub use stamp::Stamps;

use chat::{Counts, Delta, Head, Shaping, Whole};
use engine::{Ended, Job, Out, Queue, Refused, Stop};
use log::Log;
use progress::Progress;
use seal::Sealer;
pub use seal::{SealError, SealingKey};
use store::Store;

/// The request header whose value a request's telemetry line gives as its label, so that a run's requests can be told from others'.
pub const LABEL: &str = "x-rheon-label";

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
    /// How many chunks of a reply may wait for its client before the engine waits for room.
    pub buffer: NonZeroUsize,
    /// The most time the engine may wait for room in one request's buffer, over all its choices, before the request is cancelled.
    /// `None` is no budget.
    pub send_budget: Option<Duration>,
    /// Whether each read also saves a point where the generation prefix starts.
    pub mark_prefix: bool,
    /// How many Responses are held for `previous_response_id`, the oldest dropped first; none, for 0.
    pub held: usize,
    /// The key that seals reasoning in Responses; else one made when the server starts.
    pub sealing_key: Option<SealingKey>,
    /// How ids, times and sealing nonces are made.
    pub stamps: Stamps,
    /// Where telemetry goes.
    pub telemetry: Lines,
    /// Where traces go, if anywhere: each request's body and the ids the engine gave it, for replay.
    pub traces: Option<Lines>,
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
            buffer: NonZeroUsize::new(64).unwrap_or(NonZeroUsize::MIN),
            send_budget: None,
            mark_prefix: false,
            held: 256,
            sealing_key: None,
            stamps: Stamps::Random,
            telemetry: Lines::Stderr,
            traces: None,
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
    status: Arc<Inspection>,
    log: Log,
    /// Where traces go, if anywhere.
    traces: Option<Log>,
    /// When the server started, as `/v1/models` gives it.
    created: u64,
    /// When the server started, for traces' arrival times.
    started: Instant,
    /// Responses held for `previous_response_id`.
    store: Store,
    /// What seals reasoning in Responses.
    sealer: Sealer,
}

/// The server's routes, with its engine thread started: it makes the engine with `make` and runs requests on it with `format`.
///
/// Returns an error before starting the engine if the OS cannot supply a missing sealing key.
pub fn router<F, E, M>(config: Config, format: F, make: M) -> Result<Router, SealError>
where
    F: Format + Send + Sync + 'static,
    F::Limits: Send + 'static,
    E: TokenEngine + 'static,
    M: FnOnce() -> Result<E, Cause> + Send + 'static,
{
    router_with_inspection(config, format, make, |_| {}).map(|(router, _)| router)
}

/// Starts a router with a local inspection handle. The engine thread invokes
/// `on_fault` once after releasing queued callers, before waiting for shutdown.
/// The handle can outlive both the router and the engine.
///
/// Returns an error before starting the engine if the OS cannot supply a missing sealing key.
pub fn router_with_inspection<F, E, M>(
    config: Config,
    format: F,
    make: M,
    on_fault: impl FnOnce(&mut E) + Send + 'static,
) -> Result<(Router, Arc<Inspection>), SealError>
where
    F: Format + Send + Sync + 'static,
    F::Limits: Send + 'static,
    E: TokenEngine + 'static,
    M: FnOnce() -> Result<E, Cause> + Send + 'static,
{
    let sealer = Sealer::new(config.sealing_key, &config.model)?;
    Ok(start(config, format, make, on_fault, sealer))
}

/// Starts the engine and mounts the handlers with an initialized sealer.
fn start<F, E, M>(
    mut config: Config,
    format: F,
    make: M,
    on_fault: impl FnOnce(&mut E) + Send + 'static,
    sealer: Sealer,
) -> (Router, Arc<Inspection>)
where
    F: Format + Send + Sync + 'static,
    F::Limits: Send + 'static,
    E: TokenEngine + 'static,
    M: FnOnce() -> Result<E, Cause> + Send + 'static,
{
    let format = Arc::new(format);
    let (queue, inbox) = engine::queue(config.queue);
    let status = Arc::new(Inspection::default());
    let log = Log::start(mem::take(&mut config.telemetry));
    let traces = config.traces.take().map(Log::start);
    engine::spawn(
        Arc::clone(&format),
        make,
        inbox,
        Arc::clone(&status),
        (log.clone(), traces.clone()),
        config.send_budget,
        on_fault,
    );
    let body_limit = config
        .body_limit
        .map_or_else(DefaultBodyLimit::disable, DefaultBodyLimit::max);
    let shared = Arc::new(Shared {
        created: config.stamps.now(),
        started: Instant::now(),
        traces,
        store: Store::new(config.held),
        sealer,
        config,
        format,
        queue,
        status: Arc::clone(&status),
        log,
    });
    let router = Router::new()
        .route("/v1/chat/completions", post(chat_completions::<F>))
        .route("/v1/completions", post(text_completions::<F>))
        .route("/v1/responses", post(respond::create::<F>))
        .route("/v1/models", get(models::<F>))
        .route("/health", get(health::<F>))
        .layer(body_limit)
        .with_state(shared);
    (router, status)
}

impl<F: Format> Shared<F> {
    /// Starts `request`'s telemetry line, labelled as its header asks, and its trace line if traces are written; then reads its body.
    async fn receive(
        &self,
        endpoint: &str,
        request: extract::Request,
    ) -> (Trace, Result<Bytes, BytesRejection>) {
        let mut trace = self.trace(endpoint, request.headers().get(LABEL));
        let body = Bytes::from_request(request, &()).await;
        if body.is_ok() {
            trace.mark("received_s");
        }
        (trace, body)
    }

    /// The telemetry line of a request arriving now, labelled `label`, and its trace line if traces are written.
    fn trace(&self, endpoint: &str, label: Option<&HeaderValue>) -> Trace {
        let mut trace = Trace::new(self.log.clone(), endpoint);
        let arrived = (trace.arrived - self.started).as_secs_f64();
        trace.set("arrived_s", json!(arrived));
        let label = label.map(|label| String::from_utf8_lossy(label.as_bytes()));
        trace.set("label", json!(label));
        if let Some(traces) = &self.traces {
            let line = json!({"id": null, "endpoint": endpoint, "arrived_s": arrived});
            trace.record = Some((traces.clone(), line));
        }
        trace
    }
}

/// `GET /health`: 200 once the engine is ready, 503 before, and once it stopped; with how many requests wait.
async fn health<F: Format>(State(shared): State<Arc<Shared<F>>>) -> Response {
    let (status, word) = match shared.status.state() {
        EngineState::Ready => (StatusCode::OK, "ready"),
        EngineState::Starting => (StatusCode::SERVICE_UNAVAILABLE, "starting"),
        EngineState::Faulted => (StatusCode::SERVICE_UNAVAILABLE, "faulted"),
        EngineState::Stopped => (StatusCode::SERVICE_UNAVAILABLE, "stopped"),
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
    /// What the engine has done of the request, once it is admitted.
    progress: Option<Arc<Progress>>,
    /// The request's trace line, and where it goes, if traces are written.
    record: Option<(Log, Value)>,
}

impl Trace {
    fn new(log: Log, endpoint: &str) -> Self {
        Self {
            log,
            arrived: Instant::now(),
            line: json!({"endpoint": endpoint, "id": null, "encoded_s": null, "unknown": []}),
            written: false,
            progress: None,
            record: None,
        }
    }

    /// Records `value` under `key` in the trace line, if traces are written; `value` is made only then.
    fn traced(&mut self, key: &str, value: impl FnOnce() -> Value) {
        if let Some((_, record)) = &mut self.record {
            record[key] = value();
        }
    }

    /// Keeps sealing diagnostics in the local trace only.
    fn seal_error(&mut self, error: &SealError) -> ApiError {
        self.traced("sealing_error", || json!(error.to_string()));
        ApiError::execution()
    }

    /// Whether traces are written.
    const fn tracing(&self) -> bool {
        self.record.is_some()
    }

    /// The request's id, for the engine's trace line, if traces are written.
    fn traced_id(&self) -> Option<String> {
        self.record.as_ref()?;
        self.line["id"].as_str().map(str::to_owned)
    }

    /// Records `value` under `key`.
    fn set(&mut self, key: &str, value: Value) {
        self.line[key] = value;
    }

    /// Records the time since arrival under `key`, once.
    fn mark(&mut self, key: &str) {
        if self.line.get(key).is_none_or(Value::is_null) {
            self.set(key, json!(self.arrived.elapsed().as_secs_f64()));
        }
    }

    /// Records a request admitted to the queue at `at`, whose runs `progress` follows.
    fn admitted(&mut self, at: Instant, progress: Arc<Progress>) {
        self.set("admitted_s", json!((at - self.arrived).as_secs_f64()));
        self.progress = Some(progress);
    }

    /// Writes the line, with how the request ended.
    fn write(&mut self, status: Value) {
        let ended = match self.progress.take() {
            Some(progress) => progress.record(self.arrived, &mut self.line),
            None => Instant::now(),
        };
        if let Some((traces, mut record)) = self.record.take() {
            record["id"] = self.line["id"].clone();
            record["status"] = status.clone();
            traces.line(record);
        }
        self.line["status"] = status;
        self.line["ended_s"] = json!((ended - self.arrived).as_secs_f64());
        self.log.line(self.line.take());
        self.written = true;
    }

    /// Writes the line of a request refused with `error`.
    fn refused(&mut self, error: &ApiError) {
        self.set("error", json!({"param": error.param, "code": error.code}));
        self.write(json!(error.status.as_u16()));
    }
}

impl Drop for Trace {
    fn drop(&mut self) {
        if !self.written {
            self.write(json!("cancelled"));
        }
    }
}

/// Sets a request's stop flag when dropped: when its client leaves, or once it has ended.
struct StopOnDrop(Arc<Stop>);

impl Drop for StopOnDrop {
    fn drop(&mut self) {
        self.0.set();
    }
}

/// How an API shaped as Chat Completions wraps its choices' deltas, whole and streamed.
trait Envelope: Send + 'static {
    /// What a choice keeps as it goes.
    type Choice: Default + Send;
    /// Whether a choice starts with its role.
    const ROLE: bool;
    /// The chunk of choice `index`'s `delta`.
    fn chunk(
        head: &Head<'_>,
        index: u32,
        delta: &Delta,
        choice: &mut Self::Choice,
        include_usage: bool,
    ) -> Value;
    /// Adds `delta` to a whole choice.
    fn add(choice: &mut Self::Choice, delta: Delta);
    /// The whole reply.
    fn whole(head: &Head<'_>, choices: Vec<Self::Choice>, counts: &[Counts]) -> Value;
    /// The last chunk of a stream that ends with usage.
    fn usage_chunk(head: &Head<'_>, counts: &[Counts]) -> Value;
}

/// Chat Completions' envelope.
struct ChatApi;

impl Envelope for ChatApi {
    type Choice = Whole;
    const ROLE: bool = true;

    fn chunk(
        head: &Head<'_>,
        index: u32,
        delta: &Delta,
        _choice: &mut Whole,
        include_usage: bool,
    ) -> Value {
        chat::chunk(head, index, delta, include_usage)
    }

    fn add(choice: &mut Whole, delta: Delta) {
        choice.add(delta);
    }

    fn whole(head: &Head<'_>, choices: Vec<Whole>, counts: &[Counts]) -> Value {
        chat::whole(head, choices, counts)
    }

    fn usage_chunk(head: &Head<'_>, counts: &[Counts]) -> Value {
        chat::usage_chunk(head, counts)
    }
}

/// Text completions' envelope.
struct TextApi;

impl Envelope for TextApi {
    type Choice = completions::Choice;
    const ROLE: bool = false;

    fn chunk(
        head: &Head<'_>,
        index: u32,
        delta: &Delta,
        choice: &mut completions::Choice,
        include_usage: bool,
    ) -> Value {
        let piece = choice.piece(index, delta, head.logprobs);
        completions::chunk(head, piece, include_usage)
    }

    fn add(choice: &mut completions::Choice, delta: Delta) {
        choice.add(&delta);
    }

    fn whole(head: &Head<'_>, choices: Vec<completions::Choice>, counts: &[Counts]) -> Value {
        completions::whole(head, choices, counts)
    }

    fn usage_chunk(head: &Head<'_>, counts: &[Counts]) -> Value {
        completions::usage_chunk(head, counts)
    }
}

/// What the reply to a request admitted to the queue says of it.
struct Admitted {
    id: String,
    created: u64,
    logprobs: bool,
    stream: bool,
    include_usage: bool,
}

impl Admitted {
    fn head<'a>(&'a self, model: &'a str) -> Head<'a> {
        Head {
            id: &self.id,
            created: self.created,
            model,
            logprobs: self.logprobs,
        }
    }
}

/// `POST /v1/chat/completions`, whole or streamed, writing one telemetry line however it ends.
async fn chat_completions<F>(
    State(shared): State<Arc<Shared<F>>>,
    request: extract::Request,
) -> Response
where
    F: Format + Send + Sync + 'static,
    F::Limits: Send + 'static,
{
    let (mut trace, body) = shared.receive("chat.completions", request).await;
    match admit(&shared, body, &mut trace).await {
        Err(error) => {
            trace.refused(&error);
            error.into_response()
        }
        Ok((admitted, queued)) => {
            answer::<F, ChatApi>(shared, admitted, queued.answering(trace)).await
        }
    }
}

/// `POST /v1/completions`, whole or streamed, writing one telemetry line however it ends.
async fn text_completions<F>(
    State(shared): State<Arc<Shared<F>>>,
    request: extract::Request,
) -> Response
where
    F: Format + Send + Sync + 'static,
    F::Limits: Send + 'static,
{
    let (mut trace, body) = shared.receive("completions", request).await;
    match admit_text(&shared, body, &mut trace).await {
        Err(error) => {
            trace.refused(&error);
            error.into_response()
        }
        Ok((admitted, queued)) => {
            answer::<F, TextApi>(shared, admitted, queued.answering(trace)).await
        }
    }
}

/// Reads, checks, encodes and admits a completions request.
async fn admit_text<F>(
    shared: &Shared<F>,
    body: Result<Bytes, BytesRejection>,
    trace: &mut Trace,
) -> Result<(Admitted, Queued), ApiError>
where
    F: Format + Send + Sync + 'static,
    F::Limits: Send + 'static,
{
    let body = json_body(body, trace)?;
    trace.set("unknown", json!(completions::unknown(&body)));
    let parsed = completions::parse(&body, &shared.config)?;
    let id = shared.config.stamps.id("cmpl-");
    trace.set("id", json!(id));
    trace.set("stream", json!(parsed.stream));
    let created = shared.config.stamps.now();
    let (prompt, request) = (parsed.prompt, parsed.request);
    let queued = enqueue(
        shared,
        move |format: &F| prepare_raw(format, &prompt, &request),
        parsed.n,
        trace,
    )
    .await
    .map_err(completions::respelled)?;
    let admitted = Admitted {
        id,
        created,
        logprobs: queued.logprobs,
        stream: parsed.stream,
        include_usage: parsed.include_usage,
    };
    Ok((admitted, queued))
}

/// Reads, checks, encodes and admits a Chat Completions request.
async fn admit<F>(
    shared: &Shared<F>,
    body: Result<Bytes, BytesRejection>,
    trace: &mut Trace,
) -> Result<(Admitted, Queued), ApiError>
where
    F: Format + Send + Sync + 'static,
    F::Limits: Send + 'static,
{
    let body = json_body(body, trace)?;
    trace.set("unknown", json!(chat::unknown(&body)));
    let parsed = chat::parse(&body, &shared.config)?;
    held(&*shared.format, &parsed.request)?;
    let id = shared.config.stamps.id("chatcmpl-");
    trace.set("id", json!(id));
    trace.set("stream", json!(parsed.stream));
    let created = shared.config.stamps.now();
    let (stream, include_usage) = (parsed.stream, parsed.include_usage);
    let request = parsed.request;
    let queued = enqueue(
        shared,
        move |format: &F| prepare(format, &request),
        parsed.n,
        trace,
    )
    .await?;
    let admitted = Admitted {
        id,
        created,
        logprobs: queued.logprobs,
        stream,
        include_usage,
    };
    Ok((admitted, queued))
}

/// A request body as JSON.
/// The request's body as JSON, recorded in its trace line as received.
fn json_body(body: Result<Bytes, BytesRejection>, trace: &mut Trace) -> Result<Value, ApiError> {
    let body = body.map_err(|rejection| ApiError {
        status: rejection.status(),
        ..ApiError::invalid(None, rejection.body_text())
    })?;
    let read = serde_json::from_slice::<Value>(&body);
    trace.traced("body", || match &read {
        Ok(value) => value.clone(),
        Err(_) => json!(String::from_utf8_lossy(&body)),
    });
    read.map_err(|error| ApiError::invalid(None, format!("the body isn't JSON: {error}")))
}

/// Refuses a tool choice the family can't hold, naming the field that goes beyond it: `parallel_tool_calls` if the choice alone
/// is held.
fn held<F: Format>(format: &F, request: &Request) -> Result<(), ApiError> {
    let (choice, parallel) = (&request.tool_choice, request.parallel_tool_calls);
    if request.conversation.tools.is_empty() || format.holds(choice, parallel) {
        return Ok(());
    }
    let param = if !parallel && format.holds(choice, true) {
        "parallel_tool_calls"
    } else {
        "tool_choice"
    };
    Err(ApiError::unsupported_value(
        param,
        format!(
            "this model's family can't hold the tool choice {choice:?} with parallel_tool_calls {parallel}"
        ),
    ))
}

/// A request being answered, whole or streamed: where its outcome comes from, its stop flag and its telemetry. Dropped before its
/// line is written (its client left), it records how the engine ended the request, if otherwise than by that: a spent budget, known as
/// soon as the engine spends it, a failure it has sent, or the request dropped as the engine stopped. Else the line says cancelled.
struct Answering {
    done: oneshot::Receiver<Ended>,
    stop: StopOnDrop,
    trace: Trace,
}

impl Answering {
    /// How the engine ended the request, once its choices have all come: the error it answers with, if it didn't finish.
    async fn outcome(&mut self) -> Option<ApiError> {
        match (&mut self.done).await {
            Ok(ended) => unfinished(ended),
            Err(_) => Some(stopped_during()),
        }
    }
}

impl Drop for Answering {
    fn drop(&mut self) {
        if self.trace.written {
            return;
        }
        let error = match self.done.try_recv() {
            Ok(ended @ Ended::Failed(_)) => unfinished(ended),
            _ if self.stop.0.spent() => Some(ApiError::send_budget()),
            Ok(Ended::Done | Ended::Cancelled) | Err(TryRecvError::Empty) => None,
            Ok(ended) => unfinished(ended),
            Err(TryRecvError::Closed) => Some(stopped_during()),
        };
        if let Some(error) = error {
            self.trace.refused(&error);
        }
    }
}

/// The first output decides whether to send stream headers or an HTTP error.
struct StreamOutput {
    first: Option<Out>,
    rest: mpsc::Receiver<Out>,
}

impl StreamOutput {
    /// Leave an early failure on the ordinary HTTP path for every endpoint.
    async fn begin(
        (mut rest, mut answering): (mpsc::Receiver<Out>, Answering),
    ) -> Result<(Self, Answering), Response> {
        let Some(first) = rest.recv().await else {
            let error = answering.outcome().await.unwrap_or_else(stopped_during);
            answering.trace.refused(&error);
            return Err(error.into_response());
        };
        Ok((
            Self {
                first: Some(first),
                rest,
            },
            answering,
        ))
    }

    /// Consume the prefetched output before reading the rest of the stream.
    async fn recv(&mut self) -> Option<Out> {
        if let Some(first) = self.first.take() {
            Some(first)
        } else {
            self.rest.recv().await
        }
    }
}

/// A request in the queue: where its choices come from, and what answering it takes.
struct Queued {
    /// Whether log probabilities were asked for.
    logprobs: bool,
    out: mpsc::Receiver<Out>,
    done: oneshot::Receiver<Ended>,
    stop: StopOnDrop,
}

impl Queued {
    /// Where its choices come from, and what answers it, its telemetry in `trace`.
    fn answering(self, trace: Trace) -> (mpsc::Receiver<Out>, Answering) {
        let answering = Answering {
            done: self.done,
            stop: self.stop,
            trace,
        };
        (self.out, answering)
    }
}

/// Encodes and checks a request with `prepare` off the async side, then admits `n` choices of it to the queue.
async fn enqueue<F>(
    shared: &Shared<F>,
    prepare: impl FnOnce(&F) -> rheon_chat::Result<Prepared<F>> + Send + 'static,
    n: u32,
    trace: &mut Trace,
) -> Result<Queued, ApiError>
where
    F: Format + Send + Sync + 'static,
    F::Limits: Send + 'static,
{
    let prepared = {
        let format = Arc::clone(&shared.format);
        let (prepared, took) = task::spawn_blocking(move || {
            let started = Instant::now();
            (prepare(&*format), started.elapsed())
        })
        .await
        .map_err(|error| {
            trace.traced("preparation_task", || {
                json!({
                    "panic": error.is_panic(),
                    "cancelled": error.is_cancelled(),
                })
            });
            ApiError::execution()
        })?;
        trace.set("encoding_s", json!(took.as_secs_f64()));
        prepared?
    };
    let logprobs = prepared.request().choosing.logprobs.is_some();
    trace.mark("encoded_s");
    // As a request would give it, so it can be sent again.
    let seed = prepared.request().choosing.seed.map(u64::cast_signed);
    trace.set("seed", json!(seed));
    trace.set("settings", settings(&*shared.format, &prepared));
    trace.set("prompt", json!(prepared.encoded().ids.len()));
    match shared.status.state() {
        EngineState::Faulted => return Err(ApiError::execution()),
        EngineState::Stopped => return Err(ApiError::engine("the engine has stopped")),
        EngineState::Starting | EngineState::Ready => {}
    }
    let (sender, out) = mpsc::channel(shared.config.buffer.get());
    let (finished, done) = oneshot::channel();
    let stop = Arc::new(Stop::default());
    let progress = Arc::new(Progress::default());
    let admitted = Instant::now();
    shared
        .queue
        .admit(Job {
            prepared,
            n,
            logprobs,
            out: sender,
            done: finished,
            stop: Arc::clone(&stop),
            progress: Arc::clone(&progress),
            traced: trace.traced_id(),
        })
        .map_err(|refused| match refused {
            _ if shared.status.fault().is_some() => ApiError::execution(),
            Refused::Full => ApiError::busy("the server is busy: its queue is full"),
            Refused::Stopped => ApiError::engine("the engine has stopped"),
        })?;
    trace.admitted(admitted, progress);
    Ok(Queued {
        logprobs,
        out,
        done,
        stop: StopOnDrop(stop),
    })
}

/// How `prepared` chooses, resolved with `format`'s defaults, and the most ids a reply may have.
fn settings<F: Format>(format: &F, prepared: &Prepared<F>) -> Value {
    // As the shortest decimal that reads back the same, so as it was given.
    let number = |x: f32| json!(x.to_string().parse::<f64>().ok());
    let chooser = prepared.chooser(format, 0);
    let mut settings = match chooser.mode {
        Mode::Greedy => json!({"temperature": 0.0}),
        Mode::Sampled(sampling) => json!({
            "temperature": number(sampling.temperature),
            "top_p": number(sampling.top_p),
            "top_k": sampling.top_k,
            "min_p": number(sampling.min_p),
        }),
    };
    settings["presence_penalty"] = number(chooser.penalties.presence);
    settings["frequency_penalty"] = number(chooser.penalties.frequency);
    settings["max_tokens"] = json!(prepared.limit());
    settings
}

/// A request's choices as they are made: each one's shaping, and its counts once it ended.
#[derive(Default)]
struct Choices {
    shaping: Vec<Shaping>,
    counts: Vec<Counts>,
}

impl Choices {
    /// The deltas of `out`, and the choice they belong to, if they have any; with `role`, the choice's role first, when it starts.
    fn take<F: Format>(
        &mut self,
        format: &F,
        stamps: &Stamps,
        out: Out,
        role: bool,
    ) -> (u32, Vec<Delta>) {
        let choice = match &out {
            Out::Event(choice, _) | Out::Text(choice, _) | Out::Ended(choice, _) => *choice,
        };
        let mut deltas = Vec::new();
        let at = choice as usize;
        while self.shaping.len() <= at {
            self.shaping.push(Shaping::default());
            if role {
                deltas.push(chat::role());
            }
        }
        let shaping = &mut self.shaping[at];
        match out {
            Out::Event(_, event) => deltas.extend(shaping.event(stamps, event)),
            Out::Text(_, pick) => shaping.text(format, &pick),
            Out::Ended(_, report) => {
                deltas.extend(shaping.end(report.finish));
                self.counts.push(Counts::of(&report));
            }
        }
        (choice, deltas)
    }
}

/// What a request the engine thread dropped answers, as it stopped.
fn stopped_during() -> ApiError {
    ApiError::engine("the engine stopped during the request")
}

/// The error a request that didn't finish answers with, if its client is still there to read it.
fn unfinished(ended: Ended) -> Option<ApiError> {
    match ended {
        Ended::Done => None,
        Ended::Failed(error) => Some(error.into()),
        Ended::OutOfBudget => Some(ApiError::send_budget()),
        Ended::Cancelled => Some(ApiError::engine("the request was cancelled")),
    }
}

/// The reply to an admitted request, whole or streamed as it asked.
async fn answer<F, A>(
    shared: Arc<Shared<F>>,
    admitted: Admitted,
    queued: (mpsc::Receiver<Out>, Answering),
) -> Response
where
    F: Format + Send + Sync + 'static,
    F::Limits: Send + 'static,
    A: Envelope,
{
    if admitted.stream {
        match StreamOutput::begin(queued).await {
            Ok(started) => streamed::<F, A>(shared, admitted, started),
            Err(response) => response,
        }
    } else {
        whole::<F, A>(&shared, &admitted, queued).await
    }
}

/// A whole reply: every chunk read as it comes, then the outcome.
async fn whole<F: Format, A: Envelope>(
    shared: &Shared<F>,
    admitted: &Admitted,
    (mut out, mut answering): (mpsc::Receiver<Out>, Answering),
) -> Response {
    let mut choices = Choices::default();
    let mut wholes: Vec<A::Choice> = Vec::new();
    while let Some(out) = out.recv().await {
        let (choice, deltas) = choices.take(&*shared.format, &shared.config.stamps, out, A::ROLE);
        let at = choice as usize;
        wholes.resize_with(wholes.len().max(at + 1), A::Choice::default);
        for delta in deltas {
            A::add(&mut wholes[at], delta);
        }
    }
    if let Some(error) = answering.outcome().await {
        answering.trace.refused(&error);
        return error.into_response();
    }
    let reply = A::whole(
        &admitted.head(&shared.config.model),
        wholes,
        &choices.counts,
    );
    answering.trace.write(json!(200));
    Json(reply).into_response()
}

/// A streamed reply, its state: the request, what its choices have given, and what answering it takes, which go with the stream.
struct Streaming<F: Format, A: Envelope> {
    shared: Arc<Shared<F>>,
    admitted: Admitted,
    out: StreamOutput,
    answering: Answering,
    choices: Choices,
    sent: Vec<A::Choice>,
    over: bool,
    envelope: PhantomData<A>,
}

impl<F: Format, A: Envelope> Streaming<F, A> {
    /// The next events: a chunk's deltas as they come, then the end.
    async fn next(mut self) -> Option<(Vec<sse::Event>, Self)> {
        if self.over {
            return None;
        }
        let events = if let Some(out) = self.out.recv().await {
            self.chunks(out)
        } else {
            self.over = true;
            self.end().await
        };
        Some((events, self))
    }

    fn chunks(&mut self, out: Out) -> Vec<sse::Event> {
        let (format, stamps) = (&*self.shared.format, &self.shared.config.stamps);
        let (choice, deltas) = self.choices.take(format, stamps, out, A::ROLE);
        let head = self.admitted.head(&self.shared.config.model);
        let at = choice as usize;
        self.sent
            .resize_with(self.sent.len().max(at + 1), A::Choice::default);
        let sent = &mut self.sent[at];
        let include_usage = self.admitted.include_usage;
        if deltas.iter().any(Delta::shows) {
            self.answering.trace.mark("first_delta_s");
        }
        deltas
            .into_iter()
            .map(|delta| {
                let chunk = A::chunk(&head, choice, &delta, sent, include_usage);
                sse::Event::default().data(chunk.to_string())
            })
            .collect()
    }

    /// After the last chunk: usage and `[DONE]`, or the error, with no `[DONE]` after it.
    async fn end(&mut self) -> Vec<sse::Event> {
        if let Some(error) = self.answering.outcome().await {
            self.answering.trace.refused(&error);
            return vec![sse::Event::default().data(error.body().to_string())];
        }
        let mut events = Vec::new();
        if self.admitted.include_usage {
            let head = self.admitted.head(&self.shared.config.model);
            let chunk = A::usage_chunk(&head, &self.choices.counts);
            events.push(sse::Event::default().data(chunk.to_string()));
        }
        events.push(sse::Event::default().data("[DONE]"));
        self.answering.trace.write(json!(200));
        events
    }
}

/// A streamed reply: its chunks as the engine makes them, with keep-alives after the first output.
fn streamed<F, A>(
    shared: Arc<Shared<F>>,
    admitted: Admitted,
    (out, answering): (StreamOutput, Answering),
) -> Response
where
    F: Format + Send + Sync + 'static,
    F::Limits: Send + 'static,
    A: Envelope,
{
    let streaming = Streaming::<F, A> {
        shared,
        admitted,
        out,
        answering,
        choices: Choices::default(),
        sent: Vec::new(),
        over: false,
        envelope: PhantomData,
    };
    let events = stream::unfold(streaming, Streaming::next)
        .flat_map(stream::iter)
        .map(Ok::<_, Infallible>);
    Sse::new(events)
        .keep_alive(KeepAlive::default())
        .into_response()
}

#[cfg(test)]
mod tests {
    use std::sync::mpsc;

    use axum::{
        body::{self, Body},
        http::Request as HttpRequest,
    };
    use rheon_chat::testing::{Made, Scripted, script};
    use tower::ServiceExt as _;

    use super::*;

    /// Whole and streamed responses hide the cause that the local trace records.
    #[tokio::test]
    async fn sealing_failure_stays_local() {
        for stream in [false, true] {
            let (sender, traces) = mpsc::channel();
            let mut config = Config::new("made");
            config.traces = Some(Lines::To(sender));
            let output = script("why</think>Hello.<end>");
            let (router, _) = start(
                config,
                Made::new(),
                move || Ok(Scripted::new(output)),
                |_| {},
                Sealer::failing(),
            );

            let request = json!({
                "model": "made", "input": "hi", "stream": stream,
                "include": ["reasoning.encrypted_content"],
            });
            let request = HttpRequest::post("/v1/responses")
                .header("content-type", "application/json")
                .body(Body::from(request.to_string()))
                .unwrap();
            let response = router.oneshot(request).await.unwrap();
            let status = response.status();
            let bytes = body::to_bytes(response.into_body(), usize::MAX)
                .await
                .unwrap();
            let text = std::str::from_utf8(&bytes).unwrap();

            if stream {
                assert_eq!(status, StatusCode::OK);
                assert!(text.contains("response.failed"));
                assert!(text.contains("the engine failed"));
            } else {
                assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
                assert_eq!(
                    serde_json::from_slice::<Value>(&bytes).unwrap(),
                    ApiError::execution().body()
                );
            }
            assert!(!text.contains("no nonce"));

            let local = traces
                .try_iter()
                .find(|line| line.get("sealing_error").is_some())
                .unwrap();
            assert_eq!(local["sealing_error"], "no nonce");
        }
    }

    /// The line of a request dropped unanswered, its engine having ended it as `ended`, if it has, with `stop` set as it is.
    fn dropped(stop: Stop, ended: Option<Ended>) -> Value {
        let (lines, written) = mpsc::channel();
        let trace = Trace::new(Log::start(Lines::To(lines)), "chat.completions");
        let (outcome, done) = oneshot::channel();
        // Kept if the engine hasn't sent the outcome yet.
        let _pending = match ended {
            Some(ended) => {
                outcome.send(ended).unwrap();
                None
            }
            None => Some(outcome),
        };
        drop(Answering {
            done,
            stop: StopOnDrop(Arc::new(stop)),
            trace,
        });
        let line = written.recv_timeout(Duration::from_secs(10)).unwrap();
        assert!(written.recv().is_err(), "a second line");
        line
    }

    #[test]
    fn a_reply_dropped_unanswered_says_how_the_engine_ended_it() {
        // A budget spent is known before the outcome comes.
        let stop = Stop::default();
        stop.spend();
        let line = dropped(stop, None);
        assert_eq!(
            (&line["status"], &line["error"]["code"]),
            (&json!(503), &json!("send_budget"))
        );
        let failed = Some(Ended::Failed(rheon_core::Error::WorkerLost.into()));
        let spent = Stop::default();
        spent.spend();
        assert_eq!(dropped(spent, failed)["status"], 500);
        for ended in [None, Some(Ended::Done), Some(Ended::Cancelled)] {
            assert_eq!(dropped(Stop::default(), ended)["status"], "cancelled");
        }
    }
}
