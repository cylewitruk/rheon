//! `POST /v1/responses`: a Responses request admitted to the engine thread, and its reply whole or as named events.

use std::{convert::Infallible, sync::Arc};

use axum::{
    Json,
    body::Bytes,
    extract::{State, rejection::BytesRejection},
    response::{
        IntoResponse as _, Response,
        sse::{self, KeepAlive, Sse},
    },
};
use futures_util::{StreamExt as _, stream};
use rheon_chat::{Finish, Format, prepare};
use serde_json::{Value, json};

use crate::{
    ApiError, Queued, Shared, Trace,
    chat::Counts,
    dropped,
    engine::Out,
    enqueue, held, json_body, outcome,
    responses::{self, Head, Make, Named, Outputs, Reading},
    unfinished,
};

/// A Responses request admitted to the queue.
struct Admitted {
    head: Head,
    stream: bool,
    store: bool,
    history: Vec<Value>,
    outputs: Outputs,
    queued: Queued,
}

/// `POST /v1/responses`, whole or streamed, writing one telemetry line however it ends.
pub async fn create<F>(
    State(shared): State<Arc<Shared<F>>>,
    body: Result<Bytes, BytesRejection>,
) -> Response
where
    F: Format + Send + Sync + 'static,
    F::Limits: Send + 'static,
{
    let mut trace = shared.trace("responses");
    match admit(&shared, body, &mut trace).await {
        Err(error) => {
            trace.refused(&error);
            error.into_response()
        }
        Ok(admitted) if admitted.stream => streamed(shared, admitted, trace),
        Ok(admitted) => whole(&shared, admitted, trace).await,
    }
}

/// Reads, checks, encodes and admits a Responses request.
async fn admit<F>(
    shared: &Shared<F>,
    body: Result<Bytes, BytesRejection>,
    trace: &mut Trace,
) -> Result<Admitted, ApiError>
where
    F: Format + Send + Sync + 'static,
    F::Limits: Send + 'static,
{
    let body = json_body(body, trace)?;
    trace.set("unknown", json!(responses::unknown(&body)));
    let reading = Reading {
        config: &shared.config,
        store: &shared.store,
        sealer: &shared.sealer,
        defaults: shared.format.defaults(),
    };
    let parsed = responses::parse(&body, &reading)?;
    if trace.tracing() && responses::resolved(&body) {
        trace.traced("items", || {
            json!(responses::plain(&parsed.history, &shared.sealer))
        });
    }
    held(&*shared.format, &parsed.request)?;
    let id = shared.config.stamps.id("resp_");
    trace.set("id", json!(id));
    trace.set("stream", json!(parsed.stream));
    let head = Head {
        id,
        created: shared.config.stamps.now(),
        model: shared.config.model.clone(),
        echo: parsed.echo,
    };
    let outputs = Outputs::new(parsed.include.sealed, parsed.include.logprobs);
    let request = parsed.request;
    let queued = enqueue(
        shared,
        move |format: &F| prepare(format, &request),
        1,
        trace,
    )
    .await
    .map_err(responses::respelled)?;
    Ok(Admitted {
        head,
        stream: parsed.stream,
        store: parsed.store,
        history: parsed.history,
        outputs,
        queued,
    })
}

/// A response as it is made: its output, its counts once its reply ended, and why it ended.
struct Making {
    admitted: Admitted,
    counts: Option<Counts>,
}

impl Making {
    /// The events of `out`.
    fn take<F: Format>(&mut self, shared: &Shared<F>, out: Out) -> Result<Vec<Named>, String> {
        let make = Make {
            stamps: &shared.config.stamps,
            sealer: &shared.sealer,
        };
        let outputs = &mut self.admitted.outputs;
        match out {
            Out::Event(_, event) => outputs.event(&make, event),
            Out::Text(_, pick) => {
                outputs.text(&*shared.format, &pick);
                Ok(Vec::new())
            }
            Out::Ended(_, report) => {
                self.counts = Some(Counts::of(&report));
                outputs.end(&make, report.finish)
            }
        }
    }

    /// The finished response, held if asked, before it is sent.
    fn finished<F: Format>(&self, shared: &Shared<F>) -> Value {
        let counts = self.counts.as_ref();
        let status = if counts.is_some_and(|counts| counts.finish == Finish::Limit) {
            "incomplete"
        } else {
            "completed"
        };
        let output = self.admitted.outputs.items();
        let completed_at = (status == "completed").then(|| shared.config.stamps.now());
        let usage = counts.map_or(Value::Null, responses::usage);
        let response =
            self.admitted
                .head
                .response(status, output, &usage, &Value::Null, completed_at);
        if self.admitted.store {
            let mut history = self.admitted.history.clone();
            history.extend(output.iter().cloned());
            shared.store.hold(self.admitted.head.id.clone(), history);
        }
        response
    }

    /// The response failed with `error`: what was sent, open items incomplete.
    fn failed<F: Format>(&mut self, shared: &Shared<F>, error: &ApiError) -> (Vec<Named>, Value) {
        let make = Make {
            stamps: &shared.config.stamps,
            sealer: &shared.sealer,
        };
        let closing = self.admitted.outputs.fail(&make);
        let error = json!({"code": "server_error", "message": error.message});
        let response = self.admitted.head.response(
            "failed",
            self.admitted.outputs.items(),
            &Value::Null,
            &error,
            None,
        );
        (closing, response)
    }

    fn counts(&self) -> Vec<Counts> {
        self.counts.into_iter().collect()
    }
}

/// A whole response: every event read as it comes, then the outcome.
async fn whole<F: Format>(shared: &Shared<F>, admitted: Admitted, mut trace: Trace) -> Response {
    let mut making = Making {
        admitted,
        counts: None,
    };
    let mut sealing = None;
    while let Some(out) = making.admitted.queued.out.recv().await {
        if let Err(error) = making.take(shared, out) {
            // The response can't be sent: the engine stops, so the next request starts.
            sealing.get_or_insert(error);
            making.admitted.queued.stop.0.set();
        }
    }
    let outcome = match outcome(&mut making.admitted.queued.done).await {
        Ok(outcome) => outcome,
        Err(error) => {
            trace.refused(&error);
            return error.into_response();
        }
    };
    trace.ended(&making.counts(), Some(&outcome));
    if let Some(error) = sealing.map(ApiError::engine).or(unfinished(outcome.ended)) {
        trace.refused(&error);
        return error.into_response();
    }
    let response = making.finished(shared);
    trace.write(json!(200));
    Json(response).into_response()
}

/// A streamed response, its state: the request, its output, its telemetry and the next sequence number.
struct Streaming<F: Format> {
    shared: Arc<Shared<F>>,
    making: Making,
    trace: Trace,
    sequence: u64,
    started: bool,
    over: bool,
}

impl<F: Format> Streaming<F> {
    /// The next events: the response's start, its items' events as they come, then its end.
    async fn next(mut self) -> Option<(Vec<sse::Event>, Self)> {
        if self.over {
            return None;
        }
        let named = if !self.started {
            self.started = true;
            let response = self.making.admitted.head.response(
                "in_progress",
                &[],
                &Value::Null,
                &Value::Null,
                None,
            );
            vec![
                Named::new("response.created", json!({"response": response})),
                Named::new("response.in_progress", json!({"response": response})),
            ]
        } else if let Some(out) = self.making.admitted.queued.out.recv().await {
            self.making.take(&self.shared, out).unwrap_or_else(|error| {
                self.over = true;
                self.making.admitted.queued.stop.0.set();
                self.fail(&ApiError::engine(error))
            })
        } else {
            self.over = true;
            self.end().await
        };
        let delta = |kind: &str| {
            matches!(
                kind,
                "response.output_text.delta"
                    | "response.reasoning_text.delta"
                    | "response.function_call_arguments.delta"
            )
        };
        if named.iter().any(|named| delta(named.kind)) {
            self.trace.mark("first_chunk_s");
        }
        let events = named.into_iter().map(|named| self.sse(named)).collect();
        Some((events, self))
    }

    /// `named` as an SSE event, with its sequence number.
    fn sse(&mut self, mut named: Named) -> sse::Event {
        named.body["sequence_number"] = json!(self.sequence);
        self.sequence += 1;
        sse::Event::default()
            .event(named.kind)
            .data(named.body.to_string())
    }

    /// The terminal event.
    async fn end(&mut self) -> Vec<Named> {
        let ended = match outcome(&mut self.making.admitted.queued.done).await {
            Ok(outcome) => {
                self.trace.ended(&self.making.counts(), Some(&outcome));
                unfinished(outcome.ended)
            }
            Err(error) => Some(error),
        };
        if let Some(error) = ended {
            return self.fail(&error);
        }
        let response = self.making.finished(&self.shared);
        self.trace.write(json!(200));
        let kind = if response["status"] == "incomplete" {
            "response.incomplete"
        } else {
            "response.completed"
        };
        vec![Named::new(kind, json!({"response": response}))]
    }

    /// The events of a failure after the stream started: open items closed, then `response.failed`.
    fn fail(&mut self, error: &ApiError) -> Vec<Named> {
        self.trace.refused(error);
        let (mut named, response) = self.making.failed(&self.shared, error);
        named.push(Named::new("response.failed", json!({"response": response})));
        named
    }
}

impl<F: Format> Drop for Streaming<F> {
    fn drop(&mut self) {
        let counts = self.making.counts();
        let queued = &mut self.making.admitted.queued;
        dropped(&mut self.trace, &counts, &queued.stop.0, &mut queued.done);
    }
}

/// A streamed response: its events as the engine makes them, with comment lines while it waits.
fn streamed<F>(shared: Arc<Shared<F>>, admitted: Admitted, trace: Trace) -> Response
where
    F: Format + Send + Sync + 'static,
    F::Limits: Send + 'static,
{
    let streaming = Streaming {
        shared,
        making: Making {
            admitted,
            counts: None,
        },
        trace,
        sequence: 0,
        started: false,
        over: false,
    };
    let events = stream::unfold(streaming, Streaming::next)
        .flat_map(stream::iter)
        .map(Ok::<_, Infallible>);
    Sse::new(events)
        .keep_alive(KeepAlive::default())
        .into_response()
}
