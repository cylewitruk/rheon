//! A conversation runner: resolve the settings, encode, read, decode with the chooser under the tool choice's limits, stop, and read
//! the reply, giving events.

use std::{
    collections::{VecDeque, hash_map::RandomState},
    hash::{BuildHasher as _, Hasher as _},
    marker::PhantomData,
    path::Path,
    sync::atomic::{AtomicBool, Ordering},
    time::{Duration, Instant},
};

use rheon_sample::{
    Chooser, Fallback, Limit, Logprobs, Mode, Penalties, Pick, Read, Reading, Sampling,
    TokenEngine, ends_after, settings,
};
use rheon_tokens::{Specials, Tokens};
use serde_json::Value;

use crate::{
    Cause, Conversation, Encoded, Error, Event, Format, Limits, Plain, Reader, Region, Result,
    Settings, ToolChoice, tool::permitted,
};

/// How a request asks for tokens to be chosen; what it leaves out comes from the checkpoint.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Choosing {
    /// Above 0 samples; 0 is greedy; `None` takes the checkpoint's.
    pub temperature: Option<f32>,
    /// Top-p.
    pub top_p: Option<f32>,
    /// Top-k.
    pub top_k: Option<u32>,
    /// Min-p.
    pub min_p: Option<f32>,
    /// The seed; one is chosen and reported if `None`.
    pub seed: Option<u64>,
    /// Which choice of one prompt this is.
    pub choice: u32,
    /// Presence and frequency penalties.
    pub penalties: Penalties,
    /// How many of the most likely tokens to report with each pick.
    pub logprobs: Option<u8>,
}

/// A checkpoint's choosing defaults and end tokens: `generation_config.json`, as transformers' `generate` resolves them, its own
/// defaults (top-k 50) where the file says nothing.
#[derive(Clone, Debug, PartialEq)]
pub struct Defaults {
    /// Whether it samples; greedy if not, whatever temperature it lists.
    pub do_sample: bool,
    /// Its temperature.
    pub temperature: f32,
    /// Its top-p.
    pub top_p: f32,
    /// Its top-k.
    pub top_k: Option<u32>,
    /// Its min-p.
    pub min_p: f32,
    /// Its end tokens, if it says any: empty ones (`[]`) end nowhere.
    pub ends: Option<Vec<u32>>,
}

impl Default for Defaults {
    fn default() -> Self {
        Self {
            do_sample: false,
            temperature: 1.0,
            top_p: 1.0,
            top_k: Some(50),
            min_p: 0.0,
            ends: None,
        }
    }
}

impl Defaults {
    /// The defaults of the checkpoint in `folder`: its `generation_config.json`, its end tokens falling back to `fallback`'s.
    pub fn from_folder(folder: &Path, fallback: Fallback<'_>) -> Result<Self> {
        let wrong = |what: String| Error::Request(format!("generation_config.json: {what}"));
        let engine = |error: rheon_core::Error| Error::Request(error.to_string());
        let generation = settings(folder, "generation_config.json")
            .map_err(engine)?
            .unwrap_or(Value::Null);
        let defaults = Self::default();
        let float = |key: &str, default: f32| -> Result<f32> {
            match &generation[key] {
                Value::Null => Ok(default),
                #[expect(clippy::cast_possible_truncation, reason = "sampling settings in f32")]
                value => value
                    .as_f64()
                    .map(|x| x as f32)
                    .ok_or_else(|| wrong(format!("{key} is {value}"))),
            }
        };
        let do_sample = match &generation["do_sample"] {
            Value::Null => defaults.do_sample,
            value => value
                .as_bool()
                .ok_or_else(|| wrong(format!("do_sample is {value}")))?,
        };
        let top_k = match &generation["top_k"] {
            Value::Null => defaults.top_k,
            value => top_k(
                value
                    .as_u64()
                    .and_then(|k| u32::try_from(k).ok())
                    .ok_or_else(|| wrong(format!("top_k is {value}")))?,
            ),
        };
        Ok(Self {
            do_sample,
            temperature: float("temperature", defaults.temperature)?,
            top_p: float("top_p", defaults.top_p)?,
            top_k,
            min_p: float("min_p", defaults.min_p)?,
            ends: ends_after(folder, &generation, fallback).map_err(engine)?,
        })
    }

    /// Its end tokens: none where it says none.
    pub fn end_ids(&self) -> &[u32] {
        self.ends.as_deref().unwrap_or_default()
    }

    /// The chooser a request resolves to: a positive temperature samples, with the request's fields or the checkpoint's; 0 is
    /// greedy; none takes the checkpoint's, greedy unless it samples. A sampled request without a seed gets one.
    pub fn resolve(&self, request: &Choosing, reply_from: usize, drafts: bool) -> Chooser {
        let sampled = match request.temperature {
            Some(t) => t > 0.0,
            None => self.do_sample,
        };
        let mode = if sampled {
            Mode::Sampled(Sampling {
                temperature: request.temperature.unwrap_or(self.temperature),
                top_k: request.top_k.map_or(self.top_k, top_k),
                top_p: request.top_p.unwrap_or(self.top_p),
                min_p: request.min_p.unwrap_or(self.min_p),
                seed: request.seed.unwrap_or_else(random_seed),
            })
        } else {
            Mode::Greedy
        };
        Chooser {
            mode,
            penalties: request.penalties,
            choice: request.choice,
            logprobs: request.logprobs,
            reply_from,
            drafts,
        }
    }
}

/// A seed for a request that gave none.
fn random_seed() -> u64 {
    RandomState::new().build_hasher().finish()
}

/// A top-k as transformers reads it: 0 keeps every token.
const fn top_k(k: u32) -> Option<u32> {
    if k == 0 { None } else { Some(k) }
}

/// A request to the runner.
#[derive(Clone, Debug, Default)]
pub struct Request {
    /// The conversation.
    pub conversation: Conversation,
    /// How to encode it.
    pub settings: Settings,
    /// How to choose.
    pub choosing: Choosing,
    /// What is asked of tool calls.
    pub tool_choice: ToolChoice,
    /// Whether several calls may come in one reply; if not, the reply ends at its first closed, well-formed call.
    pub parallel_tool_calls: bool,
    /// Stop strings, matched in the text the reply shows.
    pub stop: Vec<String>,
    /// The most ids a reply may have, its end token included.
    pub max_tokens: Option<usize>,
    /// The model's context, in ids: a reply also ends where it does, and a longer prompt is refused.
    pub context: Option<usize>,
    /// Whether the read also saves a point where the generation prefix starts.
    pub mark_prefix: bool,
}

/// Why a reply ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Finish {
    /// An end token.
    End(u32),
    /// Its first closed call, with parallel calls off.
    FirstCall,
    /// A stop string.
    Stop,
    /// Its limit or the context's end.
    Limit,
    /// Its stop flag, set while it ran.
    Cancelled,
}

/// What a run gives as it goes.
pub trait Listen {
    /// An event, as it is released.
    fn event(&mut self, event: Event);

    /// The prompt's read ended, stopped or whole: `report` so far.
    fn read(&mut self, report: &Report) {
        let _ = report;
    }

    /// An id was generated, the reply's end token included, before anything it releases.
    fn picked(&mut self) {}

    /// A pick the reader settled as visible text, before the events released with it.
    fn text(&mut self, pick: &Pick) {
        let _ = pick;
    }
}

impl<F: FnMut(Event)> Listen for F {
    fn event(&mut self, event: Event) {
        self(event);
    }
}

/// What a run did.
#[derive(Clone, Debug)]
pub struct Report {
    /// The prompt's ids.
    pub prompt: Vec<u32>,
    /// Where its generation prefix starts.
    pub prefix: usize,
    /// Prompt ids taken from a saved point.
    pub reused: usize,
    /// Prompt ids read again to choose a held pick anew.
    pub again: usize,
    /// Where a read stopped when asked, before its prompt's end: the prompt ids the conversation then held.
    pub stopped_at: Option<usize>,
    /// The reply's ids, its end token included.
    pub reply: Vec<u32>,
    /// Of those, the ones the reader assigned to reasoning.
    pub reasoning: usize,
    /// The resolved chooser, its seed included.
    pub chooser: Chooser,
    /// Why it ended.
    pub finish: Finish,
    /// Each id's log probabilities, if asked for.
    pub logprobs: Vec<Option<Logprobs>>,
    /// The prompt's read, its first pick chosen.
    pub read: Duration,
    /// The prompt's read, until the first id.
    pub first: Duration,
    /// The whole run.
    pub total: Duration,
}

impl Report {
    /// A report of a run that has read `encoded` as `read`, in `took`, and chooses with `chooser`, before its first pick.
    fn read(encoded: &Encoded, (read, took): (Read, Duration), chooser: &Chooser) -> Self {
        Self {
            prompt: encoded.ids.clone(),
            prefix: encoded.prefix,
            reused: read.reused,
            again: read.again,
            stopped_at: read.stopped.then_some(read.reused + read.read),
            reply: Vec::new(),
            reasoning: 0,
            chooser: chooser.clone(),
            finish: Finish::Limit,
            logprobs: Vec::new(),
            read: took,
            first: Duration::ZERO,
            total: Duration::ZERO,
        }
    }
}

/// A request encoded and checked by a format of type `F`, bound to its encoding: every refusal the runner makes, it makes here,
/// before anything runs. Its seed is resolved once, so every choice of it draws from the same one. It runs with the format instance
/// that prepared it.
pub struct Prepared<F: Format> {
    request: Request,
    encoded: Encoded,
    limit: Option<usize>,
    limits: Option<F::Limits>,
    /// Whether the prompt is raw, its reply read as plain text.
    raw: bool,
    format: PhantomData<fn() -> F>,
}

impl<F: Format> Prepared<F> {
    /// The request, its seed resolved.
    pub const fn request(&self) -> &Request {
        &self.request
    }

    /// The encoded conversation.
    pub const fn encoded(&self) -> &Encoded {
        &self.encoded
    }

    /// The most ids a reply may have.
    pub const fn limit(&self) -> Option<usize> {
        self.limit
    }

    /// The chooser of choice `choice`, resolved against the defaults of `format`.
    pub fn chooser(&self, format: &F, choice: u32) -> Chooser {
        let choosing = Choosing {
            choice,
            ..self.request.choosing.clone()
        };
        (format.defaults()).resolve(&choosing, self.encoded.ids.len(), self.limits.is_none())
    }
}

/// Encodes `request` with `format` and checks it: its tool choice against the tools and the family, its prompt against the context.
pub fn prepare<F: Format>(format: &F, request: &Request) -> Result<Prepared<F>> {
    let encoded = format.encode(&request.conversation, &request.settings)?;
    let limit = limit(request, &encoded)?;
    let limits = tool_limits(format, request, &encoded)?;
    let mut request = request.clone();
    request.choosing.seed.get_or_insert_with(random_seed);
    Ok(Prepared {
        request,
        encoded,
        limit,
        limits,
        raw: false,
        format: PhantomData,
    })
}

/// A prompt read as it is, with no template.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Raw {
    /// Text, control tokens' spellings read as those tokens.
    Text(String),
    /// Ids of the tokenizer's vocabulary.
    Ids(Vec<u32>),
}

/// Prepares `prompt`, read as it is, to be continued as `request` asks: its reply is plain text, control tokens included. The
/// request's conversation, tool choice and mark aren't read; an empty prompt, an id not in the vocabulary and a prompt longer than
/// the context are refused.
pub fn prepare_raw<F: Format>(format: &F, prompt: &Raw, request: &Request) -> Result<Prepared<F>> {
    let tokens = format.tokens();
    let ids = match prompt {
        Raw::Text(text) => tokens
            .encode(text, Specials::Allowed)
            .map_err(Error::Tokens)?,
        Raw::Ids(ids) => ids.clone(),
    };
    if ids.is_empty() {
        return Err(Error::Request("the prompt is empty".into()));
    }
    if let Some(id) = ids.iter().find(|&&id| !tokens.contains(id)) {
        return Err(Error::Request(format!(
            "the prompt's id {id} isn't in the vocabulary"
        )));
    }
    let encoded = Encoded {
        prefix: ids.len(),
        ids,
    };
    let limit = limit(request, &encoded)?;
    let mut request = Request {
        conversation: Conversation::default(),
        tool_choice: ToolChoice::None,
        mark_prefix: false,
        ..request.clone()
    };
    request.choosing.seed.get_or_insert_with(random_seed);
    Ok(Prepared {
        request,
        encoded,
        limit,
        limits: None,
        raw: true,
        format: PhantomData,
    })
}

/// Runs `request` on `engine` with `format`, giving each event to `events` as it is released.
pub fn run<F: Format, E: TokenEngine>(
    format: &F,
    engine: &mut E,
    request: &Request,
    mut events: impl FnMut(Event),
) -> Result<Report> {
    let start = Instant::now();
    let prepared = prepare(format, request)?;
    let run = Run {
        choice: request.choosing.choice,
        start,
        stop: &AtomicBool::new(false),
    };
    run_choice(format, engine, &prepared, &run, &mut events)
}

/// Runs choice `choice` of `prepared` on `engine` with `format`, telling `listen` what it does as it goes. Once `stop` is set, it
/// stops after the prompt's chunk in flight or before its next pick, and ends as [`Finish::Cancelled`].
pub fn run_prepared<F: Format, E: TokenEngine>(
    format: &F,
    engine: &mut E,
    prepared: &Prepared<F>,
    choice: u32,
    stop: &AtomicBool,
    listen: &mut impl Listen,
) -> Result<Report> {
    let run = Run {
        choice,
        start: Instant::now(),
        stop,
    };
    run_choice(format, engine, prepared, &run, listen)
}

/// Runs `run`'s choice of `prepared`, its reply read by the family's reader, or as plain text if its prompt is raw.
fn run_choice<F: Format, E: TokenEngine>(
    format: &F,
    engine: &mut E,
    prepared: &Prepared<F>,
    run: &Run<'_>,
    listen: &mut impl Listen,
) -> Result<Report> {
    if prepared.raw {
        let reader = Plain::new(format.tokens());
        run_from(format, engine, prepared, run, listen, reader)
    } else {
        let tools = &prepared.request.conversation.tools;
        let reader = format.reply(&prepared.encoded, tools)?;
        run_from(format, engine, prepared, run, listen, reader)
    }
}

/// A completion of raw text: its prompt read through the tokenizer, control tokens' spellings as those tokens, with no template.
#[derive(Clone, Debug)]
pub struct Completion {
    /// The prompt's ids.
    pub prompt: Vec<u32>,
    /// The reply's ids, its end token included.
    pub reply: Vec<u32>,
    /// The reply's text, as the tokenizer spells its ids, control tokens included and its end token not.
    pub text: String,
    /// The resolved chooser, its seed included.
    pub chooser: Chooser,
    /// Why it ended: an end token, its limit, or its prompt's read stopped when asked.
    pub finish: Finish,
}

/// Continues `text` on `engine`: its ids through `tokens` with control tokens' spellings read as those tokens, then picks as
/// `choosing` asks and the checkpoint's `defaults` say otherwise, until an end token or `max_tokens` ids.
pub fn complete<E: TokenEngine>(
    tokens: &Tokens,
    defaults: &Defaults,
    engine: &mut E,
    text: &str,
    choosing: &Choosing,
    max_tokens: Option<usize>,
) -> Result<Completion> {
    let prompt = tokens
        .encode(text, Specials::Allowed)
        .map_err(Error::Tokens)?;
    complete_ids(tokens, defaults, engine, prompt, choosing, max_tokens)
}

/// As [`complete`], of `prompt`'s ids.
pub fn complete_ids<E: TokenEngine>(
    tokens: &Tokens,
    defaults: &Defaults,
    engine: &mut E,
    prompt: Vec<u32>,
    choosing: &Choosing,
    max_tokens: Option<usize>,
) -> Result<Completion> {
    let chooser = defaults.resolve(choosing, prompt.len(), true);
    let (reply, finish) = generate(engine, &prompt, &chooser, max_tokens)?;
    let shown = match finish {
        Finish::End(_) => &reply[..reply.len() - 1],
        _ => &reply[..],
    };
    let text = tokens.decode_kept(shown).map_err(Error::Tokens)?;
    Ok(Completion {
        prompt,
        reply,
        text,
        chooser,
        finish,
    })
}

/// Reads `prompt` on `engine` and picks with `chooser` until an end token or `max_tokens` ids: the ids, the end token included, and
/// why it ended. A read stopped when asked takes no decode, and ends as [`Finish::Cancelled`].
pub fn generate<E: TokenEngine>(
    engine: &mut E,
    prompt: &[u32],
    chooser: &Chooser,
    max_tokens: Option<usize>,
) -> Result<(Vec<u32>, Finish)> {
    let ends = engine.ends().to_vec();
    let mut reply = Vec::new();
    let read = engine.read(prompt, chooser, &Limit::None)?;
    let mut finish = if read.stopped {
        Finish::Cancelled
    } else {
        Finish::Limit
    };
    while finish == Finish::Limit && max_tokens.is_none_or(|max| reply.len() < max) {
        let pick = engine.decode(chooser, &Limit::None)?;
        reply.push(pick.token);
        if ends.contains(&pick.token) {
            finish = Finish::End(pick.token);
        }
    }
    Ok((reply, finish))
}

/// Which choice a run is, when its times count from, and its stop flag.
struct Run<'a> {
    choice: u32,
    start: Instant,
    stop: &'a AtomicBool,
}

impl Run<'_> {
    fn stopped(&self) -> bool {
        self.stop.load(Ordering::Relaxed)
    }

    /// Gives events to `listen` until the run is stopped.
    fn events<'b>(&'b self, listen: &'b mut impl Listen) -> impl FnMut(Event) + 'b {
        move |event| {
            if !self.stopped() {
                listen.event(event);
            }
        }
    }
}

/// Runs `run`'s choice of `prepared`, its reply read by `reader`.
fn run_from<F: Format, E: TokenEngine>(
    format: &F,
    engine: &mut E,
    prepared: &Prepared<F>,
    run: &Run<'_>,
    listen: &mut impl Listen,
    mut reader: impl Reader,
) -> Result<Report> {
    let (choice, start) = (run.choice, run.start);
    let request = &prepared.request;
    let (encoded, limit) = (&prepared.encoded, prepared.limit);
    let mut limits = prepared.limits.clone();
    let chooser = prepared.chooser(format, choice);
    let ends = engine.ends().to_vec();
    let next_limit =
        |limits: &Option<F::Limits>| limits.as_ref().map_or(Limit::None, Limits::limit);
    let reading = Reading {
        mark: request.mark_prefix.then_some(encoded.prefix),
        stop: Some(run.stop),
    };
    // The limit first, so that the read alone is timed.
    let (first_limit, from) = (next_limit(&limits), Instant::now());
    let read = engine.read_with(&encoded.ids, &chooser, &first_limit, reading)?;
    let mut report = Report::read(encoded, (read, from.elapsed()), &chooser);
    listen.read(&report);
    let mut delivery = Delivery {
        stops: Stops::new(&request.stop),
        stopped: false,
        parallel: request.parallel_tool_calls,
    };
    let cancelled = |mut report: Report| {
        report.finish = Finish::Cancelled;
        report.total = start.elapsed();
        Ok(report)
    };
    if read.stopped || run.stopped() {
        return cancelled(report);
    }
    let mut unsettled = VecDeque::new();
    let mut finish = (limit == Some(0)).then_some(Finish::Limit);
    while finish.is_none() {
        if run.stopped() {
            return cancelled(report);
        }
        let pick = engine.decode(&chooser, &next_limit(&limits))?;
        listen.picked();
        if report.reply.is_empty() {
            report.first = start.elapsed();
        }
        report.reply.push(pick.token);
        report.logprobs.push(pick.logprobs.clone());
        if ends.contains(&pick.token) {
            finish = Some(Finish::End(pick.token));
            break;
        }
        let released = reader.push(pick.token);
        if let Some(limits) = &mut limits {
            limits.push(pick.token);
        }
        unsettled.push_back(pick);
        if settle(&mut reader, &mut unsettled, &mut report, listen, run) {
            return cancelled(report);
        }
        let first_call = delivery.deliver(released, &mut limits, &mut run.events(listen));
        finish = if first_call {
            Some(Finish::FirstCall)
        } else if delivery.stopped {
            Some(Finish::Stop)
        } else if limit.is_some_and(|limit| report.reply.len() >= limit) {
            Some(Finish::Limit)
        } else {
            None
        };
    }
    let mut finish = finish.unwrap_or(Finish::Limit);
    let cause = cause(finish);
    // What the reader held goes through the same rules, and the same precedence: a call or a stop string found there ends a reply
    // cut by its limit as a call or a stop; an end token stays the end. A run stopped by now releases nothing more.
    if run.stopped() {
        return cancelled(report);
    }
    let held = reader.end(cause);
    if settle(&mut reader, &mut unsettled, &mut report, listen, run) {
        return cancelled(report);
    }
    let mut out = run.events(listen);
    let first_call = delivery.deliver(held, &mut limits, &mut out);
    delivery.stops.flush(&mut out);
    if run.stopped() {
        return cancelled(report);
    }
    if finish == Finish::Limit {
        if first_call {
            finish = Finish::FirstCall;
        } else if delivery.stopped {
            finish = Finish::Stop;
        }
    }
    report.finish = finish;
    report.total = start.elapsed();
    Ok(report)
}

/// What a reader is told ended a reply that ended as `finish`.
const fn cause(finish: Finish) -> Cause {
    match finish {
        Finish::End(id) => Cause::End(id),
        Finish::Stop => Cause::Stop,
        Finish::Limit | Finish::FirstCall | Finish::Cancelled => Cause::Limit,
    }
}

/// Takes what `reader` settled of the `unsettled` picks: reasoning is counted, and visible text given to `listen` until `run` is
/// stopped. Returns whether it is.
fn settle(
    reader: &mut impl Reader,
    unsettled: &mut VecDeque<Pick>,
    report: &mut Report,
    listen: &mut impl Listen,
    run: &Run<'_>,
) -> bool {
    for region in reader.settle() {
        let Some(pick) = unsettled.pop_front() else {
            break;
        };
        match region {
            Region::Reasoning => report.reasoning += 1,
            Region::Text if !run.stopped() => listen.text(&pick),
            Region::Text | Region::Markup => {}
        }
    }
    run.stopped()
}

/// How released events reach the caller: text through the stop strings (unless a requirement is open), a call after any held text,
/// and, once a stop string matched, only the marks of what was cut short.
struct Delivery<'a> {
    stops: Stops<'a>,
    stopped: bool,
    parallel: bool,
}

impl Delivery<'_> {
    /// Delivers `released`; returns whether a call ended the reply (parallel calls off).
    fn deliver<L: Limits>(
        &mut self,
        released: Vec<Event>,
        limits: &mut Option<L>,
        out: &mut impl FnMut(Event),
    ) -> bool {
        let mut first_call = false;
        for event in released {
            if self.stopped || first_call {
                if matches!(event, Event::Unfinished(_) | Event::ReasoningCut) {
                    out(event);
                }
                continue;
            }
            match event {
                Event::Call(_) => {
                    self.stops.flush(out);
                    if let Some(limits) = limits {
                        limits.met();
                    }
                    first_call = !self.parallel;
                    out(event);
                }
                Event::Reasoning(_) | Event::Content(_)
                    if !limits.as_ref().is_some_and(Limits::requires) =>
                {
                    self.stopped = self.stops.take(event, out);
                }
                event => {
                    self.stops.flush(out);
                    out(event);
                }
            }
        }
        first_call
    }
}

/// The limits of the reply after `encoded` under the request's tool choice; with no tools offered, only `auto` and `none` are
/// taken, and need none.
fn tool_limits<F: Format>(
    format: &F,
    request: &Request,
    encoded: &Encoded,
) -> Result<Option<F::Limits>> {
    let tools = &request.conversation.tools;
    let (choice, parallel) = (&request.tool_choice, request.parallel_tool_calls);
    if tools.is_empty() {
        if !matches!(choice, ToolChoice::Auto | ToolChoice::None) {
            return Err(Error::Request(
                "a tool choice other than `auto` or `none` with no tools offered".into(),
            ));
        }
        return Ok(None);
    }
    permitted(choice, tools)?;
    if !format.holds(choice, parallel) {
        return Err(Error::Request(format!(
            "tool_choice {choice:?} with parallel_tool_calls {parallel}, which this family can't hold"
        )));
    }
    format.limits(encoded, choice, tools, parallel)
}

/// The most ids the reply may have: the request's limit, and what the context leaves (none, for a prompt that fills it); a prompt
/// the context can't hold is refused.
fn limit(request: &Request, encoded: &Encoded) -> Result<Option<usize>> {
    let left = match request.context {
        Some(context) if encoded.ids.len() > context => {
            return Err(Error::Context {
                prompt: encoded.ids.len(),
                context,
            });
        }
        Some(context) => Some(context - encoded.ids.len()),
        None => None,
    };
    Ok(match (request.max_tokens, left) {
        (Some(max), Some(left)) => Some(max.min(left)),
        (max, left) => max.or(left),
    })
}

/// Stop strings over the text a reply shows: text that could be the start of one is held back across ids; a match cuts there and
/// isn't shown. Held text of one part is released when another starts.
struct Stops<'a> {
    stops: &'a [String],
    held: Option<Event>,
}

impl<'a> Stops<'a> {
    const fn new(stops: &'a [String]) -> Self {
        Self { stops, held: None }
    }

    /// Takes a text event; releases what can't be the start of a stop string. Returns whether one matched.
    fn take(&mut self, event: Event, out: &mut impl FnMut(Event)) -> bool {
        let same = |a: &Event, b: &Event| std::mem::discriminant(a) == std::mem::discriminant(b);
        if self.held.as_ref().is_some_and(|held| !same(held, &event)) {
            self.flush(out);
        }
        let (text, make): (String, fn(String) -> Event) = match (self.held.take(), event) {
            (Some(Event::Reasoning(held)), Event::Reasoning(text)) => {
                (held + &text, Event::Reasoning)
            }
            (Some(Event::Content(held)), Event::Content(text)) => (held + &text, Event::Content),
            (_, Event::Reasoning(text)) => (text, Event::Reasoning),
            (_, Event::Content(text)) => (text, Event::Content),
            (_, other) => {
                out(other);
                return false;
            }
        };
        if let Some(at) = self
            .stops
            .iter()
            .filter(|stop| !stop.is_empty())
            .filter_map(|stop| text.find(stop.as_str()))
            .min()
        {
            if at > 0 {
                out(make(text[..at].to_owned()));
            }
            return true;
        }
        // Hold the longest end of the text that is the start of a stop string.
        let hold = (self.stops.iter())
            .flat_map(|stop| {
                (1..stop.len())
                    .filter(|&n| stop.is_char_boundary(n))
                    .map(move |n| &stop[..n])
            })
            .filter(|start| text.ends_with(start))
            .map(str::len)
            .max()
            .unwrap_or(0);
        let cut = text.len() - hold;
        if cut > 0 {
            out(make(text[..cut].to_owned()));
        }
        if hold > 0 {
            self.held = Some(make(text[cut..].to_owned()));
        }
        false
    }

    /// Releases held text that matched no stop string.
    fn flush(&mut self, out: &mut impl FnMut(Event)) {
        if let Some(held) = self.held.take() {
            out(held);
        }
    }
}
