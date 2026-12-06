//! A conversation runner: resolve the settings, encode, read, decode with the chooser under the tool choice's limits, stop, and read
//! the reply, giving events (plan 29).

use std::{
    collections::hash_map::RandomState,
    fs,
    hash::{BuildHasher as _, Hasher as _},
    path::Path,
    time::{Duration, Instant},
};

use rheon_sample::{Chooser, Limit, Logprobs, Mode, Penalties, Sampling, TokenEngine};
use serde_json::Value;

use crate::{
    Cause, Conversation, Encoded, Error, Event, Format, Limits, Reader, Result, Settings,
    ToolChoice, tool::permitted,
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

/// A checkpoint's choosing defaults and end tokens: `generation_config.json`, as transformers' `generate` resolves them.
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
    /// Its end tokens.
    pub ends: Vec<u32>,
}

impl Default for Defaults {
    fn default() -> Self {
        Self {
            do_sample: false,
            temperature: 1.0,
            top_p: 1.0,
            top_k: None,
            min_p: 0.0,
            ends: Vec::new(),
        }
    }
}

impl Defaults {
    /// The defaults of the checkpoint in `folder`: its `generation_config.json`, its end tokens falling back to `config.json`'s.
    pub fn from_folder(folder: &Path) -> Result<Self> {
        let read = |name: &str| -> Option<Value> {
            serde_json::from_str(&fs::read_to_string(folder.join(name)).ok()?).ok()
        };
        let generation = read("generation_config.json").unwrap_or(Value::Null);
        let config = read("config.json").unwrap_or(Value::Null);
        let ends = ends(&generation["eos_token_id"])
            .or_else(|| ends(&config["eos_token_id"]))
            .unwrap_or_default();
        #[expect(clippy::cast_possible_truncation, reason = "sampling settings in f32")]
        let float =
            |key: &str, default: f32| generation[key].as_f64().map_or(default, |x| x as f32);
        Ok(Self {
            do_sample: generation["do_sample"].as_bool().unwrap_or(false),
            temperature: float("temperature", 1.0),
            top_p: float("top_p", 1.0),
            top_k: generation["top_k"]
                .as_u64()
                .and_then(|k| u32::try_from(k).ok())
                .filter(|&k| k > 0),
            min_p: float("min_p", 0.0),
            ends,
        })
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
                top_k: request.top_k.or(self.top_k),
                top_p: request.top_p.unwrap_or(self.top_p),
                min_p: request.min_p.unwrap_or(self.min_p),
                seed: request
                    .seed
                    .unwrap_or_else(|| RandomState::new().build_hasher().finish()),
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

fn ends(value: &Value) -> Option<Vec<u32>> {
    match value {
        Value::Number(n) => n
            .as_u64()
            .and_then(|n| u32::try_from(n).ok())
            .map(|n| vec![n]),
        Value::Array(items) => Some(
            items
                .iter()
                .filter_map(Value::as_u64)
                .filter_map(|n| u32::try_from(n).ok())
                .collect(),
        ),
        _ => None,
    }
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
    /// The prompt's read, until the first id.
    pub first: Duration,
    /// The whole run.
    pub total: Duration,
}

/// Runs `request` on `engine` with `format`, giving each event to `events` as it is released.
pub fn run<F: Format, E: TokenEngine>(
    format: &F,
    engine: &mut E,
    request: &Request,
    mut events: impl FnMut(Event),
) -> Result<Report> {
    let start = Instant::now();
    let tools = &request.conversation.tools;
    let encoded = format.encode(&request.conversation, &request.settings)?;
    let limit = limit(request, &encoded)?;
    let mut limits = tool_limits(format, request, &encoded)?;
    let chooser = format
        .defaults()
        .resolve(&request.choosing, encoded.ids.len(), limits.is_none());
    let mut reader = format.reply(&encoded, tools)?;
    let ends = engine.ends().to_vec();
    let mut stops = Stops::new(&request.stop);
    let next_limit =
        |limits: &Option<F::Limits>| limits.as_ref().map_or(Limit::None, Limits::limit);
    let engine_error = |error: rheon_core::Error| Error::Engine(error.to_string());
    let read = if request.mark_prefix {
        engine.read_marked(&encoded.ids, &chooser, &next_limit(&limits), encoded.prefix)
    } else {
        engine.read(&encoded.ids, &chooser, &next_limit(&limits))
    }
    .map_err(engine_error)?;
    let mut report = Report {
        prompt: encoded.ids.clone(),
        prefix: encoded.prefix,
        reused: read.reused,
        again: read.again,
        reply: Vec::new(),
        reasoning: 0,
        chooser: chooser.clone(),
        finish: Finish::Limit,
        logprobs: Vec::new(),
        first: Duration::ZERO,
        total: Duration::ZERO,
    };
    let finish = loop {
        let pick = engine
            .decode(&chooser, &next_limit(&limits))
            .map_err(engine_error)?;
        if report.reply.is_empty() {
            report.first = start.elapsed();
        }
        report.reply.push(pick.token);
        report.logprobs.push(pick.logprobs);
        if ends.contains(&pick.token) {
            break Finish::End(pick.token);
        }
        let released = reader.push(pick.token);
        report.reasoning += usize::from(reader.reasoning());
        if let Some(limits) = &mut limits {
            limits.push(pick.token);
        }
        let mut first_call = false;
        let mut stopped = false;
        for event in released {
            if stopped {
                break;
            }
            match event {
                Event::Call(_) => {
                    if let Some(limits) = &mut limits {
                        limits.met();
                    }
                    first_call |= !request.parallel_tool_calls;
                    events(event);
                }
                Event::Reasoning(_) | Event::Content(_)
                    if !limits.as_ref().is_some_and(Limits::requires) =>
                {
                    stopped = stops.take(event, &mut events);
                }
                event => {
                    stops.flush(&mut events);
                    events(event);
                }
            }
        }
        if first_call {
            break Finish::FirstCall;
        }
        if stopped {
            break Finish::Stop;
        }
        if limit.is_some_and(|limit| report.reply.len() >= limit) {
            break Finish::Limit;
        }
    };
    finish_reply(&mut reader, finish, &mut stops, &mut events);
    stops.flush(&mut events);
    report.finish = finish;
    report.total = start.elapsed();
    Ok(report)
}

/// Ends the reader as `finish` says and releases what it held: text through the stop strings, unless a stop string or the first
/// call ended the reply.
fn finish_reply(
    reader: &mut impl Reader,
    finish: Finish,
    stops: &mut Stops<'_>,
    events: &mut impl FnMut(Event),
) {
    let cause = match finish {
        Finish::End(id) => Cause::End(id),
        Finish::Stop => Cause::Stop,
        Finish::Limit | Finish::FirstCall => Cause::Limit,
    };
    let rest = reader.end(cause);
    if finish != Finish::Stop {
        for event in rest {
            match event {
                Event::Reasoning(_) | Event::Content(_) if !matches!(finish, Finish::FirstCall) => {
                    if stops.take(event, events) {
                        break;
                    }
                }
                Event::Reasoning(_) | Event::Content(_) => {}
                event => {
                    stops.flush(events);
                    events(event);
                }
            }
        }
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

/// The most ids the reply may have: the request's limit, and what the context leaves; a prompt the context can't hold is refused.
fn limit(request: &Request, encoded: &Encoded) -> Result<Option<usize>> {
    let left = match request.context {
        Some(context) if encoded.ids.len() >= context => {
            return Err(Error::Request(format!(
                "a prompt of {} ids, which a context of {context} can't hold with a reply",
                encoded.ids.len()
            )));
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
