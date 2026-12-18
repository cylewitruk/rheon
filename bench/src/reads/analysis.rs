//! What a recording says: its requests, where decoding starts, how long requests waited for loads, and how loads went. The same for
//! a live recording and a replay's own.

use std::collections::{BTreeMap, HashMap};

use rheon_bench::stats::quantile;
use rheon_experts::recording::{Call, End, Event, Leased, Line};
use serde::Serialize;

/// The most rows a decoded step has (a step and its check).
const DECODED: usize = 2;

/// What an attempt came to.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Outcome {
    /// It returned these leases.
    Leases(Vec<Leased>),
    /// It failed for want of room.
    Pinned,
    /// It failed otherwise.
    Failed,
}

/// A request: one call, or a caller's attempts in one request scope.
#[derive(Clone, Debug)]
pub struct Request {
    /// When its first attempt was made.
    pub first: f64,
    /// The calling thread.
    pub thread: u64,
    /// Whether its caller made it in a request scope.
    pub scoped: bool,
    /// Whether, in a scope, its caller retries it when it finds no room.
    pub retries: bool,
    /// What it asked.
    pub call: Call,
    /// Each attempt's time and outcome.
    pub attempts: Vec<(f64, Outcome)>,
}

impl Request {
    /// What its last attempt returned, if it succeeded.
    pub fn leases(&self) -> Option<&[Leased]> {
        match self.attempts.last() {
            Some((_, Outcome::Leases(leases))) => Some(leases),
            _ => None,
        }
    }

    /// Whether, once it succeeds, guesses may be asked again: a layer's request from a caller that retries, which is the caller
    /// that pauses them, as the guesser hears it.
    pub const fn resumes_guesses(&self) -> bool {
        self.scoped && self.retries && matches!(self.call, Call::Request { demand: true, .. })
    }
}

/// The requests in `lines`, by their first attempt.
pub fn requests(lines: &[Line]) -> Vec<Request> {
    let mut scoped: BTreeMap<u64, usize> = BTreeMap::new();
    let mut out: Vec<Request> = Vec::new();
    for line in lines {
        let Event::Call {
            thread,
            scope,
            retries,
            call,
            leases,
            pinned,
            ..
        } = &line.event
        else {
            continue;
        };
        let outcome = match (leases, pinned) {
            (Some(leases), _) => Outcome::Leases(leases.clone()),
            (None, true) => Outcome::Pinned,
            (None, false) => Outcome::Failed,
        };
        match scope.and_then(|[id, _]| scoped.get(&id).copied()) {
            Some(at) => out[at].attempts.push((line.at, outcome)),
            None => {
                if let Some([id, _]) = scope {
                    scoped.insert(*id, out.len());
                }
                out.push(Request {
                    first: line.at,
                    thread: *thread,
                    scoped: scope.is_some(),
                    retries: *retries,
                    call: call.clone(),
                    attempts: vec![(line.at, outcome)],
                });
            }
        }
    }
    out
}

/// Each load's first end, should a recording note one twice: when, and how.
pub fn ends(lines: &[Line]) -> HashMap<u64, (f64, End)> {
    let mut ended = HashMap::new();
    for line in lines {
        if let Event::Ended { load, end } = &line.event {
            ended.entry(*load).or_insert((line.at, *end));
        }
    }
    ended
}

/// How long `request` waited: from its first attempt until the later of the attempt that succeeded and the end of the last load
/// its leases are bound to. None if it failed, or if such a load never ended.
pub fn wait(request: &Request, ended: &HashMap<u64, (f64, End)>) -> Option<f64> {
    let (succeeded, Outcome::Leases(leases)) = request.attempts.last()? else {
        return None;
    };
    let last = (leases.iter()).try_fold(*succeeded, |last, lease| {
        ended.get(&lease.load).map(|(at, _)| last.max(*at))
    });
    last.map(|last| last - request.first)
}

/// Where decoding starts.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Boundary {
    /// Marked by the engine.
    Marked(f64),
    /// After the last needed request with more rows than a decoded step.
    Inferred(f64),
    /// Not known: everything counts.
    Unknown,
}

impl Boundary {
    /// Where it is.
    pub fn of(lines: &[Line], requests: &[Request]) -> Self {
        let marked = lines.iter().find_map(|line| match &line.event {
            Event::Mark { label } if label == "decoding" => Some(line.at),
            _ => None,
        });
        if let Some(at) = marked {
            return Self::Marked(at);
        }
        let longer = (requests.iter())
            .filter(|r| r.call.needed() && r.call.rows().is_some_and(|rows| rows > DECODED))
            .map(|r| r.first)
            .fold(None, |last: Option<f64>, at| {
                Some(last.map_or(at, |last| last.max(at)))
            });
        longer.map_or(Self::Unknown, Self::Inferred)
    }

    /// Whether something at `at` is in decoding.
    pub fn after(self, at: f64) -> bool {
        match self {
            Self::Marked(from) => at >= from,
            Self::Inferred(last) => at > last,
            Self::Unknown => true,
        }
    }
}

/// What a recording says, from where decoding starts.
#[derive(Clone, Debug, Serialize)]
pub struct Stats {
    /// Where decoding starts.
    pub boundary: Boundary,
    /// Requests for experts needed now.
    pub needed: usize,
    /// Of them, those whose last attempt failed: no leases, so no wait.
    pub failed: usize,
    /// Of those that succeeded, the ones whose wait can't be told, as a load they are bound to never ended.
    pub unfinished: usize,
    /// Of those that succeeded and whose wait is known, those that waited for a load.
    pub waited: usize,
    /// The share of those that waited.
    pub share: f64,
    /// Of those that waited, the median and 90th percentile wait, and the mean, in ms.
    pub wait_ms: [f64; 3],
    /// The mean wait over all whose wait is known, waiting or not, in ms.
    pub mean_ms: f64,
    /// Loads issued and committed to; loads that ended loaded, failed and abandoned, each counted once.
    pub loads: [usize; 5],
    /// Attempts beyond the first, of requests made in decoding.
    pub retries: usize,
}

/// The median, the 90th and 99th percentiles, and the most of `values`; zeros if there are none.
pub fn percentiles(values: &[f64]) -> [f64; 4] {
    [0.5, 0.9, 0.99, 1.0].map(|share| quantile(values, share).unwrap_or(0.0))
}

/// What `lines` say.
pub fn stats(lines: &[Line]) -> Stats {
    let requests = requests(lines);
    let boundary = Boundary::of(lines, &requests);
    let ended = ends(lines);
    let mut loads = [0; 5];
    for &(at, end) in ended.values() {
        loads[2 + end as usize] += usize::from(boundary.after(at));
    }
    for line in lines {
        match &line.event {
            Event::Issued { .. } => loads[0] += usize::from(boundary.after(line.at)),
            Event::Committed { .. } => loads[1] += usize::from(boundary.after(line.at)),
            _ => {}
        }
    }
    let in_decoding: Vec<&Request> = requests
        .iter()
        .filter(|r| boundary.after(r.first))
        .collect();
    let (mut waits, mut unfinished, mut needed, mut failed) = (Vec::new(), 0, 0, 0);
    for request in in_decoding.iter().filter(|r| r.call.needed()) {
        needed += 1;
        if request.leases().is_none() {
            failed += 1;
            continue;
        }
        match wait(request, &ended) {
            None => unfinished += 1,
            Some(wait) => waits.push(wait * 1e3),
        }
    }
    let mean_ms = waits.iter().sum::<f64>() / waits.len().max(1) as f64;
    let known = waits.len();
    let waiting: Vec<f64> = waits.into_iter().filter(|w| *w > 0.0).collect();
    let [p50, p90, ..] = percentiles(&waiting);
    Stats {
        boundary,
        needed,
        failed,
        unfinished,
        waited: waiting.len(),
        share: waiting.len() as f64 / known.max(1) as f64,
        wait_ms: [
            p50,
            p90,
            waiting.iter().sum::<f64>() / waiting.len().max(1) as f64,
        ],
        mean_ms,
        loads,
        retries: in_decoding.iter().map(|r| r.attempts.len() - 1).sum(),
    }
}

/// Time per decoded token, by a recording's `decoding` and `token` marks: each token's time runs from the mark before it, the last
/// `token` or `decoding`.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Tokens {
    /// Tokens marked after decoding started.
    pub tokens: usize,
    /// Their mean time, in ms: their sum over the tokens.
    pub mean_ms: f64,
    /// Their median, 90th percentile and most, in ms.
    pub ms: [f64; 3],
    /// The mean of those after the first [`WARM`], as the program's own time per token leaves out its first rounds; none if there
    /// are no more.
    pub after_warm_ms: Option<f64>,
}

/// Tokens that warm up before [`Tokens::after_warm_ms`] counts.
pub const WARM: usize = 8;

/// The time per token that `lines` mark; none without a token marked after decoding started.
pub fn tokens(lines: &[Line]) -> Option<Tokens> {
    let mut times = Vec::new();
    let mut since = None;
    for line in lines {
        let Event::Mark { label } = &line.event else {
            continue;
        };
        match label.as_str() {
            "decoding" => since = Some(line.at),
            "token" => {
                if let Some(from) = since {
                    times.push((line.at - from) * 1e3);
                    since = Some(line.at);
                }
            }
            _ => {}
        }
    }
    if times.is_empty() {
        return None;
    }
    let mean = |times: &[f64]| times.iter().sum::<f64>() / times.len() as f64;
    let [p50, p90, _, most] = percentiles(&times);
    let after = times.get(WARM..).filter(|after| !after.is_empty());
    Some(Tokens {
        tokens: times.len(),
        mean_ms: mean(&times),
        ms: [p50, p90, most],
        after_warm_ms: after.map(mean),
    })
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use rheon_experts::recording::{Call, End, Event, Leased, Line};

    use super::{Outcome, Request, tokens, wait};

    fn request(scoped: bool, retries: bool, demand: bool) -> Request {
        Request {
            first: 0.0,
            thread: 0,
            scoped,
            retries,
            call: Call::Request {
                layer: 0,
                ids: vec![0],
                rows: 1,
                used: vec![1],
                demand,
            },
            attempts: Vec::new(),
        }
    }

    #[test]
    fn only_a_retrying_callers_layer_request_resumes_guesses() {
        assert!(request(true, true, true).resumes_guesses());
        // A demand made outside a scope, or by a caller that doesn't retry, leaves guesses paused.
        assert!(!request(false, false, true).resumes_guesses());
        assert!(!request(true, false, true).resumes_guesses());
        assert!(!request(true, true, false).resumes_guesses());
        assert!(
            !Request {
                call: Call::Stay { layer: 0 },
                ..request(true, true, true)
            }
            .resumes_guesses()
        );
    }

    fn mark(at: f64, label: &str) -> Line {
        Line {
            at,
            event: Event::Mark {
                label: label.into(),
            },
        }
    }

    #[test]
    fn each_token_runs_from_the_mark_before_it() {
        let lines = [
            // Tokens before decoding starts aren't counted.
            mark(0.5, "token"),
            mark(0.6, "token"),
            mark(1.0, "decoding"),
            mark(1.010, "token"),
            mark(1.040, "token"),
            // A later turn starts again from its own mark.
            mark(2.0, "decoding"),
            mark(2.020, "token"),
        ];
        let got = tokens(&lines).unwrap();
        assert_eq!(got.tokens, 3);
        assert!((got.mean_ms - 20.0).abs() < 1e-6, "{got:?}");
        assert!((got.ms[2] - 30.0).abs() < 1e-6, "{got:?}");
        assert_eq!(got.after_warm_ms, None);
        assert_eq!(tokens(&lines[..3]), None);
    }

    #[test]
    fn a_retried_request_waits_until_its_last_attempt_or_its_loads() {
        let leased = |load| Leased {
            expert: 1,
            load,
            tag: load,
            ended: true,
        };
        let request = Request {
            attempts: vec![
                (1.0, Outcome::Pinned),
                (1.5, Outcome::Leases(vec![leased(7)])),
            ],
            first: 1.0,
            ..request(true, true, true)
        };
        // Its load had ended before its last attempt, at which it waited no more.
        let ended = HashMap::from([(7, (1.2, End::Loaded))]);
        assert_eq!(wait(&request, &ended), Some(0.5));
        let ended = HashMap::from([(7, (1.75, End::Loaded))]);
        assert_eq!(wait(&request, &ended), Some(0.75));
        // A load that never ended leaves it unknown; a request that failed waited nothing to be told.
        assert_eq!(wait(&request, &HashMap::new()), None);
        let failed = Request {
            attempts: vec![(1.0, Outcome::Failed)],
            ..request
        };
        assert_eq!(wait(&failed, &HashMap::new()), None);
    }
}
