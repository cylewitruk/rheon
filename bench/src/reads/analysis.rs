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
    // A load's first end, should a recording note one twice.
    let mut ended: HashMap<u64, (f64, End)> = HashMap::new();
    let mut loads = [0; 5];
    for line in lines {
        match &line.event {
            Event::Ended { load, end } => {
                if !ended.contains_key(load) {
                    ended.insert(*load, (line.at, *end));
                    loads[2 + *end as usize] += usize::from(boundary.after(line.at));
                }
            }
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
        let Some(leases) = request.leases() else {
            failed += 1;
            continue;
        };
        // From the first attempt until the last load its leases are bound to ended; a load that had ended by then waits nothing.
        let ends: Option<Vec<f64>> = (leases.iter())
            .map(|lease| ended.get(&lease.load).map(|(at, _)| *at))
            .collect();
        match ends {
            None => unfinished += 1,
            Some(ends) => {
                let last = ends.into_iter().fold(request.first, f64::max);
                waits.push((last - request.first) * 1e3);
            }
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

#[cfg(test)]
mod tests {
    use rheon_experts::recording::Call;

    use super::Request;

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
}
