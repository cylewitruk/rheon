//! What a recording says: its requests, where decoding starts, how long requests waited for loads, and how loads went. The same for
//! a live recording and a replay's own.

use std::collections::{BTreeMap, HashMap};

use rheon_experts::recording::{Call, End, Event, Leased, Line};
use serde::Serialize;

/// The most rows a decoded step has (a step and its check).
const DECODED: usize = 2;

/// A request: one call, or a caller's attempts in one request scope.
#[derive(Clone, Debug)]
pub struct Request {
    /// When its first attempt was made.
    pub first: f64,
    /// The calling thread.
    pub thread: u64,
    /// What it asked.
    pub call: Call,
    /// Each attempt's time, and the leases it returned if it succeeded.
    pub attempts: Vec<(f64, Option<Vec<Leased>>)>,
}

impl Request {
    /// What its last attempt returned, if it succeeded.
    pub fn leases(&self) -> Option<&[Leased]> {
        self.attempts
            .last()
            .and_then(|(_, leases)| leases.as_deref())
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
            call,
            leases,
            ..
        } = &line.event
        else {
            continue;
        };
        let attempt = (line.at, leases.clone());
        match scope.and_then(|[id, _]| scoped.get(&id).copied()) {
            Some(at) => out[at].attempts.push(attempt),
            None => {
                if let Some([id, _]) = scope {
                    scoped.insert(*id, out.len());
                }
                out.push(Request {
                    first: line.at,
                    thread: *thread,
                    call: call.clone(),
                    attempts: vec![attempt],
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
    /// Of them, those that waited for a load.
    pub waited: usize,
    /// The share that waited.
    pub share: f64,
    /// Of those that waited, the median and 90th percentile wait, and the mean, in ms.
    pub wait_ms: [f64; 3],
    /// The mean wait over all of them, waiting or not, in ms.
    pub mean_ms: f64,
    /// Needed requests whose wait can't be told, as a load they wait on never ended.
    pub unfinished: usize,
    /// Loads issued, committed to, loaded, failed and abandoned.
    pub loads: [usize; 5],
    /// Attempts beyond the first, over all requests.
    pub retries: usize,
}

/// How late a replay's requests came, against the recording's, in ms: the median, the 90th and 99th percentiles, and the most. Requests
/// are matched by thread and order, as the replay makes them; the replay's times begin `begun` seconds into its recording.
pub fn lateness(live: &[Line], replay: &[Line], begun: f64) -> [f64; 4] {
    let by_thread = |lines: &[Line]| {
        let mut threads: BTreeMap<u64, Vec<f64>> = BTreeMap::new();
        for request in requests(lines) {
            threads
                .entry(request.thread)
                .or_default()
                .push(request.first);
        }
        threads.into_values().collect::<Vec<_>>()
    };
    let (mut live, mut replay) = (by_thread(live), by_thread(replay));
    // Threads are numbered as they first call, in both.
    live.sort_by(|a, b| {
        a.first()
            .partial_cmp(&b.first())
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    replay.sort_by(|a, b| {
        a.first()
            .partial_cmp(&b.first())
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut late: Vec<f64> = (live.iter().zip(&replay))
        .flat_map(|(l, r)| l.iter().zip(r).map(|(l, r)| (r - begun - l) * 1e3))
        .collect();
    late.sort_by(f64::total_cmp);
    let at = |q: f64| {
        late.get(((late.len() as f64 * q) as usize).min(late.len().saturating_sub(1)))
            .copied()
            .unwrap_or(0.0)
    };
    [
        at(0.5),
        at(0.9),
        at(0.99),
        late.last().copied().unwrap_or(0.0),
    ]
}

/// What `lines` say.
pub fn stats(lines: &[Line]) -> Stats {
    let requests = requests(lines);
    let boundary = Boundary::of(lines, &requests);
    let mut ended: HashMap<u64, (f64, End)> = HashMap::new();
    let mut loads = [0; 5];
    for line in lines.iter().filter(|line| boundary.after(line.at)) {
        match &line.event {
            Event::Issued { .. } => loads[0] += 1,
            Event::Committed { .. } => loads[1] += 1,
            Event::Ended { end, .. } => loads[2 + *end as usize] += 1,
            _ => {}
        }
    }
    for line in lines {
        if let Event::Ended { load, end } = &line.event {
            ended.insert(*load, (line.at, *end));
        }
    }
    let (mut waits, mut unfinished, mut needed) = (Vec::new(), 0, 0);
    for request in requests
        .iter()
        .filter(|r| boundary.after(r.first) && r.call.needed())
    {
        let Some(leases) = request.leases() else {
            continue;
        };
        needed += 1;
        let pending = leases.iter().filter(|lease| !lease.ended);
        let ends: Option<Vec<f64>> = pending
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
    let mut waiting: Vec<f64> = waits.into_iter().filter(|w| *w > 0.0).collect();
    waiting.sort_by(f64::total_cmp);
    let pct = |q: f64| {
        waiting
            .get(((waiting.len() as f64 * q) as usize).min(waiting.len().saturating_sub(1)))
            .copied()
    };
    let wait_ms = [
        pct(0.5).unwrap_or(0.0),
        pct(0.9).unwrap_or(0.0),
        waiting.iter().sum::<f64>() / waiting.len().max(1) as f64,
    ];
    Stats {
        boundary,
        needed,
        waited: waiting.len(),
        share: waiting.len() as f64 / needed.max(1) as f64,
        wait_ms,
        mean_ms,
        unfinished,
        loads,
        retries: requests.iter().map(|r| r.attempts.len() - 1).sum(),
    }
}
