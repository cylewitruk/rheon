//! What the engine has done of a request so far, which its telemetry line gives however the request ends.

use std::{
    mem,
    sync::{Mutex, MutexGuard, PoisonError},
    time::{Duration, Instant},
};

use rheon_chat::{Event, Finish, Report};
use serde_json::{Value, json};

/// A request's progress: written by the engine thread, read once by the request's connection.
#[derive(Debug, Default)]
pub struct Progress(Mutex<State>);

#[derive(Debug, Default)]
struct State {
    /// Its runs, one a choice, in order.
    runs: Vec<Run>,
    /// How long the engine has waited for room in its buffer, over every choice.
    blocked: Duration,
    /// When the wait it is in started, if it is in one.
    waiting: Option<Instant>,
}

/// A choice's run so far.
#[derive(Debug)]
struct Run {
    started: Instant,
    read: Option<Read>,
    /// When each id was generated.
    ids: Vec<Instant>,
    calls: Calls,
    /// How it ended, and how long it took.
    ended: Option<(&'static str, Duration)>,
}

/// A prompt's read.
#[derive(Clone, Copy, Debug)]
struct Read {
    took: Duration,
    reused: usize,
    again: usize,
}

/// The closed calls of a reply.
#[derive(Clone, Copy, Debug, Default)]
struct Calls {
    recognized: usize,
    malformed: usize,
    passed: usize,
}

impl Progress {
    /// The next choice's run starts, until what it returns is ended or dropped.
    pub fn start(&self) -> Running<'_> {
        self.state().runs.push(Run {
            started: Instant::now(),
            read: None,
            ids: Vec::new(),
            calls: Calls::default(),
            ended: None,
        });
        Running {
            progress: self,
            finish: None,
        }
    }

    /// Its prompt was read, as `report` says.
    pub fn read(&self, report: &Report) {
        self.last(|run| {
            run.read = Some(Read {
                took: report.read,
                reused: report.reused,
                again: report.again,
            });
        });
    }

    /// It generated an id.
    pub fn picked(&self) {
        self.last(|run| run.ids.push(Instant::now()));
    }

    /// It released `event`.
    pub fn event(&self, event: &Event) {
        match event {
            Event::Call(call) => self.last(|run| {
                run.calls.recognized += 1;
                run.calls.passed += usize::from(call.problems.is_empty());
            }),
            Event::Malformed { .. } => self.last(|run| run.calls.malformed += 1),
            _ => {}
        }
    }

    fn end(&self, finish: Option<Finish>) {
        // An end token's id is a token value: it goes to traces alone.
        let word = match finish {
            Some(Finish::End(_)) => "End",
            Some(Finish::FirstCall) => "FirstCall",
            Some(Finish::Stop) => "Stop",
            Some(Finish::Limit) => "Limit",
            Some(Finish::Cancelled) => "Cancelled",
            None => "Failed",
        };
        self.last(|run| run.ended = Some((word, run.started.elapsed())));
    }

    /// The engine waits for room in the request's buffer.
    pub fn waiting(&self) {
        self.state().waiting = Some(Instant::now());
    }

    /// It waits no more, having waited `blocked` in all.
    pub fn waited(&self, blocked: Duration) {
        let mut state = self.state();
        state.waiting = None;
        state.blocked = blocked;
    }

    /// Takes the progress so far into `line`, a request's that arrived at `arrived`: each choice's under its place in a list. Returns
    /// when it was taken.
    pub fn record(&self, arrived: Instant, line: &mut Value) -> Instant {
        // Taken whole, so the engine never waits while it is written.
        let (state, taken) = {
            let mut state = self.state();
            (mem::take(&mut *state), Instant::now())
        };
        let State {
            runs,
            blocked,
            waiting,
        } = state;
        let blocked = blocked + waiting.map_or(Duration::ZERO, |since| taken - since);
        line["blocked_s"] = json!(blocked.as_secs_f64());
        let each = |of: &dyn Fn(&Run) -> Value| Value::Array(runs.iter().map(of).collect());
        let read = runs.first().and_then(|run| run.read);
        line["reused"] = json!(read.map(|read| read.reused));
        line["again"] = json!(read.map(|read| read.again));
        line["started_s"] = each(&|run| json!((run.started - arrived).as_secs_f64()));
        line["read_s"] = each(&|run| json!(run.read.map(|read| read.took.as_secs_f64())));
        line["run_s"] = each(&|run| json!(run.ended.map(|(_, took)| took.as_secs_f64())));
        line["reply"] = each(&|run| json!(run.ids.len()));
        line["ids_us"] = each(&|run| json!(gaps(run.started, &run.ids)));
        line["finish"] = each(&|run| json!(run.ended.map(|(finish, _)| finish)));
        line["calls"] = each(&|run| {
            let Calls {
                recognized,
                malformed,
                passed,
            } = run.calls;
            json!({"recognized": recognized, "malformed": malformed, "passed": passed})
        });
        taken
    }

    fn last(&self, change: impl FnOnce(&mut Run)) {
        if let Some(run) = self.state().runs.last_mut() {
            change(run);
        }
    }

    fn state(&self) -> MutexGuard<'_, State> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// A run going on: it ends when this is dropped, as failed unless told otherwise, so also when the engine panics.
pub struct Running<'a> {
    progress: &'a Progress,
    finish: Option<Finish>,
}

impl Running<'_> {
    /// It ended as `finish`, or failed.
    pub fn end(mut self, finish: Option<Finish>) {
        self.finish = finish;
    }
}

impl Drop for Running<'_> {
    fn drop(&mut self) {
        self.progress.end(self.finish);
    }
}

/// The whole microseconds from each of `times` to the next, the first from `start`: what they add up to is within one of the time
/// itself, however many there are.
fn gaps(start: Instant, times: &[Instant]) -> Vec<u64> {
    let mut before = 0;
    times
        .iter()
        .map(|&time| {
            let at = u64::try_from((time - start).as_micros()).unwrap_or(u64::MAX);
            at - mem::replace(&mut before, at)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gaps_add_up_to_each_time() {
        let start = Instant::now();
        let times = [1_900, 3_800, 3_800, 5_700].map(|ns| start + Duration::from_nanos(ns));
        assert_eq!(gaps(start, &times), [1, 2, 0, 2]);
        assert_eq!(gaps(start, &[]), [0; 0]);
    }
}
