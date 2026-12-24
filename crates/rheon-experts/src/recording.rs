//! What a store was asked, and what came of it, kept for replay.
//!
//! A [`Recording`] notes, by one clock and in order: every call that pins (with its thread and request scope), the leases each
//! returned (each bound to its load, and tagged so its release is noted), each load's issue, commitment and end, and marks. It
//! holds expert numbers only. [`Recording::write`] writes it as JSON lines, a header first, and [`read`] reads them back:
//!
//! ```text
//! {"recording":"rheon-store-calls","version":1,"began":1796652841.47}
//! {"at":0.0012,"e":"call","thread":1,"scope":[4,0],"retries":true,"call":{"request":{"layer":3,"ids":[7,9],"rows":1,"used":[1,1],"demand":true}},"leases":[{"expert":7,"load":12,"tag":31,"ended":true},{"expert":9,"load":13,"tag":32,"ended":false}],"pinned":false}
//! {"at":0.0013,"e":"issued","load":13,"layer":3,"expert":9,"demand":true}
//! {"at":0.0014,"e":"committed","load":13}
//! {"at":0.0051,"e":"ended","load":13,"end":"loaded"}
//! {"at":0.0090,"e":"released","tag":32}
//! {"at":0.0100,"e":"mark","label":"decoding"}
//! ```
//!
//! Times are seconds since the recording began; `"began"` is when, in the wall clock's seconds since 1970, for joining a recording
//! with other diagnostics (headers written before it was added lack it). A failed call has `"error"` instead of `"leases"`, and `"pinned":true` for
//! [`Error::Pinned`]; a call outside any request scope has `"scope":null`. `"retries"` says whether its caller retries a call
//! that finds no room. A lease's `"ended"` says whether its load had ended when the store reserved it.

use std::{
    cell::Cell,
    collections::{BTreeSet, HashMap},
    io::{self, BufRead, Write},
    mem,
    sync::{
        Arc, Mutex, PoisonError,
        atomic::{AtomicU64, Ordering},
    },
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use rheon_core::{Error, ExpertKey, LeaseTag, Priority, Released, RequestScope};
use serde::{Deserialize, Serialize};

/// The recording's format, in its header.
pub const FORMAT: &str = "rheon-store-calls";
/// Its version, in its header.
pub const VERSION: u32 = 1;

/// How often [`Recording::settled`] looks again.
const SETTLING: Duration = Duration::from_millis(5);

/// A store's calls and loads, as they happened.
#[derive(Debug)]
pub struct Recording {
    start: Instant,
    began: SystemTime,
    events: Mutex<Vec<(Instant, Event)>>,
    ready: Mutex<Ready>,
    released: Released,
    tags: AtomicU64,
    loads: AtomicU64,
}

/// One line of a recording: when, in seconds since it began, and what.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Line {
    /// Seconds since the recording began.
    pub at: f64,
    /// What happened.
    #[serde(flatten)]
    pub event: Event,
}

/// What a recording notes.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "e", rename_all = "snake_case")]
pub enum Event {
    /// A call that pins, made on `thread`; attempt `scope[1]` of request `scope[0]` if in a request scope.
    Call {
        /// The calling thread's number.
        thread: u64,
        /// Its request scope and attempt, if in one.
        scope: Option<[u64; 2]>,
        /// Whether, in a scope, its caller retries a call that finds no room.
        retries: bool,
        /// The call.
        call: Call,
        /// What it returned, if it succeeded.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        leases: Option<Vec<Leased>>,
        /// Why it failed, if it did.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        error: Option<String>,
        /// Whether it failed for want of room ([`Error::Pinned`]).
        #[serde(default)]
        pinned: bool,
    },
    /// A load issued, of `expert` of `layer`.
    Issued {
        /// The load's number.
        load: u64,
        /// The layer.
        layer: u16,
        /// The expert.
        expert: u16,
        /// Whether it is needed now, rather than guessed.
        demand: bool,
    },
    /// The store will read a load: a thread that reads decided to go on with it, or the request read it itself.
    Committed {
        /// The load's number.
        load: u64,
    },
    /// A load ended.
    Ended {
        /// The load's number.
        load: u64,
        /// How.
        end: End,
    },
    /// A lease and its clones were all let go of.
    Released {
        /// The lease's tag.
        tag: u64,
    },
    /// A moment the engine marked: `"decoding"` where decoding starts, `"token"` as each token is returned.
    Mark {
        /// What.
        label: String,
    },
}

/// A call that pins.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Call {
    /// `request_for`.
    Request {
        /// The layer.
        layer: u16,
        /// Its experts, in the order asked.
        ids: Vec<u16>,
        /// The step's rows.
        rows: usize,
        /// How many rows use each expert.
        used: Vec<usize>,
        /// Whether they are needed now, rather than guessed.
        demand: bool,
    },
    /// `stay`.
    Stay {
        /// The layer.
        layer: u16,
    },
    /// `kept`.
    Kept {
        /// The layer.
        layer: u16,
        /// The rooms to leave free.
        need: usize,
    },
}

impl Call {
    /// Whether what it asks for is needed now: anything but a guess.
    pub const fn needed(&self) -> bool {
        match self {
            Self::Request { demand, .. } => *demand,
            Self::Stay { .. } | Self::Kept { .. } => true,
        }
    }

    /// The rows of the step, for a request.
    pub const fn rows(&self) -> Option<usize> {
        match self {
            Self::Request { rows, .. } => Some(*rows),
            Self::Stay { .. } | Self::Kept { .. } => None,
        }
    }
}

/// A lease a call returned.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Leased {
    /// The expert, of the call's layer.
    pub expert: u16,
    /// The load it waits on.
    pub load: u64,
    /// Its tag, noted again when it is let go of.
    pub tag: u64,
    /// Whether that load had ended when the store reserved the lease.
    pub ended: bool,
}

/// How a load ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum End {
    /// Read whole.
    Loaded,
    /// A read failed.
    Failed,
    /// Given up before it was read, or partway.
    Abandoned,
}

#[derive(Serialize, Deserialize)]
struct Header {
    recording: String,
    version: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    began: Option<f64>,
}

/// Each lease's load, by tag, and when each load first ended: for [`Recording::ready`].
#[derive(Debug, Default)]
struct Ready {
    loads: HashMap<u64, u64>,
    ends: HashMap<u64, Instant>,
}

static THREADS: AtomicU64 = AtomicU64::new(1);

thread_local! {
    static THREAD: Cell<u64> = const { Cell::new(0) };
}

/// This thread's number in recordings.
fn thread() -> u64 {
    THREAD.with(|id| {
        if id.get() == 0 {
            id.set(THREADS.fetch_add(1, Ordering::Relaxed));
        }
        id.get()
    })
}

impl Default for Recording {
    fn default() -> Self {
        Self {
            start: Instant::now(),
            began: SystemTime::now(),
            events: Mutex::default(),
            ready: Mutex::default(),
            released: Released::default(),
            tags: AtomicU64::new(1),
            loads: AtomicU64::new(1),
        }
    }
}

impl Recording {
    /// A recording that begins now.
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    /// When it began, by the wall clock.
    pub const fn began(&self) -> SystemTime {
        self.began
    }

    fn note(&self, event: Event) {
        let now = Instant::now();
        (self.events.lock().unwrap_or_else(PoisonError::into_inner)).push((now, event));
    }

    /// Marks this moment: `"decoding"` where decoding starts, `"token"` as each token is returned.
    pub fn mark(&self, label: &str) {
        self.note(Event::Mark {
            label: label.into(),
        });
    }

    /// For a store that records: a number for a new load.
    pub fn load(&self) -> u64 {
        self.loads.fetch_add(1, Ordering::Relaxed)
    }

    /// For a store that records: a tag for a lease, whose release is noted.
    pub fn tag(&self) -> (u64, Arc<LeaseTag>) {
        let tag = self.tags.fetch_add(1, Ordering::Relaxed);
        (
            tag,
            Arc::new(LeaseTag::new(tag, Arc::clone(&self.released))),
        )
    }

    /// For a store that records: notes a call made on this thread at `at`, in the thread's request scope, and what came of it.
    pub fn call(&self, at: Instant, call: Call, outcome: std::result::Result<&[Leased], &Error>) {
        let attempt = RequestScope::attempt();
        let scope = attempt.map(|(id, attempt, _)| [id, u64::from(attempt)]);
        let retries = attempt.is_some_and(|(.., retries)| retries);
        let (leases, error, pinned) = match outcome {
            Ok(leased) => {
                (self.ready.lock().unwrap_or_else(PoisonError::into_inner))
                    .loads
                    .extend(leased.iter().map(|lease| (lease.tag, lease.load)));
                (Some(leased.to_vec()), None, false)
            }
            Err(error) => (
                None,
                Some(error.to_string()),
                matches!(error, Error::Pinned(_)),
            ),
        };
        let event = Event::Call {
            thread: thread(),
            scope,
            retries,
            call,
            leases,
            error,
            pinned,
        };
        (self.events.lock().unwrap_or_else(PoisonError::into_inner)).push((at, event));
    }

    /// For a store that records: load `load` of `key` was issued at `at`.
    pub fn issued(&self, at: Instant, load: u64, key: ExpertKey, priority: Priority) {
        let event = Event::Issued {
            load,
            layer: key.layer,
            expert: key.expert,
            demand: priority == Priority::Demand,
        };
        (self.events.lock().unwrap_or_else(PoisonError::into_inner)).push((at, event));
    }

    /// For a store that records: it will read load `load`.
    pub fn committed(&self, load: u64) {
        self.note(Event::Committed { load });
    }

    /// For a store that records: load `load` ended at `at`.
    pub fn ended(&self, at: Instant, load: u64, end: End) {
        self.ending(at, load);
        let event = Event::Ended { load, end };
        (self.events.lock().unwrap_or_else(PoisonError::into_inner)).push((at, event));
    }

    /// For a store that records: load `load` ends at `at`, before its completion is published, so that [`Self::ready`] already says
    /// so to whoever it wakes; [`Self::ended`] notes the event. The earliest end is kept.
    pub fn ending(&self, at: Instant, load: u64) {
        (self.ready.lock().unwrap_or_else(PoisonError::into_inner))
            .ends
            .entry(load)
            .and_modify(|ended| *ended = (*ended).min(at))
            .or_insert(at);
    }

    /// When the load that the lease tagged `tag` is bound to first ended, if it has.
    pub fn ready(&self, tag: u64) -> Option<Instant> {
        let ready = self.ready.lock().unwrap_or_else(PoisonError::into_inner);
        ready
            .loads
            .get(&tag)
            .and_then(|load| ready.ends.get(load))
            .copied()
    }

    /// What was noted so far, in time order.
    pub fn lines(&self) -> Vec<Line> {
        let mut events = {
            let released =
                mem::take(&mut *self.released.lock().unwrap_or_else(PoisonError::into_inner));
            let mut events = self.events.lock().unwrap_or_else(PoisonError::into_inner);
            events.extend(
                released
                    .into_iter()
                    .map(|(tag, at)| (at, Event::Released { tag })),
            );
            events.clone()
        };
        events.sort_by_key(|(at, _)| *at);
        (events.iter())
            .map(|(at, event)| Line {
                at: at.saturating_duration_since(self.start).as_secs_f64(),
                event: event.clone(),
            })
            .collect()
    }

    /// Whether every load issued so far has ended, waiting up to `patience` for those that haven't.
    pub fn settled(&self, patience: Duration) -> bool {
        let until = Instant::now() + patience;
        loop {
            let (mut issued, mut ended) = (BTreeSet::new(), BTreeSet::new());
            for (_, event) in self
                .events
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .iter()
            {
                match event {
                    Event::Issued { load, .. } => {
                        issued.insert(*load);
                    }
                    Event::Ended { load, .. } => {
                        ended.insert(*load);
                    }
                    _ => {}
                }
            }
            if issued.is_subset(&ended) {
                return true;
            }
            if Instant::now() >= until {
                return false;
            }
            thread::sleep(SETTLING);
        }
    }

    /// Writes what was noted so far, in time order, as JSON lines after a header.
    pub fn write(&self, mut out: impl Write) -> io::Result<()> {
        let began = self.began.duration_since(UNIX_EPOCH).unwrap_or_default();
        let header = Header {
            recording: FORMAT.into(),
            version: VERSION,
            began: Some(began.as_secs_f64()),
        };
        serde_json::to_writer(&mut out, &header)?;
        writeln!(out)?;
        for line in self.lines() {
            serde_json::to_writer(&mut out, &line)?;
            writeln!(out)?;
        }
        out.flush()
    }
}

/// A recording could not be read or replayed.
#[derive(Debug, thiserror::Error)]
pub enum ReadError {
    /// The input has no header.
    #[error("empty recording")]
    Empty,
    /// Reading a line failed.
    #[error("reading a recording: {0}")]
    Io(#[from] io::Error),
    /// A header or event is malformed.
    #[error("invalid recording: {0}")]
    Json(#[from] serde_json::Error),
    /// The header identifies an unsupported format.
    #[error("recording of {format} version {version}, expected {FORMAT} version {VERSION}")]
    Format {
        /// Format in the header.
        format: String,
        /// Declared version.
        version: u32,
    },
    /// An event precedes its predecessor.
    #[error("recording out of time order")]
    Order,
}

/// Reads a header and events in time order.
pub fn read(text: impl BufRead) -> std::result::Result<Vec<Line>, ReadError> {
    let mut lines = text.lines();
    let first = lines.next().ok_or(ReadError::Empty)??;
    let header: Header = serde_json::from_str(&first)?;
    if (header.recording.as_str(), header.version) != (FORMAT, VERSION) {
        return Err(ReadError::Format {
            format: header.recording,
            version: header.version,
        });
    }

    let mut read = Vec::new();
    for line in lines {
        read.push(serde_json::from_str::<Line>(&line?)?);
    }
    if !read.is_sorted_by(|a, b| a.at <= b.at) {
        return Err(ReadError::Order);
    }
    Ok(read)
}
