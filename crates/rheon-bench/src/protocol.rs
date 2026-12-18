//! What the driver and an engine say to each other: one JSON document per line, on the engine's standard input and output.

use std::{collections::BTreeMap, path::PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// What is to be timed. The kind decides what `with` means.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Case {
    /// Its name in the report.
    pub name: String,
    /// What an engine has to do.
    pub kind: String,
    /// Sizes and settings.
    pub with: Value,
    /// The folder with the inputs, if the kind has a generator.
    pub inputs: Option<PathBuf>,
}

/// Samples in a row. Their ids count from 0: first those that warm up, then the timed ones.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Samples {
    /// How many come first, to warm up.
    pub warm_up: usize,
    /// How many count.
    pub timed: usize,
    /// How long to wait after each, in microseconds.
    pub gap_us: u64,
}

impl Samples {
    /// All of them.
    pub const fn total(&self) -> usize {
        self.warm_up + self.timed
    }
}

/// What the driver says.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "say", rename_all = "snake_case")]
pub enum Request {
    /// Who are you? Answered by [`Reply::Hello`].
    Hello,
    /// Get ready for a case. Answered by [`Reply::Prepared`] or [`Reply::NotRun`].
    Prepare {
        /// The case.
        case: Case,
    },
    /// Run samples. Answered by [`Reply::Ran`], once, at the end.
    Run {
        /// Which.
        samples: Samples,
    },
    /// Run the same samples in the same order, untimed, and keep what some of them made. Answered by [`Reply::Checked`].
    Check {
        /// Which are run.
        samples: Samples,
        /// Ids of those whose output is kept, as soon as each is made.
        keep: Vec<usize>,
        /// The folder to keep them in.
        to: PathBuf,
    },
    /// End. Answered by [`Reply::Bye`], or by [`Reply::Failed`], which fails the run or check.
    Bye,
}

/// What an engine answers.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "say", rename_all = "snake_case")]
pub enum Reply {
    /// To [`Request::Hello`].
    Hello(Hello),
    /// The case can be run.
    Prepared(Prepared),
    /// The case can't be run by this engine.
    NotRun(NotRun),
    /// To [`Request::Run`].
    Ran(Ran),
    /// To [`Request::Check`].
    Checked {
        /// The kept samples' outputs.
        outputs: Vec<Output>,
    },
    /// It didn't work.
    Failed {
        /// Why.
        why: String,
    },
    /// To [`Request::Bye`].
    Bye,
}

/// What a sample made.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Output {
    /// The sample's id.
    pub id: usize,
    /// The file that it is in.
    pub file: PathBuf,
}

/// Who an engine is.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Hello {
    /// Its name.
    pub name: String,
    /// Versions of it and of what it uses.
    pub versions: BTreeMap<String, String>,
    /// What it runs on.
    pub device: String,
}

/// What an engine will run for a case, in its own words: kernels, types, memory, and where it differs from the case. The same
/// each time it gets ready: a run whose words differ from those when it was checked doesn't count.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Prepared {
    /// A description.
    pub what: Value,
}

/// Why a case isn't run.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct NotRun {
    /// The reason.
    pub why: String,
}

/// What came of a run.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Ran {
    /// Every sample, in order.
    pub samples: Vec<Sample>,
    /// What else was counted: loads, bytes, peak memory.
    #[serde(default)]
    pub counters: BTreeMap<String, f64>,
}

/// One sample's times, in nanoseconds.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Sample {
    /// Its id.
    pub id: usize,
    /// From when it started to when it stopped.
    pub elapsed_ns: u64,
    /// From the end of the one before to its start, if there was one.
    #[serde(default)]
    pub gap_ns: Option<u64>,
    /// Named pieces. Those of other threads may overlap.
    #[serde(default)]
    pub parts: BTreeMap<String, u64>,
    /// What the device says.
    #[serde(default)]
    pub device: Device,
}

/// What a device says about a sample.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "is", rename_all = "snake_case")]
pub enum Device {
    /// Nothing.
    #[default]
    Unknown,
    /// It failed to say.
    Failed,
    /// The work's times, in nanoseconds.
    Timed {
        /// Of all pieces of work, added up.
        sum_ns: u64,
        /// From the first start to the last end.
        span_ns: u64,
    },
}

/// What a kind's checker says about the outputs of one engine, as a JSON document on its standard output. It is given a file with
/// the [`Case`], and one with the list of [`Output`]s, which are there.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Verdict {
    /// Whether they are within the limits.
    pub right: bool,
    /// How far they are from the exact answer, by the kind's own measure.
    #[serde(default)]
    pub distance: Option<f64>,
    /// More, for a reader.
    #[serde(default)]
    pub notes: String,
}
