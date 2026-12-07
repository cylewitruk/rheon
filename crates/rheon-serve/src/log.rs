//! Telemetry: one JSON line per request, written by a thread of its own so no request waits on the output.

use std::{
    io::{self, Write as _},
    sync::mpsc,
    thread,
};

use serde_json::Value;

/// Where telemetry lines go.
#[derive(Clone, Debug, Default)]
pub enum Telemetry {
    /// Standard error, one line each.
    #[default]
    Stderr,
    /// A channel, each line as a value.
    To(mpsc::Sender<Value>),
}

/// The handle requests write telemetry through.
#[derive(Clone, Debug)]
pub struct Log(mpsc::Sender<Value>);

impl Log {
    /// Starts writing to `telemetry`: to standard error by a writer thread, which ends when every `Log` is dropped.
    pub fn start(telemetry: Telemetry) -> Self {
        match telemetry {
            Telemetry::To(sender) => Self(sender),
            Telemetry::Stderr => {
                let (sender, lines) = mpsc::channel::<Value>();
                thread::spawn(move || {
                    for line in lines {
                        let _ = writeln!(io::stderr().lock(), "{line}");
                    }
                });
                Self(sender)
            }
        }
    }

    /// Writes `line`.
    pub fn line(&self, line: Value) {
        let _ = self.0.send(line);
    }
}
