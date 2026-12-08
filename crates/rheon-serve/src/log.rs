//! Lines of JSON, telemetry's and traces', sent on so that no request waits on their output.

use std::{
    io::{self, Write as _},
    sync::mpsc,
    thread,
};

use serde_json::Value;

/// Where lines of JSON go.
#[derive(Debug, Default)]
pub enum Lines {
    /// Standard error, one line each.
    #[default]
    Stderr,
    /// A channel, each line as a value.
    To(mpsc::Sender<Value>),
}

/// The handle lines are written through.
#[derive(Clone, Debug)]
pub struct Log(mpsc::Sender<Value>);

impl Log {
    /// Starts writing to `lines`: to standard error by a writer thread, which ends when every `Log` is dropped.
    pub fn start(lines: Lines) -> Self {
        match lines {
            Lines::To(sender) => Self(sender),
            Lines::Stderr => {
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
