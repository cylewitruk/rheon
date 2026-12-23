//! Diagnostics: every queue's command buffers, as they complete, written to the file a backend is given
//! ([`Backend::with_gpu_times`](crate::Backend::with_gpu_times)). The first line holds
//! the clocks, `{"uptime":…,"unix":…}`: [`host_time`] and the wall clock's seconds at one moment, so that GPU times can be joined
//! with what is timed by the wall clock. Then one line a command buffer:
//!
//! ```text
//! {"queue":0,"batch":12,"committed":63355.97,"gpu":[63356.03,63356.16],"waited":[0],"launches":["fused_picked","swiglu"],"steps":2}
//! ```
//!
//! Times are in seconds of [`host_time`]; `gpu` is null for a buffer that failed or whose times the device doesn't tell. A thread of
//! its own writes the lines, so a completing buffer only formats one.

use std::{
    convert::Infallible,
    fs::File,
    io::{self, LineWriter, Write as _},
    path::Path,
    sync::mpsc,
    thread,
    time::{SystemTime, UNIX_EPOCH},
};

use rheon_core::{BatchId, QueueId};
use serde_json::json;

use crate::queue::{Ran, host_time};

/// What the writer is sent.
#[derive(Debug)]
enum Sent {
    Line(String),
    /// Dropped once every line sent before it is written.
    Reached(mpsc::Sender<Infallible>),
}

/// Where a queue notes its command buffers. The file stays open for them while any is held, also once its [`Sink`] has gone.
#[derive(Clone, Debug)]
pub struct Lines(mpsc::Sender<Sent>);

impl Lines {
    /// Notes command buffer `ran` of batch `batch` on queue `queue`.
    pub fn note(&self, queue: QueueId, batch: BatchId, ran: &Ran) {
        let line = json!({
            "queue": queue.get(),
            "batch": batch.get(),
            "committed": ran.committed,
            "gpu": ran.gpu,
            "waited": ran.waited,
            "launches": ran.launches,
            "steps": ran.steps,
        });
        // A writer that has stopped has said why.
        let _ = self.0.send(Sent::Line(line.to_string()));
    }
}

/// The file command buffers' times go to, as a backend and its clones hold it. Dropped, it waits until every line noted before is
/// written.
#[derive(Debug)]
pub struct Sink(Lines);

impl Sink {
    /// Creates `path`, writes the clocks line, and starts the thread that writes the rest.
    pub fn open(path: &Path) -> io::Result<Self> {
        let shown = path.display().to_string();
        let mut file = LineWriter::new(File::create(path)?);
        let unix = (SystemTime::now().duration_since(UNIX_EPOCH)).unwrap_or_default();
        let clocks = json!({"uptime": host_time(), "unix": unix.as_secs_f64()});
        writeln!(file, "{clocks}")?;
        let (lines, sent) = mpsc::channel();
        thread::Builder::new()
            .name("rheon-gpu-times".into())
            .spawn(move || {
                let failed = sent.iter().find_map(|sent| match sent {
                    Sent::Line(line) => writeln!(file, "{line}").err(),
                    Sent::Reached(reached) => {
                        drop(reached);
                        None
                    }
                });
                // Nothing waits for this thread any more, as what waits may hold standard error.
                drop(sent);
                if let Some(error) = failed {
                    eprintln!("GPU times, {shown}: {error}");
                }
            })?;
        Ok(Self(Lines(lines)))
    }

    /// Where a queue notes its command buffers.
    pub fn lines(&self) -> Lines {
        self.0.clone()
    }
}

impl Drop for Sink {
    fn drop(&mut self) {
        let (reached, waits) = mpsc::channel();
        // Nothing is ever received: the wait ends when the writer gets there, or has stopped.
        let _ = self.0.0.send(Sent::Reached(reached));
        let _ = waits.recv();
    }
}

#[cfg(test)]
mod tests {
    use std::{env, fs, process};

    use rheon_core::{BatchId, QueueId};
    use serde_json::Value;

    use super::Sink;
    use crate::queue::Ran;

    #[test]
    fn a_sink_writes_the_clocks_then_a_line_a_buffer() {
        let path = env::temp_dir().join(format!("rheon-gpu-times-{}.jsonl", process::id()));
        let sink = Sink::open(&path).unwrap();
        let (queue, batch) = (QueueId::unique(), BatchId::unique());
        let ran = Ran {
            committed: 1.5,
            gpu: Some([2.0, 2.25]),
            waited: vec![0, 2],
            launches: vec!["fused_picked", "swiglu"],
            steps: 2,
        };
        // Written once the sink has gone, though a queue may note more.
        let lines = sink.lines();
        lines.note(queue, batch, &ran);
        lines.note(queue, batch, &Ran { gpu: None, ..ran });
        drop(sink);
        let text = fs::read_to_string(&path).unwrap();
        fs::remove_file(&path).unwrap();
        let lines: Vec<Value> = text
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(lines.len(), 3);
        assert!(lines[0]["uptime"].as_f64().unwrap() > 0.0);
        assert!(lines[0]["unix"].as_f64().unwrap() > 1.0e9);
        assert_eq!(lines[1]["queue"], queue.get());
        assert_eq!(lines[1]["batch"], batch.get());
        assert_eq!(lines[1]["committed"], 1.5);
        assert_eq!(lines[1]["gpu"], serde_json::json!([2.0, 2.25]));
        assert_eq!(lines[1]["waited"], serde_json::json!([0, 2]));
        assert_eq!(lines[1]["steps"], 2);
        assert_eq!(
            lines[1]["launches"],
            serde_json::json!(["fused_picked", "swiglu"])
        );
        assert_eq!(lines[2]["gpu"], Value::Null);
    }
}
