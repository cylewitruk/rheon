//! Diagnostics: every queue's command buffers, as they complete, written to the file that [`VARIABLE`] names. The first line holds
//! the clocks, `{"uptime":…,"unix":…}`: [`host_time`] and the wall clock's seconds at one moment, so that GPU times can be joined
//! with what is timed by the wall clock. Then one line a command buffer:
//!
//! ```text
//! {"queue":0,"batch":12,"committed":63355.97,"gpu":[63356.03,63356.16],"waited":[0],"launches":["fused_picked","swiglu"]}
//! ```
//!
//! Times are in seconds of [`host_time`]; `gpu` is null for a buffer that failed or whose times the device doesn't tell. A thread of
//! its own writes the lines, so a completing buffer only formats one.

use std::{
    env,
    fs::File,
    io::{self, LineWriter, Write as _},
    path::Path,
    sync::{Mutex, OnceLock, PoisonError, mpsc},
    thread::{self, JoinHandle},
    time::{SystemTime, UNIX_EPOCH},
};

use rheon_core::{BatchId, QueueId};
use serde_json::json;

use crate::queue::{Ran, host_time};

/// The environment variable that names the file.
pub const VARIABLE: &str = "RHEON_GPU_TIMES";

/// Where command buffers' times go.
#[derive(Debug)]
pub struct Sink {
    lines: Mutex<Option<mpsc::Sender<String>>>,
    writer: Option<JoinHandle<()>>,
}

/// The process's sink, if [`VARIABLE`] names a file; made on first use. A file that can't be made is reported once, on standard
/// error, and nothing is noted.
pub fn sink() -> Option<&'static Sink> {
    static SINK: OnceLock<Option<Sink>> = OnceLock::new();
    SINK.get_or_init(|| {
        let path = env::var_os(VARIABLE)?;
        Sink::open(Path::new(&path))
            .inspect_err(|error| eprintln!("{VARIABLE}: {}: {error}", path.display()))
            .ok()
    })
    .as_ref()
}

impl Sink {
    /// Creates `path`, writes the clocks line, and starts the thread that writes the rest.
    pub fn open(path: &Path) -> io::Result<Self> {
        let mut file = LineWriter::new(File::create(path)?);
        let unix = (SystemTime::now().duration_since(UNIX_EPOCH)).unwrap_or_default();
        let clocks = json!({"uptime": host_time(), "unix": unix.as_secs_f64()});
        writeln!(file, "{clocks}")?;
        let (lines, written) = mpsc::channel::<String>();
        let writer = thread::Builder::new()
            .name("rheon-gpu-times".into())
            .spawn(move || {
                for line in written {
                    if let Err(error) = writeln!(file, "{line}") {
                        eprintln!("{VARIABLE}: {error}");
                        return;
                    }
                }
            })?;
        Ok(Self {
            lines: Mutex::new(Some(lines)),
            writer: Some(writer),
        })
    }

    /// Notes command buffer `ran` of batch `batch` on queue `queue`.
    pub fn note(&self, queue: QueueId, batch: BatchId, ran: &Ran) {
        let line = json!({
            "queue": queue.get(),
            "batch": batch.get(),
            "committed": ran.committed,
            "gpu": ran.gpu,
            "waited": ran.waited,
            "launches": ran.launches,
        });
        let lines = self.lines.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(lines) = lines.as_ref() {
            // A writer that has stopped has said why.
            let _ = lines.send(line.to_string());
        }
    }
}

/// Writes every line noted, then ends the writer.
impl Drop for Sink {
    fn drop(&mut self) {
        drop(
            self.lines
                .get_mut()
                .unwrap_or_else(PoisonError::into_inner)
                .take(),
        );
        if let Some(writer) = self.writer.take() {
            let _ = writer.join();
        }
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
        };
        sink.note(queue, batch, &ran);
        sink.note(queue, batch, &Ran { gpu: None, ..ran });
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
        assert_eq!(
            lines[1]["launches"],
            serde_json::json!(["fused_picked", "swiglu"])
        );
        assert_eq!(lines[2]["gpu"], Value::Null);
    }
}
