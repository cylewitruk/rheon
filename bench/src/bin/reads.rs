//! Replays a recording of GLM-5's store on a store built as the engine builds it, from the same folder and settings:
//!
//! `reads --model DIR --recording FILE [--settings HOST.toml] [--set path=value]... [--check true] [--save FILE]`
//!
//! Prints one JSON object: the recording's own numbers, the replay's, where the replay went otherwise, and the bytes it read from
//! each copy, and how late its requests came; `--save FILE` writes the replay's own recording. With `--check true`, the pass isn't timed: every load is checked against the checkpoint read another way, and a
//! mismatch, or a set of checked loads other than those that succeeded, fails it. On macOS, where the engine runs.

#[cfg(target_os = "macos")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    macos::main()
}

#[cfg(not(target_os = "macos"))]
fn main() {
    eprintln!("the engine whose store this replays runs on macOS");
    std::process::exit(2);
}

#[cfg(target_os = "macos")]
mod macos {
    use std::{
        env,
        error::Error,
        fs::File,
        io::BufReader,
        path::PathBuf,
        sync::{
            Arc,
            atomic::{AtomicBool, Ordering},
            mpsc,
        },
        thread,
        time::Duration,
    };

    use bench_experts::reads;
    use rheon::{
        experts_store::{
            Recording, SourceReader,
            recording::{self, Line},
        },
        ready::glm5_flash::{self, Folder},
        safetensors::Checkpoint,
    };
    use serde_json::json;

    /// How long a request that fails for want of room is retried, as the engine's caller does.
    const PATIENCE: Duration = Duration::from_secs(5);

    struct Args {
        model: PathBuf,
        recording: PathBuf,
        settings: Option<PathBuf>,
        changes: Vec<String>,
        check: bool,
        save: Option<PathBuf>,
    }

    impl Args {
        fn read() -> Result<Self, Box<dyn Error>> {
            let (mut model, mut recording, mut settings, mut changes, mut check, mut save) =
                (None, None, None, Vec::new(), false, None);
            let mut args = env::args().skip(1);
            while let Some(name) = args.next() {
                let value = args
                    .next()
                    .ok_or_else(|| format!("{name} without a value"))?;
                match name.as_str() {
                    "--model" => model = Some(PathBuf::from(value)),
                    "--recording" => recording = Some(PathBuf::from(value)),
                    "--settings" => settings = Some(PathBuf::from(value)),
                    "--set" => changes.push(value),
                    "--check" => check = value.parse()?,
                    "--save" => save = Some(PathBuf::from(value)),
                    _ => return Err(format!("an argument {name}").into()),
                }
            }
            Ok(Self {
                model: model.ok_or("--model")?,
                recording: recording.ok_or("--recording")?,
                settings,
                changes,
                check,
                save,
            })
        }
    }

    pub fn main() -> Result<(), Box<dyn Error>> {
        let args = Args::read()?;
        let live: Vec<Line> = recording::read(BufReader::new(File::open(&args.recording)?))?;
        let mut layers = glm5_flash::layers();
        if let Some(file) = &args.settings {
            layers = layers.file(file);
        }
        for change in &args.changes {
            layers = layers.change(change)?;
        }
        let mut settings = glm5_flash::settings(layers)?.settings;
        // The replay's own recording stays in memory: the input's file is never its output.
        settings.store.record = None;
        // SAFETY: nothing changes the model's files while this runs.
        let checkpoint = unsafe { Checkpoint::map(&args.model) }?;
        let folder = Folder {
            dir: &args.model,
            tensors: &checkpoint,
        };
        let stored = glm5_flash::stored(&folder, &settings)?;
        let mut report = json!({"live": reads::stats(&live), "check": args.check});
        // Begun right before the replay, so that its times count from where the replay's do.
        let recording = Recording::new();
        stored.store.record(Arc::clone(&recording));
        let mark = |label: &str| recording.mark(label);
        if args.check {
            let (to_checker, handed) = mpsc::channel();
            stored.store.check_with(to_checker);
            // SAFETY: as above.
            let independent = SourceReader::new(Arc::clone(&stored.catalog), unsafe {
                Checkpoint::map(&args.model)
            }?);
            let done = AtomicBool::new(false);
            let (backend, independent_ref, done_ref) = (&*stored.backend, &independent, &done);
            let (divergence, checked) = thread::scope(|scope| {
                let checking = scope.spawn(move || {
                    let holds = |lease: &_| reads::holds(backend, lease, independent_ref);
                    reads::check(handed, holds, || done_ref.load(Ordering::SeqCst))
                });
                let (divergence, _) = reads::replay(&live, &*stored.store, PATIENCE, mark);
                let settled = reads::settled(|| recording.lines(), PATIENCE);
                done.store(true, Ordering::SeqCst);
                (
                    divergence,
                    checking.join().map(|checked| (settled, checked)),
                )
            });
            let (settled, checked) = checked.map_err(|_| "the checker panicked")?;
            let verdict = reads::verdict(&checked?, &recording.lines());
            report["divergence"] = json!(divergence);
            report["settled"] = json!(settled);
            report["checked"] = match &verdict {
                Ok(count) => json!({"loads": count}),
                Err(why) => json!({"failed": why}),
            };
            println!("{report}");
            if verdict.is_err() || !settled {
                std::process::exit(1);
            }
            return Ok(());
        }
        let (divergence, begun) = reads::replay(&live, &*stored.store, PATIENCE, mark);
        let replayed = recording.lines();
        let begun = begun
            .saturating_duration_since(recording.begun())
            .as_secs_f64();
        report["replay"] = json!(reads::stats(&replayed));
        report["late_ms"] = json!(reads::lateness(&live, &replayed, begun));
        if let Some(save) = &args.save {
            recording.write(std::io::BufWriter::new(File::create(save)?))?;
        }
        report["divergence"] = json!(divergence);
        report["read_bytes"] = json!(stored.store.reader().bytes());
        println!("{report}");
        Ok(())
    }
}
