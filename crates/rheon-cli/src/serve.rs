//! `serve`: the model over `OpenAI`'s HTTP APIs (Chat Completions, Responses, text completions, Models, health), its engine made on the server's engine
//! thread.

use std::{
    fs::{self, OpenOptions},
    io::{self, BufWriter, Write as _},
    os::unix::fs::OpenOptionsExt as _,
    path::{Path, PathBuf},
    process,
    sync::mpsc,
    thread,
};

use rheon::{
    Error,
    builder::{Ready, text::ends_agree},
    chat::Format,
    sample::{Chooser, Health, Limit, Pick, Read, Reading, TokenEngine},
};
use rheon_serve::{Config, Lines, SealingKey};
use serde_json::{Value, json};

use crate::{
    Failure, Head, Io, Mapped,
    args::Serve,
    run::{context_of, open_outputs},
};

impl Serve {
    /// How the server serves, as given; the rest as [`Config::new`] has it.
    fn config(&self, text: &Path) -> Result<Config, Failure> {
        let id = match &self.id {
            Some(id) => id.clone(),
            None => (text.file_name())
                .ok_or("--id, as the text folder has no name")?
                .to_string_lossy()
                .into_owned(),
        };
        let mut config = Config::new(id);
        config.aliases.clone_from(&self.aliases);
        config.context = match self.context {
            Some(context) => Some(context),
            None => context_of(&self.model.dir)?,
        };
        config.queue = self.queue;
        config.body_limit = self.body_limit;
        if let Some(buffer) = self.buffer {
            config.buffer = buffer;
        }
        config.send_budget = self.send_budget;
        if let Some(held) = self.held {
            config.held = held;
        }
        config.sealing_key = self.sealing_key.as_deref().map(sealing_key).transpose()?;
        config.mark_prefix = self.mark_prefix;
        Ok(config)
    }
}

/// Writes the lines sent to it to `file`, new and readable by its owner alone, as a run's traces hold its prompts: a thread of its
/// own writes each line as it comes, until every sender is gone, and stops at its first error.
fn trace_file(
    file: &Path,
) -> io::Result<(mpsc::Sender<Value>, thread::JoinHandle<io::Result<()>>)> {
    let file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(file)?;
    let (sender, lines) = mpsc::channel::<Value>();
    let writer = thread::spawn(move || {
        let mut out = BufWriter::new(file);
        for line in lines {
            writeln!(out, "{line}")?;
            out.flush()?;
        }
        Ok(())
    });
    Ok((sender, writer))
}

/// The key in `file`: 64 hexadecimal digits.
fn sealing_key(file: &Path) -> Result<SealingKey, Failure> {
    let text = fs::read_to_string(file)?;
    let digits = text.trim();
    if digits.len() != 64 {
        return Err(format!("{}: 64 hexadecimal digits", file.display()).into());
    }
    let mut key = [0; 32];
    for (byte, pair) in key.iter_mut().zip(digits.as_bytes().chunks(2)) {
        *byte = u8::from_str_radix(std::str::from_utf8(pair)?, 16)?;
    }
    Ok(SealingKey(key))
}

/// The engine `build` makes of `tensors`, which it keeps; finished and refused unless it ends at `ends`, the format's from `text`.
pub fn made<R: Ready>(
    tensors: Mapped,
    ends: &[u32],
    text: &Path,
    build: impl FnOnce(&Mapped) -> Result<R, Failure>,
) -> Result<(R, Mapped), Failure> {
    let mut ready = build(&tensors)?;
    let agreed = ends_agree(ready.engine().ends(), ends, text);
    if let Err(error) = agreed {
        // Finished as failed, so that other ranks are let go at once; this failure is what it returns.
        drop(ready.finish(Err::<(), _>(Error::InvalidConfig(error.to_string()))));
        return Err(error.into());
    }
    Ok((ready, tensors))
}

/// Serves `format` at the given address over the engine `make` builds on the engine thread, with the tensors it keeps, until `io.stop` (else Ctrl-C); then lets
/// running requests end and waits for the engine to finish, or, on Ctrl-C, ends at once on a second. Fails if the engine couldn't be
/// made, failed to finish or panicked.
pub fn serve<F, R, M>(
    args: &Serve,
    head: &Head,
    io: &mut Io<'_>,
    format: F,
    make: M,
) -> Result<(), Failure>
where
    F: Format + Send + Sync + 'static,
    F::Limits: Send + 'static,
    R: Ready + 'static,
    M: FnOnce() -> Result<(R, Mapped), Failure> + Send + 'static,
{
    let text = args.text.as_deref().unwrap_or(&args.model.dir);
    let mut config = args.config(text)?;
    let runtime = tokio::runtime::Runtime::new()?;
    let address = args.address.as_deref().unwrap_or("127.0.0.1:8000");
    let listener = runtime.block_on(tokio::net::TcpListener::bind(address))?;
    // The files the engine writes, apart from each other and the files it reads; then the traces, made new, so apart from all of
    // them.
    let model = &args.model;
    let folders = [Some(&model.dir), model.experts.as_ref()]
        .into_iter()
        .flatten();
    let read = folders.chain(head.files.read_by(args.role));
    let read: Vec<&Path> = (read.map(PathBuf::as_path)).chain([text]).collect();
    let opened = open_outputs(&[], &read, &head.files.kept())?;
    let traces = (args.traces.as_deref()).map(|path| {
        trace_file(path).map_err(|error| format!("--traces {}: {error}", path.display()).into())
    });
    let writer = match traces
        .transpose()
        .map_err(|error| opened.made.undone(error))?
    {
        Some((sender, writer)) => {
            config.traces = Some(Lines::To(sender));
            Some(writer)
        }
        None => None,
    };

    let local = listener.local_addr()?;
    writeln!(
        io.stderr,
        "{}",
        head.report(json!({"listening": local.to_string()}))
    )?;
    if let Some(listening) = io.listening.take() {
        let _ = listening.send(local);
    }
    let (finished, ended) = mpsc::channel();
    let router = rheon_serve::router(config, format, move || match make() {
        Ok((mut ready, tensors)) => Ok(Served {
            ends: ready.engine().ends().to_vec(),
            health: ready.engine().health().clone(),
            ready: Some(ready),
            lost: None,
            finished,
            _tensors: tensors,
        }),
        Err(error) => {
            let error = error.to_string();
            let _ = finished.send(Err(error.clone()));
            Err(error)
        }
    });
    let stop = io.stop.take();
    let served = runtime.block_on(async {
        axum::serve(listener, router)
            .with_graceful_shutdown(async {
                if let Some(stop) = stop {
                    let _ = stop.await;
                    return;
                }
                let _ = tokio::signal::ctrl_c().await;
                eprintln!("{}", json!({"stopping": "Ctrl-C again to stop at once"}));
                tokio::spawn(async {
                    let _ = tokio::signal::ctrl_c().await;
                    process::exit(130);
                });
            })
            .await?;
        // The engine finishes once the last request that holds its queue is gone.
        let outcome = tokio::task::spawn_blocking(move || ended.recv()).await?;
        let link = outcome.map_err(|_| "the engine stopped before it was made")??;
        Ok::<_, Failure>(link)
    });
    // Every trace line sent is written before the program ends: the writer ends once the engine thread has let go of its sender.
    if let Some(writer) = writer {
        writer.join().map_err(|_| "the trace writer panicked")??;
    }
    // What its links counted once they ended, such as the CPUs a routed set's router ran on.
    let link = served?;
    if !link.is_null() {
        writeln!(io.stderr, "{}", head.report(json!({"link": link})))?;
    }
    Ok(())
}

/// The engine as the server runs it, and the tensors it reads; finished when the server lets go of it, which `finished` is told,
/// before its tensors go.
struct Served<R: Ready> {
    ready: Option<R>,
    health: Health,
    ends: Vec<u32>,
    /// The first failure that left the engine unable to go on, if one did: it finishes as failed.
    lost: Option<String>,
    finished: mpsc::Sender<Result<Value, String>>,
    _tensors: Mapped,
}

impl<R: Ready> Served<R> {
    fn engine(&mut self) -> &mut R::Engine {
        self.ready
            .as_mut()
            .expect("an engine until it is dropped")
            .engine()
    }

    /// `result`, keeping its failure if it left the engine unable to go on.
    fn kept<T>(&mut self, result: rheon::Result<T>) -> rheon::Result<T> {
        if let Err(error) = &result
            && error.is_lost()
        {
            self.lost.get_or_insert_with(|| error.to_string());
        }
        result
    }
}

impl<R: Ready> TokenEngine for Served<R> {
    fn health(&self) -> &Health {
        &self.health
    }

    fn read(&mut self, ids: &[u32], chooser: &Chooser, limit: &Limit) -> rheon::Result<Read> {
        let read = self.engine().read(ids, chooser, limit);
        self.kept(read)
    }

    fn decode(&mut self, chooser: &Chooser, limit: &Limit) -> rheon::Result<Pick> {
        let picked = self.engine().decode(chooser, limit);
        self.kept(picked)
    }

    fn ends(&self) -> &[u32] {
        &self.ends
    }

    fn read_with(
        &mut self,
        ids: &[u32],
        chooser: &Chooser,
        limit: &Limit,
        how: Reading<'_>,
    ) -> rheon::Result<Read> {
        let read = self.engine().read_with(ids, chooser, limit, how);
        self.kept(read)
    }
}

impl<R: Ready> Drop for Served<R> {
    fn drop(&mut self) {
        if let Some(ready) = self.ready.take() {
            let panicked = thread::panicking();
            let ran = match (&self.lost, panicked) {
                (_, true) => Err(Error::Backend("the engine panicked".into())),
                (Some(lost), false) => Err(Error::Lost(lost.clone())),
                (None, false) => Ok(()),
            };
            let finished = (ready.finish(ran))
                .map(|((), link)| link)
                .map_err(|error| error.to_string());
            let outcome = if panicked {
                Err("the engine panicked".to_owned())
            } else {
                finished
            };
            let _ = self.finished.send(outcome);
        }
    }
}
