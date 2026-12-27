//! `serve`: the model over `OpenAI`'s HTTP APIs (Chat Completions, Responses, text completions, Models, health), its engine made on the server's engine
//! thread.

use std::{
    fs::{self, OpenOptions},
    io::{self, BufWriter, Write as _},
    os::unix::fs::OpenOptionsExt as _,
    path::{Path, PathBuf},
    process,
    sync::{Arc, mpsc},
    thread,
};

use rheon::{
    Error,
    builder::{Ready, text::ends_agree},
    chat::Format,
    error::Cause,
    sample::{Chooser, Health, Limit, Pick, Read, Reading, TokenEngine},
};
use rheon_serve::{Config, Lines, SealingKey};
use serde_json::{Value, json};
use tokio::{
    signal::unix::{Signal, SignalKind, signal},
    sync::oneshot,
};

use crate::{
    Failure, Head, Io, OutputError, ServeError,
    args::Serve,
    error::Aborted,
    run::{context_of, open_outputs},
};

impl Serve {
    /// How the server serves, as given; the rest as [`Config::new`] has it.
    fn config(&self, text: &Path) -> Result<Config, Failure> {
        let id = match &self.id {
            Some(id) => id.clone(),
            None => (text.file_name())
                .ok_or(ServeError::Id)?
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
    let text = fs::read_to_string(file).map_err(|error| Failure::at(file, error))?;
    let digits = text.trim();
    if digits.len() != 64 {
        return Err(Failure::at(file, ServeError::Key));
    }
    let mut key = [0; 32];
    for (byte, pair) in key.iter_mut().zip(digits.as_bytes().chunks(2)) {
        let pair =
            std::str::from_utf8(pair).map_err(|e| Failure::at(file, ServeError::Encoding(e)))?;
        *byte =
            u8::from_str_radix(pair, 16).map_err(|e| Failure::at(file, ServeError::Digit(e)))?;
    }
    Ok(SealingKey(key))
}

/// The engine that `build` makes; finished and refused unless it ends at `ends`, the format's from `text`.
pub fn made<R: Ready>(
    ends: &[u32],
    text: &Path,
    build: impl FnOnce() -> Result<R, Failure>,
) -> Result<R, Failure> {
    let mut ready = build()?;
    let agreed = ends_agree(ready.engine().ends(), ends, text);
    if let Err(error) = agreed {
        // Finished as failed, so that other ranks are let go at once; this failure is what it returns.
        drop(ready.finish(Err::<(), _>(Error::request(Aborted))));
        return Err(error.into());
    }
    Ok(ready)
}

/// Serves `format` at the given address over the engine `make` builds on the engine thread, until `io.stop` (else Ctrl-C); then lets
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
    M: FnOnce() -> Result<R, Failure> + Send + 'static,
{
    let text = args.text.as_deref().unwrap_or(&args.model.dir);
    let mut config = args.config(text)?;
    let runtime = tokio::runtime::Runtime::new()?;
    let address = args.address.as_deref().unwrap_or("127.0.0.1:8000");
    let listener = runtime.block_on(tokio::net::TcpListener::bind(address))?;
    let local = listener.local_addr()?;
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
        trace_file(path)
            .map_err(|error| OutputError::Open("--traces".into(), path.to_owned(), error).into())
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

    let (finished, ended) = mpsc::channel();
    // Listening can precede engine startup. Report the adapter only after a successful build.
    let (started, ready_device) = oneshot::channel();
    let adapter = Arc::clone(&head.adapter);
    let router = rheon_serve::router_with_inspection(
        config,
        format,
        move || match make() {
            Ok(mut ready) => {
                if let Some(device) = adapter.get() {
                    let _ = started.send(device.clone());
                }
                Ok(Served {
                    ends: ready.engine().ends().to_vec(),
                    health: ready.engine().health().clone(),
                    ready: Some(ready),
                    finished,
                })
            }
            Err(error) => {
                let error = Arc::new(error);
                let _ = finished.send(Err(ServeError::Startup(Arc::clone(&error)).into()));
                Err(Cause::new(error))
            }
        },
        Served::release_peers,
    );

    let served = runtime.block_on(async {
        // Even startup errors must reach the trace writer join below.
        let (router, _) =
            router.map_err(|error| opened.made.undone(ServeError::Seal(error).into()))?;
        writeln!(
            io.stderr,
            "{}",
            head.report(json!({"listening": local.to_string()}))
        )
        .map_err(|error| opened.made.undone(error.into()))?;
        if let Some(listening) = io.listening.take() {
            let _ = listening.send(local);
        }
        let stop = Stop::by(io.stop.take())?;
        let http = axum::serve(listener, router).with_graceful_shutdown(stop.told());
        let report = async {
            if let Ok(device) = ready_device.await {
                writeln!(io.stderr, "{}", head.report(json!({"device": device})))?;
            }
            Ok::<_, io::Error>(())
        };
        let (served, reported) = tokio::join!(async { http.await }, report);
        served?;
        reported?;
        // The engine finishes once the last request that holds its queue is gone.
        let outcome = tokio::task::spawn_blocking(move || ended.recv()).await?;
        let link = outcome.map_err(ServeError::Stopped)??;
        Ok::<_, Failure>(link)
    });
    // Every trace line sent is written before the program ends: the writer ends once the engine thread has let go of its sender.
    if let Some(writer) = writer {
        writer.join().map_err(|_| ServeError::Writer)??;
    }
    // What its links counted once they ended, such as the CPUs a routed set's router ran on.
    let link = served?;
    if !link.is_null() {
        writeln!(io.stderr, "{}", head.report(json!({"link": link})))?;
    }
    Ok(())
}

/// What tells a command that goes on to stop.
pub enum Stop {
    /// Whoever runs the program as a library.
    Told(oneshot::Receiver<()>),
    /// Ctrl-C.
    Interrupt(Signal),
}

impl Stop {
    /// `stop`, or, without it, Ctrl-C, which is heard from now on. Within a runtime.
    pub fn by(stop: Option<oneshot::Receiver<()>>) -> io::Result<Self> {
        Ok(match stop {
            Some(stop) => Self::Told(stop),
            None => Self::Interrupt(signal(SignalKind::interrupt())?),
        })
    }

    /// Waits until it does. After Ctrl-C a second one ends the program at once.
    pub async fn told(self) {
        match self {
            Self::Told(stop) => drop(stop.await),
            Self::Interrupt(mut interrupts) => {
                interrupts.recv().await;
                // It stops all the same if nobody reads this.
                let told = json!({"stopping": "Ctrl-C again to stop at once"});
                let _ = writeln!(io::stderr(), "{told}");
                tokio::spawn(async move {
                    interrupts.recv().await;
                    process::exit(130);
                });
            }
        }
    }
}

/// The engine as the server runs it; finished when the server lets go of it, which `finished` is told.
struct Served<R: Ready> {
    ready: Option<R>,
    health: Health,
    ends: Vec<u32>,
    finished: mpsc::Sender<Result<Value, Failure>>,
}

impl<R: Ready> Served<R> {
    fn engine(&mut self) -> &mut R::Engine {
        self.ready
            .as_mut()
            .expect("an engine until it is dropped")
            .engine()
    }

    /// Release the ranks waiting for this engine without ending its lifetime.
    fn release_peers(&mut self) {
        if let (Some(ready), Some(cause)) = (&mut self.ready, self.health.fault()) {
            ready.release_peers(cause);
        }
    }
}

impl<R: Ready> TokenEngine for Served<R> {
    fn health(&self) -> &Health {
        &self.health
    }

    fn read(&mut self, ids: &[u32], chooser: &Chooser, limit: &Limit) -> rheon::Result<Read> {
        self.engine().read(ids, chooser, limit)
    }

    fn decode(&mut self, chooser: &Chooser, limit: &Limit) -> rheon::Result<Pick> {
        self.engine().decode(chooser, limit)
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
        self.engine().read_with(ids, chooser, limit, how)
    }
}

impl<R: Ready> Drop for Served<R> {
    fn drop(&mut self) {
        if let Some(ready) = self.ready.take() {
            let ran = match self.health.fault() {
                Some(cause) => Err(Error::Upstream(cause.clone())),
                None if thread::panicking() => Err(Error::backend(ServeError::Panicked)),
                None => Ok(()),
            };
            let finished = ready.finish(ran);
            let outcome = if thread::panicking() && self.health.fault().is_none() {
                Err(ServeError::Panicked.into())
            } else {
                finished.map(|((), link)| link).map_err(Into::into)
            };
            let _ = self.finished.send(outcome);
        }
    }
}
