//! The program: its arguments, the family's ready-made engine and chat format, and the server over them.

use std::{
    env,
    error::Error,
    fs::{self, OpenOptions},
    io::{self, BufWriter, Write as _},
    num::NonZeroUsize,
    os::unix::fs::OpenOptionsExt as _,
    path::{Path, PathBuf},
    process,
    sync::mpsc,
    thread,
    time::Duration,
};

use rheon::{
    Engine,
    chat::Format,
    family::{Family as _, Folder},
    metal::Backend,
    ready::{
        builder::{ReadyAlone, ReadyRouted},
        glm5::Glm5,
        metal::{Link, connect},
        qwen4::Qwen4,
    },
    safetensors::{Checkpoint, Mmap},
    sample::{Chooser, Limit, Pick, Read, Reading, TokenEngine},
};
use rheon_serve::{Config, Lines, SealingKey};
use serde_json::Value;

/// Whether the engine runs alone or leads two hosts.
#[derive(Clone, Copy)]
enum Role {
    Alone,
    Lead,
}

/// The command's arguments.
struct Args {
    family: String,
    model: PathBuf,
    text: Option<PathBuf>,
    experts: Option<PathBuf>,
    role: Role,
    settings: Option<PathBuf>,
    changes: Vec<String>,
    id: Option<String>,
    aliases: Vec<String>,
    address: String,
    context: Option<usize>,
    queue: Option<NonZeroUsize>,
    body_limit: Option<usize>,
    buffer: Option<NonZeroUsize>,
    send_budget: Option<Duration>,
    held: Option<usize>,
    sealing_key: Option<PathBuf>,
    mark_prefix: bool,
    traces: Option<PathBuf>,
}

impl Args {
    fn read() -> Result<Self, Box<dyn Error>> {
        let mut args = Self {
            family: String::new(),
            model: PathBuf::new(),
            text: None,
            experts: None,
            role: Role::Alone,
            settings: None,
            changes: Vec::new(),
            id: None,
            aliases: Vec::new(),
            address: "127.0.0.1:8000".to_owned(),
            context: None,
            queue: None,
            body_limit: None,
            buffer: None,
            send_budget: None,
            held: None,
            sealing_key: None,
            mark_prefix: false,
            traces: None,
        };
        let (mut family, mut model) = (None, None);
        let mut given = env::args().skip(1);
        while let Some(name) = given.next() {
            let value = given
                .next()
                .ok_or_else(|| format!("{name} without a value"))?;
            match name.as_str() {
                "--family" => family = Some(value),
                "--model" => model = Some(PathBuf::from(value)),
                "--text" => args.text = Some(PathBuf::from(value)),
                "--experts" => args.experts = Some(PathBuf::from(value)),
                "--role" => {
                    args.role = match value.as_str() {
                        "alone" => Role::Alone,
                        "lead" => Role::Lead,
                        other => return Err(format!("a role {other:?}: alone or lead").into()),
                    };
                }
                "--settings" => args.settings = Some(PathBuf::from(value)),
                "--set" => args.changes.push(value),
                "--id" => args.id = Some(value),
                "--alias" => args.aliases.push(value),
                "--address" => args.address = value,
                "--context" => args.context = Some(value.parse()?),
                "--queue" => args.queue = Some(value.parse()?),
                "--body-limit" => args.body_limit = Some(value.parse()?),
                "--buffer" => args.buffer = Some(value.parse()?),
                "--send-budget-ms" => {
                    args.send_budget = Some(Duration::from_millis(value.parse()?));
                }
                "--held" => args.held = Some(value.parse()?),
                "--sealing-key" => args.sealing_key = Some(PathBuf::from(value)),
                "--mark-prefix" => args.mark_prefix = value.parse()?,
                "--traces" => args.traces = Some(PathBuf::from(value)),
                _ => return Err(format!("an argument {name}").into()),
            }
        }
        args.family = family.ok_or("--family")?;
        args.model = model.ok_or("--model")?;
        Ok(args)
    }

    /// The folder of the tokenizer, template and generation settings.
    fn text(&self) -> &Path {
        self.text.as_deref().unwrap_or(&self.model)
    }

    /// How the server serves, as given; the rest as [`Config::new`] has it.
    fn config(&self) -> Result<Config, Box<dyn Error>> {
        let id = match &self.id {
            Some(id) => id.clone(),
            None => (self.text().file_name())
                .ok_or("--id, as the text folder has no name")?
                .to_string_lossy()
                .into_owned(),
        };
        let mut config = Config::new(id);
        config.aliases.clone_from(&self.aliases);
        config.context = match self.context {
            Some(context) => Some(context),
            None => context_of(&self.model)?,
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

/// The model's context, from its `config.json`'s `max_position_embeddings`, at the top or in `text_config`.
fn context_of(dir: &Path) -> Result<Option<usize>, Box<dyn Error>> {
    let config: Value = serde_json::from_slice(&fs::read(dir.join("config.json"))?)?;
    let at = |config: &Value| config["max_position_embeddings"].as_u64();
    let found = at(&config).or_else(|| at(&config["text_config"]));
    Ok(found.map(usize::try_from).transpose()?)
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
fn sealing_key(file: &Path) -> Result<SealingKey, Box<dyn Error>> {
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

pub fn main() -> Result<(), Box<dyn Error>> {
    let args = Args::read()?;
    let config = args.config()?;
    let text = args.text().to_path_buf();
    match args.family.as_str() {
        "glm5" => {
            let mut layers = Glm5::layers();
            if let Some(file) = &args.settings {
                layers = layers.file(file);
            }
            for change in &args.changes {
                layers = layers.change(change)?;
            }
            let settings = Glm5::settings(layers)?.settings;
            let (model, role) = (args.model.clone(), args.role);
            serve(
                &args,
                config,
                rheon::glm5::chat::format(&text)?,
                move || {
                    let checkpoint = leaked(&model)?;
                    let builder = Engine::builder()
                        .with_backend(Backend::new()?)
                        .with_model::<Glm5, _>(Folder::new(&model, checkpoint))
                        .with_settings(settings);
                    Ok(match role {
                        Role::Alone => Ready::Glm5Alone(builder.build()?),
                        Role::Lead => Ready::Glm5Lead(builder.routing(connect(true)).build()?),
                    })
                },
            )
        }
        "qwen4" => {
            let mut layers = Qwen4::layers();
            if let Some(file) = &args.settings {
                layers = layers.file(file);
            }
            for change in &args.changes {
                layers = layers.change(change)?;
            }
            let settings = Qwen4::settings(layers)?.settings;
            let (model, experts, role) = (args.model.clone(), args.experts.clone(), args.role);
            let format = rheon::qwen4::chat::Qwen4::from_folder(&text)?;
            serve(&args, config, format, move || {
                let dir: &'static Path = Box::leak(model.into_boxed_path());
                let experts = match experts {
                    Some(experts) => {
                        let experts: &'static Path = Box::leak(experts.into_boxed_path());
                        Some((experts, leaked(experts)?))
                    }
                    None => None,
                };
                let folder = Folder {
                    experts,
                    ..Folder::new(dir, leaked(dir)?)
                };
                let builder = Engine::builder()
                    .with_backend(Backend::new()?)
                    .with_model::<Qwen4, _>(folder)
                    .with_settings(settings);
                Ok(match role {
                    Role::Alone => Ready::Qwen4Alone(builder.build()?),
                    Role::Lead => Ready::Qwen4Lead(builder.routing(connect(true)).build()?),
                })
            })
        }
        other => Err(format!("a family {other:?}: glm5 or qwen4").into()),
    }
}

/// The tensors of `dir`, mapped for as long as the program runs.
fn leaked(dir: &Path) -> Result<&'static Checkpoint<Mmap>, rheon::Error> {
    // SAFETY: nothing changes the model's files while this runs.
    let checkpoint = unsafe { Checkpoint::map(dir) }?;
    Ok(Box::leak(Box::new(checkpoint)))
}

/// Serves `format` at `args.address` over the engine `make` puts together on the engine thread, until Ctrl-C; then lets running
/// requests end and waits for the engine to finish, or ends at once on a second Ctrl-C. Fails if the engine couldn't be made, failed
/// to finish or panicked, or if its end tokens aren't the format's.
fn serve<F, M>(args: &Args, mut config: Config, format: F, make: M) -> Result<(), Box<dyn Error>>
where
    F: Format + Send + Sync + 'static,
    F::Limits: Send + 'static,
    M: FnOnce() -> Result<Ready, Box<dyn Error>> + Send + 'static,
{
    let runtime = tokio::runtime::Runtime::new()?;
    let listener = runtime.block_on(tokio::net::TcpListener::bind(&args.address))?;
    let writer = match args.traces.as_deref().map(trace_file).transpose()? {
        Some((sender, writer)) => {
            config.traces = Some(Lines::To(sender));
            Some(writer)
        }
        None => None,
    };
    eprintln!(
        "{}",
        serde_json::json!({"listening": listener.local_addr()?.to_string()})
    );
    let ends = format.defaults().ends.clone();
    let (finished, ended) = mpsc::channel();
    let router = rheon_serve::router(config, format, move || match make() {
        Ok(ready) => {
            let served = Served::new(ready, finished);
            if same(&served.ends, &ends) {
                Ok(served)
            } else {
                let error = format!(
                    "the engine ends at {:?}, the format at {ends:?}",
                    served.ends
                );
                served.fail(error.clone());
                Err(error)
            }
        }
        Err(error) => {
            let error = error.to_string();
            let _ = finished.send(Err(error.clone()));
            Err(error)
        }
    });
    let served = runtime.block_on(async {
        axum::serve(listener, router)
            .with_graceful_shutdown(async {
                let _ = tokio::signal::ctrl_c().await;
                eprintln!(
                    "{}",
                    serde_json::json!({"stopping": "Ctrl-C again to stop at once"})
                );
                tokio::spawn(async {
                    let _ = tokio::signal::ctrl_c().await;
                    process::exit(130);
                });
            })
            .await?;
        // The engine finishes once the last request that holds its queue is gone.
        let outcome = tokio::task::spawn_blocking(move || ended.recv()).await?;
        outcome.map_err(|_| "the engine stopped before it was made")??;
        Ok::<_, Box<dyn Error>>(())
    });
    // Every trace line sent is written before the program ends: the writer ends once the engine thread has let go of its sender.
    if let Some(writer) = writer {
        writer.join().map_err(|_| "the trace writer panicked")??;
    }
    served
}

/// Whether `a` and `b` hold the same ids, in any order.
fn same(a: &[u32], b: &[u32]) -> bool {
    let sorted = |ids: &[u32]| {
        let mut ids = ids.to_vec();
        ids.sort_unstable();
        ids.dedup();
        ids
    };
    sorted(a) == sorted(b)
}

/// A family's ready-made engine, alone or leading.
enum Ready {
    Glm5Alone(ReadyAlone<Backend, Glm5>),
    Glm5Lead(ReadyRouted<Backend, Glm5, Link>),
    Qwen4Alone(ReadyAlone<Backend, Qwen4>),
    Qwen4Lead(ReadyRouted<Backend, Qwen4, Link>),
}

/// `$body` with `$engine` bound to `$ready`'s engine, whichever it is.
macro_rules! on_engine {
    ($ready:expr, $engine:ident => $body:expr) => {
        match $ready {
            Ready::Glm5Alone(held) => {
                let $engine = held.engine();
                $body
            }
            Ready::Glm5Lead(held) => {
                let $engine = held.engine();
                $body
            }
            Ready::Qwen4Alone(held) => {
                let $engine = held.engine();
                $body
            }
            Ready::Qwen4Lead(held) => {
                let $engine = held.engine();
                $body
            }
        }
    };
}

impl Ready {
    /// Lets go of what it holds, closing a lead's link to the serving rank.
    fn finish(self) -> Result<(), rheon::Error> {
        match self {
            Self::Glm5Alone(single) => single.finish(Ok(())),
            Self::Glm5Lead(lead) => lead.finish(Ok(())),
            Self::Qwen4Alone(single) => single.finish(Ok(())),
            Self::Qwen4Lead(lead) => lead.finish(Ok(())),
        }
    }
}

/// The engine as the server runs it; finished when the server lets go of it, which `finished` is told.
struct Served {
    ready: Option<Ready>,
    ends: Vec<u32>,
    finished: mpsc::Sender<Result<(), String>>,
}

impl Served {
    fn new(mut ready: Ready, finished: mpsc::Sender<Result<(), String>>) -> Self {
        let ends = on_engine!(&mut ready, engine => TokenEngine::ends(engine).to_vec());
        Self {
            ready: Some(ready),
            ends,
            finished,
        }
    }

    fn ready(&mut self) -> &mut Ready {
        self.ready.as_mut().expect("an engine until it is dropped")
    }

    /// Finishes the engine, then reports `error` as its outcome.
    fn fail(mut self, error: String) {
        if let Some(ready) = self.ready.take() {
            let error = match ready.finish() {
                Ok(()) => error,
                Err(finishing) => format!("{error}; then finishing it: {finishing}"),
            };
            let _ = self.finished.send(Err(error));
        }
    }
}

impl TokenEngine for Served {
    fn read(&mut self, ids: &[u32], chooser: &Chooser, limit: &Limit) -> rheon::Result<Read> {
        on_engine!(self.ready(), engine => TokenEngine::read(engine, ids, chooser, limit))
    }

    fn decode(&mut self, chooser: &Chooser, limit: &Limit) -> rheon::Result<Pick> {
        on_engine!(self.ready(), engine => TokenEngine::decode(engine, chooser, limit))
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
        on_engine!(self.ready(), engine => TokenEngine::read_with(engine, ids, chooser, limit, how))
    }
}

impl Drop for Served {
    fn drop(&mut self) {
        if let Some(ready) = self.ready.take() {
            let finished = ready.finish().map_err(|error| error.to_string());
            let outcome = if thread::panicking() {
                Err("the engine panicked".to_owned())
            } else {
                finished
            };
            let _ = self.finished.send(outcome);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::same;

    #[test]
    fn end_tokens_are_compared_as_sets() {
        assert!(same(&[1, 2], &[2, 1]));
        assert!(same(&[1, 1, 2], &[2, 1]));
        assert!(!same(&[1, 2], &[1]));
        assert!(!same(&[1], &[]));
    }
}
