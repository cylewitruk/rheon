//! The program's arguments.

use std::{num::NonZeroUsize, path::PathBuf, time::Duration};

use crate::Failure;

/// A command and its arguments.
#[derive(Debug)]
pub enum Command {
    /// `run`: a prompt, a conversation or ids in; a reply out.
    Run(Run),
    /// `serve`: the model over `OpenAI`'s HTTP APIs.
    Serve(Serve),
    /// `migrate` (or `verify`, when `verify` is set): the model's experts to contiguous copies, or those copies read back.
    Migrate(Migrate),
    /// `relay`: a rank of a routed set that only forwards, reading no model.
    Relay(Relay),
}

/// What `relay` takes: its settings, of which it reads the link's; no model.
#[derive(Debug, Default)]
pub struct Relay {
    /// Its settings file and changes; its folder is none.
    pub model: Model,
}

/// What every command takes: the model, and its settings.
#[derive(Debug, Default)]
pub struct Model {
    /// The model's folder.
    pub dir: PathBuf,
    /// The family, if not detected.
    pub family: Option<String>,
    /// A folder of the routed experts, for a family that reads one.
    pub experts: Option<PathBuf>,
    /// The format the tensors are stored in, if not told by them.
    pub stored_as: Option<String>,
    /// A host's settings file.
    pub settings: Option<PathBuf>,
    /// Each `--set`, in order.
    pub changes: Vec<String>,
}

/// A rank's role.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Role {
    /// One rank alone.
    #[default]
    Alone,
    /// The rank that routes to a helper.
    Lead,
    /// A rank that serves experts to the lead.
    Helper,
}

impl Role {
    /// Its name, as `--role` takes it.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Alone => "alone",
            Self::Lead => "lead",
            Self::Helper => "helper",
        }
    }
}

/// Where a run's input comes from.
#[derive(Debug, Default)]
pub enum Input {
    /// The user's turn as text, from standard input.
    #[default]
    Stdin,
    /// The user's turn as text, from a file.
    Prompt(PathBuf),
    /// A whole conversation, as a JSON file.
    Conversation(PathBuf),
    /// Ids, as a `.tok` file.
    Tokens(PathBuf),
}

/// `run`'s arguments.
#[derive(Debug, Default)]
pub struct Run {
    /// The model.
    pub model: Model,
    /// The rank's role.
    pub role: Role,
    /// The folder of the text files, if not the model's.
    pub text: Option<PathBuf>,
    /// The input.
    pub input: Input,
    /// Whether a prompt is raw text, read through the tokenizer alone.
    pub raw: bool,
    /// Where the reply's content goes; else standard output.
    pub output: Option<PathBuf>,
    /// Where the reasoning goes.
    pub reasoning: Option<PathBuf>,
    /// Where the calls go, one JSON object a line; else standard error.
    pub calls: Option<PathBuf>,
    /// Where every id the engine chose goes.
    pub output_tokens: Option<PathBuf>,
    /// Where the report goes.
    pub report: Option<PathBuf>,
    /// The most ids a reply may have.
    pub max_tokens: Option<usize>,
    /// Whether to choose greedily.
    pub greedy: bool,
    /// The seed of a sampled run.
    pub seed: Option<u64>,
    /// Top-k, for a sampled run.
    pub top_k: Option<u32>,
    /// Whether the prompt's first id is read before the run is timed.
    pub warm: bool,
    /// How much the model thinks: `off`, or an effort its format takes.
    pub thinking: Option<String>,
    /// Explicit inference backend, or the platform default.
    pub backend: Chosen,
}

/// A backend selected on the command line.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Chosen {
    /// The platform default.
    #[default]
    Platform,
    /// NVIDIA inference on Linux.
    Cuda,
}

impl Command {
    /// The requested inference backend. Administrative commands use the default.
    pub const fn backend(&self) -> Chosen {
        match self {
            Self::Run(run) => run.backend,
            Self::Serve(serve) => serve.backend,
            Self::Migrate(_) | Self::Relay(_) => Chosen::Platform,
        }
    }
}

/// `serve`'s arguments: those of `rheon-serve`.
#[derive(Debug, Default)]
pub struct Serve {
    /// Explicit inference backend, or the platform default.
    pub backend: Chosen,
    /// The model.
    pub model: Model,
    /// The rank's role: alone or lead.
    pub role: Role,
    /// The folder of the text files, if not the model's.
    pub text: Option<PathBuf>,
    /// The served id; else the text folder's name.
    pub id: Option<String>,
    /// Other ids.
    pub aliases: Vec<String>,
    /// Where it listens.
    pub address: Option<String>,
    /// The context, in ids; else the model's.
    pub context: Option<usize>,
    /// The most requests that may wait.
    pub queue: Option<NonZeroUsize>,
    /// The largest body, in bytes.
    pub body_limit: Option<usize>,
    /// Chunks of a reply that may wait for its client.
    pub buffer: Option<NonZeroUsize>,
    /// The most time the engine may wait for room in one request's buffer.
    pub send_budget: Option<Duration>,
    /// Responses held for `previous_response_id`.
    pub held: Option<usize>,
    /// A file of the sealing key.
    pub sealing_key: Option<PathBuf>,
    /// Whether each read saves a point where the generation prefix starts.
    pub mark_prefix: bool,
    /// Where traces go.
    pub traces: Option<PathBuf>,
}

/// `migrate`'s and `verify`'s arguments.
#[derive(Debug, Default)]
pub struct Migrate {
    /// The model.
    pub model: Model,
    /// Where the migration goes, or is.
    pub to: PathBuf,
    /// Whether it reads a migration back instead.
    pub verify: bool,
}

/// The usage, for errors.
pub const USAGE: &str = "\
rheon run     --model DIR [--family NAME] [--role alone|lead|helper] [--backend cuda] [--experts DIR] [--stored-as affine|dense] [--text DIR]
              [--prompt FILE | --conversation FILE.json | --input-tokens FILE.tok] [--raw]
              [--output FILE] [--reasoning FILE] [--calls FILE] [--output-tokens FILE.tok] [--report FILE.json]
              [--max-tokens N] [--greedy] [--seed N] [--top-k N] [--warm] [--thinking LEVEL]
              [--settings HOST.toml] [--set path=value]...
rheon serve   --model DIR [--family NAME] [--role alone|lead] [--backend cuda] [--experts DIR] [--stored-as affine|dense] [--text DIR]
              [--id NAME] [--alias NAME]...
              [--address HOST:PORT] [--context IDS] [--queue N] [--body-limit BYTES] [--buffer CHUNKS] [--send-budget-ms MS]
              [--held N] [--sealing-key FILE] [--mark-prefix true|false] [--traces FILE] [--settings HOST.toml] [--set path=value]...
rheon migrate --model DIR --to DIR [--family NAME] [--experts DIR] [--stored-as affine|dense] [--settings HOST.toml]
              [--set path=value]...
rheon verify  --model DIR --to DIR [--family NAME] [--experts DIR] [--stored-as affine|dense] [--settings HOST.toml]
              [--set path=value]...
rheon relay   [--settings HOST.toml] [--set path=value]...   (a rank of a routed set that only forwards: JACCL_RS_ROUTED and jaccl-rs's
              environment, RHEON_ROUTED_GENERATION)";

/// What the arguments gave, before the command is put together.
#[derive(Default)]
struct Given {
    model: Model,
    model_dir: Option<PathBuf>,
    run: Run,
    serve: Serve,
    to: Option<PathBuf>,
    role: Option<Role>,
    text: Option<PathBuf>,
    inputs: Vec<Input>,
    /// Each option given, by name.
    names: Vec<String>,
}

/// The options every command takes.
const MODEL: &[&str] = &[
    "--model",
    "--family",
    "--experts",
    "--stored-as",
    "--settings",
    "--set",
];
/// `run`'s own.
const RUN: &[&str] = &[
    "--backend",
    "--role",
    "--text",
    "--prompt",
    "--conversation",
    "--input-tokens",
    "--raw",
    "--output",
    "--reasoning",
    "--calls",
    "--output-tokens",
    "--report",
    "--max-tokens",
    "--greedy",
    "--seed",
    "--top-k",
    "--warm",
    "--thinking",
];
/// `serve`'s own.
const SERVE: &[&str] = &[
    "--backend",
    "--role",
    "--text",
    "--id",
    "--alias",
    "--address",
    "--context",
    "--queue",
    "--body-limit",
    "--buffer",
    "--send-budget-ms",
    "--held",
    "--sealing-key",
    "--mark-prefix",
    "--traces",
];
/// `migrate`'s and `verify`'s own.
const MIGRATE: &[&str] = &["--to"];
const RELAY: &[&str] = &["--settings", "--set"];

impl Given {
    /// Takes option `name`'s `value`.
    fn take(&mut self, name: &str, value: String) -> Result<(), Failure> {
        let path = || PathBuf::from(&value);
        let (run, serve) = (&mut self.run, &mut self.serve);
        match name {
            "--backend" => {
                let backend = match value.as_str() {
                    "cuda" => Chosen::Cuda,
                    other => return Err(format!("unknown backend {other:?}, expected cuda").into()),
                };
                run.backend = backend;
                serve.backend = backend;
            }
            "--model" => self.model_dir = Some(path()),
            "--family" => self.model.family = Some(value),
            "--experts" => self.model.experts = Some(path()),
            "--stored-as" => self.model.stored_as = Some(value),
            "--settings" => self.model.settings = Some(path()),
            "--set" => self.model.changes.push(value),
            "--role" => {
                self.role = Some(match value.as_str() {
                    "alone" => Role::Alone,
                    "lead" => Role::Lead,
                    "helper" => Role::Helper,
                    other => return Err(format!("a role {other:?}: alone, lead or helper").into()),
                });
            }
            "--text" => self.text = Some(path()),
            "--prompt" if value == "-" => self.inputs.push(Input::Stdin),
            "--prompt" => self.inputs.push(Input::Prompt(path())),
            "--conversation" => self.inputs.push(Input::Conversation(path())),
            "--input-tokens" => self.inputs.push(Input::Tokens(path())),
            "--output" => run.output = Some(path()),
            "--reasoning" => run.reasoning = Some(path()),
            "--calls" => run.calls = Some(path()),
            "--output-tokens" => run.output_tokens = Some(path()),
            "--report" => run.report = Some(path()),
            "--max-tokens" => run.max_tokens = Some(value.parse()?),
            "--seed" => run.seed = Some(value.parse()?),
            "--top-k" => run.top_k = Some(value.parse()?),
            "--thinking" => run.thinking = Some(value),
            "--id" => serve.id = Some(value),
            "--alias" => serve.aliases.push(value),
            "--address" => serve.address = Some(value),
            "--context" => serve.context = Some(value.parse()?),
            "--queue" => serve.queue = Some(value.parse()?),
            "--body-limit" => serve.body_limit = Some(value.parse()?),
            "--buffer" => serve.buffer = Some(value.parse()?),
            "--send-budget-ms" => serve.send_budget = Some(Duration::from_millis(value.parse()?)),
            "--held" => serve.held = Some(value.parse()?),
            "--sealing-key" => serve.sealing_key = Some(path()),
            "--mark-prefix" => serve.mark_prefix = value.parse()?,
            "--traces" => serve.traces = Some(path()),
            "--to" => self.to = Some(path()),
            _ => return Err(format!("an argument {name}\n{USAGE}").into()),
        }
        Ok(())
    }
}

/// Reads `args`, the program's name left out.
pub fn read(args: impl IntoIterator<Item = String>) -> Result<Command, Failure> {
    let mut args = args.into_iter();
    let command = args
        .next()
        .ok_or("a command: run, serve, migrate, verify or relay")?;
    let mut given = Given::default();
    while let Some(name) = args.next() {
        given.names.push(name.clone());
        match name.as_str() {
            "--raw" => given.run.raw = true,
            "--greedy" => given.run.greedy = true,
            "--warm" => given.run.warm = true,
            _ => {
                let value = args
                    .next()
                    .ok_or_else(|| format!("{name} without a value"))?;
                given.take(&name, value)?;
            }
        }
    }
    let Given {
        mut model,
        model_dir,
        mut run,
        serve,
        to,
        role,
        text,
        mut inputs,
        names,
    } = given;
    let own = match command.as_str() {
        "run" => RUN,
        "serve" => SERVE,
        "migrate" | "verify" => MIGRATE,
        "relay" => {
            if let Some(name) = names.iter().find(|name| !RELAY.contains(&name.as_str())) {
                return Err(format!("{name} isn't an option of `relay`\n{USAGE}").into());
            }
            return Ok(Command::Relay(Relay { model }));
        }
        other => return Err(format!("a command {other:?}\n{USAGE}").into()),
    };
    if let Some(name) = names
        .iter()
        .find(|name| !MODEL.contains(&name.as_str()) && !own.contains(&name.as_str()))
    {
        return Err(format!("{name} isn't an option of `{command}`\n{USAGE}").into());
    }
    model.dir = model_dir.ok_or("--model")?;
    let role = role.unwrap_or_default();
    match command.as_str() {
        "run" => {
            if inputs.len() > 1 {
                return Err(
                    "--prompt, --conversation and --input-tokens exclude each other".into(),
                );
            }
            run.input = inputs.pop().unwrap_or_default();
            if run.raw && !matches!(run.input, Input::Stdin | Input::Prompt(_)) {
                return Err(
                    "--raw reads a prompt: not with --conversation or --input-tokens".into(),
                );
            }
            Ok(Command::Run(Run {
                model,
                role,
                text,
                ..run
            }))
        }
        "serve" => {
            if role == Role::Helper {
                return Err(
                    "serve's role is alone or lead; a helper runs `rheon run --role helper`".into(),
                );
            }
            Ok(Command::Serve(Serve {
                model,
                role,
                text,
                ..serve
            }))
        }
        "migrate" | "verify" => Ok(Command::Migrate(Migrate {
            model,
            to: to.ok_or("--to")?,
            verify: command == "verify",
        })),
        other => Err(format!("a command {other:?}\n{USAGE}").into()),
    }
}

#[cfg(test)]
mod tests {
    use super::{Chosen, read};

    /// Only inference selects an accelerator. The helper runs without an HTTP server.
    #[test]
    fn explicit_backend() {
        let parse = |args: &[&str]| read(args.iter().copied().map(String::from));
        for verb in ["run", "serve"] {
            assert_eq!(
                parse(&[verb, "--model", "."]).unwrap().backend(),
                Chosen::Platform
            );
            assert!(parse(&[verb, "--model", ".", "--backend", "other"]).is_err());
            for role in ["lead", "alone", "helper"] {
                let command = parse(&[verb, "--model", ".", "--backend", "cuda", "--role", role]);
                if verb == "serve" && role == "helper" {
                    assert!(command.is_err());
                } else {
                    assert_eq!(command.unwrap().backend(), Chosen::Cuda);
                }
            }
        }

        assert!(parse(&["relay", "--backend", "cuda"]).is_err());
        for verb in ["migrate", "verify"] {
            assert!(parse(&[verb, "--model", ".", "--backend", "cuda", "--to", "new"]).is_err());
        }
    }
}
