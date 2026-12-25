//! Command-line options for the rheon program.

use std::{
    num::{NonZeroUsize, ParseIntError},
    path::{Path, PathBuf},
    time::Duration,
};

use clap::{ArgAction, Args, Parser, ValueEnum};
use rheon::settings::{Layers, Settings};

use crate::{CommandError, Failure};

/// Run and serve language models, or prepare their experts.
#[derive(Debug, Parser)]
#[command(name = "rheon", version, propagate_version = true)]
pub enum Command {
    /// Generate a reply from a prompt, a conversation or token ids.
    Run(Run),
    /// Serve a model over the `OpenAI` HTTP APIs.
    Serve(Serve),
    /// Write contiguous copies of a model's experts.
    Migrate(Migrate),
    /// Read back and check a migration.
    Verify(Migrate),
    /// Forward traffic in a routed set without loading a model.
    #[command(
        after_help = "Requires JACCL_RS_ROUTED, the jaccl-rs environment and RHEON_ROUTED_GENERATION."
    )]
    Relay(Overrides),
}

/// Settings applied after the model's preset, or alone on a relay.
#[derive(Args, Debug, Default)]
pub struct Overrides {
    /// Read settings from this file.
    #[arg(long, value_name = "FILE")]
    settings: Option<PathBuf>,
    /// Override one setting. Later values win.
    #[arg(long = "set", value_name = "PATH=VALUE")]
    changes: Vec<String>,
}

impl Overrides {
    /// Apply the file and then each override in command-line order.
    pub fn apply(&self, mut layers: Layers) -> Result<Settings, Failure> {
        if let Some(file) = &self.settings {
            layers = layers.file(file);
        }
        for change in &self.changes {
            layers = layers.change(change)?;
        }
        Ok(layers.settings()?)
    }
}

/// A checkpoint and any overrides to its detected configuration.
#[derive(Args, Debug, Default)]
pub struct Model {
    /// The model's folder.
    #[arg(long = "model", value_name = "DIR")]
    pub dir: PathBuf,
    /// Name the family instead of detecting it.
    #[arg(long, value_name = "NAME")]
    pub family: Option<String>,
    /// Load routed experts from a separate folder.
    #[arg(long, value_name = "DIR")]
    pub experts: Option<PathBuf>,
    /// Name the tensor format instead of detecting it.
    #[arg(long, value_name = "FORMAT")]
    pub stored_as: Option<String>,
    /// Host settings and ordered changes.
    #[command(flatten)]
    pub overrides: Overrides,
}

/// A rank's role.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ValueEnum)]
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
#[derive(Debug)]
pub enum Input<'a> {
    /// The user's turn as text, from standard input.
    Stdin,
    /// The user's turn as text, from a file.
    Prompt(&'a Path),
    /// A whole conversation, as a JSON file.
    Conversation(&'a Path),
    /// Ids, as a `.tok` file.
    Tokens(&'a Path),
}

/// `run`'s arguments.
#[derive(Debug, Default, Args)]
pub struct Run {
    /// The model.
    #[command(flatten)]
    pub model: Model,
    /// Choose the rank's role.
    #[arg(long, value_enum, default_value = "alone")]
    pub role: Role,
    /// Load tokenizer and text files from a separate folder.
    #[arg(long, value_name = "DIR")]
    pub text: Option<PathBuf>,
    /// Read a prompt from a file or '-' for standard input (the default).
    #[arg(long, group = "source", value_name = "FILE")]
    pub prompt: Option<PathBuf>,
    /// Read a conversation from a JSON file.
    #[arg(long, group = "source", value_name = "FILE")]
    pub conversation: Option<PathBuf>,
    /// Read token ids from a .tok file.
    #[arg(long, group = "source", value_name = "FILE")]
    pub input_tokens: Option<PathBuf>,
    /// Tokenize the prompt without applying a chat template.
    #[arg(long, conflicts_with_all = ["conversation", "input_tokens"])]
    pub raw: bool,
    /// Write the reply to a file instead of standard output.
    #[arg(long, value_name = "FILE")]
    pub output: Option<PathBuf>,
    /// Write reasoning to a file.
    #[arg(long, value_name = "FILE")]
    pub reasoning: Option<PathBuf>,
    /// Write tool calls as JSON lines instead of using standard error.
    #[arg(long, value_name = "FILE")]
    pub calls: Option<PathBuf>,
    /// Save every generated token id.
    #[arg(long, value_name = "FILE")]
    pub output_tokens: Option<PathBuf>,
    /// Save a JSON report.
    #[arg(long, value_name = "FILE")]
    pub report: Option<PathBuf>,
    /// The most ids a reply may have.
    #[arg(long)]
    pub max_tokens: Option<usize>,
    /// Choose tokens greedily.
    #[arg(long)]
    pub greedy: bool,
    /// The seed of a sampled run.
    #[arg(long)]
    pub seed: Option<u64>,
    /// Top-k, for a sampled run.
    #[arg(long)]
    pub top_k: Option<u32>,
    /// Read the first prompt token before timing starts.
    #[arg(long)]
    pub warm: bool,
    /// Set reasoning effort to off or a level supported by the model.
    #[arg(long)]
    pub thinking: Option<String>,
    /// Override the platform backend.
    #[arg(long, value_enum)]
    pub backend: Option<Chosen>,
    /// Vulkan GPU index, counting integrated and discrete GPUs from zero.
    #[arg(long, value_name = "INDEX")]
    pub vulkan_device: Option<usize>,
}

impl Run {
    /// Resolve the mutually exclusive input options, including the stdin shorthand.
    pub fn input(&self) -> Input<'_> {
        if let Some(file) = &self.conversation {
            Input::Conversation(file)
        } else if let Some(file) = &self.input_tokens {
            Input::Tokens(file)
        } else if let Some(file) = &self.prompt
            && file != Path::new("-")
        {
            Input::Prompt(file)
        } else {
            Input::Stdin
        }
    }
}

/// A backend selected on the command line.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum Chosen {
    /// NVIDIA inference on Linux.
    Cuda,
    /// Linux standalone inference or a routed expert helper.
    Vulkan,
}

impl Command {
    /// An explicit hardware ordinal, including when the user chose zero.
    pub const fn vulkan_device(&self) -> Option<usize> {
        match self {
            Self::Run(run) => run.vulkan_device,
            Self::Serve(serve) => serve.vulkan_device,
            Self::Migrate(_) | Self::Verify(_) | Self::Relay(_) => None,
        }
    }

    /// Reject incompatible selections before detecting the model or opening a device.
    pub fn check_backend(&self) -> Result<(), CommandError> {
        if self.backend() == Some(Chosen::Vulkan) {
            match self {
                Self::Run(run) if run.role == Role::Lead => return Err(CommandError::VulkanRole),
                Self::Serve(serve) if serve.role != Role::Alone => {
                    return Err(CommandError::VulkanRole);
                }
                _ => {}
            }
        } else if self.vulkan_device().is_some() {
            return Err(CommandError::VulkanDevice);
        }
        Ok(())
    }

    /// The requested inference backend. Administrative commands use the default.
    pub const fn backend(&self) -> Option<Chosen> {
        match self {
            Self::Run(run) => run.backend,
            Self::Serve(serve) => serve.backend,
            Self::Migrate(_) | Self::Verify(_) | Self::Relay(_) => None,
        }
    }
}

/// Only routing and standalone ranks run the HTTP server.
fn serving_role(value: &str) -> Result<Role, String> {
    match Role::from_str(value, false)? {
        Role::Helper => Err("a helper runs `rheon run --role helper`".into()),
        role => Ok(role),
    }
}

/// Parse the server's send budget in milliseconds.
fn milliseconds(value: &str) -> Result<Duration, ParseIntError> {
    value.parse().map(Duration::from_millis)
}

/// `serve`'s arguments: those of `rheon-serve`.
#[derive(Debug, Default, Args)]
pub struct Serve {
    /// Override the platform backend.
    #[arg(long, value_enum)]
    pub backend: Option<Chosen>,
    /// Vulkan GPU index, counting integrated and discrete GPUs from zero.
    #[arg(long, value_name = "INDEX")]
    pub vulkan_device: Option<usize>,
    /// The model.
    #[command(flatten)]
    pub model: Model,
    /// Serve alone or as lead. Start a helper with `rheon run --role helper`.
    #[arg(long, value_parser = serving_role, value_name = "alone|lead", default_value = "alone")]
    pub role: Role,
    /// Load tokenizer and text files from a separate folder.
    #[arg(long, value_name = "DIR")]
    pub text: Option<PathBuf>,
    /// The served id; else the text folder's name.
    #[arg(long)]
    pub id: Option<String>,
    /// Other ids.
    #[arg(long = "alias", value_name = "NAME")]
    pub aliases: Vec<String>,
    /// Listen on HOST:PORT (default 127.0.0.1:8000).
    #[arg(long)]
    pub address: Option<String>,
    /// The context, in ids; else the model's.
    #[arg(long)]
    pub context: Option<usize>,
    /// The most requests that may wait.
    #[arg(long)]
    pub queue: Option<NonZeroUsize>,
    /// The largest body, in bytes.
    #[arg(long)]
    pub body_limit: Option<usize>,
    /// Chunks of a reply that may wait for its client.
    #[arg(long)]
    pub buffer: Option<NonZeroUsize>,
    /// Maximum wait for space in a request's buffer, in milliseconds.
    #[arg(long = "send-budget-ms", value_parser = milliseconds, value_name = "MS")]
    pub send_budget: Option<Duration>,
    /// Responses held for `previous_response_id`.
    #[arg(long)]
    pub held: Option<usize>,
    /// A file of the sealing key.
    #[arg(long, value_name = "FILE")]
    pub sealing_key: Option<PathBuf>,
    /// Save a point where the generation prefix starts.
    #[arg(long, action = ArgAction::Set, default_value_t = false)]
    pub mark_prefix: bool,
    /// Where traces go.
    #[arg(long, value_name = "FILE")]
    pub traces: Option<PathBuf>,
}

/// `migrate`'s and `verify`'s arguments.
#[derive(Debug, Default, Args)]
pub struct Migrate {
    /// The model.
    #[command(flatten)]
    pub model: Model,
    /// Directory to write or verify.
    #[arg(long, value_name = "DIR")]
    pub to: PathBuf,
}

#[cfg(test)]
mod tests {
    use std::iter;

    use clap::{CommandFactory as _, Parser as _, error::ErrorKind};

    use super::{Chosen, Command, Input};

    /// Parse a command line without starting a backend.
    fn parse(args: &[&str]) -> Result<Command, clap::Error> {
        Command::try_parse_from(iter::once("rheon").chain(args.iter().copied()))
    }

    #[test]
    fn invalid_inputs_are_usage_errors() {
        for inputs in [
            ["--prompt", "a", "--conversation", "b"].as_slice(),
            &["--input-tokens", "a", "--raw"],
            &["--raw", "--conversation", "a"],
        ] {
            let error = Command::try_parse_from(
                ["rheon", "run", "--model", "."]
                    .into_iter()
                    .chain(inputs.iter().copied()),
            )
            .unwrap_err();
            assert_eq!(error.kind(), ErrorKind::ArgumentConflict);
        }
        assert_eq!(
            parse(&["verify", "--model", "."]).unwrap_err().kind(),
            ErrorKind::MissingRequiredArgument
        );
        assert_eq!(
            parse(&["relay", "--model", "."]).unwrap_err().kind(),
            ErrorKind::UnknownArgument
        );
    }

    #[test]
    fn grammar_and_help() {
        Command::command().debug_assert();
        for verb in ["run", "serve", "migrate", "verify", "relay"] {
            assert_eq!(
                parse(&[verb, "--help"]).unwrap_err().kind(),
                ErrorKind::DisplayHelp
            );
        }
    }

    #[test]
    fn overrides_and_stdin() {
        let Command::Run(run) = parse(&[
            "run", "--model", "m", "--prompt", "-", "--set", "a=1", "--set", "a=2",
        ])
        .unwrap() else {
            panic!()
        };
        std::assert_matches!(run.input(), Input::Stdin);
        assert_eq!(run.model.overrides.changes, ["a=1", "a=2"]);
        let help = parse(&["relay", "--help"]).unwrap_err().to_string();
        assert!(help.contains("JACCL_RS_ROUTED") && help.contains("RHEON_ROUTED_GENERATION"));
        assert!(parse(&["run", "--model", "m", "--prompt", "a", "--prompt", "b"]).is_err());
    }

    #[test]
    fn server_options() {
        let Command::Serve(serve) = parse(&[
            "serve",
            "--model",
            "m",
            "--alias",
            "a",
            "--alias",
            "b",
            "--mark-prefix",
            "true",
            "--send-budget-ms",
            "50",
        ])
        .unwrap() else {
            panic!()
        };
        assert_eq!(serve.aliases, ["a", "b"]);
        assert!(serve.mark_prefix);
        assert_eq!(serve.send_budget.unwrap().as_millis(), 50);
        assert!(parse(&["serve", "--model", "m", "--queue", "0"]).is_err());
    }

    /// Only inference selects an accelerator. The helper runs without an HTTP server.
    #[test]
    fn explicit_backend() {
        for verb in ["run", "serve"] {
            assert_eq!(parse(&[verb, "--model", "."]).unwrap().backend(), None);
            assert!(parse(&[verb, "--model", ".", "--backend", "other"]).is_err());
            for role in ["lead", "alone", "helper"] {
                let command = parse(&[verb, "--model", ".", "--backend", "cuda", "--role", role]);
                if verb == "serve" && role == "helper" {
                    assert!(command.is_err());
                } else {
                    assert_eq!(command.unwrap().backend(), Some(Chosen::Cuda));
                }
            }
        }

        let helper = parse(&[
            "run",
            "--model",
            ".",
            "--role",
            "helper",
            "--backend",
            "vulkan",
        ]);
        assert_eq!(helper.unwrap().backend(), Some(Chosen::Vulkan));
        let mut args = vec![
            "run",
            "--model",
            ".",
            "--role",
            "helper",
            "--backend",
            "vulkan",
            "--vulkan-device",
        ];
        for bad in ["-1", "abc", "18446744073709551616"] {
            args.push(bad);
            assert!(parse(&args).is_err());
            args.pop();
        }
        args.push("1");
        let Command::Run(run) = parse(&args).unwrap() else {
            panic!()
        };
        assert_eq!(run.vulkan_device, Some(1));
        for verb in ["migrate", "verify"] {
            assert!(parse(&[verb, "--model", ".", "--vulkan-device", "0"]).is_err());
        }
        assert!(parse(&["relay", "--vulkan-device", "0"]).is_err());

        for verb in ["run", "serve"] {
            let command = parse(&[
                verb,
                "--model",
                ".",
                "--backend",
                "vulkan",
                "--vulkan-device",
                "1",
            ])
            .unwrap();
            assert_eq!(command.vulkan_device(), Some(1));
            command.check_backend().unwrap();
        }

        for backend in ["cuda", "vulkan"] {
            assert!(parse(&["relay", "--backend", backend]).is_err());
            for verb in ["migrate", "verify"] {
                assert!(
                    parse(&[verb, "--model", ".", "--backend", backend, "--to", "new"]).is_err()
                );
            }
        }
    }
}
