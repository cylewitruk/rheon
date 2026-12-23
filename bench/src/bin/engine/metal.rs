//! Metal benchmark arms and the positional modifiers shared by their TOML commands.

use std::{
    io::{stdin, stdout},
    time::Duration,
};

use bench_experts::{
    Flags, Grouping, IndexArm, RheonExperts, RheonFp, RheonIndex, RheonMix, RheonRead, RheonScan,
    copies::RheonCopies, latent::RheonLatent,
};
use clap::{Args, Subcommand, ValueEnum};
use rheon_backend_metal::{Awake, Backend, Form, PickForm, ReadForm};
use rheon_bench::{Error, Result, serve};

use super::Kernels;

/// The Metal commands at the top level of `engine`.
#[derive(Subcommand)]
pub enum Engine {
    /// Run experts on Metal.
    Metal(Memory),
    /// Include Metal timings.
    MetalTimes(Memory),
    /// Run a gated mix.
    Mix(Options),
    /// Scan an index.
    Scan(Options),
    /// Multiply small floating-point matrices.
    Fp {
        /// Matrix storage.
        #[arg(value_enum)]
        form: Storage,
        /// times, apart, awake, awake=MICROS, kept, grouped (default) or copied.
        #[arg(value_parser = product_option)]
        modifiers: Vec<ProductOption>,
    },
    /// Read rows by picks.
    Read {
        /// chosen, tree, headN, headsN or onceN (N defaults to 1).
        #[arg(value_parser = read_form)]
        form: Read,
        /// Execution modifiers.
        #[command(flatten)]
        options: Options,
    },
    /// Run a weighted index.
    Index {
        /// Pick strategy.
        #[arg(value_enum)]
        form: Pick,
        /// Execution modifiers.
        #[command(flatten)]
        options: Options,
    },
    /// Copy rows.
    Copies(Options),
    /// Run one step of latent attention.
    Latent {
        /// Shared parts implementation, also used by baseline runs.
        #[arg(value_parser = ["parts"])]
        arm: String,
        /// Execution modifiers.
        #[command(flatten)]
        options: Options,
    },
}

/// Allocation reuse for the expert engines.
#[derive(Args)]
pub struct Memory {
    /// Freed bytes to retain for reuse.
    bytes: Option<usize>,
}

/// Floating-point storage options.
#[derive(Clone, Copy, ValueEnum)]
pub enum Storage {
    /// Packed weights.
    Packed,
    /// MLX layout.
    Mlx,
}

/// Weighted index implementations.
#[derive(Clone, Copy, ValueEnum)]
pub enum Pick {
    /// Let the backend choose.
    Chosen,
    /// Count scores.
    Counting,
    /// Use a threshold.
    Threshold,
}

/// A forced attention layout or the backend's choice.
#[derive(Clone)]
pub struct Read(Option<ReadForm>);

/// Only an omitted suffix implies one split. A typo must not change the measured arm.
fn read_form(word: &str) -> Result<Read, String> {
    let splits = |suffix: &str| {
        if suffix.is_empty() {
            Ok(1)
        } else {
            suffix
                .parse::<usize>()
                .map_err(|_| format!("invalid split count in {word}"))
        }
    };
    let form = if word == "chosen" {
        None
    } else if word == "tree" {
        Some(ReadForm::Tree)
    } else if let Some(n) = word.strip_prefix("heads") {
        Some(ReadForm::Heads { splits: splits(n)? })
    } else if let Some(n) = word.strip_prefix("head") {
        Some(ReadForm::ByHead { splits: splits(n)? })
    } else if let Some(n) = word.strip_prefix("once") {
        Some(ReadForm::ScoresOnce { splits: splits(n)? })
    } else {
        return Err("expected chosen, tree, headN, headsN or onceN".into());
    };
    Ok(Read(form))
}

/// A modifier applied in argument order.
#[derive(Clone)]
pub enum Modifier {
    /// Record device times.
    Times,
    /// Time launches separately.
    Apart,
    /// Keep the GPU busy between calls.
    Awake(Duration),
    /// Reuse freed memory.
    Kept,
}

impl Modifier {
    /// Apply one positional modifier to the engine settings.
    fn apply(self, flags: &mut Flags) {
        match self {
            Self::Times => flags.timed = true,
            Self::Apart => flags.apart = true,
            Self::Awake(duration) => flags.awake = Some(duration),
            Self::Kept => flags.kept = true,
        }
    }
}

/// Parse a shared engine modifier, including an optional launch duration in microseconds.
fn modifier(word: &str) -> Result<Modifier, String> {
    match word {
        "times" => Ok(Modifier::Times),
        "apart" => Ok(Modifier::Apart),
        "awake" => Ok(Modifier::Awake(Awake::LAUNCH)),
        "kept" => Ok(Modifier::Kept),
        _ => {
            let us = word
                .strip_prefix("awake=")
                .ok_or_else(|| format!("unknown modifier {word}"))?;
            let us = us
                .parse()
                .map_err(|_| format!("invalid duration in {word}"))?;
            Ok(Modifier::Awake(Duration::from_micros(us)))
        }
    }
}

/// Options shared by engines for individual parts.
#[derive(Args)]
pub struct Options {
    /// times, apart, awake, awake=MICROS or kept.
    #[arg(value_parser = modifier)]
    modifiers: Vec<Modifier>,
}

impl Options {
    /// Collect the modifiers, keeping the last requested launch duration.
    fn flags(self) -> Flags {
        let mut flags = Flags::default();
        for modifier in self.modifiers {
            modifier.apply(&mut flags);
        }
        flags
    }
}

/// Matrix products also accept a grouping strategy among their modifiers.
#[derive(Clone)]
pub enum ProductOption {
    /// Select a grouping strategy.
    Group(Grouping),
    /// Apply a shared modifier.
    Common(Modifier),
}

/// Parse a matrix product option without changing the order of the common modifiers.
fn product_option(word: &str) -> Result<ProductOption, String> {
    match word {
        "grouped" => Ok(ProductOption::Group(Grouping::Grouped)),
        "copied" => Ok(ProductOption::Group(Grouping::Copied)),
        _ => modifier(word).map(ProductOption::Common),
    }
}

impl Engine {
    /// Start the selected Metal engine on the benchmark protocol.
    pub fn run(self) -> Result<()> {
        let (input, output) = (stdin().lock(), stdout().lock());
        match self {
            Self::Metal(ref memory) | Self::MetalTimes(ref memory) => {
                let backend = Backend::new().map_err(|e| Error::new(e.to_string()))?;
                if let Some(bytes) = memory.bytes {
                    backend.keep_freed(bytes);
                }
                let mut engine = RheonExperts::<_, Kernels>::new("rheon", "Metal", backend);
                if matches!(self, Self::MetalTimes(_)) {
                    engine = engine.timed();
                }
                serve(&mut engine, input, output)
            }
            Self::Mix(options) => serve(
                &mut RheonMix::new("rheon-mix", options.flags())?,
                input,
                output,
            ),
            Self::Scan(options) => serve(
                &mut RheonScan::new("rheon-scan", options.flags())?,
                input,
                output,
            ),
            Self::Copies(options) => serve(&mut RheonCopies::new(options.flags())?, input, output),
            Self::Latent { options, .. } => {
                serve(&mut RheonLatent::new(options.flags())?, input, output)
            }
            Self::Read { form, options } => serve(
                &mut RheonRead::new("rheon-read", form.0, options.flags())?,
                input,
                output,
            ),
            Self::Index { form, options } => {
                let arm = match form {
                    Pick::Chosen => IndexArm::Chosen,
                    Pick::Counting => IndexArm::Pick(PickForm::Counting),
                    Pick::Threshold => IndexArm::Pick(PickForm::Threshold),
                };
                serve(
                    &mut RheonIndex::new("rheon-index", arm, options.flags())?,
                    input,
                    output,
                )
            }
            Self::Fp { form, modifiers } => {
                let form = match form {
                    Storage::Packed => Form::Packed,
                    Storage::Mlx => Form::Mlx,
                };
                let mut flags = Flags::default();
                let mut grouping = Grouping::Grouped;
                for option in modifiers {
                    match option {
                        ProductOption::Group(Grouping::Copied) => grouping = Grouping::Copied,
                        ProductOption::Group(Grouping::Grouped) => {}
                        ProductOption::Common(modifier) => modifier.apply(&mut flags),
                    }
                }
                serve(
                    &mut RheonFp::new("rheon-fp", form, grouping, flags)?,
                    input,
                    output,
                )
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Engine, ReadForm, read_form};
    use crate::Engine as Command;
    use clap::Parser as _;
    use rheon_bench::Settings;
    use std::{fs, path::Path};

    /// Every checked-in command should parse without a device or external executable.
    #[test]
    fn configured_engines() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        for entry in fs::read_dir(root).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().is_none_or(|ext| ext != "toml") || path.ends_with("Cargo.toml") {
                continue;
            }
            let (settings, _) = Settings::read(&[path], &[]).unwrap();
            for engine in settings.engines.into_values() {
                if Path::new(&engine.command[0]).ends_with("engine") {
                    Command::try_parse_from(engine.command).unwrap();
                }
            }
        }
    }

    #[test]
    fn split_counts_and_launch_times() {
        assert_eq!(
            read_form("heads4").unwrap().0,
            Some(ReadForm::Heads { splits: 4 })
        );
        assert_eq!(
            read_form("head").unwrap().0,
            Some(ReadForm::ByHead { splits: 1 })
        );
        assert!(Command::try_parse_from(["engine", "read", "headtypo"]).is_err());
        assert!(Command::try_parse_from(["engine", "mix", "awake=bad"]).is_err());
        let Command::Metal(Engine::Mix(options)) =
            Command::try_parse_from(["engine", "mix", "awake", "awake=10", "kept"]).unwrap()
        else {
            panic!()
        };
        let flags = options.flags();
        assert!(flags.kept);
        assert_eq!(flags.awake_launch_us(), Some(10));
    }
}
