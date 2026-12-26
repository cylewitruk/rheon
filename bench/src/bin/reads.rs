//! Replays a recording of GLM-5's store on a store built as the engine builds it, from the same folder and settings:
//!
//! `reads --model DIR --recording FILE [--settings HOST.toml] [--set path=value]... [--check true | --react true] [--save FILE]`
//!
//! or asks it for random experts instead:
//!
//! `reads --model DIR --random SEED [--warm REQUESTS] [--timed REQUESTS] [--settings HOST.toml] [--set path=value]...`
//!
//! Prints one JSON object: the recording's own numbers, the replay's, where the replay went otherwise, and the bytes it read from
//! each copy, how long the store's calls took their callers, apart from the loads, and how late its requests came, and `awake_failed` if the GPU was kept awake and a launch failed, which fails it;
//! `--save FILE` writes the replay's own recording. Each recording's time per token is among its numbers, if it marks tokens. With
//! `--react true` its clock reacts to its waits, and `predicted` is the time per token of the recording's marks on that clock, with
//! whether the prediction is complete. With `--check true`, the pass isn't timed: every load is checked against the checkpoint read another way, and a
//! mismatch, or a set of checked loads other than those that succeeded, fails it. On macOS, where the engine runs.
//!
//! `--lay packed` packs slots as large as their records into the same bytes, where neighbours leave for one that fits nowhere, and
//! `--lay least` those worth least; `--lay classes` has slots of a few sizes, as `--classes FILE` says, `[[pages, slots]…]`; `equal`, the
//! default, is the engine's. `store.layout` isn't read here. `--mix` reads records as if they were of other sizes:
//! `rare`, the half of each layer's needed experts that the recording uses least at 56%; `constant`, all as short as the shortest; and as
//! many of 2, 3, 4, 6 and 8 bits in each layer, by chance (`random`, by `--mix-seed`), or the widest for the experts used most (`hot-wide`)
//! or least (`hot-narrow`) by `--uses FILE`, `[[layer, expert, uses]…]`; `any`, 432 to 1,296 pages by chance. Their reads and room are real,
//! their bytes no expert. `--list FILE` writes the records' pages, `[[layer, expert, pages]…]`, for `arena`, and replays nothing.

use std::path::PathBuf;
#[cfg(not(target_os = "macos"))]
use std::process;

use clap::{ArgAction, ArgGroup, CommandFactory as _, Parser, ValueEnum, error::ErrorKind};

/// Where the store's slots lie.
#[derive(Clone, Copy, Debug, ValueEnum)]
enum Lay {
    /// Each as large as the largest record.
    Equal,
    /// Packed; neighbours worth least leave.
    Packed,
    /// Packed; those worth least leave, wherever they are.
    Least,
    /// Of a few sizes.
    Classes,
}

/// Which sizes records are read at.
#[derive(Clone, Copy, Debug, ValueEnum)]
enum Sizes {
    /// The seldom used half shorter.
    Rare,
    /// All as short as the shortest.
    Constant,
    /// 2 to 8 bits by chance.
    Random,
    /// 2 to 8 bits, the widest for the experts used most.
    HotWide,
    /// 2 to 8 bits, the narrowest for the experts used most.
    HotNarrow,
    /// Any size by chance.
    Any,
}

/// Replay a store recording or issue random requests on Metal.
#[derive(Parser)]
#[command(name = env!("CARGO_BIN_NAME"), version, group(ArgGroup::new("source").required(true).args(["recording", "random"])))]
struct Args {
    /// Checkpoint directory.
    #[arg(long, value_name = "DIR")]
    model: PathBuf,
    /// Replay requests from a recording.
    #[arg(long, value_name = "FILE")]
    recording: Option<PathBuf>,
    /// Read host settings from a file.
    #[arg(long, value_name = "FILE")]
    settings: Option<PathBuf>,
    /// Override one setting. Later values win.
    #[arg(long = "set", value_name = "PATH=VALUE")]
    changes: Vec<String>,
    /// Check replayed loads instead of timing them.
    #[arg(long, action = ArgAction::Set, default_value_t = false)]
    check: bool,
    /// Let the replay clock react to waits.
    #[arg(long, action = ArgAction::Set, default_value_t = false)]
    react: bool,
    /// Where the store's slots lie.
    #[arg(long, value_enum, default_value = "equal")]
    lay: Lay,
    /// The pages and number of the slots of each size.
    #[arg(long, value_name = "FILE")]
    classes: Option<PathBuf>,
    /// Write the pages of each expert's record, and replay nothing.
    #[arg(long, value_name = "FILE")]
    list: Option<PathBuf>,
    /// Read records as if they were of other sizes.
    #[arg(long, value_enum, conflicts_with = "random")]
    mix: Option<Sizes>,
    /// Which experts get which width by chance.
    #[arg(long, default_value_t = 1)]
    mix_seed: u64,
    /// How often each expert was used.
    #[arg(long, value_name = "FILE")]
    uses: Option<PathBuf>,
    /// Save a new recording of the replay.
    #[arg(long, conflicts_with = "random", value_name = "FILE")]
    save: Option<PathBuf>,
    /// Generate random requests from this seed.
    #[arg(long, value_name = "SEED")]
    random: Option<u64>,
    /// Untimed random requests.
    #[arg(long, default_value_t = 500)]
    warm: usize,
    /// Timed random requests.
    #[arg(long, default_value_t = 2000)]
    timed: usize,
}

impl Args {
    /// Explicit false values leave the corresponding mode disabled.
    fn validate(&self) -> Result<(), clap::Error> {
        if self.random.is_some() && (self.check || self.react) {
            return Err(Self::command().error(
                ErrorKind::ArgumentConflict,
                "--random cannot check or react to a replay",
            ));
        }
        if self.check && self.react {
            return Err(Self::command().error(
                ErrorKind::ArgumentConflict,
                "--check isn't timed: no --react",
            ));
        }
        if matches!(self.mix, Some(Sizes::HotWide | Sizes::HotNarrow)) && self.uses.is_none() {
            return Err(Self::command().error(
                ErrorKind::MissingRequiredArgument,
                "--mix by use needs --uses",
            ));
        }
        if matches!(self.lay, Lay::Classes) != self.classes.is_some() {
            return Err(Self::command().error(
                ErrorKind::MissingRequiredArgument,
                "--lay classes and --classes need each other",
            ));
        }
        Ok(())
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    args.validate().unwrap_or_else(|error| error.exit());

    #[cfg(target_os = "macos")]
    return macos::run(&args);
    #[cfg(not(target_os = "macos"))]
    {
        eprintln!("the engine whose store this replays runs on macOS");
        process::exit(2);
    }
}

#[cfg(target_os = "macos")]
mod macos {
    use std::{
        collections::BTreeMap,
        error::Error,
        fs::File,
        io::{BufReader, BufWriter},
        path::PathBuf,
        sync::{Arc, mpsc},
        thread,
        time::Duration,
    };

    use super::{Args, Lay, Sizes};
    use bench_experts::{
        end_awake,
        reads::{self, Mix, Pace, Resized, Timed},
    };
    use rheon::{
        ExpertKey, Experts,
        builder::{Opens as _, Purpose},
        builder::{
            sections::{CacheSettings, LoadSettings, SourceSettings, StaySettings},
            store::{
                Arena, Cache, Disks, EqualSlots, ExpertFiles, Faded, MakeLayout, MakeReader,
                SizedSlots,
            },
        },
        experts_ssd as ssd,
        experts_store::{
            self as experts, Clearing, Reader, Recording, SlotSize, SourceReader,
            recording::{self, Line},
        },
        family::{Form, Model as _, Tensors},
        metal::{Awake, Backend},
        quant_mlx::Affine,
        records::COPY_BLOCK,
        safetensors::{Checkpoint, Mmap},
        settings::{Layers, Sections as _},
    };
    use rheon_arch_glm5::family::{self as glm5, Glm5};
    use rheon_bench::stats::Draws;
    use rheon_tuning::{metal::Tuning, presets};
    use serde_json::{Value, json};

    /// The replay could not complete.
    #[derive(Debug, thiserror::Error)]
    enum ReplayError {
        /// Missing input recording.
        #[error("--recording, or --random")]
        Recording,
        /// Nothing says which experts are used most.
        #[error("--uses, for the mixes by use")]
        Uses,
        /// Nothing says how many slots there are of each size.
        #[error("--classes, for slots of a few sizes")]
        Classes,
        /// The checker thread unwound.
        #[error("the checker panicked")]
        Check,
        /// Pending loads prevent reporting a measurement.
        #[error("loads were still under way after the replay, so its numbers are not counted")]
        Unsettled,
    }

    /// The share of a seldom used record that is read: 2 bits of 4, with half a bit of scales.
    const RARE: f64 = 0.556;

    /// The store, as the engine makes it but for where its slots lie, `P`, and its records' sizes.
    type Kept<P> =
        experts::OnDemand<Backend, Resized<ssd::Disks<glm5::Experts<Affine>>>, experts::Faded, P>;
    /// The experts of the model, in that store.
    type Stored<P> = glm5::Stored<Backend, Affine, Kept<P>>;

    /// What a recording says, if there is one, and how records are resized, if they are.
    type Recorded = (Option<Vec<Line>>, Option<Mix>);

    /// Opens the experts' disks, and resizes their records.
    struct Resize(Option<Mix>);

    impl<X: Experts, T> MakeReader<X, T> for Resize {
        type Settings = SourceSettings;
        type Reader = Resized<ssd::Disks<X>>;

        fn open(
            self,
            files: ExpertFiles<'_, X, T>,
            settings: &SourceSettings,
        ) -> rheon::Result<Self::Reader> {
            let keys: Vec<ExpertKey> = files.catalog.keys().collect();
            let disks = Disks.open(files, settings)?;
            Resized::new(disks, &keys, self.0.as_ref())
        }
    }

    /// Lets go of the store's checker when dropped.
    struct Stopping<'a, P: experts::Room<Backend>>(&'a Kept<P>);

    impl<P: experts::Room<Backend>> Drop for Stopping<'_, P> {
        fn drop(&mut self) {
            self.0.stop_checking();
        }
    }

    /// How long a request that fails for want of room is retried, as the engine's caller does.
    const PATIENCE: Duration = Duration::from_secs(5);
    /// The same in the checking pass, which keeps loads until they are checked and so finds less room: it is judged by what it
    /// checks, not by what it waits, and a request that waits for room there is soon given up.
    const CHECKING_PATIENCE: Duration = Duration::from_millis(50);
    /// How long the store has, after the replay, for its loads under way to end.
    const SETTLING: Duration = Duration::from_secs(30);

    /// Prepare the store only after checking all arguments.
    pub fn run(args: &Args) -> Result<(), Box<dyn Error>> {
        let mut layers = Layers::new()
            .toml(glm5::REFERENCE)
            .toml(presets::GLM5_FLASH_ON_METAL);
        if let Some(file) = &args.settings {
            layers = layers.file(file);
        }
        for change in &args.changes {
            layers = layers.change(change)?;
        }
        let mut settings = layers.settings()?;
        let options = <Glm5>::options(&mut settings)?;
        let mut store: CacheSettings = CacheSettings::read(&mut settings)?;
        // The replay's own recording stays in memory: the input's file is never its output. It asks for what it loads.
        store.store.record = None;
        store.loading.load = LoadSettings::default();
        store.stay = StaySettings::default();
        let gpu = settings.section::<Tuning>()?.driver();
        // SAFETY: nothing changes the model's files while this runs.
        let checkpoint = unsafe { Checkpoint::map(&args.model) }?;
        let tensors = Tensors::new(&args.model, checkpoint).stored_as::<Affine>();
        let (backend, awake) = gpu.open(Purpose::Experts)?;

        let read = |path: &PathBuf| -> Result<Vec<Line>, Box<dyn Error>> {
            Ok(recording::read(BufReader::new(File::open(path)?))?)
        };
        let live = args.recording.as_ref().map(read).transpose()?;
        let used = args.uses.as_ref().map(|path| -> Result<_, Box<dyn Error>> {
            let counted: Vec<(u16, u16, usize)> =
                serde_json::from_reader(BufReader::new(File::open(path)?))?;
            let uses = counted
                .into_iter()
                .map(|(layer, expert, count)| (ExpertKey { layer, expert }, count));
            Ok(uses.collect::<BTreeMap<_, _>>())
        });
        let used = used.transpose()?;
        let mix = match args.mix {
            None => None,
            Some(Sizes::Rare) => {
                let uses = reads::uses(live.as_ref().ok_or(ReplayError::Recording)?);
                Some(Mix::Rare(reads::least_used(&uses), RARE))
            }
            Some(Sizes::Constant) => Some(Mix::Constant),
            Some(Sizes::Random) => Some(Mix::Random(args.mix_seed)),
            Some(Sizes::Any) => Some(Mix::Any(args.mix_seed)),
            Some(Sizes::HotWide) => Some(Mix::HotWide(used.ok_or(ReplayError::Uses)?)),
            Some(Sizes::HotNarrow) => Some(Mix::HotNarrow(used.ok_or(ReplayError::Uses)?)),
        };
        let resize = Resize(mix.clone());
        let on = (args, (live, mix), awake);
        match args.lay {
            Lay::Equal => {
                let maker = EqualSlots::default().read_by(resize);
                made((backend, &tensors, &options), (maker, &store), on)
            }
            Lay::Packed => {
                let maker = Arena::default().read_by(resize);
                made((backend, &tensors, &options), (maker, &store), on)
            }
            Lay::Least => {
                let maker = Arena::default().clearing(Clearing::Least).read_by(resize);
                made((backend, &tensors, &options), (maker, &store), on)
            }
            Lay::Classes => {
                let path = args.classes.as_ref().ok_or(ReplayError::Classes)?;
                let classes: Vec<[usize; 2]> =
                    serde_json::from_reader(BufReader::new(File::open(path)?))?;
                let classes = classes.into_iter().map(|[pages, slots]| SlotSize {
                    bytes: pages * COPY_BLOCK,
                    slots,
                });
                let maker = SizedSlots::of(classes).read_by(resize);
                let store = CacheSettings {
                    layout: (),
                    store: store.store,
                    reader: store.reader,
                    eviction: store.eviction,
                    stay: store.stay,
                    loading: store.loading,
                };
                made((backend, &tensors, &options), (maker, &store), on)
            }
        }
    }

    /// Makes the store that `maker` says of the experts of `tensors`, and replays on it.
    fn made<L: MakeLayout<Backend, experts::Faded>>(
        (backend, tensors, options): (
            Arc<Backend>,
            &Tensors<Checkpoint<Mmap>, impl Form<Quant = Affine>>,
            &glm5::ModelSettings,
        ),
        (maker, settings): (Cache<L, Faded, Resize>, &CacheSettings<L::Settings>),
        (args, live, awake): (&Args, Recorded, Option<Awake>),
    ) -> Result<(), Box<dyn Error>> {
        let stored = glm5::stored(backend, tensors, options, (maker, settings))?;
        replay(args, live, &stored, awake)
    }

    /// Ends keeping the GPU `awake`, once what is timed has run: a launch that failed is said in `report`, and fails the run, whose
    /// times then aren't what was asked for.
    fn awake_ended(awake: Option<Awake>, report: &mut Value) -> bench_experts::Result<()> {
        let ended = end_awake(awake);
        if let Err(why) = &ended {
            report["awake_failed"] = json!(why.to_string());
        }
        ended
    }

    /// Replays the recording that `args` name on `stored`, or asks it at random, kept `awake`, and prints how it went.
    fn replay<P: experts::Room<Backend>>(
        args: &Args,
        (live, mix): Recorded,
        stored: &Stored<P>,
        awake: Option<Awake>,
    ) -> Result<(), Box<dyn Error>> {
        if let Some(random) = args.random {
            return asked_at_random(stored, (random, args.warm, args.timed), awake);
        }
        if let Some(path) = &args.list {
            let reader = stored.store.reader();
            let held = stored.catalog.keys().filter(|key| reader.has(*key));
            let pages = held.map(|key| Ok((key.layer, key.expert, reader.pages(key)?)));
            let pages: Vec<_> = pages.collect::<rheon::Result<_>>()?;
            serde_json::to_writer(BufWriter::new(File::create(path)?), &pages)?;
            return Ok(end_awake(awake)?);
        }
        let live = live.ok_or(ReplayError::Recording)?;
        let mut report = json!({
            "live": reads::stats(&live), "live_tokens": reads::tokens(&live), "check": args.check, "react": args.react,
            "lay": format!("{:?}", args.lay), "room": stored.store.room(), "mix": args.mix.map(|mix| format!("{mix:?}")), "mix_seed": args.mix_seed,
        });
        let recording = Recording::new();
        stored.store.record(Arc::clone(&recording));
        if args.check {
            let (to_checker, handed) = mpsc::channel();
            stored.store.check_with(to_checker);
            // SAFETY: as above.
            let whole = SourceReader::new(Arc::clone(&stored.catalog), unsafe {
                Checkpoint::map(&args.model)
            }?);
            let keys: Vec<ExpertKey> = stored.catalog.keys().collect();
            let independent = Resized::new(whole, &keys, mix.as_ref())?;
            let (backend, independent_ref) = (&*stored.backend, &independent);
            let (replayed, settled, checked) = thread::scope(|scope| {
                let checking = scope.spawn(move || {
                    let holds = |lease: &_| reads::holds(backend, lease, independent_ref);
                    reads::check(handed, holds)
                });
                // Lets go of the checker however this ends, a panic included, so that its thread ends too.
                let stop = Stopping(&stored.store);
                let pace = (Pace::Recorded, CHECKING_PATIENCE);
                let replayed = reads::replay(&live, &*stored.store, pace, &recording);
                // Every load issued ends before the checker is let go of, so its channel ends after the last.
                let settled = recording.settled(SETTLING);
                drop(stop);
                (replayed, settled, checking.join())
            });
            let awake = awake_ended(awake, &mut report);
            let checked = checked.map_err(|_| ReplayError::Check)?;
            let verdict = reads::verdict(&checked?, &recording.lines());
            report["divergence"] = json!(replayed.divergence);
            report["settled"] = json!(settled);
            report["checked"] = match &verdict {
                Ok(count) => json!({"loads": count}),
                Err(why) => json!({"failed": why.to_string()}),
            };
            println!("{report}");
            awake?;
            if verdict.is_err() || !settled {
                std::process::exit(1);
            }
            return Ok(());
        }
        let pace = if args.react {
            Pace::Reacting
        } else {
            Pace::Recorded
        };
        let timed = Timed::new(Arc::clone(&stored.store));
        let replayed = reads::replay(&live, &timed, (pace, PATIENCE), &recording);
        // Counted once every load issued has ended.
        let settled = recording.settled(SETTLING);
        let awake = awake_ended(awake, &mut report);
        let lines = recording.lines();
        report["replay"] = json!(reads::stats(&lines));
        report["replay_tokens"] = json!(reads::tokens(&lines));
        if args.react {
            report["predicted"] = json!(reads::tokens(&replayed.marks));
            report["complete"] = json!(replayed.complete());
            report["unknown"] = json!(replayed.unknown);
            report["lost"] = json!(replayed.lost);
            report["woken"] = json!(replayed.woken);
        }
        report["calls"] = json!(timed.calls(&lines));
        report["settled"] = json!(settled);
        report["late_ms"] = json!(replayed.late_ms);
        report["divergence"] = json!(replayed.divergence);
        if !settled || awake.is_err() {
            println!("{report}");
            awake?;
            return Err(ReplayError::Unsettled.into());
        }
        if let Some(save) = &args.save {
            recording.write(BufWriter::new(File::create(save)?))?;
        }
        report["read_bytes"] = json!(stored.store.reader().inner().bytes());
        report["reads"] = json!(stored.store.reader().inner().reads_by_source());
        println!("{report}");
        Ok(())
    }

    /// Asks `stored` for random experts, seeded: `warm` requests untimed, then `timed` that are; prints how the timed ones went, with
    /// the bytes and reads of each copy over them, kept `awake`.
    fn asked_at_random<P: experts::Room<Backend>>(
        stored: &Stored<P>,
        (seed, warm, timed): (u64, usize, usize),
        awake: Option<Awake>,
    ) -> Result<(), Box<dyn Error>> {
        let per_token = stored.per_token;
        let disks = stored.store.reader().inner();
        let mut held: BTreeMap<u16, Vec<u16>> = BTreeMap::new();
        for (layer, experts) in stored.catalog.layers() {
            for expert in 0..u16::try_from(experts.count())? {
                if disks.has(ExpertKey { layer, expert }) {
                    held.entry(layer).or_default().push(expert);
                }
            }
        }
        let mut draws = Draws::new(seed);
        let kept = |key| stored.store.is_reserved(key);
        reads::random(&*stored.store, kept, &held, per_token, &mut draws, warm)?;
        let (bytes, read) = (disks.bytes(), disks.reads_by_source());
        let random = reads::random(&*stored.store, kept, &held, per_token, &mut draws, timed)?;
        let bytes: Vec<u64> = (disks.bytes().iter().zip(&bytes))
            .map(|(now, then)| now - then)
            .collect();
        let reads: Vec<_> = (disks.reads_by_source().iter().zip(&read))
            .map(|(now, then)| {
                json!({
                    "straight": now.straight - then.straight,
                    "buffer": now.buffer - then.buffer,
                    "buffered": now.buffered - then.buffered,
                    "asked": now.asked - then.asked,
                    "read": now.read - then.read,
                    "failed": now.failed - then.failed,
                })
            })
            .collect();
        #[expect(clippy::cast_precision_loss, reason = "bytes a second")]
        let per_second = bytes.iter().sum::<u64>() as f64 / random.seconds;
        let mut report = json!({
            "seed": seed, "warm": warm, "per_token": per_token, "random": random,
            "bytes_per_s": per_second, "read_bytes": bytes, "reads": reads,
        });
        let awake = awake_ended(awake, &mut report);
        println!("{report}");
        Ok(awake?)
    }
}

#[cfg(test)]
mod tests {
    use clap::Parser as _;

    use super::Args;

    #[test]
    fn replay_and_random_modes() {
        let valid = |options: &[&str]| {
            Args::try_parse_from(
                ["reads", "--model", "m"]
                    .into_iter()
                    .chain(options.iter().copied()),
            )
            .and_then(|args| args.validate())
            .is_ok()
        };
        assert!(valid(&["--random", "1", "--check", "false"]));
        assert!(valid(&["--recording", "a", "--react", "true"]));
        assert!(!valid(&[]));
        assert!(!valid(&["--random", "1", "--recording", "a"]));
        assert!(!valid(&["--random", "1", "--save", "out"]));
        assert!(!valid(&["--random", "1", "--mix", "constant"]));
        assert!(valid(&[
            "--recording",
            "a",
            "--mix",
            "rare",
            "--lay",
            "packed"
        ]));
        let by_use = ["--recording", "a", "--mix", "hot-wide", "--uses", "b"];
        assert!(valid(&by_use));
        assert!(!valid(&by_use[..4]));
        let classes = ["--recording", "a", "--lay", "classes", "--classes", "b"];
        assert!(valid(&classes));
        assert!(!valid(&classes[..4]));
        assert!(!valid(&["--recording", "a", "--classes", "b"]));
        assert!(!valid(&["--random", "1", "--react", "true"]));
        assert!(!valid(&[
            "--recording",
            "a",
            "--check",
            "true",
            "--react",
            "true"
        ]));
    }
}
