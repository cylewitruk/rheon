//! The program: its arguments, the ready-made engine for its role, and what it prints.

use std::{env, error::Error, fs, path::PathBuf, sync::Arc, time::Instant};

use rheon::{
    Backend, Drive, Queue, ReadBack, SequenceState, TensorSource,
    base::{BestTokens, ChoosingOn},
    experts_store::Recording,
    family::{Family as _, Folder},
    lower::Lower,
    metal,
    plan::{Pass, Takes},
    ready::{
        self,
        glm5::{self, Glm5},
        metal::connect,
    },
    safetensors::Checkpoint,
    sample::Chooser,
    sched_single::Engine,
    transport_jaccl::Counts,
};
use serde_json::json;

/// The command's arguments.
struct Args {
    role: String,
    model: PathBuf,
    tokens: Vec<u32>,
    new: usize,
    settings: Option<PathBuf>,
    changes: Vec<String>,
    /// Where the role `migrate` writes the model's migration, and `verify` reads one.
    to: Option<PathBuf>,
}

impl Args {
    fn read() -> Result<Self, Box<dyn Error>> {
        let (mut role, mut model, mut tokens, mut new) = (None, None, None, 32);
        let (mut settings, mut changes) = (None, Vec::new());
        let mut to = None;
        let mut args = env::args().skip(1);
        while let Some(name) = args.next() {
            let value = args
                .next()
                .ok_or_else(|| format!("{name} without a value"))?;
            match name.as_str() {
                "--role" => role = Some(value),
                "--model" => model = Some(PathBuf::from(value)),
                "--tokens" => tokens = Some(serde_json::from_slice(&fs::read(value)?)?),
                "--new" => new = value.parse()?,
                "--settings" => settings = Some(PathBuf::from(value)),
                "--set" => changes.push(value),
                "--to" => to = Some(PathBuf::from(value)),
                // Shorthands for theirs, in order with `--set`.
                "--checksums" => changes.push(format!("migrate.checksums={value}")),
                "--threads" => changes.push(format!("migrate.threads={value}")),
                _ => return Err(format!("an argument {name}").into()),
            }
        }
        Ok(Self {
            // The roles `migrate`, `verify` and `helper` read no tokens.
            tokens: match (tokens, role.as_deref()) {
                (Some(tokens), _) => tokens,
                (None, Some("migrate" | "verify" | "helper")) => Vec::new(),
                (None, _) => return Err("--tokens".into()),
            },
            role: role.ok_or("--role")?,
            model: model.ok_or("--model")?,
            new,
            settings,
            changes,
            to,
        })
    }
}

pub fn main() -> Result<(), Box<dyn Error>> {
    let args = Args::read()?;
    let mut layers = Glm5::layers();
    if let Some(file) = &args.settings {
        layers = layers.file(file);
    }
    for change in &args.changes {
        layers = layers.change(change)?;
    }
    let read = Glm5::settings(layers)?;
    let settings = read.settings;
    println!(
        "{}",
        json!({"settings": serde_json::to_value(&settings)?, "unread": read.unread})
    );
    // SAFETY: nothing changes the model's files while this runs.
    let checkpoint = unsafe { Checkpoint::map(&args.model) }?;
    let folder = Folder::new(&args.model, &checkpoint);
    let builder = || -> rheon::Result<_> {
        Ok(rheon::Engine::builder()
            .with_backend(metal::Backend::new()?)
            .with_model::<Glm5, _>(Folder::new(&args.model, &checkpoint))
            .with_settings(settings.clone()))
    };
    let begun = Instant::now();
    let mark = |what: &str| {
        println!(
            "{}",
            json!({"ready": what, "s": begun.elapsed().as_secs_f64()})
        );
    };
    match args.role.as_str() {
        "migrate" | "verify" => migrating(&args, &folder, &settings)?,
        "alone" => {
            let mut single = builder()?.build()?;
            mark("alone");
            let recording = single.recording();
            run(single.engine(), &args.tokens, args.new, recording)?;
            println!(
                "{}",
                json!({"layers_asked_ready_late": single.marks().layers(), "guessed_new": single.guessed(), "accuracy": single.accuracy(),
                    "read_bytes": single.read(), "reads": single.reads(), "room": single.room()})
            );
            single.finish(Ok(()))?;
        }
        "lead" => {
            let mut lead = builder()?.routing(connect(true)).build()?;
            mark("lead");
            let recording = lead.recording();
            let done = run(lead.engine(), &args.tokens, args.new, recording);
            let (counts, policy) = lead.exchanges();
            println!(
                "{}",
                json!({"marks_count_us": lead.marks().means(), "layers_asked_ready_late": lead.marks().layers(), "guessed_new": lead.guessed(), "accuracy": lead.accuracy(),
                    "read_bytes": lead.read(), "reads": lead.reads(), "room": lead.room()})
            );
            // The run's outcome first; then whether the helper stopped and the link closed.
            lead.finish(done.map_err(|e| rheon::Error::Backend(e.to_string())))?;
            // Once the link has ended, so that parts not taken back are counted.
            println!(
                "{}",
                json!({"exchanges": exchanges(counts.as_deref(), policy)})
            );
        }
        "helper" => {
            let served = builder()?
                .serving(|backend: &_, link: &_| {
                    let link = connect(false)(backend, link);
                    mark("connected");
                    link
                })
                .serve_experts()?;
            println!(
                "{}",
                json!({"served": served.answered, "marks_count_us": served.marks, "layers_asked_ready_late": served.layers,
                    "guessed_new": served.guessed, "read_bytes": served.read, "reads": served.reads, "requests_in_place": served.in_place, "room": served.room})
            );
        }
        other => return Err(format!("a role {other:?}").into()),
    }
    Ok(())
}

/// The roles `migrate` and `verify`: the model migrated to `--to` as the settings' `[migrate]` table says, or a migration there read
/// against its manifest. The model's folder must describe every expert, as a whole checkpoint does.
fn migrating<T: TensorSource>(
    args: &Args,
    folder: &Folder<'_, T>,
    settings: &glm5::Settings,
) -> Result<(), Box<dyn Error>> {
    let to = args.to.as_deref().ok_or("--to")?;
    if args.role == "verify" {
        let manifest = glm5::verify_experts(folder, settings, to)?;
        println!("{}", json!({"verified": manifest.experts.len()}));
        return Ok(());
    }
    let manifest = glm5::migrate(folder, settings, to, Some(|at| eprintln!("{at:?}")))?;
    println!(
        "{}",
        json!({"migrated": manifest.experts.len(), "shards": manifest.shards.len(), "weights": manifest.model.as_ref().map(|model| model.weights.len()), "files": manifest.model.as_ref().map(|model| model.files.len())})
    );
    Ok(())
}

/// Reads `tokens` and decodes `new` more, or until the reply ends; prints the tokens, the prompt's time, the rounds and the model's
/// guesses checked and right, and the time a token after the first eight rounds that compute, over the tokens they made. Marks where
/// decoding starts in `recording`, if the store records.
fn run<B, A, P, Q, C>(
    engine: &mut Engine<B, A, P, Q, (), C>,
    tokens: &[u32],
    new: usize,
    recording: Option<Arc<Recording>>,
) -> Result<(), Box<dyn Error>>
where
    B: Backend + BestTokens + ReadBack,
    A: Drive<B>,
    <A::State as SequenceState>::Checkpoint: Clone,
    P: Pass<B>,
    for<'a> P::Lower<'a, A::Experts>: Lower<B, A::State> + Takes<A::Experts>,
    Q: Queue<B>,
    C: ChoosingOn<B>,
{
    let decoding = || {
        if let Some(recording) = recording {
            recording.mark("decoding");
        }
    };
    let done = ready::decode_marked(engine, tokens, new, &Chooser::greedy(), decoding)?;
    println!(
        "{}",
        json!({"engine": true, "prompt": tokens.len(), "reused": done.reused, "read": done.read, "prompt_s": done.prompt_s,
            "decoded": done.ids.len(), "rounds": done.rounds, "checked": done.checked, "right": done.right,
            "ms_after_8": done.ms_after_8, "ms_per_call_after_8": done.ms_per_call_after_8, "ids": done.ids,
            "calls_ms": done.calls_ms})
    );
    Ok(())
}

/// How the lead's exchanges went: `counts` of its link, and `policy`, those copied as the other's of a layer landed.
fn exchanges(counts: Option<&Counts>, policy: u64) -> serde_json::Value {
    let Some(counts) = counts else {
        return json!({"copied_by_policy": policy});
    };
    let n = |count: &std::sync::atomic::AtomicU64| count.load(std::sync::atomic::Ordering::Relaxed);
    json!({"landed": n(&counts.landed), "no_credit": n(&counts.no_credit), "no_part": n(&counts.no_part),
        "moved_to_large": n(&counts.moved), "parts_lost": n(&counts.lost), "copied_by_policy": policy})
}
