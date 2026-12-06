//! The program: its arguments, the ready-made engine for its role, and what it prints.

use std::{env, error::Error, fs, path::PathBuf, time::Instant};

use rheon::{
    Backend, Drive, Queue, ReadBack, SequenceState,
    base::BestTokens,
    lower::Lower,
    plan::{Pass, Takes},
    ready::{
        self,
        qwen4::{self, Folder},
    },
    safetensors::Checkpoint,
    sched_single::Engine,
    transport_jaccl::Counts,
};
use serde_json::json;

/// The command's arguments.
struct Args {
    role: String,
    model: PathBuf,
    experts: Option<PathBuf>,
    tokens: Vec<u32>,
    new: usize,
    settings: Option<PathBuf>,
    changes: Vec<String>,
    /// Whether the prompt's first token is read before the run is timed, so that what each host does before it serves (a helper's
    /// preload) isn't counted.
    warm: bool,
}

impl Args {
    fn read() -> Result<Self, Box<dyn Error>> {
        let (mut role, mut model, mut tokens, mut new) = (None, None, None, 32);
        let mut experts = None;
        let (mut settings, mut changes, mut warm) = (None, Vec::new(), false);
        let mut args = env::args().skip(1);
        while let Some(name) = args.next() {
            let value = args
                .next()
                .ok_or_else(|| format!("{name} without a value"))?;
            match name.as_str() {
                "--role" => role = Some(value),
                "--model" => model = Some(PathBuf::from(value)),
                "--experts" => experts = Some(PathBuf::from(value)),
                "--tokens" => tokens = Some(serde_json::from_slice(&fs::read(value)?)?),
                "--new" => new = value.parse()?,
                "--settings" => settings = Some(PathBuf::from(value)),
                "--set" => changes.push(value),
                "--warm" => warm = value.parse()?,
                _ => return Err(format!("an argument {name}").into()),
            }
        }
        Ok(Self {
            role: role.ok_or("--role")?,
            model: model.ok_or("--model")?,
            experts,
            tokens: tokens.ok_or("--tokens")?,
            new,
            settings,
            changes,
            warm,
        })
    }
}

pub fn main() -> Result<(), Box<dyn Error>> {
    let args = Args::read()?;
    let mut layers = qwen4::layers();
    if let Some(file) = &args.settings {
        layers = layers.file(file);
    }
    for change in &args.changes {
        layers = layers.change(change)?;
    }
    let read = qwen4::settings(layers)?;
    let settings = read.settings;
    println!(
        "{}",
        json!({"settings": serde_json::to_value(&settings)?, "unread": read.unread})
    );
    // SAFETY: nothing changes the model's files while this runs.
    let checkpoint = unsafe { Checkpoint::map(&args.model) }?;
    let experts = (args.experts.as_deref())
        // SAFETY: nor the quantized experts'.
        .map(|dir| unsafe { Checkpoint::map(dir) })
        .transpose()?;
    let folder = Folder {
        dir: &args.model,
        tensors: &checkpoint,
        experts: args.experts.as_deref().zip(experts.as_ref()),
    };
    let begun = Instant::now();
    let mark = |what: &str| {
        println!(
            "{}",
            json!({"ready": what, "s": begun.elapsed().as_secs_f64()})
        );
    };
    match args.role.as_str() {
        "alone" => {
            let mut single = qwen4::alone(&folder, &settings)?;
            mark("alone");
            run(single.engine(), &args.tokens, args.new, args.warm)?;
            println!(
                "{}",
                json!({"read_bytes": single.read(), "landings_per_decode_and_check": single.landings()?,
                    "layers_asked_ready_late": single.marks().layers(), "guessed_new": single.guessed(), "accuracy": single.accuracy()})
            );
        }
        "lead" => {
            let mut lead = qwen4::lead(&folder, &settings, |linking| linking.connect(true))?;
            mark("lead");
            let done = run(lead.engine(), &args.tokens, args.new, args.warm);
            let (counts, policy) = lead.exchanges();
            println!(
                "{}",
                json!({"marks_count_us": lead.marks().means(), "layers_asked_ready_late": lead.marks().layers(),
                    "read_bytes": lead.read()})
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
            let served = qwen4::helper(&folder, &settings, |linking| {
                let link = linking.connect(false);
                mark("connected");
                link
            })?;
            println!(
                "{}",
                json!({"served": served.answered, "marks_count_us": served.marks, "layers_asked_ready_late": served.layers,
                    "read_bytes": served.read, "requests_in_place": served.in_place})
            );
        }
        other => return Err(format!("a role {other:?}").into()),
    }
    Ok(())
}

/// Reads `tokens`, its first alone first if `warm`, and decodes `new` more, or until the reply ends; prints the tokens, the prompt's
/// time, the rounds and the model's guesses checked and right, and the time a token after the first eight rounds that compute, over
/// the tokens they made.
fn run<B, A, P, Q>(
    engine: &mut Engine<B, A, P, Q>,
    tokens: &[u32],
    new: usize,
    warm: bool,
) -> Result<(), Box<dyn Error>>
where
    B: Backend + BestTokens + ReadBack,
    A: Drive<B>,
    <A::State as SequenceState>::Checkpoint: Clone,
    P: Pass<B>,
    for<'a> P::Lower<'a, A::Experts>: Lower<B, A::State> + Takes<A::Experts>,
    Q: Queue<B>,
{
    if warm {
        engine.read(tokens.get(..1).unwrap_or_default())?;
    }
    let done = ready::decode(engine, tokens, new, || {})?;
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
