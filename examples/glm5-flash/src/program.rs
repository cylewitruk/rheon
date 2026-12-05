//! The program: its arguments, the ready-made engine for its role, and what it prints.

use std::{env, error::Error, fs, path::PathBuf, time::Instant};

use rheon::{
    Backend, Drive, Queue, ReadBack, SequenceState,
    base::BestTokens,
    glm5::Config,
    lower::Lower,
    plan::{Pass, Takes},
    ready::glm5_flash::{self, Folder},
    safetensors::Checkpoint,
    sched_single::{Engine, Held},
    transport_jaccl::Link,
};
use serde_json::json;

use crate::standing::Standing;

/// The command's arguments.
struct Args {
    role: String,
    model: PathBuf,
    tokens: Vec<u32>,
    new: usize,
    settings: Option<PathBuf>,
    changes: Vec<String>,
}

impl Args {
    fn read() -> Result<Self, Box<dyn Error>> {
        let (mut role, mut model, mut tokens, mut new) = (None, None, None, 32);
        let (mut settings, mut changes) = (None, Vec::new());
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
                _ => return Err(format!("an argument {name}").into()),
            }
        }
        Ok(Self {
            role: role.ok_or("--role")?,
            model: model.ok_or("--model")?,
            tokens: tokens.ok_or("--tokens")?,
            new,
            settings,
            changes,
        })
    }
}

pub fn main() -> Result<(), Box<dyn Error>> {
    let args = Args::read()?;
    let mut layers = glm5_flash::layers();
    if let Some(file) = &args.settings {
        layers = layers.file(file);
    }
    for change in &args.changes {
        layers = layers.change(change)?;
    }
    let read = glm5_flash::settings(layers)?;
    let settings = read.settings;
    println!(
        "{}",
        json!({"settings": serde_json::to_value(&settings)?, "unread": read.unread})
    );
    let config: Config = serde_json::from_slice(&fs::read(args.model.join("config.json"))?)?;
    // SAFETY: nothing changes the model's files while this runs.
    let checkpoint = unsafe { Checkpoint::map(&args.model) }?;
    let tensors = Standing::new(&checkpoint, config.router.experts);
    let folder = Folder {
        dir: &args.model,
        tensors: &tensors,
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
            let mut single = glm5_flash::alone(&folder, &settings)?;
            mark("alone");
            run(single.engine(), &args.tokens, args.new)?;
        }
        "lead" => {
            let mut lead =
                glm5_flash::lead(&folder, &settings, |slots| Link::connect(slots, true))?;
            mark("lead");
            let done = run(lead.engine(), &args.tokens, args.new);
            println!(
                "{}",
                json!({"marks_count_us": lead.marks().means(), "layers_asked_ready_late": lead.marks().layers(), "guessed_new": lead.guessed(), "accuracy": lead.accuracy()})
            );
            // The run's outcome first; then whether the helper stopped and the link closed.
            lead.finish(done.map_err(|e| rheon::Error::Backend(e.to_string())))?;
        }
        "helper" => {
            let served = glm5_flash::helper(&folder, &settings, |slots| {
                let link = Link::connect(slots, false);
                mark("connected");
                link
            })?;
            println!(
                "{}",
                json!({"served": served.answered, "marks_count_us": served.marks, "layers_asked_ready_late": served.layers,
                    "guessed_new": served.guessed, "read_bytes": served.read})
            );
        }
        other => return Err(format!("a role {other:?}").into()),
    }
    Ok(())
}

/// Reads `tokens` and decodes `new` more, or until the reply ends; prints the tokens, the prompt's time, the rounds and the model's guesses checked and right,
/// and the time a token after the first eight rounds that compute, over the tokens they made.
fn run<B, A, P, Q>(
    engine: &mut Engine<B, A, P, Q>,
    tokens: &[u32],
    new: usize,
) -> Result<(), Box<dyn Error>>
where
    B: Backend + BestTokens + ReadBack,
    A: Drive<B>,
    <A::State as SequenceState>::Checkpoint: Clone,
    P: Pass<B>,
    for<'a> P::Lower<'a, A::Experts>: Lower<B, A::State> + Takes<A::Experts>,
    Q: Queue<B>,
{
    let begun = Instant::now();
    let read = engine.read(tokens)?;
    let prompt = begun.elapsed().as_secs_f64();
    // Each call's time, and whether it ran a round (a pick that was held needs none).
    let (mut out, mut calls, mut checked, mut right) = (Vec::new(), Vec::new(), 0_usize, 0_usize);
    for _ in 0..new {
        let round = matches!(engine.held(), Held::Returned(_));
        let guess = engine.guess().filter(|_| round);
        let begun = Instant::now();
        let pick = engine.decode()?;
        calls.push((round, begun.elapsed().as_secs_f64() * 1e3));
        checked += usize::from(guess.is_some());
        right += usize::from(guess.is_some() && guess == Some(pick));
        out.push(pick);
        if engine.ends().contains(&pick) {
            break;
        }
    }
    let mut rounds = 0;
    let later: Vec<f64> = (calls.iter())
        .filter_map(|&(round, ms)| {
            rounds += usize::from(round);
            (rounds > 8).then_some(ms)
        })
        .collect();
    // The tokens those rounds made: the calls, and a last pick that a right guess left held.
    let made = later.len() + usize::from(matches!(engine.held(), Held::Ready(_)));
    let spent: f64 = later.iter().sum();
    #[expect(clippy::cast_precision_loss, reason = "a mean for people to read")]
    // None if the reply ended within the first eight rounds.
    let (per_token, per_call) = (
        (made > 0).then(|| spent / made as f64),
        (!later.is_empty()).then(|| spent / later.len() as f64),
    );
    println!(
        "{}",
        json!({"engine": true, "prompt": tokens.len(), "reused": read.reused, "read": read.read, "prompt_s": prompt,
            "decoded": out.len(), "rounds": rounds, "checked": checked, "right": right,
            "ms_after_8": per_token, "ms_per_call_after_8": per_call, "ids": out})
    );
    Ok(())
}
