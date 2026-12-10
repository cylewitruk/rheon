//! The kind `picked-read`: rows of heads that share one key-value head reading, in one softmax with a sink, the last places of a
//! window and the entries an index picked, keys and values the same rows, as `AttendPicked` reads them; weighed `Wide`, or by `Blocks`
//! of 64 slots with `bf16` weights.
//!
//! Inputs: `read.safetensors`: `queries`, `[BATCHES · rows, heads · dim]`; each sequence's window, `window`, `[sequences · held, dim]`,
//! `held` its window's rows before the call's first and the call's own; each sequence's entries, `entries`, `[sequences · entries,
//! dim]`, if it has any; each row's picks, places of its sequence, `window_picks`, `[BATCHES · rows, window]`, and `entry_picks`,
//! `[BATCHES · rows, topk]` (`U32`); the sink, `sink`, `[heads]` (`F32`). Sample `i` reads set `i % BATCHES` of queries and picks.
//! Its output is `y`, `[rows, heads · dim]`. A sequence's entries are at places from 0, its rows at places from `start`.

use std::path::Path;

use half::bf16;
use rheon_bench::{Error, Result, protocol::Verdict, stats::Draws};
use rheon_core::DType;
use serde::Deserialize;

use crate::{
    Float,
    parts::{BATCHES, Named, bytes, evens, floats, open, save},
};

/// The name of this kind.
pub const KIND: &str = "picked-read";

/// Slots of a block of `Blocks`.
pub const BLOCK: usize = 64;

/// Rows of a segment of a grown cache.
pub const SEGMENT: usize = 4096;

/// What a case says.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Case {
    /// Query heads, all on one key-value head.
    pub heads: usize,
    /// Channels of a head, of its key and of its value.
    pub dim: usize,
    /// Places of the window a row reads: its own and those before it.
    pub window: usize,
    /// Entries of each sequence; with none, rows read the window alone.
    pub entries: usize,
    /// Entries a row picks.
    pub topk: usize,
    /// Rows of the call, the sequences' in equal parts.
    pub rows: usize,
    /// Sequences of the call.
    pub sequences: usize,
    /// How the caches are held.
    pub layout: Layout,
    /// How weights meet values.
    pub weighting: Weigh,
    /// The activations' type.
    pub activations: Float,
    /// Decides all values.
    pub seed: u64,
}

/// How a sequence's caches are held: each in one buffer, or in segments of [`SEGMENT`] rows, each in a buffer of its own.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Layout {
    Contiguous,
    Grown,
}

/// How a read's weights meet its values.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Weigh {
    Wide,
    Blocks,
}

impl Case {
    /// Rows of a sequence.
    pub const fn own_rows(&self) -> usize {
        self.rows / self.sequences
    }

    /// The place of each sequence's first row: past its entries and a whole window.
    pub fn start(&self) -> usize {
        self.entries.max(self.window)
    }

    /// Rows of a sequence's window: a window before its first row, and its own.
    pub const fn held(&self) -> usize {
        self.window - 1 + self.own_rows()
    }

    /// The place of a sequence's first window row.
    pub fn first(&self) -> usize {
        self.start() + 1 - self.window
    }

    fn check(&self) -> Result<()> {
        let fits = self.sequences > 0
            && self.rows.is_multiple_of(self.sequences)
            && self.window > 0
            && self.dim > 0
            && self.heads > 0
            && (self.entries == 0 || self.topk > 0);
        fits.then_some(())
            .ok_or_else(|| Error::new(format!("a read of {self:?}")))
    }
}

/// Makes the inputs of `case` in `folder`: queries from -4 to 4, keys from -1 to 1, sinks from -2 to 2; each row's window whole, and
/// its entries distinct ones drawn evenly, ascending.
pub fn generate(case: &Case, folder: &Path) -> Result<()> {
    case.check()?;
    let mut draws = Draws::new(case.seed);
    let (rows, dim, float) = (case.rows, case.dim, case.activations);
    let queries = evens(&mut draws, BATCHES * rows * case.heads * dim, 4.0);
    let window = evens(&mut draws, case.sequences * case.held() * dim, 1.0);
    let entries = evens(&mut draws, case.sequences * case.entries * dim, 1.0);
    let sink = evens(&mut draws, case.heads, 2.0);
    let mut window_picks = Vec::with_capacity(BATCHES * rows * case.window);
    let mut entry_picks = Vec::with_capacity(BATCHES * rows * case.topk);
    let word = |place: usize| u32::try_from(place).map_err(|_| Error::new("places past 2^32"));
    for _ in 0..BATCHES {
        for row in 0..rows {
            let place = case.start() + row % case.own_rows();
            for at in place + 1 - case.window..=place {
                window_picks.push(word(at)?);
            }
            let mut picked = Vec::with_capacity(case.topk);
            if case.entries <= case.topk {
                picked.extend(0..case.entries);
            } else {
                let mut taken = vec![false; case.entries];
                while picked.len() < case.topk {
                    let at = draws.below(case.entries);
                    if !taken[at] {
                        taken[at] = true;
                        picked.push(at);
                    }
                }
                picked.sort_unstable();
            }
            for slot in 0..case.topk {
                entry_picks.push(picked.get(slot).map_or(Ok(u32::MAX), |&at| word(at))?);
            }
        }
    }
    let words = |w: &[u32]| w.iter().flat_map(|w| w.to_le_bytes()).collect();
    let mut tensors = vec![
        Named::new(
            "queries",
            float.dtype(),
            &[BATCHES * rows, case.heads * dim],
            bytes(float, &queries),
        ),
        Named::new(
            "window",
            float.dtype(),
            &[case.sequences * case.held(), dim],
            bytes(float, &window),
        ),
        Named::new(
            "window_picks",
            DType::U32,
            &[BATCHES * rows, case.window],
            words(&window_picks),
        ),
        Named::new(
            "sink",
            DType::F32,
            &[case.heads],
            sink.iter().flat_map(|v| v.to_le_bytes()).collect(),
        ),
    ];
    if case.entries > 0 {
        tensors.push(Named::new(
            "entries",
            float.dtype(),
            &[case.sequences * case.entries, dim],
            bytes(float, &entries),
        ));
        tensors.push(Named::new(
            "entry_picks",
            DType::U32,
            &[BATCHES * rows, case.topk],
            words(&entry_picks),
        ));
    }
    save(&folder.join("read.safetensors"), &tensors)
}

/// What `read.safetensors` holds, as numbers.
struct Inputs {
    queries: Vec<f64>,
    window: Vec<f64>,
    entries: Vec<f64>,
    window_picks: Vec<u32>,
    entry_picks: Vec<u32>,
    sink: Vec<f64>,
}

fn inputs(case: &Case, folder: &Path) -> Result<Inputs> {
    let file = open(&folder.join("read.safetensors"))?;
    let get = |name: &str| {
        file.get(name)
            .ok_or_else(|| Error::new(format!("no {name}")))
    };
    let dtype = case.activations.dtype();
    let words = |name: &str| -> Result<Vec<u32>> {
        Ok(get(name)?
            .bytes()
            .as_chunks()
            .0
            .iter()
            .map(|&w| u32::from_le_bytes(w))
            .collect())
    };
    let some = |name: &str| -> Result<Vec<f64>> {
        if case.entries == 0 {
            Ok(Vec::new())
        } else {
            floats(dtype, get(name)?.bytes())
        }
    };
    Ok(Inputs {
        queries: floats(dtype, get("queries")?.bytes())?,
        window: floats(dtype, get("window")?.bytes())?,
        entries: some("entries")?,
        window_picks: words("window_picks")?,
        entry_picks: if case.entries == 0 {
            Vec::new()
        } else {
            words("entry_picks")?
        },
        sink: floats(DType::F32, get("sink")?.bytes())?,
    })
}

/// Head `head` of row `row` of set `set`, by its definition in `f64`: `Wide`'s softmax with the sink, or `Blocks`' running sums over
/// blocks of 64 slots, each `e` rounded to `bf16`.
fn read(case: &Case, x: &Inputs, (set, row, head): (usize, usize, usize)) -> Vec<f64> {
    let dim = case.dim;
    let at = set * case.rows + row;
    let sequence = row / case.own_rows();
    let query = &x.queries[(at * case.heads + head) * dim..][..dim];
    // Each slot's key, if it holds one: the window's, then the entries'.
    let mut slots: Vec<Option<&[f64]>> = Vec::new();
    for &pick in &x.window_picks[at * case.window..][..case.window] {
        let index = pick as usize - case.first();
        slots.push(Some(
            &x.window[(sequence * case.held() + index) * dim..][..dim],
        ));
    }
    if case.entries > 0 {
        for &pick in &x.entry_picks[at * case.topk..][..case.topk] {
            slots.push(
                (pick != u32::MAX)
                    .then(|| &x.entries[(sequence * case.entries + pick as usize) * dim..][..dim]),
            );
        }
    }
    #[expect(clippy::cast_precision_loss, reason = "small")]
    let scale = f64::from((dim as f32).sqrt().recip());
    let score = |key: &[f64]| scale * query.iter().zip(key).map(|(q, k)| q * k).sum::<f64>();
    let sink = x.sink[head];
    let mut sums = vec![0.0; dim];
    match case.weighting {
        Weigh::Wide => {
            let scores: Vec<(f64, &[f64])> =
                slots.iter().flatten().map(|k| (score(k), *k)).collect();
            let top = scores.iter().map(|s| s.0).fold(sink, f64::max);
            let mut total = (sink - top).exp();
            for (s, key) in &scores {
                let e = (s - top).exp();
                total += e;
                for (sum, v) in sums.iter_mut().zip(*key) {
                    *sum += e * v;
                }
            }
            sums.iter().map(|s| s / total).collect()
        }
        Weigh::Blocks => {
            // As the definition fixes them: scores, the largest and each `e` in `f32`, `e` rounded to `bf16`; the sums wider.
            #[expect(clippy::cast_possible_truncation, reason = "rounded to f32")]
            let single = |v: f64| v as f32;
            let (mut m, mut total) = (-1e30_f32, 0.0);
            for block in slots.chunks(BLOCK) {
                let scores: Vec<(f32, &[f64])> = (block.iter().flatten())
                    .map(|k| (single(score(k)), *k))
                    .collect();
                if scores.is_empty() {
                    continue;
                }
                let top = scores.iter().map(|s| s.0).fold(m, f32::max);
                let a = f64::from((m - top).exp());
                total *= a;
                for sum in &mut sums {
                    *sum *= a;
                }
                for (s, key) in &scores {
                    let e = (s - top).exp();
                    total += f64::from(e);
                    let rounded = f64::from(bf16::from_f32(e).to_f32());
                    for (sum, v) in sums.iter_mut().zip(*key) {
                        *sum += rounded * v;
                    }
                }
                m = top;
            }
            total += f64::from((single(sink) - m).exp());
            sums.iter().map(|s| s / total).collect()
        }
    }
}

/// A step of `dtype` at `value`: the distance to the next value of its type.
fn step(dtype: DType, value: f64) -> f64 {
    let bits = match dtype {
        DType::BF16 => 8,
        _ => 24,
    };
    let exponent = value.abs().max(f64::MIN_POSITIVE).log2().floor();
    2_f64.powf(exponent + 1.0 - f64::from(bits))
}

/// Terms a check computes, about: of large cases, every row's heads at a stride.
const CHECKED: usize = 100_000_000;

/// The bound of `Blocks`, frozen on draws of their own (seed 21, 1 and 64 rows): the share of values more than a step from the
/// definition, where a score's other order of adding rounds an `e` the other way. Reads by blocks were 1.5 to 2.9 · 10^-4 from it,
/// `Wide`'s 0.12. The most steps of a value doesn't tell them apart: one weight rounded the other way beside an output near zero is
/// worth up to 2^8 steps, so it grows with the values checked.
const BLOCKS_SHARE: f64 = 1e-3;

/// Checks the kept outputs: each must be `[rows, heads · dim]` of the activations' type, each value compared with its definition in `f64`
/// (`Blocks`' running sums in `f32`, as the definition fixes them) in steps of its type, beside `2^-16` of the head's largest (sums of
/// `f32`): every head of small cases, and of large ones those at a stride. `Wide` is right within `limit` steps; `Blocks` within its
/// frozen share of values past one step. The distance is the most steps of a value.
pub fn check(
    case: &Case,
    folder: &Path,
    outputs: &[rheon_bench::protocol::Output],
    limit: f64,
) -> Result<Verdict> {
    let x = inputs(case, folder)?;
    let dtype = case.activations.dtype();
    let reads = case.window + if case.entries > 0 { case.topk } else { 0 };
    let pairs = case.rows * case.heads;
    let stride = (pairs * reads * case.dim / CHECKED).max(1);
    let (mut worst, mut beyond, mut values, mut unnumbered) = (0.0_f64, 0_usize, 0_usize, 0_usize);
    for output in outputs {
        let file = open(&output.file)?;
        let view = file.get("y").ok_or_else(|| Error::new("no y"))?;
        let width = case.heads * case.dim;
        if view.desc().dtype != dtype || view.desc().shape != [case.rows, width] {
            return Ok(Verdict {
                right: false,
                distance: None,
                notes: format!(
                    "sample {}: y of {:?} {:?}",
                    output.id,
                    view.desc().dtype,
                    view.desc().shape
                ),
            });
        }
        let got = floats(dtype, view.bytes())?;
        // Every value, not only those checked against the definition.
        unnumbered += got.iter().filter(|v| !v.is_finite()).count();
        for pair in (0..pairs).step_by(stride) {
            let (row, head) = (pair / case.heads, pair % case.heads);
            let want = read(case, &x, (output.id % BATCHES, row, head));
            let most = want.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
            let own = &got[row * width + head * case.dim..][..case.dim];
            for (g, w) in own.iter().zip(&want) {
                let allowed = step(dtype, *w) + most * 2_f64.powi(-16);
                let steps = if g.is_finite() {
                    (g - w).abs() / allowed
                } else {
                    f64::INFINITY
                };
                worst = worst.max(steps);
                beyond += usize::from(steps > 1.0);
                values += 1;
            }
        }
    }
    #[expect(clippy::cast_precision_loss, reason = "a share")]
    let share = beyond as f64 / values.max(1) as f64;
    // Inputs are finite, and so is every answer: one that isn't fails, whatever the share.
    let right = values > 0
        && unnumbered == 0
        && match case.weighting {
            Weigh::Wide => worst <= limit,
            Weigh::Blocks => share <= BLOCKS_SHARE,
        };
    Ok(Verdict {
        right,
        distance: Some(worst),
        notes: format!(
            "most steps of a value from its definition: {worst:.3}; beyond one step: {beyond} of {values} ({share:.2e}); not \
             numbers: {unnumbered}"
        ),
    })
}
