//! Guesses of what a model will ask for next.
//!
//! [`Lookahead`] guesses later layers' experts with their own routers, on the rows an earlier layer's router saw, and asks a store
//! for them as guesses, held until their layer asks for its own. See plan 7.

#![forbid(unsafe_code)]

use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{
        Arc, Mutex, PoisonError,
        atomic::{AtomicU64, Ordering},
        mpsc,
    },
    thread,
};

use half::{bf16, f16};
use rheon_core::{
    Backend, Completion as _, DType, Error, ExpertKey, ExpertStore, Guesses, Lease, Priority,
    Result, Routing,
};

/// How many layers ahead guesses are measured: [`Far::measure`].
pub const MEASURED: usize = 4;

/// The most rows of a step that is measured: a decoded token and its check.
const DECODED: usize = 2;

/// A layer's router, as a sigmoid of each expert's product with a row, plus its bias.
#[derive(Clone, Debug)]
pub struct Gate {
    /// A row of `width` per expert.
    weight: Vec<f32>,
    bias: Vec<f32>,
    width: usize,
}

impl Gate {
    /// A router of `bias.len()` experts, each with a row of `weight`.
    pub fn new(weight: Vec<f32>, bias: Vec<f32>) -> Result<Self> {
        let width = weight.len() / bias.len().max(1);
        if bias.is_empty() || width == 0 || width * bias.len() != weight.len() {
            return Err(Error::Shape(format!(
                "a router of {} weights for {} experts",
                weight.len(),
                bias.len()
            )));
        }
        Ok(Self {
            weight,
            bias,
            width,
        })
    }

    /// How many experts it ranks.
    pub fn experts(&self) -> usize {
        self.bias.len()
    }

    /// The experts that `row` ranks first, best first: at most `count`. None for a row of another width.
    pub fn best(&self, row: &[f32], count: usize) -> Vec<u16> {
        if row.len() != self.width {
            return Vec::new();
        }
        let rows = self.weight.chunks_exact(self.width).zip(&self.bias);
        let scores = rows.map(|(weights, bias)| {
            // In parts that the compiler can add side by side.
            let mut sums = [0.0_f32; 16];
            let (whole, rest) = weights.as_chunks::<16>();
            let (rows, tail) = row.as_chunks::<16>();
            for (a, b) in whole.iter().zip(rows) {
                for i in 0..16 {
                    sums[i] += a[i] * b[i];
                }
            }
            let tail: f32 = rest.iter().zip(tail).map(|(a, b)| a * b).sum();
            let logit = sums.iter().sum::<f32>() + tail;
            1.0 / (1.0 + (-logit).exp()) + bias
        });
        let mut ranked: Vec<(f32, u16)> = scores.zip(0..=u16::MAX).collect();
        let count = count.min(ranked.len());
        if count < ranked.len() {
            ranked.select_nth_unstable_by(count, |a, b| b.0.total_cmp(&a.0));
        }
        let best = &mut ranked[..count];
        best.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
        best.iter().map(|&(_, id)| id).collect()
    }
}

/// What to guess: for each later layer, how many experts (the next layer's first), and from which rows.
#[derive(Clone, Debug)]
pub struct Far {
    /// Experts guessed for the next layers, in order: for a step, or for each of its rows if `per_row`.
    pub counts: Vec<usize>,
    /// Whether each row of a step guessed from gets the counts, rather than all of them together.
    pub per_row: bool,
    /// Whether every row of a step is guessed from, in turns, or only the first.
    pub every_row: bool,
    /// Rows from which a step asks for all of the next layer's experts instead: a prompt's.
    pub many: usize,
    /// Whether a guess that comes once its layer has asked for its own is held anyway, as the trial does, until the next layer asks;
    /// else it is let go at once.
    pub keep_late: bool,
    /// If set, how many experts a row picks: in decoded steps, each row's that many best of all experts, from 1 to [`MEASURED`]
    /// layers ahead, are measured against what the same row of that layer picks ([`Lookahead::accuracy`]), apart from what is
    /// guessed. On the rank that routes; steps of at least `many` rows aren't measured.
    pub measure: Option<usize>,
}

/// How many experts to guess of `experts`: `count`, for each of `rows` if `per_row`.
fn budget(count: usize, (rows, per_row): (usize, bool), experts: usize) -> usize {
    let all = if per_row {
        count.saturating_mul(rows)
    } else {
        count
    };
    all.min(experts)
}

/// Up to `count` of `lists`' items without repeats: each list's first, then each one's second, and so on.
fn in_turns(lists: &[Vec<u16>], count: usize) -> Vec<u16> {
    let mut ids = Vec::with_capacity(count);
    let longest = lists.iter().map(Vec::len).max().unwrap_or(0);
    for rank in 0..longest {
        for id in lists.iter().filter_map(|list| list.get(rank)) {
            if ids.len() < count && !ids.contains(id) {
                ids.push(*id);
            }
        }
    }
    ids
}

/// The rows a layer's router saw, as they were, in which step: converted on the guesser's thread. The first `guessed` are guessed
/// from; all of them are measured, if `measured`.
struct Saw {
    layer: u16,
    step: u64,
    guessed: usize,
    measured: bool,
    x: Vec<u8>,
    dtype: DType,
    rows: usize,
}

/// What the guesser's thread hears, in order: so a layer's picks come after every guess of it, and a reading of the measures after
/// everything before it.
enum Heard {
    Saw(Saw),
    /// The experts each row of a layer picked in a step.
    Picked {
        layer: u16,
        step: u64,
        rows: Vec<Vec<u16>>,
    },
    /// Where to send what was measured.
    Read(mpsc::Sender<Accuracy>),
}

/// For each layer, and each distance from 1 to [`MEASURED`] layers ahead: of each row's picks, those that were among that row's
/// measured best, and all of them; then the same over the step, without repeats.
pub type Accuracy = BTreeMap<u16, [[u64; 4]; MEASURED]>;

/// What guesses pin until their layers ask for their own, and how they went.
struct Held<B: Backend> {
    pinned: Mutex<Pinned<B>>,
    /// Guessed, those that weren't loaded yet when asked for.
    counts: [AtomicU64; 2],
}

/// Guesses' leases by layer, and where the steps are: a layer that asks for no later one than the last begins a step.
struct Pinned<B: Backend> {
    leases: BTreeMap<u16, Vec<Lease<B>>>,
    step: u64,
    asked: Option<u16>,
    /// Let go of for what needs their room: no guesses until the next layer asks.
    paused: bool,
}

impl<B: Backend> Pinned<B> {
    /// The step that `layer` asks in, if it asks next.
    fn step_of(&self, layer: u16) -> u64 {
        self.step + u64::from(self.asked.is_some_and(|asked| layer <= asked))
    }
}

/// Guesses later layers' experts of a rank, on a thread of its own, and asks its store for them.
pub struct Lookahead<B: Backend, S> {
    saw: Mutex<mpsc::Sender<Heard>>,
    held: Arc<Held<B>>,
    store: Arc<S>,
    far: Far,
    /// Each layer that can be guessed, and the experts of it that this rank runs, by ascending number.
    own: Arc<BTreeMap<u16, Vec<u16>>>,
}

impl<B, S> Lookahead<B, S>
where
    B: Backend,
    S: ExpertStore<B> + Send + Sync + 'static,
{
    /// Guesses for `store` with `gates`, the routers of the layers that can be guessed, of the experts that `owns` says this rank runs.
    pub fn new(
        store: Arc<S>,
        gates: BTreeMap<u16, Gate>,
        far: Far,
        owns: impl Fn(ExpertKey) -> bool,
    ) -> Result<Self> {
        let own: BTreeMap<u16, Vec<u16>> = (gates.iter())
            .map(|(&layer, gate)| {
                let experts = (0..gate.bias.len()).map(|expert| {
                    u16::try_from(expert).map_err(|_| Error::Shape("too many experts".into()))
                });
                let experts = experts.collect::<Result<Vec<_>>>()?;
                let mine = experts
                    .into_iter()
                    .filter(|&expert| owns(ExpertKey { layer, expert }));
                Ok((layer, mine.collect()))
            })
            .collect::<Result<_>>()?;
        let own = Arc::new(own);
        let held = Arc::new(Held {
            pinned: Mutex::new(Pinned {
                leases: BTreeMap::new(),
                step: 0,
                asked: None,
                paused: false,
            }),
            counts: Default::default(),
        });
        let (saw, seen) = mpsc::channel::<Heard>();
        let (out, asked, mine, counts, keep, per_row, measure) = (
            Arc::clone(&held),
            Arc::clone(&store),
            Arc::clone(&own),
            far.counts.clone(),
            far.keep_late,
            far.per_row,
            far.measure,
        );
        thread::Builder::new()
            .name("guess experts".into())
            .spawn(move || {
                let (mut measured, mut accuracy) = (Measured::default(), Accuracy::new());
                for heard in seen {
                    let saw = match heard {
                        Heard::Saw(saw) => saw,
                        Heard::Picked { layer, step, rows } => {
                            measured.score((layer, step), &rows, &mut accuracy);
                            continue;
                        }
                        Heard::Read(to) => {
                            drop(to.send(accuracy.clone()));
                            continue;
                        }
                    };
                    let Some(rows) = rows_of(&saw.x, saw.dtype, saw.rows) else {
                        continue;
                    };
                    if let Some(each) = measure.filter(|_| saw.measured) {
                        measured.guess((saw.layer, saw.step), &gates, (&rows, each));
                    }
                    let rows = &rows[..saw.guessed.min(rows.len())];
                    let Some(next) = saw.layer.checked_add(1) else {
                        continue;
                    };
                    let later = (next..=u16::MAX).zip(&counts);
                    for (target, &count) in later {
                        let (Some(gate), Some(own)) = (gates.get(&target), mine.get(&target))
                        else {
                            break;
                        };
                        let lists: Vec<_> = rows.iter().map(|row| gate.best(row, count)).collect();
                        let all = budget(count, (rows.len(), per_row), gate.experts());
                        let mut ids = in_turns(&lists, all);
                        ids.retain(|expert| own.binary_search(expert).is_ok());
                        guess(&*asked, &out, (target, saw.step, keep), &ids);
                    }
                }
            })
            .map_err(|e| Error::Backend(e.to_string()))?;
        Ok(Self {
            saw: Mutex::new(saw),
            held,
            store,
            far,
            own,
        })
    }

    /// What was measured, if [`Far::measure`] is set, once the guesser's thread has dealt with everything before.
    pub fn accuracy(&self) -> Accuracy {
        if self.far.measure.is_none() {
            return Accuracy::new();
        }
        let (to, from) = mpsc::channel();
        let sender = self.saw.lock().unwrap_or_else(PoisonError::into_inner);
        let sent = sender.send(Heard::Read(to));
        drop(sender);
        sent.ok()
            .and_then(|()| from.recv().ok())
            .unwrap_or_default()
    }

    /// How many experts were guessed, and how many of them weren't loaded yet.
    pub fn counts(&self) -> [u64; 2] {
        self.held
            .counts
            .each_ref()
            .map(|n| n.load(Ordering::Relaxed))
    }
}

/// The guesses measured, on the guesser's thread, by layer and step, at each distance: each row's best, by number. Kept until the
/// layer's picks score them.
#[derive(Default)]
struct Measured(BTreeMap<(u16, u64), [Option<Best>; MEASURED]>);

/// Each row's best experts, by number.
type Best = Vec<Vec<u16>>;

impl Measured {
    /// Each row's `each` best of the next layers' experts, from what `layer` saw in `step`.
    fn guess(
        &mut self,
        (layer, step): (u16, u64),
        gates: &BTreeMap<u16, Gate>,
        (rows, each): (&[Vec<f32>], usize),
    ) {
        for (at, ahead) in (1..=MEASURED).enumerate() {
            let Some(target) = u16::try_from(ahead).ok().and_then(|n| layer.checked_add(n)) else {
                break;
            };
            let Some(gate) = gates.get(&target) else {
                break;
            };
            let best = |row: &Vec<f32>| {
                let mut ids = gate.best(row, each);
                ids.sort_unstable();
                ids
            };
            self.0.entry((target, step)).or_default()[at] = Some(rows.iter().map(best).collect());
        }
    }

    /// Scores what was measured of `layer` in `step` against what each of its `rows` picked, into `accuracy`; forgets earlier
    /// steps.
    fn score(&mut self, (layer, step): (u16, u64), rows: &[Vec<u16>], accuracy: &mut Accuracy) {
        self.0.retain(|&(_, at), _| at >= step);
        let Some(guessed) = self.0.remove(&(layer, step)) else {
            return;
        };
        let counts = accuracy.entry(layer).or_default();
        for (count, best) in counts.iter_mut().zip(&guessed) {
            let Some(best) = best else {
                continue;
            };
            for (picked, best) in rows.iter().zip(best) {
                count[0] += picked
                    .iter()
                    .filter(|id| best.binary_search(id).is_ok())
                    .count() as u64;
                count[1] += picked.len() as u64;
            }
            let all: BTreeSet<u16> = best.iter().flatten().copied().collect();
            let picked: BTreeSet<u16> = rows.iter().flatten().copied().collect();
            count[2] += picked.intersection(&all).count() as u64;
            count[3] += picked.len() as u64;
        }
    }
}

/// Asks `store` for `ids` of `layer` as guesses, and holds them in `held` until the layer asks for its own. One that comes late (the
/// layer has asked already, or the guess was of an earlier step) is held only if `keep_late`.
fn guess<B: Backend, S: ExpertStore<B>>(
    store: &S,
    held: &Held<B>,
    (layer, step, keep_late): (u16, u64, bool),
    ids: &[u16],
) {
    // None while what is needed takes their room.
    if (held.pinned.lock().unwrap_or_else(PoisonError::into_inner)).paused {
        return;
    }
    let Ok(leases) = store.request(layer, ids, Priority::Prefetch) else {
        return;
    };
    let new = leases
        .iter()
        .filter(|lease| lease.loaded().poll().is_none());
    held.counts[1].fetch_add(new.count() as u64, Ordering::Relaxed);
    held.counts[0].fetch_add(leases.len() as u64, Ordering::Relaxed);
    let mut pinned = held.pinned.lock().unwrap_or_else(PoisonError::into_inner);
    // Let go of meanwhile for what is needed: dropped now, so that their room is free.
    if pinned.paused {
        return;
    }
    let late = pinned.step != step || pinned.asked.is_some_and(|asked| layer <= asked);
    if keep_late || !late {
        pinned.leases.insert(layer, leases);
    }
}

/// The `rows` rows of `x`, of `dtype`, as `f32`.
fn rows_of(x: &[u8], dtype: DType, rows: usize) -> Option<Vec<Vec<f32>>> {
    let size = dtype.size_bytes();
    let value: fn(&[u8]) -> f32 = match dtype {
        DType::F32 => |v| f32::from_le_bytes([v[0], v[1], v[2], v[3]]),
        DType::BF16 => |v| bf16::from_le_bytes([v[0], v[1]]).to_f32(),
        DType::F16 => |v| f16::from_le_bytes([v[0], v[1]]).to_f32(),
        _ => return None,
    };
    let width = x.len().checked_div(rows).filter(|&width| width > 0)?;
    let row = |bytes: &[u8]| bytes.chunks_exact(size).map(value).collect();
    Some(x.chunks_exact(width).map(row).collect())
}

impl<B, S> Guesses for Lookahead<B, S>
where
    B: Backend,
    S: ExpertStore<B> + Send + Sync + 'static,
{
    fn holds(&self, key: ExpertKey) -> bool {
        let pinned = (self.held.pinned.lock()).unwrap_or_else(PoisonError::into_inner);
        let leases = pinned.leases.get(&key.layer).into_iter().flatten();
        leases.into_iter().any(|lease| lease.key() == key)
    }

    fn let_go(&self) {
        let mut pinned = (self.held.pinned.lock()).unwrap_or_else(PoisonError::into_inner);
        pinned.leases.clear();
        pinned.paused = true;
    }

    fn asked(&self, layer: u16) {
        let mut pinned = (self.held.pinned.lock()).unwrap_or_else(PoisonError::into_inner);
        pinned.step = pinned.step_of(layer);
        pinned.asked = Some(layer);
        pinned.paused = false;
        pinned.leases.retain(|&guessed, _| guessed > layer);
    }

    fn saw(&self, layer: u16, x: &[u8], dtype: DType, rows: usize) {
        let step = (self
            .held
            .pinned
            .lock()
            .unwrap_or_else(PoisonError::into_inner))
        .step;
        if rows >= self.far.many {
            // A prompt: the next layer wants most of its experts. Not the extra layer's, which has no router here.
            if let Some((next, own)) = layer
                .checked_add(1)
                .and_then(|next| Some((next, self.own.get(&next)?)))
            {
                guess(&*self.store, &self.held, (next, step, true), own);
            }
            return;
        }
        // Nothing to guess after the last layer that has a router.
        if !layer
            .checked_add(1)
            .is_some_and(|next| self.own.contains_key(&next))
        {
            return;
        }
        // Only the rows guessed from, or measured, are copied; the thread converts them.
        let guessed = if self.far.every_row { rows } else { 1 };
        let measured = self.far.measure.is_some() && rows <= DECODED;
        let used = if measured { rows } else { guessed };
        let Some(width) = x.len().checked_div(rows).filter(|&width| width > 0) else {
            return;
        };
        let x = x[..width * used].to_vec();
        let saw = Saw {
            layer,
            step,
            guessed,
            measured,
            x,
            dtype,
            rows: used,
        };
        let sender = self.saw.lock().unwrap_or_else(PoisonError::into_inner);
        // Without the thread there are no guesses.
        drop(sender.send(Heard::Saw(saw)));
    }

    fn picked(&self, layer: u16, route: &Routing) {
        if self.far.measure.is_none() || route.rows.len() > DECODED {
            return;
        }
        // The layer hasn't asked yet: the step it asks in.
        let step = (self.held.pinned.lock())
            .unwrap_or_else(PoisonError::into_inner)
            .step_of(layer);
        let rows = route.rows.iter().map(|row| row.ids.clone()).collect();
        let sender = self.saw.lock().unwrap_or_else(PoisonError::into_inner);
        drop(sender.send(Heard::Picked { layer, step, rows }));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_gate_ranks_by_its_score_and_bias() {
        // Three experts on rows of two: the second scores highest, the third's bias lifts it above the first.
        let gate = Gate::new(vec![1.0, 0.0, 0.0, 3.0, 0.0, 0.0], vec![0.0, 0.0, 0.3]).unwrap();
        assert_eq!(gate.best(&[1.0, 1.0], 3), [1, 2, 0]);
        assert_eq!(gate.best(&[1.0, 1.0], 1), [1]);
        assert!(Gate::new(vec![1.0; 5], vec![0.0; 2]).is_err());
    }

    #[test]
    fn rows_take_turns() {
        assert_eq!(in_turns(&[vec![4, 1, 2], vec![4, 3]], 3), [4, 1, 3]);
        assert_eq!(in_turns(&[vec![5, 6]], 5), [5, 6]);
    }

    #[test]
    fn each_row_is_measured_against_its_own_picks() {
        // Three experts on rows of two: the first row ranks expert 0 best, the second expert 2.
        let gate = || Gate::new(vec![1.0, 0.0, 0.5, 0.5, 0.0, 1.0], vec![0.0; 3]).unwrap();
        let gates = BTreeMap::from([(1, gate()), (2, gate())]);
        let rows = [vec![1.0, 0.0], vec![0.0, 1.0]];
        let mut measured = Measured::default();
        // From an earlier step: forgotten once a later one is scored.
        measured.guess((1, 4), &gates, (&rows, 1));
        measured.guess((0, 5), &gates, (&rows, 1));
        let mut accuracy = Accuracy::new();
        // Each row's best one is 0 and 2: right in turn, then swapped between the rows.
        measured.score((1, 5), &[vec![0], vec![2]], &mut accuracy);
        measured.score((2, 5), &[vec![2], vec![0]], &mut accuracy);
        let none = [0; 4];
        assert_eq!(accuracy[&1], [[2, 2, 2, 2], none, none, none]);
        // Swapped: no row is right, but over the step both are.
        assert_eq!(accuracy[&2], [none, [0, 2, 2, 2], none, none]);
        assert_eq!(measured.0, BTreeMap::new());
    }

    #[test]
    fn each_row_gets_the_counts() {
        // Each row's best two, as a router gives them.
        let lists = [vec![4, 1], vec![4, 3]];
        assert_eq!(in_turns(&lists, budget(2, (2, false), 9)), [4, 1]);
        assert_eq!(in_turns(&lists, budget(2, (2, true), 9)), [4, 1, 3]);
        // No more than the router has, whatever was asked for.
        assert_eq!(budget(usize::MAX, (2, true), 9), 9);
    }
}
