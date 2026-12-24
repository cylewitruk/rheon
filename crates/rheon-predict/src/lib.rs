//! Guesses of what a model will ask for next.
//!
//! [`Lookahead`] guesses later layers' experts with their own routers, on the rows an earlier layer's router saw, and asks a store
//! for them as guesses, held until their layer asks for its own. Each router ranks as the model's route does ([`Gate`]).

#![forbid(unsafe_code)]

#[cfg(feature = "testing")]
pub mod testing;

use std::{
    collections::{BTreeMap, BTreeSet},
    marker::PhantomData,
    sync::{
        Arc, Mutex, PoisonError,
        atomic::{AtomicU64, Ordering},
        mpsc,
    },
    thread,
};

use half::{bf16, f16};
use rheon_core::{
    Activations, Backend, Completion as _, DType, Error, ExpertKey, ExpertStore, Guesses, Lease,
    Need, Observing, Priority, Result, Routing,
};
use rheon_layers::moe::{Pick, Score};

/// Router weights and lookahead configuration.
#[derive(Debug, thiserror::Error)]
pub enum PredictionError {
    /// The gate cannot be divided into expert rows.
    #[error("a router of {weights} weights for {experts} experts")]
    Gate {
        /// Weight count.
        weights: usize,
        /// Expert count.
        experts: usize,
    },
    /// The expert index space is exhausted.
    #[error("layer {layer} has {experts} experts, exceeding the expert index space")]
    Experts {
        /// Layer index.
        layer: u16,
        /// Expert count.
        experts: usize,
    },
    /// The guesser cannot read this row type.
    #[error("layer {layer}'s router reads rows of {dtype:?}, which a guesser doesn't read")]
    RouterType {
        /// Layer index.
        layer: u16,
        /// Element type.
        dtype: DType,
    },
    /// The target gate and predicting router have different widths.
    #[error(
        "layer {target}'s gate scores rows of {width} values, and layer {layer}'s router reads rows of {actual}"
    )]
    Width {
        /// Predicted layer.
        target: u16,
        /// Row width.
        width: usize,
        /// Layer index.
        layer: u16,
        /// Observed value.
        actual: usize,
    },
}

/// How many layers ahead guesses are measured: [`Far::measure`].
pub const MEASURED: usize = 4;

/// The most rows of a step that is measured: a decoded token and its check.
const DECODED: usize = 2;

/// A layer's router on the host, ranking a row's experts as the model's route does: each logit rounded to the logits' type, then
/// scored by `S` and picked by `P`, every expert eligible. A route by token isn't guessed: it knows no token.
pub struct Gate<S, P: Pick> {
    /// A row of `width` per expert.
    weight: Vec<f32>,
    experts: usize,
    width: usize,
    /// The logits' type.
    logits: DType,
    /// What the picks depend on, as the route has it.
    pick: P::Weights,
    score: PhantomData<fn() -> S>,
}

impl<S: Score, P: Pick> Gate<S, P> {
    /// A router of `experts` experts, each with a row of `weight`, whose logits are of type `logits`, picking by `pick`.
    pub fn new(weight: Vec<f32>, experts: usize, logits: DType, pick: P::Weights) -> Result<Self> {
        let width = weight.len().checked_div(experts).unwrap_or(0);
        if width == 0 || width * experts != weight.len() {
            return Err(Error::mismatch(PredictionError::Gate {
                weights: weight.len(),
                experts,
            }));
        }
        Ok(Self {
            weight,
            experts,
            width,
            logits,
            pick,
            score: PhantomData,
        })
    }

    /// How many experts it ranks.
    pub const fn experts(&self) -> usize {
        self.experts
    }

    /// The width of the rows it ranks.
    pub const fn width(&self) -> usize {
        self.width
    }

    /// The experts that `row` ranks first, best first: at most `count`. None for a row of another width, or a route by token.
    pub fn best(&self, row: &[f32], count: usize) -> Vec<u16> {
        if count == 0 || row.len() != self.width || P::TOKENS {
            return Vec::new();
        }
        let mut scores: Vec<f32> = (self.weight.chunks_exact(self.width))
            .map(|weights| self.logits.round(dot(weights, row)))
            .collect();
        S::score(self.logits, &mut scores);
        let picked = P::pick(&self.pick, count, &scores, |_| true, None);
        let ids = picked.unwrap_or_default().into_iter();
        ids.filter_map(|id| u16::try_from(id).ok()).collect()
    }
}

/// `a · b`, in parts that the compiler can add side by side.
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut sums = [0.0_f32; 16];
    let (whole, rest) = a.as_chunks::<16>();
    let (rows, tail) = b.as_chunks::<16>();
    for (a, b) in whole.iter().zip(rows) {
        for i in 0..16 {
            sums[i] += a[i] * b[i];
        }
    }
    let tail: f32 = rest.iter().zip(tail).map(|(a, b)| a * b).sum();
    sums.iter().sum::<f32>() + tail
}

/// The order in which a step runs layers of experts, by which a guesser counts how far ahead a layer is: by rising number unless it is
/// listed ([`listed`](Self::listed)).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Order(Places);

/// Where each layer runs in an [`Order`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
enum Places {
    /// By rising number, each number a place, whether a layer of that number has experts or not.
    #[default]
    Numeric,
    /// The layers in order, and each one's place among them.
    Listed(Vec<u16>, BTreeMap<u16, usize>),
}

impl Order {
    /// By rising number, each number a place.
    pub const fn numeric() -> Self {
        Self(Places::Numeric)
    }

    /// As `layers` lists them: each layer's place is its own in the list, whatever the numbers. A layer listed twice runs at its first
    /// place.
    pub fn listed(layers: Vec<u16>) -> Self {
        let mut places = BTreeMap::new();
        for (place, &layer) in layers.iter().enumerate() {
            places.entry(layer).or_insert(place);
        }
        Self(Places::Listed(layers, places))
    }

    /// The place of `layer`, if it has one.
    fn place(&self, layer: u16) -> Option<usize> {
        match &self.0 {
            Places::Numeric => Some(usize::from(layer)),
            Places::Listed(_, places) => places.get(&layer).copied(),
        }
    }

    /// The layer `n` places after `layer`, if there is one.
    fn ahead(&self, layer: u16, n: usize) -> Option<u16> {
        match &self.0 {
            Places::Numeric => layer.checked_add(u16::try_from(n).ok()?),
            Places::Listed(layers, _) => layers.get(self.place(layer)?.checked_add(n)?).copied(),
        }
    }

    /// Whether `layer` runs after `other` in a step.
    fn after(&self, layer: u16, other: u16) -> bool {
        matches!((self.place(layer), self.place(other)), (Some(at), Some(before)) if at > before)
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

impl Far {
    /// Whether the layer `n` ahead is guessed: one of `counts` names it, with experts to guess.
    pub fn guessed(&self, n: usize) -> bool {
        let count = n.checked_sub(1).and_then(|at| self.counts.get(at));
        count.is_some_and(|&count| count > 0)
    }

    /// Whether the layer `n` ahead is measured, in steps that are.
    pub fn measured(&self, n: usize) -> bool {
        self.measure.is_some() && (1..=MEASURED).contains(&n)
    }

    /// How far ahead a step that isn't a prompt scores later layers' gates, in some step: those guessed or measured. A prompt
    /// scores none, and with `many` of at most one every step is one.
    fn scored(&self) -> impl Iterator<Item = usize> + '_ {
        let furthest = if self.many <= 1 {
            0
        } else {
            let measured = if self.measure.is_some() { MEASURED } else { 0 };
            self.counts.len().max(measured)
        };
        (1..=furthest).filter(|&n| self.guessed(n) || self.measured(n))
    }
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

/// What guesses pin until their layers ask for their own, how they went, and the order in which layers ask.
struct Held<B: Backend> {
    pinned: Mutex<Pinned<B>>,
    /// Guessed, those that weren't loaded yet when asked for.
    counts: [AtomicU64; 2],
    order: Order,
}

/// Guesses' leases by layer, and where the steps are: a layer that runs no later than the last that asked begins a step.
struct Pinned<B: Backend> {
    leases: BTreeMap<u16, Vec<Lease<B>>>,
    step: u64,
    asked: Option<u16>,
    /// Let go of for what needs their room: no guesses until the next layer asks.
    paused: bool,
}

impl<B: Backend> Pinned<B> {
    /// The step that `layer` asks in, if it asks next, steps running layers in `order`.
    fn step_of(&self, order: &Order, layer: u16) -> u64 {
        let begins = self.asked.is_some_and(|asked| !order.after(layer, asked));
        self.step + u64::from(begins)
    }
}

/// Guesses later layers' experts of a rank, on a thread of its own, and asks its store for them.
pub struct Lookahead<B: Backend, S> {
    /// To the guesser's thread; none once it is let go of.
    saw: Mutex<Option<mpsc::Sender<Heard>>>,
    /// The guesser's thread, joined when the guesser is dropped, so that nothing it asks the store comes after.
    thread: Option<thread::JoinHandle<()>>,
    held: Arc<Held<B>>,
    store: Arc<S>,
    far: Far,
    /// Each layer that can be guessed, and the experts of it that this rank runs, by ascending number.
    own: Arc<BTreeMap<u16, Vec<u16>>>,
    /// The width of the rows each of those layers' gate ranks.
    widths: BTreeMap<u16, usize>,
}

impl<B, S> Lookahead<B, S>
where
    B: Backend,
    S: ExpertStore<B> + Send + Sync + 'static,
{
    /// Guesses for `store` with `gates`, the routers of the layers that can be guessed, of the experts that `owns` says this rank runs,
    /// layers running by rising number. Routers by token guess nothing, as a guesser knows no token.
    pub fn new<R: Score, P: Pick>(
        store: Arc<S>,
        gates: BTreeMap<u16, Gate<R, P>>,
        far: Far,
        owns: impl Fn(ExpertKey) -> bool,
    ) -> Result<Self> {
        Self::in_order(store, gates, far, owns, Order::numeric())
    }

    /// The same, layers running in `order`: how far ahead a layer is, and where a step begins, go by it.
    pub fn in_order<R: Score, P: Pick>(
        store: Arc<S>,
        gates: BTreeMap<u16, Gate<R, P>>,
        far: Far,
        owns: impl Fn(ExpertKey) -> bool,
        order: Order,
    ) -> Result<Self> {
        let gates = if P::TOKENS { BTreeMap::new() } else { gates };
        let own: BTreeMap<u16, Vec<u16>> = (gates.iter())
            .map(|(&layer, gate)| {
                let experts = (0..gate.experts()).map(|expert| {
                    u16::try_from(expert).map_err(|_| {
                        Error::mismatch(PredictionError::Experts {
                            layer,
                            experts: gate.experts(),
                        })
                    })
                });
                let experts = experts.collect::<Result<Vec<_>>>()?;
                let mine = experts
                    .into_iter()
                    .filter(|&expert| owns(ExpertKey { layer, expert }));
                Ok((layer, mine.collect()))
            })
            .collect::<Result<_>>()?;
        let own = Arc::new(own);
        // Kept before the gates go to the thread, to check rows against.
        let widths = (gates.iter())
            .map(|(&layer, gate)| (layer, gate.width()))
            .collect();
        let held = Arc::new(Held {
            pinned: Mutex::new(Pinned {
                leases: BTreeMap::new(),
                step: 0,
                asked: None,
                paused: false,
            }),
            counts: Default::default(),
            order,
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
        let thread = thread::Builder::new()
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
                        let guessed = (saw.layer, saw.step);
                        measured.guess(&out.order, guessed, &gates, (&rows, each));
                    }
                    let rows = &rows[..saw.guessed.min(rows.len())];
                    let later = (1..).map_while(|n| out.order.ahead(saw.layer, n));
                    let later = later.zip(&counts);
                    for (target, &count) in later {
                        // Nothing asked for: guesses held for that layer stay.
                        if count == 0 {
                            continue;
                        }
                        // A layer that can't be guessed is passed over; those after it still are.
                        let (Some(gate), Some(own)) = (gates.get(&target), mine.get(&target))
                        else {
                            continue;
                        };
                        let lists: Vec<_> = rows.iter().map(|row| gate.best(row, count)).collect();
                        let all = budget(count, (rows.len(), per_row), gate.experts());
                        let mut ids = in_turns(&lists, all);
                        ids.retain(|expert| own.binary_search(expert).is_ok());
                        // Nothing of this rank's: guesses held for that layer stay.
                        if ids.is_empty() {
                            continue;
                        }
                        guess(&*asked, &out, (target, saw.step, keep), &ids);
                    }
                }
            })?;
        Ok(Self {
            saw: Mutex::new(Some(saw)),
            thread: Some(thread),
            held,
            store,
            far,
            own,
            widths,
        })
    }

    /// What was measured, if [`Far::measure`] is set, once the guesser's thread has dealt with everything before: after it,
    /// [`counts`](Self::counts) holds at least what was guessed of that.
    pub fn accuracy(&self) -> Accuracy {
        let (to, from) = mpsc::channel();
        let sender = self.saw.lock().unwrap_or_else(PoisonError::into_inner);
        let sent = sender.as_ref().map(|sender| sender.send(Heard::Read(to)));
        drop(sender);
        let sent = sent.unwrap_or(Ok(()));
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
    /// Each row's `each` best of the next layers' experts, in `order`, from what `layer` saw in `step`.
    fn guess<R: Score, P: Pick>(
        &mut self,
        order: &Order,
        (layer, step): (u16, u64),
        gates: &BTreeMap<u16, Gate<R, P>>,
        (rows, each): (&[Vec<f32>], usize),
    ) {
        for (at, ahead) in (1..=MEASURED).enumerate() {
            let Some(target) = order.ahead(layer, ahead) else {
                break;
            };
            let Some(gate) = gates.get(&target) else {
                continue;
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
    let asked = pinned.asked;
    let late = pinned.step != step || asked.is_some_and(|asked| !held.order.after(layer, asked));
    if keep_late || !late {
        pinned.leases.insert(layer, leases);
    }
}

/// Fails unless gates of `widths`, by layer, that `far` scores on rows of `rows` that `layer`'s router read, layers running in `order`,
/// can: rows of a type it reads, of their width.
fn fits(
    far: &Far,
    order: &Order,
    widths: &BTreeMap<u16, usize>,
    layer: u16,
    rows: Activations,
) -> Result<()> {
    let ahead = |n: usize| order.ahead(layer, n);
    let scored = (far.scored()).filter_map(|n| {
        let target = ahead(n)?;
        Some((target, *widths.get(&target)?))
    });
    for (target, width) in scored {
        if !matches!(rows.dtype, DType::F32 | DType::BF16 | DType::F16) {
            return Err(Error::capability(PredictionError::RouterType {
                layer,
                dtype: rows.dtype,
            }));
        }
        if width != rows.width {
            return Err(Error::request(PredictionError::Width {
                target,
                width,
                layer,
                actual: rows.width,
            }));
        }
    }
    Ok(())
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

    /// The rows each layer's router read; and each step's picks, where it measures and they are there.
    fn observing(&self) -> Observing {
        let picks = if self.far.measure.is_some() {
            Need::Optional
        } else {
            Need::No
        };
        Observing {
            router_input: true,
            picks,
        }
    }

    /// Fails unless the rows are of a type it reads and of the width of each gate it would score on them; gates it never scores on
    /// them, such as of a layer guessed for no experts and not measured, aren't held against them.
    fn accepts(&self, layer: u16, rows: Activations) -> Result<()> {
        fits(&self.far, &self.held.order, &self.widths, layer, rows)
    }

    /// Lets go of its guesses of `layer` and of the layers that ran before it.
    fn asked(&self, layer: u16) {
        let order = &self.held.order;
        let mut pinned = (self.held.pinned.lock()).unwrap_or_else(PoisonError::into_inner);
        pinned.step = pinned.step_of(order, layer);
        pinned.asked = Some(layer);
        pinned.paused = false;
        pinned
            .leases
            .retain(|&guessed, _| order.after(guessed, layer));
    }

    fn saw(&self, layer: u16, x: &[u8], dtype: DType, rows: usize) {
        let step = (self
            .held
            .pinned
            .lock()
            .unwrap_or_else(PoisonError::into_inner))
        .step;
        let ahead = |n: usize| self.held.order.ahead(layer, n);
        if rows >= self.far.many {
            // A prompt: the nearest later layer with a router, within reach, wants most of its experts. Not the extra layer's,
            // which has no router here.
            let reach = (1..=self.far.counts.len().max(1)).filter_map(ahead);
            let nearest = reach
                .into_iter()
                .find_map(|target| Some((target, self.own.get(&target)?)));
            if let Some((target, own)) = nearest {
                guess(&*self.store, &self.held, (target, step, true), own);
            }
            return;
        }
        // Nothing to do unless a layer with a router is guessed, or measured, at its distance.
        let measured = self.far.measure.is_some() && rows <= DECODED;
        let used = |n: usize| self.far.guessed(n) || (measured && self.far.measured(n));
        let furthest = self
            .far
            .counts
            .len()
            .max(if measured { MEASURED } else { 0 });
        let reach = (1..=furthest).filter(|&n| used(n)).filter_map(ahead);
        if !reach
            .into_iter()
            .any(|target| self.own.contains_key(&target))
        {
            return;
        }
        // Only the rows guessed from, or measured, are copied; the thread converts them.
        let guessed = if self.far.every_row { rows } else { 1 };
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
        drop(sender.as_ref().map(|sender| sender.send(Heard::Saw(saw))));
    }

    fn picked(&self, layer: u16, route: &Routing) {
        if self.far.measure.is_none() || route.rows.len() > DECODED {
            return;
        }
        // The layer hasn't asked yet: the step it asks in.
        let step = (self.held.pinned.lock())
            .unwrap_or_else(PoisonError::into_inner)
            .step_of(&self.held.order, layer);
        let rows = route.rows.iter().map(|row| row.ids.clone()).collect();
        let sender = self.saw.lock().unwrap_or_else(PoisonError::into_inner);
        drop(
            sender
                .as_ref()
                .map(|sender| sender.send(Heard::Picked { layer, step, rows })),
        );
    }
}

impl<B: Backend, S> Drop for Lookahead<B, S> {
    /// Lets go of the guesser's thread and waits for it: it ends once it has dealt with what it heard.
    fn drop(&mut self) {
        drop((self.saw.get_mut().unwrap_or_else(PoisonError::into_inner)).take());
        if let Some(thread) = self.thread.take() {
            drop(thread.join());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rheon_testing::cause;

    use rheon_layers::moe::{Best, Raw, Sigmoid, Softmax, Table};

    #[test]
    fn a_gate_ranks_by_its_score_and_pick() {
        // Three experts on rows of two: the second scores highest, the third's bias lifts it above the first.
        let weight = vec![1.0, 0.0, 0.0, 3.0, 0.0, 0.0];
        let gate = Gate::<Sigmoid, Best>::new(weight.clone(), 3, DType::F32, vec![0.0, 0.0, 0.3]);
        let gate = gate.unwrap();
        assert_eq!(gate.best(&[1.0, 1.0], 3), [1, 2, 0]);
        assert_eq!(gate.best(&[1.0, 1.0], 1), [1]);
        assert_eq!(gate.best(&[1.0, 1.0], 0), [0_u16; 0]);
        // A softmax ranks by the logits alone: no bias.
        let gate = Gate::<Softmax, Best>::new(weight, 3, DType::F32, Vec::new()).unwrap();
        assert_eq!(gate.best(&[1.0, 1.0], 3), [1, 0, 2]);
        assert!(Gate::<Softmax, Best>::new(vec![1.0; 5], 2, DType::F32, Vec::new()).is_err());
    }

    #[test]
    fn a_gate_ranks_logits_rounded_to_their_type() {
        // 1.0 and 1.001 are one `bf16`: tied, the lower expert goes first, as the route picks.
        let weight = vec![1.0, 1.001, 0.5];
        let row = [1.0];
        let gate = Gate::<Softmax, Best>::new(weight.clone(), 3, DType::BF16, Vec::new()).unwrap();
        let mut scores: Vec<f32> = weight.iter().map(|&w| DType::BF16.round(w)).collect();
        Softmax::score(DType::BF16, &mut scores);
        let want = Best::pick(&Vec::new(), 2, &scores, |_| true, None).unwrap();
        assert_eq!(want, [0, 1]);
        assert_eq!(gate.best(&row, 2), [0, 1]);
        // In `f32` the second is better.
        let wide = Gate::<Softmax, Best>::new(weight, 3, DType::F32, Vec::new()).unwrap();
        assert_eq!(wide.best(&row, 2), [1, 0]);
    }

    #[test]
    fn a_route_by_token_is_not_guessed() {
        let gate =
            Gate::<Raw, Table>::new(vec![1.0, 0.0], 2, DType::F32, Arc::from([0, 1])).unwrap();
        assert_eq!(gate.best(&[1.0], 1), [0_u16; 0]);
    }

    #[test]
    fn rows_take_turns() {
        assert_eq!(in_turns(&[vec![4, 1, 2], vec![4, 3]], 3), [4, 1, 3]);
        assert_eq!(in_turns(&[vec![5, 6]], 5), [5, 6]);
    }

    #[test]
    fn each_row_is_measured_against_its_own_picks() {
        // Three experts on rows of two: the first row ranks expert 0 best, the second expert 2.
        let weight = vec![1.0, 0.0, 0.5, 0.5, 0.0, 1.0];
        let gate =
            || Gate::<Sigmoid, Best>::new(weight.clone(), 3, DType::F32, vec![0.0; 3]).unwrap();
        let gates = BTreeMap::from([(1, gate()), (2, gate())]);
        let rows = [vec![1.0, 0.0], vec![0.0, 1.0]];
        let mut measured = Measured::default();
        // From an earlier step: forgotten once a later one is scored.
        measured.guess(&Order::numeric(), (1, 4), &gates, (&rows, 1));
        measured.guess(&Order::numeric(), (0, 5), &gates, (&rows, 1));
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
    fn measures_and_widths_go_by_the_order_layers_run_in() {
        // Layers run 0, then 3, then 1: from layer 0, layer 3 is one ahead and layer 1 two.
        let order = Order::listed(vec![0, 3, 1]);

        // Measured from layer 0: layer 3's gate at one ahead, layer 1's at two.
        let weight = vec![1.0, 0.0, 0.5, 0.5, 0.0, 1.0];
        let gate =
            || Gate::<Sigmoid, Best>::new(weight.clone(), 3, DType::F32, vec![0.0; 3]).unwrap();
        let gates = BTreeMap::from([(1, gate()), (3, gate())]);
        let rows = [vec![1.0, 0.0]];
        let mut measured = Measured::default();
        measured.guess(&order, (0, 0), &gates, (&rows, 1));
        let at = |layer| measured.0[&(layer, 0)].each_ref().map(Option::is_some);
        assert_eq!(at(3), [true, false, false, false]);
        assert_eq!(at(1), [false, true, false, false]);

        // The gate one ahead of layer 0 is layer 3's, of rows of 4; by number it would be layer 1's, of 8.
        let far = Far {
            counts: vec![2],
            per_row: false,
            every_row: true,
            many: 64,
            keep_late: false,
            measure: None,
        };
        let widths = BTreeMap::from([(1, 8), (3, 4)]);
        let of = |width| Activations {
            dtype: DType::BF16,
            width,
        };
        assert!(fits(&far, &order, &widths, 0, of(4)).is_ok());
        assert!(fits(&far, &order, &widths, 0, of(8)).is_err());
        assert!(fits(&far, &Order::numeric(), &widths, 0, of(8)).is_ok());
    }

    #[test]
    fn rows_are_held_against_the_gates_scored_on_them_and_no_others() {
        let far = |counts: Vec<usize>, measure: Option<usize>, many: usize| Far {
            counts,
            per_row: false,
            every_row: true,
            many,
            keep_late: false,
            measure,
        };
        let rows = |width| Activations {
            dtype: DType::BF16,
            width,
        };
        // Layer 1 scores rows of 8, layer 2 of 4; none of layers 3 and 4.
        let widths = BTreeMap::from([(1, 8), (2, 8), (3, 4)]);

        // Guessed a layer ahead: layer 1, of 8.
        let next = far(vec![2], None, 64);
        assert!(fits(&next, &Order::numeric(), &widths, 0, rows(8)).is_ok());
        assert!(fits(&next, &Order::numeric(), &widths, 0, rows(4)).is_err());

        // Guessed for no experts two layers ahead, and not measured: that gate isn't held against them.
        let none_two_ahead = far(vec![2, 0], None, 64);
        assert!(fits(&none_two_ahead, &Order::numeric(), &widths, 1, rows(8)).is_ok());

        // Measured beyond what is guessed: layer 3, three ahead of 0, is.
        let measured = far(vec![1], Some(2), 64);
        let got = fits(&measured, &Order::numeric(), &widths, 0, rows(8)).unwrap_err();
        std::assert_matches!(
            cause(&got),
            PredictionError::Width {
                target: 3,
                width: 4,
                ..
            }
        );

        // Every step a prompt, which scores no gate.
        assert!(
            fits(
                &far(vec![2], Some(2), 1),
                &Order::numeric(),
                &widths,
                0,
                rows(4)
            )
            .is_ok()
        );

        // A type it doesn't read, where a gate is scored; and none past the last layer.
        let wide = Activations {
            dtype: DType::U8,
            width: 8,
        };
        assert!(fits(&next, &Order::numeric(), &widths, 0, wide).is_err());
        assert!(fits(&next, &Order::numeric(), &widths, u16::MAX, rows(4)).is_ok());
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
