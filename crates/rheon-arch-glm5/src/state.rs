//! Per-sequence state: each layer's recurrent memory or cache.
//!
//! Buffers are never written once their step has published, so checkpoints share them. A step's rows are one segment
//! of each cache.
//!
//! With [guessing](Config::guessing) on, two more states follow the layers': the cache of the layer that guesses, and the row that
//! waits for its next token. That cache has an entry for each pair of a row and the token after it, so it is a row behind while
//! one waits.

use std::{fmt, sync::Arc};

use rheon_core::{
    Backend, BufferId, Commit, DeviceBuffer as _, Error, Result, SequenceState, TensorDesc,
    ir::{Effect, StateUse},
};
use rheon_layers_attn::{CacheRows, IndexState, LatentState, PooledIndex};
use rheon_layers_base::DecideTokens;
use rheon_layers_ssm::DeltaState;
use rheon_states::{Grown, GrownStep, RowTensor};

use crate::{AttentionKind, Config};

/// Rows of a cache, in one buffer.
#[derive(Debug)]
struct Segment<B: Backend> {
    buffer: Arc<B::Buffer>,
    /// The first one kept.
    start: usize,
    rows: usize,
}

impl<B: Backend> Segment<B> {
    fn new(buffer: B::Buffer, rows: usize) -> Self {
        Self {
            buffer: Arc::new(buffer),
            start: 0,
            rows,
        }
    }
}

impl<B: Backend> Clone for Segment<B> {
    fn clone(&self) -> Self {
        Self {
            buffer: Arc::clone(&self.buffer),
            start: self.start,
            rows: self.rows,
        }
    }
}

#[derive(Debug)]
enum Layer<B: Backend> {
    Delta {
        window: Arc<B::Buffer>,
        state: Arc<B::Buffer>,
        /// Which of their slots is kept: a step that wrote one for each row leaves several.
        slot: usize,
    },
    Latent(Caches<B>),
    /// The row, as the head reads it, that waits for the token after it, if one does.
    Waiting(Option<Arc<B::Buffer>>),
}

/// The caches of a layer of latent attention.
#[derive(Debug)]
struct Caches<B: Backend> {
    latents: Grown<B>,
    keys: Vec<Segment<B>>,
    gates: Vec<Segment<B>>,
    pooled: Grown<B>,
}

impl<B: Backend> Clone for Caches<B> {
    fn clone(&self) -> Self {
        Self {
            latents: self.latents.clone(),
            keys: self.keys.clone(),
            gates: self.gates.clone(),
            pooled: self.pooled.clone(),
        }
    }
}

impl<B: Backend> Clone for Layer<B> {
    fn clone(&self) -> Self {
        match self {
            Self::Delta {
                window,
                state,
                slot,
            } => Self::Delta {
                window: Arc::clone(window),
                state: Arc::clone(state),
                slot: *slot,
            },
            Self::Latent(caches) => Self::Latent(caches.clone()),
            Self::Waiting(row) => Self::Waiting(row.clone()),
        }
    }
}

/// What a step writes of one layer.
#[derive(Debug)]
enum PendingLayer<B: Backend> {
    Delta {
        window: B::Buffer,
        state: B::Buffer,
        /// Whether they hold what follows every row.
        every_row: bool,
    },
    Latent(PendingCaches<B>),
    Waiting {
        /// The step's row that waits after it, if one does.
        row: B::Buffer,
        decided: Option<Decided>,
        /// What the device decided, if it decides: its record, read by the backend's reader once the step's work has succeeded.
        record: Option<(B::Buffer, ReadDecision<B>)>,
    },
}

/// What a step gives the layer that guesses, decided while it runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Decided {
    /// Pairs of a row and the token after it: the row that waited, if one did, then the step's.
    pub pairs: usize,
    /// Whether the step's last kept row waits for its token.
    pub waits: bool,
}

#[derive(Debug)]
struct PendingCaches<B: Backend> {
    latents: GrownStep<B>,
    keys: B::Buffer,
    gates: B::Buffer,
    pooled: Option<GrownStep<B>>,
}

impl<B: Backend> PendingLayer<B> {
    fn buffers(&self) -> [Option<&B::Buffer>; 6] {
        match self {
            Self::Delta { window, state, .. } => {
                [Some(window), Some(state), None, None, None, None]
            }
            Self::Latent(step) => {
                let [latents, moved] = step.latents.buffers();
                let [pooled, also] = step.pooled.as_ref().map_or([None; 2], GrownStep::buffers);
                [
                    latents,
                    moved,
                    Some(&step.keys),
                    Some(&step.gates),
                    pooled,
                    also,
                ]
            }
            // A decision's record joins the step after it is staged, and is read once its work has succeeded.
            Self::Waiting { row, .. } => [Some(row), None, None, None, None, None],
        }
    }
}

impl<B: Backend> PendingCaches<B> {
    fn grown(&self) -> impl Iterator<Item = &GrownStep<B>> {
        [&self.latents].into_iter().chain(&self.pooled)
    }
}

/// A step's uncommitted work.
#[derive(Debug)]
pub struct Pending<B: Backend> {
    backend: Arc<B>,
    tokens: usize,
    /// Whether a row waited when the step was staged.
    waited: bool,
    layers: Vec<PendingLayer<B>>,
}

impl<B: Backend> Pending<B> {
    fn buffers(&self) -> impl Iterator<Item = &B::Buffer> {
        let layers = self.layers.iter();
        layers.flat_map(PendingLayer::buffers).flatten()
    }

    /// Whether the sequence guesses.
    fn guesses(&self) -> bool {
        matches!(self.layers.last(), Some(PendingLayer::Waiting { .. }))
    }

    /// What it gives the layer that guesses, if it has decided.
    fn decided(&self) -> Option<Decided> {
        match self.layers.last() {
            Some(PendingLayer::Waiting { decided, .. }) => *decided,
            _ => None,
        }
    }
}

/// State of one sequence.
pub struct State<B: Backend> {
    backend: Arc<B>,
    config: Arc<Config>,
    position: usize,
    layers: Vec<Layer<B>>,
}

impl<B: Backend> fmt::Debug for State<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("State")
            .field("position", &self.position)
            .finish_non_exhaustive()
    }
}

/// A snapshot of a [`State`], which shares its buffers. Only states of the same model accept it.
#[derive(Debug)]
pub struct StateCheckpoint<B: Backend> {
    /// Identifies the model.
    config: Arc<Config>,
    position: usize,
    layers: Vec<Layer<B>>,
}

impl<B: Backend> Clone for StateCheckpoint<B> {
    fn clone(&self) -> Self {
        Self {
            config: Arc::clone(&self.config),
            position: self.position,
            layers: self.layers.clone(),
        }
    }
}

/// One layer of a sequence's state, for lowering.
#[derive(Debug)]
pub enum LayerView<'a, B: Backend> {
    /// Delta attention.
    Delta(DeltaState<'a, B>),
    /// Latent attention.
    Latent(LatentView<'a, B>),
    /// The row that waits, to be written.
    Waiting(WaitingView<'a, B>),
    /// The pairs that the step's room has, and what it decided, to be read.
    Decided {
        /// Pairs it has room for.
        room: usize,
        /// What it decided.
        decided: Decided,
    },
    /// The same, decided on the device: every pair of the room is filled, and the record says which goes on.
    OnDevice {
        /// Pairs it has room for.
        room: usize,
        /// The decision's record, as [`Decision::record`](rheon_core::Decision::record) writes it.
        record: &'a B::Buffer,
    },
}

/// How a backend reads a decision's record back: [`DecideTokens::read_decision`].
type ReadDecision<B> = fn(&B, &<B as Backend>::Buffer, usize, bool) -> Result<rheon_core::Decision>;

/// The row that waits for its token, and the step's part, for the layer that guesses.
#[derive(Debug)]
pub struct WaitingView<'a, B: Backend> {
    /// The row that waits, if one does.
    pub kept: Option<&'a B::Buffer>,
    /// Rows of the step.
    pub rows: usize,
    /// Where the step's row that waits after it goes, if one does.
    pub next: &'a mut B::Buffer,
    decided: &'a mut Option<Decided>,
    record: &'a mut Option<(B::Buffer, ReadDecision<B>)>,
}

impl<B: Backend> WaitingView<'_, B> {
    /// Pairs that the step has room for: one for each of its rows, and one for the row that waits.
    pub fn room(&self) -> usize {
        self.rows + usize::from(self.kept.is_some())
    }

    /// Records what the step gives. Fails if it has no room for that, or if it keeps no row, or more than it has, or if the device
    /// decides.
    pub fn decide(&mut self, decided: Decided) -> Result<()> {
        if self.record.is_some() {
            return Err(Error::InvalidConfig(
                "a step that the device decides, decided on the host".into(),
            ));
        }
        let kept = (decided.pairs.checked_add(usize::from(decided.waits)))
            .and_then(|all| all.checked_sub(usize::from(self.kept.is_some())));
        if decided.pairs > self.room() || !kept.is_some_and(|kept| (1..=self.rows).contains(&kept))
        {
            return Err(Error::Shape(format!(
                "{decided:?} of a {}-row step with room for {}",
                self.rows,
                self.room()
            )));
        }
        *self.decided = Some(decided);
        Ok(())
    }

    /// Records that the device decides what the step gives, in `record`, which the step keeps until it is settled. A check of one
    /// sequence only.
    pub fn decide_on_device(&mut self, record: B::Buffer) -> Result<()>
    where
        B: DecideTokens,
    {
        if self.decided.is_some() || self.record.is_some() {
            return Err(Error::InvalidConfig("a step decided twice".into()));
        }
        *self.record = Some((record, B::read_decision));
        Ok(())
    }
}

/// A layer of latent attention of a sequence's state.
#[derive(Debug)]
pub struct LatentView<'a, B: Backend> {
    kept: &'a Caches<B>,
    step: &'a mut PendingCaches<B>,
    /// The sequence's committed position.
    pub start: usize,
    /// Rows of the step that belong to the sequence.
    pub rows: usize,
}

impl<'a, B: Backend> LatentView<'a, B> {
    /// The sequence's cache, and the step's part of it. Records the moves of what moves. Chunks are left to the model.
    pub fn record(self, backend: &B, batch: &mut B::Batch) -> Result<LatentState<'a, B>> {
        let Self { kept, step, .. } = self;
        let (latents, next_latents) = step.latents.record(&kept.latents, backend, batch)?;
        let (pooled, next_pooled) = match &mut step.pooled {
            Some(step) => {
                let (pooled, next) = step.record(&kept.pooled, backend, batch)?;
                (pooled, Some(next))
            }
            None => (kept.pooled.cached(), None),
        };
        Ok(LatentState {
            chunks: Vec::new(),
            latents,
            next_latents,
            index: Some(IndexState {
                keys: cached(&kept.keys),
                gates: cached(&kept.gates),
                pooled,
                next_keys: &mut step.keys,
                next_gates: &mut step.gates,
                next_pooled,
            }),
        })
    }
}

impl<B: Backend> State<B> {
    /// An empty sequence.
    pub fn new(backend: Arc<B>, config: Arc<Config>) -> Result<Self> {
        config.validate()?;
        let guessing = config.guessing.then(|| config.drafts[0]);
        let mut layers = config
            .layers
            .iter()
            .chain(&guessing)
            .map(|(attention, _)| match attention {
                AttentionKind::Delta => Ok(Layer::Delta {
                    window: Arc::new(backend.alloc(&config.delta.window())?),
                    state: Arc::new(backend.alloc(&config.delta.state())?),
                    slot: 0,
                }),
                AttentionKind::Latent => {
                    let rows = |width| {
                        let dtype = config.dtype;
                        Grown::new(RowTensor { dtype, width })
                    };
                    Ok(Layer::Latent(Caches {
                        latents: rows(config.latent.latent),
                        keys: Vec::new(),
                        gates: Vec::new(),
                        pooled: rows(index(&config)?.dim),
                    }))
                }
            })
            .collect::<Result<Vec<_>>>()?;
        if guessing.is_some() {
            layers.push(Layer::Waiting(None));
        }
        Ok(Self {
            backend,
            config,
            position: 0,
            layers,
        })
    }

    /// Whether a row waits for the token after it.
    pub fn waits(&self) -> bool {
        matches!(self.layers.last(), Some(Layer::Waiting(Some(_))))
    }

    /// The tokens after the rows that a step of `tokens` pairs, which keeps the first `kept` of them, and after which `next` is
    /// read. Without `next`, its last kept row waits. Fails unless it keeps at least one of them.
    pub fn successors(&self, tokens: &[u32], kept: usize, next: Option<u32>) -> Result<Vec<u32>> {
        if !(1..=tokens.len()).contains(&kept) {
            return Err(Error::Shape(format!(
                "{kept} kept of {} tokens",
                tokens.len()
            )));
        }
        let mut after = tokens[usize::from(!self.waits())..kept].to_vec();
        after.extend(next);
        Ok(after)
    }

    /// Where layer `layer`'s rows of a step of `tokens` begin, and how many there are.
    fn span(&self, layer: usize, tokens: usize) -> (usize, usize) {
        if layer < self.config.layers.len() {
            (self.position, tokens)
        } else {
            let waited = usize::from(self.waits());
            (self.position - waited, tokens + waited)
        }
    }

    fn staged(&self, tokens: usize, checked: bool) -> Result<Pending<B>> {
        let layers = self.layers.iter().enumerate();
        let layers = layers.map(|(at, layer)| {
            let (start, rows) = self.span(at, tokens);
            let own = at < self.config.layers.len();
            self.pending(layer, start, rows, checked && own)
        });
        Ok(Pending {
            backend: Arc::clone(&self.backend),
            tokens,
            waited: self.waits(),
            layers: layers.collect::<Result<_>>()?,
        })
    }

    /// Whether this is the state of the model that `config`, its own copy of the settings, belongs to.
    pub fn belongs_to(&self, config: &Arc<Config>) -> bool {
        Arc::ptr_eq(&self.config, config)
    }

    fn pending(
        &self,
        layer: &Layer<B>,
        start: usize,
        tokens: usize,
        checked: bool,
    ) -> Result<PendingLayer<B>> {
        let (b, c) = (&*self.backend, &self.config);
        match layer {
            Layer::Delta { .. } => {
                // One for every row only where part of the rows may be kept.
                let every_row = checked && tokens > 1;
                let slots = if every_row { tokens } else { 1 };
                let of = |desc: TensorDesc| TensorDesc::new(desc.dtype, [slots, desc.numel()]);
                Ok(PendingLayer::Delta {
                    // The layer writes them whole.
                    window: b.alloc_unset(&of(c.delta.window()))?,
                    state: b.alloc_unset(&of(c.delta.state()))?,
                    every_row,
                })
            }
            Layer::Latent(caches) => {
                let index = index(c)?;
                let keys = || b.alloc(&index.keys(c.dtype, tokens));
                let completed = index.completed(start, tokens);
                let pooled = || caches.pooled.stage(b, completed);
                Ok(PendingLayer::Latent(PendingCaches {
                    latents: caches.latents.stage(b, tokens)?,
                    keys: keys()?,
                    gates: keys()?,
                    pooled: (completed > 0).then(pooled).transpose()?,
                }))
            }
            Layer::Waiting(_) => Ok(PendingLayer::Waiting {
                row: b.alloc_unset(&TensorDesc::new(c.dtype, [1, c.hidden]))?,
                decided: None,
                record: None,
            }),
        }
    }
}

fn index(config: &Config) -> Result<PooledIndex> {
    config
        .latent
        .index
        .ok_or_else(|| Error::InvalidConfig("latent attention without an index".into()))
}

/// Adds the first `kept` of a step's rows, from position `start`, to the caches of a layer of latent attention.
fn publish_latent<B: Backend>(
    backend: &B,
    index: Option<PooledIndex>,
    caches: &mut Caches<B>,
    step: PendingCaches<B>,
    start: usize,
    kept: usize,
) {
    caches.latents.publish(backend, step.latents, kept);
    caches.keys.push(Segment::new(step.keys, kept));
    caches.gates.push(Segment::new(step.gates, kept));
    let completed = index.map_or(0, |i| i.completed(start, kept));
    if let Some(index) = index {
        // Only those of the unfinished block are read again.
        let begun = (start + kept) % index.block;
        keep_last(&mut caches.keys, begun);
        keep_last(&mut caches.gates, begun);
    }
    if let Some(pooled) = step.pooled {
        caches.pooled.publish(backend, pooled, completed);
    }
}

/// Keeps the last `rows` rows.
fn keep_last<B: Backend>(segments: &mut Vec<Segment<B>>, rows: usize) {
    let all: usize = segments.iter().map(|s| s.rows).sum();
    let mut dropped = all.saturating_sub(rows);
    segments.retain_mut(|segment| {
        let some = dropped.min(segment.rows);
        dropped -= some;
        segment.start += some;
        segment.rows -= some;
        segment.rows > 0
    });
}

fn cached<B: Backend>(segments: &[Segment<B>]) -> Vec<CacheRows<'_, B>> {
    segments
        .iter()
        .map(|s| CacheRows {
            buffer: &*s.buffer,
            start: s.start,
            rows: s.rows,
        })
        .collect()
}

impl<B: Backend> SequenceState for State<B> {
    type Checkpoint = StateCheckpoint<B>;
    type Pending = Pending<B>;
    type Model = Arc<Config>;
    type Held<'a> = LayerView<'a, B>;

    fn position(&self) -> usize {
        self.position
    }

    fn checkpoint(&self) -> StateCheckpoint<B> {
        StateCheckpoint {
            config: Arc::clone(&self.config),
            position: self.position,
            layers: self.layers.clone(),
        }
    }

    fn restore(&mut self, checkpoint: StateCheckpoint<B>) -> Result<(), StateCheckpoint<B>> {
        if !self.belongs_to(&checkpoint.config) {
            return Err(checkpoint);
        }
        self.position = checkpoint.position;
        self.layers = checkpoint.layers;
        Ok(())
    }

    fn stage(&mut self, tokens: usize) -> Result<Pending<B>> {
        self.staged(tokens, false)
    }

    fn stage_checked(&mut self, tokens: usize) -> Result<Pending<B>> {
        self.staged(tokens, true)
    }

    fn model(&self) -> &Arc<Config> {
        &self.config
    }

    fn states(&self) -> usize {
        self.layers.len()
    }

    fn held<'a>(&'a self, step: &'a mut Pending<B>, used: StateUse) -> Result<LayerView<'a, B>> {
        let layer = usize::from(used.state);
        let tokens = step.tokens;
        let (start, rows) = self.span(layer, tokens);
        let pending = step.layers.get_mut(layer);
        if used.effect == Effect::ReadsStep
            && let Some(PendingLayer::Waiting {
                decided, record, ..
            }) = pending
        {
            return match (decided, record) {
                (Some(decided), _) => Ok(LayerView::Decided {
                    room: rows,
                    decided: *decided,
                }),
                (None, Some((record, _))) => Ok(LayerView::OnDevice { room: rows, record }),
                (None, None) => Err(Error::InvalidConfig(
                    "what the step gives the layer that guesses is undecided".into(),
                )),
            };
        }
        if used.effect != Effect::Writes {
            return Err(Error::Unsupported("layers that read another's state"));
        }
        match (self.layers.get(layer), pending) {
            (
                Some(Layer::Delta {
                    window,
                    state,
                    slot,
                }),
                Some(PendingLayer::Delta {
                    window: next_window,
                    state: next_state,
                    every_row,
                }),
            ) => Ok(LayerView::Delta(DeltaState {
                rows,
                window,
                state,
                slot: *slot,
                every_row: *every_row,
                next_window,
                next_state,
            })),
            (Some(Layer::Latent(kept)), Some(PendingLayer::Latent(step))) => {
                Ok(LayerView::Latent(LatentView {
                    kept,
                    step,
                    start,
                    rows,
                }))
            }
            (
                Some(Layer::Waiting(kept)),
                Some(PendingLayer::Waiting {
                    row,
                    decided,
                    record,
                }),
            ) => Ok(LayerView::Waiting(WaitingView {
                kept: kept.as_deref(),
                rows: tokens,
                next: row,
                decided,
                record,
            })),
            _ => Err(Error::InvalidConfig(format!(
                "no layer {layer} in the state"
            ))),
        }
    }

    fn settled(step: &Pending<B>, accepted: usize) -> bool {
        let recorded = accepted == 0
            || step.layers.iter().all(|layer| match layer {
                PendingLayer::Delta { .. } | PendingLayer::Waiting { .. } => true,
                PendingLayer::Latent(step) => step.grown().all(GrownStep::is_recorded),
            });
        recorded && !step.buffers().any(B::Buffer::in_use)
    }

    /// A step whose device decided what it gives reads that decision: pairs for the row that waited, if one did, and each kept row.
    fn settle(step: &mut Pending<B>) -> Result<()> {
        let (waited, tokens) = (step.waited, step.tokens);
        let Some(PendingLayer::Waiting {
            decided: decided @ None,
            record: Some((record, read)),
            ..
        }) = step.layers.last_mut()
        else {
            return Ok(());
        };
        // Nothing else may still write it: only the step's own work, which has completed.
        if record.in_use() {
            return Err(Error::Pinned);
        }
        let decision = read(&step.backend, record, tokens, waited)?;
        if decision.failed {
            return Err(Error::Backend(
                "the device's decision read a score that isn't a number".into(),
            ));
        }
        *decided = Some(Decided {
            pairs: usize::from(waited) + decision.kept,
            waits: false,
        });
        Ok(())
    }

    fn accepts(step: &Pending<B>, accepted: usize) -> bool {
        if !step.guesses() || accepted == 0 {
            return true;
        }
        step.decided()
            .is_some_and(|d| d.pairs + usize::from(d.waits) == usize::from(step.waited) + accepted)
    }

    fn buffers(step: &Pending<B>) -> Vec<BufferId> {
        step.buffers().map(B::Buffer::id).collect()
    }

    fn publish(&mut self, step: Pending<B>, accepted: usize) -> Commit {
        if accepted == 0 {
            // Its states may not have been written.
            return Commit::Truncated;
        }
        let cut_short = step
            .layers
            .iter()
            .any(|layer| matches!(layer, PendingLayer::Delta { every_row, .. } if !every_row));
        if cut_short && accepted < step.tokens {
            // A recurrent state that has only what follows the last row can't be cut short, so nothing is kept.
            return Commit::Replay;
        }
        let (first, waited) = (self.config.layers.len(), usize::from(step.waited));
        let decided = step.decided();
        for (at, (layer, pending)) in self.layers.iter_mut().zip(step.layers).enumerate() {
            match (layer, pending) {
                (
                    Layer::Delta {
                        window,
                        state,
                        slot,
                    },
                    PendingLayer::Delta {
                        window: next_window,
                        state: next_state,
                        every_row,
                    },
                ) => {
                    *window = Arc::new(next_window);
                    *state = Arc::new(next_state);
                    // What follows the last row kept.
                    *slot = if every_row { accepted - 1 } else { 0 };
                }
                (Layer::Latent(caches), PendingLayer::Latent(step)) => {
                    let (start, kept) = if at < first {
                        (self.position, accepted)
                    } else {
                        (self.position - waited, decided.map_or(0, |d| d.pairs))
                    };
                    let index = self.config.latent.index;
                    publish_latent(&*self.backend, index, caches, step, start, kept);
                }
                (Layer::Waiting(row), PendingLayer::Waiting { row: next, .. }) => {
                    *row = decided.filter(|d| d.waits).map(|_| Arc::new(next));
                }
                _ => unreachable!("a step is staged from the same layers"),
            }
        }
        self.position += accepted;
        Commit::Truncated
    }
}
