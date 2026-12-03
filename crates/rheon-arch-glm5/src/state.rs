//! Per-sequence state: each layer's recurrent memory or cache.
//!
//! Buffers are never written once their step has published, so checkpoints share them. A step's rows are one segment
//! of each cache.

use std::{fmt, sync::Arc};

use rheon_core::{
    Backend, BufferId, Commit, DeviceBuffer as _, Error, Result, SequenceState,
    ir::{Effect, StateUse},
};
use rheon_layers_attn::{CacheRows, IndexState, LatentState, PooledIndex};
use rheon_layers_ssm::DeltaState;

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
    },
    Latent {
        latents: Vec<Segment<B>>,
        keys: Vec<Segment<B>>,
        gates: Vec<Segment<B>>,
        pooled: Vec<Segment<B>>,
    },
}

impl<B: Backend> Clone for Layer<B> {
    fn clone(&self) -> Self {
        match self {
            Self::Delta { window, state } => Self::Delta {
                window: Arc::clone(window),
                state: Arc::clone(state),
            },
            Self::Latent {
                latents,
                keys,
                gates,
                pooled,
            } => Self::Latent {
                latents: latents.clone(),
                keys: keys.clone(),
                gates: gates.clone(),
                pooled: pooled.clone(),
            },
        }
    }
}

/// What a step writes of one layer.
#[derive(Debug)]
enum PendingLayer<B: Backend> {
    Delta {
        window: B::Buffer,
        state: B::Buffer,
    },
    Latent {
        latents: B::Buffer,
        keys: B::Buffer,
        gates: B::Buffer,
        pooled: Option<B::Buffer>,
    },
}

/// A step's uncommitted work.
#[derive(Debug)]
pub struct Pending<B: Backend> {
    tokens: usize,
    layers: Vec<PendingLayer<B>>,
}

impl<B: Backend> Pending<B> {
    fn buffers(&self) -> impl Iterator<Item = &B::Buffer> {
        self.layers
            .iter()
            .flat_map(|layer| match layer {
                PendingLayer::Delta { window, state } => [Some(window), Some(state), None, None],
                PendingLayer::Latent {
                    latents,
                    keys,
                    gates,
                    pooled,
                } => [Some(latents), Some(keys), Some(gates), pooled.as_ref()],
            })
            .flatten()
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
    /// Latent attention. Its chunks are left to the model.
    Latent {
        /// The sequence's cache, and the step's part of it.
        state: LatentState<'a, B>,
        /// The sequence's committed position.
        start: usize,
        /// Rows of the step that belong to the sequence.
        rows: usize,
    },
}

impl<B: Backend> State<B> {
    /// An empty sequence.
    pub fn new(backend: Arc<B>, config: Arc<Config>) -> Result<Self> {
        config.validate()?;
        let layers = config
            .layers
            .iter()
            .map(|(attention, _)| match attention {
                AttentionKind::Delta => Ok(Layer::Delta {
                    window: Arc::new(backend.alloc(&config.delta.window())?),
                    state: Arc::new(backend.alloc(&config.delta.state())?),
                }),
                AttentionKind::Latent => Ok(Layer::Latent {
                    latents: Vec::new(),
                    keys: Vec::new(),
                    gates: Vec::new(),
                    pooled: Vec::new(),
                }),
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            backend,
            config,
            position: 0,
            layers,
        })
    }

    /// Whether this is the state of the model that `config`, its own copy of the settings, belongs to.
    pub fn belongs_to(&self, config: &Arc<Config>) -> bool {
        Arc::ptr_eq(&self.config, config)
    }

    fn pending(&self, kind: AttentionKind, tokens: usize) -> Result<PendingLayer<B>> {
        let (b, c) = (&self.backend, &self.config);
        match kind {
            AttentionKind::Delta => Ok(PendingLayer::Delta {
                window: b.alloc(&c.delta.window())?,
                state: b.alloc(&c.delta.state())?,
            }),
            AttentionKind::Latent => {
                let index = index(c)?;
                let keys = |n| b.alloc(&index.keys(c.dtype, n));
                let completed = index.completed(self.position, tokens);
                Ok(PendingLayer::Latent {
                    latents: b.alloc(&c.latent.latents(tokens))?,
                    keys: keys(tokens)?,
                    gates: keys(tokens)?,
                    pooled: (completed > 0).then(|| keys(completed)).transpose()?,
                })
            }
        }
    }
}

fn index(config: &Config) -> Result<PooledIndex> {
    config
        .latent
        .index
        .ok_or_else(|| Error::InvalidConfig("latent attention without an index".into()))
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
        let layers = self.config.layers.iter();
        Ok(Pending {
            tokens,
            layers: layers
                .map(|(attention, _)| self.pending(*attention, tokens))
                .collect::<Result<_>>()?,
        })
    }

    fn model(&self) -> &Arc<Config> {
        &self.config
    }

    fn states(&self) -> usize {
        self.layers.len()
    }

    fn held<'a>(&'a self, step: &'a mut Pending<B>, used: StateUse) -> Result<LayerView<'a, B>> {
        if used.effect != Effect::Writes {
            return Err(Error::Unsupported("layers that read another's state"));
        }
        let layer = usize::from(used.state);
        let rows = step.tokens;
        match (self.layers.get(layer), step.layers.get_mut(layer)) {
            (
                Some(Layer::Delta { window, state }),
                Some(PendingLayer::Delta {
                    window: next_window,
                    state: next_state,
                }),
            ) => Ok(LayerView::Delta(DeltaState {
                rows,
                window,
                state,
                next_window,
                next_state,
            })),
            (
                Some(Layer::Latent {
                    latents,
                    keys,
                    gates,
                    pooled,
                }),
                Some(PendingLayer::Latent {
                    latents: next_latents,
                    keys: next_keys,
                    gates: next_gates,
                    pooled: next_pooled,
                }),
            ) => Ok(LayerView::Latent {
                state: LatentState {
                    chunks: Vec::new(),
                    latents: cached(latents),
                    next_latents,
                    index: Some(IndexState {
                        keys: cached(keys),
                        gates: cached(gates),
                        pooled: cached(pooled),
                        next_keys,
                        next_gates,
                        next_pooled: next_pooled.as_mut(),
                    }),
                },
                start: self.position,
                rows,
            }),
            _ => Err(Error::InvalidConfig(format!(
                "no layer {layer} in the state"
            ))),
        }
    }

    fn settled(step: &Pending<B>) -> bool {
        !step.buffers().any(B::Buffer::in_use)
    }

    fn buffers(step: &Pending<B>) -> Vec<BufferId> {
        step.buffers().map(B::Buffer::id).collect()
    }

    fn publish(&mut self, step: Pending<B>, accepted: usize) -> Commit {
        let recurrent = self.layers.iter().any(|l| matches!(l, Layer::Delta { .. }));
        if recurrent && accepted < step.tokens {
            // A recurrent state can't be cut short, so nothing is kept.
            return if accepted == 0 {
                Commit::Truncated
            } else {
                Commit::Replay
            };
        }
        for (layer, pending) in self.layers.iter_mut().zip(step.layers) {
            match (layer, pending) {
                (
                    Layer::Delta { window, state },
                    PendingLayer::Delta {
                        window: next_window,
                        state: next_state,
                    },
                ) => {
                    *window = Arc::new(next_window);
                    *state = Arc::new(next_state);
                }
                (
                    Layer::Latent {
                        latents,
                        keys,
                        gates,
                        pooled,
                    },
                    PendingLayer::Latent {
                        latents: next_latents,
                        keys: next_keys,
                        gates: next_gates,
                        pooled: next_pooled,
                    },
                ) => {
                    if accepted > 0 {
                        latents.push(Segment::new(next_latents, accepted));
                        keys.push(Segment::new(next_keys, accepted));
                        gates.push(Segment::new(next_gates, accepted));
                    }
                    let index = self.config.latent.index;
                    let completed = index.map_or(0, |i| i.completed(self.position, accepted));
                    if let Some(index) = index {
                        // Only those of the unfinished block are read again.
                        let begun = (self.position + accepted) % index.block;
                        keep_last(keys, begun);
                        keep_last(gates, begun);
                    }
                    if let Some(next) = next_pooled.filter(|_| completed > 0) {
                        pooled.push(Segment::new(next, completed));
                    }
                }
                _ => unreachable!("a step is staged from the same layers"),
            }
        }
        self.position += accepted;
        Commit::Truncated
    }
}
