//! Which weights each product uses, as a reference chose them.

use rheon_core::{
    Profile,
    WeightArithmetic::{self, Fused, Rounded, Stored},
    ir::StepShape,
};
use rheon_layers_attn::LatentArithmetic;
use rheon_layers_ffn::SwigluWeights;
use rheon_layers_ssm::DeltaArithmetic;

use crate::Config;

/// Tokens of a prompt chunk up to which each row keeps the arithmetic of a decode step.
///
/// The rows of a longer chunk have the arithmetic of the whole chunk. So such a chunk has to be accepted whole: running
/// part of it again, after a checkpoint, is another chunk and may give other bits.
pub const DECODE_ROWS: usize = 16;

/// From how many rows a reference rounds its weights. A model uses what one reference measured, whatever device runs it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProductLimits {
    /// For forward products: a width and a number of rows. The first entry at least as wide as both the inputs and the
    /// outputs gives the rows from which weights are rounded.
    pub forward: Vec<(usize, usize)>,
    /// The same for products wider than every entry.
    pub wide: usize,
    /// Rows from which transposed products round their weights.
    pub transposed: usize,
    /// When routed experts round theirs.
    pub experts: ExpertLimits,
}

/// From how many picks a reference rounds the weights of routed experts. All have to be reached.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpertLimits {
    /// Picks of a chunk, for the reference to sort them by expert.
    pub sorted: usize,
    /// Picks of a chunk, for a product that rounds.
    pub picks: usize,
    /// Picks of a chunk for each expert of the layer, rounded down.
    pub per_expert: usize,
}

const fn from(limit: usize, count: usize) -> WeightArithmetic {
    if count >= limit { Rounded } else { Stored }
}

impl ProductLimits {
    /// What a forward product of `rows` rows with an `[outputs, inputs]` matrix uses.
    pub fn forward(&self, rows: usize, [outputs, inputs]: [usize; 2]) -> WeightArithmetic {
        let width = outputs.max(inputs);
        let limit = self.forward.iter().find(|(widest, _)| width <= *widest);
        from(limit.map_or(self.wide, |(_, rows)| *rows), rows)
    }

    /// What a transposed product of `rows` rows uses.
    pub const fn transposed(&self, rows: usize) -> WeightArithmetic {
        from(self.transposed, rows)
    }

    /// What the experts of a layer use for `picks` picks, among `experts`.
    pub const fn experts(&self, picks: usize, experts: usize) -> WeightArithmetic {
        let ExpertLimits {
            sorted,
            picks: least,
            per_expert,
        } = self.experts;
        if picks >= sorted && picks >= least && picks / experts >= per_expert {
            Rounded
        } else {
            Stored
        }
    }
}

/// Matrix layouts for which limits were measured, by the kind of product.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Coverage<L> {
    /// Forward products.
    pub forward: Vec<L>,
    /// Transposed products.
    pub transposed: Vec<L>,
    /// Products of routed experts.
    pub experts: Vec<L>,
}

impl<L> Default for Coverage<L> {
    fn default() -> Self {
        Self {
            forward: Vec::new(),
            transposed: Vec::new(),
            experts: Vec::new(),
        }
    }
}

/// The weights that each product of a step uses. In the native profile, forward products are fused, but for those of heads' maps. In replays
/// without limits, or if every row keeps its own arithmetic, all are stored.
#[derive(Clone, Copy, Debug)]
pub struct Choices<'a> {
    config: &'a Config,
    /// The limits, and the rows of the step's prompt chunk.
    long: Option<(&'a ProductLimits, usize)>,
}

impl<'a> Choices<'a> {
    /// The choices for a step of `shape`.
    pub fn new(config: &'a Config, shape: StepShape) -> Self {
        let rows = match shape {
            StepShape::Prefill { tokens } if tokens > DECODE_ROWS => Some(tokens),
            _ => None,
        };
        Self {
            config,
            long: config.limits.as_ref().zip(rows),
        }
    }

    fn forward(&self, outputs: usize, inputs: usize) -> WeightArithmetic {
        self.long.map_or(self.one_row(), |(limits, rows)| {
            limits.forward(rows, [outputs, inputs])
        })
    }

    /// What a forward product of one row uses.
    const fn one_row(&self) -> WeightArithmetic {
        match self.config.profile {
            Profile::Native => Fused,
            Profile::Replay => Stored,
        }
    }

    /// Those of a latent-attention layer whose query goes down to `rank`.
    pub fn latent(&self, rank: usize) -> LatentArithmetic {
        let (hidden, p) = (self.config.hidden, &self.config.latent);
        let (heads, dim) = p.index.map_or((0, 0), |i| (i.heads, i.dim));
        LatentArithmetic {
            profile: self.config.profile,
            q_a: self.forward(rank, hidden),
            q_b: self.forward(p.heads * p.query, rank),
            kv_a: self.forward(p.latent, hidden),
            keys: self
                .long
                .map_or(Stored, |(limits, rows)| limits.transposed(rows)),
            // Heads' maps have kernels of their own.
            values: match self.config.profile {
                Profile::Native => Stored,
                Profile::Replay => self.forward(p.value, p.latent),
            },
            o: self.forward(hidden, p.heads * p.value),
            query: self.forward(heads * dim, rank),
            key: self.forward(dim, hidden),
            weight: self.forward(heads, hidden),
            // It isn't quantized.
            gate: Stored,
        }
    }

    /// Those of a delta-attention layer whose decay and output gate go through ranks `f` and `g`. The reference stacks the
    /// products of the layer's input, so they share a choice, made for the stack's size.
    pub fn delta(&self, f: usize, g: usize) -> DeltaArithmetic {
        let (hidden, p) = (self.config.hidden, &self.config.delta);
        let width = p.width();
        let inputs = self.forward(3 * width + f + g + p.heads, hidden);
        DeltaArithmetic {
            profile: self.config.profile,
            q: inputs,
            k: inputs,
            v: inputs,
            f_a: inputs,
            g_a: inputs,
            b: inputs,
            f_b: self.forward(width, f),
            g_b: self.forward(width, g),
            o: self.forward(hidden, width),
        }
    }

    /// Those of the dense layer, or the shared experts, of `layer`. The reference stacks gate and up, so they share a choice.
    pub fn feed_forward(&self, layer: usize) -> SwigluWeights<WeightArithmetic> {
        let p = self.config.feed_forward(layer);
        let stacked = self.forward(2 * p.intermediate, p.hidden);
        SwigluWeights {
            gate: stacked,
            up: stacked,
            down: self.forward(p.hidden, p.intermediate),
        }
    }

    /// Those of a layer's routed experts. They depend on how many picks the step has, not on which.
    pub fn experts(&self) -> SwigluWeights<WeightArithmetic> {
        let p = &self.config.router;
        let choice = self.long.map_or(self.one_row(), |(limits, rows)| {
            limits.experts(rows.saturating_mul(p.top), p.experts)
        });
        SwigluWeights {
            gate: choice,
            up: choice,
            down: choice,
        }
    }

    /// Every choice that a model with `config` makes for its routed experts' products, whatever the step, some of them maybe twice: a
    /// step's picks decide gate, up and down together, by one limit at most, so a decoded step, the shortest long chunk and the
    /// longest make them all. Other products' limits are their own, and these say nothing of them.
    pub fn experts_of_every_step(config: &Config) -> [SwigluWeights<WeightArithmetic>; 3] {
        let shapes = [
            StepShape::Decode { sequences: 1 },
            StepShape::Prefill {
                tokens: DECODE_ROWS + 1,
            },
            StepShape::Prefill { tokens: usize::MAX },
        ];
        shapes.map(|shape| Choices::new(config, shape).experts())
    }

    /// That of the product of a layer that guesses, from an embedding and a row side by side.
    pub fn join(&self) -> WeightArithmetic {
        self.forward(self.config.hidden, 2 * self.config.hidden)
    }

    /// That of the output head. The reference projects the last row of a prompt, and at most a few rows at once after that.
    pub const fn head(&self) -> WeightArithmetic {
        Stored
    }
}
