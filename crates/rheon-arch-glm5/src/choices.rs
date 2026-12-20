//! Which weights each product uses, by profile.

use rheon_core::{
    Profile,
    WeightArithmetic::{self, Fused, Stored},
};
use rheon_layers::{attn::LatentArithmetic, ffn::SwigluWeights, ssm::DeltaArithmetic};

use crate::Config;

/// The weights that each product uses. In the native profile, forward products are fused, but for those of heads' maps (keys and
/// values) and the index gate; in replays, all are stored.
#[derive(Clone, Copy, Debug)]
pub struct Choices<'a> {
    config: &'a Config,
}

impl<'a> Choices<'a> {
    /// The choices of a model with `config`.
    pub const fn new(config: &'a Config) -> Self {
        Self { config }
    }

    /// What a forward product uses.
    const fn forward(self) -> WeightArithmetic {
        match self.config.profile {
            Profile::Native => Fused,
            Profile::Replay => Stored,
        }
    }

    /// Those of a latent-attention layer.
    pub const fn latent(self) -> LatentArithmetic {
        let forward = self.forward();
        LatentArithmetic {
            profile: self.config.profile,
            q_a: forward,
            q_b: forward,
            kv_a: forward,
            keys: Stored,
            // Heads' maps have kernels of their own.
            values: Stored,
            o: forward,
            query: forward,
            key: forward,
            weight: forward,
            // It isn't quantized.
            gate: Stored,
        }
    }

    /// Those of a delta-attention layer.
    pub const fn delta(self) -> DeltaArithmetic {
        let forward = self.forward();
        DeltaArithmetic {
            profile: self.config.profile,
            q: forward,
            k: forward,
            v: forward,
            f_a: forward,
            g_a: forward,
            b: forward,
            f_b: forward,
            g_b: forward,
            o: forward,
        }
    }

    /// Those of a dense layer, or of shared or routed experts.
    pub const fn swiglu(self) -> SwigluWeights<WeightArithmetic> {
        let forward = self.forward();
        SwigluWeights {
            gate: forward,
            up: forward,
            down: forward,
        }
    }

    /// That of the product of a layer that guesses, from an embedding and a row side by side.
    pub const fn join(self) -> WeightArithmetic {
        self.forward()
    }
}
