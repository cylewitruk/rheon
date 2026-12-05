//! A model's folder that lacks some experts, with others of their layers standing in for them, so that the catalog knows all their
//! sizes. For the lead of two hosts, whose folder holds only its own experts. Plan 23, step 5b, replaces this with the layouts the
//! helper sends.

use std::collections::HashMap;

use rheon::{TensorSource, TensorView, safetensors::Checkpoint};

/// Where GLM-5's experts' tensors are named.
const LAYERS: &str = "model.language_model.layers.";

/// A checkpoint, and an expert of each of its layers that is there.
pub struct Standing<'a, S> {
    checkpoint: &'a Checkpoint<S>,
    stands: HashMap<u16, u16>,
}

impl<'a, S: AsRef<[u8]>> Standing<'a, S> {
    /// `checkpoint`, of `experts` experts a layer (at most 65,536).
    pub fn new(checkpoint: &'a Checkpoint<S>, experts: usize) -> Self {
        let name = |layer, expert| format!("{LAYERS}{layer}.mlp.experts.{expert}.down_proj.weight");
        let stands = (0..=u16::from(u8::MAX)).filter_map(|layer| {
            let mut ids = (0..=u16::MAX).take(experts);
            let there = ids.find(|&e| checkpoint.get(&name(layer, e)).is_some())?;
            Some((layer, there))
        });
        Self {
            checkpoint,
            stands: stands.collect(),
        }
    }
}

impl<S: AsRef<[u8]>> TensorSource for Standing<'_, S> {
    fn tensor(&self, name: &str) -> Option<TensorView<'_>> {
        if let Some(view) = self.checkpoint.get(name) {
            return Some(view);
        }
        let (layer, rest) = name.strip_prefix(LAYERS)?.split_once(".mlp.experts.")?;
        let (_, part) = rest.split_once('.')?;
        let stand = self.stands.get(&layer.parse().ok()?)?;
        self.checkpoint
            .get(&format!("{LAYERS}{layer}.mlp.experts.{stand}.{part}"))
    }
}
