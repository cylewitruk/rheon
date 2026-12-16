use std::sync::Arc;

use rheon::{
    QuantFormat, Result, TensorSource,
    decoder::spec::{Describe, LoadCx, LoadRotation, Named},
    layers::{
        attn::{Frequencies, Pairs, Rotate, RotateParams, Span},
        base::Linear,
    },
    mixers::{Rotary, Rotation},
};

/// Rotary of adjacent channels: pair `i` of a head is its channels `2i` and `2i + 1`, as GPT-J's reference pairs them, where rheon's
/// [`Rotary`] pairs channel `i` of each half. It replaces attention's rotation: `Attention<Grouped, All, Softmax, NoNorms, Interleaved>`.
#[derive(Clone, Copy, Debug)]
pub struct Interleaved;

/// [`Interleaved`]'s description: its frequencies, whose table layers share.
#[derive(Clone, Debug, PartialEq)]
pub struct InterleavedSpec(pub Frequencies);

impl Describe for Interleaved {
    type Description = InterleavedSpec;
}

/// None: its table is made, not read.
impl Named for InterleavedSpec {
    fn names(&self, _: Option<&str>) -> Vec<String> {
        Vec::new()
    }
}

impl<B: Rotate> Rotation<B> for Interleaved {
    type Params = ();
    /// `f32`, one per pair of channels.
    type Weights = Arc<B::Buffer>;

    fn rotate(
        backend: &B,
        batch: &mut B::Batch,
        sizes: &RotateParams,
        (): &(),
        table: &Arc<B::Buffer>,
        spans: &[Span],
        heads: B::Buffer,
    ) -> Result<B::Buffer> {
        // Rheon's rotary, its heads paired by neighbours.
        let sizes = RotateParams {
            pairs: Pairs::Adjacent,
            ..*sizes
        };
        <Rotary as Rotation<B>>::rotate(backend, batch, &sizes, &(), table, spans, heads)
    }
}

impl<B: Rotate + Linear<Q>, Q: QuantFormat> LoadRotation<B, Q, Interleaved> for InterleavedSpec {
    /// As [`Rotary`]'s: keys as wide as its frequencies, an even number.
    fn check(&self, key: usize) -> Result<()> {
        LoadRotation::<B, Q, Rotary>::check(&self.0, key)
    }

    fn load<T: TensorSource>(
        &self,
        cx: &mut LoadCx<'_, B, Q, T>,
        _: &str,
    ) -> Result<((), Arc<B::Buffer>)> {
        Ok(((), cx.table(&self.0)?))
    }
}
