//! Sums of gradients.

use rheon_core::{
    CacheRows, DType, DeviceBuffer as _, Error, Result, SequenceState, TensorDesc,
    ir::{Block, Bound, Stage, ValueKind},
    lower::{Lower, LowerCx},
};
use rheon_layers::base::{AddGradient, CopyRows};

/// Invalid contributions to a gradient sum.
#[derive(Debug, thiserror::Error)]
pub enum GradientError {
    /// The plan supplied no contributions.
    #[error("a sum of no gradients")]
    Empty,
    /// The partial has a different number of tensors.
    #[error("a partial of {actual} tensors for a sum of {expected}")]
    Count {
        /// Observed value.
        actual: usize,
        /// Required value.
        expected: usize,
    },
    /// The tensor does not fit its accumulator.
    #[error("gradient {tensor} has {actual} bytes, expected {expected}")]
    Size {
        /// Tensor index.
        tensor: usize,
        /// Observed value.
        actual: usize,
        /// Required value.
        expected: usize,
    },
}

/// The trainer's lowerer, on its backend, of [`Block::GradSum`] stages of activations' gradients: the first contribution copied,
/// each next added, in the stage's order.
#[derive(Clone, Copy, Debug)]
pub struct Sums<'a, B>(pub &'a B);

impl<B: AddGradient + CopyRows, S: SequenceState> Lower<B, S> for Sums<'_, B> {
    fn owns(&self, block: &Block) -> bool {
        matches!(
            block,
            Block::GradSum {
                kind: ValueKind::Activation,
                ..
            }
        )
    }

    fn lower(&self, stage: &Stage, cx: &mut LowerCx<'_, B, S>) -> Result<()> {
        let mut sum = None;
        for &part in &stage.inputs {
            let part = cx.values.buffer(part)?;
            add_partial(self.0, cx.batch, &mut sum, &[part])?;
        }
        let Some([sum]) = sum.and_then(|sum| <[B::Buffer; 1]>::try_from(sum).ok()) else {
            return Err(Error::contract(GradientError::Empty));
        };
        cx.values.bind(stage.outputs[0], Bound::Buffer(sum))
    }
}

/// Encodes `partial`'s tensors, `f32`, added to `sum`'s: copied into new memory if `sum` holds none yet, each next added once.
/// Fails unless they are as many and of the same sizes.
pub fn add_partial<B: AddGradient + CopyRows>(
    backend: &B,
    batch: &mut B::Batch,
    sum: &mut Option<Vec<B::Buffer>>,
    partial: &[&B::Buffer],
) -> Result<()> {
    let Some(sum) = sum else {
        let mut copied = Vec::with_capacity(partial.len());
        for part in partial {
            let len = part.byte_len();
            let mut copy = backend.alloc_unset(&TensorDesc::new(DType::U8, [len]))?;
            let whole = [CacheRows {
                buffer: *part,
                start: 0,
                rows: 1,
            }];
            backend.copy_rows(batch, len, &whole, &mut copy)?;
            copied.push(copy);
        }
        *sum = Some(copied);
        return Ok(());
    };
    if sum.len() != partial.len() {
        return Err(Error::mismatch(GradientError::Count {
            actual: partial.len(),
            expected: sum.len(),
        }));
    }
    // Validate the whole record before adding its first contribution.
    for (tensor, (acc, part)) in sum.iter().zip(partial).enumerate() {
        let (expected, actual) = (acc.byte_len(), part.byte_len());
        if actual != expected {
            return Err(Error::mismatch(GradientError::Size {
                tensor,
                expected,
                actual,
            }));
        }
    }

    for (sum, part) in sum.iter_mut().zip(partial) {
        backend.add_gradient(batch, part, sum)?;
    }
    Ok(())
}
