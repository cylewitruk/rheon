//! Sums of gradients.

use std::slice;

use rheon_core::{
    CacheRows, DType, DeviceBuffer, Error, Result, SequenceState, TensorDesc,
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

/// The trainer's lowerer, on its backend, of [`Block::GradSum`] stages of activations' gradients: each contribution added to the
/// first, in the stage's order. The first is gone on in where nothing else reads it, and copied where something does.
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
        let Some((&first, rest)) = stage.inputs.split_first() else {
            return Err(Error::contract(GradientError::Empty));
        };
        let own = if rest.contains(&first) {
            None
        } else {
            cx.values.take_read(cx.at, first)?
        };
        let mut sum = match own {
            Some(own) => own,
            None => copied(self.0, cx.batch, cx.values.buffer(first)?)?,
        };

        for &part in rest {
            let part = cx.values.buffer(part)?;
            check_sizes(slice::from_ref(&sum), slice::from_ref(part))?;
            self.0.add_gradient(cx.batch, part, &mut sum)?;
        }
        cx.values.bind(stage.outputs[0], Bound::Buffer(sum))
    }
}

/// A copy of `part`, encoded into `batch`.
fn copied<B: CopyRows>(backend: &B, batch: &mut B::Batch, part: &B::Buffer) -> Result<B::Buffer> {
    let len = part.byte_len();
    let mut copy = backend.alloc_unset(&TensorDesc::new(DType::U8, [len]))?;
    let whole = [CacheRows {
        buffer: part,
        start: 0,
        rows: 1,
    }];
    backend.copy_rows(batch, len, &whole, &mut copy)?;
    Ok(copy)
}

/// Fails unless `partial`'s tensors are as many and of the same sizes as `sum`'s.
fn check_sizes<T: DeviceBuffer>(sum: &[T], partial: &[T]) -> Result<()> {
    if sum.len() != partial.len() {
        return Err(Error::mismatch(GradientError::Count {
            actual: partial.len(),
            expected: sum.len(),
        }));
    }
    for (tensor, (sum, part)) in sum.iter().zip(partial).enumerate() {
        let (expected, actual) = (sum.byte_len(), part.byte_len());
        if actual != expected {
            return Err(Error::mismatch(GradientError::Size {
                tensor,
                expected,
                actual,
            }));
        }
    }
    Ok(())
}

/// Encodes `partial`'s tensors, `f32`, added to `sum`'s, each once; the first are the sum. Fails unless they are as many and of the
/// same sizes.
pub fn add_partial<B: AddGradient>(
    backend: &B,
    batch: &mut B::Batch,
    sum: &mut Option<Vec<B::Buffer>>,
    partial: Vec<B::Buffer>,
) -> Result<()> {
    let Some(sum) = sum else {
        *sum = Some(partial);
        return Ok(());
    };
    // The whole record, before its first contribution is added.
    check_sizes(sum, &partial)?;

    for (sum, part) in sum.iter_mut().zip(&partial) {
        backend.add_gradient(batch, part, sum)?;
    }
    Ok(())
}
