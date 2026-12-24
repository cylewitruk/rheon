//! A short convolution of rows over their sequence.

use rheon_core::{Backend, DType, DeviceBuffer as _, Error, Result, TensorDesc};

use crate::base::KeptTensor;

/// Short convolution dimensions and history.
#[derive(Debug, thiserror::Error)]
pub enum ConvError {
    /// The convolution dimensions are invalid.
    #[error("a convolution of {params:?}")]
    Channels {
        /// Supplied settings.
        params: ShortConvParams,
    },
    /// History storage overflows.
    #[error("convolution window {window:?} overflows")]
    Window {
        /// Requested window.
        window: TensorDesc,
    },
    /// History spans do not cover the input.
    #[error("{total} rows of sequences for {rows}")]
    Sequences {
        /// Combined row count.
        total: usize,
        /// Number of rows.
        rows: usize,
    },
}

/// Sizes of a [`ShortConv`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShortConvParams {
    /// Activation type, `T`.
    pub dtype: DType,
    /// Channels of a row, each convolved on its own.
    pub channels: usize,
    /// Taps of a channel's kernel.
    pub taps: usize,
    /// Rows between taps.
    pub dilation: usize,
}

impl ShortConvParams {
    /// The rows before a row that it reads, at most: `(taps - 1) · dilation`.
    pub fn reach(&self) -> Result<usize> {
        let reach = self
            .taps
            .checked_sub(1)
            .and_then(|t| t.checked_mul(self.dilation));
        let fits = self.channels > 0 && self.dilation > 0;
        reach
            .filter(|_| fits)
            .ok_or_else(|| Error::mismatch(ConvError::Channels { params: *self }))
    }

    /// The window that a sequence keeps: its last [`reach`](Self::reach) rows.
    pub fn window(&self) -> Result<TensorDesc> {
        Ok(TensorDesc::new(self.dtype, [self.reach()?, self.channels]))
    }
}

/// A causal depthwise convolution, dilated.
pub trait ShortConv: Backend {
    /// Encodes `T(silu(T(Σ_k w[c, k] · x[p - (taps - 1 - k) · dilation, c])))` for each row `p` and channel `c` of `x`, `[rows,
    /// channels]`; rows before a sequence's step are its window's, the last before it last. `weight` is `f32`, `[channels, taps]`.
    /// Sums are in `f32`, in tap order. Each sequence's window after its rows goes in its `next`, as [`ShortConvParams::window`].
    fn short_conv(
        &self,
        batch: &mut Self::Batch,
        params: &ShortConvParams,
        weight: &Self::Buffer,
        x: &Self::Buffer,
        sequences: &mut [KeptTensor<'_, Self>],
        out: &mut Self::Buffer,
    ) -> Result<()>;
}

/// Checks the sizes of a [`ShortConv::short_conv`] call.
pub fn check_short_conv<B: Backend>(
    params: &ShortConvParams,
    weight: &B::Buffer,
    x: &B::Buffer,
    sequences: &[KeptTensor<'_, B>],
    out: &B::Buffer,
) -> Result<()> {
    let window = params.window()?;
    TensorDesc::new(DType::F32, [params.channels, params.taps]).check_bytes(weight.byte_len())?;
    let rows = TensorDesc::count_rows(params.dtype, params.channels, x.byte_len())?;
    TensorDesc::new(params.dtype, [rows, params.channels]).check_bytes(out.byte_len())?;
    let bytes = window.checked_byte_len().ok_or_else(|| {
        Error::mismatch(ConvError::Window {
            window: window.clone(),
        })
    })?;
    let mut total: usize = 0;
    for s in sequences {
        s.check(bytes)?;
        total = total.saturating_add(s.rows);
    }
    if total != rows {
        return Err(Error::mismatch(ConvError::Sequences { total, rows }));
    }
    Ok(())
}
