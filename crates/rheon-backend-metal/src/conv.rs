//! A short convolution of rows over their sequence, and the windows that steps keep.

use rheon_core::{DType, Result};
use rheon_layers_base::KeptTensor;
use rheon_layers_ssm::{ShortConv, ShortConvParams, check_short_conv};

use crate::{
    Backend, Batch, Buffer,
    access::Use,
    base::{self, Launch, Scalar, constant, view},
    dispatch::{Arguments, Grid},
    kernels::{Family, Kernel},
    memory::View,
};

/// A sequence's window before its step, the step's rows after it, and where the windows after the step go.
pub struct Windows {
    pub window: View,
    pub rows: View,
    pub next: View,
    /// Rows of the step.
    pub count: usize,
    /// Whether a window goes in a slot of its own after each row, else one after the last.
    pub every_row: bool,
}

/// Records the windows that a sequence keeps after its step: the last `reach` rows, `width` wide, of its window and the step's rows.
///
/// # Safety
///
/// The views must hold those rows: the window `reach`, the step's `count`, and `next` a window for each slot.
pub unsafe fn kept_rows(
    backend: &Backend,
    batch: &mut Batch,
    dtype: DType,
    [width, reach]: [usize; 2],
    windows: Windows,
) -> Result<()> {
    let slots = if windows.every_row { windows.count } else { 1 };
    if reach == 0 || width == 0 || slots == 0 {
        return Ok(());
    }
    let launch = Launch {
        kernel: Kernel::new(Family::Ssm, "kept_rows", &[Scalar::new(dtype)?.to_string()]),
        grid: Grid::Threads([width, reach, slots]),
        group: [width.min(32), 1, 1],
    };
    let buffers = [
        (windows.window, Use::Read),
        (windows.rows, Use::Read),
        (windows.next, Use::Write),
    ];
    let sizes = [width, reach, windows.count, usize::from(windows.every_row)].map(constant);
    let [width, reach, count, every_row] = sizes;
    let arguments = Arguments::in_order(buffers, [width?, reach?, count?, every_row?]);
    // SAFETY: as for this function, and the kernel writes `next` alone.
    unsafe { base::launch(backend, batch, &launch, arguments) }
}

impl ShortConv for Backend {
    fn short_conv(
        &self,
        batch: &mut Batch,
        params: &ShortConvParams,
        weight: &Buffer,
        x: &Buffer,
        sequences: &mut [KeptTensor<'_, Self>],
        out: &mut Buffer,
    ) -> Result<()> {
        let scalar = Scalar::new(params.dtype)?;
        check_short_conv::<Self>(params, weight, x, sequences, out)?;
        let p = params;
        let reach = p.reach()?;
        let kernel = Kernel::new(Family::Ssm, "short_conv", &[scalar.to_string()]);
        let mut first = 0;
        for state in &*sequences {
            let rows =
                |buffer| view(buffer).part(p.dtype, first * p.channels, state.rows * p.channels);
            if state.rows > 0 {
                let launch = Launch {
                    kernel: kernel.clone(),
                    grid: Grid::Threads([p.channels, state.rows, 1]),
                    group: [p.channels.min(32), 1, 1],
                };
                let window = view(state.kept).skip(p.dtype, state.slot * reach * p.channels);
                let buffers = [
                    (window, Use::Read),
                    (rows(x), Use::Read),
                    (view(weight), Use::Read),
                    (rows(&*out), Use::Write),
                ];
                let sizes = [p.channels, p.taps, p.dilation, reach].map(constant);
                let [channels, taps, dilation, reach] = sizes;
                let arguments = Arguments::in_order(buffers, [channels?, taps?, dilation?, reach?]);
                // SAFETY: the window holds `reach` rows, the step's rows of `x` and `out` are the sequence's, the weight a row of taps a
                // channel, and the kernel writes `out` alone.
                unsafe { base::launch(self, batch, &launch, arguments) }?;
            }
            let windows = Windows {
                window: view(state.kept).skip(p.dtype, state.slot * reach * p.channels),
                // No rows are at the end of the buffer, which can't be an offset; the kernel then reads none.
                rows: if state.rows == 0 { view(x) } else { rows(x) },
                next: view(state.next),
                count: state.rows,
                every_row: state.every_row,
            };
            // SAFETY: the step's rows of `x` are the sequence's, and its buffers are checked.
            unsafe { kept_rows(self, batch, p.dtype, [p.channels, reach], windows) }?;
            first += state.rows;
        }
        Ok(())
    }
}
