//! Rotation of heads by their row's place.

use rheon_core::Result;
use rheon_layers::attn::{Channels, Pairs, Rotate, RotateParams, Span, Unrotate, check_rotate};

use crate::{
    Backend, Batch, Buffer,
    access::Use,
    base::{self, Launch, Scalar, constant, view},
    dispatch::{Arguments, Grid},
    kernels::{Family, Kernel},
};

impl Rotate for Backend {
    fn rotate(
        &self,
        batch: &mut Batch,
        params: &RotateParams,
        frequencies: &Buffer,
        spans: &[Span],
        x: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        turn(self, batch, params, frequencies, spans, [x, out], false)
    }
}

impl Unrotate for Backend {
    fn unrotate(
        &self,
        batch: &mut Batch,
        params: &RotateParams,
        frequencies: &Buffer,
        spans: &[Span],
        x: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        turn(self, batch, params, frequencies, spans, [x, out], true)
    }
}

/// Encodes `x`'s rows turned into `out`, by each angle, or by its opposite if `back`.
fn turn(
    backend: &Backend,
    batch: &mut Batch,
    params: &RotateParams,
    frequencies: &Buffer,
    spans: &[Span],
    [x, out]: [&Buffer; 2],
    back: bool,
) -> Result<()> {
    let scalar = Scalar::new(params.dtype)?;
    check_rotate::<Backend>(params, frequencies, spans, x, out)?;
    let p = params;
    let width = p.heads * p.dim;
    let threads = p.rotated / 2 + p.dim - p.rotated;
    let first = match p.channels {
        Channels::First => 0,
        Channels::Last => p.dim - p.rotated,
    };
    let adjacent = usize::from(p.pairs == Pairs::Adjacent);
    let kernel = Kernel::new(Family::Attn, "rotate", &[scalar.to_string()]);
    let spans: Vec<&Span> = spans.iter().filter(|span| span.rows > 0).collect();
    // Kernels count places in 32 bits: every span's are checked before any is recorded.
    for span in &spans {
        constant(span.start + (span.rows - 1) * p.stride)?;
    }
    let mut at = 0;
    for span in spans {
        let launch = Launch {
            kernel: kernel.clone(),
            grid: Grid::Threads([threads, p.heads, span.rows]),
            group: [threads.min(32), 1, 1],
        };
        let rows = |buffer| view(buffer).part(p.dtype, at * width, span.rows * width);
        let buffers = [
            (rows(x), Use::Read),
            (view(frequencies), Use::Read),
            (rows(out), Use::Write),
        ];
        let sizes = [
            p.heads,
            p.dim,
            p.rotated,
            span.start,
            p.stride,
            first,
            adjacent,
            usize::from(back),
        ];
        let mut words = [0; 8];
        for (word, size) in words.iter_mut().zip(sizes) {
            *word = constant(size)?;
        }
        let arguments = Arguments::in_order(buffers, words);
        // SAFETY: the span's rows of `x` and `out` hold its heads, and the frequencies one a pair.
        unsafe { base::launch(backend, batch, &launch, arguments) }?;
        at += span.rows;
    }
    Ok(())
}
