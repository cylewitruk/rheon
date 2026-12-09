//! Rotation of heads by their row's place.

use rheon_core::{Error, Result};
use rheon_layers_attn::{Rotate, RotateParams, Span, check_rotate};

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
        let scalar = Scalar::new(params.dtype)?;
        check_rotate::<Self>(params, frequencies, spans, x, out)?;
        if !params.plain() {
            return Err(Error::Unsupported(
                "rotations other than of a head's first channels, paired by halves",
            ));
        }
        let p = params;
        let width = p.heads * p.dim;
        let threads = p.rotated / 2 + p.dim - p.rotated;
        let kernel = Kernel::new(Family::Attn, "rotate", &[scalar.to_string()]);
        let mut first = 0;
        for span in spans.iter().filter(|span| span.rows > 0) {
            // Kernels count places in 32 bits.
            constant(span.start + (span.rows - 1) * p.stride)?;
            let launch = Launch {
                kernel: kernel.clone(),
                grid: Grid::Threads([threads, p.heads, span.rows]),
                group: [threads.min(32), 1, 1],
            };
            let rows = |buffer| view(buffer).part(p.dtype, first * width, span.rows * width);
            let buffers = [
                (rows(x), Use::Read),
                (view(frequencies), Use::Read),
                (rows(&*out), Use::Write),
            ];
            let sizes = [p.heads, p.dim, p.rotated, span.start, p.stride].map(constant);
            let [heads, dim, rotated, start, stride] = sizes;
            let arguments = Arguments::in_order(buffers, [heads?, dim?, rotated?, start?, stride?]);
            // SAFETY: the span's rows of `x` and `out` hold its heads, and the frequencies one a pair.
            unsafe { base::launch(self, batch, &launch, arguments) }?;
            first += span.rows;
        }
        Ok(())
    }
}
