//! Gated streams: Qwen4's hyper-connections. A mixer is three launches: the norm, then `down` and `inject`, then `up` with the gate
//! and the mean. A launch less (each threadgroup of `down` norming its rows itself) and a single launch (a threadgroup per tile
//! of channels computing all of the low-rank values itself) were measured too; both were slower in every case.

use rheon_core::{
    Batch as _, DeviceBuffer as _, Error, Result, TensorDesc, backend::Backend as _, ir::Mix,
};
use rheon_layers::residual::{
    ExactResidual, GatedParams, GatedStreams, GatedWeights, Residual, Streams as _, check_gated,
    check_start,
};

use crate::{
    Backend, Batch, Buffer,
    access::Use,
    base::{self, Launch, Scalar, aligned, constant, tile, view},
    dispatch::{Arguments, Grid},
    kernels::{Family, Kernel},
    residual::start,
};

/// SIMD groups of a product of `down` or `inject`, and of a stream's norm.
const DOWN: usize = 8;

/// Threads of a SIMD group.
const SIMD: usize = 32;

/// The index of the function constant that says whether a mixer injects.
const INJECTS: usize = 310;

/// Records the launches of one mixer.
struct Mixer<'a> {
    backend: &'a Backend,
    params: &'a GatedParams,
    weights: &'a GatedWeights<Backend>,
    rows: usize,
    types: [String; 2],
}

impl<'a> Mixer<'a> {
    fn new(
        backend: &'a Backend,
        params: &'a GatedParams,
        weights: &'a GatedWeights<Backend>,
        rows: usize,
    ) -> Result<Self> {
        if params.streams > SIMD {
            return Err(Error::Unsupported("more than 32 gated streams, on Metal"));
        }
        // Kernels count a row's values, the low-rank values and injections, and one step of a product past either, in 31 bits.
        constant(params.streams * params.hidden + 256 * DOWN)?;
        constant(params.rank + params.streams + 256 * DOWN)?;
        let [t, w] =
            [params.dtype, weights.stored].map(|dtype| Scalar::new(dtype).map(|s| s.to_string()));
        Ok(Self {
            backend,
            params,
            weights,
            rows,
            types: [t?, w?],
        })
    }

    fn values(&self, width: usize) -> Result<Buffer> {
        self.backend
            .alloc(&TensorDesc::new(self.params.dtype, [self.rows, width]))
    }

    fn kernel(&self, template: &'static str, more: &[&str], injects: bool) -> Kernel {
        let [t, w] = &self.types;
        let mut arguments = vec![t.clone()];
        if template != "gated_norm" {
            arguments.push(w.clone());
        }
        arguments.extend(more.iter().map(|&more| more.to_owned()));
        Kernel::new(Family::Residual, template, &arguments).with_constants(&[(INJECTS, injects)])
    }

    fn sizes<const N: usize>(values: [usize; N]) -> Result<[i32; N]> {
        let mut out = [0; N];
        for (out, value) in out.iter_mut().zip(values) {
            *out = constant(value)?;
        }
        Ok(out)
    }

    /// Records the mixer of `streams` into `out`, and how much each stream gets into `inject`, if given.
    fn record(
        &self,
        batch: &mut Batch,
        streams: &Buffer,
        out: &Buffer,
        inject: Option<&Buffer>,
    ) -> Result<()> {
        let p = self.params;
        let (n, low) = (self.values(p.streams * p.hidden)?, self.values(p.rank)?);
        batch.atomically(|batch| {
            // SAFETY: each buffer holds `rows` rows of what it is for, and the weights are checked.
            unsafe {
                self.norm(batch, streams, &n)?;
                self.low(batch, &n, &low, inject)?;
                self.up(batch, &n, &low, out)
            }
        })
    }

    /// Records the normed streams into `n`.
    ///
    /// # Safety
    ///
    /// The buffers must hold `rows` rows of all streams.
    unsafe fn norm(&self, batch: &mut Batch, streams: &Buffer, n: &Buffer) -> Result<()> {
        let p = self.params;
        let launch = Launch {
            kernel: self.kernel("gated_norm", &[], false),
            grid: Grid::Groups([p.streams, self.rows, 1]),
            group: [DOWN * SIMD, 1, 1],
        };
        let buffers = [
            (view(streams), Use::Read),
            (view(&self.weights.norm), Use::Read),
            (view(n), Use::Write),
        ];
        let arguments = Arguments::in_order(buffers, [constant(p.hidden)?])
            .constant(4, p.norm_eps.to_ne_bytes());
        // SAFETY: as for this function.
        unsafe { base::launch(self.backend, batch, &launch, arguments) }
    }

    /// Records the low-rank values of `n` into `low`, and the injection, if given.
    ///
    /// # Safety
    ///
    /// The buffers must hold `rows` rows of all streams, of the low-rank values, and of the injection.
    unsafe fn low(
        &self,
        batch: &mut Batch,
        n: &Buffer,
        low: &Buffer,
        inject: Option<&Buffer>,
    ) -> Result<()> {
        let p = self.params;
        let injects = inject.zip(self.weights.inject.as_ref());
        let outputs = p.rank + injects.map_or(0, |_| p.streams);
        let (tile, made) = tile(self.rows);
        let launch = Launch {
            kernel: self.kernel("gated_low", &[&made], injects.is_some()),
            grid: Grid::Groups([outputs, self.rows.div_ceil(tile), 1]),
            group: [DOWN * SIMD, 1, 1],
        };
        let buffers = [
            (view(n), Use::Read),
            (view(&self.weights.down), Use::Read),
            (view(low), Use::Write),
        ];
        let mut read = vec![n, &self.weights.down];
        read.extend(injects.map(|(_, weights)| weights));
        let sizes = Self::sizes([p.hidden, p.streams, p.rank, self.rows, aligned(&read)])?;
        let mut arguments = Arguments::in_order(buffers, sizes);
        if let Some((out, weights)) = injects {
            arguments =
                arguments
                    .buffer(8, view(weights), Use::Read)
                    .buffer(9, view(out), Use::Write);
        }
        // SAFETY: as for this function.
        unsafe { base::launch(self.backend, batch, &launch, arguments) }
    }

    /// Records each channel's gated streams and their mean into `out`.
    ///
    /// # Safety
    ///
    /// The buffers must hold `rows` rows of all streams, of the low-rank values, and of one stream.
    unsafe fn up(&self, batch: &mut Batch, n: &Buffer, low: &Buffer, out: &Buffer) -> Result<()> {
        let p = self.params;
        let (tile, made) = tile(self.rows);
        let launch = Launch {
            kernel: self.kernel("gated_up", &[&made], false),
            grid: Grid::Groups([p.hidden, self.rows.div_ceil(tile), 1]),
            group: [p.streams * SIMD, 1, 1],
        };
        let buffers = [
            (view(n), Use::Read),
            (view(low), Use::Read),
            (view(&self.weights.up), Use::Read),
            (view(out), Use::Write),
        ];
        let read = aligned(&[low, &self.weights.up]);
        let sizes = Self::sizes([p.hidden, p.streams, p.rank, self.rows, read])?;
        // SAFETY: as for this function.
        unsafe {
            base::launch(
                self.backend,
                batch,
                &launch,
                Arguments::in_order(buffers, sizes),
            )
        }
    }
}

impl Residual<GatedStreams> for Backend {
    fn start(
        &self,
        batch: &mut Batch,
        params: &GatedParams,
        x: &Buffer,
        streams: &mut Buffer,
    ) -> Result<()> {
        start(self, batch, params, x, streams)
    }

    fn enter(
        &self,
        batch: &mut Batch,
        params: &GatedParams,
        weights: &GatedWeights<Self>,
        streams: &Buffer,
        _: Option<&Mix<Self>>,
        input: &mut Buffer,
    ) -> Result<Mix<Self>> {
        let rows = check_gated(params, weights, true, streams, input)?;
        let inject = self.alloc_unset(&params.inject(rows))?;
        let mixer = Mixer::new(self, params, weights, rows)?;
        mixer.record(batch, streams, input, Some(&inject))?;
        Ok(Mix::Buffers(vec![inject]))
    }

    fn exit(
        &self,
        batch: &mut Batch,
        params: &GatedParams,
        streams: &Buffer,
        output: &Buffer,
        mix: &Mix<Self>,
        next: &mut Buffer,
    ) -> Result<()> {
        let rows = check_start(params, output, streams)?;
        params.streams(rows).check_bytes(next.byte_len())?;
        let Mix::Buffers(mix) = mix else {
            return Err(Error::Shape("gated streams need their mix".into()));
        };
        let [inject] = &mix[..] else {
            return Err(Error::Shape("a gated mix is its injection".into()));
        };
        params.inject(rows).check_bytes(inject.byte_len())?;
        let scalar = Scalar::new(params.dtype)?;
        let launch = Launch {
            kernel: Kernel::new(Family::Residual, "gated_inject", &[scalar.to_string()]),
            grid: Grid::Threads([params.hidden, params.streams, rows]),
            group: [params.hidden.min(SIMD), 1, 1],
        };
        let buffers = [
            (view(streams), Use::Read),
            (view(output), Use::Read),
            (view(inject), Use::Read),
            (view(next), Use::Write),
        ];
        let arguments = Arguments::in_order(buffers, [constant(params.hidden)?]);
        // SAFETY: the buffers hold `rows` rows of what they are for.
        unsafe { base::launch(self, batch, &launch, arguments) }
    }

    fn merge(
        &self,
        batch: &mut Batch,
        params: &GatedParams,
        last: &GatedWeights<Self>,
        streams: &Buffer,
        _: Option<&Mix<Self>>,
        out: &mut Buffer,
    ) -> Result<()> {
        let rows = check_gated(params, last, false, streams, out)?;
        let mixer = Mixer::new(self, params, last, rows)?;
        mixer.record(batch, streams, out, None)
    }
}

/// Every row is computed on its own: a tile's rows are summed apart, in the same order.
impl ExactResidual<GatedStreams> for Backend {}
