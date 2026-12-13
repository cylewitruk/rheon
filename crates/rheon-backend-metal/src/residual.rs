//! Residuals.

use rheon_core::{
    Batch as _, DType, Error, Result, TensorDesc, TensorView, backend::Backend as _, ir::Mix,
};
use rheon_layers::{
    base::{Add as _, NormParams, RmsNorm as _, RmsNormOnce as _},
    residual::{
        ExactResidual, HyperConnections, HyperParams, HyperWeights, Merge, MixesFrom, NormRounding,
        Plain, PlainParams, PlainWeights, PreFrom, Residual, Streams, WriteBack, check_enter,
        check_exit, check_merge, check_start, previous_pre,
    },
};

use crate::{
    Backend, Batch, Buffer,
    access::Use,
    base::{self, Launch, Scalar, Size, constant, view},
    dispatch::{Arguments, Grid},
    kernels::{Family, Kernel},
};

/// Streams whose matrix a thread has room for.
const OWN: usize = 16;

/// The kernels' constants: a flat norm that writes rows as they are, mixes of raw rows, and a write-back rounded once.
const FLAT_RAW: usize = 374;
const WEIGH_RAW: usize = 375;
const EXPAND_ONCE: usize = 376;

/// Records the first streams.
pub fn start(
    backend: &Backend,
    batch: &mut Batch,
    params: &impl Streams,
    x: &Buffer,
    streams: &Buffer,
) -> Result<()> {
    let scalar = Scalar::new(params.dtype())?;
    let rows = check_start(params, x, streams)?;
    let hidden = params.hidden();
    let spread = Launch {
        kernel: Kernel::new(Family::Residual, "spread", &[scalar.to_string()]),
        grid: Grid::Threads([hidden, params.count(), rows]),
        group: [hidden.min(32), 1, 1],
    };
    let buffers = [(view(x), Use::Read), (view(streams), Use::Write)];
    let arguments = Arguments::in_order(buffers, [constant(hidden)?]);
    // SAFETY: the buffers hold `rows` rows, of one stream and of all.
    unsafe { base::launch(backend, batch, &spread, arguments) }
}

impl Residual<Plain> for Backend {
    fn start(
        &self,
        batch: &mut Batch,
        params: &PlainParams,
        x: &Buffer,
        streams: &mut Buffer,
    ) -> Result<()> {
        start(self, batch, params, x, streams)
    }

    fn enter(
        &self,
        batch: &mut Batch,
        params: &PlainParams,
        weights: &PlainWeights<Self>,
        streams: &Buffer,
        _: Option<&Mix<Self>>,
        input: &mut Buffer,
    ) -> Result<Mix<Self>> {
        Residual::<Plain>::merge(self, batch, params, &weights.norm, streams, None, input)?;
        Ok(Mix::Unit)
    }

    fn exit(
        &self,
        batch: &mut Batch,
        params: &PlainParams,
        streams: &Buffer,
        output: &Buffer,
        mix: &Mix<Self>,
        next: &mut Buffer,
    ) -> Result<()> {
        let Mix::Unit = mix else {
            return Err(Error::Shape("a plain residual has no mix".into()));
        };
        check_start(params, output, streams)?;
        self.add(batch, params.dtype, streams, output, next)
    }

    fn merge(
        &self,
        batch: &mut Batch,
        params: &PlainParams,
        norm: &Buffer,
        streams: &Buffer,
        _: Option<&Mix<Self>>,
        out: &mut Buffer,
    ) -> Result<()> {
        check_merge(params, norm, streams, out)?;
        let norms = NormParams {
            dtype: params.dtype,
            width: params.hidden,
            eps: params.norm_eps,
        };
        match params.rounding {
            NormRounding::Twice => self.rms_norm(batch, &norms, norm, streams, out),
            NormRounding::Once => self.rms_norm_once(batch, &norms, Some(norm), streams, out),
        }
    }
}

/// Every row is a launch's thread, or a threadgroup of its own.
impl ExactResidual<Plain> for Backend {}

impl Residual<HyperConnections> for Backend {
    fn start(
        &self,
        batch: &mut Batch,
        params: &HyperParams,
        x: &Buffer,
        streams: &mut Buffer,
    ) -> Result<()> {
        start(self, batch, params, x, streams)
    }

    fn enter(
        &self,
        batch: &mut Batch,
        params: &HyperParams,
        weights: &HyperWeights<Self>,
        streams: &Buffer,
        previous: Option<&Mix<Self>>,
        input: &mut Buffer,
    ) -> Result<Mix<Self>> {
        let layer = Layer::new(self, params)?;
        let rows = check_enter(params, weights, streams, input)?;
        let arithmetic = params.arithmetic;
        let previous = if arithmetic.pre == PreFrom::Previous {
            Some(layer.previous(rows, previous)?)
        } else {
            None
        };
        let raw = arithmetic.mixes == MixesFrom::Raw;
        let rounds = constant(params.rounds)?;
        let (width, mixes) = (params.streams * params.hidden, params.mixes());
        let size = Size {
            rows,
            inputs: width,
            outputs: mixes,
            together: mixes,
        };
        size.check_offsets(mixes, width.checked_mul(8))?;
        let values = |width| self.alloc(&TensorDesc::new(DType::F32, [rows, width]));
        let (flat, product, pre) = (values(width)?, values(mixes)?, values(params.streams)?);
        let (post, comb) = (
            self.alloc(&params.post(rows))?,
            self.alloc(&params.comb(rows))?,
        );
        let collapsed = self.alloc(&params.rows(rows))?;
        let inverses = raw.then(|| values(1)).transpose()?;
        batch.atomically(|batch| {
            let views = [&weights.mix, &flat, &product].map(view);
            let mixes = [&product, &pre, &post, &comb];
            let reads = previous.as_ref().map_or(&pre, Pre::buffer);
            // SAFETY: the buffers hold `rows` rows of what they are for, and the weights are checked.
            unsafe {
                layer.flatten(batch, rows, streams, &flat, inverses.as_ref())?;
                base::by_outputs(self, batch, Scalar::F32, views, size)?;
                layer.weigh(batch, rows, rounds, weights, mixes, inverses.as_ref())?;
                layer.collapse(batch, rows, [streams, reads, &collapsed])?;
            }
            layer.norm(batch, &weights.norm, &collapsed, input)
        })?;
        let carried = arithmetic.carries_pre().then_some(pre);
        Ok(Mix::Buffers(
            [post, comb].into_iter().chain(carried).collect(),
        ))
    }

    fn exit(
        &self,
        batch: &mut Batch,
        params: &HyperParams,
        streams: &Buffer,
        output: &Buffer,
        mix: &Mix<Self>,
        next: &mut Buffer,
    ) -> Result<()> {
        let layer = Layer::new(self, params)?;
        let (rows, [post, comb]) = check_exit(params, streams, output, mix, next)?;
        let once = params.arithmetic.write_back == WriteBack::Once;
        let expand = Launch {
            kernel: layer
                .kernel("expand")
                .with_constants(&[(EXPAND_ONCE, once)]),
            grid: Grid::Threads([params.hidden, params.streams, rows]),
            group: [params.hidden.min(32), 1, 1],
        };
        let buffers = [streams, output, post, comb].map(|buffer| (view(buffer), Use::Read));
        let [streams, output, post, comb] = buffers;
        let buffers = [streams, output, post, comb, (view(next), Use::Write)];
        let arguments = Arguments::in_order(buffers, [constant(params.hidden)?]);
        // SAFETY: the buffers hold `rows` rows of what they are for.
        unsafe { base::launch(self, batch, &expand, arguments) }
    }

    fn merge(
        &self,
        batch: &mut Batch,
        params: &HyperParams,
        norm: &Buffer,
        streams: &Buffer,
        previous: Option<&Mix<Self>>,
        out: &mut Buffer,
    ) -> Result<()> {
        let layer = Layer::new(self, params)?;
        let rows = check_merge(params, norm, streams, out)?;
        let merged = self.alloc(&params.rows(rows))?;
        let pre = match params.arithmetic.merge {
            Merge::Mean => None,
            Merge::ByPre => Some(layer.previous(rows, previous)?),
        };
        batch.atomically(|batch| {
            if let Some(pre) = &pre {
                let buffers = [streams, pre.buffer(), &merged];
                // SAFETY: the buffers hold `rows` rows of what they are for.
                unsafe { layer.collapse(batch, rows, buffers) }?;
            } else {
                let buffers = [(view(streams), Use::Read), (view(&merged), Use::Write)];
                let arguments = Arguments::in_order(buffers, [constant(params.hidden)?]);
                // SAFETY: the buffers hold `rows` rows, of all streams and of one.
                unsafe { layer.values(batch, "merge", rows, arguments) }?;
            }
            layer.norm(batch, norm, &merged, out)
        })
    }
}

/// Every row is a launch's thread, or a threadgroup of its own.
impl ExactResidual<HyperConnections> for Backend {}

/// The `pre` a sublayer's streams are read by: one a mix carries, or the first sublayer's.
enum Pre<'a> {
    Carried(&'a Buffer),
    First(Buffer),
}

impl Pre<'_> {
    fn buffer(&self) -> &Buffer {
        match self {
            Self::Carried(buffer) => buffer,
            Self::First(buffer) => buffer,
        }
    }
}

/// Records the launches of hyper-connections.
struct Layer<'a> {
    backend: &'a Backend,
    params: &'a HyperParams,
    scalar: Scalar,
}

impl<'a> Layer<'a> {
    fn new(backend: &'a Backend, params: &'a HyperParams) -> Result<Self> {
        Ok(Self {
            backend,
            params,
            scalar: Scalar::new(params.dtype)?,
        })
    }

    fn norms(&self) -> NormParams {
        NormParams {
            dtype: self.params.dtype,
            width: self.params.hidden,
            eps: self.params.norm_eps,
        }
    }

    /// Records `x` normed by `weight`, rounded as the arithmetic says.
    fn norm(&self, batch: &mut Batch, weight: &Buffer, x: &Buffer, out: &mut Buffer) -> Result<()> {
        let (backend, norms) = (self.backend, self.norms());
        match self.params.arithmetic.norm {
            NormRounding::Twice => backend.rms_norm(batch, &norms, weight, x, out),
            NormRounding::Once => backend.rms_norm_once(batch, &norms, Some(weight), x, out),
        }
    }

    /// The `pre` of `rows` rows that the previous sublayer's mix carries, or, without one, the first sublayer's: `[1, 0, …, 0]`.
    fn previous<'m>(&self, rows: usize, previous: Option<&'m Mix<Backend>>) -> Result<Pre<'m>> {
        if let Some(pre) = previous_pre(self.params, rows, previous)? {
            return Ok(Pre::Carried(pre));
        }
        let first = (0..rows * self.params.streams).map(|at| {
            if at % self.params.streams == 0 {
                1.0_f32
            } else {
                0.0
            }
        });
        let bytes: Vec<u8> = first.flat_map(f32::to_ne_bytes).collect();
        let desc = TensorDesc::new(DType::F32, [rows, self.params.streams]);
        Ok(Pre::First(
            self.backend.upload(&TensorView::new(desc, &bytes)?)?,
        ))
    }

    fn kernel(&self, template: &'static str) -> Kernel {
        let arguments = [self.scalar.to_string(), self.params.streams.to_string()];
        Kernel::new(Family::Residual, template, &arguments)
    }

    /// Records a launch with a thread per channel of `rows` rows.
    ///
    /// # Safety
    ///
    /// As for [`base::launch`].
    unsafe fn values(
        &self,
        batch: &mut Batch,
        template: &'static str,
        rows: usize,
        arguments: Arguments,
    ) -> Result<()> {
        let grid = [self.params.hidden, rows];
        // SAFETY: as for this function.
        unsafe { base::values(self.backend, batch, self.kernel(template), grid, arguments) }
    }

    /// Records the norm of `rows` rows' streams, each row as one, in `f32`; or, with `inverses`, the rows as they are, in `f32`, and
    /// each one's inverse RMS there.
    ///
    /// # Safety
    ///
    /// Both buffers must hold the rows.
    unsafe fn flatten(
        &self,
        batch: &mut Batch,
        rows: usize,
        streams: &Buffer,
        out: &Buffer,
        inverses: Option<&Buffer>,
    ) -> Result<()> {
        let width = self.params.streams * self.params.hidden;
        let mut launch = base::flat_norm(self.scalar, width, rows);
        launch.kernel = launch
            .kernel
            .with_constants(&[(FLAT_RAW, inverses.is_some())]);
        let mut arguments = Arguments::default()
            .buffer(0, view(streams), Use::Read)
            .buffer(1, view(out), Use::Write)
            .constant(2, self.params.norm_eps.to_ne_bytes())
            .constant(3, constant(width)?.to_ne_bytes());
        if let Some(inverses) = inverses {
            arguments = arguments.buffer(4, view(inverses), Use::Write);
        }
        // SAFETY: as for this function.
        unsafe { base::launch(self.backend, batch, &launch, arguments) }
    }

    /// Records what `rows` rows' mixes say: `pre`, `post` and `comb`; each mix first times its row's inverse RMS, with `inverses`.
    ///
    /// # Safety
    ///
    /// The buffers must hold the rows' mixes, `pre`, `post` and `comb`, and the weights be checked.
    unsafe fn weigh(
        &self,
        batch: &mut Batch,
        rows: usize,
        rounds: i32,
        weights: &HyperWeights<Backend>,
        [mixes, pre, post, comb]: [&Buffer; 4],
        inverses: Option<&Buffer>,
    ) -> Result<()> {
        let streams = self.params.streams;
        let template = [streams.to_string(), (streams > OWN).to_string()];
        let launch = Launch {
            kernel: Kernel::new(Family::Residual, "weigh", &template)
                .with_constants(&[(WEIGH_RAW, inverses.is_some())]),
            grid: Grid::Threads([rows, 1, 1]),
            group: [rows.min(32), 1, 1],
        };
        let buffers = [
            (view(mixes), Use::Read),
            (view(&weights.base), Use::Read),
            (view(&weights.scale), Use::Read),
            (view(pre), Use::Write),
            (view(post), Use::Write),
            (view(comb), Use::Write),
        ];
        let mut arguments =
            Arguments::in_order(buffers, [rounds]).constant(7, self.params.mix_eps.to_ne_bytes());
        if let Some(inverses) = inverses {
            arguments = arguments.buffer(8, view(inverses), Use::Read);
        }
        // SAFETY: as for this function.
        unsafe { base::launch(self.backend, batch, &launch, arguments) }
    }

    /// Records `rows` rows' streams, weighted and added.
    ///
    /// # Safety
    ///
    /// The buffers must hold the rows' streams, `pre`, and sums.
    unsafe fn collapse(
        &self,
        batch: &mut Batch,
        rows: usize,
        [streams, pre, out]: [&Buffer; 3],
    ) -> Result<()> {
        let buffers = [
            (view(streams), Use::Read),
            (view(pre), Use::Read),
            (view(out), Use::Write),
        ];
        let arguments = Arguments::in_order(buffers, [constant(self.params.hidden)?]);
        // SAFETY: as for this function.
        unsafe { self.values(batch, "collapse", rows, arguments) }
    }
}

#[cfg(test)]
mod tests {
    use std::assert_matches;

    use rheon_core::{Backend as _, Queue as _};

    use crate::buffer;

    use rheon_layers::residual::HyperArithmetic;

    use super::{
        Backend, Batch, Buffer, DType, Error, HyperConnections, HyperParams, HyperWeights, Mix,
        Residual, Result, Streams as _, Use,
    };

    const PARAMS: HyperParams = HyperParams {
        dtype: DType::BF16,
        hidden: 6,
        streams: 4,
        norm_eps: 1e-5,
        mix_eps: 1e-6,
        rounds: 2,
        arithmetic: HyperArithmetic::DEFAULT,
    };

    /// A sublayer's buffers, and what entering and leaving it records.
    struct Call {
        weights: HyperWeights<Backend>,
        streams: Buffer,
        input: Buffer,
        next: Buffer,
        batch: Batch,
        done: Result<Mix<Backend>>,
    }

    type Kind = HyperConnections;

    fn call(scales: usize) -> Call {
        let backend = Backend::new().unwrap();
        let f32s = |len: usize| buffer(&backend, DType::F32, [len]);
        let weights = HyperWeights {
            norm: f32s(6),
            mix: f32s(24 * 24),
            base: f32s(24),
            scale: f32s(scales),
        };
        let of = |desc| backend.alloc(&desc).unwrap();
        let streams = of(PARAMS.streams(2));
        let (mut input, output) = (of(PARAMS.rows(2)), of(PARAMS.rows(2)));
        let mut next = of(PARAMS.streams(2));
        let mut batch = backend.new_queue().unwrap().batch();
        let done = Residual::<Kind>::enter(
            &backend, &mut batch, &PARAMS, &weights, &streams, None, &mut input,
        )
        .and_then(|mix| {
            let batch = &mut batch;
            Residual::<Kind>::exit(&backend, batch, &PARAMS, &streams, &output, &mix, &mut next)?;
            Ok(mix)
        });
        Call {
            weights,
            streams,
            input,
            next,
            batch,
            done,
        }
    }

    #[test]
    fn launches_say_what_they_read_and_write() {
        let call = call(3);
        let Mix::Buffers(mix) = call.done.unwrap() else {
            panic!("no mix")
        };
        let launches = call.batch.launches();
        // The flat norm, the product, the mixes, the input and its norm; and the streams after it.
        assert_eq!(launches.len(), 6);
        let of = |at: usize, mode: Use| -> Vec<u64> {
            let (_, uses) = &launches[at];
            let uses = uses.iter().filter(|(_, used)| *used == mode);
            uses.map(|(id, _)| *id).collect()
        };
        let (read, written) = (|at| of(at, Use::Read), |at| of(at, Use::Write));
        let id = |buffer: &Buffer| buffer.0.id();
        let w = &call.weights;
        assert_eq!(read(0), [id(&call.streams)]);
        assert_eq!(read(1), [id(&w.mix), written(0)[0]]);
        assert_eq!(read(2), [written(1)[0], id(&w.base), id(&w.scale)]);
        assert_eq!(written(2)[1..], [id(&mix[0]), id(&mix[1])]);
        assert_eq!(read(3), [id(&call.streams), written(2)[0]]);
        assert_eq!(read(4), [written(3)[0], id(&w.norm)]);
        assert_eq!(written(4), [id(&call.input)]);
        assert_eq!(read(5)[0], id(&call.streams));
        assert_eq!(read(5)[2..], [id(&mix[0]), id(&mix[1])]);
        assert_eq!(written(5), [id(&call.next)]);
    }

    #[test]
    fn calls_that_fail_record_nothing() {
        let call = call(2);
        assert_matches!(call.done, Err(Error::Shape(_)));
        assert_eq!(call.batch.launches(), []);
    }
}
