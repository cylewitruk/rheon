//! Matrix uploads, products, gathers, row operations and dense blocks.

use std::slice;

use rheon_core::{
    CacheRows, DType, Dense, DenseLayout, DenseTensors, Error, HostMatrix as _, QuantFormat,
    Result, TensorDesc, TensorView, WeightArithmetic,
    backend::{Backend as _, Batch as _, DeviceBuffer as _},
    ir::Mix,
};
use rheon_layers::{
    base::{
        Add, BestTokens, BiasedLinear, Binary, ChooseTokens, Choosing, ChoosingOn as _, CopyRows,
        Elementwise, Embedding, Keep, LayerNorm, Linear, NormParams, OnHost, Operation, Reads,
        RmsNorm, RmsNormOnce, Term, Unary, Usage, check_layer_norm,
    },
    ffn::{
        FeedForward, SwigluActivation, SwigluParams, SwigluRounding, SwigluTerms, SwigluWeights,
        swiglu_with,
    },
    residual::{
        NormRounding, Plain, PlainParams, PlainWeights, Residual, check_merge, check_start,
        plain_exit,
    },
};
use rheon_queue::access::Use;
use rheon_sample::Chooser;

use crate::{
    Backend, Batch, Buffer, Projection, VulkanError,
    dispatch::{
        Binding, Kernel, activation, checked_tokens, dispatch, kind, mismatch, owns, read, word,
        write,
    },
    matrix::{self, Packed},
};

/// An uploaded matrix, in checkpoint order [outputs, inputs].
pub struct Matrix {
    /// Widths of the stored rows and columns.
    pub shape: [usize; 2],
    /// Plain values or packed codes.
    pub weight: Buffer,
    /// Plain type or group scalar type.
    pub dtype: DType,
    /// Extra arrays when stored as codes.
    pub packed: Option<Packed>,
}

impl Matrix {
    /// Check the dimensions expected by a composite layer before allocating scratch.
    pub fn check(&self, rows: usize, cols: usize) -> Result<()> {
        if self.shape != [rows, cols] {
            return Err(mismatch("feed-forward matrix shape"));
        }
        Ok(())
    }
}

/// Formats that can upload weights into the same matrix representation.
pub trait Upload: QuantFormat {
    /// Validate and upload all parts.
    fn upload_matrix(backend: &Backend, tensors: &Self::Tensors<'_>) -> Result<Matrix>;
}

impl Upload for Dense {
    fn upload_matrix(backend: &Backend, tensors: &DenseTensors<'_>) -> Result<Matrix> {
        backend.device.forward(Kernel::Base)?;
        let shape = tensors.shape();
        if shape.contains(&0) {
            return Err(mismatch("empty dense matrix"));
        }
        let dtype = tensors.layout().dtype();
        kind(dtype)?;
        let values = tensors.plain_bytes()?;
        let weight = backend.upload(&TensorView::new(TensorDesc::new(dtype, shape), &values)?)?;
        Ok(Matrix {
            shape,
            weight,
            dtype,
            packed: None,
        })
    }
}

impl Reads<DenseLayout> for Backend {
    fn reads(&self, usage: Usage, layout: &DenseLayout) -> Result<()> {
        self.device.forward_pipelines.require(Kernel::Base)?;
        activation(usage.dtype)?;
        match layout {
            DenseLayout::Plain(dtype) => kind(*dtype).map(drop),
            DenseLayout::Escaped { .. } => Err(Error::capability(VulkanError::Operand(
                "escaped weights need decoding",
            ))),
        }
    }
    fn key(&self) -> u32 {
        0x564B_0001 | (self.device.forward_pipelines.matrix_read_key() << 8)
    }
}

/// What a product adds after the last term of each dot product.
#[derive(Clone, Copy)]
pub enum Addend<'a> {
    /// A forward bias broadcast across rows.
    Bias(&'a Buffer),
    /// The existing f32 gradient at the same row and column.
    Gradient,
}

impl<'a> Addend<'a> {
    /// A gradient already has a write binding for its destination.
    pub fn binding(self) -> Binding<'a> {
        match self {
            Self::Bias(bias) => read(bias),
            Self::Gradient => None,
        }
    }
}

/// Each product finishes its sum before adding a bias or a prior gradient.
#[expect(clippy::too_many_arguments, reason = "matrix operation and bindings")]
pub fn product(
    backend: &Backend,
    batch: &mut Batch,
    dtype: DType,
    arithmetic: WeightArithmetic,
    transposed: bool,
    matrix: &Matrix,
    addend: Option<Addend<'_>>,
    [x, out]: [&Buffer; 2],
    output: DType,
) -> Result<()> {
    let [to, from] = if transposed {
        [matrix.shape[1], matrix.shape[0]]
    } else {
        matrix.shape
    };
    let rows = TensorDesc::count_rows(dtype, from, x.byte_len())?;
    TensorDesc::new(output, [rows, to]).check_bytes(out.byte_len())?;
    if let Some(Addend::Bias(b)) = addend {
        TensorDesc::new(DType::F32, [to]).check_bytes(b.byte_len())?;
    }
    if matrix.packed.is_some() {
        let op = if transposed {
            Operation::Transposed
        } else if addend.is_some() {
            Operation::Biased
        } else {
            Operation::Forward
        };
        return matrix::products(
            backend,
            batch,
            Usage::new(op, dtype, arithmetic),
            slice::from_ref(matrix),
            addend,
            x,
            out,
            output,
        );
    }
    let (count, op) = match backend.projection {
        Projection::Scalar => (rows * to, 0),
        Projection::PairRows => (rows.div_ceil(2) * to, 8),
        Projection::PairColumns => (rows * to.div_ceil(2), 9),
    };
    dispatch(
        backend,
        batch,
        Kernel::Base,
        count,
        op,
        &[
            write(out),
            read(x),
            read(&matrix.weight),
            addend.and_then(Addend::binding),
        ],
        &[
            activation(dtype)?,
            word(from)?,
            word(to)?,
            kind(matrix.dtype)?,
            u32::from(transposed),
            activation(output)?,
            word(rows)?,
            u32::from(matches!(addend, Some(Addend::Gradient))),
        ],
    )
}

impl<Q: Upload> Linear<Q> for Backend {
    type Matrix = Matrix;
    fn matrix(&self, tensors: &Q::Tensors<'_>) -> Result<Matrix> {
        Q::upload_matrix(self, tensors)
    }
    fn shape(&self, matrix: &Matrix) -> [usize; 2] {
        matrix.shape
    }
    fn matmul(
        &self,
        batch: &mut Batch,
        dtype: DType,
        arithmetic: WeightArithmetic,
        matrix: &Matrix,
        x: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        product(
            self,
            batch,
            dtype,
            arithmetic,
            false,
            matrix,
            None,
            [x, out],
            dtype,
        )
    }
    fn matmul_transposed(
        &self,
        batch: &mut Batch,
        dtype: DType,
        arithmetic: WeightArithmetic,
        matrix: &Matrix,
        x: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        product(
            self,
            batch,
            dtype,
            arithmetic,
            true,
            matrix,
            None,
            [x, out],
            dtype,
        )
    }
    fn matmul_wide(
        &self,
        batch: &mut Batch,
        dtype: DType,
        arithmetic: WeightArithmetic,
        matrix: &Matrix,
        x: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        product(
            self,
            batch,
            dtype,
            arithmetic,
            false,
            matrix,
            None,
            [x, out],
            DType::F32,
        )
    }
}
impl<Q: Upload> BiasedLinear<Q> for Backend {
    fn matmul_biased(
        &self,
        batch: &mut Batch,
        dtype: DType,
        arithmetic: WeightArithmetic,
        matrix: &Matrix,
        bias: &Buffer,
        x: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        product(
            self,
            batch,
            dtype,
            arithmetic,
            false,
            matrix,
            Some(Addend::Bias(bias)),
            [x, out],
            dtype,
        )
    }
}

impl<Q: Upload> Embedding<Q> for Backend {
    fn embed(
        &self,
        batch: &mut Batch,
        dtype: DType,
        matrix: &Matrix,
        tokens: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        let [limit, width] = matrix.shape;
        let rows = TensorDesc::count_rows(DType::U32, 1, tokens.byte_len())?;
        TensorDesc::new(dtype, [rows, width]).check_bytes(out.byte_len())?;
        batch.atomically(|batch| {
            let checked = checked_tokens(self, batch, tokens, limit)?;
            if matrix.packed.is_some() {
                let usage = Usage::new(Operation::Embedding, dtype, WeightArithmetic::Stored);
                return matrix::products(
                    self,
                    batch,
                    usage,
                    slice::from_ref(matrix),
                    None,
                    &checked,
                    out,
                    dtype,
                );
            }
            dispatch(
                self,
                batch,
                Kernel::Base,
                rows * width,
                1,
                &[write(out), read(&checked), read(&matrix.weight)],
                &[activation(dtype)?, word(width)?, kind(matrix.dtype)?],
            )
        })
    }
}

impl CopyRows for Backend {
    fn copies(&self, _: usize) -> bool {
        self.device.forward(Kernel::Copy).is_ok()
    }

    fn copy_indexed(
        &self,
        batch: &mut Batch,
        width: usize,
        source: &Buffer,
        indices: &[usize],
        out: &mut Buffer,
    ) -> Result<()> {
        rheon_gpu_backward::moe::copy_indexed(self, batch, width, source, indices, out)
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "split each 64-bit offset into low and high words"
    )]
    fn copy_rows(
        &self,
        batch: &mut Batch,
        width: usize,
        from: &[CacheRows<'_, Self>],
        out: &mut Buffer,
    ) -> Result<()> {
        owns(self, &out.0)?;
        batch.atomically(|batch| {
            if from.is_empty() {
                self.device.forward(Kernel::Copy)?;
            }
            let mut dst = 0usize;
            for rows in from {
                let range = rows
                    .start
                    .checked_add(rows.rows)
                    .and_then(|end| Some(rows.start.checked_mul(width)?..end.checked_mul(width)?))
                    .filter(|range| range.end <= rows.buffer.byte_len())
                    .ok_or_else(|| mismatch("cache source range"))?;
                let src = range.start as u64;
                let offset = dst as u64;
                dst = dst
                    .checked_add(range.len())
                    .filter(|n| *n <= out.byte_len())
                    .ok_or_else(|| mismatch("cache destination range"))?;
                dispatch(
                    self,
                    batch,
                    Kernel::Copy,
                    range.len(),
                    0,
                    &[read(rows.buffer), write(out)],
                    &[
                        src as u32,
                        (src >> 32) as u32,
                        offset as u32,
                        (offset >> 32) as u32,
                    ],
                )?;
            }
            if dst != out.byte_len() {
                return Err(mismatch("cache destination size"));
            }
            Ok(())
        })
    }
}

impl Backend {
    /// RMS (once or twice rounded) or centered layer normalization.
    fn normalize(
        &self,
        batch: &mut Batch,
        p: &NormParams,
        weight: Option<&Buffer>,
        bias: Option<&Buffer>,
        [x, out]: [&Buffer; 2],
        mode: u32,
    ) -> Result<()> {
        let rows = TensorDesc::count_rows(p.dtype, p.width, x.byte_len())?;
        p.rows(rows).check_bytes(out.byte_len())?;
        let groups = weight.map_or(Ok(1), |w| {
            TensorDesc::count_rows(DType::F32, p.width, w.byte_len())
        })?;
        if (mode != 0 && groups != 1) || !rows.is_multiple_of(groups) {
            return Err(mismatch("norm weight groups"));
        }
        dispatch(
            self,
            batch,
            Kernel::Base,
            rows,
            2,
            &[
                write(out),
                read(x),
                weight.and_then(read),
                bias.and_then(read),
            ],
            &[
                activation(p.dtype)?,
                word(p.width)?,
                p.eps.to_bits(),
                word(groups)?,
                mode,
            ],
        )
    }
}

impl Add for Backend {
    fn add(
        &self,
        batch: &mut Batch,
        dtype: DType,
        a: &Buffer,
        b: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        self.binary(batch, dtype, Binary::Add, a, b, out)
    }
}

// The builder asks about device sampling independently of greedy best-token reads.
// Use the existing host chooser for all sampled or penalized requests.
impl ChooseTokens for Backend {
    fn chooses(&self, chooser: &Chooser, dtype: DType, width: usize) -> bool {
        OnHost.chooses(self, chooser, dtype, width)
    }

    fn choose_tokens(
        &self,
        batch: &mut Batch,
        dtype: DType,
        width: usize,
        scores: &Buffer,
        choosing: Choosing<'_>,
        out: &mut Buffer,
    ) -> Result<()> {
        OnHost.choose(self, batch, dtype, width, scores, choosing, out)
    }
}

impl BestTokens for Backend {
    fn best_tokens(
        &self,
        batch: &mut Batch,
        dtype: DType,
        width: usize,
        scores: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        let rows = TensorDesc::count_rows(dtype, width, scores.byte_len())?;
        TensorDesc::new(DType::U32, [rows]).check_bytes(out.byte_len())?;
        let width = u32::try_from(width).map_err(|_| mismatch("token width"))?;
        dispatch(
            self,
            batch,
            Kernel::Base,
            rows,
            5,
            &[write(out), read(scores)],
            &[activation(dtype)?, width],
        )
    }
}

/// Opcode and scalar arguments shared by elementwise operations and attention.
pub fn unary_args(op: Unary) -> [u32; 5] {
    let mut words = [0; 5];
    words[0] = match op {
        Unary::Copy => 0,
        Unary::Silu => 1,
        Unary::Sigmoid => 2,
        Unary::Relu => 3,
        Unary::Square => 4,
        Unary::Tanh => 5,
        Unary::Scale(by) => {
            words[1] = by.to_bits();
            6
        }
        Unary::Offset(by) => {
            words[1] = by.to_bits();
            7
        }
        Unary::Clamp { low, high } => {
            words[2] = low.unwrap_or_default().to_bits();
            words[3] = high.unwrap_or_default().to_bits();
            words[4] = u32::from(low.is_some()) | u32::from(high.is_some()) << 1;
            8
        }
    };
    words
}

impl Elementwise for Backend {
    fn unary(
        &self,
        batch: &mut Batch,
        dtype: DType,
        op: Unary,
        x: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        let n = TensorDesc::count_rows(dtype, 1, x.byte_len())?;
        TensorDesc::new(dtype, [n]).check_bytes(out.byte_len())?;
        let [code, by, low, high, flags] = unary_args(op);
        dispatch(
            self,
            batch,
            Kernel::Base,
            n,
            6,
            &[write(out), read(x)],
            &[activation(dtype)?, code, by, low, high, flags],
        )
    }
    fn binary(
        &self,
        batch: &mut Batch,
        dtype: DType,
        op: Binary,
        a: &Buffer,
        b: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        let n = TensorDesc::count_rows(dtype, 1, a.byte_len())?;
        for buf in [b, &*out] {
            TensorDesc::new(dtype, [n]).check_bytes(buf.byte_len())?;
        }
        dispatch(
            self,
            batch,
            Kernel::Base,
            n,
            match op {
                Binary::Add => 4,
                Binary::Multiply => 7,
            },
            &[write(out), read(a), read(b)],
            &[activation(dtype)?, 1],
        )
    }
    fn scale_rows(
        &self,
        batch: &mut Batch,
        dtype: DType,
        width: usize,
        scales: &Buffer,
        x: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        let rows = TensorDesc::count_rows(dtype, width, x.byte_len())?;
        TensorDesc::new(dtype, [rows]).check_bytes(scales.byte_len())?;
        TensorDesc::new(dtype, [rows, width]).check_bytes(out.byte_len())?;
        dispatch(
            self,
            batch,
            Kernel::Base,
            rows * width,
            7,
            &[write(out), read(x), read(scales)],
            &[activation(dtype)?, word(width)?],
        )
    }
}

impl SwigluActivation for Backend {
    fn swiglu(
        &self,
        batch: &mut Batch,
        params: &SwigluParams,
        gate: &Buffer,
        up: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        swiglu(self, batch, params, [gate, up], None, out)
    }
}

/// Records one activation, optionally weighting each row before its final rounding.
pub fn swiglu(
    backend: &Backend,
    batch: &mut Batch,
    params: &SwigluParams,
    [gate, up]: [&Buffer; 2],
    weights: Option<&Buffer>,
    out: &mut Buffer,
) -> Result<()> {
    let rows = TensorDesc::count_rows(params.dtype, params.intermediate, gate.byte_len())?;
    params.inner(rows).check_bytes(up.byte_len())?;
    params.inner(rows).check_bytes(out.byte_len())?;
    if let Some(weights) = weights {
        TensorDesc::new(DType::F32, [rows]).check_bytes(weights.byte_len())?;
    }
    let width = weights.map_or(Ok(0), |_| word(params.intermediate))?;
    dispatch(
        backend,
        batch,
        Kernel::Base,
        rows * params.intermediate,
        3,
        &[
            write(out),
            read(gate),
            read(up),
            Some((&backend.silu, Use::Read)),
            weights.and_then(read),
        ],
        &[
            activation(params.dtype)?,
            u32::from(params.clamp.is_some()),
            params.clamp.unwrap_or_default().to_bits(),
            u32::from(params.arithmetic.rounding == SwigluRounding::Twice),
            width,
        ],
    )
}
impl RmsNorm for Backend {
    fn rms_norm(
        &self,
        batch: &mut Batch,
        params: &NormParams,
        weight: &Buffer,
        x: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        self.normalize(batch, params, Some(weight), None, [x, out], 1)
    }
}
impl RmsNormOnce for Backend {
    fn rms_norm_once(
        &self,
        batch: &mut Batch,
        params: &NormParams,
        weight: Option<&Buffer>,
        x: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        self.normalize(batch, params, weight, None, [x, out], 0)
    }
}
impl LayerNorm for Backend {
    fn layer_norm(
        &self,
        batch: &mut Batch,
        params: &NormParams,
        weight: &Buffer,
        bias: Option<&Buffer>,
        x: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        check_layer_norm::<Self>(params, weight, bias, x, out)?;
        self.normalize(batch, params, Some(weight), bias, [x, out], 2)
    }
}
/// The default composition, after checking that each matrix is the shape the layer needs.
impl<Q: QuantFormat> FeedForward<Q> for Backend
where
    Self: Linear<Q, Matrix = Matrix>,
{
    fn feed_forward(
        &self,
        batch: &mut Batch,
        params: &SwigluParams,
        weights: &SwigluWeights<Matrix>,
        arithmetic: &SwigluWeights<WeightArithmetic>,
        x: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        let (hidden, inner) = (params.hidden, params.intermediate);
        weights.gate.check(inner, hidden)?;
        weights.up.check(inner, hidden)?;
        weights.down.check(hidden, inner)?;
        activation(params.dtype)?;
        let rows = TensorDesc::count_rows(params.dtype, hidden, x.byte_len())?;
        params.rows(rows).check_bytes(out.byte_len())?;
        let mut gate = self.alloc_unset(&params.inner(rows))?;
        let mut up = self.alloc_unset(&params.inner(rows))?;
        let mut act = self.alloc_unset(&params.inner(rows))?;
        batch.atomically(|batch| {
            self.matmul(
                batch,
                params.dtype,
                arithmetic.gate,
                &weights.gate,
                x,
                &mut gate,
            )?;
            self.matmul(batch, params.dtype, arithmetic.up, &weights.up, x, &mut up)?;
            self.swiglu(batch, params, &gate, &up, &mut act)?;
            self.matmul(
                batch,
                params.dtype,
                arithmetic.down,
                &weights.down,
                &act,
                out,
            )
        })
    }

    fn feed_forward_kept<T: Term<Self>>(
        &self,
        batch: &mut Batch,
        params: &SwigluParams,
        weights: &SwigluWeights<Matrix>,
        arithmetic: &SwigluWeights<WeightArithmetic>,
        terms: &SwigluTerms<'_, T::Record>,
        x: &Buffer,
        (out, keep): (&mut Buffer, &mut Keep<Self>),
    ) -> Result<()> {
        let layer = (params, weights, arithmetic, terms);
        swiglu_with::<Self, Q, T>(self, batch, layer, x, out, Some(keep))
    }
}

impl Residual<Plain> for Backend {
    fn start(
        &self,
        batch: &mut Batch,
        params: &PlainParams,
        x: &Buffer,
        streams: &mut Buffer,
    ) -> Result<()> {
        check_start(params, x, streams)?;
        self.unary(batch, params.dtype, Unary::Copy, x, streams)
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
        plain_exit(self, batch, params, [streams, output], mix, next)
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
        let norm_params = NormParams {
            dtype: params.dtype,
            width: params.hidden,
            eps: params.norm_eps,
        };
        self.normalize(
            batch,
            &norm_params,
            Some(norm),
            None,
            [streams, out],
            u32::from(params.rounding == NormRounding::Twice),
        )
    }
}
