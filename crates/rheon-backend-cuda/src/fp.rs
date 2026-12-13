//! Matrices in small floats with block scales (`rheon-quant-fp`'s) and their products.

use std::sync::Arc;

use rheon_core::{
    BlockEncoding, DType, DenseMatrix, DenseTensors, Error, HostMatrix as _, Layout as _,
    Minifloat, RecordPart, Result, TensorDesc, TensorView, WeightArithmetic, backend::Backend as _,
};
use rheon_layers::base::{Operation, Usage};
use rheon_quant_fp::{BlockLayout, BlockTensors};

use crate::{
    Backend, Batch,
    base::{self, Element, Family, kernel, record, u64_of},
    blocks::{minifloat, pack_launch},
    kernels::{Arg, Launch},
    matrix::{Matrix, Place, Stored, Values},
    memory::Allocation,
};

const MATMUL: Family = Family::new("blocks_matmul_f32", "blocks_matmul_bf16");

/// A matrix of small floats with a scale for each run of `block` values of a row, and how its products round their input.
#[derive(Debug)]
pub struct Blocks {
    /// The elements' codes, row-major: a byte each for E4M3, two to a byte for E2M1.
    codes: Place,
    /// Each row's runs' scales' codes, E8M0, `[rows, cols / block]`.
    scales: Place,
    weights: Minifloat,
    block: usize,
    inputs: BlockEncoding,
}

impl Blocks {
    /// How it is stored: with a scale a row's run.
    pub const fn stored(&self) -> BlockLayout {
        let inputs = Some(self.inputs);
        match self.weights {
            Minifloat::E2M1 => BlockLayout::Fp4 {
                block: self.block,
                inputs,
            },
            Minifloat::E4M3 | Minifloat::E8M0 => BlockLayout::Fp8 {
                block: [1, self.block],
                offset: 0,
                inputs,
            },
        }
    }

    /// The launch of `T(x · matrixᵀ)`, `[outputs, cols]` the matrix's shape, for `rows` rows of `x`, `strides` values apart in it and
    /// in `out`, after the launch that packs them, which `batch` gets: the caller records both or neither. Rounded weights are refused.
    pub fn product(
        &self,
        backend: &Backend,
        batch: &mut Batch,
        (t, arithmetic): (Element, WeightArithmetic),
        [outputs, cols]: [usize; 2],
        [x, out]: [Arg; 2],
        (rows, [x_stride, out_stride]): (usize, [usize; 2]),
    ) -> Result<Launch> {
        if arithmetic == WeightArithmetic::Rounded {
            return Err(rounded());
        }
        let (codes, scales) = if rows == 0 {
            (Arg::Null, Arg::Null)
        } else {
            let (values, scales) = self.inputs.packed(cols)?;
            let [codes, scales] = [values, scales]
                .map(|bytes| backend.alloc_unset(&TensorDesc::new(DType::U8, [rows * bytes])));
            let (codes, scales) = (codes?, scales?);
            let args = [
                x,
                Arg::Out(Arc::clone(&codes.0)),
                Arg::Out(Arc::clone(&scales.0)),
            ];
            let pack = pack_launch(backend, t, &self.inputs, args, [rows, cols, x_stride])?;
            record(batch, pack);
            (Arg::In(codes.0), Arg::In(scales.0))
        };
        let mut args = vec![codes, scales, self.codes.arg(), self.scales.arg(), out];
        args.extend([rows, cols, outputs, out_stride].map(|n| Arg::U64(u64_of(n))));
        args.extend([
            Arg::U32(minifloat(self.inputs.element())),
            Arg::U32(minifloat(self.inputs.scale())),
            Arg::U64(u64_of(self.inputs.block())),
            Arg::U32(minifloat(self.weights)),
            Arg::U64(u64_of(self.block)),
        ]);
        Launch::over(
            &backend.device,
            kernel(backend, t.kernel(MATMUL))?,
            u64_of(rows * outputs),
            args,
        )
    }
}

/// What a quantized layout's matrices are, as the kernels read them.
struct Quantized {
    /// The weights' element type.
    weights: Minifloat,
    /// Values of a row that share a scale.
    block: usize,
    /// Rows that share a scale, and the first's place among them.
    shared: usize,
    offset: usize,
    inputs: BlockEncoding,
}

/// What `layout`'s matrices are; `None` if they're dense. Fails unless their products round their input.
fn quantized(layout: BlockLayout) -> Result<Option<Quantized>> {
    let (weights, block, shared, offset, inputs) = match layout {
        BlockLayout::Dense(_) => return Ok(None),
        BlockLayout::Fp8 {
            block: [block_rows, block_cols],
            offset,
            inputs,
        } => (Minifloat::E4M3, block_cols, block_rows, offset, inputs),
        BlockLayout::Fp4 { block, inputs } => (Minifloat::E2M1, block, 1, 0, inputs),
    };
    let inputs = inputs.ok_or(Error::Unsupported(
        "products of small floats that don't round their input, on CUDA",
    ))?;
    Ok(Some(Quantized {
        weights,
        block,
        shared,
        offset,
        inputs,
    }))
}

/// The matrix of `tensors`: quantized ones with a scale for each run of a row, others as dense ones.
pub fn matrix(backend: &Backend, tensors: &BlockTensors<'_>) -> Result<Matrix> {
    let [rows, cols] = tensors.shape();
    let Some(Quantized {
        weights,
        block,
        shared,
        offset,
        inputs,
    }) = quantized(tensors.layout())?
    else {
        let dense = DenseTensors::from(DenseMatrix::new(tensors.parts()[0].clone())?);
        return base::dense(backend, &dense);
    };
    if rows == 0 || cols == 0 {
        return Err(Error::Shape(format!("an empty [{rows}, {cols}] matrix")));
    }
    inputs.packed(cols)?;
    let runs = cols / block;
    let stored = tensors.parts()[1].bytes();
    let scales: Vec<u8> = (0..rows)
        .flat_map(|row| {
            let at = (offset + row) / shared * runs;
            stored[at..at + runs].iter().copied()
        })
        .collect();
    let upload = |bytes: &[u8]| -> Result<Place> {
        let view = TensorView::new(TensorDesc::new(DType::U8, [bytes.len()]), bytes)?;
        Ok(Place::owned(backend.upload(&view)?.0))
    };
    let blocks = Blocks {
        codes: upload(tensors.parts()[0].bytes())?,
        scales: upload(&scales)?,
        weights,
        block,
        inputs,
    };
    Ok(Matrix::new(Values::Blocks(blocks), rows, cols))
}

/// FP4 matrices and FP8 ones with a scale a row's run are read in place; FP8 ones whose rows share scales aren't read from a record.
impl Stored for BlockLayout {
    fn matrix(
        &self,
        record: &Arc<Allocation>,
        shape: [usize; 2],
        parts: &[RecordPart],
    ) -> Result<Matrix> {
        let Some(Quantized {
            weights,
            block,
            shared,
            inputs,
            ..
        }) = quantized(*self)?
        else {
            let Self::Dense(layout) = self else {
                unreachable!("a layout without quantized matrices is dense")
            };
            return layout.matrix(record, shape, parts);
        };
        if shared != 1 {
            return Err(shared_refused());
        }
        let [rows, cols] = shape;
        let wanted = self.parts(rows, cols)?;
        let fits = parts.len() == wanted.len()
            && (parts.iter().zip(&wanted)).all(|(part, want)| part.desc == *want);
        if !fits || rows == 0 || cols == 0 {
            return Err(Error::Shape(format!(
                "parts that aren't a [{rows}, {cols}] matrix of {self:?}"
            )));
        }
        inputs.packed(cols)?;
        let blocks = Blocks {
            codes: Place::new(record, &parts[0])?,
            scales: Place::new(record, &parts[1])?,
            weights,
            block,
            inputs,
        };
        Ok(Matrix::new(Values::Blocks(blocks), rows, cols))
    }

    /// Products with quantized matrices use their weights as stored.
    fn rounds(&self) -> Option<bool> {
        match self {
            Self::Dense(layout) => layout.rounds(),
            Self::Fp8 { .. } | Self::Fp4 { .. } => Some(false),
        }
    }

    /// Forward products, gathered experts' and groups' read quantized matrices as stored, of weights as stored.
    fn reads(&self, backend: &Backend, usage: Usage) -> Result<()> {
        let Some(quantized) = quantized(*self)? else {
            let Self::Dense(layout) = self else {
                unreachable!("a layout without quantized matrices is dense")
            };
            return layout.reads(backend, usage);
        };
        if quantized.shared != 1 {
            return Err(shared_refused());
        }
        Element::new(usage.dtype)?;
        if usage.arithmetic == WeightArithmetic::Rounded {
            return Err(rounded());
        }
        match usage.operation {
            Operation::Forward | Operation::Gathered | Operation::Turns => Ok(()),
            operation => Err(refused(operation)),
        }
    }
}

/// `operation` with a matrix of small floats, which no kernel computes.
pub const fn refused(operation: Operation) -> Error {
    Error::Unsupported(match operation {
        Operation::Transposed => "transposed products of small floats, on CUDA",
        Operation::Biased => "biased products of small floats, on CUDA",
        Operation::Embedding => "embeddings of small floats, on CUDA",
        _ => "this product of small floats, on CUDA",
    })
}

/// Rounded weights of small floats.
const fn rounded() -> Error {
    Error::Unsupported("rounded weights of small floats, on CUDA")
}

/// FP8 matrices whose rows share scales aren't read from a record.
const fn shared_refused() -> Error {
    Error::Unsupported("FP8 matrices whose rows share scales, from a record, on CUDA")
}
