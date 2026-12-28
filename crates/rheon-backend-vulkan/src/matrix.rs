//! Checked addresses for dense and packed weights, including row slices of a palette.

use rheon_core::{
    DType, Dense, DenseLayout, Error, HostMatrix as _, Layout, RecordMatrix, Result, TensorDesc,
    WeightArithmetic, backend::Backend as _,
};
use rheon_layers::base::{GroupedLinear, GroupedLinearTransposed, Operation, Reads, Usage};
use rheon_quant_mlx::{Affine, AffineLayout, AffineTensors, fused::task, palette};

use crate::{
    Backend, Batch, Buffer, VulkanError,
    base::{Addend, Matrix, Upload},
    dispatch::{Binding, Kernel, activation, indirect, kind, mismatch, read, table, word, write},
};

/// Weight, two optional group arrays, scalar code, bit width, group size,
/// palette index width and bit offset. Mirrored by matrix.glsl.
pub type Descriptor = [u64; 8];

/// Metadata and extra arrays of a quantized upload.
pub enum Packed {
    /// Affine or paletted groups.
    Affine {
        /// Scales or interleaved scale and bias pairs.
        scales: Buffer,
        /// Biases or packed indices.
        biases: Buffer,
        /// Bits, group size, palette index width and starting bit.
        packing: [u64; 4],
    },
    #[cfg(feature = "quant-fp")]
    /// Encoded minifloats and the row scale layout.
    Blocks {
        scales: Buffer,
        descriptor: Descriptor,
    },
}

impl Upload for Affine {
    fn upload_matrix(backend: &Backend, tensors: &AffineTensors<'_>) -> Result<Matrix> {
        let shape @ [rows, cols] = tensors.shape();
        let (weight, scales, biases, params, width, offset) = match tensors {
            AffineTensors::Dense(m) => return Dense::upload_matrix(backend, m),
            AffineTensors::Quantized {
                weight,
                scales,
                biases,
                params,
                ..
            } => {
                if params.shape(weight.desc(), scales.desc(), biases.desc())? != shape
                    || scales.desc().dtype != biases.desc().dtype
                {
                    return Err(mismatch("affine shape or group types"));
                }
                (weight, scales, biases, params, 0, 0)
            }
            AffineTensors::Paletted {
                weight,
                palette,
                indices,
                offset,
                params,
                ..
            } => {
                let groups =
                    TensorDesc::new(palette.desc().dtype, [rows, cols / params.group_size()]);
                if params.shape(weight.desc(), &groups, &groups)? != shape {
                    return Err(mismatch("palette shape"));
                }
                let width = palette::checked(
                    palette.desc(),
                    indices.desc(),
                    *offset,
                    groups.try_byte_len()? / groups.dtype.size_bytes(),
                )?;
                (weight, palette, indices, params, width + 1, *offset)
            }
        };
        backend.device.forward(Kernel::Matrix)?;
        let dtype = scales.desc().dtype;
        kind(dtype)?;
        Ok(Matrix {
            shape,
            dtype,
            weight: backend.upload(weight)?,
            packed: Some(Packed::Affine {
                scales: backend.upload(scales)?,
                biases: backend.upload(biases)?,
                packing: [
                    u64::from(params.bits()),
                    params.group_size() as u64,
                    u64::from(width),
                    offset as u64,
                ],
            }),
        })
    }
}

impl Reads<AffineLayout> for Backend {
    fn reads(&self, usage: Usage, layout: &AffineLayout) -> Result<()> {
        let scales = match layout {
            AffineLayout::Dense(d) => return self.reads(usage, d),
            AffineLayout::Quantized { scales, .. } => scales,
            AffineLayout::Paletted { scales, width, .. } => {
                if *width > palette::MAX_WIDTH {
                    return Err(mismatch("palette index width"));
                }
                scales
            }
        };
        // The expert-only fused path does not require narrow buffer storage.
        if !(usage.operation == Operation::Gathered
            && usage.arithmetic == WeightArithmetic::Fused
            && usage.dtype == DType::BF16
            && task::packing(layout).is_ok())
        {
            self.device.forward_pipelines.require(Kernel::Matrix)?;
        }
        kind(*scales)?;
        activation(usage.dtype)?;
        if usage.operation != Operation::Embedding
            && usage.arithmetic == WeightArithmetic::Rounded
            && (*scales != DType::BF16 || usage.dtype != DType::BF16)
        {
            return Err(Error::capability(VulkanError::Operand(
                "rounded affine needs BF16",
            )));
        }
        Ok(())
    }
    fn key(&self) -> u32 {
        0x564B_0002 | (self.device.forward_pipelines.matrix_read_key() << 8)
    }
}

impl Matrix {
    /// Keep the exact allocations addressed through this row of the table.
    pub fn descriptor<'a>(&'a self, held: &mut Vec<Binding<'a>>) -> Result<Descriptor> {
        held.push(read(&self.weight));
        let mut d = [0; 8];
        d[0] = self.weight.0.address();
        d[3] = u64::from(kind(self.dtype)?);
        match &self.packed {
            None => {}
            Some(Packed::Affine {
                scales,
                biases,
                packing,
            }) => {
                held.extend([read(scales), read(biases)]);
                d[1] = scales.0.address();
                d[2] = biases.0.address();
                d[4..].copy_from_slice(packing);
            }
            #[cfg(feature = "quant-fp")]
            Some(Packed::Blocks { scales, descriptor }) => {
                held.push(read(scales));
                d[1] = scales.0.address();
                d[2..].copy_from_slice(&descriptor[2..]);
            }
        }
        Ok(d)
    }
}

/// Layouts that can be addressed in a leased record.
pub trait Stored: Layout {
    /// Describe the scalar types and packing, leaving addresses to the caller.
    fn packing(&self, cols: usize) -> Result<Descriptor>;
}

impl Stored for DenseLayout {
    fn packing(&self, cols: usize) -> Result<Descriptor> {
        AffineLayout::Dense(*self).packing(cols)
    }
}
impl Stored for AffineLayout {
    fn packing(&self, _: usize) -> Result<Descriptor> {
        let mut d = [0; 8];
        let dtype = match *self {
            AffineLayout::Dense(DenseLayout::Plain(dtype)) => dtype,
            AffineLayout::Dense(_) => {
                return Err(Error::capability(VulkanError::Operand("escaped record")));
            }
            layout @ (AffineLayout::Quantized { params, scales }
            | AffineLayout::Paletted { params, scales, .. }) => {
                d[4] = u64::from(params.bits());
                d[5] = params.group_size() as u64;
                if let AffineLayout::Paletted { width, .. } = layout {
                    if width > palette::MAX_WIDTH {
                        return Err(mismatch("palette width"));
                    }
                    d[6] = u64::from(width) + 1;
                }
                scales
            }
        };
        d[3] = u64::from(kind(dtype)?);
        Ok(d)
    }
}

/// Check each part before forming a physical address. The caller retains the record.
pub fn record<L: Stored>(buffer: &Buffer, m: &RecordMatrix<L>) -> Result<Descriptor> {
    let mut d = m.layout.packing(m.cols)?;
    let expected = m.layout.parts(m.rows, m.cols)?;
    if expected.len() != m.parts.len() || expected.len() > 3 {
        return Err(mismatch("record part count"));
    }
    for (i, (part, desc)) in m.parts.iter().zip(expected).enumerate() {
        if part.desc != desc
            || part.range.start > part.range.end
            || part.range.end > buffer.0.len
            || desc.try_byte_len()? != part.range.len()
            || !part.range.start.is_multiple_of(desc.dtype.size_bytes())
        {
            return Err(mismatch("record matrix part"));
        }
        d[i] = buffer.0.address() + part.range.start as u64;
    }
    Ok(d)
}

/// A projection borrowing its original record's allocation.
pub fn record_matrix<L: Stored>(buffer: &Buffer, m: &RecordMatrix<L>) -> Result<Matrix> {
    let d = record(buffer, m)?;
    let mut parts = m.parts.iter();
    let mut take = || {
        let part = parts.next().ok_or_else(|| mismatch("matrix part"))?;
        Ok::<_, Error>((part.desc.dtype, Buffer(buffer.0.view(part.range.clone())?)))
    };
    let (plain, weight) = take()?;
    let (dtype, packed) = if d[4] == 0 {
        (plain, None)
    } else {
        let (dtype, scales) = take()?;
        let (_, biases) = take()?;
        (
            dtype,
            Some(Packed::Affine {
                scales,
                biases,
                packing: [d[4], d[5], d[6], d[7]],
            }),
        )
    };
    Ok(Matrix {
        shape: [m.rows, m.cols],
        dtype,
        weight,
        packed,
    })
}

/// Arithmetic selector for a checked projection.
pub fn arithmetic_code(arithmetic: WeightArithmetic) -> u32 {
    match arithmetic {
        WeightArithmetic::Stored => 0,
        WeightArithmetic::Rounded => 1,
        WeightArithmetic::Fused => 2,
    }
}

/// One table for all groups, including heterogeneous dense and quantized groups.
#[expect(clippy::too_many_arguments, reason = "matrix operands and output type")]
pub fn products(
    backend: &Backend,
    batch: &mut Batch,
    usage: Usage,
    matrices: &[Matrix],
    addend: Option<Addend<'_>>,
    x: &Buffer,
    out: &Buffer,
    output: DType,
) -> Result<()> {
    let shape = matrices
        .first()
        .ok_or_else(|| mismatch("empty group"))?
        .shape;
    // The activation dtype determines weight rounding. The incoming gradient stays f32.
    let backward = usage.operation == Operation::LinearBack;
    let input = if backward { DType::F32 } else { usage.dtype };
    let transpose = backward || usage.operation == Operation::Transposed;
    let embed = usage.operation == Operation::Embedding;
    let [to, from] = if transpose || embed {
        [shape[1], shape[0]]
    } else {
        shape
    };
    let groups = matrices.len();
    let width = |n: usize| {
        n.checked_mul(groups)
            .ok_or_else(|| mismatch("grouped width"))
    };
    let rows = if embed {
        TensorDesc::count_rows(DType::U32, 1, x.0.len)?
    } else {
        TensorDesc::count_rows(input, width(from)?, x.0.len)?
    };
    TensorDesc::new(output, [rows, width(to)?]).check_bytes(out.0.len)?;
    let mut held = Vec::new();
    let mut list = Vec::new();
    for matrix in matrices {
        if matrix.shape != shape {
            return Err(mismatch("grouped matrix shape"));
        }
        let d = matrix.descriptor(&mut held)?;
        if d[3] >= 3 {
            if embed || transpose || usage.arithmetic == WeightArithmetic::Rounded {
                return Err(Error::capability(VulkanError::Arithmetic));
            }
        } else if d[4] != 0
            && !embed
            && usage.arithmetic == WeightArithmetic::Rounded
            && (matrix.dtype != DType::BF16 || usage.dtype != DType::BF16)
        {
            return Err(Error::capability(VulkanError::Operand(
                "rounded affine needs BF16",
            )));
        }
        list.extend(d);
    }
    let weights = table(backend, &list)?;
    indirect(
        backend,
        batch,
        Kernel::Matrix,
        rows * width(to)?,
        u32::from(embed),
        &[
            write(out),
            read(x),
            read(&weights),
            addend.and_then(Addend::binding),
        ],
        &[
            activation(input)?,
            word(from)?,
            word(to)?,
            word(groups)?,
            u32::from(transpose),
            arithmetic_code(usage.arithmetic),
            activation(output)?,
            u32::from(matches!(addend, Some(Addend::Gradient))),
        ],
        &held,
    )
}

impl<Q: Upload> GroupedLinear<Q> for Backend {
    fn matmul_grouped(
        &self,
        batch: &mut Batch,
        dtype: DType,
        arithmetic: WeightArithmetic,
        matrices: &[Matrix],
        x: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        products(
            self,
            batch,
            Usage::new(Operation::Forward, dtype, arithmetic),
            matrices,
            None,
            x,
            out,
            dtype,
        )
    }
}
impl<Q: Upload> GroupedLinearTransposed<Q> for Backend {
    fn matmul_grouped_transposed(
        &self,
        batch: &mut Batch,
        dtype: DType,
        arithmetic: WeightArithmetic,
        matrices: &[Matrix],
        x: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        products(
            self,
            batch,
            Usage::new(Operation::Transposed, dtype, arithmetic),
            matrices,
            None,
            x,
            out,
            dtype,
        )
    }
}
