//! Matrices in MLX's affine format: packed values, and scales and biases in their stored type, or a palette of them.

use std::sync::Arc;

use rheon_core::{
    DType, Error, RecordPart, Result, TensorDesc, TensorView, WeightArithmetic,
    backend::Backend as _,
};
use rheon_layers::base::{Operation, Usage};
use rheon_quant_mlx::{AffineLayout, AffineParams, AffineTensors, fused, palette};

use crate::{
    Backend, Batch, Buffer, Candidate,
    base::{Element, Family, kernel, record, u64_of},
    kernels::{Arg, Launch},
    matrix::{Kind, Matrix, Place, Stored, Values},
    memory::Allocation,
    tables::table,
};

const MATMUL: Family = Family::new("affine_matmul_f32", "affine_matmul_bf16");
const MATMUL_TRANSPOSED: Family = Family::new(
    "affine_matmul_transposed_f32",
    "affine_matmul_transposed_bf16",
);
/// A CUDA affine record or projection cannot be used.
#[derive(Debug, thiserror::Error)]
pub enum AffineError {
    /// The scratch size overflowed.
    #[error("packed row size overflow for {groups} groups of {inputs} inputs")]
    Scratch {
        /// Number of groups.
        groups: usize,
        /// Input count.
        inputs: usize,
    },
    /// The scratch buffer cannot hold one row.
    #[error("packed row needs {bytes} scratch bytes, budget is {budget}")]
    Capacity {
        /// Byte count.
        bytes: usize,
        /// Available scratch bytes.
        budget: usize,
    },
    /// Packed projections require affine weights.
    #[error("a packed projection without affine weights")]
    Packed,
    /// The tensors disagree with the matrix shape.
    #[error("matrix declared {shape:?} holds {actual:?}")]
    Shape {
        /// Matrix dimensions.
        shape: [usize; 2],
        /// Supplied value.
        actual: [usize; 2],
    },
    /// Scale and bias types disagree.
    #[error("scales of {scales:?} and biases of {biases:?}")]
    Types {
        /// Scale type.
        scales: DType,
        /// Bias type.
        biases: DType,
    },
    /// The tensors disagree with the paletted shape.
    #[error("the tensors of a paletted matrix, as {shape:?}")]
    Palette {
        /// Matrix dimensions.
        shape: [usize; 2],
    },
    /// The projection requires a quantized matrix.
    #[error("an unquantized matrix isn't packed")]
    Plain,
    /// The palette index width is wrong.
    #[error("palette declares {bits} bits but uses {actual}")]
    Width {
        /// Index width in bits.
        bits: u8,
        /// Supplied value.
        actual: u8,
    },
    /// An affine matrix requires three tensors.
    #[error("affine matrix has {actual} tensors, expected three")]
    Count {
        /// Supplied value.
        actual: usize,
    },
    /// Too many groups for the palette decoder.
    #[error("palettes of matrices past 2^32 groups")]
    Groups,
    /// This decoder requires paletted matrices.
    #[error("matrices decoded are paletted")]
    Decode,
    /// Rounded weights require bf16 scales and activations.
    #[error("rounded weights unless scales and activations are bf16")]
    Rounded,
    /// The product cannot read a palette directly.
    #[error("paletted scales and biases read in place on CUDA")]
    InPlace,
}

/// Embeddings of rows.
pub const EMBED: Family = Family::new("affine_embed_f32", "affine_embed_bf16");

/// Eligibility depends only on the matrix and the requested arithmetic.
pub fn tiled(backend: &Backend, t: Element, arithmetic: WeightArithmetic, matrix: &Matrix) -> bool {
    backend.candidate == Candidate::Projections
        && t == Element::Bf16
        && arithmetic == WeightArithmetic::Fused
        && matrix.rows() > 0
        && matrix.cols() > 0
        && fused::tiled(matrix.rows(), matrix.cols())
        && matches!(matrix.values(), Values::Affine(p) if p.params.bits() == 4 && p.kind == Kind::Bf16)
}

/// Rows that share the preparation buffer, across all groups of the projection.
fn capacity(budget: Option<usize>, rows: usize, groups: usize, inputs: usize) -> Result<usize> {
    let per_row = TensorDesc::new(DType::F32, [groups, inputs / fused::VALUES, fused::TERMS])
        .checked_byte_len()
        .ok_or_else(|| Error::mismatch(AffineError::Scratch { groups, inputs }))?;
    let capacity = budget.map_or(rows, |bytes| rows.min(bytes / per_row));
    if capacity == 0 && rows != 0 {
        return Err(Error::mismatch(AffineError::Capacity {
            bytes: per_row,
            budget: budget.unwrap_or_default(),
        }));
    }
    Ok(capacity)
}

/// Prepare each window once and issue one product for all its groups.
pub fn projections(
    backend: &Backend,
    batch: &mut Batch,
    matrices: &[Matrix],
    [x, out]: [Arg; 2],
    bias: Option<&Buffer>,
    rows: usize,
) -> Result<Launch> {
    let groups = matrices.len();
    let (inputs, outputs) = (matrices[0].cols(), matrices[0].rows());
    let mut words = Vec::with_capacity(groups * 5);
    let mut held = Vec::with_capacity(groups * 3);
    for matrix in matrices {
        let Values::Affine(packed) = matrix.values() else {
            return Err(Error::capability(AffineError::Packed));
        };
        let (first, second, packing) = packed.pairs();
        let parts = [&packed.values, first, second];
        words.extend(parts.map(Place::address));
        words.extend([u64_of(packed.params.group_size()), packing]);
        held.extend(parts.map(Place::held));
    }

    let capacity = capacity(backend.packed_scratch, rows, groups, inputs)?;
    let terms = backend.alloc_unset(&TensorDesc::new(
        DType::F32,
        [capacity, groups, inputs / fused::VALUES, fused::TERMS],
    ))?;
    let matrices = table(backend, &words)?;
    let mut start = 0;
    loop {
        let count = capacity.min(rows - start);
        let chunks = u64_of(count * groups * (inputs / fused::VALUES));
        let prep = Launch::over(
            &backend.device,
            kernel(backend, "warp_prepare")?,
            chunks,
            vec![
                x.shifted(start * groups * inputs * 2),
                Arg::Out(Arc::clone(&terms.0)),
                Arg::U64(chunks),
            ],
        )?;
        let mut args = vec![
            Arg::In(Arc::clone(&terms.0)),
            Arg::In(Arc::clone(&matrices.0)),
            bias.map_or(Arg::Null, |b| Arg::In(Arc::clone(&b.0))),
            out.shifted(start * groups * outputs * 2),
        ];
        args.extend([count, groups, inputs, outputs].map(|n| Arg::U64(u64_of(n))));
        args.extend(held.iter().cloned());
        let blocks = count.div_ceil(4) * groups * (outputs / 8);
        let launch = Launch::rows(
            &backend.device,
            kernel(backend, "warp_linear")?,
            u64_of(blocks),
            args,
        )?;
        record(batch, prep);
        start += count;
        if start == rows {
            return Ok(launch);
        }
        record(batch, launch);
    }
}

/// A quantized matrix on the device.
#[derive(Debug)]
pub struct Packed {
    values: Place,
    groups: Groups,
    /// The type of the scales and biases.
    kind: Kind,
    params: AffineParams,
    /// Whether its scales are `bf16`: then embeddings, and rounded products, round each weight to `bf16`.
    pub rounds: bool,
}

/// Where a quantized matrix's scales and biases are.
#[derive(Debug)]
enum Groups {
    /// A value of each per group.
    Arrays { scales: Place, biases: Place },
    /// A [palette](palette) of (scale, bias) entries, and an index of `width` bits per group, the first at bit `offset` of `indices`.
    Paletted {
        palette: Place,
        indices: Place,
        width: u8,
        offset: u8,
    },
}

/// Checks the three tensors of a matrix against each other and `params`, and that they are `shape`; returns the scales' type.
fn checked(
    [weight, scales, biases]: [&TensorDesc; 3],
    params: AffineParams,
    shape: [usize; 2],
) -> Result<Kind> {
    let held = params.shape(weight, scales, biases)?;
    if held != shape {
        return Err(Error::mismatch(AffineError::Shape {
            shape,
            actual: held,
        }));
    }
    if scales.dtype != biases.dtype {
        return Err(Error::mismatch(AffineError::Types {
            scales: scales.dtype,
            biases: biases.dtype,
        }));
    }
    Kind::of(scales.dtype)
}

/// Checks a weight, a palette and its indices against each other and `params`, the first index at bit `offset`, and that they are
/// `shape`; returns the scales' type and the indices' width.
fn checked_paletted(
    [weight, palette, indices]: [&TensorDesc; 3],
    params: AffineParams,
    offset: usize,
    shape @ [rows, cols]: [usize; 2],
) -> Result<(Kind, u8)> {
    let groups = TensorDesc::new(palette.dtype, [rows, cols / params.group_size()]);
    if params.shape(weight, &groups, &groups)? != shape {
        return Err(Error::mismatch(AffineError::Palette { shape }));
    }
    let width = palette::checked(palette, indices, offset, groups.numel())?;
    Ok((Kind::of(palette.dtype)?, width))
}

impl Packed {
    /// The quantized matrix of `tensors`, uploaded as they are. Fails for an unquantized one, or one that isn't the shape it says.
    pub fn matrix(backend: &Backend, tensors: &AffineTensors<'_>) -> Result<Matrix> {
        let upload =
            |view: &TensorView<'_>| -> Result<Place> { Ok(Place::owned(backend.upload(view)?.0)) };
        let (shape, values, groups, kind, params) = match tensors {
            AffineTensors::Quantized {
                shape,
                weight,
                scales,
                biases,
                params,
            } => {
                let descs = [weight.desc(), scales.desc(), biases.desc()];
                let kind = checked(descs, *params, *shape)?;
                let groups = Groups::Arrays {
                    scales: upload(scales)?,
                    biases: upload(biases)?,
                };
                (shape, weight, groups, kind, params)
            }
            AffineTensors::Paletted {
                shape,
                weight,
                palette,
                indices,
                offset,
                params,
            } => {
                let descs = [weight.desc(), palette.desc(), indices.desc()];
                let (kind, width) = checked_paletted(descs, *params, *offset, *shape)?;
                // From the byte the first index starts in.
                let bytes = &indices.bytes()[offset / 8..];
                let indices = TensorView::new(TensorDesc::new(DType::U8, [bytes.len()]), bytes)?;
                let groups = Groups::Paletted {
                    palette: upload(palette)?,
                    indices: upload(&indices)?,
                    width,
                    offset: u8::try_from(offset % 8).unwrap_or(0),
                };
                (shape, weight, groups, kind, params)
            }
            AffineTensors::Dense(_) => {
                return Err(Error::mismatch(AffineError::Plain));
            }
        };
        let [rows, cols] = *shape;
        Ok(Matrix::new(
            Values::Affine(Self {
                values: upload(values)?,
                groups,
                kind,
                params: *params,
                rounds: kind == Kind::Bf16,
            }),
            rows,
            cols,
        ))
    }

    /// The product's kernel for activations `t` and weights `arithmetic`: rounded weights need `bf16` scales and activations.
    pub fn product(
        &self,
        t: Element,
        arithmetic: WeightArithmetic,
        transposed: bool,
    ) -> Result<&'static str> {
        if arithmetic != WeightArithmetic::Rounded {
            return Ok(t.kernel(if transposed {
                MATMUL_TRANSPOSED
            } else {
                MATMUL
            }));
        }
        if !(self.rounds && t == Element::Bf16) {
            return Err(rounded());
        }
        Ok(if transposed {
            "affine_matmul_transposed_rounded_bf16"
        } else {
            "affine_matmul_rounded_bf16"
        })
    }

    /// The matrix's buffers, as arguments: packed values, scales, biases. Fails if they're a palette, which is decoded before.
    pub fn args(&self) -> Result<[Arg; 3]> {
        match &self.groups {
            Groups::Arrays { scales, biases } => Ok([&self.values, scales, biases].map(Place::arg)),
            Groups::Paletted { .. } => Err(paletted()),
        }
    }

    /// Addresses and palette packing shared by indirect matrix descriptors.
    fn pairs(&self) -> (&Place, &Place, u64) {
        // A separate presence bit distinguishes a constant palette (zero bits) from arrays.
        let (first, second, packing) = match &self.groups {
            Groups::Arrays { scales, biases } => (scales, biases, 0),
            Groups::Paletted {
                palette,
                indices,
                width,
                offset,
            } => (
                palette,
                indices,
                1 << 16 | u64::from(*offset) << 8 | u64::from(*width),
            ),
        };
        (first, second, packing)
    }

    /// Eight words per matrix for the routed product kernel.
    pub fn routed(&self) -> [u64; 8] {
        let (a, b, packing) = self.pairs();
        [
            self.values.address(),
            a.address(),
            b.address(),
            self.kind as u64,
            u64::from(self.params.bits()),
            u64_of(self.params.group_size()),
            packing & 255,
            packing >> 8,
        ]
    }

    /// Its layout, as arguments: bits a value, values a group, and the type of the scales.
    pub fn layout(&self) -> [Arg; 3] {
        [
            Arg::U32(u32::from(self.params.bits())),
            Arg::U64(self.params.group_size() as u64),
            self.kind.arg(),
        ]
    }

    /// How it is stored.
    pub fn stored(&self) -> AffineLayout {
        let (params, scales) = (self.params, self.kind.dtype());
        match self.groups {
            Groups::Arrays { .. } => AffineLayout::Quantized { params, scales },
            Groups::Paletted { width, .. } => AffineLayout::Paletted {
                params,
                scales,
                width,
            },
        }
    }
}

impl Stored for AffineLayout {
    fn matrix(
        &self,
        record: &Arc<Allocation>,
        shape: [usize; 2],
        parts: &[RecordPart],
    ) -> Result<Matrix> {
        let (values, groups, kind, params) = match (self, parts) {
            (Self::Dense(layout), _) => return layout.matrix(record, shape, parts),
            (Self::Quantized { params, .. }, [weight, scales, biases]) => {
                let descs = [&weight.desc, &scales.desc, &biases.desc];
                let kind = checked(descs, *params, shape)?;
                let groups = Groups::Arrays {
                    scales: Place::new(record, scales)?,
                    biases: Place::new(record, biases)?,
                };
                (weight, groups, kind, params)
            }
            (Self::Paletted { params, width, .. }, [weight, palette, indices]) => {
                let descs = [&weight.desc, &palette.desc, &indices.desc];
                let (kind, held) = checked_paletted(descs, *params, 0, shape)?;
                if held != *width {
                    return Err(Error::mismatch(AffineError::Width {
                        bits: *width,
                        actual: held,
                    }));
                }
                let groups = Groups::Paletted {
                    palette: Place::new(record, palette)?,
                    indices: Place::new(record, indices)?,
                    width: *width,
                    offset: 0,
                };
                (weight, groups, kind, params)
            }
            _ => {
                return Err(Error::mismatch(AffineError::Count {
                    actual: parts.len(),
                }));
            }
        };
        let [rows, cols] = shape;
        Ok(Matrix::new(
            Values::Affine(Packed {
                values: Place::new(record, values)?,
                groups,
                kind,
                params: *params,
                rounds: kind == Kind::Bf16,
            }),
            rows,
            cols,
        ))
    }

    fn rounds(&self) -> Option<bool> {
        match self {
            Self::Dense(layout) => layout.rounds(),
            Self::Quantized { scales, .. } | Self::Paletted { scales, .. } => {
                Some(*scales == DType::BF16)
            }
        }
    }

    /// Every product reads a quantized matrix's scales and biases as arrays, and a palette decoded to them; rounded weights need
    /// `bf16` scales and activations.
    fn reads(&self, backend: &Backend, usage: Usage) -> Result<()> {
        match self {
            Self::Dense(layout) => layout.reads(backend, usage),
            AffineLayout::Quantized { scales, .. } => {
                Kind::of(*scales)?;
                let bf16 = *scales == DType::BF16 && usage.dtype == DType::BF16;
                if usage.arithmetic == WeightArithmetic::Rounded
                    && usage.operation != Operation::Embedding
                    && !bf16
                {
                    return Err(rounded());
                }
                Ok(())
            }
            Self::Paletted { .. } => Err(paletted()),
        }
    }
}

/// `matrices`, whose scales and biases are a palette, decoded in one launch: each one's packed values as they are, and its scales and
/// biases in scratch, of the size of each one's own.
pub fn decode(backend: &Backend, batch: &mut Batch, matrices: &[&Matrix]) -> Result<Vec<Matrix>> {
    let too_large = || Error::mismatch(AffineError::Groups);
    let (mut words, mut held, mut placed) = (Vec::new(), Vec::new(), Vec::new());
    let (mut len, mut most) = (0_usize, 1_usize);
    for matrix in matrices {
        let Values::Affine(
            packed @ Packed {
                groups:
                    Groups::Paletted {
                        palette,
                        indices,
                        width,
                        offset,
                    },
                ..
            },
        ) = matrix.values()
        else {
            return Err(Error::contract(AffineError::Decode));
        };
        let size = packed.kind.dtype().size_bytes();
        let groups = matrix.rows() * (matrix.cols() / packed.params.group_size());
        let bytes = (groups * size).next_multiple_of(16);
        let word = |value: usize| u32::try_from(value).map_err(|_| too_large());
        words.extend([
            palette.address(),
            indices.address(),
            u64::from(*width) | u64::from(*offset) << 32,
            u64::from(word(groups)?) | u64::from(word(size)?) << 32,
            u64::try_from(len).map_err(|_| too_large())?,
            u64::try_from(len + bytes).map_err(|_| too_large())?,
        ]);
        held.extend([palette.held(), indices.held()]);
        placed.push([len, len + bytes]);
        len += 2 * bytes;
        most = most.max(groups);
    }
    if matrices.is_empty() {
        return Ok(Vec::new());
    }
    let jobs = table(backend, &words)?;
    let scratch = backend.alloc_unset(&TensorDesc::new(DType::U8, [len]))?;
    let count = u64::try_from(matrices.len()).map_err(|_| too_large())?;
    let most = u64::try_from(most).map_err(|_| too_large())?;
    let mut args = vec![
        Arg::In(jobs.0),
        Arg::Out(Arc::clone(&scratch.0)),
        Arg::U64(count),
        Arg::U64(most),
    ];
    args.extend(held);
    let function = kernel(backend, "affine_decode")?;
    let launch = Launch::over(&backend.device, function, count * most, args)?;
    record(batch, launch);
    let mut decoded = Vec::with_capacity(matrices.len());
    for (matrix, [scales, biases]) in matrices.iter().zip(placed) {
        let Values::Affine(packed) = matrix.values() else {
            return Err(Error::contract(AffineError::Decode));
        };
        let place = |at| Place::at(Arc::clone(&scratch.0), at);
        let plain = Packed {
            values: packed.values.clone(),
            groups: Groups::Arrays {
                scales: place(scales),
                biases: place(biases),
            },
            kind: packed.kind,
            params: packed.params,
            rounds: packed.rounds,
        };
        decoded.push(Matrix::new(
            Values::Affine(plain),
            matrix.rows(),
            matrix.cols(),
        ));
    }
    Ok(decoded)
}

/// Rounded weights where the scales or activations aren't `bf16`.
fn rounded() -> Error {
    Error::capability(AffineError::Rounded)
}

/// Matrices whose scales and biases are a palette, read in place.
fn paletted() -> Error {
    Error::capability(AffineError::InPlace)
}

#[cfg(test)]
mod tests {
    use std::{assert_matches, collections::BTreeMap};

    use rheon_core::{
        Backend as _, DType, Error, QuantFormat as _, TensorDesc, TensorSource, TensorView,
        WeightArithmetic,
    };
    use rheon_layers::base::{Embedding, Linear};
    use rheon_quant_mlx::{Affine, AffineParams, palette::Palette};

    use super::capacity;
    use crate::Backend;

    /// Each group needs nine F32 terms per eight inputs, including in a tail window.
    #[test]
    fn projection_scratch() {
        let row = 3 * (256 / 8) * 9 * 4;
        let fit = |budget| capacity(budget, 7, 3, 256);
        assert_eq!(fit(None).unwrap(), 7);
        assert_eq!(fit(Some(9 * row)).unwrap(), 7);
        assert_eq!(fit(Some(3 * row - 1)).unwrap(), 2);
        assert_eq!(fit(Some(row)).unwrap(), 1);
        assert_matches!(fit(Some(row - 1)), Err(Error::Mismatch(_)));
        assert_eq!(capacity(Some(0), 0, 3, 256).unwrap(), 0);
    }

    /// A matrix `q` of `[8, 64]` at 4 bits in groups of 32, `bf16` scales, and the same as `p` with a palette.
    #[derive(Default)]
    struct Source(BTreeMap<String, (TensorDesc, Vec<u8>)>);

    impl TensorSource for Source {
        fn tensor(&self, name: &str) -> Option<TensorView<'_>> {
            let (desc, bytes) = self.0.get(name)?;
            TensorView::new(desc.clone(), bytes).ok()
        }
    }

    fn source() -> Source {
        let mut source = Source::default();
        let weight = (
            TensorDesc::new(DType::U32, [8, 8]),
            (0..256)
                .map(|i| u8::try_from(i % 251).unwrap())
                .collect::<Vec<u8>>(),
        );
        let groups = TensorDesc::new(DType::BF16, [8, 2]);
        let values = |seed: u16| -> Vec<u8> {
            (0..16)
                .flat_map(|g: u16| (0x3c00 + (g * seed) % 5).to_le_bytes())
                .collect()
        };
        let (scales, biases) = (values(3), values(7));
        let view = |bytes| TensorView::new(groups.clone(), bytes).unwrap();
        let p = Palette::new(&view(&scales), &view(&biases), 256).unwrap();
        for (name, desc, bytes) in [
            ("q.weight", weight.0.clone(), weight.1.clone()),
            ("q.scales", groups.clone(), scales.clone()),
            ("q.biases", groups.clone(), biases.clone()),
            ("p.weight", weight.0, weight.1),
            (
                "p.palette",
                Palette::palette_desc(DType::BF16, p.width),
                p.palette,
            ),
            (
                "p.indices",
                TensorDesc::new(DType::U8, [p.indices.len()]),
                p.indices,
            ),
        ] {
            source.0.insert(name.into(), (desc, bytes));
        }
        source
    }

    /// A product or embedding that fails to record after its decode leaves neither recorded, and what the batch held before stays.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn a_product_that_fails_after_its_decode_records_nothing() {
        let format = Affine {
            default: Some(AffineParams::new(4, 32).unwrap()),
            overrides: BTreeMap::new(),
        };
        let source = source();
        for broken in ["affine_matmul_bf16", "affine_embed_bf16"] {
            let backend = Backend::new().unwrap();
            let [plain, paletted] = ["q", "p"].map(|name| {
                let tensors = format.matrix(&source, name, None).unwrap();
                Linear::<Affine>::matrix(&backend, &tensors).unwrap()
            });
            let x = backend
                .alloc(&TensorDesc::new(DType::BF16, [2, 64]))
                .unwrap();
            let mut out = backend
                .alloc(&TensorDesc::new(DType::BF16, [2, 8]))
                .unwrap();
            let tokens = backend
                .upload(&TensorView::new(TensorDesc::new(DType::U32, [2]), &[0; 8]).unwrap())
                .unwrap();
            let mut rows = backend
                .alloc(&TensorDesc::new(DType::BF16, [2, 64]))
                .unwrap();
            let queue = backend.new_queue().unwrap();
            let mut batch = rheon_core::Queue::batch(&queue);
            let stored = WeightArithmetic::Stored;
            Linear::<Affine>::matmul(
                &backend,
                &mut batch,
                DType::BF16,
                stored,
                &plain,
                &x,
                &mut out,
            )
            .unwrap();
            let before = batch.steps.len();
            backend.kernels.break_kernel(Some(broken));
            let got = if broken == "affine_matmul_bf16" {
                Linear::<Affine>::matmul(
                    &backend,
                    &mut batch,
                    DType::BF16,
                    stored,
                    &paletted,
                    &x,
                    &mut out,
                )
            } else {
                Embedding::<Affine>::embed(
                    &backend,
                    &mut batch,
                    DType::BF16,
                    &paletted,
                    &tokens,
                    &mut rows,
                )
            };
            assert_matches!(got, Err(Error::Operation(_)), "{broken}");
            assert_eq!(batch.steps.len(), before, "{broken}");
        }
    }
}
