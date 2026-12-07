//! Products with matrices in MLX's affine format.
//!
//! The kernels are MLX's. Which one runs depends on the weights that a call names and on the matrix, as MLX picks for a
//! single product, but never on the GPU; nor on the number of rows, except for how a rounded forward product is split.

use std::{fmt, sync::Arc};

use rheon_core::{
    Batch as _, DType, Error, HostMatrix as _, RecordPart, Result, TensorDesc, TensorView,
    WeightArithmetic,
};
use rheon_quant_mlx::{Affine, AffineLayout, AffineParams, AffineTensors, palette};

#[cfg(feature = "moe")]
use crate::dispatch::Found;
use crate::{
    Backend, Batch, Buffer,
    access::Use,
    base::{self, Format, Launch, Matrix, Scalar, Size, Stored, constant},
    dispatch::{Arguments, Grid},
    kernels::{Family, Kernel},
    memory::{Allocation, View},
};

/// A quantized matrix on the device.
#[derive(Debug)]
pub struct Quantized {
    weight: View,
    groups: Groups,
    shape: Shape,
}

/// Where a quantized matrix's scales and biases are.
#[derive(Debug)]
enum Groups {
    /// A value of each per group.
    Arrays { scales: View, biases: View },
    /// A [palette](palette) of (scale, bias) entries, and an index of `width` bits per group, the first at bit `offset` of `indices`.
    Paletted {
        palette: View,
        indices: View,
        width: u8,
        offset: u8,
    },
}

/// What a product's kernel depends on, besides the call.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Shape {
    rows: usize,
    cols: usize,
    params: AffineParams,
    scalar: Scalar,
    /// Whether the scales and biases are a palette, which only fused products read.
    paletted: bool,
}

/// How a rounded forward product is computed.
#[derive(Debug, PartialEq, Eq)]
enum Rounded {
    Whole(Launch),
    /// In parts along the inputs, which are then added.
    Split {
        parts: Launch,
        count: usize,
    },
}

/// Bytes of an entry of a table of places of matrices whose scales and biases aren't a palette.
#[cfg(any(feature = "moe", feature = "attn"))]
const PLACE: usize = 24;

/// The same of those whose scales and biases are.
#[cfg(feature = "moe")]
const PALETTED_PLACE: usize = PLACE_BYTES;

/// Bytes of the largest entry of a table of places.
#[cfg(any(feature = "moe", feature = "attn"))]
const PLACE_BYTES: usize = 32;

/// A matrix's entry of a table of places.
#[cfg(any(feature = "moe", feature = "attn"))]
struct Place {
    bytes: [u8; PLACE_BYTES],
    len: usize,
}

#[cfg(any(feature = "moe", feature = "attn"))]
impl Place {
    /// Its bytes.
    fn bytes(&self) -> &[u8] {
        &self.bytes[..self.len]
    }
}

/// Rows that a fused product takes at once.
const LANES: usize = 4;

/// Outputs that `qmv_quad` computes at once.
const QUAD: usize = 64;

impl Quantized {
    /// Rows (outputs) and columns (inputs).
    pub const fn shape(&self) -> [usize; 2] {
        [self.shape.rows, self.shape.cols]
    }

    /// Whether one launch takes both.
    #[cfg(any(feature = "moe", feature = "attn"))]
    pub fn is_like(&self, other: &Self) -> bool {
        self.shape == other.shape
    }

    /// The matrix's parts: the weight, then the scales and biases, or the palette and indices.
    const fn parts(&self) -> [&View; 3] {
        match &self.groups {
            Groups::Arrays { scales, biases } => [&self.weight, scales, biases],
            Groups::Paletted {
                palette, indices, ..
            } => [&self.weight, palette, indices],
        }
    }

    /// Its entry of a table of places: the addresses of its parts, and if it's paletted, the width and offset of its indices.
    #[cfg(any(feature = "moe", feature = "attn"))]
    fn place(&self) -> Place {
        let mut place = Place {
            bytes: [0; PLACE_BYTES],
            len: PLACE,
        };
        let addresses = self.parts().map(View::address);
        for (at, address) in addresses.into_iter().enumerate() {
            place.bytes[at * 8..][..8].copy_from_slice(&address.to_ne_bytes());
        }
        if let Groups::Paletted { width, offset, .. } = self.groups {
            for (at, value) in [width, offset].into_iter().enumerate() {
                place.bytes[PLACE + at * 4..][..4].copy_from_slice(&u32::from(value).to_ne_bytes());
            }
            place.len = PLACE_BYTES;
        }
        place
    }

    /// Its scales and biases. Fails if they're a palette, which only fused products read.
    fn arrays(&self) -> Result<[&View; 2]> {
        match &self.groups {
            Groups::Arrays { scales, biases } => Ok([scales, biases]),
            Groups::Paletted { .. } => Err(paletted()),
        }
    }
}

impl Shape {
    /// A kernel with `rest` after the template arguments that all start with.
    fn kernel<const N: usize>(
        &self,
        template: &'static str,
        rest: [&dyn fmt::Display; N],
    ) -> Kernel {
        self.kernel_of(Family::Quantized, template, rest)
    }

    /// The same of another family.
    fn kernel_of<'a>(
        &self,
        family: Family,
        template: &'static str,
        rest: impl IntoIterator<Item = &'a dyn fmt::Display>,
    ) -> Kernel {
        let Self { params, scalar, .. } = self;
        let mut arguments = vec![
            scalar.to_string(),
            params.group_size().to_string(),
            params.bits().to_string(),
        ];
        arguments.extend(rest.into_iter().map(ToString::to_string));
        Kernel::new(family, template, &arguments)
    }

    /// Whether MLX has a kernel for rows this short.
    fn is_quad(&self) -> bool {
        self.cols == 128 || (self.cols == 64 && self.params.bits() >= 2)
    }

    /// Rows of scales and biases to add: `qmv_quad` loads those of the outputs up to its next multiple, and doesn't use
    /// them.
    fn padding(&self) -> usize {
        if self.is_quad() {
            self.rows.next_multiple_of(QUAD) - self.rows
        } else {
            0
        }
    }

    /// Inputs that `qmv_fast` reads at once.
    fn fast_block(&self) -> usize {
        let bits = usize::from(self.params.bits());
        32 / bits * if bits == 2 { 1 } else { 2 } * 32
    }

    /// `x · Wᵀ` with the stored weights, for each row alone.
    fn forward_stored(&self, rows: usize) -> Launch {
        let outputs = self.rows;
        if self.is_quad() {
            return Launch {
                kernel: self.kernel("affine_qmv_quad", [&self.cols, &false]),
                grid: Grid::Groups([rows, outputs.div_ceil(QUAD), 1]),
                group: [32, 1, 1],
            };
        }
        let (template, partial) = if self.cols.is_multiple_of(self.fast_block()) {
            ("affine_qmv_fast", !outputs.is_multiple_of(8))
        } else {
            ("affine_qmv", false)
        };
        Launch {
            kernel: self.kernel(template, [&false, &partial]),
            grid: Grid::Groups([rows, outputs.div_ceil(8), 1]),
            group: [32, 2, 1],
        }
    }

    /// `x · W` with the stored weights, for each row alone.
    fn transposed_stored(&self, rows: usize) -> Launch {
        Launch {
            kernel: self.kernel("affine_qvm", [&false]),
            grid: Grid::Groups([rows, self.cols.div_ceil(64), 1]),
            group: [32, 2, 1],
        }
    }

    /// `x · Wᵀ` with the stored weights, for picks of a gather.
    #[cfg(feature = "moe")]
    fn gathered_stored(&self, rows: usize) -> Launch {
        self.picks_stored(rows, "picked_qmv", [])
    }

    /// `x · Wᵀ`, or `x · W` if it's `transposed`, with the stored weights of matrices that take turns. `None` if no kernel does.
    #[cfg(feature = "attn")]
    fn turns_stored(&self, rows: usize, transposed: bool) -> Option<Launch> {
        let (alone, kernel) = if transposed {
            let kernel = self.kernel_of(Family::Picked, "turns_qvm", []);
            (self.transposed_stored(rows), kernel)
        } else {
            if self.is_quad() {
                return None;
            }
            let fast = self.cols.is_multiple_of(self.fast_block());
            let partial = fast && !self.rows.is_multiple_of(8);
            let arguments: [&dyn fmt::Display; 2] = [&fast, &partial];
            let kernel = self.kernel_of(Family::Picked, "turns_qmv", arguments);
            (self.forward_stored(rows), kernel)
        };
        Some(Launch { kernel, ..alone })
    }

    /// The same for picks that the kernel looks up.
    #[cfg(feature = "moe")]
    fn routed_stored(&self, rows: usize, own: bool) -> Launch {
        self.picks_stored(rows, "routed_qmv", [&own])
    }

    /// A fused product of `groups` groups of `lanes` rows. The matrix alone decides how the terms are added.
    fn fused<const N: usize>(
        &self,
        template: &'static str,
        lanes: usize,
        groups: usize,
        rest: [&dyn fmt::Display; N],
    ) -> Launch {
        let group_size = self.params.group_size();
        let tiles = self.params.bits() == 4
            && self.cols.is_multiple_of(256)
            && self.rows.is_multiple_of(8)
            && group_size.is_multiple_of(8);
        let arguments = [&lanes as &dyn fmt::Display, &tiles, &self.paletted];
        let arguments = arguments.into_iter().chain(rest);
        let (outputs, group) = if tiles {
            (self.rows / 8, [32, 2, 1])
        } else {
            (self.rows, [32, 1, 1])
        };
        Launch {
            kernel: self.kernel_of(Family::Fused, template, arguments),
            grid: Grid::Groups([groups, outputs, 1]),
            group,
        }
    }

    #[cfg(feature = "moe")]
    fn picks_stored<const N: usize>(
        &self,
        rows: usize,
        template: &'static str,
        rest: [&dyn fmt::Display; N],
    ) -> Launch {
        let whole = self.rows.is_multiple_of(8) && self.cols.is_multiple_of(self.fast_block());
        let arguments = [&whole as &dyn fmt::Display].into_iter().chain(rest);
        Launch {
            kernel: self.kernel_of(Family::Picked, template, arguments),
            grid: Grid::Groups([rows, self.rows.div_ceil(8), 1]),
            group: [32, 2, 1],
        }
    }

    /// `x · Wᵀ` with rounded weights, for picks of a sorted gather.
    #[cfg(feature = "moe")]
    fn gathered_rounded(&self, rows: usize) -> Launch {
        let sizes: [&dyn fmt::Display; 6] = [&16, &32, &32, &1, &2, &true];
        let aligned = [
            (201, self.rows.is_multiple_of(32)),
            (202, self.cols.is_multiple_of(32)),
        ];
        Launch {
            kernel: self
                .kernel("affine_gather_qmm_rhs", sizes)
                .with_constants(&aligned),
            grid: Grid::Groups([self.rows.div_ceil(32), rows.div_ceil(16), 1]),
            group: [32, 2, 1],
        }
    }

    /// `x · Wᵀ` with rounded weights, for `rows` rows of a logical product of `together` outputs.
    fn forward_rounded(&self, rows: usize, together: usize) -> Rounded {
        let tiles = [self.rows.div_ceil(32), rows.div_ceil(32)];
        let aligned = self.rows.is_multiple_of(32);
        let launch = |kernel, parts| Launch {
            kernel,
            grid: Grid::Groups([tiles[0], tiles[1], parts]),
            group: [32, 2, 2],
        };
        let all = [together.div_ceil(32), tiles[1]];
        match parts(all, self.cols, self.params.group_size()) {
            1 => Rounded::Whole(launch(self.kernel("affine_qmm_t", [&aligned, &false]), 1)),
            count => Rounded::Split {
                parts: launch(self.kernel("affine_qmm_t_splitk", [&aligned]), count),
                count,
            },
        }
    }

    /// `x · W` with rounded weights.
    fn transposed_rounded(&self, rows: usize) -> Launch {
        Launch {
            kernel: self.kernel("affine_qmm_n", [&false]),
            grid: Grid::Groups([self.cols.div_ceil(32), rows.div_ceil(32), 1]),
            group: [32, 2, 2],
        }
    }

    /// Checks that the offsets that kernels compute in 32 bits fit.
    fn check_offsets(&self, size: Size) -> Result<()> {
        let bits = self.cols.checked_mul(usize::from(self.params.bits()));
        size.check_offsets(self.rows, bits)
    }

    /// Checks that this backend can use the weights that `arithmetic` names, with activations of type `dtype`.
    fn check(&self, dtype: DType, arithmetic: WeightArithmetic) -> Result<()> {
        check(self.scalar, self.paletted, dtype, arithmetic)
    }

    /// Fails unless a kernel reads such scales and biases with `arithmetic`.
    #[cfg(feature = "moe")]
    fn reads(&self, arithmetic: WeightArithmetic) -> Result<()> {
        if self.paletted {
            check_paletted(arithmetic)
        } else {
            Ok(())
        }
    }

    /// Bytes of an entry of a table of places of such matrices.
    #[cfg(feature = "moe")]
    const fn place(&self) -> usize {
        if self.paletted { PALETTED_PLACE } else { PLACE }
    }
}

/// Fails unless a kernel here reads a matrix whose scales are of type `scalar`, and a palette if they're `paletted`, with the weights
/// that `arithmetic` names and activations of type `dtype`.
fn check(scalar: Scalar, paletted: bool, dtype: DType, arithmetic: WeightArithmetic) -> Result<()> {
    if Scalar::new(dtype)? != scalar {
        return Err(Error::Unsupported(
            "activations of another type than the scales on Metal",
        ));
    }
    if arithmetic == WeightArithmetic::Rounded && scalar != Scalar::Bf16 {
        return Err(Error::Unsupported(
            "rounded weights unless scales and activations are bf16",
        ));
    }
    if paletted {
        check_paletted(arithmetic)
    } else {
        Ok(())
    }
}

/// As [`check`], for a quantized matrix of a record, which only `gathered` products use: those that don't round find it by address,
/// which only a GPU that reads by `addresses` does.
fn check_record(
    scalar: Scalar,
    paletted: bool,
    dtype: DType,
    arithmetic: WeightArithmetic,
    addresses: bool,
) -> Result<()> {
    check(scalar, paletted, dtype, arithmetic)?;
    if arithmetic == WeightArithmetic::Rounded || addresses {
        Ok(())
    } else {
        Err(Error::Unsupported(
            "experts' products on GPUs that read nothing by address",
        ))
    }
}

/// Fails unless the kernels that `arithmetic` names read paletted scales and biases: only fused products do.
fn check_paletted(arithmetic: WeightArithmetic) -> Result<()> {
    if arithmetic == WeightArithmetic::Fused {
        Ok(())
    } else {
        Err(paletted())
    }
}

/// MLX's choice of how many parts a forward product of many rows is split into along its inputs: about 512 threadgroups
/// in all, and parts of whole tiles and whole groups.
fn parts([across, down]: [usize; 2], inputs: usize, group_size: usize) -> usize {
    let align = group_size.max(32);
    let most = (512 / (across * down)).max(1).min(inputs / align);
    (1..=most)
        .rev()
        .find(|parts| inputs.is_multiple_of(parts * align))
        .unwrap_or(1)
}

fn quantized(
    backend: &Backend,
    tensors: [&TensorView<'_>; 3],
    params: AffineParams,
    claimed: [usize; 2],
) -> Result<Quantized> {
    let [weight, scales, biases] = tensors;
    let [rows, cols] = params.shape(weight.desc(), scales.desc(), biases.desc())?;
    if [rows, cols] != claimed {
        return Err(Error::Shape(format!(
            "the tensors of a [{rows}, {cols}] matrix, as {claimed:?}"
        )));
    }
    let shape = Shape {
        rows,
        cols,
        params,
        scalar: Scalar::new(scales.desc().dtype)?,
        paletted: false,
    };
    let padding = shape.padding() * (scales.desc().byte_len() / rows);
    Ok(Quantized {
        weight: base::copy(backend, weight, 0)?,
        groups: Groups::Arrays {
            scales: base::copy(backend, scales, padding)?,
            biases: base::copy(backend, biases, padding)?,
        },
        shape,
    })
}

/// A matrix whose scales and biases are a palette, and whose first index is at bit `offset` of `indices`.
fn paletted_matrix(
    backend: &Backend,
    tensors: [&TensorView<'_>; 3],
    offset: usize,
    params: AffineParams,
    [rows, cols]: [usize; 2],
) -> Result<Quantized> {
    let [weight, palette, indices] = tensors;
    let dtype = palette.desc().dtype;
    let groups = TensorDesc::new(dtype, [rows, cols / params.group_size()]);
    if params.shape(weight.desc(), &groups, &groups)? != [rows, cols] {
        return Err(Error::Shape(format!(
            "the tensors of a paletted matrix, as [{rows}, {cols}]"
        )));
    }
    let width = palette::checked(palette.desc(), indices.desc(), offset, groups.numel())?;
    // From the byte the first index starts in.
    let bytes = &indices.bytes()[offset / 8..];
    let indices = TensorView::new(TensorDesc::new(DType::U8, [bytes.len()]), bytes)?;
    Ok(Quantized {
        weight: base::copy(backend, weight, 0)?,
        groups: Groups::Paletted {
            palette: base::copy(backend, palette, 0)?,
            indices: base::copy(backend, &indices, 0)?,
            width,
            offset: u8::try_from(offset % 8).unwrap_or(0),
        },
        shape: Shape {
            rows,
            cols,
            params,
            scalar: Scalar::new(dtype)?,
            paletted: true,
        },
    })
}

/// Quantized matrices in a record have no padding, so only `gathered` products may use them. Paletted ones only fused products read.
impl Stored for AffineLayout {
    fn matrix(
        &self,
        shape: [usize; 2],
        parts: &[RecordPart],
        record: &Arc<Allocation>,
    ) -> Result<Matrix> {
        let view = |part: &RecordPart| {
            part.desc.check_bytes(part.range.len())?;
            View::from(Arc::clone(record)).range(&part.range)
        };
        let fits = |held: [usize; 2]| {
            if held == shape {
                Ok(())
            } else {
                Err(Error::Shape(format!(
                    "parts that aren't a {shape:?} matrix"
                )))
            }
        };
        let declared = |dtype: DType, held: DType| {
            if dtype == held {
                Ok(())
            } else {
                Err(Error::Shape(format!("scales of {held:?} as {dtype:?}")))
            }
        };
        let [rows, cols] = shape;
        let (params, weight, groups, scales) = match (self, parts) {
            (Self::Dense(layout), _) => return Stored::matrix(layout, shape, parts, record),
            (
                Self::Quantized {
                    params,
                    scales: dtype,
                },
                [weight, scales, biases],
            ) => {
                fits(params.shape(&weight.desc, &scales.desc, &biases.desc)?)?;
                declared(*dtype, scales.desc.dtype)?;
                let groups = Groups::Arrays {
                    scales: view(scales)?,
                    biases: view(biases)?,
                };
                (*params, weight, groups, scales.desc.dtype)
            }
            (
                Self::Paletted {
                    params,
                    scales: dtype,
                    width,
                },
                [weight, palette, indices],
            ) => {
                fits(params.shape_paletted(&weight.desc, &palette.desc, &indices.desc)?)?;
                declared(*dtype, palette.desc.dtype)?;
                let groups = rows * (cols / params.group_size());
                if palette::checked(&palette.desc, &indices.desc, 0, groups)? != *width {
                    return Err(Error::Shape(format!(
                        "indices of {width} bits for a palette {:?}",
                        palette.desc
                    )));
                }
                let groups = Groups::Paletted {
                    palette: view(palette)?,
                    indices: view(indices)?,
                    width: *width,
                    offset: 0,
                };
                (*params, weight, groups, palette.desc.dtype)
            }
            _ => return Err(Error::Shape("a quantized matrix is three tensors".into())),
        };
        Ok(Matrix::from(Quantized {
            weight: view(weight)?,
            shape: Shape {
                rows,
                cols,
                params,
                scalar: Scalar::new(scales)?,
                paletted: matches!(groups, Groups::Paletted { .. }),
            },
            groups,
        }))
    }

    fn reads(&self, backend: &Backend, dtype: DType, arithmetic: WeightArithmetic) -> Result<()> {
        let addresses = backend.kernels.read_addresses();
        match self {
            Self::Quantized { scales, .. } => {
                check_record(Scalar::new(*scales)?, false, dtype, arithmetic, addresses)
            }
            Self::Paletted { scales, .. } => {
                check_record(Scalar::new(*scales)?, true, dtype, arithmetic, addresses)
            }
            Self::Dense(layout) => layout.reads(backend, dtype, arithmetic),
        }
    }
}

matrix_families!(Affine, |backend, tensors| match tensors {
    AffineTensors::Quantized {
        weight,
        scales,
        biases,
        params,
        ..
    } => {
        let matrix = quantized(backend, [weight, scales, biases], *params, tensors.shape())?;
        Ok(Matrix::from(matrix))
    }
    AffineTensors::Paletted {
        weight,
        palette,
        indices,
        offset,
        params,
        ..
    } => {
        let tensors_ = [weight, palette, indices];
        let matrix = paletted_matrix(backend, tensors_, *offset, *params, tensors.shape())?;
        Ok(Matrix::from(matrix))
    }
    AffineTensors::Dense(matrix) => base::dense(backend, matrix),
});

/// Matrices whose scales and biases are a palette, for other than fused products.
const fn paletted() -> Error {
    Error::Unsupported("paletted scales and biases on Metal, but in fused products")
}

impl Format for Affine {
    fn check(_matrix: &Matrix) -> Result<()> {
        Ok(())
    }
}

/// A product of `size` with a quantized matrix of that size, from `x` to `out`.
///
/// # Safety
///
/// `x` and `out` must hold the rows of `size`, and the matrix must not be a record's: one kernel reads past it.
#[expect(clippy::too_many_arguments, reason = "one call's arguments")]
pub unsafe fn product(
    backend: &Backend,
    batch: &mut Batch,
    dtype: DType,
    arithmetic: WeightArithmetic,
    transposed: bool,
    matrix: &Quantized,
    x: View,
    out: View,
    size: Size,
) -> Result<()> {
    let shape = &matrix.shape;
    shape.check(dtype, arithmetic)?;
    shape.check_offsets(size)?;
    match (transposed, arithmetic) {
        (false, WeightArithmetic::Stored) => {
            let launch = shape.forward_stored(size.rows);
            // SAFETY: as for this function, and the offsets are checked.
            unsafe { vectors(backend, batch, &launch, matrix, x, out, size) }
        }
        (false, WeightArithmetic::Rounded) => {
            match shape.forward_rounded(size.rows, size.together) {
                Rounded::Whole(launch) => {
                    // SAFETY: as for this function, and the offsets are checked.
                    unsafe { rows(backend, batch, &launch, matrix, x, out, size) }
                }
                Rounded::Split { parts, count } => {
                    // SAFETY: as for this function, and the offsets are checked.
                    unsafe { split(backend, batch, &parts, count, matrix, x, out, size) }
                }
            }
        }
        (false, WeightArithmetic::Fused) => {
            // SAFETY: as for this function, and the offsets are checked.
            unsafe { fused_rows(backend, batch, dtype, matrix, &x, &out, size) }
        }
        (true, WeightArithmetic::Stored | WeightArithmetic::Fused) => {
            let launch = shape.transposed_stored(size.rows);
            // SAFETY: as for this function, and the offsets are checked.
            unsafe { vectors(backend, batch, &launch, matrix, x, out, size) }
        }
        (true, WeightArithmetic::Rounded) => {
            let launch = shape.transposed_rounded(size.rows);
            // SAFETY: as for this function, and the offsets are checked.
            unsafe { rows(backend, batch, &launch, matrix, x, out, size) }
        }
    }
}

/// A fused forward product, of the rows of `x` that follow each other.
///
/// # Safety
///
/// `x` and `out` must hold the rows of `size`, which must fit the matrix.
unsafe fn fused_rows(
    backend: &Backend,
    batch: &mut Batch,
    dtype: DType,
    matrix: &Quantized,
    x: &View,
    out: &View,
    size: Size,
) -> Result<()> {
    let shape = &matrix.shape;
    let whole = size.rows / LANES * LANES;
    batch.atomically(|batch| {
        for (first, rows, lanes) in [(0, whole, LANES), (whole, size.rows - whole, 1)] {
            if rows == 0 {
                continue;
            }
            let x = x.clone().skip(dtype, first * size.inputs);
            let out = out.clone();
            let out = out.part(dtype, first * size.outputs, rows * size.outputs);
            let arguments = matrix.fused_arguments(x, out, size)?;
            let launch = shape.fused("fused_rows", lanes, rows / lanes, []);
            // SAFETY: as for this function: the kernel writes `out` alone.
            unsafe { base::launch(backend, batch, &launch, arguments) }?;
        }
        Ok(())
    })
}

/// Forward products with the weights of matrices that are [alike](Quantized::is_like), as [`picked`] has them, but fused: in a launch for
/// groups of four rows of a matrix, one for pairs of a paletted matrix's rows, and one for the others.
///
/// # Safety
///
/// As for [`picked`].
#[cfg(feature = "moe")]
unsafe fn fused_picked(
    backend: &Backend,
    batch: &mut Batch,
    matrices: &[(&Quantized, usize)],
    (x, rows): (&View, &[usize]),
    out: &View,
    size: Size,
) -> Result<()> {
    let [(Quantized { shape, .. }, _), ..] = matrices else {
        return Ok(());
    };
    let list: Result<Vec<_>> = rows.iter().map(|row| constant(*row)).collect();
    let list: Vec<u8> = list?.into_iter().flat_map(i32::to_ne_bytes).collect();
    // The tables of groups of four rows, of two and of one, and how many groups each has.
    let mut tables = [LANES, 2, 1].map(|lanes| (lanes, Vec::new(), 0));
    let mut first = 0;
    for (matrix, count) in matrices {
        let place = matrix.place();
        let mut at = 0;
        while at < *count {
            // A paletted matrix's last two rows go together: its lookups are paid once for both.
            let (table, rows) = match (count - at, shape.paletted) {
                (LANES.., _) => (0, LANES),
                (2.., true) => (1, 2),
                _ => (2, 1),
            };
            let (_, bytes, groups) = &mut tables[table];
            bytes.extend_from_slice(place.bytes());
            // The entry ends at a multiple of a pointer's size.
            let ends = [constant(first + at)?, 0];
            bytes.extend(ends.into_iter().flat_map(i32::to_ne_bytes));
            *groups += 1;
            at += rows;
        }
        first += count;
    }
    for (lanes, table, groups) in tables {
        if table.is_empty() {
            continue;
        }
        let parts = matrices.iter().flat_map(|(matrix, _)| matrix.parts());
        let arguments = parts.fold(Arguments::default(), |arguments, part| {
            arguments.reached(part.clone())
        });
        let arguments = arguments
            .table(backend, 0, table)?
            .buffer(1, x.clone(), Use::Read)
            .buffer(2, out.clone(), Use::Write)
            .constant(3, constant(size.inputs)?.to_ne_bytes())
            .constant(4, constant(size.outputs)?.to_ne_bytes())
            .table(backend, 5, list.clone())?;
        let launch = shape.fused("fused_picked", lanes, groups, []);
        // SAFETY: as for this function: the tables have an entry per group of rows, and one per row.
        unsafe { base::launch(backend, batch, &launch, arguments) }?;
    }
    Ok(())
}

/// Forward products with the stored weights of matrices that are [alike](Quantized::is_like), in one launch. Each matrix has the
/// next of the rows, as many as its count. Row `i` of `out` is of row `rows[i]` of `x`.
///
/// # Safety
///
/// `x` must hold the rows that are named, and `out` one for each. `size` must be that of `out`, and fit each matrix.
#[cfg(feature = "moe")]
#[expect(clippy::too_many_arguments, reason = "one call's arguments")]
pub unsafe fn picked(
    backend: &Backend,
    batch: &mut Batch,
    dtype: DType,
    arithmetic: WeightArithmetic,
    matrices: &[(&Quantized, usize)],
    (x, rows): (View, &[usize]),
    out: View,
    size: Size,
) -> Result<()> {
    let [(Quantized { shape, .. }, _), ..] = matrices else {
        return Ok(());
    };
    shape.check(dtype, arithmetic)?;
    // The kernel finds a row's place in 64 bits.
    shape.check_offsets(Size { rows: 1, ..size })?;
    if arithmetic == WeightArithmetic::Fused {
        // SAFETY: as for this function.
        return unsafe { fused_picked(backend, batch, matrices, (&x, rows), &out, size) };
    }
    let mut table = Vec::with_capacity(rows.len() * (PLACE + 8));
    let mut arguments = Arguments::default();
    let mut left = rows.iter();
    for (matrix, count) in matrices {
        let place = matrix.place();
        for row in left.by_ref().take(*count) {
            table.extend_from_slice(place.bytes());
            // The entry ends at a multiple of a pointer's size.
            table.extend([constant(*row)?, 0].into_iter().flat_map(i32::to_ne_bytes));
        }
        for part in matrix.parts() {
            arguments = arguments.reached(part.clone());
        }
    }
    let arguments = arguments
        .table(backend, 0, table)?
        .buffer(1, x, Use::Read)
        .buffer(2, out, Use::Write)
        .constant(3, constant(size.inputs)?.to_ne_bytes())
        .constant(4, constant(size.outputs)?.to_ne_bytes());
    let launch = shape.gathered_stored(size.rows);
    // SAFETY: as for this function: the table has an entry per row, whose addresses are of matrices among the arguments.
    unsafe { base::launch(backend, batch, &launch, arguments) }
}

/// Products with the stored weights of matrices that are [alike](Quantized::is_like), in one launch: rows take turns with them. Records
/// nothing, and returns `false`, if no kernel does that.
///
/// # Safety
///
/// `x` and `out` must hold the rows of `size`, which must fit each matrix. The matrices must not be records'.
#[cfg(feature = "attn")]
pub unsafe fn turns(
    backend: &Backend,
    batch: &mut Batch,
    dtype: DType,
    transposed: bool,
    matrices: &[&Quantized],
    [x, out]: [View; 2],
    size: Size,
) -> Result<bool> {
    let launch = match matrices {
        [first, ..] if backend.kernels.read_addresses() => {
            first.shape.turns_stored(size.rows, transposed)
        }
        _ => None,
    };
    let Some((launch, Quantized { shape, .. })) = launch.zip(matrices.first()) else {
        return Ok(false);
    };
    shape.check(dtype, WeightArithmetic::Stored)?;
    // The kernel finds a row's place in 64 bits.
    shape.check_offsets(Size { rows: 1, ..size })?;
    let mut table = Vec::with_capacity(matrices.len() * PLACE);
    for matrix in matrices {
        table.extend_from_slice(matrix.place().bytes());
    }
    debug_assert_eq!(table.len(), matrices.len() * PLACE);
    let mut arguments = Arguments::default()
        .table(backend, 0, table)?
        .buffer(1, x, Use::Read)
        .buffer(2, out, Use::Write)
        .constant(3, constant(size.inputs)?.to_ne_bytes())
        .constant(4, constant(size.outputs)?.to_ne_bytes())
        .constant(5, constant(matrices.len())?.to_ne_bytes());
    for part in matrices.iter().flat_map(|matrix| matrix.parts()) {
        arguments = arguments.reached(part.clone());
    }
    // SAFETY: as for this function: the table has an entry per matrix, whose addresses are of matrices among the arguments.
    unsafe { base::launch(backend, batch, &launch, arguments) }?;
    Ok(true)
}

/// Where a matrix of each of a layer's experts is: the addresses of its parts, or zeros. All are [alike](Quantized::is_like).
#[cfg(feature = "moe")]
#[derive(Debug)]
pub struct Places {
    shape: Shape,
    count: usize,
    table: View,
}

#[cfg(feature = "moe")]
impl Places {
    /// Where `matrices` are. `None` if there are none, or if one isn't quantized, like the others (their scales and biases paletted or
    /// not, as the others'), and for activations of type `dtype`.
    pub fn new(
        backend: &Backend,
        dtype: DType,
        matrices: &[Option<&Matrix>],
    ) -> Result<Option<Self>> {
        let quantized = matrices.iter().map(|matrix| matrix.map(Matrix::quantized));
        let matrices: Vec<_> = quantized.collect();
        let Some(first) = matrices.iter().flatten().copied().flatten().next() else {
            return Ok(None);
        };
        let like = |matrix: Option<&Quantized>| matrix.is_some_and(|m| first.is_like(m));
        let alike = matrices.iter().flatten().copied().all(like);
        if !alike || first.shape.check(dtype, WeightArithmetic::Fused).is_err() {
            return Ok(None);
        }
        let place = first.shape.place();
        let mut bytes = Vec::with_capacity(matrices.len() * place);
        for matrix in &matrices {
            match matrix.flatten() {
                Some(matrix) => bytes.extend_from_slice(matrix.place().bytes()),
                None => bytes.resize(bytes.len() + place, 0),
            }
        }
        let table = Allocation::new(backend, matrices.len() * place)?;
        table.write(0, &bytes)?;
        Ok(Some(Self {
            shape: first.shape,
            count: matrices.len(),
            table: View::from(Arc::new(table)),
        }))
    }

    /// Outputs and inputs of each.
    pub const fn shape(&self) -> [usize; 2] {
        [self.shape.rows, self.shape.cols]
    }

    /// Whether [`routed`] takes them with `arithmetic`.
    pub fn takes(&self, arithmetic: WeightArithmetic) -> bool {
        arithmetic != WeightArithmetic::Rounded && self.shape.reads(arithmetic).is_ok()
    }

    /// A table of an entry per expert, whose first word is zero if it isn't there; how many there are; and words of an entry.
    pub const fn table(&self) -> (&View, usize, usize) {
        (
            &self.table,
            self.count,
            self.shape.place() / size_of::<u64>(),
        )
    }
}

/// A route on the device, as `route` of `moe.metal` writes it.
#[cfg(feature = "moe")]
#[derive(Clone, Debug)]
pub struct Picks {
    /// For each row, its picks' ids and then their weights.
    pub route: View,
    /// Picks of a row.
    pub top: usize,
}

/// Forward products with the weights of experts that the kernel finds in `places`, stored or fused, one for each pick. An expert that isn't there
/// gives zeros. The rows of `x` are picks if `own`, and those that pick otherwise.
///
/// # Safety
///
/// `x`, `out` and the route must hold their rows, as many as `size` has picks, and `found` all that `places` says.
#[cfg(feature = "moe")]
#[expect(clippy::too_many_arguments, reason = "one call's arguments")]
pub unsafe fn routed(
    backend: &Backend,
    batch: &mut Batch,
    places: &Places,
    arithmetic: WeightArithmetic,
    found: &Arc<Found>,
    picks: &Picks,
    own: bool,
    [x, out]: [View; 2],
    size: Size,
) -> Result<()> {
    let shape = &places.shape;
    shape.reads(arithmetic)?;
    // The kernel finds a row's place in 64 bits.
    shape.check_offsets(Size { rows: 1, ..size })?;
    let arguments = Arguments::in_order(
        [
            (places.table.clone(), Use::Read),
            (x, Use::Read),
            (out, Use::Write),
        ],
        [constant(size.inputs)?, constant(size.outputs)?],
    );
    let arguments = arguments
        .buffer(5, picks.route.clone(), Use::Read)
        .constant(6, constant(picks.top)?.to_ne_bytes())
        .constant(7, constant(places.count)?.to_ne_bytes())
        .found(Arc::clone(found));
    let launch = match arithmetic {
        WeightArithmetic::Stored => shape.routed_stored(size.rows, own),
        WeightArithmetic::Fused => shape.fused("fused_routed", 1, size.rows, [&own]),
        WeightArithmetic::Rounded => {
            return Err(Error::Unsupported("rounded weights of picks on the GPU"));
        }
    };
    // SAFETY: as for this function: the kernel uses no address but those in the table.
    unsafe { base::launch(backend, batch, &launch, arguments) }
}

/// A forward product of `size` with rounded weights for an expert's picks, with the kernel of MLX's sorted gathers.
///
/// # Safety
///
/// `x` and `out` must hold the rows of `size`, which must fit the matrix.
#[cfg(feature = "moe")]
pub unsafe fn gathered(
    backend: &Backend,
    batch: &mut Batch,
    dtype: DType,
    matrix: &Quantized,
    x: View,
    out: View,
    size: Size,
) -> Result<()> {
    let shape = &matrix.shape;
    shape.check(dtype, WeightArithmetic::Rounded)?;
    shape.check_offsets(size)?;
    let [scales, biases] = matrix.arrays()?;
    // A stack of one, whose picks start at the first row.
    let start = Allocation::new(backend, size_of::<i32>())?;
    let launch = shape.gathered_rounded(size.rows);
    let arguments = Arguments::in_order(
        [
            (x, Use::Read),
            (matrix.weight.clone(), Use::Read),
            (scales.clone(), Use::Read),
            (biases.clone(), Use::Read),
            (View::from(Arc::new(start)), Use::Read),
            (out, Use::Write),
        ],
        [
            constant(size.rows)?,
            constant(size.outputs)?,
            constant(size.inputs)?,
            1,
        ],
    );
    // SAFETY: as for this function: the one offset is zero, and the kernel writes `out` alone.
    unsafe { base::launch(backend, batch, &launch, arguments) }
}

/// Records `out = T(x · matrixᵀ + bias)` for `rows` rows of `x`, the `f32` bias added before the one rounding; the weights rounded to
/// `T` first if `arithmetic` says so.
///
/// # Safety
///
/// `x`, `out` and `bias` must hold the rows' inputs, outputs and an `f32` an output.
pub unsafe fn biased(
    backend: &Backend,
    batch: &mut Batch,
    dtype: DType,
    arithmetic: WeightArithmetic,
    matrix: &Quantized,
    [bias, x, out]: [View; 3],
    rows: usize,
) -> Result<()> {
    let Shape {
        rows: outputs,
        cols: inputs,
        params,
        scalar,
        ..
    } = matrix.shape;
    matrix.shape.check(dtype, arithmetic)?;
    let [scales, biases] = matrix.arrays()?;
    if rows == 0 {
        return Ok(());
    }
    let launch = Launch {
        kernel: Kernel::new(
            Family::Elementwise,
            "biased_affine",
            &[
                scalar.to_string(),
                Scalar::new(dtype)?.to_string(),
                params.group_size().to_string(),
                params.bits().to_string(),
            ],
        ),
        grid: Grid::Groups([outputs, rows, 1]),
        group: [32, 1, 1],
    };
    let rounded = i32::from(arithmetic == WeightArithmetic::Rounded);
    let arguments = Arguments::in_order(
        [
            (matrix.weight.clone(), Use::Read),
            (scales.clone(), Use::Read),
            (biases.clone(), Use::Read),
            (x, Use::Read),
            (bias, Use::Read),
            (out, Use::Write),
        ],
        [constant(inputs)?, constant(outputs)?, rounded],
    );
    // SAFETY: as for this function; the matrix holds its weights.
    unsafe { base::launch(backend, batch, &launch, arguments) }
}

/// An embedding from a quantized matrix.
pub fn embed(
    backend: &Backend,
    batch: &mut Batch,
    dtype: DType,
    matrix: &Quantized,
    tokens: (&Buffer, bool),
    out: &Buffer,
) -> Result<()> {
    let Shape {
        rows,
        cols,
        params,
        scalar,
        ..
    } = matrix.shape;
    let [scales, biases] = matrix.arrays()?;
    let kernel = Kernel::new(
        Family::Elementwise,
        "embed_affine",
        &[
            scalar.to_string(),
            Scalar::new(dtype)?.to_string(),
            params.group_size().to_string(),
            params.bits().to_string(),
        ],
    );
    let arguments = |tokens, out, width| {
        Arguments::in_order(
            [
                (matrix.weight.clone(), Use::Read),
                (scales.clone(), Use::Read),
                (biases.clone(), Use::Read),
                (tokens, Use::Read),
                (out, Use::Write),
            ],
            [width],
        )
    };
    // SAFETY: the kernel reads row `token` of the matrix, and writes the rows of `out`, whose size is checked.
    unsafe {
        base::embedding(
            backend,
            batch,
            dtype,
            [rows, cols],
            kernel,
            tokens,
            out,
            arguments,
        )
    }
}

impl Quantized {
    /// The buffers that every kernel takes but the fused ones.
    fn buffers(&self, x: View, out: View) -> Result<[(View, Use); 5]> {
        let [scales, biases] = self.arrays()?;
        Ok([
            (self.weight.clone(), Use::Read),
            (scales.clone(), Use::Read),
            (biases.clone(), Use::Read),
            (x, Use::Read),
            (out, Use::Write),
        ])
    }

    /// The arguments of `fused_rows`: those of the others, with the parts of either kind, and the indices' width and offset.
    fn fused_arguments(&self, x: View, out: View, size: Size) -> Result<Arguments> {
        let [weight, first, second] = self.parts().map(Clone::clone);
        let buffers = [
            (weight, Use::Read),
            (first, Use::Read),
            (second, Use::Read),
            (x, Use::Read),
            (out, Use::Write),
        ];
        let sizes = [constant(size.inputs)?, constant(size.outputs)?];
        let arguments = Arguments::in_order(buffers, sizes);
        Ok(match self.groups {
            Groups::Paletted { width, offset, .. } => {
                let code = [width, offset].map(u32::from);
                arguments.bytes(7, code.into_iter().flat_map(u32::to_ne_bytes).collect())
            }
            Groups::Arrays { .. } => arguments,
        })
    }
}

/// A kernel that takes the inputs and outputs of a row.
///
/// # Safety
///
/// As for [`base::launch`], with `x` and `out` of the rows of `size`.
unsafe fn vectors(
    backend: &Backend,
    batch: &mut Batch,
    launch: &Launch,
    matrix: &Quantized,
    x: View,
    out: View,
    size: Size,
) -> Result<()> {
    let constants = [constant(size.inputs)?, constant(size.outputs)?];
    // SAFETY: as for this function: these kernels only write their last buffer.
    unsafe { run(backend, batch, launch, matrix.buffers(x, out)?, constants) }
}

/// A kernel that also takes the number of rows.
///
/// # Safety
///
/// As for [`base::launch`], with `x` and `out` of the rows of `size`.
unsafe fn rows(
    backend: &Backend,
    batch: &mut Batch,
    launch: &Launch,
    matrix: &Quantized,
    x: View,
    out: View,
    size: Size,
) -> Result<()> {
    let constants = [
        constant(size.inputs)?,
        constant(size.outputs)?,
        constant(size.rows)?,
    ];
    // SAFETY: as for this function: these kernels only write their last buffer.
    unsafe { run(backend, batch, launch, matrix.buffers(x, out)?, constants) }
}

/// A product in `count` parts, added in `f32` and rounded once.
///
/// # Safety
///
/// As for [`base::launch`], with `x` and `out` of the rows of `size`.
#[expect(clippy::too_many_arguments, reason = "one call's arguments")]
unsafe fn split(
    backend: &Backend,
    batch: &mut Batch,
    launch: &Launch,
    count: usize,
    matrix: &Quantized,
    x: View,
    out: View,
    size: Size,
) -> Result<()> {
    let values = size.rows * size.outputs;
    let desc = TensorDesc::new(DType::F32, [count, values]);
    let sums = View::from(Arc::new(Allocation::for_desc(backend, &desc)?));
    let (stride, outputs) = (constant(values)?, constant(size.outputs)?);
    let constants = [
        constant(size.inputs)?,
        outputs,
        constant(size.rows)?,
        constant(size.inputs / count)?,
        stride,
    ];
    let shape = [size.rows, size.outputs];
    batch.atomically(|batch| {
        // SAFETY: as for this function, and `sums` holds the rows of every part.
        unsafe {
            run(
                backend,
                batch,
                launch,
                matrix.buffers(x, sums.clone())?,
                constants,
            )?;
            base::add_parts(
                backend,
                batch,
                matrix.shape.scalar,
                count,
                shape,
                [sums, out],
            )
        }
    })
}

/// # Safety
///
/// As for [`base::launch`].
unsafe fn run<const N: usize>(
    backend: &Backend,
    batch: &mut Batch,
    launch: &Launch,
    buffers: [(View, Use); 5],
    constants: [i32; N],
) -> Result<()> {
    let arguments = Arguments::in_order(buffers, constants);
    // SAFETY: as for this function.
    unsafe { base::launch(backend, batch, launch, arguments) }
}

#[cfg(test)]
mod tests {
    use std::assert_matches;

    #[cfg(feature = "attn")]
    use rheon_core::Completion as _;
    use rheon_core::{
        Backend as _, DType, Queue as _, TensorDesc, TensorView,
        WeightArithmetic::{
            self, Fused as FusedWeights, Rounded as RoundedWeights, Stored as StoredWeights,
        },
        backend::DeviceBuffer as _,
    };

    use rheon_core::RecordLayout;
    use rheon_quant_mlx::palette::Palette;

    use crate::base::view as all_of;

    #[cfg(feature = "attn")]
    use super::turns;
    use super::{
        AffineLayout, AffineParams, Allocation, Arc, Backend, Batch, Buffer, Error, Grid,
        Quantized, RecordPart, Result, Rounded, Scalar, Shape, Size, Stored, Use, View,
        check_record, parts, product, quantized,
    };

    /// A `bf16` matrix of zeros, at 4 bits in groups of 64.
    fn zeros(backend: &Backend, [rows, cols]: [usize; 2]) -> Quantized {
        let (words, groups) = (vec![0; rows * cols / 2], vec![0; rows * cols / 32]);
        let view = |dtype, width, bytes| {
            TensorView::new(TensorDesc::new(dtype, [rows, width]), bytes).unwrap()
        };
        let (weight, scales, biases) = (
            view(DType::U32, cols / 8, words.as_slice()),
            view(DType::BF16, cols / 64, groups.as_slice()),
            view(DType::BF16, cols / 64, groups.as_slice()),
        );
        let params = AffineParams::new(4, 64).unwrap();
        quantized(backend, [&weight, &scales, &biases], params, [rows, cols]).unwrap()
    }

    /// A matrix of made-up values.
    #[cfg(feature = "attn")]
    fn made(
        backend: &Backend,
        dtype: DType,
        [rows, cols]: [usize; 2],
        params: AffineParams,
        seed: usize,
    ) -> Quantized {
        let (bits, group) = (usize::from(params.bits()), params.group_size());
        let words: Vec<u8> = (0..rows * cols * bits / 32)
            .flat_map(|i| {
                let word = u32::try_from((seed + i * 7919) % 65_537).unwrap();
                word.wrapping_mul(0x9E37_79B9).to_le_bytes()
            })
            .collect();
        let values = |step: usize| -> Vec<u8> {
            let values = (0..rows * cols / group).map(|i| (seed + i * step) % 61);
            let values = values.map(|v| f32::from(u8::try_from(v).unwrap()) / 900.0 - 0.02);
            encode(dtype, values)
        };
        let (scales, biases) = (values(31), values(17));
        let view = |dtype, width, bytes| {
            TensorView::new(TensorDesc::new(dtype, [rows, width]), bytes).unwrap()
        };
        let weight = view(DType::U32, cols * bits / 32, words.as_slice());
        let tensors = [
            &weight,
            &view(dtype, cols / group, scales.as_slice()),
            &view(dtype, cols / group, biases.as_slice()),
        ];
        quantized(backend, tensors, params, [rows, cols]).unwrap()
    }

    #[cfg(feature = "attn")]
    fn encode(dtype: DType, values: impl Iterator<Item = f32>) -> Vec<u8> {
        let bytes = values.map(|v| match dtype {
            DType::F32 => v.to_le_bytes().to_vec(),
            _ => half::bf16::from_f32(v).to_le_bytes().to_vec(),
        });
        bytes.flatten().collect()
    }

    /// Each row as if its matrix were the only one. Where no kernel takes them together, none is recorded.
    #[cfg(feature = "attn")]
    #[test]
    fn rows_that_take_turns_equal_products_alone() {
        // With a table that goes with the launch, and one that is a buffer.
        for heads in [5, 171] {
            rows_take_turns(heads);
        }
    }

    #[cfg(feature = "attn")]
    fn rows_take_turns(heads: usize) {
        let backend = Backend::new().unwrap();
        for (transposed, shape, bits, group, together) in [
            (false, [40, 512], 4, 64, true),
            // A last tile that is short.
            (false, [44, 512], 4, 64, true),
            (false, [5, 512], 4, 32, true),
            // Too narrow for the fast kernel.
            (false, [24, 32], 4, 32, true),
            (false, [20, 96], 8, 32, true),
            (false, [256, 512], 8, 64, true),
            // Kernels for rows this short.
            (false, [40, 128], 4, 64, false),
            (false, [40, 64], 4, 32, false),
            (true, [256, 512], 4, 64, true),
            (true, [20, 512], 4, 64, true),
            (true, [33, 64], 8, 32, true),
            (true, [4, 32], 4, 32, true),
            (false, [24, 512], 2, 64, true),
            (true, [64, 512], 2, 64, true),
            (false, [24, 512], 1, 64, true),
        ] {
            for dtype in [DType::F32, DType::BF16] {
                let params = AffineParams::new(bits, group).unwrap();
                let matrices: Vec<_> = (0..heads)
                    .map(|seed| made(&backend, dtype, shape, params, seed * 137 + 11))
                    .collect();
                let [to, from] = shape;
                let [inputs, outputs] = if transposed { [to, from] } else { [from, to] };
                let size = |rows| Size {
                    rows,
                    inputs,
                    outputs,
                    together: outputs,
                };
                // Three rows of heads.
                let rows = 3 * heads;
                let x: Vec<u8> = encode(
                    dtype,
                    (0..rows * inputs).map(|i| {
                        f32::from(u8::try_from((i * 37 + i / 7) % 199).unwrap()) / 70.0 - 1.4
                    }),
                );
                let desc = |width| TensorDesc::new(dtype, [rows, width]);
                let x = backend
                    .upload(&TensorView::new(desc(inputs), &x).unwrap())
                    .unwrap();
                let [all, alone] = [(); 2].map(|()| backend.alloc(&desc(outputs)).unwrap());
                let queue = backend.new_queue().unwrap();
                let mut batch = queue.batch();
                let of: Vec<_> = matrices.iter().collect();
                let views = [all_of(&x), all_of(&all)];
                // SAFETY: the buffers hold the rows.
                let done = unsafe {
                    turns(
                        &backend,
                        &mut batch,
                        dtype,
                        transposed,
                        &of,
                        views,
                        size(rows),
                    )
                };
                assert_eq!(done.unwrap(), together, "{shape:?}");
                assert_eq!(batch.launches().len(), usize::from(together));
                for row in 0..rows {
                    let x = all_of(&x).part(dtype, row * inputs, inputs);
                    let out = all_of(&alone).part(dtype, row * outputs, outputs);
                    let matrix = &matrices[row % heads];
                    // SAFETY: the views hold a row.
                    unsafe {
                        product(
                            &backend,
                            &mut batch,
                            dtype,
                            StoredWeights,
                            transposed,
                            matrix,
                            x,
                            out,
                            size(1),
                        )
                    }
                    .unwrap();
                }
                queue.commit(batch).wait_host().unwrap();
                if together {
                    let (all, alone) = (all.to_bytes(), alone.to_bytes());
                    assert!(all == alone, "{transposed} {shape:?} {bits} {dtype:?}");
                    assert!(alone.iter().any(|byte| *byte != 0));
                }
            }
        }
    }

    /// Records a product of `rows` rows, and returns what it recorded with its buffers.
    fn record(
        backend: &Backend,
        matrix: &Quantized,
        forward: bool,
        arithmetic: WeightArithmetic,
        rows: usize,
    ) -> (Result<()>, Batch, Buffer, Buffer) {
        let Shape {
            rows: outputs,
            cols: inputs,
            ..
        } = matrix.shape;
        let buffer = |width| {
            let desc = TensorDesc::new(DType::BF16, [rows, width]);
            backend.alloc(&desc).unwrap()
        };
        let (wide, narrow) = (buffer(inputs), buffer(outputs));
        let (x, out) = if forward {
            (wide, narrow)
        } else {
            (narrow, wide)
        };
        let mut batch = backend.new_queue().unwrap().batch();
        let (inputs, outputs) = if forward {
            (inputs, outputs)
        } else {
            (outputs, inputs)
        };
        let size = Size {
            rows,
            inputs,
            outputs,
            together: outputs,
        };
        // SAFETY: nothing is committed.
        let done = unsafe {
            product(
                backend,
                &mut batch,
                DType::BF16,
                arithmetic,
                !forward,
                matrix,
                all_of(&x),
                all_of(&out),
                size,
            )
        };
        (done, batch, x, out)
    }

    #[test]
    fn launches_say_what_they_read_and_write() {
        let backend = Backend::new().unwrap();
        let matrix = zeros(&backend, [32, 512]);
        for (forward, arithmetic, launches) in [
            (true, StoredWeights, 1),
            (true, RoundedWeights, 2),
            (false, StoredWeights, 1),
            (false, RoundedWeights, 1),
        ] {
            let (done, batch, x, out) = record(&backend, &matrix, forward, arithmetic, 14);
            done.unwrap();
            let uses: Vec<_> = batch.launches().into_iter().map(|(_, uses)| uses).collect();
            assert_eq!(uses.len(), launches);
            let read = |view: &View| (view.allocation().id(), Use::Read);
            let (x, out) = (x.0.id(), out.0.id());
            let [weight, scales, biases] = matrix.parts().map(read);
            let inputs = [weight, scales, biases, (x, Use::Read)];
            assert_eq!(uses[0][..4], inputs);
            if launches == 1 {
                assert_eq!(uses[0][4..], [(out, Use::Write)]);
            } else {
                // Through scratch that nothing else uses.
                let [(scratch, Use::Write)] = uses[0][4..] else {
                    panic!("{uses:?}");
                };
                assert!(![x, out].contains(&scratch));
                assert_eq!(uses[1], [(scratch, Use::Read), (out, Use::Write)]);
            }
        }
    }

    /// Parts of a record whose palette or indices would let a kernel read outside them, or whose width or scales' type isn't the
    /// layout's.
    #[test]
    fn records_that_do_not_fit_are_refused() {
        let backend = Backend::new().unwrap();
        let params = AffineParams::new(4, 64).unwrap();
        let ([rows, cols], groups) = ([8, 256], 32);
        let values = |seed: u16| -> Vec<u8> {
            let values = (0..groups).map(|g: u16| 0x3c00 + (g * 7 + seed) % 9);
            values.flat_map(u16::to_le_bytes).collect()
        };
        let view = |bytes| TensorView::new(TensorDesc::new(DType::BF16, [rows, 4]), bytes).unwrap();
        let (scales, biases) = (values(1), values(2));
        let palette = Palette::new(&view(&scales), &view(&biases), rows * cols / 2).unwrap();
        let layout = |width| AffineLayout::Paletted {
            params,
            scales: DType::BF16,
            width,
        };
        let f32s = AffineLayout::Paletted {
            params,
            scales: DType::F32,
            width: palette.width,
        };
        let record = RecordLayout::new([(rows, cols, layout(palette.width))]).unwrap();
        let bytes = record
            .pack([&[0x5a; 1024][..], &palette.palette, &palette.indices])
            .unwrap();
        let allocation = Allocation::new(&backend, bytes.len()).unwrap();
        allocation.write(0, &bytes).unwrap();
        let allocation = Arc::new(allocation);
        let parts = &record.matrices()[0].parts;
        let matrix = |layout: AffineLayout, parts: &[RecordPart]| {
            Stored::matrix(&layout, [rows, cols], parts, &allocation)
        };
        matrix(layout(palette.width), parts).unwrap();
        let changed = |at: usize, shape: &[usize], len: usize| {
            let mut parts = parts.clone();
            let part = &mut parts[at];
            part.desc = TensorDesc::new(part.desc.dtype, shape);
            part.range = part.range.start..part.range.start + len;
            parts
        };
        let entries = 1 << palette.width;
        let indices = palette.indices.len();
        let width = palette.width;
        for (what, layout, parts) in [
            (
                "a palette of three dimensions",
                layout(width),
                changed(1, &[entries, 2, 1], entries * 4),
            ),
            (
                "one of other than 2^width entries",
                layout(width),
                changed(1, &[entries - 1, 2], entries * 4 - 4),
            ),
            (
                "indices too short",
                layout(width),
                changed(2, &[indices - 3], indices - 3),
            ),
            (
                "a width that isn't the palette's",
                layout(width + 1),
                parts.clone(),
            ),
            ("scales of another type", f32s, parts.clone()),
        ] {
            let got = matrix(layout, &parts);
            assert_matches!(got, Err(Error::Shape(_)), "{what}");
        }
        // Scales and biases of another type than a plain layout says.
        let plain = |scales| AffineLayout::Quantized { params, scales };
        let record = RecordLayout::new([(rows, cols, plain(DType::BF16))]).unwrap();
        let bytes = record.pack([&[0x5a; 1024][..], &scales, &biases]).unwrap();
        let allocation = Allocation::new(&backend, bytes.len()).unwrap();
        allocation.write(0, &bytes).unwrap();
        let (allocation, parts) = (Arc::new(allocation), &record.matrices()[0].parts);
        Stored::matrix(&plain(DType::BF16), [rows, cols], parts, &allocation).unwrap();
        let got = Stored::matrix(&plain(DType::F32), [rows, cols], parts, &allocation);
        assert_matches!(got, Err(Error::Shape(_)));
    }

    /// A record's quantized matrix is read by address unless its weights are rounded; and scales, activations and weights as
    /// dispatch takes them.
    #[test]
    fn records_need_what_their_products_need() {
        for paletted in [false, true] {
            for addresses in [false, true] {
                for arithmetic in [StoredWeights, FusedWeights, RoundedWeights] {
                    let got =
                        check_record(Scalar::Bf16, paletted, DType::BF16, arithmetic, addresses);
                    let reads = (addresses || arithmetic == RoundedWeights)
                        && (!paletted || arithmetic == FusedWeights);
                    assert_eq!(
                        got.is_ok(),
                        reads,
                        "{paletted}, {addresses}, {arithmetic:?}"
                    );
                    if !reads {
                        assert_matches!(got, Err(Error::Unsupported(_)));
                    }
                }
            }
            let got = check_record(Scalar::F32, paletted, DType::BF16, FusedWeights, true);
            assert_matches!(got, Err(Error::Unsupported(_)));
            let got = check_record(Scalar::F32, paletted, DType::F32, RoundedWeights, true);
            assert_matches!(got, Err(Error::Unsupported(_)));
        }
    }

    #[test]
    fn padding_is_allocated_and_the_bytes_before_it_kept() {
        let backend = Backend::new().unwrap();
        for ([rows, cols], want) in [([8, 128], 64), ([65, 128], 128), ([8, 512], 8)] {
            let matrix = zeros(&backend, [rows, cols]);
            for view in matrix.arrays().unwrap() {
                assert_eq!(view.allocation().len(), want * cols / 64 * 2);
            }
            assert_eq!(matrix.weight.allocation().len(), rows * cols / 2);
        }
    }

    /// The shape is far larger than the buffers, so a launch would go out of bounds.
    #[test]
    fn products_whose_offsets_do_not_fit_record_nothing() {
        let backend = Backend::new().unwrap();
        let mut matrix = zeros(&backend, [8, 64]);
        matrix.shape = Shape {
            rows: 65_536,
            cols: 65_536,
            ..matrix.shape
        };
        for forward in [true, false] {
            for arithmetic in [StoredWeights, RoundedWeights] {
                let (done, batch, _, out) = record(&backend, &matrix, forward, arithmetic, 1);
                assert_matches!(done, Err(Error::Unsupported(_)));
                assert!(batch.steps.is_empty());
                assert!(!out.in_use());
            }
        }
    }

    fn shape([rows, cols]: [usize; 2], bits: u8) -> Shape {
        Shape {
            rows,
            cols,
            params: AffineParams::new(bits, 32).unwrap(),
            scalar: Scalar::Bf16,
            paletted: false,
        }
    }

    /// The kernel for a stored forward product, without the arguments that all share.
    fn forward(size: [usize; 2], bits: u8) -> String {
        let name = shape(size, bits).forward_stored(1).kernel.to_string();
        name.replace(&format!("<bfloat16_t, 32, {bits}, "), "<")
    }

    #[test]
    fn stored_forward_products_use_the_kernel_mlx_picks_for_one_row() {
        let cases = [
            ([8, 64], 4, "affine_qmv_quad<64, false>"),
            ([8, 128], 8, "affine_qmv_quad<128, false>"),
            ([8, 128], 1, "affine_qmv_quad<128, false>"),
            ([8, 64], 1, "affine_qmv<false, false>"),
            ([8, 512], 4, "affine_qmv_fast<false, false>"),
            ([9, 512], 4, "affine_qmv_fast<false, true>"),
            ([9, 256], 8, "affine_qmv_fast<false, true>"),
            ([9, 256], 4, "affine_qmv<false, false>"),
            ([8, 512], 2, "affine_qmv_fast<false, false>"),
            ([8, 1024], 1, "affine_qmv<false, false>"),
            ([8, 2048], 1, "affine_qmv_fast<false, false>"),
            ([8, 96], 4, "affine_qmv<false, false>"),
            ([8, 32], 4, "affine_qmv<false, false>"),
        ];
        for (size, bits, want) in cases {
            assert_eq!(forward(size, bits), want, "{size:?} at {bits} bits");
        }
    }

    #[test]
    fn scales_are_padded_for_the_kernel_that_reads_past_them() {
        for (size, want) in [
            ([8, 64], 56),
            ([64, 128], 0),
            ([65, 128], 63),
            ([8, 512], 0),
            ([8, 96], 0),
        ] {
            assert_eq!(shape(size, 4).padding(), want, "{size:?}");
        }
        assert_eq!(shape([8, 64], 1).padding(), 0);
    }

    /// The flag for aligned outputs doesn't change answers: it decides whether the kernel may read past the matrix.
    #[test]
    fn rounded_forward_kernels_are_told_whether_outputs_are_whole_tiles() {
        let name = |size: [usize; 2], together| match shape(size, 4).forward_rounded(14, together) {
            Rounded::Whole(launch) => launch.kernel.to_string(),
            Rounded::Split { parts, .. } => parts.kernel.to_string(),
        };
        for (size, together, want) in [
            ([64, 32], 64, "affine_qmm_t<bfloat16_t, 32, 4, true, false>"),
            (
                [65, 32],
                65,
                "affine_qmm_t<bfloat16_t, 32, 4, false, false>",
            ),
            (
                [64, 512],
                64,
                "affine_qmm_t_splitk<bfloat16_t, 32, 4, true>",
            ),
            (
                [65, 512],
                65,
                "affine_qmm_t_splitk<bfloat16_t, 32, 4, false>",
            ),
            // Half of a stack that is whole tiles.
            (
                [48, 32],
                96,
                "affine_qmm_t<bfloat16_t, 32, 4, false, false>",
            ),
            (
                [48, 512],
                96,
                "affine_qmm_t_splitk<bfloat16_t, 32, 4, false>",
            ),
        ] {
            assert_eq!(name(size, together), want, "{size:?} of {together}");
        }
    }

    #[test]
    fn launches_cover_every_row_and_output() {
        let groups = |[rows, cols]: [usize; 2], calls: usize| {
            let shape = shape([rows, cols], 4);
            let whole = match shape.forward_rounded(calls, rows) {
                Rounded::Whole(launch) | Rounded::Split { parts: launch, .. } => launch,
            };
            let launches = [
                shape.forward_stored(calls),
                shape.transposed_stored(calls),
                whole,
                shape.transposed_rounded(calls),
            ];
            // The last of a split product's three is its parts.
            launches.map(|launch| match launch.grid {
                Grid::Groups([across, down, _]) => [across, down],
                Grid::Threads(_) => panic!("{launch:?}"),
            })
        };
        assert_eq!(groups([65, 128], 33), [[33, 2], [33, 2], [3, 2], [4, 2]]);
        assert_eq!(groups([65, 96], 32), [[32, 9], [32, 2], [3, 1], [3, 1]]);
    }

    #[test]
    fn parts_follow_mlxs_formula() {
        // About 512 threadgroups, as far as the inputs divide.
        assert_eq!(parts([2, 1], 512, 64), 8);
        assert_eq!(parts([64, 1], 2048, 64), 8);
        assert_eq!(parts([64, 2], 2048, 64), 4);
        assert_eq!(parts([600, 1], 2048, 64), 1);
        assert_eq!(parts([1, 1], 64, 64), 1);
        assert_eq!(parts([1, 1], 96, 32), 3);
        // Parts are whole groups, so five of them don't fit 384 inputs, but three do.
        assert_eq!(parts([100, 1], 384, 64), 3);
        assert_eq!(parts([128, 1], 320, 64), 1);
        assert_eq!(parts([128, 1], 256, 128), 2);
    }

    #[test]
    fn offsets_past_32_bits_are_unsupported() {
        let check = |[rows, cols]: [usize; 2], bits, calls| {
            let size = Size {
                rows: calls,
                inputs: cols,
                outputs: rows,
                together: rows,
            };
            shape([rows, cols], bits).check_offsets(size)
        };
        // The last weight is byte 2^31 - 1 at most, after the kernel's last block of outputs.
        check([32_704, 65_536], 8, 1).unwrap();
        for (size, bits, calls) in [
            ([32_768, 65_536], 8, 1),
            ([32_800, 65_536], 8, 1),
            ([32_705, 65_536], 8, 1),
            ([65_536, 65_536], 4, 1),
            ([8, 65_536], 4, 32_768),
            ([65_536, 64], 4, 32_768),
            ([usize::MAX, 64], 4, 1),
            ([1 << 40, 1 << 40], 4, 1),
        ] {
            assert_matches!(
                check(size, bits, calls),
                Err(Error::Unsupported(_)),
                "{size:?}, {calls} rows"
            );
        }
        check([65_472, 65_536], 4, 1).unwrap();
        check([8, 65_536], 4, 32_704).unwrap();
    }

    #[test]
    fn other_types_are_unsupported() {
        use rheon_core::WeightArithmetic::{Rounded, Stored};
        let bf16 = shape([8, 64], 4);
        bf16.check(DType::BF16, Stored).unwrap();
        bf16.check(DType::BF16, Rounded).unwrap();
        bf16.check(DType::F32, Stored).unwrap_err();
        bf16.check(DType::F16, Stored).unwrap_err();
        let f32 = Shape {
            scalar: Scalar::F32,
            ..bf16
        };
        f32.check(DType::F32, Stored).unwrap();
        f32.check(DType::F32, Rounded).unwrap_err();
        f32.check(DType::BF16, Stored).unwrap_err();
    }

    #[cfg(feature = "moe")]
    mod gathers {
        use crate::{
            affine::{fused_rows, gathered, picked},
            buffer,
        };

        use super::{
            Backend, Batch, DType, Error, Grid, Quantized, Result, RoundedWeights, Shape, Size,
            StoredWeights, WeightArithmetic, all_of, assert_matches, shape, zeros,
        };
        use rheon_core::{Backend as _, Queue as _};

        #[test]
        fn gathers_never_use_the_kernel_that_reads_past_a_record() {
            for (size, bits, want) in [
                ([8, 64], 4, "picked_qmv<bfloat16_t, 32, 4, false>"),
                ([8, 128], 4, "picked_qmv<bfloat16_t, 32, 4, false>"),
                ([8, 512], 4, "picked_qmv<bfloat16_t, 32, 4, true>"),
                ([9, 512], 4, "picked_qmv<bfloat16_t, 32, 4, false>"),
                ([16, 256], 8, "picked_qmv<bfloat16_t, 32, 8, true>"),
                ([16, 256], 4, "picked_qmv<bfloat16_t, 32, 4, false>"),
            ] {
                let launch = shape(size, bits).gathered_stored(3);
                assert_eq!(launch.kernel.to_string(), want, "{size:?} at {bits} bits");
                let groups = [3, size[0].div_ceil(8), 1];
                assert_eq!(launch.grid, Grid::Groups(groups), "{size:?}");
            }
        }

        /// The flags for whole tiles don't change answers: they decide whether the kernel may go past them.
        #[test]
        fn rounded_gathers_are_told_whether_their_ends_are_whole_tiles() {
            for (size, rows, groups, whole) in [
                ([64, 96], 1, [2, 1, 1], [true, true]),
                ([48, 96], 16, [2, 1, 1], [false, true]),
                ([65, 80], 17, [3, 2, 1], [false, false]),
            ] {
                let launch = shape(size, 4).gathered_rounded(rows);
                assert_eq!(launch.grid, Grid::Groups(groups), "{size:?}");
                let constants = [(201, whole[0]), (202, whole[1])];
                let want = launch.kernel.clone().with_constants(&constants);
                assert_eq!(launch.kernel, want, "{size:?}");
            }
        }

        /// A forward gather of one row, with what it recorded and the names of its kernels.
        fn gather(
            matrix: &Quantized,
            backend: &Backend,
            arithmetic: WeightArithmetic,
        ) -> (Result<()>, Batch) {
            let [outputs, inputs] = [matrix.shape.rows, matrix.shape.cols];
            let [x, out] = [inputs, outputs].map(|n| buffer(backend, DType::BF16, [1, n]));
            let mut batch = backend.new_queue().unwrap().batch();
            let size = Size {
                rows: 1,
                inputs,
                outputs,
                together: outputs,
            };
            let (x, out) = (all_of(&x), all_of(&out));
            let dtype = DType::BF16;
            // SAFETY: nothing is committed.
            let done = unsafe {
                match arithmetic {
                    StoredWeights | WeightArithmetic::Fused => {
                        let matrices = [(matrix, 1)];
                        let rows = (x, &[0][..]);
                        picked(
                            backend, &mut batch, dtype, arithmetic, &matrices, rows, out, size,
                        )
                    }
                    RoundedWeights => gathered(backend, &mut batch, dtype, matrix, x, out, size),
                }
            };
            (done, batch)
        }

        /// What a batch held before stays, and nothing of a product whose last rows fail.
        #[test]
        fn fused_products_are_whole_or_nothing() {
            let backend = Backend::new().unwrap();
            let matrix = zeros(&backend, [8, 256]);
            let [x, out] = [256, 8].map(|n| buffer(&backend, DType::BF16, [5, n]));
            let mut batch = backend.new_queue().unwrap().batch();
            let size = Size {
                rows: 5,
                inputs: 256,
                outputs: 8,
                together: 8,
            };
            let record = |batch: &mut Batch| {
                let (x, out) = (all_of(&x), all_of(&out));
                // SAFETY: nothing is committed.
                unsafe { fused_rows(&backend, batch, DType::BF16, &matrix, &x, &out, size) }
            };
            record(&mut batch).unwrap();
            assert_eq!(batch.steps.len(), 2);
            let broken = "fused_rows<bfloat16_t, 64, 4, 1, true, false>";
            backend.kernels.break_kernel(broken);
            assert_matches!(record(&mut batch), Err(Error::Backend(_)));
            assert_eq!(batch.steps.len(), 2);
        }

        #[test]
        fn gathers_use_their_own_kernels() {
            // Where `Linear` would use `affine_qmv_quad`.
            for (arithmetic, want) in [
                (StoredWeights, "picked_qmv<bfloat16_t, 64, 4, false>"),
                (
                    WeightArithmetic::Fused,
                    "fused_picked<bfloat16_t, 64, 4, 1, false, false>",
                ),
                (
                    RoundedWeights,
                    "affine_gather_qmm_rhs<bfloat16_t, 64, 4, 16, 32, 32, 1, 2, true>",
                ),
            ] {
                let backend = Backend::new().unwrap();
                let (done, batch) = gather(&zeros(&backend, [8, 128]), &backend, arithmetic);
                done.unwrap();
                assert_eq!(batch.steps.len(), 1);
                assert_eq!(backend.kernels.names(), [want]);
            }
        }

        #[test]
        fn gathers_whose_offsets_do_not_fit_record_nothing() {
            let backend = Backend::new().unwrap();
            let mut matrix = zeros(&backend, [8, 64]);
            matrix.shape = Shape {
                rows: 65_536,
                cols: 65_536,
                ..matrix.shape
            };
            for arithmetic in [StoredWeights, RoundedWeights, WeightArithmetic::Fused] {
                let (done, batch) = gather(&matrix, &backend, arithmetic);
                assert_matches!(done, Err(Error::Unsupported(_)));
                assert!(batch.steps.is_empty());
            }
        }
    }
}
