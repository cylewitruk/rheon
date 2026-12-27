//! Products with matrices in MLX's affine format.
//!
//! The kernels are MLX's. Which one runs depends on the weights that a call names and on the matrix, as MLX picks for a
//! single product, but never on the GPU; nor on the number of rows, except for how a rounded forward product is split. A matrix
//! whose scales and biases are a palette is read in place by fused products, and decoded first for others.

use std::{fmt, sync::Arc};

use rheon_core::{
    Batch as _, DType, Error, HostMatrix as _, RecordPart, Result, TensorDesc, TensorView,
    WeightArithmetic,
};
use rheon_layers::base::{CheckedCell, Operand, Operation, Read, Reading, Usage, checked};
use rheon_quant_mlx::{Affine, AffineLayout, AffineParams, AffineTensors, palette};

use crate::{
    Backend, Batch, Buffer,
    access::Use,
    base::{self, Format, Launch, Matrix, Scalar, Size, Stored, constant},
    dispatch::{Arguments, Found, Grid},
    kernels::{Family, Kernel},
    memory::{Allocation, View},
    routed::Picks,
};

/// A Metal affine product or record cannot be used.
#[derive(Debug, thiserror::Error)]
pub enum AffineError {
    /// Activation and scale types differ.
    #[error("{dtype:?} activations with {scales:?} scales")]
    Types {
        /// Element type.
        dtype: DType,
        /// Scale type.
        scales: DType,
    },
    /// Rounded weights require bf16 operands.
    #[error("rounded weights unless scales and activations are bf16")]
    Rounded,
    /// Picked products need address reads.
    #[error("experts' products on GPUs that read nothing by address")]
    Addresses,
    /// Routed weights cannot be rounded here.
    #[error("rounded weights of picks on the GPU")]
    RoundedRoute,
    /// A successful decode must supply a matrix.
    #[error("decoder returned no matrix")]
    Decode,
    /// Scale types or palette layouts disagree.
    #[error("matrices decoded together are paletted, with scales of one type")]
    Palettes,
    /// The palette has too many groups.
    #[error("palettes of matrices past 2^32 groups on Metal")]
    Groups,
    /// The tensor dimensions disagree with the matrix.
    #[error("the tensors of a [{rows}, {cols}] matrix, as {claimed:?}")]
    Shape {
        /// Number of rows.
        rows: usize,
        /// Number of columns.
        cols: usize,
        /// Declared matrix shape.
        claimed: [usize; 2],
    },
    /// The tensors do not fit the paletted layout.
    #[error("the tensors of a paletted matrix, as [{rows}, {cols}]")]
    Paletted {
        /// Number of rows.
        rows: usize,
        /// Number of columns.
        cols: usize,
    },
    /// Record parts have the wrong shape.
    #[error("parts have shape {actual:?}, expected {shape:?}")]
    Parts {
        /// Requested shape.
        shape: [usize; 2],
        /// Observed value.
        actual: [usize; 2],
    },
    /// Scale types disagree.
    #[error("scales of {held:?} as {dtype:?}")]
    Scales {
        /// Stored scalar type.
        held: DType,
        /// Element type.
        dtype: DType,
    },
    /// The index width disagrees with the palette.
    #[error("indices of {width} bits for palette {palette:?}")]
    Width {
        /// Declared index width in bits.
        width: u8,
        /// Palette descriptor.
        palette: TensorDesc,
    },
    /// An affine record requires three tensors.
    #[error("quantized matrix has {actual} parts, expected three")]
    Count {
        /// Observed value.
        actual: usize,
    },
    /// The product cannot decode paletted scales in place.
    #[error("paletted scales and biases read in place by other than fused products")]
    InPlace,
    /// The route does not support these weights.
    #[error("these weights of these experts by a route on the GPU")]
    Route,
    /// Routed tables must agree on expert count and scale type.
    #[error("routed matrices decoded together are of as many experts, with scales of one type")]
    Routed,
    /// The routed palette still needs decoding.
    #[error("paletted routed matrices, not decoded")]
    Undecoded,
}

/// A quantized matrix on the device.
#[derive(Clone, Debug)]
pub struct Quantized {
    weight: View,
    groups: Groups,
    shape: Shape,
    /// How products read it in the usage it was first used in, as decided then.
    checked: CheckedCell,
}

/// Where a quantized matrix's scales and biases are.
#[derive(Clone, Debug)]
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
    /// Whether the scales and biases are a palette.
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
const PLACE: usize = 24;

/// The same of those whose scales and biases are.
const PALETTED_PLACE: usize = PLACE_BYTES;

/// Bytes of the largest entry of a table of places.
const PLACE_BYTES: usize = 32;

/// A matrix's entry of a table of places.
struct Place {
    bytes: [u8; PLACE_BYTES],
    len: usize,
}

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

/// Bytes of an entry of a table of matrices to decode.
const DECODING: usize = 48;

/// Threads of a threadgroup of a decoder.
const DECODERS: usize = 256;

/// Groups that a thread of a decoder takes, as `EACH` of `palette.metal`.
const EACH: usize = 8;

/// The same of a table of routed matrices to decode.
const ROUTED_DECODING: usize = 32;

/// The most picks of a route whose decoder compares each pick with those before it, rather than listing the experts picked first.
const SCANNED: usize = 64;

impl Quantized {
    /// Rows (outputs) and columns (inputs).
    pub const fn shape(&self) -> [usize; 2] {
        [self.shape.rows, self.shape.cols]
    }

    /// Whether one launch takes both.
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

    /// Its scales and biases. Fails if they're a palette, which is decoded before.
    fn arrays(&self) -> Result<[&View; 2]> {
        match &self.groups {
            Groups::Arrays { scales, biases } => Ok([scales, biases]),
            Groups::Paletted { .. } => Err(paletted()),
        }
    }
}

impl Operand for Quantized {
    type Layout = AffineLayout;
    type Reader = Backend;

    fn layout(&self) -> AffineLayout {
        let (params, scales) = (self.shape.params, self.shape.scalar.dtype());
        match self.groups {
            Groups::Arrays { .. } => AffineLayout::Quantized { params, scales },
            Groups::Paletted { width, .. } => AffineLayout::Paletted {
                params,
                scales,
                width,
            },
        }
    }

    fn kept(&self) -> &CheckedCell {
        &self.checked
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

    /// Whether MLX has a kernel for rows this short: at widths that are powers of two, whose values it addresses a word at a time.
    fn is_quad(&self) -> bool {
        let bits = self.params.bits();
        bits.is_power_of_two() && (self.cols == 128 || (self.cols == 64 && bits >= 2))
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

    /// Inputs of which MLX takes `qmv_fast`'s multiples: 32 lanes of two packs (one at 2 bits) of `get_pack_factor<bits, 32>` values.
    fn fast_block(&self) -> usize {
        let bits = usize::from(self.params.bits());
        let pack = match bits {
            3 | 5 => 8,
            6 => 4,
            _ => 32 / bits,
        };
        pack * if bits == 2 { 1 } else { 2 } * 32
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
    fn gathered_stored(&self, rows: usize) -> Launch {
        self.picks_stored(rows, "picked_qmv", [])
    }

    /// `x · Wᵀ`, or `x · W` if it's `transposed`, with the stored weights of matrices that take turns. `None` if no kernel does.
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
        check(self.scalar, dtype, arithmetic)
    }

    /// Bytes of an entry of a table of places of such matrices.
    const fn place(&self) -> usize {
        if self.paletted { PALETTED_PLACE } else { PLACE }
    }
}

/// Fails unless a kernel here reads a matrix whose scales are of type `scalar` with the weights that `arithmetic` names and activations
/// of type `dtype`.
fn check(scalar: Scalar, dtype: DType, arithmetic: WeightArithmetic) -> Result<()> {
    if Scalar::new(dtype)? != scalar {
        return Err(Error::capability(AffineError::Types {
            dtype,
            scales: scalar.dtype(),
        }));
    }
    if arithmetic == WeightArithmetic::Rounded && scalar != Scalar::Bf16 {
        return Err(Error::capability(AffineError::Rounded));
    }
    Ok(())
}

/// Fails unless a kernel here reads a matrix whose scales are of type `scalar`, and are a `palette` or not, as it is stored,
/// in `usage`, on a GPU that reads by `addresses` or not. Fused products of rows and picks read palettes; experts' picks that don't
/// round find their matrices by address; embeddings read a row's pairs from a palette.
fn reads(scalar: Scalar, palette: bool, usage: Usage, addresses: bool) -> Result<()> {
    let Usage {
        operation,
        dtype,
        arithmetic,
    } = usage;
    // A backward reads activations only through their f32 gradients. Stored weights
    // keep the scales' own precision even when the original activations differed.
    if operation == Operation::Embedding
        || (operation == Operation::LinearBack && arithmetic != WeightArithmetic::Rounded)
    {
        Scalar::new(dtype)?;
    } else {
        check(scalar, dtype, arithmetic)?;
    }
    let picks = matches!(
        operation,
        Operation::Gathered | Operation::Picked | Operation::Routed
    );
    if picks && arithmetic != WeightArithmetic::Rounded && !addresses {
        return Err(Error::capability(AffineError::Addresses));
    }
    if operation == Operation::Routed && arithmetic == WeightArithmetic::Rounded {
        return Err(Error::capability(AffineError::RoundedRoute));
    }
    let in_place = operation == Operation::Embedding
        || arithmetic == WeightArithmetic::Fused
            && matches!(
                operation,
                Operation::Forward | Operation::Gathered | Operation::Picked | Operation::Routed
            );
    if palette && !in_place {
        return Err(paletted());
    }
    Ok(())
}

/// The type whose bits a scale of type `scalar` is, as the decoders take it.
const fn bits_of(scalar: Scalar) -> &'static str {
    match scalar {
        Scalar::F32 => "uint",
        Scalar::Bf16 => "ushort",
    }
}

/// Each of `matrices` as its usage's product reads it, if any is decoded: as it is, or decoded to its plain layout. Those decoded are all
/// decoded in one launch, into scratch that the batch holds until it completes, with as many rows more as `qmv_quad` reads past them.
/// `None`, recording and allocating nothing, if every one is read as it is. Fails, recording nothing, if one isn't read either way.
pub fn read_all<'a, I>(
    backend: &Backend,
    batch: &mut Batch,
    matrices: I,
) -> Result<Option<Vec<Read<'a, Quantized>>>>
where
    I: IntoIterator<Item = (&'a Quantized, Usage)>,
    I::IntoIter: Clone,
{
    let matrices = matrices.into_iter();
    let mut any = false;
    for (matrix, usage) in matrices.clone() {
        any |= checked(backend, usage, matrix)?.decodes();
    }
    if !any {
        return Ok(None);
    }
    let checked: Vec<_> = matrices
        .map(|(matrix, usage)| checked(backend, usage, matrix))
        .collect::<Result<_>>()?;
    rheon_layers::base::read_all(checked, |paletted| decode(backend, batch, paletted))
}

/// Records `product` with `matrix` as `usage`'s product reads it: as it is, or after a decode as [`read_all`] decodes it, the two
/// together or neither. Allocates nothing of its own for a matrix read as it is.
fn with_read<T>(
    backend: &Backend,
    batch: &mut Batch,
    usage: Usage,
    matrix: &Quantized,
    product: impl FnOnce(&mut Batch, &Quantized) -> Result<T>,
) -> Result<T> {
    let checked = checked(backend, usage, matrix)?;
    if !checked.decodes() {
        return product(batch, matrix);
    }
    batch.atomically(|batch| {
        let read = rheon_layers::base::read(checked, |matrix| {
            let mut decoded = decode(backend, batch, &[matrix])?;
            (decoded.pop()).ok_or_else(|| Error::contract(AffineError::Decode))
        })?;
        product(batch, &read)
    })
}

/// `matrices`, whose scales and biases are a palette, decoded in one launch: each one's weight as it is, and its scales and biases
/// in scratch, each with as many rows more as `qmv_quad` reads past them.
fn decode(backend: &Backend, batch: &mut Batch, matrices: &[&Quantized]) -> Result<Vec<Quantized>> {
    decode_with(backend, batch, matrices, backend.kernels.read_addresses())
}

/// [`decode`], in one launch that finds the matrices by `addresses` in a table, or else in one launch a matrix, its parts bound.
fn decode_with(
    backend: &Backend,
    batch: &mut Batch,
    matrices: &[&Quantized],
    addresses: bool,
) -> Result<Vec<Quantized>> {
    let Some(first) = matrices.first() else {
        return Ok(Vec::new());
    };
    let scalar = first.shape.scalar;
    let size = scalar.dtype().size_bytes();
    let mut table = Vec::with_capacity(matrices.len() * DECODING);
    let mut arguments = Arguments::default();
    // Each one's palette, indices, code, scales and biases, the last two in bytes of the scratch.
    let mut placed = Vec::with_capacity(matrices.len());
    let (mut len, mut most) = (0_usize, 1_usize);
    for matrix in matrices {
        let (
            Groups::Paletted {
                palette,
                indices,
                width,
                offset,
            },
            true,
        ) = (&matrix.groups, matrix.shape.scalar == scalar)
        else {
            return Err(Error::mismatch(AffineError::Palettes));
        };
        let Shape {
            rows, cols, params, ..
        } = matrix.shape;
        let per_row = cols / params.group_size();
        let groups = u32::try_from(rows * per_row).map_err(|_| too_large())?;
        // Each starts on 16 bytes, as the decoders' stores need.
        let bytes = ((rows + matrix.shape.padding()) * per_row * size).next_multiple_of(16);
        // As the decoder's `uint4`: the fourth is unused.
        let code = [u32::from(*width), u32::from(*offset), groups, 0];
        placed.push((palette, indices, code, [len, len + bytes, bytes]));
        let words = [
            palette.address(),
            indices.address(),
            u64::from(code[0]) | u64::from(code[1]) << 32,
            u64::from(groups),
            u64::try_from(len).map_err(|_| too_large())?,
            u64::try_from(len + bytes).map_err(|_| too_large())?,
        ];
        table.extend(words.into_iter().flat_map(u64::to_ne_bytes));
        arguments = arguments.reached(palette.clone()).reached(indices.clone());
        len += 2 * bytes;
        most = most.max(rows * per_row);
    }
    debug_assert_eq!(table.len(), matrices.len() * DECODING);
    let scratch = View::from(Arc::new(Allocation::unset(backend, len)?));
    let part = |at, bytes| scratch.clone().part(DType::U8, at, bytes);
    batch.atomically(|batch| {
        if addresses {
            let arguments =
                (arguments.table(backend, 0, table)?).buffer(1, scratch.clone(), Use::Write);
            let launch = decoders("decode_palettes", scalar, [most, matrices.len(), 1]);
            // SAFETY: each entry's palette and indices are a matrix's, among the arguments, whose indices hold its groups' as it was
            // checked; its scales and biases are within the scratch, which the launch alone writes.
            return unsafe { base::launch(backend, batch, &launch, arguments) };
        }
        for (palette, indices, code, [scales, biases, bytes]) in &placed {
            let arguments = Arguments::default()
                .buffer(0, (*palette).clone(), Use::Read)
                .buffer(1, (*indices).clone(), Use::Read)
                .buffer(2, part(*scales, *bytes), Use::Write)
                .buffer(3, part(*biases, *bytes), Use::Write)
                .bytes(4, code.iter().flat_map(|word| word.to_ne_bytes()).collect());
            let groups = usize::try_from(code[2]).map_err(|_| too_large())?;
            let launch = decoders("decode_palette", scalar, [groups, 1, 1]);
            // SAFETY: the palette and indices are the matrix's, whose indices hold its groups' as it was checked; its scales and biases
            // are its parts of the scratch, which the launch alone writes.
            unsafe { base::launch(backend, batch, &launch, arguments) }?;
        }
        Ok(())
    })?;
    Ok(matrices
        .iter()
        .zip(placed)
        .map(|(matrix, (_, _, _, [scales, biases, bytes]))| Quantized {
            checked: CheckedCell::new(),
            weight: matrix.weight.clone(),
            groups: Groups::Arrays {
                scales: part(scales, bytes),
                biases: part(biases, bytes),
            },
            shape: Shape {
                paletted: false,
                ..matrix.shape
            },
        })
        .collect())
}

/// A launch of decoder `template` for scales of `scalar` and `[groups, …]`, `groups` the most a matrix has: a thread for each [`EACH`]
/// groups, in threadgroups of [`DECODERS`] or fewer, each of one matrix.
fn decoders(template: &'static str, scalar: Scalar, [groups, y, z]: [usize; 3]) -> Launch {
    let threads = groups.div_ceil(EACH);
    Launch {
        kernel: Kernel::new(Family::Palette, template, &[bits_of(scalar).into()]),
        grid: Grid::Threads([threads, y, z]),
        group: [threads.min(DECODERS), 1, 1],
    }
}

/// More values than a decoder takes.
fn too_large() -> Error {
    Error::capability(AffineError::Groups)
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
        return Err(Error::mismatch(AffineError::Shape {
            rows,
            cols,
            claimed,
        }));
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
        checked: CheckedCell::new(),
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
        return Err(Error::mismatch(AffineError::Paletted { rows, cols }));
    }
    let width = palette::checked(palette.desc(), indices.desc(), offset, groups.numel())?;
    // From the byte the first index starts in.
    let bytes = &indices.bytes()[offset / 8..];
    let indices = TensorView::new(TensorDesc::new(DType::U8, [bytes.len()]), bytes)?;
    Ok(Quantized {
        checked: CheckedCell::new(),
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

/// Quantized matrices in a record have no padding, so only `gathered` products may use them, after decoding paletted ones.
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
                Err(Error::mismatch(AffineError::Parts {
                    shape,
                    actual: held,
                }))
            }
        };
        let declared = |dtype: DType, held: DType| {
            if dtype == held {
                Ok(())
            } else {
                Err(Error::mismatch(AffineError::Scales { held, dtype }))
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
                    return Err(Error::mismatch(AffineError::Width {
                        width: *width,
                        palette: palette.desc.clone(),
                    }));
                }
                let groups = Groups::Paletted {
                    palette: view(palette)?,
                    indices: view(indices)?,
                    width: *width,
                    offset: 0,
                };
                (*params, weight, groups, palette.desc.dtype)
            }
            _ => {
                return Err(Error::mismatch(AffineError::Count {
                    actual: parts.len(),
                }));
            }
        };
        Ok(Matrix::from(Quantized {
            checked: CheckedCell::new(),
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

    /// Fused products of rows and picks, and embeddings, read palettes in place; every other product reads the plain layout they decode to.
    fn reads(&self, backend: &Backend, usage: Usage) -> Result<()> {
        let (scales, paletted) = match self {
            AffineLayout::Dense(layout) => return layout.reads(backend, usage),
            AffineLayout::Quantized { scales, .. } => (*scales, false),
            AffineLayout::Paletted { scales, .. } => (*scales, true),
        };
        let addresses = backend.kernels.read_addresses();
        reads(Scalar::new(scales)?, paletted, usage, addresses)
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

/// Bind the three arrays consumed by the gradient, decoding a palette once when needed.
pub fn gradient(
    b: &Backend,
    batch: &mut Batch,
    usage: Usage,
    matrix: &Quantized,
) -> Result<Arguments> {
    with_read(b, batch, usage, matrix, |_, m| {
        let [s, bias] = m.arrays()?;
        let buffers = [&m.weight, s, bias].map(|v| (v.clone(), Use::Read));
        let p = m.shape.params;
        let kind = u32::from(m.shape.scalar == Scalar::Bf16);
        Ok(Arguments::in_order(buffers, [])
            .constant(5, u32::from(p.bits()).to_ne_bytes())
            .constant(6, (p.group_size() as u64).to_ne_bytes())
            .constant(7, kind.to_ne_bytes())
            .constant(
                11,
                u64::from(usage.arithmetic == WeightArithmetic::Rounded).to_ne_bytes(),
            ))
    })
}

/// Matrices whose scales and biases are a palette, read in place by other than fused products.
fn paletted() -> Error {
    Error::capability(AffineError::InPlace)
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
    let operation = if transposed {
        Operation::Transposed
    } else {
        Operation::Forward
    };
    let usage = Usage::new(operation, dtype, arithmetic);
    with_read(backend, batch, usage, matrix, |batch, matrix| {
        // SAFETY: as for this function; a decoded matrix has the rows that `qmv_quad` reads past it.
        unsafe {
            read_product(
                backend, batch, dtype, arithmetic, transposed, matrix, x, out, size,
            )
        }
    })
}

/// [`product`] with a matrix that its kernel reads as it is.
///
/// # Safety
///
/// As for [`product`].
#[expect(clippy::too_many_arguments, reason = "one call's arguments")]
unsafe fn read_product(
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
    if shape.paletted && arithmetic != WeightArithmetic::Fused {
        return Err(paletted());
    }
    // SAFETY: as for this function.
    unsafe {
        read_picked(
            backend,
            batch,
            dtype,
            arithmetic,
            matrices,
            (x, rows),
            out,
            size,
        )
    }
}

/// [`picked`] with matrices that its kernels read as they are.
///
/// # Safety
///
/// As for [`picked`].
#[expect(clippy::too_many_arguments, reason = "one call's arguments")]
unsafe fn read_picked(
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
    let usage = Usage::new(Operation::Turns, dtype, WeightArithmetic::Stored);
    batch.atomically(|batch| {
        let all = matrices.iter().map(|matrix| (*matrix, usage));
        let Some(read) = read_all(backend, batch, all)? else {
            // SAFETY: as for this function.
            return unsafe {
                read_turns(backend, batch, (&launch, shape), matrices, [x, out], size)
            };
        };
        let matrices: Vec<_> = read.iter().map(|matrix| &**matrix).collect();
        // SAFETY: as for this function.
        unsafe { read_turns(backend, batch, (&launch, shape), &matrices, [x, out], size) }
    })?;
    Ok(true)
}

/// [`turns`] with matrices that its kernel reads as they are, with `launch`.
///
/// # Safety
///
/// As for [`turns`].
unsafe fn read_turns(
    backend: &Backend,
    batch: &mut Batch,
    (launch, shape): (&Launch, &Shape),
    matrices: &[&Quantized],
    [x, out]: [View; 2],
    size: Size,
) -> Result<()> {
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
    unsafe { base::launch(backend, batch, launch, arguments) }
}

/// Where a matrix of each of a layer's experts is: the addresses of its parts, or zeros. All are [alike](Quantized::is_like).
#[derive(Debug)]
pub struct Places {
    shape: Shape,
    /// For stored, rounded and fused weights, whether routed products read them decoded, as decided when they were made; `None` if
    /// they don't read them.
    decodes: [Option<bool>; 3],
    count: usize,
    table: View,
}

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
        let (shape, layout) = (first.shape, first.layout());
        let decodes = [
            WeightArithmetic::Stored,
            WeightArithmetic::Rounded,
            WeightArithmetic::Fused,
        ]
        .map(|arithmetic| {
            let usage = Usage::new(Operation::Routed, shape.scalar.dtype(), arithmetic);
            let read = rheon_layers::base::reading(backend, usage, &layout).ok();
            read.map(|read| matches!(read, Reading::Decode(_)))
        });
        Ok(Some(Self {
            shape,
            decodes,
            count: matrices.len(),
            table: View::from(Arc::new(table)),
        }))
    }

    /// Outputs and inputs of each.
    pub const fn shape(&self) -> [usize; 2] {
        [self.shape.rows, self.shape.cols]
    }

    /// Whether [`routed`] takes them with `arithmetic`, as they are or decoded.
    pub fn takes(&self, arithmetic: WeightArithmetic) -> bool {
        self.decodes(arithmetic).is_ok()
    }

    /// Whether routed products with `arithmetic` read them decoded, as was decided when they were made. Fails if they don't read them.
    fn decodes(&self, arithmetic: WeightArithmetic) -> Result<bool> {
        let at = match arithmetic {
            WeightArithmetic::Stored => 0,
            WeightArithmetic::Rounded => 1,
            WeightArithmetic::Fused => 2,
        };
        self.decodes[at].ok_or_else(|| Error::capability(AffineError::Route))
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

/// The plain places of a routed matrix whose places are paletted, for the experts that a route's picks name: a table of an entry per
/// expert, whose picked experts' scales and biases are decoded into `scratch`.
#[derive(Clone, Debug)]
pub struct Decoded {
    table: View,
    scratch: View,
}

/// For each of `places`, with its weights, the plain places of the experts that the `total` picks of `picks` name, if routed products
/// read it decoded: each picked expert's matrices decoded once, all in one launch, into scratch of a slot for each pick if they are few,
/// else after a launch that lists the experts picked, a slot for each of those. `found` holds the experts.
///
/// # Safety
///
/// The route must hold `total` picks, and `found` all that `places` says.
pub unsafe fn decode_routed<const N: usize>(
    backend: &Backend,
    batch: &mut Batch,
    places: [(&Places, WeightArithmetic); N],
    found: &Arc<Found>,
    picks: &Picks,
    total: usize,
) -> Result<[Option<Decoded>; N]> {
    let mut needs = [false; N];
    for ((places, arithmetic), needs) in places.iter().zip(&mut needs) {
        *needs = places.decodes(*arithmetic)?;
    }
    if !needs.contains(&true) {
        return Ok([(); N].map(|()| None));
    }
    let paletted: Vec<&Places> = (places.iter().zip(&needs))
        .filter(|(_, needs)| **needs)
        .map(|((places, _), _)| *places)
        .collect();
    let Some(first) = paletted.first() else {
        return Ok([(); N].map(|()| None));
    };
    let (count, scalar) = (first.count, first.shape.scalar);
    if paletted
        .iter()
        .any(|p| (p.count, p.shape.scalar) != (count, scalar))
    {
        return Err(Error::mismatch(AffineError::Routed));
    }
    let size = scalar.dtype().size_bytes();
    // A route of few picks has a slot for each, those of picks of an expert picked before unused; others one for each expert picked.
    let scanned = total <= SCANNED.min(count);
    let slots = total.min(count);
    let words = |count: usize| constant(count).map(i32::to_ne_bytes);
    let mut table = Vec::with_capacity(paletted.len() * ROUTED_DECODING);
    let (mut len, mut most) = (0_usize, 1_usize);
    let mut arguments = Arguments::default();
    for (at, places) in paletted.iter().enumerate() {
        let Shape {
            rows, cols, params, ..
        } = places.shape;
        let groups = rows * (cols / params.group_size());
        let half = (groups * size).next_multiple_of(16);
        let word = |value: usize| u32::try_from(value).map_err(|_| too_large());
        let entries = [
            places.table.address(),
            u64::try_from(at * count * PLACE).map_err(|_| too_large())?,
            u64::try_from(len).map_err(|_| too_large())?,
            u64::from(word(groups)?) | u64::from(word(half)?) << 32,
        ];
        table.extend(entries.into_iter().flat_map(u64::to_ne_bytes));
        arguments = arguments.reached(places.table.clone());
        len += slots * 2 * half;
        most = most.max(groups);
    }
    let scratch = View::from(Arc::new(Allocation::unset(backend, len)?));
    let plain = View::from(Arc::new(Allocation::new(
        backend,
        paletted.len() * count * PLACE,
    )?));
    let arguments = (arguments.table(backend, 0, table)?)
        .buffer(2, scratch.clone(), Use::Write)
        .buffer(3, plain.clone(), Use::Write)
        .constant(4, words(count)?)
        .found(Arc::clone(found));
    if scanned {
        let arguments =
            (arguments.buffer(1, picks.route.clone(), Use::Read)).constant(5, words(picks.top)?);
        let dims = [most, slots, paletted.len()];
        let launch = decoders("decode_route", scalar, dims);
        // SAFETY: as for this function: a pick's expert's matrices are found where the tables say, among the arguments or found, and
        // its slot of scratch and place in the plain tables are within them.
        unsafe { base::launch(backend, batch, &launch, arguments) }?;
    } else {
        // A mark for each expert, how many are listed, and each one listed.
        let listed = View::from(Arc::new(Allocation::new(backend, (count + 1 + slots) * 4)?));
        let list = Arguments::default()
            .buffer(0, picks.route.clone(), Use::Read)
            .buffer(1, listed.clone(), Use::Write)
            .constant(2, words(picks.top)?)
            .constant(3, words(count)?);
        let arguments = arguments.buffer(1, listed, Use::Read);
        let dims = [most, slots, paletted.len()];
        let launch = decoders("decode_routed", scalar, dims);
        let rows = total / picks.top.max(1);
        batch.atomically(|batch| {
            let kernel = Kernel::new(Family::Palette, "list_picked", &["uint".into()]);
            // SAFETY: as for this function: each thread reads a pick of the route, and lists at most one expert of each pick.
            unsafe { base::values(backend, batch, kernel, [picks.top, rows], list) }?;
            // SAFETY: as for this function: a listed expert's matrices are found where the tables say, among the arguments or found,
            // and its slot of scratch and place in the plain tables are within them.
            unsafe { base::launch(backend, batch, &launch, arguments) }
        })?;
    }
    let mut tables = (0..).map(|at: usize| Decoded {
        table: plain
            .clone()
            .part(DType::U8, at * count * PLACE, count * PLACE),
        scratch: scratch.clone(),
    });
    Ok(needs.map(|needs| needs.then(|| tables.next()).flatten()))
}

/// Forward products with the weights of experts that the kernel finds in `places`, stored or fused, one for each pick, the plain places
/// that `decoded` has in place of those it reads decoded. An expert that isn't there gives zeros. The rows of `x` are picks if `own`, and
/// those that pick otherwise.
///
/// # Safety
///
/// `x`, `out` and the route must hold their rows, as many as `size` has picks, and `found` all that `places` says.
#[expect(clippy::too_many_arguments, reason = "one call's arguments")]
pub unsafe fn routed(
    backend: &Backend,
    batch: &mut Batch,
    (places, decoded): (&Places, Option<&Decoded>),
    arithmetic: WeightArithmetic,
    found: &Arc<Found>,
    picks: &Picks,
    own: bool,
    [x, out]: [View; 2],
    size: Size,
) -> Result<()> {
    let (table, shape, scratch) = match (places.decodes(arithmetic)?, decoded) {
        (false, _) => (places.table.clone(), places.shape, None),
        (true, Some(decoded)) => {
            let shape = Shape {
                paletted: false,
                ..places.shape
            };
            (decoded.table.clone(), shape, Some(decoded.scratch.clone()))
        }
        (true, None) => {
            return Err(Error::contract(AffineError::Undecoded));
        }
    };
    // The kernel finds a row's place in 64 bits.
    shape.check_offsets(Size { rows: 1, ..size })?;
    let arguments = Arguments::in_order(
        [(table, Use::Read), (x, Use::Read), (out, Use::Write)],
        [constant(size.inputs)?, constant(size.outputs)?],
    );
    let arguments = scratch.into_iter().fold(arguments, Arguments::reached);
    let arguments = arguments
        .buffer(5, picks.route.clone(), Use::Read)
        .constant(6, constant(picks.top)?.to_ne_bytes())
        .constant(7, constant(places.count)?.to_ne_bytes())
        .found(Arc::clone(found));
    let launch = match arithmetic {
        WeightArithmetic::Stored => shape.routed_stored(size.rows, own),
        WeightArithmetic::Fused => shape.fused("fused_routed", 1, size.rows, [&own]),
        WeightArithmetic::Rounded => {
            return Err(Error::capability(AffineError::RoundedRoute));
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
    // SAFETY: as for this function.
    unsafe { read_gathered(backend, batch, matrix, x, out, size) }
}

/// [`gathered`] with a matrix that its kernel reads as it is.
///
/// # Safety
///
/// As for [`gathered`].
unsafe fn read_gathered(
    backend: &Backend,
    batch: &mut Batch,
    matrix: &Quantized,
    x: View,
    out: View,
    size: Size,
) -> Result<()> {
    let shape = &matrix.shape;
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
    views: [View; 3],
    rows: usize,
) -> Result<()> {
    matrix.shape.check(dtype, arithmetic)?;
    if rows == 0 {
        return Ok(());
    }
    let usage = Usage::new(Operation::Biased, dtype, arithmetic);
    with_read(backend, batch, usage, matrix, |batch, matrix| {
        // SAFETY: as for this function.
        unsafe { read_biased(backend, batch, dtype, arithmetic, matrix, views, rows) }
    })
}

/// [`biased`] with a matrix that its kernel reads as it is.
///
/// # Safety
///
/// As for [`biased`].
unsafe fn read_biased(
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
    let [scales, biases] = matrix.arrays()?;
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
    let usage = Usage::new(Operation::Embedding, dtype, WeightArithmetic::Stored);
    with_read(backend, batch, usage, matrix, |batch, matrix| {
        read_embed(backend, batch, dtype, matrix, tokens, out)
    })
}

/// [`embed`] from a matrix that its kernel reads as it is.
fn read_embed(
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
    let [weight, first, second] = matrix.parts();
    let types = [
        scalar.to_string(),
        Scalar::new(dtype)?.to_string(),
        params.group_size().to_string(),
        params.bits().to_string(),
    ];
    // A plain matrix's kernel by default: without the flag for palettes.
    let kernel = if matrix.shape.paletted {
        let [a, b, c, d] = types;
        Kernel::new(
            Family::Elementwise,
            "embed_affine",
            &[a, b, c, d, "true".into()],
        )
    } else {
        Kernel::new(Family::Elementwise, "embed_affine", &types)
    };
    let arguments = |tokens, out, width| {
        let arguments = Arguments::in_order(
            [
                (weight.clone(), Use::Read),
                (first.clone(), Use::Read),
                (second.clone(), Use::Read),
                (tokens, Use::Read),
                (out, Use::Write),
            ],
            [width],
        );
        match matrix.groups {
            Groups::Paletted { width, offset, .. } => {
                let code = [width, offset].map(u32::from);
                arguments.bytes(6, code.into_iter().flat_map(u32::to_ne_bytes).collect())
            }
            Groups::Arrays { .. } => arguments,
        }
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

    use rheon_core::Completion as _;
    use rheon_core::{
        Backend as _, DType, HostMatrix as _, Queue as _, TensorDesc, TensorView,
        WeightArithmetic::{
            self, Fused as FusedWeights, Rounded as RoundedWeights, Stored as StoredWeights,
        },
        backend::DeviceBuffer as _,
    };

    use rheon_core::RecordLayout;
    use rheon_quant_mlx::{
        LayoutError,
        palette::{Palette, PaletteError},
    };
    use rheon_testing::cause;

    use crate::base::view as all_of;

    use super::{
        AffineLayout, AffineParams, AffineTensors, Allocation, Arc, Backend, Batch, Buffer, Error,
        Grid, Operation, Quantized, RecordPart, Result, Rounded, Scalar, Shape, Size, Stored,
        Usage, Use, View, decode_with, paletted_matrix, parts, product, quantized, reads, turns,
    };

    /// A call of two dense experts and a quantized one: the dense pair is one listed launch and the quantized one another; each writes
    /// its own rows, the bytes of a call per expert.
    #[test]
    fn dense_runs_are_listed_beside_quantized_experts() {
        use rheon_core::DenseMatrix;

        use crate::base::{Matrix, dense as held, gathered};

        let [rows, cols] = [32, 512];
        let bf16 = |count: usize, seed: usize| -> Vec<u8> {
            (0..count)
                .flat_map(|i| {
                    half::bf16::from_f32(
                        f32::from(u8::try_from((i * 31 + seed * 7) % 17).unwrap()) / 16.0 - 0.5,
                    )
                    .to_le_bytes()
                })
                .collect()
        };
        let backend = Backend::new().unwrap();
        if !backend.kernels.read_addresses() {
            return;
        }
        // The call whole, or a call an expert.
        let run = |whole: bool| {
            let backend = &backend;
            let dense = |seed| {
                let bytes = bf16(rows * cols, seed);
                let view =
                    TensorView::new(TensorDesc::new(DType::BF16, [rows, cols]), &bytes).unwrap();
                held(backend, &DenseMatrix::new(view).unwrap().into()).unwrap()
            };
            let (first, second) = (dense(1), dense(2));
            let quantized = Matrix::from(zeros(backend, [rows, cols]));
            let matrices = [(&first, 2), (&second, 1), (&quantized, 3)];
            let x = backend
                .upload(
                    &TensorView::new(TensorDesc::new(DType::BF16, [6, cols]), &bf16(6 * cols, 3))
                        .unwrap(),
                )
                .unwrap();
            let poisoned = vec![0xa5; 6 * rows * 2];
            let out = backend
                .upload(
                    &TensorView::new(TensorDesc::new(DType::BF16, [6, rows]), &poisoned).unwrap(),
                )
                .unwrap();
            let queue = backend.new_queue().unwrap();
            let mut batch = queue.batch();
            let picked: Vec<usize> = (0..6).collect();
            let calls: Vec<&[_]> = if whole {
                vec![&matrices]
            } else {
                matrices.chunks(1).collect()
            };
            let mut at = 0;
            for call in calls {
                let count: usize = call.iter().map(|(_, count)| count).sum();
                let out = all_of(&out).part(DType::BF16, at * rows, count * rows);
                // SAFETY: `x` holds the rows, which follow each other, and `out` a row for each.
                unsafe {
                    gathered(
                        backend,
                        &mut batch,
                        DType::BF16,
                        StoredWeights,
                        call,
                        (&all_of(&x), &picked[at..at + count]),
                        &out,
                        [cols, rows],
                    )
                }
                .unwrap();
                at += count;
            }
            let launches = batch.launches().len();
            queue.commit(batch).wait_host().unwrap();
            (launches, out.to_bytes())
        };
        let (listed, got) = run(true);
        let (apart, want) = run(false);
        assert_eq!((listed, apart), (2, 3));
        assert_eq!(got, want);
    }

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

    /// A matrix of made-up values, its scales and biases a palette if `paletted`.
    fn made(
        backend: &Backend,
        dtype: DType,
        [rows, cols]: [usize; 2],
        params: AffineParams,
        (seed, paletted): (usize, bool),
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
        let (scales, biases) = (
            view(dtype, cols / group, scales.as_slice()),
            view(dtype, cols / group, biases.as_slice()),
        );
        if !paletted {
            return quantized(backend, [&weight, &scales, &biases], params, [rows, cols]).unwrap();
        }
        let palette = Palette::new(&scales, &biases, words.len()).unwrap();
        let table = Palette::palette_desc(dtype, palette.width);
        let table = TensorView::new(table, &palette.palette).unwrap();
        let indices = TensorDesc::new(DType::U8, [palette.indices.len()]);
        let indices = TensorView::new(indices, &palette.indices).unwrap();
        let tensors = [&weight, &table, &indices];
        paletted_matrix(backend, tensors, 0, params, [rows, cols]).unwrap()
    }

    fn encode(dtype: DType, values: impl Iterator<Item = f32>) -> Vec<u8> {
        let bytes = values.map(|v| match dtype {
            DType::F32 => v.to_le_bytes().to_vec(),
            _ => half::bf16::from_f32(v).to_le_bytes().to_vec(),
        });
        bytes.flatten().collect()
    }

    /// Whether a product is transposed, its shape, bits and group size, and whether a kernel takes its rows together.
    const TURNS: [(bool, [usize; 2], u8, usize, bool); 21] = [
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
        // Widths whose values cross bytes, which take turns even at rows of 128.
        (false, [40, 512], 3, 64, true),
        (false, [44, 256], 6, 32, true),
        (false, [24, 128], 5, 64, true),
        (false, [20, 96], 3, 32, true),
        (true, [20, 512], 5, 128, true),
        (true, [33, 64], 6, 32, true),
    ];

    /// Each row as if its matrix were the only one. Where no kernel takes them together, none is recorded.
    #[test]
    fn rows_that_take_turns_equal_products_alone() {
        // With a table that goes with the launch, and one that is a buffer.
        for heads in [5, 171] {
            rows_take_turns(heads);
        }
    }

    fn rows_take_turns(heads: usize) {
        let backend = Backend::new().unwrap();
        for (transposed, shape, bits, group, together) in TURNS {
            for dtype in [DType::F32, DType::BF16] {
                let params = AffineParams::new(bits, group).unwrap();
                let [matrices, paletted] = [false, true].map(|paletted| {
                    let made = |seed| made(&backend, dtype, shape, params, (seed, paletted));
                    (0..heads)
                        .map(|head| made(head * 137 + 11))
                        .collect::<Vec<_>>()
                });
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
                let [all, decoded, alone] =
                    [(); 3].map(|()| backend.alloc(&desc(outputs)).unwrap());
                let queue = backend.new_queue().unwrap();
                let mut batch = queue.batch();
                // The paletted matrices are decoded first, in one launch.
                for (matrices, out, launches) in [(&matrices, &all, 1), (&paletted, &decoded, 2)] {
                    let of: Vec<_> = matrices.iter().collect();
                    let views = [all_of(&x), all_of(out)];
                    let before = batch.launches().len();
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
                    let launched = batch.launches().len() - before;
                    assert_eq!(launched, if together { launches } else { 0 }, "{shape:?}");
                }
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
                    let (all, decoded, alone) =
                        (all.to_bytes(), decoded.to_bytes(), alone.to_bytes());
                    assert!(all == alone, "{transposed} {shape:?} {bits} {dtype:?}");
                    assert!(
                        decoded == alone,
                        "paletted, {transposed} {shape:?} {bits} {dtype:?}"
                    );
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
        // Descriptor validation belongs to the quantization format.
        let malformed = |parts: &[RecordPart]| {
            let Err(error) = matrix(layout(width), parts) else {
                panic!("accepted invalid palette parts")
            };
            assert_matches!(&error, Error::Mismatch(_));
            error
        };
        let rank = malformed(&changed(1, &[entries, 2, 1], entries * 4));
        assert_matches!(cause::<LayoutError>(&rank), LayoutError::Palette { .. });

        let count = malformed(&changed(1, &[entries - 1, 2], entries * 4 - 4));
        assert_matches!(cause::<PaletteError>(&count), PaletteError::Entries { entries: n } if *n == entries - 1);

        let short = malformed(&changed(2, &[indices - 3], indices - 3));
        assert_matches!(cause::<LayoutError>(&short), LayoutError::Indices { .. });

        // The backend checks that valid parts match the declared layout.
        for (what, layout, parts) in [
            (
                "a width that isn't the palette's",
                layout(width + 1),
                parts.clone(),
            ),
            ("scales of another type", f32s, parts.clone()),
        ] {
            let got = matrix(layout, &parts);
            assert_matches!(got, Err(Error::Mismatch(_)), "{what}");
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
        assert_matches!(got, Err(Error::Mismatch(_)));
    }

    /// Experts' picks find their matrices by address unless their weights are rounded; palettes are read in place by fused products of
    /// rows and picks alone; scales, activations and weights as dispatch takes them.
    #[test]
    fn matrices_are_read_as_stored_where_a_kernel_reads_them() {
        let operations = [
            Operation::Forward,
            Operation::Transposed,
            Operation::Biased,
            Operation::Gathered,
            Operation::Picked,
            Operation::Routed,
            Operation::Turns,
            Operation::Embedding,
        ];
        for palette in [false, true] {
            for addresses in [false, true] {
                for operation in operations {
                    for arithmetic in [StoredWeights, FusedWeights, RoundedWeights] {
                        let usage = Usage::new(operation, DType::BF16, arithmetic);
                        let got = reads(Scalar::Bf16, palette, usage, addresses);
                        let picks = matches!(
                            operation,
                            Operation::Gathered | Operation::Picked | Operation::Routed
                        );
                        let in_place = operation == Operation::Embedding
                            || arithmetic == FusedWeights
                                && (picks || operation == Operation::Forward);
                        let want = (!picks || addresses || arithmetic == RoundedWeights)
                            && !(operation == Operation::Routed && arithmetic == RoundedWeights)
                            && (!palette || in_place);
                        let name = format!("{palette}, {addresses}, {operation:?}, {arithmetic:?}");
                        assert_eq!(got.is_ok(), want, "{name}");
                        if !want {
                            assert_matches!(got, Err(Error::Capability(_)), "{name}");
                        }
                    }
                }
            }
            let usage = |dtype, arithmetic| Usage::new(Operation::Picked, dtype, arithmetic);
            let got = reads(Scalar::F32, palette, usage(DType::BF16, FusedWeights), true);
            assert_matches!(got, Err(Error::Capability(_)));
            let got = reads(
                Scalar::F32,
                palette,
                usage(DType::F32, RoundedWeights),
                true,
            );
            assert_matches!(got, Err(Error::Capability(_)));
            // Embeddings take activations of any type Metal has, and read palettes.
            let embedding = Usage::new(Operation::Embedding, DType::F32, StoredWeights);
            reads(Scalar::Bf16, palette, embedding, true).unwrap();
        }
    }

    /// Host tensors of a matrix of `[rows, 256]` at 4 bits in groups of 64, its scales of `dtype` a palette of `width` bits of made-up
    /// entries, its groups' indices all over it: its weight, palette and indices.
    fn paletted_tensors(
        rows: usize,
        dtype: DType,
        width: u8,
        seed: usize,
    ) -> [(TensorDesc, Vec<u8>); 3] {
        let (groups, entries) = (rows * 4, 1_usize << width);
        let made = |len: usize, by: usize| -> Vec<u8> {
            let byte = |i: usize| u8::try_from((i * by + seed * 7) % 251).unwrap();
            (0..len).map(byte).collect()
        };
        let weight = made(rows * 128, 31);
        let palette = made(entries * 2 * dtype.size_bytes(), 131);
        let picks = (0..groups).map(|g| (g.wrapping_mul(0x9E37_79B9) ^ seed) % entries);
        let mut indices = rheon_quant_mlx::palette::pack(picks, groups, width).unwrap();
        let len = rheon_quant_mlx::palette::indices_len(groups, width, weight.len(), palette.len());
        indices.resize(len.unwrap(), 0);
        [
            (TensorDesc::new(DType::U32, [rows, 32]), weight),
            (Palette::palette_desc(dtype, width), palette),
            (TensorDesc::new(DType::U8, [indices.len()]), indices),
        ]
    }

    /// Matrices of many widths, and rows of one that start mid-byte, decoded in one launch or in one each: their scales and biases are the
    /// host's decoding, their weights the same views. The scratch lives until the batch has completed.
    #[test]
    fn decoded_matrices_are_the_hosts_decoding() {
        let backend = Backend::new().unwrap();
        let params = AffineParams::new(4, 64).unwrap();
        for (dtype, widths) in [
            (DType::BF16, &[0, 3, 12, 13, 14, 15, 16][..]),
            (DType::F32, &[0, 11, 12, 13, 14, 15][..]),
        ] {
            let all: Vec<_> = (widths.iter().enumerate())
                .map(|(seed, &width)| paletted_tensors(600 + seed, dtype, width, seed))
                .collect();
            let mut hosts = Vec::new();
            let mut matrices = Vec::new();
            for (at, tensors) in all.iter().enumerate() {
                let [weight, palette, indices] = tensors
                    .each_ref()
                    .map(|(desc, bytes)| TensorView::new(desc.clone(), bytes).unwrap());
                let rows = weight.desc().shape[0];
                let whole = AffineTensors::Paletted {
                    shape: [rows, 256],
                    weight,
                    palette,
                    indices,
                    offset: 0,
                    params,
                };
                // Rows 3 to 7 of the second, whose indices start mid-byte.
                let slices = [Some(0..rows), (at == 1).then_some(3..8)];
                for range in slices.into_iter().flatten() {
                    let tensors = whole.rows(range).unwrap();
                    let AffineTensors::Paletted {
                        ref weight,
                        ref palette,
                        ref indices,
                        offset,
                        ..
                    } = tensors
                    else {
                        unreachable!()
                    };
                    let shape = tensors.shape();
                    let parts = [weight, palette, indices];
                    matrices.push(paletted_matrix(&backend, parts, offset, params, shape).unwrap());
                    let decoded = tensors.decoded().unwrap().unwrap();
                    hosts.push(decoded.groups().unwrap().map(|view| view.bytes().to_vec()));
                }
            }
            // In one launch, and in one a matrix, as GPUs that read nothing by address decode them.
            // On a GPU that reads nothing by address, only the latter.
            let addresses = [true, false].into_iter();
            for addresses in addresses.filter(|&by| !by || backend.kernels.read_addresses()) {
                let queue = backend.new_queue().unwrap();
                let mut batch = queue.batch();
                let of: Vec<_> = matrices.iter().collect();
                let decoded = decode_with(&backend, &mut batch, &of, addresses).unwrap();
                let launches = if addresses { 1 } else { matrices.len() };
                assert_eq!(batch.launches().len(), launches);
                let scratch = Arc::downgrade(decoded[0].arrays().unwrap()[0].allocation());
                let read = |view: &View| {
                    let bytes = view.allocation().read();
                    let start = view.bytes().start - view.allocation().start();
                    bytes[start..][..view.bytes().len()].to_vec()
                };
                let (got, weights): (Vec<_>, Vec<_>) = decoded
                    .iter()
                    .map(|m| (m.arrays().unwrap().map(View::clone), m.weight.address()))
                    .unzip();
                drop(decoded);
                queue.commit(batch).wait_host().unwrap();
                for (at, ((got, host), matrix)) in got.iter().zip(&hosts).zip(&matrices).enumerate()
                {
                    let name = format!("{dtype:?}, {addresses}, {at}");
                    let [scales, biases] = got.each_ref().map(&read);
                    assert!(scales[..host[0].len()] == host[0][..], "{name}");
                    assert!(biases[..host[1].len()] == host[1][..], "{name}");
                    assert_eq!(weights[at], matrix.weight.address());
                }
                drop(got);
                assert!(scratch.upgrade().is_none());
            }
        }
    }

    /// A decode, or a product after it, that fails to record leaves nothing of either recorded.
    #[test]
    fn a_product_that_fails_after_its_decode_records_nothing() {
        let params = AffineParams::new(4, 64).unwrap();
        let tensors = paletted_tensors(24, DType::BF16, 9, 1);
        let [weight, palette, indices] = tensors
            .each_ref()
            .map(|(desc, bytes)| TensorView::new(desc.clone(), bytes).unwrap());
        for decoder in [false, true] {
            let backend = Backend::new().unwrap();
            // The product, or the decoder this device runs.
            let broken = match (decoder, backend.kernels.read_addresses()) {
                (false, _) => "affine_qmv",
                (true, true) => "decode_palettes",
                (true, false) => "decode_palette",
            };
            let matrix = paletted_matrix(
                &backend,
                [&weight, &palette, &indices],
                0,
                params,
                [24, 256],
            )
            .unwrap();
            let plain = zeros(&backend, [24, 256]);
            let (done, batch, _, out) = record(&backend, &plain, true, StoredWeights, 2);
            done.unwrap();
            let mut batch = batch;
            backend.kernels.break_kernel(broken);
            let [x, out2] = [256, 24].map(|n| {
                backend
                    .alloc(&TensorDesc::new(DType::BF16, [2, n]))
                    .unwrap()
            });
            let size = Size {
                rows: 2,
                inputs: 256,
                outputs: 24,
                together: 24,
            };
            // SAFETY: nothing is committed.
            let got = unsafe {
                product(
                    &backend,
                    &mut batch,
                    DType::BF16,
                    StoredWeights,
                    false,
                    &matrix,
                    all_of(&x),
                    all_of(&out2),
                    size,
                )
            };
            assert_matches!(got, Err(Error::Operation(_)), "{broken}");
            assert_eq!(batch.launches().len(), 1, "{broken}");
            assert!(!out2.in_use());
            drop(out);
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
                assert_matches!(done, Err(Error::Capability(_)));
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
            // Widths whose values cross bytes: never `qmv_quad`, and `qmv_fast` by MLX's packs.
            ([8, 128], 3, "affine_qmv<false, false>"),
            ([8, 64], 6, "affine_qmv<false, false>"),
            ([8, 512], 3, "affine_qmv_fast<false, false>"),
            ([9, 512], 5, "affine_qmv_fast<false, true>"),
            ([8, 256], 5, "affine_qmv<false, false>"),
            ([8, 256], 6, "affine_qmv_fast<false, false>"),
            ([8, 384], 6, "affine_qmv<false, false>"),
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
        assert_eq!(shape([8, 128], 3).padding(), 0);
        assert_eq!(shape([8, 64], 6).padding(), 0);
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
                Err(Error::Capability(_)),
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
                ([16, 256], 6, "picked_qmv<bfloat16_t, 32, 6, true>"),
                ([9, 256], 6, "picked_qmv<bfloat16_t, 32, 6, false>"),
                ([8, 512], 5, "picked_qmv<bfloat16_t, 32, 5, true>"),
                ([8, 256], 3, "picked_qmv<bfloat16_t, 32, 3, false>"),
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
            assert_matches!(record(&mut batch), Err(Error::Operation(_)));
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
                assert_matches!(done, Err(Error::Capability(_)));
                assert!(batch.steps.is_empty());
            }
        }
    }
}
