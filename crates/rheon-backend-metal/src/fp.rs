//! Matrices of small floats with block scales (`rheon-quant-fp`'s), and their products.

use std::sync::Arc;

use rheon_core::{
    BlockEncoding, DType, DenseMatrix, DenseTensors, Error, HostMatrix as _, Layout as _,
    Minifloat, RecordPart, Result, TensorDesc, TensorView, WeightArithmetic,
    backend::{Backend as _, Batch as _},
};
use rheon_layers::base::{Operation, Usage};
use rheon_quant_fp::{BlockFloat, BlockLayout, BlockTensors, Scaling};

use crate::{
    Backend, Batch, Buffer,
    access::Use,
    base::{self, Format, Launch, Matrix, Scalar, Size, Stored, constant},
    blocks,
    dispatch::{Arguments, Grid},
    kernels::{Family, Kernel},
    memory::{Allocation, View},
};

/// The Metal block product does not support these operands.
#[derive(Debug, thiserror::Error)]
pub enum BlockProductError {
    /// The matrix has no block encoding.
    #[error("a dense matrix as one of small floats")]
    Dense,
    /// The input must be rounded.
    #[error("products of small floats that don't round their input, on Metal")]
    Rounding,
    /// The input must round to E4M3.
    #[error("products whose inputs round to other than E4M3, on Metal")]
    Element,
    /// Block products operate on runs of 32.
    #[error("small floats in blocks of other than 32 values, on Metal")]
    Run,
    /// A matrix has an empty axis.
    #[error("an empty [{rows}, {cols}] matrix")]
    Empty {
        /// Number of rows.
        rows: usize,
        /// Number of columns.
        cols: usize,
    },
    /// The kernel cannot transpose block weights.
    #[error("transposed products of small floats, on Metal")]
    Transposed,
    /// The weights cannot be rounded.
    #[error("rounded weights of small floats, on Metal")]
    Rounded,
    /// An operand exceeds a kernel word.
    #[error("size {value} exceeds 32 bits")]
    Word {
        /// Supplied value.
        value: usize,
    },
    /// All matrices must have block encoding.
    #[error("a matrix of small floats among others")]
    Mixed,
    /// A row index exceeds 64 bits.
    #[error("a row past 2^64")]
    Row {
        /// Row index.
        row: usize,
    },
    /// The address exceeds a signed word.
    #[error("product has {places} values, exceeding a signed word")]
    Count {
        /// Largest referenced element index.
        places: usize,
    },
    /// Records cannot supply shared scales.
    #[error("FP8 matrices whose rows share scales, from a record, on Metal")]
    Shared,
    /// Record parts disagree with the block layout.
    #[error("parts do not fit [{rows}, {cols}] of {layout:?}")]
    Parts {
        /// Number of rows.
        rows: usize,
        /// Number of columns.
        cols: usize,
        /// Matrix storage layout.
        layout: BlockLayout,
    },
    /// The operation has no block kernel.
    #[error("this product of small floats, on Metal")]
    Product,
}

/// Values that share a scale, of a row of weights and of the input: a run the kernels add.
const RUN: usize = 32;

/// Outputs a SIMD group computes.
const OUTPUTS: usize = 8;

/// Rows and outputs of a tile.
const TILE: usize = 32;

/// SIMD groups of a threadgroup.
const GROUPS: usize = 8;

/// Rows a SIMD group computes at most.
const ROWS: usize = 8;

/// A matrix of small floats, a scale per run of a row, and how a product rounds its input.
#[derive(Debug)]
pub struct Blocks {
    /// The elements' codes, row-major: a byte each for E4M3, two to a byte for E2M1.
    codes: View,
    /// Each row's runs' scales' codes, E8M0, `[rows, cols / 32]`.
    scales: View,
    shape: [usize; 2],
    weights: Minifloat,
    inputs: BlockEncoding,
}

impl Blocks {
    /// Rows (outputs) and columns (inputs).
    pub const fn shape(&self) -> [usize; 2] {
        self.shape
    }

    /// Whether `other` is of the same shape, weights and input encoding, as one listed launch takes them.
    pub fn is_like(&self, other: &Self) -> bool {
        self.shape == other.shape && self.weights == other.weights && self.inputs == other.inputs
    }
}

/// How a product with a matrix of small floats computes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Form {
    /// The input packed by a pass of its own, then every row's terms added in one order, so that a row's bytes don't depend on the rows
    /// beside it: up to 8 rows by lanes of a SIMD group, more by tiles of the SIMD groups' matrices.
    Packed,
    /// Rounded by a pass of its own, then MLX's product, which adds otherwise than the format: a diagnostic, never chosen.
    Mlx,
}

/// Records `out = T(x · matrixᵀ)` in `form`, `matrix` one of small floats; [`Linear`](rheon_layers::base::Linear)'s products take
/// the form that is measured best.
pub fn product_in(
    backend: &Backend,
    batch: &mut Batch,
    form: Form,
    dtype: DType,
    matrix: &Matrix,
    x: &Buffer,
    out: &mut Buffer,
) -> Result<()> {
    let Some(blocks) = matrix.blocks() else {
        return Err(Error::capability(BlockProductError::Dense));
    };
    let [rows, cols] = blocks.shape;
    let size = Size::new(dtype, [cols, rows], x, out)?;
    let views = [base::view(x), base::view(out)];
    // SAFETY: `size` is what both buffers hold.
    unsafe {
        product(
            backend,
            batch,
            dtype,
            WeightArithmetic::Stored,
            false,
            blocks,
            views,
            size,
            form,
        )
    }
}

/// How `layout`'s values share their scales, and how their products round their input; `None` if they're dense. Fails unless the
/// kernels read them.
fn quantized(layout: BlockLayout) -> Result<Option<(Scaling, BlockEncoding)>> {
    let Some(scaling) = layout.scaling() else {
        return Ok(None);
    };
    let Some(inputs) = layout.inputs() else {
        return Err(Error::capability(BlockProductError::Rounding));
    };
    // The kernels read an input's codes a byte each.
    if inputs.element() != Minifloat::E4M3 {
        return Err(Error::capability(BlockProductError::Element));
    }
    if scaling.block != RUN || inputs.block() != RUN {
        return Err(Error::capability(BlockProductError::Run));
    }
    Ok(Some((scaling, inputs)))
}

/// The matrix of `tensors`: quantized ones with their scales a row each, others as dense ones.
pub fn matrix(backend: &Backend, tensors: &BlockTensors<'_>) -> Result<Matrix> {
    let [rows, cols] = tensors.shape();
    let Some((scaling, inputs)) = quantized(tensors.layout())? else {
        let dense = DenseTensors::from(DenseMatrix::new(tensors.parts()[0].clone())?);
        return base::dense(backend, &dense);
    };
    if rows == 0 || cols == 0 {
        return Err(Error::mismatch(BlockProductError::Empty { rows, cols }));
    }
    let stored = tensors.parts()[1].bytes();
    let scales: Vec<u8> = scaling.row_scales(stored, rows, cols).collect();
    let codes = tensors.parts()[0].bytes();
    let upload = |bytes: &[u8]| {
        let buffer = backend.upload(&TensorView::new(
            TensorDesc::new(DType::U8, [bytes.len()]),
            bytes,
        )?)?;
        Ok::<_, Error>(base::view(&buffer))
    };
    Ok(Matrix::from(Blocks {
        codes: upload(codes)?,
        scales: upload(&scales)?,
        shape: [rows, cols],
        weights: scaling.element,
        inputs,
    }))
}

/// Records `out = T(x · matrixᵀ)` for `size`'s rows, in `form`.
///
/// # Safety
///
/// `x` and `out` must hold the rows of `size`.
#[expect(clippy::too_many_arguments, reason = "the operands of a product")]
pub unsafe fn product(
    backend: &Backend,
    batch: &mut Batch,
    dtype: DType,
    arithmetic: WeightArithmetic,
    transposed: bool,
    matrix: &Blocks,
    [x, out]: [View; 2],
    size: Size,
    form: Form,
) -> Result<()> {
    if transposed {
        return Err(Error::capability(BlockProductError::Transposed));
    }
    if arithmetic == WeightArithmetic::Rounded {
        return Err(Error::capability(BlockProductError::Rounded));
    }
    if size.rows == 0 {
        return Ok(());
    }
    let [outputs, inputs] = matrix.shape;
    let runs = inputs / RUN;
    if form == Form::Mlx {
        // SAFETY: as for this function.
        return unsafe { mlx(backend, batch, dtype, matrix, [x, out], size) };
    }
    // SAFETY: as for this function.
    let (codes, scales) = unsafe { packed(backend, batch, dtype, matrix, &x, size.rows) }?;
    let launch = launch_of(base::tiles(backend)?, dtype, [outputs, size.rows])?;
    let weights = match matrix.weights {
        Minifloat::E2M1 => 1_u32,
        _ => 0,
    };
    let word = |n: usize| {
        u32::try_from(n).map_err(|_| Error::capability(BlockProductError::Word { value: n }))
    };
    let product: Vec<u8> = [word(size.rows)?, word(inputs)?, word(outputs)?, weights, 1]
        .iter()
        .flat_map(|w| w.to_ne_bytes())
        .collect();
    constant(runs)?;
    let arguments = Arguments::default()
        .buffer(1, codes, Use::Read)
        .buffer(2, scales, Use::Read)
        .buffer(3, matrix.codes.clone(), Use::Read)
        .buffer(4, matrix.scales.clone(), Use::Read)
        .buffer(5, out.clone(), Use::Write)
        .bytes(6, blocks::blocks(&matrix.inputs)?)
        .bytes(7, product);
    // SAFETY: as for this function; the matrix holds its codes and scales.
    unsafe { base::launch(backend, batch, &launch, arguments) }
}

/// Bytes of an entry of a listed product's table, as `fp.metal`'s `Listed` is laid out.
const LISTED: usize = 40;

/// A matrix of a listed product: where its rows start in the input and in its output, which output it writes, and how many rows it
/// takes.
struct Entry<'a> {
    matrix: &'a Blocks,
    x_row: usize,
    out_row: usize,
    out: u32,
    rows: usize,
}

/// Forward products with matrices of small floats of one shape and encoding, each taking the next of `rows` (which follow each other in
/// `x`), as many as its count: each of `products` (one or two) writes its own `out`, a row of `outputs` values a row its matrices take,
/// in order, each row with the bytes it has alone. Records nothing, and returns `false`, unless the device reads by address and every
/// matrix is of small floats, alike and of the product's shape.
///
/// # Safety
///
/// `x` must hold the rows that are named, and each `out` a row for each of its product's rows.
pub unsafe fn listed(
    backend: &Backend,
    batch: &mut Batch,
    dtype: DType,
    products: &[(&[(&Matrix, usize)], &View)],
    (x, rows): (&View, &[usize]),
    ends: [usize; 2],
) -> Result<bool> {
    let all = products.iter().flat_map(|(matrices, _)| matrices.iter());
    let Some(matrices) = alike(backend, all.map(|(matrix, _)| *matrix), ends) else {
        return Ok(false);
    };
    if products.len() > 2 {
        return Ok(false);
    }
    let (Some(&first), Some(&last)) = (rows.iter().min(), rows.iter().max()) else {
        return Ok(true);
    };
    // The rows from the first named to the last are packed.
    let mut matrices = matrices.into_iter();
    let mut entries = Vec::new();
    for ((list, _), out) in products.iter().zip(0..) {
        let mut at = 0;
        for (&(_, count), matrix) in list.iter().zip(matrices.by_ref()) {
            if count > 0 {
                entries.push(Entry {
                    matrix,
                    x_row: rows[at] - first,
                    out_row: at,
                    out,
                    rows: count,
                });
            }
            at += count;
        }
    }
    let outs: Vec<&View> = products.iter().map(|(_, out)| *out).collect();
    let x = x.clone().skip(dtype, first * ends[0]);
    // SAFETY: as for this function: `x` holds the rows from the first named to the last, and each entry's rows are within its output.
    unsafe {
        launch_listed(
            backend,
            batch,
            dtype,
            &entries,
            (&x, last + 1 - first),
            &outs,
            ends,
            1,
        )
    }?;
    Ok(true)
}

/// Forward products with experts' matrices of small floats, each taking the next of `rows` (which follow each other in `x`), as many as
/// its count, into `out`: listed in one launch where [`listed`] can, else a launch a matrix.
///
/// # Safety
///
/// `x` must hold the rows that are named, and `out` a row for each, of `size`'s outputs.
#[expect(clippy::too_many_arguments, reason = "one call's arguments")]
pub unsafe fn gathered(
    backend: &Backend,
    batch: &mut Batch,
    dtype: DType,
    arithmetic: WeightArithmetic,
    matrices: &[(&Matrix, usize)],
    (x, rows): (&View, &[usize]),
    out: &View,
    size: Size,
) -> Result<()> {
    if arithmetic == WeightArithmetic::Rounded {
        return Err(Error::capability(BlockProductError::Rounded));
    }
    let ends = [size.inputs, size.outputs];
    // SAFETY: as for this function.
    if unsafe { listed(backend, batch, dtype, &[(matrices, out)], (x, rows), ends) }? {
        return Ok(());
    }
    let mut own = 0;
    for &(matrix, count) in matrices.iter().filter(|(_, count)| *count > 0) {
        let Some(blocks) = matrix.blocks() else {
            return Err(Error::capability(BlockProductError::Mixed));
        };
        let x = x.clone().skip(dtype, rows[own] * size.inputs);
        let out = out
            .clone()
            .part(dtype, own * size.outputs, count * size.outputs);
        let size = Size {
            rows: count,
            ..size
        };
        // SAFETY: as for this function: the matrix's rows follow each other in `x`, and its outputs in `out`.
        unsafe {
            product(
                backend,
                batch,
                dtype,
                arithmetic,
                false,
                blocks,
                [x, out],
                size,
                Form::Packed,
            )
        }?;
        own += count;
    }
    Ok(())
}

/// Products of rows of `size` that take turns with `matrices`, `[rows, groups, inputs]` both in `x` and in `out`, the rows of a
/// group each with the bytes they have alone. Records nothing, and returns `false`, unless the device reads by address and every matrix
/// is of small floats, alike and of the product's shape.
///
/// # Safety
///
/// `x` and `out` must hold the rows of `size`.
pub unsafe fn turns(
    backend: &Backend,
    batch: &mut Batch,
    dtype: DType,
    matrices: &[Matrix],
    [x, out]: &[View; 2],
    size: Size,
) -> Result<bool> {
    let ends = [size.inputs, size.outputs];
    let Some(matrices) = alike(backend, matrices.iter(), ends) else {
        return Ok(false);
    };
    let groups = matrices.len();
    if groups == 0 || !size.rows.is_multiple_of(groups) {
        return Ok(false);
    }
    let entries: Vec<Entry> = (matrices.into_iter().enumerate())
        .map(|(group, matrix)| Entry {
            matrix,
            x_row: group,
            out_row: group,
            out: 0,
            rows: size.rows / groups,
        })
        .collect();
    // SAFETY: as for this function: each group's rows are within `x` and `out`, `groups` rows apart.
    unsafe {
        launch_listed(
            backend,
            batch,
            dtype,
            &entries,
            (x, size.rows),
            &[out],
            ends,
            groups,
        )
    }?;
    Ok(true)
}

/// The matrices, if the device reads by address and all are of small floats of `[inputs, outputs]` ends, with the same weights and
/// input encoding.
fn alike<'a>(
    backend: &Backend,
    matrices: impl Iterator<Item = &'a Matrix>,
    [inputs, outputs]: [usize; 2],
) -> Option<Vec<&'a Blocks>> {
    if !backend.kernels.read_addresses() {
        return None;
    }
    let all: Vec<&Blocks> = matrices.map(Matrix::blocks).collect::<Option<_>>()?;
    let first = all.first()?;
    let alike = |m: &&Blocks| m.shape == [outputs, inputs] && first.is_like(m);
    all.iter().all(alike).then_some(all)
}

/// Records the products of `entries`, the input of `x_rows` rows packed once: a launch lists the matrices that take at most a tile of
/// rows of the vector form, another those that take more. A matrix's rows are `stride` rows apart in the input and in its output.
///
/// # Safety
///
/// `x` must hold `x_rows` rows, and each entry's rows must be within them and within its output, of `outs`.
#[expect(clippy::too_many_arguments, reason = "one call's arguments")]
unsafe fn launch_listed(
    backend: &Backend,
    batch: &mut Batch,
    dtype: DType,
    entries: &[Entry<'_>],
    (x, x_rows): (&View, usize),
    outs: &[&View],
    [inputs, outputs]: [usize; 2],
    stride: usize,
) -> Result<()> {
    let Some(first) = entries.first().map(|entry| entry.matrix) else {
        return Ok(());
    };
    let tiles = base::tiles(backend)?;
    let word = |n: usize| {
        u32::try_from(n).map_err(|_| Error::mismatch(BlockProductError::Word { value: n }))
    };
    // Of the matrices that take at most a tile of the vector form's rows, and of the others; and the most rows one of each takes.
    let (mut tables, mut most) = ([Vec::new(), Vec::new()], [0, 0]);
    let mut reached = Vec::new();
    for entry in entries {
        let (codes, scales) = (entry.matrix.codes.clone(), entry.matrix.scales.clone());
        let which = usize::from(tiles && entry.rows > ROWS);
        most[which] = entry.rows.max(most[which]);
        let table = &mut tables[which];
        table.extend(codes.address().to_ne_bytes());
        table.extend(scales.address().to_ne_bytes());
        for row in [entry.x_row, entry.out_row] {
            let row =
                u64::try_from(row).map_err(|_| Error::mismatch(BlockProductError::Row { row }))?;
            table.extend(row.to_ne_bytes());
        }
        table.extend(
            [entry.out, word(entry.rows)?]
                .into_iter()
                .flat_map(u32::to_ne_bytes),
        );
        reached.extend([codes, scales]);
    }
    // SAFETY: as for this function.
    let (codes, scales) = unsafe { packed(backend, batch, dtype, first, x, x_rows) }?;
    let weights = u32::from(first.weights == Minifloat::E2M1);
    let product: Vec<u8> = [0, word(inputs)?, word(outputs)?, weights, word(stride)?]
        .iter()
        .flat_map(|w| w.to_ne_bytes())
        .collect();
    let scalar = Scalar::new(dtype)?.to_string();
    let both = outs.len() == 2;
    let constants = [(1, both)];
    let tile = most[0].next_power_of_two().min(ROWS);
    let launches = [
        Launch {
            kernel: Kernel::new(
                Family::Fp,
                "blocks_listed",
                &[scalar.clone(), tile.to_string(), OUTPUTS.to_string()],
            )
            .with_constants(&constants),
            grid: Grid::Groups([
                outputs.div_ceil(OUTPUTS * GROUPS),
                most[0].div_ceil(tile),
                tables[0].len() / LISTED,
            ]),
            group: [32 * GROUPS, 1, 1],
        },
        Launch {
            kernel: Kernel::new(Family::Fp, "blocks_prefill_listed", &[scalar])
                .with_constants(&constants),
            grid: Grid::Groups([
                outputs.div_ceil(TILE),
                most[1].div_ceil(TILE),
                tables[1].len() / LISTED,
            ]),
            group: [32, 2, 2],
        },
    ];
    let encoding = blocks::blocks(&first.inputs)?;
    batch.atomically(|batch| {
        for (table, launch) in tables.into_iter().zip(launches) {
            if table.is_empty() {
                continue;
            }
            let mut arguments = Arguments::default();
            for view in &reached {
                arguments = arguments.reached(view.clone());
            }
            arguments = (arguments.table(backend, 3, table)?)
                .buffer(1, codes.clone(), Use::Read)
                .buffer(2, scales.clone(), Use::Read)
                .buffer(4, outs[0].clone(), Use::Write)
                .bytes(6, encoding.clone())
                .bytes(7, product.clone());
            if let [_, second] = outs {
                arguments = arguments.buffer(5, (*second).clone(), Use::Write);
            }
            // SAFETY: as for this function: the table has an entry a matrix, whose addresses are of matrices among the arguments, and
            // whose rows are within the packed input and its output.
            unsafe { base::launch(backend, batch, &launch, arguments) }?;
        }
        Ok(())
    })
}

/// `rows` rows of `x` packed by the matrix's input encoding: their codes and their scales.
///
/// # Safety
///
/// `x` must hold the rows.
unsafe fn packed(
    backend: &Backend,
    batch: &mut Batch,
    dtype: DType,
    matrix: &Blocks,
    x: &View,
    rows: usize,
) -> Result<(View, View)> {
    let inputs = matrix.shape[1];
    let (values, scales) = matrix.inputs.packed(inputs)?;
    let held = |bytes: usize| -> Result<View> {
        let buffer = backend.alloc_unset(&TensorDesc::new(DType::U8, [rows * bytes]))?;
        Ok(base::view(&buffer))
    };
    let (codes, scales) = (held(values)?, held(scales)?);
    let views = [x.clone(), codes.clone(), scales.clone()];
    // SAFETY: `x` holds the rows, and the views their packing.
    unsafe {
        blocks::pack(
            backend,
            batch,
            (dtype, &matrix.inputs),
            views,
            rows * inputs,
        )
    }?;
    Ok((codes, scales))
}

/// The launch of a product of `rows` rows with a matrix of `outputs` rows, by tiles past a SIMD group's rows if the GPU computes them as
/// they're taken to.
fn launch_of(tiles: bool, dtype: DType, [outputs, rows]: [usize; 2]) -> Result<Launch> {
    let scalar = Scalar::new(dtype)?.to_string();
    if tiles && rows > ROWS {
        return Ok(Launch {
            kernel: Kernel::new(Family::Fp, "blocks_prefill", &[scalar]),
            grid: Grid::Groups([outputs.div_ceil(TILE), rows.div_ceil(TILE), 1]),
            group: [32, 2, 2],
        });
    }
    let tile = rows.next_power_of_two().min(ROWS);
    let arguments = [scalar, tile.to_string(), OUTPUTS.to_string()];
    Ok(Launch {
        kernel: Kernel::new(Family::Fp, "blocks_product", &arguments),
        grid: Grid::Groups([outputs.div_ceil(OUTPUTS * GROUPS), rows.div_ceil(tile), 1]),
        group: [32 * GROUPS, 1, 1],
    })
}

/// `out = T(x' · matrixᵀ)`, `x'` the input rounded by a pass of its own, by MLX's products: `fp_qmv` for rows alone, `fp_qmm_t` for
/// tiles of them.
///
/// # Safety
///
/// `x` and `out` must hold the rows of `size`.
unsafe fn mlx(
    backend: &Backend,
    batch: &mut Batch,
    dtype: DType,
    matrix: &Blocks,
    [x, out]: [View; 2],
    size: Size,
) -> Result<()> {
    let [outputs, inputs] = matrix.shape;
    // MLX's kernels find some places in 32-bit signed numbers, from products of 32 or 64 rows' bytes, before they divide them.
    for places in [
        outputs * inputs,
        size.rows * inputs,
        size.rows * outputs,
        64 * inputs,
        64 * outputs,
    ] {
        if i32::try_from(places).is_err() {
            return Err(Error::capability(BlockProductError::Count { places }));
        }
    }
    let rounded = backend.alloc_unset(&TensorDesc::new(dtype, [size.rows, inputs]))?;
    let views = [x, base::view(&rounded)];
    // SAFETY: as for this function: both hold the rows.
    unsafe {
        blocks::round(
            backend,
            batch,
            (dtype, &matrix.inputs),
            views,
            size.rows * inputs,
        )
    }?;
    let bits = match matrix.weights {
        Minifloat::E2M1 => 4,
        _ => 8,
    };
    let scalar = Scalar::new(dtype)?.to_string();
    let (launch, constants) = if size.rows < ROWS {
        let partial = !outputs.is_multiple_of(8);
        let kernel = Kernel::new(
            Family::FpMlx,
            "fp_qmv",
            &[
                scalar,
                RUN.to_string(),
                bits.to_string(),
                "false".into(),
                partial.to_string(),
            ],
        );
        let launch = Launch {
            kernel,
            grid: Grid::Groups([size.rows, outputs.div_ceil(8), 1]),
            group: [32, 2, 1],
        };
        (launch, vec![constant(inputs)?, constant(outputs)?])
    } else {
        let aligned = outputs.is_multiple_of(32);
        let kernel = Kernel::new(
            Family::FpMlx,
            "fp_qmm_t",
            &[
                scalar,
                RUN.to_string(),
                bits.to_string(),
                aligned.to_string(),
                "false".into(),
            ],
        );
        let launch = Launch {
            kernel,
            grid: Grid::Groups([outputs.div_ceil(32), size.rows.div_ceil(32), 1]),
            group: [32, 2, 2],
        };
        (
            launch,
            vec![constant(inputs)?, constant(outputs)?, constant(size.rows)?],
        )
    };
    let mut arguments = Arguments::default()
        .buffer(0, matrix.codes.clone(), Use::Read)
        .buffer(1, matrix.scales.clone(), Use::Read)
        // No global scale: bound, not read.
        .buffer(2, matrix.scales.clone(), Use::Read)
        .buffer(3, base::view(&rounded), Use::Read)
        .buffer(4, out, Use::Write);
    for (at, value) in constants.into_iter().enumerate() {
        arguments = arguments.constant(5 + at, value.to_ne_bytes());
    }
    // SAFETY: as for this function; the kernels write `out` alone.
    unsafe { base::launch(backend, batch, &launch, arguments) }
}

/// FP8 matrices whose rows share scales aren't read from a record.
fn shared_refused() -> Error {
    Error::capability(BlockProductError::Shared)
}

/// FP4 matrices and FP8 ones with a scale per row's run are read in place; FP8 ones whose rows share scales aren't read from a record.
impl Stored for BlockLayout {
    fn matrix(
        &self,
        shape: [usize; 2],
        parts: &[RecordPart],
        record: &Arc<Allocation>,
    ) -> Result<Matrix> {
        let Some((scaling, inputs)) = quantized(*self)? else {
            let Self::Dense(layout) = self else {
                unreachable!("a layout without quantized matrices is dense")
            };
            return Stored::matrix(layout, shape, parts, record);
        };
        if scaling.shared != 1 {
            return Err(shared_refused());
        }
        let [rows, cols] = shape;
        let wanted = self.parts(rows, cols)?;
        let fits = parts.len() == wanted.len()
            && (parts.iter().zip(&wanted))
                .all(|(part, want)| part.desc == *want && part.range.len() == want.byte_len());
        if !fits || rows == 0 || cols == 0 {
            return Err(Error::mismatch(BlockProductError::Parts {
                rows,
                cols,
                layout: *self,
            }));
        }
        let view = |part: &RecordPart| View::from(Arc::clone(record)).range(&part.range);
        Ok(Matrix::from(Blocks {
            codes: view(&parts[0])?,
            scales: view(&parts[1])?,
            shape,
            weights: scaling.element,
            inputs,
        }))
    }

    fn reads(&self, backend: &Backend, usage: Usage) -> Result<()> {
        if let Self::Dense(layout) = self {
            return layout.reads(backend, usage);
        }
        if quantized(*self)?.is_some_and(|(scaling, _)| scaling.shared != 1) {
            return Err(shared_refused());
        }
        Scalar::new(usage.dtype)?;
        if usage.arithmetic == WeightArithmetic::Rounded {
            return Err(Error::capability(BlockProductError::Rounded));
        }
        if !matches!(
            usage.operation,
            Operation::Forward | Operation::Gathered | Operation::Picked
        ) {
            return Err(Error::capability(BlockProductError::Product));
        }
        Ok(())
    }
}

impl Format for BlockFloat {
    fn check(_matrix: &Matrix) -> Result<()> {
        Ok(())
    }
}

matrix_families!(BlockFloat, |backend, tensors| matrix(backend, tensors));

#[cfg(test)]
mod tests {
    use rheon_core::{
        BlockEncoding, DType, Minifloat, ScaleRule, TensorDesc, TensorView,
        WeightArithmetic::Stored,
    };
    use rheon_layers::base::{GroupedLinear, Linear};
    use rheon_quant_fp::{BlockFloat, BlockLayout, BlockTensors};
    use rheon_testing::{
        device::{output, shaped as upload},
        values::mixed,
    };

    use crate::Backend;

    /// Without reads by address no kernel takes the groups at once: one row's groups take a launch each, and several rows' are swapped
    /// to follow each other and back. Each group's rows are its own product's bytes.
    #[test]
    fn grouped_products_without_reads_by_address_are_each_groups_own() {
        let metal = Backend::new().unwrap().without_addresses();
        let (groups, outputs, cols) = (3, 37, 4 * 32);
        let inputs = BlockEncoding::new(
            Minifloat::E4M3,
            32,
            Minifloat::E8M0,
            1e-4,
            ScaleRule::PowerUp,
        )
        .unwrap();
        let layout = BlockLayout::Fp8 {
            block: [1, 32],
            offset: 0,
            inputs: Some(inputs),
        };
        let matrices: Vec<_> = (0..groups)
            .map(|group| {
                let codes: Vec<u8> = (0..outputs * cols)
                    .map(|i| u8::try_from((i * 37 + group * 101) % 256).unwrap())
                    .map(|c| if c & 0x7f == 0x7f { c ^ 1 } else { c })
                    .collect();
                let scales: Vec<u8> = (0..outputs * cols / 32)
                    .map(|i| u8::try_from(117 + (i + group) % 7).unwrap())
                    .collect();
                let parts = [
                    TensorView::new(TensorDesc::new(DType::U8, [outputs, cols]), &codes).unwrap(),
                    TensorView::new(TensorDesc::new(DType::U8, [outputs, cols / 32]), &scales)
                        .unwrap(),
                ];
                let tensors = BlockTensors::new(layout, [outputs, cols], &parts).unwrap();
                Linear::<BlockFloat>::matrix(&metal, &tensors).unwrap()
            })
            .collect();

        for (dtype, rows) in [DType::BF16, DType::F32]
            .into_iter()
            .flat_map(|dtype| [1, 4].map(|rows| (dtype, rows)))
        {
            let x = mixed(DType::BF16, rows * groups * cols, 13);
            let input = upload(&metal, dtype, &[rows * groups, cols], &x);
            let desc = TensorDesc::new(dtype, [rows, groups * outputs]);
            let got = output(&metal, &desc, |batch, out| {
                GroupedLinear::<BlockFloat>::matmul_grouped(
                    &metal, batch, dtype, Stored, &matrices, &input, out,
                )
            })
            .unwrap();

            let width = outputs * dtype.size_bytes();
            for (group, matrix) in matrices.iter().enumerate() {
                let own: Vec<f32> = (x.chunks_exact(cols).skip(group).step_by(groups))
                    .flatten()
                    .copied()
                    .collect();
                let own = upload(&metal, dtype, &[rows, cols], &own);
                let desc = TensorDesc::new(dtype, [rows, outputs]);
                let want = output(&metal, &desc, |batch, out| {
                    Linear::<BlockFloat>::matmul(&metal, batch, dtype, Stored, matrix, &own, out)
                })
                .unwrap();
                let got: Vec<u8> = (got.chunks_exact(width).skip(group).step_by(groups))
                    .flatten()
                    .copied()
                    .collect();
                assert_eq!(got, want, "{dtype:?}, {rows} rows, group {group}");
            }
        }
    }
}
