//! Matrices, embeddings, sums and norms.

use std::{fmt, sync::Arc};

use rheon_core::{
    DType, Dense, DenseMatrix, Error, HostMatrix as _, Result, TensorDesc, TensorView,
    WeightArithmetic, backend::DeviceBuffer as _,
};
use rheon_layers_base::{Add, ExactLinear, NormParams, RmsNorm};

#[cfg(feature = "quant-mlx")]
use crate::affine::{self, Quantized};
use crate::{
    Backend, Batch, Buffer,
    access::Use,
    dispatch::{Arguments, Dispatch, Grid},
    kernels::{Family, Kernel},
    memory::{Allocation, View},
    queue::{Check, Command, Step},
};

/// A matrix on the device, in any format this backend reads.
#[derive(Debug)]
pub struct Matrix(Kind);

#[derive(Debug)]
enum Kind {
    Dense(Unquantized),
    #[cfg(feature = "quant-mlx")]
    Quantized(Quantized),
}

impl Matrix {
    /// Fails if the matrix is quantized: the rows of such a product may depend on each other, which [`ExactLinear<Dense>`]
    /// rules out.
    #[cfg_attr(
        not(feature = "quant-mlx"),
        expect(clippy::unnecessary_wraps, reason = "every matrix is unquantized")
    )]
    fn unquantized(&self) -> Result<()> {
        match &self.0 {
            Kind::Dense(_) => Ok(()),
            #[cfg(feature = "quant-mlx")]
            Kind::Quantized(_) => Err(Error::Unsupported("a quantized matrix as a dense one")),
        }
    }
}

#[cfg(feature = "quant-mlx")]
impl From<Quantized> for Matrix {
    fn from(matrix: Quantized) -> Self {
        Self(Kind::Quantized(matrix))
    }
}

/// An unquantized matrix, `[rows, cols]`, row-major.
#[derive(Debug)]
struct Unquantized {
    weight: View,
    shape: Shape,
}

/// What a dense product's kernel depends on, besides the call.
#[derive(Clone, Copy, Debug)]
struct Shape {
    rows: usize,
    cols: usize,
    scalar: Scalar,
}

/// The type of scales and activations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scalar {
    /// 32-bit float.
    F32,
    /// 16-bit brain float.
    Bf16,
}

impl Scalar {
    /// The type `dtype`. Fails for others than `f32` and `bf16`.
    pub fn new(dtype: DType) -> Result<Self> {
        match dtype {
            DType::F32 => Ok(Self::F32),
            DType::BF16 => Ok(Self::Bf16),
            _ => Err(Error::Unsupported(
                "weights or activations other than f32 and bf16 on Metal",
            )),
        }
    }
}

/// The type's name in Metal.
impl fmt::Display for Scalar {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::F32 => "float",
            Self::Bf16 => "bfloat16_t",
        })
    }
}

/// Inputs and outputs of a product, and how many rows it has.
#[derive(Clone, Copy, Debug)]
pub struct Size {
    /// Rows.
    pub rows: usize,
    /// Width of a row of inputs.
    pub inputs: usize,
    /// Width of a row of outputs.
    pub outputs: usize,
}

impl Size {
    /// The size of a product of `[inputs, outputs]` from `x` to `out`. Fails unless both buffers hold as many rows.
    pub fn new(
        dtype: DType,
        [inputs, outputs]: [usize; 2],
        x: &Buffer,
        out: &Buffer,
    ) -> Result<Self> {
        let rows = TensorDesc::count_rows(dtype, inputs, x.byte_len())?;
        TensorDesc::new(dtype, [rows, outputs]).check_bytes(out.byte_len())?;
        Ok(Self {
            rows,
            inputs,
            outputs,
        })
    }

    /// Checks that kernels can address the product's inputs and outputs, and a matrix of `rows` rows of `bits` bits each,
    /// with 32-bit offsets, each up to a kernel's next block.
    pub fn check_offsets(&self, rows: usize, bits: Option<usize>) -> Result<()> {
        let ends = [
            (rows, bits),
            (self.rows, self.inputs.checked_mul(8)),
            (self.rows, self.outputs.checked_mul(8)),
        ];
        for (rows, bits) in ends {
            let end = rows
                .checked_next_multiple_of(64)
                .zip(bits)
                .and_then(|(rows, bits)| rows.checked_mul(bits));
            if end.is_none_or(|end| i32::try_from(end / 8).is_err()) {
                return Err(Error::Unsupported(
                    "products past 2^31 bytes of weights, or values, on Metal",
                ));
            }
        }
        Ok(())
    }
}

/// `value`, as kernels take their sizes.
pub fn constant(value: usize) -> Result<i32> {
    i32::try_from(value).map_err(|_| Error::Shape(format!("{value} is too large for a kernel")))
}

/// All of `buffer`.
pub fn view(buffer: &Buffer) -> View {
    View::from(Arc::clone(&buffer.0))
}

/// Copies a tensor to the device, with `padding` zero bytes after it.
pub fn copy(backend: &Backend, tensor: &TensorView<'_>, padding: usize) -> Result<View> {
    let bytes = tensor.bytes();
    let allocation = Allocation::new(&backend.device, bytes.len() + padding)?;
    allocation.write(0, bytes)?;
    Ok(View::from(Arc::new(allocation)))
}

/// An unquantized matrix.
pub fn dense(backend: &Backend, tensors: &DenseMatrix<'_>) -> Result<Matrix> {
    let [rows, cols] = tensors.shape();
    if rows == 0 || cols == 0 {
        return Err(Error::Shape(format!("an empty [{rows}, {cols}] matrix")));
    }
    let view = tensors.view();
    Ok(Matrix(Kind::Dense(Unquantized {
        shape: Shape {
            rows,
            cols,
            scalar: Scalar::new(view.desc().dtype)?,
        },
        weight: copy(backend, view, 0)?,
    })))
}

/// A product with a matrix of either kind.
#[expect(clippy::too_many_arguments, reason = "one call's arguments")]
pub fn product(
    backend: &Backend,
    batch: &mut Batch,
    dtype: DType,
    arithmetic: WeightArithmetic,
    transposed: bool,
    matrix: &Matrix,
    x: &Buffer,
    out: &Buffer,
) -> Result<()> {
    match &matrix.0 {
        Kind::Dense(matrix) => dense_product(
            backend, batch, dtype, arithmetic, transposed, matrix, x, out,
        ),
        #[cfg(feature = "quant-mlx")]
        Kind::Quantized(matrix) => affine::product(
            backend, batch, dtype, arithmetic, transposed, matrix, x, out,
        ),
    }
}

/// Both kinds of weight arithmetic give the same product.
#[expect(clippy::too_many_arguments, reason = "one call's arguments")]
fn dense_product(
    backend: &Backend,
    batch: &mut Batch,
    dtype: DType,
    _: WeightArithmetic,
    transposed: bool,
    matrix: &Unquantized,
    x: &Buffer,
    out: &Buffer,
) -> Result<()> {
    let Shape { rows, cols, scalar } = matrix.shape;
    let ends = if transposed {
        [rows, cols]
    } else {
        [cols, rows]
    };
    let size = Size::new(dtype, ends, x, out)?;
    if Scalar::new(dtype)? != scalar {
        return Err(Error::Unsupported(
            "activations of another type than the weights on Metal",
        ));
    }
    size.check_offsets(rows, cols.checked_mul(8))?;
    let chosen = matrix.shape.launch(transposed, size.rows);
    let (inputs, outputs) = (constant(size.inputs)?, constant(size.outputs)?);
    let stride = i64::from(inputs);
    let arguments = Arguments::default()
        .buffer(0, matrix.weight.clone(), Use::Read)
        .buffer(1, view(x), Use::Read)
        .buffer(3, view(out), Use::Write)
        .constant(4, inputs.to_ne_bytes())
        .constant(5, outputs.to_ne_bytes())
        .constant(6, constant(cols)?.to_ne_bytes())
        // Each row is a batch of its own, with the same matrix.
        .constant(11, stride.to_ne_bytes())
        .constant(12, 0_i64.to_ne_bytes());
    // SAFETY: the matrix holds `rows × cols` values, `x` and `out` have the sizes checked above, the kernel writes `out`
    // alone, and its arguments without an index here are for batches and sums that this instance doesn't have.
    unsafe { launch(backend, batch, &chosen, arguments) }
}

/// Records `launch`.
///
/// # Safety
///
/// As for [`Dispatch::new`].
pub unsafe fn launch(
    backend: &Backend,
    batch: &mut Batch,
    launch: &Launch,
    arguments: Arguments,
) -> Result<()> {
    let pipeline = backend.kernels.get(launch.kernel.clone())?;
    // SAFETY: as for this function.
    let dispatch = unsafe { Dispatch::new(pipeline, arguments, launch.grid, launch.group) }?;
    batch.steps.push(Step::Run(Command::Dispatch(dispatch)));
    Ok(())
}

/// Records an embedding of `tokens` from a matrix of `[rows, cols]`: a check of the tokens, then the launch that
/// `arguments` gives for the checked copy and its count.
///
/// # Safety
///
/// As for [`Dispatch::new`], given that every token is below `rows`.
#[expect(clippy::too_many_arguments, reason = "one call's arguments")]
pub unsafe fn embedding(
    backend: &Backend,
    batch: &mut Batch,
    dtype: DType,
    [rows, cols]: [usize; 2],
    kernel: Kernel,
    tokens: &Buffer,
    out: &Buffer,
    arguments: impl FnOnce(View, View, i32) -> Arguments,
) -> Result<()> {
    let count = TensorDesc::count_rows(DType::U32, 1, tokens.byte_len())?;
    TensorDesc::new(dtype, [count, cols]).check_bytes(out.byte_len())?;
    let checked = Arc::new(Allocation::new(&backend.device, tokens.byte_len())?);
    let arguments = arguments(View::from(Arc::clone(&checked)), view(out), constant(cols)?);
    let launch = Launch {
        kernel,
        grid: Grid::Threads([cols, count, 1]),
        group: [cols.min(32), 1, 1],
    };
    let pipeline = backend.kernels.get(launch.kernel.clone())?;
    // SAFETY: as for this function; the check below comes first, and fails the batch unless every token is in range.
    let dispatch = unsafe { Dispatch::new(pipeline, arguments, launch.grid, launch.group) }?;
    let check = Check::new(Arc::clone(&tokens.0), checked, rows);
    batch.steps.push(Step::Check(check));
    batch.steps.push(Step::Run(Command::Dispatch(dispatch)));
    Ok(())
}

/// An embedding from a matrix of either kind.
pub fn embed_rows(
    backend: &Backend,
    batch: &mut Batch,
    dtype: DType,
    matrix: &Matrix,
    tokens: &Buffer,
    out: &Buffer,
) -> Result<()> {
    match &matrix.0 {
        Kind::Dense(Unquantized { weight, shape }) => {
            let kernel = Kernel::new(
                Family::Elementwise,
                "embed_dense",
                &[shape.scalar, Scalar::new(dtype)?].map(|scalar| scalar.to_string()),
            );
            let arguments = |tokens, out, width| {
                Arguments::in_order(
                    [
                        (weight.clone(), Use::Read),
                        (tokens, Use::Read),
                        (out, Use::Write),
                    ],
                    [width],
                )
            };
            let shape = [shape.rows, shape.cols];
            // SAFETY: the kernel reads row `token` of the matrix, and writes the rows of `out`, whose size is checked.
            unsafe { embedding(backend, batch, dtype, shape, kernel, tokens, out, arguments) }
        }
        #[cfg(feature = "quant-mlx")]
        Kind::Quantized(matrix) => affine::embed(backend, batch, dtype, matrix, tokens, out),
    }
}

/// A kernel and how it is launched.
#[derive(Debug, PartialEq, Eq)]
pub struct Launch {
    /// The kernel.
    pub kernel: Kernel,
    /// Its size.
    pub grid: Grid,
    /// Size of a threadgroup.
    pub group: [usize; 3],
}

impl Shape {
    /// The kernel that MLX picks for one row, with a batch of `rows`.
    fn launch(&self, transposed: bool, rows: usize) -> Launch {
        let (inputs, outputs) = if transposed {
            (self.rows, self.cols)
        } else {
            (self.cols, self.rows)
        };
        // Outputs that a thread has, or one if there are fewer.
        let tile = if outputs < 4 { 1 } else { 4 };
        let (template, blocks, per_group) = if transposed {
            let (sm, sn) = if inputs >= 8192 && outputs >= 2048 {
                (4, 8)
            } else {
                (8, 4)
            };
            let bn = match outputs {
                2048.. => 16,
                512.. => 4,
                _ => 2,
            };
            ("gemv_t", [1, bn, sm, sn, 4, tile], bn * sn * tile)
        } else {
            let [bm, bn, sm, sn] = if inputs <= 64 {
                [1, 1, 8, 4]
            } else if inputs >= 16 * outputs {
                [1, 8, 1, 32]
            } else {
                [if outputs >= 4096 { 8 } else { 4 }, 1, 1, 32]
            };
            ("gemv", [bm, bn, sm, sn, tile, 4], bm * sm * tile)
        };
        let [bm, bn, ..] = blocks;
        let mut arguments = vec![self.scalar.to_string()];
        arguments.extend(blocks.map(|block| block.to_string()));
        // Neither an irregular batch, nor added to something.
        arguments.extend([false; 2].map(|flag| flag.to_string()));
        Launch {
            kernel: Kernel::new(Family::Vector, template, &arguments),
            grid: Grid::Groups([outputs.div_ceil(per_group), 1, rows]),
            group: [32, bn, bm],
        }
    }
}

/// Implements the matrix families for a format whose matrices are [`Matrix`], given how it makes one and whether a matrix is
/// one of its own.
macro_rules! matrix_families {
    ($format:ty, |$backend:ident, $tensors:ident| $matrix:expr, |$own:ident| $check:expr) => {
        impl rheon_layers_base::Linear<$format> for $crate::Backend {
            type Matrix = $crate::base::Matrix;

            fn matrix(
                &self,
                $tensors: &<$format as rheon_core::QuantFormat>::Tensors<'_>,
            ) -> rheon_core::Result<$crate::base::Matrix> {
                let $backend = self;
                $matrix
            }

            fn matmul(
                &self,
                batch: &mut $crate::Batch,
                dtype: rheon_core::DType,
                arithmetic: rheon_core::WeightArithmetic,
                matrix: &$crate::base::Matrix,
                x: &$crate::Buffer,
                out: &mut $crate::Buffer,
            ) -> rheon_core::Result<()> {
                let $own = matrix;
                $check?;
                $crate::base::product(self, batch, dtype, arithmetic, false, matrix, x, out)
            }

            fn matmul_transposed(
                &self,
                batch: &mut $crate::Batch,
                dtype: rheon_core::DType,
                arithmetic: rheon_core::WeightArithmetic,
                matrix: &$crate::base::Matrix,
                x: &$crate::Buffer,
                out: &mut $crate::Buffer,
            ) -> rheon_core::Result<()> {
                let $own = matrix;
                $check?;
                $crate::base::product(self, batch, dtype, arithmetic, true, matrix, x, out)
            }
        }

        impl rheon_layers_base::Embedding<$format> for $crate::Backend {
            fn embed(
                &self,
                batch: &mut $crate::Batch,
                dtype: rheon_core::DType,
                matrix: &$crate::base::Matrix,
                tokens: &$crate::Buffer,
                out: &mut $crate::Buffer,
            ) -> rheon_core::Result<()> {
                let $own = matrix;
                $check?;
                $crate::base::embed_rows(self, batch, dtype, matrix, tokens, out)
            }
        }
    };
}
matrix_families!(
    Dense,
    |backend, tensors| dense(backend, tensors),
    |matrix| matrix.unquantized()
);

/// Every row is a batch of its own.
impl ExactLinear<Dense> for Backend {}

impl Add for Backend {
    fn add(
        &self,
        batch: &mut Batch,
        dtype: DType,
        a: &Buffer,
        b: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        let scalar = Scalar::new(dtype)?;
        let len = TensorDesc::count_rows(dtype, 1, a.byte_len())?;
        let desc = TensorDesc::new(dtype, [len]);
        desc.check_bytes(b.byte_len())?;
        desc.check_bytes(out.byte_len())?;
        let kernel = Launch {
            kernel: Kernel::new(Family::Elementwise, "add", &[scalar.to_string()]),
            grid: Grid::Threads([len, 1, 1]),
            group: [len.min(32), 1, 1],
        };
        let buffers = [
            (view(a), Use::Read),
            (view(b), Use::Read),
            (view(out), Use::Write),
        ];
        // SAFETY: the kernel uses one value of each buffer per thread, and they all hold `len`.
        unsafe { launch(self, batch, &kernel, Arguments::in_order(buffers, [])) }
    }
}

/// Widest row that the norm takes in one pass.
const ONE_PASS: usize = 4096;

/// Threads over a wider row, which its sum depends on.
const LOOPED_GROUP: usize = 1024;

/// The norm's kernel for `rows` rows of `width` values.
fn norm(scalar: Scalar, width: usize, rows: usize) -> Launch {
    let (template, group) = if width <= ONE_PASS {
        ("rms_single_row", width.div_ceil(4).next_multiple_of(32))
    } else {
        ("rms_looped", LOOPED_GROUP)
    };
    Launch {
        kernel: Kernel::new(Family::Norm, template, &[scalar.to_string()]),
        grid: Grid::Groups([rows, 1, 1]),
        group: [group, 1, 1],
    }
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
        let scalar = Scalar::new(params.dtype)?;
        let rows = TensorDesc::count_rows(params.dtype, params.width, x.byte_len())?;
        params.rows(rows).check_bytes(out.byte_len())?;
        TensorDesc::new(DType::F32, [params.width]).check_bytes(weight.byte_len())?;
        let arguments = Arguments::default()
            .buffer(0, view(x), Use::Read)
            .buffer(1, view(weight), Use::Read)
            .buffer(2, view(out), Use::Write)
            .constant(3, params.eps.to_ne_bytes())
            .constant(4, constant(params.width)?.to_ne_bytes());
        // SAFETY: `x` and `out` hold `rows` rows of `width` values, the weight holds one, and the kernel writes `out` alone.
        unsafe { launch(self, batch, &norm(scalar, params.width, rows), arguments) }
    }
}

#[cfg(test)]
mod tests {
    use std::assert_matches;

    use rheon_core::{Backend as _, Completion as _, Dense, Queue as _, WeightArithmetic::Stored};
    use rheon_layers_base::{Add as _, Embedding, Linear, NormParams, RmsNorm as _};

    use super::{
        Backend, Batch, Buffer, Command, DType, DenseMatrix, Error, Grid, Kind, Result, Scalar,
        Shape, Size, Step, TensorDesc, TensorView, Unquantized, Use, dense_product, norm,
    };

    fn shape([rows, cols]: [usize; 2]) -> Shape {
        Shape {
            rows,
            cols,
            scalar: Scalar::Bf16,
        }
    }

    /// Kernel and threadgroups of a product of `rows` rows, without the arguments that all share.
    fn choice(transposed: bool, size: [usize; 2], rows: usize) -> (String, Grid, [usize; 3]) {
        let launch = shape(size).launch(transposed, rows);
        let name = launch.kernel.to_string();
        let name = name
            .replace("bfloat16_t, ", "")
            .replace(", false, false", "");
        (name, launch.grid, launch.group)
    }

    #[test]
    fn forward_products_use_mlxs_blocks_for_one_row() {
        for (size, want, groups, group) in [
            ([40, 64], "gemv<1, 1, 8, 4, 4, 4>", 2, [32, 1, 1]),
            ([40, 65], "gemv<4, 1, 1, 32, 4, 4>", 3, [32, 1, 4]),
            ([5, 79], "gemv<4, 1, 1, 32, 4, 4>", 1, [32, 1, 4]),
            ([5, 80], "gemv<1, 8, 1, 32, 4, 4>", 2, [32, 8, 1]),
            ([3, 100], "gemv<1, 8, 1, 32, 1, 4>", 3, [32, 8, 1]),
            ([4095, 128], "gemv<4, 1, 1, 32, 4, 4>", 256, [32, 1, 4]),
            ([4096, 128], "gemv<8, 1, 1, 32, 4, 4>", 128, [32, 1, 8]),
            ([4096, 64], "gemv<1, 1, 8, 4, 4, 4>", 128, [32, 1, 1]),
        ] {
            let grid = Grid::Groups([groups, 1, 7]);
            assert_eq!(
                choice(false, size, 7),
                (want.into(), grid, group),
                "{size:?}"
            );
        }
    }

    #[test]
    fn transposed_products_use_mlxs_blocks_for_one_row() {
        for (size, want, groups, group) in [
            ([70, 3], "gemv_t<1, 2, 8, 4, 4, 1>", 1, [32, 2, 1]),
            ([70, 4], "gemv_t<1, 2, 8, 4, 4, 4>", 1, [32, 2, 1]),
            ([70, 511], "gemv_t<1, 2, 8, 4, 4, 4>", 16, [32, 2, 1]),
            ([70, 512], "gemv_t<1, 4, 8, 4, 4, 4>", 8, [32, 4, 1]),
            ([70, 2047], "gemv_t<1, 4, 8, 4, 4, 4>", 32, [32, 4, 1]),
            ([70, 2048], "gemv_t<1, 16, 8, 4, 4, 4>", 8, [32, 16, 1]),
            ([8191, 2048], "gemv_t<1, 16, 8, 4, 4, 4>", 8, [32, 16, 1]),
            ([8192, 2048], "gemv_t<1, 16, 4, 8, 4, 4>", 4, [32, 16, 1]),
            ([8192, 2047], "gemv_t<1, 4, 8, 4, 4, 4>", 32, [32, 4, 1]),
        ] {
            let grid = Grid::Groups([groups, 1, 7]);
            assert_eq!(
                choice(true, size, 7),
                (want.into(), grid, group),
                "{size:?}"
            );
        }
    }

    #[test]
    fn norms_take_one_pass_up_to_4096_values() {
        for (width, want, group) in [
            (1, "rms_single_row<bfloat16_t>", 32),
            (128, "rms_single_row<bfloat16_t>", 32),
            (129, "rms_single_row<bfloat16_t>", 64),
            (4096, "rms_single_row<bfloat16_t>", 1024),
            (4097, "rms_looped<bfloat16_t>", 1024),
        ] {
            let launch = norm(Scalar::Bf16, width, 3);
            assert_eq!(launch.kernel.to_string(), want, "{width}");
            assert_eq!(launch.grid, Grid::Groups([3, 1, 1]));
            assert_eq!(launch.group, [group, 1, 1], "{width}");
        }
    }

    #[test]
    fn offsets_count_every_row_of_the_call() {
        let check = |rows, inputs, outputs, matrix: (usize, usize)| {
            let size = Size {
                rows,
                inputs,
                outputs,
            };
            size.check_offsets(matrix.0, Some(matrix.1 * 8))
        };
        check(64, 1 << 20, 1 << 10, (1 << 10, 1 << 20)).unwrap();
        for (rows, inputs, outputs, matrix) in [
            (1 << 11, 1 << 20, 1, (1, 1)),
            (1 << 11, 1, 1 << 20, (1, 1)),
            (1, 1, 1, (1 << 11, 1 << 20)),
            (usize::MAX, 1, 1, (1, 1)),
            // Up to the next block of 64 rows.
            ((1 << 11) - 63, 1 << 20, 1, (1, 1)),
        ] {
            let got = check(rows, inputs, outputs, matrix);
            assert_matches!(
                got,
                Err(Error::Unsupported(_)),
                "{rows}, {inputs}, {outputs}"
            );
        }
    }

    fn buffer(backend: &Backend, dtype: DType, len: usize) -> Buffer {
        backend.alloc(&TensorDesc::new(dtype, [len])).unwrap()
    }

    /// What `record` records: the allocations of each launch, with their uses, and how many checks come before it.
    fn recorded(
        backend: &Backend,
        record: impl FnOnce(&mut Batch) -> Result<()>,
    ) -> Vec<(usize, Vec<(u64, Use)>)> {
        let mut batch = backend.new_queue().unwrap().batch();
        record(&mut batch).unwrap();
        let mut checks = 0;
        let mut launches = Vec::new();
        for step in &batch.steps {
            match step {
                Step::Check(_) => checks += 1,
                Step::Run(Command::Dispatch(dispatch)) => {
                    let uses = dispatch.uses().into_iter();
                    launches.push((checks, uses.map(|(a, mode)| (a.id(), mode)).collect()));
                }
                _ => panic!("not a launch"),
            }
        }
        launches
    }

    #[test]
    fn launches_say_what_they_read_and_write() {
        let backend = Backend::new().unwrap();
        let bytes = [0; 2 * 4 * 2];
        let view = TensorView::new(TensorDesc::new(DType::BF16, [2, 4]), &bytes).unwrap();
        let matrix = DenseMatrix::new(view).unwrap();
        let matrix = Linear::<Dense>::matrix(&backend, &matrix).unwrap();
        let weight = match &matrix.0 {
            Kind::Dense(matrix) => matrix.weight.allocation().id(),
            #[cfg(feature = "quant-mlx")]
            Kind::Quantized(_) => panic!("{matrix:?}"),
        };
        let (wide, mut narrow) = (
            buffer(&backend, DType::BF16, 4),
            buffer(&backend, DType::BF16, 2),
        );
        let (wide_id, narrow_id) = (wide.0.id(), narrow.0.id());
        let got = recorded(&backend, |batch| {
            Linear::<Dense>::matmul(
                &backend,
                batch,
                DType::BF16,
                Stored,
                &matrix,
                &wide,
                &mut narrow,
            )
        });
        let want = vec![
            (weight, Use::Read),
            (wide_id, Use::Read),
            (narrow_id, Use::Write),
        ];
        assert_eq!(got, [(0, want)]);

        let ids = buffer(&backend, DType::U32, 1);
        let mut out = buffer(&backend, DType::BF16, 4);
        let (ids_id, out_id) = (ids.0.id(), out.0.id());
        let got = recorded(&backend, |batch| {
            Embedding::<Dense>::embed(&backend, batch, DType::BF16, &matrix, &ids, &mut out)
        });
        // The launch reads a copy of the tokens, after their check.
        let [(1, launch)] = &got[..] else {
            panic!("{got:?}")
        };
        let [(read, Use::Read), (copy, Use::Read), (written, Use::Write)] = launch[..] else {
            panic!("{launch:?}")
        };
        assert_eq!((read, written), (weight, out_id));
        assert!(![ids_id, weight, out_id].contains(&copy));

        let got = recorded(&backend, |batch| {
            backend.add(batch, DType::BF16, &wide, &wide, &mut out)
        });
        let want = vec![
            (wide_id, Use::Read),
            (wide_id, Use::Read),
            (out_id, Use::Write),
        ];
        assert_eq!(got, [(0, want)]);

        let norm = buffer(&backend, DType::F32, 4);
        let norm_id = norm.0.id();
        let params = NormParams {
            dtype: DType::BF16,
            width: 4,
            eps: 0.0,
        };
        let got = recorded(&backend, |batch| {
            backend.rms_norm(batch, &params, &norm, &wide, &mut out)
        });
        let want = vec![
            (wide_id, Use::Read),
            (norm_id, Use::Read),
            (out_id, Use::Write),
        ];
        assert_eq!(got, [(0, want)]);
    }

    /// A token changed between the check and the launch isn't used.
    #[test]
    fn launches_use_the_tokens_that_were_checked() {
        let backend = Backend::new().unwrap();
        let queue = backend.new_queue().unwrap();
        let values: Vec<u8> = (0..4_u8).flat_map(|v| f32::from(v).to_le_bytes()).collect();
        let view = TensorView::new(TensorDesc::new(DType::F32, [4, 1]), &values).unwrap();
        let matrix = DenseMatrix::new(view).unwrap();
        let matrix = Linear::<Dense>::matrix(&backend, &matrix).unwrap();
        let mut ids = buffer(&backend, DType::U32, 2);
        let mut out = buffer(&backend, DType::F32, 2);
        ids.overwrite(&[3, 0, 0, 0, 1, 0, 0, 0]).unwrap();
        let mut batch = queue.batch();
        Embedding::<Dense>::embed(&backend, &mut batch, DType::F32, &matrix, &ids, &mut out)
            .unwrap();
        let Step::Check(check) = batch.steps.remove(0) else {
            panic!("no check")
        };
        check.run().unwrap();
        ids.overwrite(&[2, 0, 0, 0, 0, 0, 0, 0]).unwrap();
        queue.commit(batch).wait_host().unwrap();
        assert_eq!(out.to_bytes(), [&values[12..], &values[4..8]].concat());
    }

    /// The shape is far larger than the buffer, so a launch would go out of bounds.
    #[test]
    fn products_whose_offsets_do_not_fit_record_nothing() {
        let backend = Backend::new().unwrap();
        let small = buffer(&backend, DType::BF16, 1);
        let matrix = Unquantized {
            weight: super::view(&small),
            shape: shape([65_536, 65_536]),
        };
        let x = buffer(&backend, DType::BF16, 65_536);
        for transposed in [false, true] {
            let mut batch = backend.new_queue().unwrap().batch();
            let got = dense_product(
                &backend,
                &mut batch,
                DType::BF16,
                Stored,
                transposed,
                &matrix,
                &x,
                &x,
            );
            assert_matches!(got, Err(Error::Unsupported(_)));
            assert!(batch.steps.is_empty());
        }
    }
}
