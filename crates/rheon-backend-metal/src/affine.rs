//! Products with matrices in MLX's affine format.
//!
//! The kernels are MLX's. Which one runs depends on the weights that a call names and on the matrix, as MLX picks for a
//! single product, but never on the GPU; nor on the number of rows, except for how a rounded forward product is split.

use std::{fmt, sync::Arc};

use rheon_core::{DType, Error, HostMatrix as _, Result, TensorDesc, TensorView, WeightArithmetic};
use rheon_quant_mlx::{Affine, AffineParams, AffineTensors};

use crate::{
    Backend, Batch, Buffer,
    access::Use,
    base::{self, Launch, Matrix, Scalar, Size, constant, view},
    dispatch::{Arguments, Dispatch, Grid},
    kernels::{Family, Kernel},
    memory::{Allocation, View},
    queue::{Command, Step},
};

/// A quantized matrix on the device.
#[derive(Debug)]
pub struct Quantized {
    weight: View,
    scales: View,
    biases: View,
    shape: Shape,
}

/// What a product's kernel depends on, besides the call.
#[derive(Clone, Copy, Debug)]
struct Shape {
    rows: usize,
    cols: usize,
    params: AffineParams,
    scalar: Scalar,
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

/// Outputs that `qmv_quad` computes at once.
const QUAD: usize = 64;

impl Shape {
    /// A kernel with `rest` after the template arguments that all start with.
    fn kernel<const N: usize>(
        &self,
        template: &'static str,
        rest: [&dyn fmt::Display; N],
    ) -> Kernel {
        let Self { params, scalar, .. } = self;
        let mut arguments = vec![
            scalar.to_string(),
            params.group_size().to_string(),
            params.bits().to_string(),
        ];
        arguments.extend(rest.map(ToString::to_string));
        Kernel::new(Family::Quantized, template, &arguments)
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

    /// `x · Wᵀ` with rounded weights.
    fn forward_rounded(&self, rows: usize) -> Rounded {
        let tiles = [self.rows.div_ceil(32), rows.div_ceil(32)];
        let aligned = self.rows.is_multiple_of(32);
        let launch = |kernel, parts| Launch {
            kernel,
            grid: Grid::Groups([tiles[0], tiles[1], parts]),
            group: [32, 2, 2],
        };
        match parts(tiles, self.cols, self.params.group_size()) {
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
        if Scalar::new(dtype)? != self.scalar {
            return Err(Error::Unsupported(
                "activations of another type than the scales on Metal",
            ));
        }
        if arithmetic == WeightArithmetic::Rounded && self.scalar != Scalar::Bf16 {
            return Err(Error::Unsupported(
                "rounded weights unless scales and activations are bf16",
            ));
        }
        Ok(())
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
    };
    let padding = shape.padding() * (scales.desc().byte_len() / rows);
    Ok(Quantized {
        weight: base::copy(backend, weight, 0)?,
        scales: base::copy(backend, scales, padding)?,
        biases: base::copy(backend, biases, padding)?,
        shape,
    })
}

matrix_families!(
    Affine,
    |backend, tensors| match tensors {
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
        AffineTensors::Dense(matrix) => base::dense(backend, matrix),
    },
    |_matrix| Ok::<(), Error>(())
);

/// A product with a quantized matrix.
#[expect(clippy::too_many_arguments, reason = "one call's arguments")]
pub fn product(
    backend: &Backend,
    batch: &mut Batch,
    dtype: DType,
    arithmetic: WeightArithmetic,
    transposed: bool,
    matrix: &Quantized,
    x: &Buffer,
    out: &Buffer,
) -> Result<()> {
    let shape = &matrix.shape;
    let ends = if transposed {
        [shape.rows, shape.cols]
    } else {
        [shape.cols, shape.rows]
    };
    let size = Size::new(dtype, ends, x, out)?;
    shape.check(dtype, arithmetic)?;
    shape.check_offsets(size)?;
    match (transposed, arithmetic) {
        (false, WeightArithmetic::Stored) => {
            let launch = shape.forward_stored(size.rows);
            vectors(backend, batch, &launch, matrix, x, out, size)
        }
        (false, WeightArithmetic::Rounded) => match shape.forward_rounded(size.rows) {
            Rounded::Whole(launch) => rows(backend, batch, &launch, matrix, x, out, size),
            Rounded::Split { parts, count } => {
                split(backend, batch, &parts, count, matrix, x, out, size)
            }
        },
        (true, WeightArithmetic::Stored) => {
            let launch = shape.transposed_stored(size.rows);
            vectors(backend, batch, &launch, matrix, x, out, size)
        }
        (true, WeightArithmetic::Rounded) => {
            let launch = shape.transposed_rounded(size.rows);
            rows(backend, batch, &launch, matrix, x, out, size)
        }
    }
}

/// An embedding from a quantized matrix.
pub fn embed(
    backend: &Backend,
    batch: &mut Batch,
    dtype: DType,
    matrix: &Quantized,
    tokens: &Buffer,
    out: &Buffer,
) -> Result<()> {
    let Shape {
        rows,
        cols,
        params,
        scalar,
    } = matrix.shape;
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
                (matrix.scales.clone(), Use::Read),
                (matrix.biases.clone(), Use::Read),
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
    /// The buffers that every kernel takes.
    fn buffers(&self, x: &Buffer, out: View) -> [(View, Use); 5] {
        [
            (self.weight.clone(), Use::Read),
            (self.scales.clone(), Use::Read),
            (self.biases.clone(), Use::Read),
            (view(x), Use::Read),
            (out, Use::Write),
        ]
    }
}

/// A kernel that takes the inputs and outputs of a row.
fn vectors(
    backend: &Backend,
    batch: &mut Batch,
    launch: &Launch,
    matrix: &Quantized,
    x: &Buffer,
    out: &Buffer,
    size: Size,
) -> Result<()> {
    let constants = [constant(size.inputs)?, constant(size.outputs)?];
    run(
        backend,
        batch,
        launch,
        matrix.buffers(x, view(out)),
        constants,
    )
}

/// A kernel that also takes the number of rows.
fn rows(
    backend: &Backend,
    batch: &mut Batch,
    launch: &Launch,
    matrix: &Quantized,
    x: &Buffer,
    out: &Buffer,
    size: Size,
) -> Result<()> {
    let constants = [
        constant(size.inputs)?,
        constant(size.outputs)?,
        constant(size.rows)?,
    ];
    run(
        backend,
        batch,
        launch,
        matrix.buffers(x, view(out)),
        constants,
    )
}

/// A product in `count` parts, added in `f32` and rounded once.
#[expect(clippy::too_many_arguments, reason = "one call's arguments")]
fn split(
    backend: &Backend,
    batch: &mut Batch,
    launch: &Launch,
    count: usize,
    matrix: &Quantized,
    x: &Buffer,
    out: &Buffer,
    size: Size,
) -> Result<()> {
    let values = size.rows * size.outputs;
    let desc = TensorDesc::new(DType::F32, [count, values]);
    let sums = View::from(Arc::new(Allocation::for_desc(&backend.device, &desc)?));
    let [stride, outputs, parts] = [values, size.outputs, count].map(constant);
    let (stride, outputs, parts) = (stride?, outputs?, parts?);
    let constants = [
        constant(size.inputs)?,
        outputs,
        constant(size.rows)?,
        constant(size.inputs / count)?,
        stride,
    ];
    let sum = backend.kernels.get(Kernel::new(
        Family::SplitSum,
        "gemm_splitk_accum",
        &[Scalar::F32, matrix.shape.scalar].map(|scalar| scalar.to_string()),
    ))?;
    let buffers = [(sums.clone(), Use::Read), (view(out), Use::Write)];
    // SAFETY: the kernel reads `count` values and writes one per thread of the grid, within both buffers.
    let dispatch = unsafe {
        Dispatch::new(
            sum,
            Arguments::in_order(buffers, [parts, stride, outputs]),
            Grid::Threads([size.outputs, size.rows, 1]),
            [size.outputs.min(32), 1, 1],
        )
    }?;
    // Last, so that a failure leaves the batch as it was.
    run(backend, batch, launch, matrix.buffers(x, sums), constants)?;
    batch.steps.push(Step::Run(Command::Dispatch(dispatch)));
    Ok(())
}

fn run<const N: usize>(
    backend: &Backend,
    batch: &mut Batch,
    launch: &Launch,
    buffers: [(View, Use); 5],
    constants: [i32; N],
) -> Result<()> {
    // SAFETY: the callers size `x` and the output for the product, `Backend::quantized` pads the matrix for the one
    // kernel that reads past it, and these kernels only write their last buffer.
    unsafe {
        base::launch(
            backend,
            batch,
            launch,
            Arguments::in_order(buffers, constants),
        )
    }
}

#[cfg(test)]
mod tests {
    use std::assert_matches;

    use rheon_core::{
        Backend as _, DType, Queue as _, TensorDesc, TensorView,
        WeightArithmetic::{self, Rounded as RoundedWeights, Stored as StoredWeights},
        backend::DeviceBuffer as _,
    };

    use super::{
        AffineParams, Backend, Batch, Buffer, Command, Error, Grid, Quantized, Result, Rounded,
        Scalar, Shape, Size, Step, Use, View, parts, product, quantized,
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
        let done = product(
            backend,
            &mut batch,
            DType::BF16,
            arithmetic,
            !forward,
            matrix,
            &x,
            &out,
        );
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
            let uses: Vec<Vec<_>> = batch
                .steps
                .iter()
                .map(|step| match step {
                    Step::Run(Command::Dispatch(dispatch)) => dispatch
                        .uses()
                        .into_iter()
                        .map(|(allocation, mode)| (allocation.id(), mode))
                        .collect(),
                    _ => panic!("not a launch"),
                })
                .collect();
            assert_eq!(uses.len(), launches);
            let read = |view: &View| (view.allocation().id(), Use::Read);
            let (x, out) = (x.0.id(), out.0.id());
            let inputs = [
                read(&matrix.weight),
                read(&matrix.scales),
                read(&matrix.biases),
                (x, Use::Read),
            ];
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

    #[test]
    fn padding_is_allocated_and_the_bytes_before_it_kept() {
        let backend = Backend::new().unwrap();
        for ([rows, cols], want) in [([8, 128], 64), ([65, 128], 128), ([8, 512], 8)] {
            let matrix = zeros(&backend, [rows, cols]);
            for view in [&matrix.scales, &matrix.biases] {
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
        let name = |size, rows| match shape(size, 4).forward_rounded(rows) {
            Rounded::Whole(launch) => launch.kernel.to_string(),
            Rounded::Split { parts, .. } => parts.kernel.to_string(),
        };
        for (size, want) in [
            ([64, 32], "affine_qmm_t<bfloat16_t, 32, 4, true, false>"),
            ([65, 32], "affine_qmm_t<bfloat16_t, 32, 4, false, false>"),
            ([64, 512], "affine_qmm_t_splitk<bfloat16_t, 32, 4, true>"),
            ([65, 512], "affine_qmm_t_splitk<bfloat16_t, 32, 4, false>"),
        ] {
            assert_eq!(name(size, 14), want, "{size:?}");
        }
    }

    #[test]
    fn launches_cover_every_row_and_output() {
        let groups = |[rows, cols]: [usize; 2], calls: usize| {
            let shape = shape([rows, cols], 4);
            let whole = match shape.forward_rounded(calls) {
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
}
