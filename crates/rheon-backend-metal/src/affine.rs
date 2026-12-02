//! Products with matrices in MLX's affine format.
//!
//! The kernels are MLX's. Which one runs depends on the weights that a call names and on the matrix, as MLX picks for a
//! single product, but never on the GPU; nor on the number of rows, except for how a rounded forward product is split.

use std::{fmt, sync::Arc};

use rheon_core::{
    DType, Error, HostMatrix as _, Result, TensorDesc, TensorView, WeightArithmetic,
    backend::DeviceBuffer as _,
};
use rheon_layers_base::Linear;
use rheon_quant_mlx::{Affine, AffineParams, AffineTensors};

use crate::{
    Backend, Batch, Buffer,
    access::Use,
    dispatch::{Dispatch, Grid},
    kernels::{Family, Kernel},
    memory::{Allocation, View},
    queue::{Command, Step},
};

/// A quantized matrix on the device.
#[derive(Debug)]
pub struct Matrix {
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

/// The type of scales and activations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Scalar {
    F32,
    Bf16,
}

impl Scalar {
    fn new(dtype: DType) -> Result<Self> {
        match dtype {
            DType::F32 => Ok(Self::F32),
            DType::BF16 => Ok(Self::Bf16),
            _ => Err(Error::Unsupported(
                "scales or activations other than f32 and bf16 on Metal",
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
struct Size {
    rows: usize,
    inputs: usize,
    outputs: usize,
}

/// A kernel and how it is launched.
#[derive(Debug, PartialEq, Eq)]
struct Launch {
    kernel: Kernel,
    groups: [usize; 3],
    group: [usize; 3],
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
                groups: [rows, outputs.div_ceil(QUAD), 1],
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
            groups: [rows, outputs.div_ceil(8), 1],
            group: [32, 2, 1],
        }
    }

    /// `x · W` with the stored weights, for each row alone.
    fn transposed_stored(&self, rows: usize) -> Launch {
        Launch {
            kernel: self.kernel("affine_qvm", [&false]),
            groups: [rows, self.cols.div_ceil(64), 1],
            group: [32, 2, 1],
        }
    }

    /// `x · Wᵀ` with rounded weights.
    fn forward_rounded(&self, rows: usize) -> Rounded {
        let tiles = [self.rows.div_ceil(32), rows.div_ceil(32)];
        let aligned = self.rows.is_multiple_of(32);
        let launch = |kernel, parts| Launch {
            kernel,
            groups: [tiles[0], tiles[1], parts],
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
            groups: [self.cols.div_ceil(32), rows.div_ceil(32), 1],
            group: [32, 2, 2],
        }
    }

    /// Checks that the offsets that kernels compute in 32 bits fit: into the packed weights, the widest of the matrix's
    /// tensors, and into the inputs and outputs, each up to a kernel's next block.
    fn check_offsets(&self, size: Size) -> Result<()> {
        let bits = [
            (self.rows, self.cols, usize::from(self.params.bits())),
            (size.rows, size.inputs, 8),
            (size.rows, size.outputs, 8),
        ];
        for (rows, width, bits) in bits {
            let end = rows
                .checked_next_multiple_of(QUAD)
                .and_then(|rows| rows.checked_mul(width))
                .and_then(|values| values.checked_mul(bits));
            if end.is_none_or(|end| i32::try_from(end / 8).is_err()) {
                return Err(Error::Unsupported(
                    "products past 2^31 bytes of weights, or values, on Metal",
                ));
            }
        }
        Ok(())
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

impl Backend {
    fn quantized(
        &self,
        tensors: [&TensorView<'_>; 3],
        params: AffineParams,
        claimed: [usize; 2],
    ) -> Result<Matrix> {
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
        let copy = |tensor: &TensorView<'_>, padding: usize| -> Result<View> {
            let bytes = tensor.bytes();
            let allocation = Allocation::new(&self.device, bytes.len() + padding)?;
            allocation.write(0, bytes)?;
            Ok(View::from(Arc::new(allocation)))
        };
        Ok(Matrix {
            weight: copy(weight, 0)?,
            scales: copy(scales, padding)?,
            biases: copy(biases, padding)?,
            shape,
        })
    }
}

impl Linear<Affine> for Backend {
    type Matrix = Matrix;

    fn matrix(&self, tensors: &AffineTensors<'_>) -> Result<Matrix> {
        match tensors {
            AffineTensors::Quantized {
                weight,
                scales,
                biases,
                params,
                ..
            } => self.quantized([weight, scales, biases], *params, tensors.shape()),
            AffineTensors::Dense(_) => Err(Error::Unsupported(
                "matrices that aren't quantized on Metal",
            )),
        }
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
        let shape = &matrix.shape;
        let size = size(dtype, [shape.cols, shape.rows], x, out)?;
        shape.check(dtype, arithmetic)?;
        shape.check_offsets(size)?;
        match arithmetic {
            WeightArithmetic::Stored => {
                let launch = shape.forward_stored(size.rows);
                self.vectors(batch, &launch, matrix, x, out, size)
            }
            WeightArithmetic::Rounded => match shape.forward_rounded(size.rows) {
                Rounded::Whole(launch) => self.rows(batch, &launch, matrix, x, out, size),
                Rounded::Split { parts, count } => {
                    self.split(batch, &parts, count, matrix, x, out, size)
                }
            },
        }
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
        let shape = &matrix.shape;
        let size = size(dtype, [shape.rows, shape.cols], x, out)?;
        shape.check(dtype, arithmetic)?;
        shape.check_offsets(size)?;
        match arithmetic {
            WeightArithmetic::Stored => {
                let launch = shape.transposed_stored(size.rows);
                self.vectors(batch, &launch, matrix, x, out, size)
            }
            WeightArithmetic::Rounded => {
                let launch = shape.transposed_rounded(size.rows);
                self.rows(batch, &launch, matrix, x, out, size)
            }
        }
    }
}

/// The size of a product of `[inputs, outputs]` from `x` to `out`. Fails unless both buffers hold as many rows.
fn size(dtype: DType, [inputs, outputs]: [usize; 2], x: &Buffer, out: &Buffer) -> Result<Size> {
    let rows = TensorDesc::count_rows(dtype, inputs, x.byte_len())?;
    TensorDesc::new(dtype, [rows, outputs]).check_bytes(out.byte_len())?;
    Ok(Size {
        rows,
        inputs,
        outputs,
    })
}

fn constant(value: usize) -> Result<i32> {
    i32::try_from(value).map_err(|_| Error::Shape(format!("{value} is too large for a kernel")))
}

impl Matrix {
    /// The buffers that every kernel takes.
    fn buffers(&self, x: &Buffer, out: View) -> [(View, Use); 5] {
        [
            (self.weight.clone(), Use::Read),
            (self.scales.clone(), Use::Read),
            (self.biases.clone(), Use::Read),
            (View::from(Arc::clone(&x.0)), Use::Read),
            (out, Use::Write),
        ]
    }
}

impl Backend {
    /// A kernel that takes the inputs and outputs of a row.
    fn vectors(
        &self,
        batch: &mut Batch,
        launch: &Launch,
        matrix: &Matrix,
        x: &Buffer,
        out: &Buffer,
        size: Size,
    ) -> Result<()> {
        let constants = [constant(size.inputs)?, constant(size.outputs)?];
        let buffers = matrix.buffers(x, View::from(Arc::clone(&out.0)));
        self.launch(batch, launch, buffers, constants)
    }

    /// A kernel that also takes the number of rows.
    fn rows(
        &self,
        batch: &mut Batch,
        launch: &Launch,
        matrix: &Matrix,
        x: &Buffer,
        out: &Buffer,
        size: Size,
    ) -> Result<()> {
        let constants = [
            constant(size.inputs)?,
            constant(size.outputs)?,
            constant(size.rows)?,
        ];
        let buffers = matrix.buffers(x, View::from(Arc::clone(&out.0)));
        self.launch(batch, launch, buffers, constants)
    }

    /// A product in `count` parts, added in `f32` and rounded once.
    #[expect(clippy::too_many_arguments, reason = "one call's arguments")]
    fn split(
        &self,
        batch: &mut Batch,
        launch: &Launch,
        count: usize,
        matrix: &Matrix,
        x: &Buffer,
        out: &Buffer,
        size: Size,
    ) -> Result<()> {
        let values = size.rows * size.outputs;
        let desc = TensorDesc::new(DType::F32, [count, values]);
        let sums = View::from(Arc::new(Allocation::for_desc(&self.device, &desc)?));
        let [stride, outputs, parts] = [values, size.outputs, count].map(constant);
        let (stride, outputs, parts) = (stride?, outputs?, parts?);
        let constants = [
            constant(size.inputs)?,
            outputs,
            constant(size.rows)?,
            constant(size.inputs / count)?,
            stride,
        ];
        let sum = self.kernels.get(Kernel::new(
            Family::SplitSum,
            "gemm_splitk_accum",
            &[Scalar::F32, matrix.shape.scalar].map(|scalar| scalar.to_string()),
        ))?;
        self.launch(batch, launch, matrix.buffers(x, sums.clone()), constants)?;
        // SAFETY: the kernel reads `count` values and writes one per thread of the grid, within both buffers.
        let dispatch = unsafe {
            Dispatch::new(
                sum,
                [
                    (sums, Use::Read),
                    (View::from(Arc::clone(&out.0)), Use::Write),
                ],
                [parts, stride, outputs],
                Grid::Threads([size.outputs, size.rows, 1]),
                [size.outputs.min(32), 1, 1],
            )
        };
        batch.steps.push(Step::Run(Command::Dispatch(dispatch)));
        Ok(())
    }

    fn launch<const N: usize>(
        &self,
        batch: &mut Batch,
        launch: &Launch,
        buffers: [(View, Use); 5],
        constants: [i32; N],
    ) -> Result<()> {
        let pipeline = self.kernels.get(launch.kernel.clone())?;
        // SAFETY: the callers size `x` and the output for the product, `Backend::quantized` pads the matrix for the one
        // kernel that reads past it, and these kernels only write their last buffer.
        let dispatch = unsafe {
            Dispatch::new(
                pipeline,
                buffers,
                constants,
                Grid::Groups(launch.groups),
                launch.group,
            )
        };
        batch.steps.push(Step::Run(Command::Dispatch(dispatch)));
        Ok(())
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
    use rheon_layers_base::Linear as _;

    use super::{
        Affine, AffineParams, AffineTensors, Backend, Buffer, Command, Error, Matrix, Result,
        Rounded, Scalar, Shape, Size, Step, Use, View, parts,
    };
    use crate::Batch;

    /// A `bf16` matrix of zeros, at 4 bits in groups of 64.
    fn zeros(backend: &Backend, [rows, cols]: [usize; 2]) -> Matrix {
        let (words, groups) = (vec![0; rows * cols / 2], vec![0; rows * cols / 32]);
        let view = |dtype, width, bytes| {
            TensorView::new(TensorDesc::new(dtype, [rows, width]), bytes).unwrap()
        };
        <Backend as rheon_layers_base::Linear<Affine>>::matrix(
            backend,
            &AffineTensors::Quantized {
                shape: [rows, cols],
                weight: view(DType::U32, cols / 8, words.as_slice()),
                scales: view(DType::BF16, cols / 64, groups.as_slice()),
                biases: view(DType::BF16, cols / 64, groups.as_slice()),
                params: AffineParams::new(4, 64).unwrap(),
            },
        )
        .unwrap()
    }

    /// Records a product of `rows` rows, and returns what it recorded with its buffers.
    fn record(
        backend: &Backend,
        matrix: &Matrix,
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
        let (x, mut out) = if forward {
            (wide, narrow)
        } else {
            (narrow, wide)
        };
        let mut batch = backend.new_queue().unwrap().batch();
        let dtype = DType::BF16;
        let done = if forward {
            backend.matmul(&mut batch, dtype, arithmetic, matrix, &x, &mut out)
        } else {
            backend.matmul_transposed(&mut batch, dtype, arithmetic, matrix, &x, &mut out)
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
                Rounded::Whole(launch) | Rounded::Split { parts: launch, .. } => launch.groups,
            };
            [
                shape.forward_stored(calls).groups,
                shape.transposed_stored(calls).groups,
                [whole[0], whole[1], 1],
                shape.transposed_rounded(calls).groups,
            ]
        };
        assert_eq!(
            groups([65, 128], 33),
            [[33, 2, 1], [33, 2, 1], [3, 2, 1], [4, 2, 1]]
        );
        assert_eq!(
            groups([65, 96], 32),
            [[32, 9, 1], [32, 2, 1], [3, 1, 1], [3, 1, 1]]
        );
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
