//! Products of rows with a matrix that is computed, with the kernels that MLX chooses for them.

use rheon_core::Result;

use crate::{
    Backend, Batch,
    access::Use,
    base::{self, Launch, Scalar, Shape, Size, constant},
    dispatch::{Arguments, Grid},
    kernels::{Family, Kernel},
    memory::View,
};

/// A product of `rows` rows of `inputs` values with a matrix of `inputs` by `outputs`, or of `outputs` by `inputs`.
#[derive(Clone, Copy, Debug)]
pub struct Gemm {
    /// Type of everything.
    pub scalar: Scalar,
    /// Rows.
    pub rows: usize,
    /// Width of a row of inputs.
    pub inputs: usize,
    /// Width of a row of outputs.
    pub outputs: usize,
    /// Whether the matrix is stored by outputs.
    pub by_outputs: bool,
}

/// How MLX computes a product, on GPUs of the class that was measured (`s`).
#[derive(Debug, PartialEq, Eq)]
enum Path {
    /// One row, with the matrix.
    Row,
    /// One output: the rows are the matrix.
    Column,
    /// In this many parts along the inputs, added in `f32`.
    Split(usize),
    /// In one part.
    Whole,
}

/// The most 16 by 16 tiles of a product that is split.
const SPLIT_TILES: usize = 2048;

impl Gemm {
    fn path(&self) -> Path {
        if self.rows == 1 {
            return Path::Row;
        }
        if self.outputs == 1 {
            return Path::Column;
        }
        let tiles = |size: usize| self.rows.div_ceil(size) * self.outputs.div_ceil(size);
        let steps = self.inputs / 16;
        let deep = self.inputs >= self.rows.max(self.outputs);
        if steps >= 8 && deep && tiles(16) <= SPLIT_TILES {
            let parts = (steps / tiles(32)).next_power_of_two();
            return Path::Split(parts.clamp(2, 32));
        }
        Path::Whole
    }

    /// The product's size. Fails unless kernels can address all of it.
    fn checked(&self) -> Result<Size> {
        let size = Size {
            rows: self.rows,
            inputs: self.inputs,
            outputs: self.outputs,
            together: self.outputs,
        };
        size.check_offsets(self.outputs, self.inputs.checked_mul(8))?;
        Ok(size)
    }

    /// Partial sums of the product, in `f32`.
    pub fn partial_values(&self) -> usize {
        match self.path() {
            Path::Split(parts) => parts * self.rows * self.outputs,
            _ => 0,
        }
    }

    /// Records the product from `x` to `out`.
    ///
    /// # Safety
    ///
    /// The views must hold the rows, the matrix, and the rows of outputs, and `sums` the [partial
    /// values](Self::partial_values).
    pub unsafe fn record(
        &self,
        backend: &Backend,
        batch: &mut Batch,
        [x, matrix, out]: [View; 3],
        sums: &View,
    ) -> Result<()> {
        let size = self.checked()?;
        // SAFETY: as for this function, in each case.
        unsafe {
            match self.path() {
                Path::Row => {
                    let shape = if self.by_outputs {
                        [self.outputs, self.inputs]
                    } else {
                        [self.inputs, self.outputs]
                    };
                    self.vector(
                        backend,
                        batch,
                        shape,
                        !self.by_outputs,
                        size,
                        [x, matrix, out],
                    )
                }
                Path::Column => {
                    // The rows are the matrix, and the one column is the vector.
                    let size = Size {
                        rows: 1,
                        inputs: self.inputs,
                        outputs: self.rows,
                        together: self.rows,
                    };
                    let shape = [self.rows, self.inputs];
                    self.vector(backend, batch, shape, false, size, [matrix, x, out])
                }
                Path::Split(parts) => {
                    self.split(backend, batch, parts, [x, matrix, sums.clone(), out])
                }
                Path::Whole => self.whole(backend, batch, [x, matrix, out]),
            }
        }
    }

    unsafe fn vector(
        &self,
        backend: &Backend,
        batch: &mut Batch,
        [rows, cols]: [usize; 2],
        transposed: bool,
        size: Size,
        [x, matrix, out]: [View; 3],
    ) -> Result<()> {
        let shape = Shape {
            rows,
            cols,
            scalar: self.scalar,
        };
        let launch = shape.launch(Family::Vector, transposed, size);
        let arguments = base::vector_arguments(matrix, x, out, size, cols)?;
        // SAFETY: as for `record`.
        unsafe { base::launch(backend, batch, &launch, arguments) }
    }

    /// The numbers that both matrix kernels take, up to the tiles.
    fn sizes(&self, tiles: [usize; 2]) -> Result<Vec<u8>> {
        let stride = if self.by_outputs {
            self.inputs
        } else {
            self.outputs
        };
        let sizes = [
            self.rows,
            self.outputs,
            self.inputs,
            self.inputs,
            stride,
            self.outputs,
            tiles[0],
            tiles[1],
        ];
        let sizes = sizes.map(|size| constant(size).map(i32::to_ne_bytes));
        Ok(sizes.into_iter().collect::<Result<Vec<_>>>()?.concat())
    }

    unsafe fn whole(
        &self,
        backend: &Backend,
        batch: &mut Batch,
        [x, matrix, out]: [View; 3],
    ) -> Result<()> {
        let (tile, depth) = (64, 16);
        let tiles = [self.outputs.div_ceil(tile), self.rows.div_ceil(tile)];
        let mut params = self.sizes(tiles)?;
        // No batch.
        params.extend([0; 24]);
        params.extend(0_i32.to_ne_bytes());
        params.extend(constant(self.inputs / depth)?.to_ne_bytes());
        params.extend([0; 8]);
        debug_assert_eq!(params.len(), 72, "the size of MLX's parameters");
        let sizes = [tile, tile, depth, 2, 2].map(|size| size.to_string());
        let mut kinds = vec![self.scalar.to_string()];
        kinds.extend(sizes);
        kinds.extend([false, self.by_outputs].map(|flag| flag.to_string()));
        kinds.push(Scalar::F32.to_string());
        let aligned = |size: usize, by: usize| size.is_multiple_of(by);
        let launch = Launch {
            kernel: Kernel::new(Family::Matrix, "gemm", &kinds).with_constants(&[
                (10, false),
                (100, false),
                (110, false),
                (200, aligned(self.rows, tile)),
                (201, aligned(self.outputs, tile)),
                (202, aligned(self.inputs, depth)),
            ]),
            grid: Grid::Groups([tiles[0], tiles[1], 1]),
            group: [32, 2, 2],
        };
        let arguments = Arguments::default()
            .buffer(0, x, Use::Read)
            .buffer(1, matrix, Use::Read)
            .buffer(3, out, Use::Write)
            .bytes(4, params);
        // SAFETY: as for `record`; the other arguments are for sums and batches, which the constants rule out.
        unsafe { base::launch(backend, batch, &launch, arguments) }
    }

    unsafe fn split(
        &self,
        backend: &Backend,
        batch: &mut Batch,
        parts: usize,
        [x, matrix, sums, out]: [View; 4],
    ) -> Result<()> {
        let tile = |size: usize| if size < 40 { 16 } else { 32 };
        let (across, down) = (tile(self.outputs), tile(self.rows));
        let depth = 16;
        let tiles = [self.outputs.div_ceil(across), self.rows.div_ceil(down)];
        let steps = self.inputs / depth / parts;
        let values = self.rows * self.outputs;
        let mut params = self.sizes(tiles)?;
        for size in [parts, values, steps * depth, 0, steps] {
            params.extend(constant(size)?.to_ne_bytes());
        }
        debug_assert_eq!(params.len(), 52, "the size of MLX's parameters");
        let aligned = self.rows.is_multiple_of(down) && self.outputs.is_multiple_of(across);
        let kinds = [
            self.scalar.to_string(),
            Scalar::F32.to_string(),
            down.to_string(),
            across.to_string(),
            depth.to_string(),
            "2".into(),
            "2".into(),
            "false".into(),
            self.by_outputs.to_string(),
            aligned.to_string(),
            self.inputs.is_multiple_of(depth).to_string(),
        ];
        let product = Launch {
            kernel: Kernel::new(Family::SplitSum, "gemm_splitk", &kinds),
            grid: Grid::Groups([tiles[0], tiles[1], parts]),
            group: [32, 2, 2],
        };
        let arguments = Arguments::default()
            .buffer(0, x, Use::Read)
            .buffer(1, matrix, Use::Read)
            .buffer(2, sums.clone(), Use::Write)
            .bytes(3, params);
        // SAFETY: as for `record`, and `sums` holds the outputs of every part.
        unsafe { base::launch(backend, batch, &product, arguments) }?;
        let shape = [self.rows, self.outputs];
        // SAFETY: as above.
        unsafe { base::add_parts(backend, batch, self.scalar, parts, shape, [sums, out]) }
    }
}

#[cfg(test)]
mod tests {
    use rheon_core::{Backend as _, Completion as _, DType, Queue as _, TensorDesc, TensorView};
    use rheon_weights_safetensors::Safetensors;

    use crate::{base::view, buffer};

    use super::{Backend, Gemm, Path, Scalar};

    /// `rows × cols` values that repeat a table.
    fn pattern(table: &TensorView<'_>, rows: usize, cols: usize) -> Vec<u8> {
        let size = table.desc().dtype.size_bytes();
        let table: Vec<_> = table.bytes().chunks(size).collect();
        let at = (0..rows).flat_map(|row| (0..cols).map(move |col| (row * 7 + col * 13) % 251));
        at.flat_map(|at| table[at].to_vec()).collect()
    }

    #[test]
    fn products_equal_mlxs() {
        let backend = Backend::new().unwrap();
        let file = include_bytes!("../tests/fixtures/mlx_attn.safetensors");
        let file = Safetensors::parse(file.as_slice()).unwrap();
        let names: Vec<_> = file.names().filter(|n| n.starts_with("product.")).collect();
        let cases: Vec<_> = names
            .iter()
            .filter_map(|n| n.strip_suffix(".out"))
            .collect();
        assert!(cases.len() > 20);
        for case in cases {
            let parts: Vec<_> = case.split('.').collect();
            let [rows, inputs, outputs] = [1, 2, 3].map(|at| parts[at].parse::<usize>().unwrap());
            let by_outputs = parts[4] == "outputs";
            let get = |part: &str| file.get(&format!("{case}.{part}")).unwrap();
            let want = get("out");
            let dtype = want.desc().dtype;
            let gemm = Gemm {
                scalar: Scalar::new(dtype).unwrap(),
                rows,
                inputs,
                outputs,
                by_outputs,
            };
            let upload = |part: &str, rows, cols| {
                let bytes = pattern(&get(part), rows, cols);
                let desc = TensorDesc::new(dtype, [rows, cols]);
                backend
                    .upload(&TensorView::new(desc, &bytes).unwrap())
                    .unwrap()
            };
            let x = upload("x", rows, inputs);
            let w = if by_outputs {
                upload("w", outputs, inputs)
            } else {
                upload("w", inputs, outputs)
            };
            let out = backend
                .alloc(&TensorDesc::new(dtype, [rows, outputs]))
                .unwrap();
            let queue = backend.new_queue().unwrap();
            let mut batch = queue.batch();
            let sums = buffer(&backend, DType::F32, [gemm.partial_values()]);
            let views = [view(&x), view(&w), view(&out)];
            // SAFETY: the buffers are what the product asks for.
            unsafe { gemm.record(&backend, &mut batch, views, &view(&sums)) }.unwrap();
            queue.commit(batch).wait_host().unwrap();
            let size = dtype.size_bytes();
            let (got, want) = (out.to_bytes(), want.bytes());
            let wrong = got
                .chunks(size)
                .zip(want.chunks(size))
                .filter(|(a, b)| a != b)
                .count();
            assert_eq!(wrong, 0, "{case}, {:?}", gemm.path());
            assert!([DType::BF16, DType::F32].contains(&dtype));
        }
    }

    /// Up to 2^31 values, whatever they take.
    #[test]
    fn products_fit_as_many_values_as_kernels_address() {
        let gemm = |outputs| Gemm {
            scalar: Scalar::Bf16,
            rows: 64,
            inputs: 512,
            outputs,
            by_outputs: true,
        };
        gemm(1 << 20).checked().unwrap();
        gemm((1 << 22) - 64).checked().unwrap();
        gemm(1 << 22).checked().unwrap_err();
    }

    #[test]
    fn products_take_the_path_that_mlx_chooses() {
        for (size, want) in [
            ([1, 512, 2000], Path::Row),
            ([64, 512, 1], Path::Column),
            ([64, 512, 40], Path::Split(8)),
            ([64, 512, 512], Path::Split(2)),
            ([64, 512, 513], Path::Whole),
            ([64, 127, 20], Path::Whole),
            ([64, 128, 20], Path::Split(4)),
            ([65, 128, 129], Path::Whole),
            ([2, 4096, 2], Path::Split(32)),
            ([64, 2048, 512], Path::Split(4)),
            ([16, 40_000, 32_768], Path::Split(2)),
            ([16, 40_000, 32_769], Path::Whole),
        ] {
            let [rows, inputs, outputs] = size;
            let gemm = Gemm {
                scalar: Scalar::Bf16,
                rows,
                inputs,
                outputs,
                by_outputs: true,
            };
            assert_eq!(gemm.path(), want, "{size:?}");
        }
    }
}
