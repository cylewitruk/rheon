//! Functions of each value.

use rheon_core::{DType, Result, TensorDesc, backend::DeviceBuffer as _};
use rheon_layers::base::{Binary, Elementwise, RowBlockMax, Unary, check_row_block_max};

use crate::{
    Backend, Batch, Buffer,
    access::Use,
    base::{self, Launch, Scalar, constant, view},
    dispatch::{Arguments, Grid},
    kernels::{Family, Kernel},
};

/// Threads of a threadgroup.
const GROUP: usize = 256;

/// The values that each of `buffers` holds, all as many.
fn count(dtype: DType, buffers: &[&Buffer]) -> Result<usize> {
    let len = TensorDesc::count_rows(dtype, 1, buffers[0].byte_len())?;
    let desc = TensorDesc::new(dtype, [len]);
    for buffer in &buffers[1..] {
        desc.check_bytes(buffer.byte_len())?;
    }
    Ok(len)
}

/// The kernel's number for `op`, and its settings, in `T`'s values where they are limits.
pub fn unary(dtype: DType, op: Unary) -> (u8, [f32; 2]) {
    match op {
        Unary::Copy => (0, [0.0; 2]),
        Unary::Silu => (1, [0.0; 2]),
        Unary::Sigmoid => (2, [0.0; 2]),
        Unary::Relu => (3, [0.0; 2]),
        Unary::Square => (4, [0.0; 2]),
        Unary::Tanh => (5, [0.0; 2]),
        Unary::Scale(by) => (6, [by, 0.0]),
        Unary::Offset(by) => (7, [by, 0.0]),
        Unary::Clamp { low, high } => {
            let limit = |limit: Option<f32>, none: f32| limit.map_or(none, |l| dtype.round(l));
            (
                8,
                [limit(low, f32::NEG_INFINITY), limit(high, f32::INFINITY)],
            )
        }
    }
}

/// Records `launch` over `len` values, one a thread.
///
/// # Safety
///
/// As for [`base::launch`]: the buffers must hold `len` values each, of a kernel that uses one of each per thread.
unsafe fn each(
    backend: &Backend,
    batch: &mut Batch,
    kernel: Kernel,
    len: usize,
    arguments: Arguments,
) -> Result<()> {
    if len == 0 {
        return Ok(());
    }
    let launch = Launch {
        kernel,
        grid: Grid::Threads([len, 1, 1]),
        group: [len.min(GROUP), 1, 1],
    };
    // SAFETY: as for this function.
    unsafe { base::launch(backend, batch, &launch, arguments) }
}

impl Elementwise for Backend {
    fn unary(
        &self,
        batch: &mut Batch,
        dtype: DType,
        op: Unary,
        x: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        let scalar = Scalar::new(dtype)?;
        let len = count(dtype, &[x, out])?;
        let (code, [a, b]) = unary(dtype, op);
        let kernel = Kernel::new(
            Family::Elementwise,
            "unary",
            &[scalar.to_string(), code.to_string()],
        );
        let arguments = Arguments::in_order([(view(x), Use::Read), (view(out), Use::Write)], [])
            .constant(2, a.to_ne_bytes())
            .constant(3, b.to_ne_bytes());
        // SAFETY: both hold `len` values.
        unsafe { each(self, batch, kernel, len, arguments) }
    }

    fn binary(
        &self,
        batch: &mut Batch,
        dtype: DType,
        op: Binary,
        a: &Buffer,
        b: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        let scalar = Scalar::new(dtype)?;
        let len = count(dtype, &[a, b, out])?;
        let code = match op {
            Binary::Add => "0",
            Binary::Multiply => "1",
        };
        let kernel = Kernel::new(
            Family::Elementwise,
            "binary",
            &[scalar.to_string(), code.into()],
        );
        let buffers = [
            (view(a), Use::Read),
            (view(b), Use::Read),
            (view(out), Use::Write),
        ];
        // SAFETY: all hold `len` values.
        unsafe { each(self, batch, kernel, len, Arguments::in_order(buffers, [])) }
    }

    fn scale_rows(
        &self,
        batch: &mut Batch,
        dtype: DType,
        width: usize,
        scales: &Buffer,
        x: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        let scalar = Scalar::new(dtype)?;
        let rows = TensorDesc::count_rows(dtype, width, x.byte_len())?;
        TensorDesc::new(dtype, [rows]).check_bytes(scales.byte_len())?;
        count(dtype, &[x, out])?;
        if rows == 0 || width == 0 {
            return Ok(());
        }
        let launch = Launch {
            kernel: Kernel::new(Family::Elementwise, "scale_rows", &[scalar.to_string()]),
            grid: Grid::Threads([width, rows, 1]),
            group: [width.min(GROUP), 1, 1],
        };
        let buffers = [
            (view(scales), Use::Read),
            (view(x), Use::Read),
            (view(out), Use::Write),
        ];
        let arguments =
            Arguments::in_order(buffers, []).constant(3, constant(width)?.to_ne_bytes());
        // SAFETY: `x` and `out` hold `rows` rows of `width` values, and `scales` one a row.
        unsafe { base::launch(self, batch, &launch, arguments) }
    }
}

impl RowBlockMax for Backend {
    fn row_block_max(
        &self,
        batch: &mut Batch,
        width: usize,
        block: usize,
        x: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        let rows = check_row_block_max::<Self>(width, block, x, out)?;
        let blocks = width.div_ceil(block);
        if rows == 0 || blocks == 0 {
            return Ok(());
        }
        let launch = Launch {
            kernel: Kernel::new(Family::Elementwise, "row_block_max", &["float".into()]),
            grid: Grid::Threads([blocks, rows, 1]),
            group: [blocks.min(GROUP), 1, 1],
        };
        let buffers = [(view(x), Use::Read), (view(out), Use::Write)];
        let arguments = Arguments::in_order(buffers, [constant(width)?, constant(block)?]);
        // SAFETY: the checked sizes say that the buffers hold the rows and their blocks.
        unsafe { base::launch(self, batch, &launch, arguments) }
    }
}
