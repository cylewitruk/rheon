//! Escaped `bf16` matrices ([`rheon_core::escaped`]) on Metal: forward products read them in place, others decode them first.

use rheon_core::{Error, Result, escaped};

use crate::{
    Backend, Batch,
    access::Use,
    base::{self, Launch, Scalar, Shape, Size},
    dispatch::{Arguments, Grid},
    kernels::{Family, Kernel},
    memory::{Allocation, View},
};

/// The escaped matrix cannot be decoded.
#[derive(Debug, thiserror::Error)]
pub enum EscapeError {
    /// The exception count exceeds 32 bits.
    #[error("{escapes} escapes")]
    Count {
        /// Exception count.
        escapes: usize,
    },
    /// The exception kernel requires bf16 weights.
    #[error("an escaped matrix of another type than bf16")]
    Scalar,
    /// The decoded weights exceed the address space.
    #[error("[{rows}, {cols}] escaped matrix exceeds address space")]
    Size {
        /// Number of rows.
        rows: usize,
        /// Number of columns.
        cols: usize,
    },
}

/// The function constant of the escaped kernels bound directly that says the matrix has escapes, which are then bound.
const ESCAPES_BOUND: usize = 362;

/// An escaped matrix's six parts, as views, in order, and its escapes' count.
#[derive(Clone, Debug)]
pub struct Parts {
    views: [View; 6],
    count: u32,
}

impl Parts {
    /// The parts of an escaped matrix of `shape` with `escapes` escapes. Fails unless the shape can be escaped.
    pub fn new(views: [View; 6], [rows, cols]: [usize; 2], escapes: usize) -> Result<Self> {
        escaped::parts(rows, cols, escapes)?;
        let count =
            u32::try_from(escapes).map_err(|_| Error::mismatch(EscapeError::Count { escapes }))?;
        Ok(Self { views, count })
    }

    /// Its parts, which kernels reach.
    pub const fn views(&self) -> &[View; 6] {
        &self.views
    }

    /// Where a tile finds its escapes: the exponents' address where there are none, which a kernel then doesn't read.
    fn escapes(&self) -> &View {
        &self.views[if self.count == 0 { 5 } else { 4 }]
    }

    /// The arguments `gemv_rows_escaped` and `decode_escaped` read it by, at their indices: the escapes only if it has any (function
    /// constant [`ESCAPES_BOUND`]), and the count.
    fn bound(&self, arguments: Arguments) -> Arguments {
        let [fractions, codes, blocks, starts, escapes, exponents] = self.views.clone();
        let arguments = arguments
            .buffer(0, fractions, Use::Read)
            .buffer(2, codes, Use::Read)
            .buffer(8, blocks, Use::Read)
            .buffer(9, starts, Use::Read)
            .buffer(12, exponents, Use::Read)
            .constant(13, self.count.to_ne_bytes());
        if self.count == 0 {
            arguments
        } else {
            arguments.buffer(10, escapes, Use::Read)
        }
    }

    /// Its kernels' function constant.
    const fn constants(&self) -> (usize, bool) {
        (ESCAPES_BOUND, self.count > 0)
    }

    /// Its part's addresses, then its escapes' count: the first and last fields of a listed tile.
    pub fn place(&self) -> ([u8; 48], u32) {
        let mut addresses = [0; 48];
        let views = [
            &self.views[0],
            &self.views[1],
            &self.views[2],
            &self.views[3],
            self.escapes(),
            &self.views[5],
        ];
        for (at, view) in views.into_iter().enumerate() {
            addresses[at * 8..][..8].copy_from_slice(&view.address().to_ne_bytes());
        }
        (addresses, self.count)
    }
}

/// Records the forward product of the rows of `x` with the escaped matrix `parts` of `shape` into `out`, in one launch: tiles of up to
/// [`base::TILE`] rows that share each read of the matrix, each row with the bytes `gemv` gives the plain matrix's.
///
/// # Safety
///
/// As for [`base::launch`]: `x` and `out` hold the rows of `size`, which fits the matrix.
pub unsafe fn forward(
    backend: &Backend,
    batch: &mut Batch,
    shape: &Shape,
    parts: &Parts,
    [x, out]: [View; 2],
    size: Size,
) -> Result<()> {
    if size.rows == 0 {
        return Ok(());
    }
    let tile = size.rows.min(base::TILE);
    let (inputs, outputs) = (base::constant(size.inputs)?, base::constant(size.outputs)?);
    let arguments = parts
        .bound(Arguments::default())
        .buffer(1, x, Use::Read)
        .buffer(3, out, Use::Write)
        .constant(4, inputs.to_ne_bytes())
        .constant(5, outputs.to_ne_bytes())
        .constant(7, base::constant(size.rows)?.to_ne_bytes())
        // Each row is a batch of its own.
        .constant(11, i64::from(inputs).to_ne_bytes());
    let partial = !size.rows.is_multiple_of(tile);
    let chosen = shape.tiles_launch(
        "gemv_rows_escaped",
        size,
        [tile, size.rows.div_ceil(tile)],
        &[(base::ROWS_PARTIAL, partial), parts.constants()],
    );
    // SAFETY: as for this function: the last tile reads and writes only the rows there are, and every part is an argument.
    unsafe { base::launch(backend, batch, &chosen, arguments) }
}

/// The escaped matrix `parts` of `shape`, decoded into `bf16` scratch that `batch` holds until it has run.
///
/// # Safety
///
/// `parts` must be a matrix of `shape`.
pub unsafe fn decoded(
    backend: &Backend,
    batch: &mut Batch,
    shape: &Shape,
    parts: &Parts,
) -> Result<View> {
    if shape.scalar != Scalar::Bf16 {
        return Err(Error::mismatch(EscapeError::Scalar));
    }
    let bytes = (shape.rows.checked_mul(shape.cols))
        .and_then(|n| n.checked_mul(2))
        .ok_or_else(|| {
            Error::mismatch(EscapeError::Size {
                rows: shape.rows,
                cols: shape.cols,
            })
        })?;
    let out = View::from(std::sync::Arc::new(Allocation::new(backend, bytes)?));
    let arguments = parts
        .bound(Arguments::default())
        .buffer(3, out.clone(), Use::Write)
        .constant(4, base::constant(shape.cols)?.to_ne_bytes());
    let launched = Launch {
        kernel: Kernel::new(Family::Rows, "decode_escaped", &[Scalar::Bf16.to_string()])
            .with_constants(&[parts.constants()]),
        grid: Grid::Groups([shape.cols / escaped::BLOCK, shape.rows, 1]),
        group: [32, 1, 1],
    };
    // SAFETY: as for this function: each SIMD group reads a block of a row, every part is an argument, and `out` holds the matrix.
    unsafe { base::launch(backend, batch, &launched, arguments) }?;
    Ok(out)
}
