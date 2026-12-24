//! Rows rounded, or packed, in blocks of small floats.

use rheon_core::{BlockEncoding, DType, Error, Minifloat, Result, ScaleRule};
use rheon_layers::base::{RoundBlocks, check_pack_blocks, check_round_blocks};

use crate::{
    Backend, Batch, Buffer,
    access::Use,
    base::{self, Launch, Scalar, constant, view},
    dispatch::{Arguments, Grid},
    kernels::{Family, Kernel},
    memory::View,
};

/// A block does not fit a Metal SIMD group.
#[derive(Debug, thiserror::Error)]
pub enum BlockError {
    /// The block must be a power of two up to 32.
    #[error("unsupported Metal block of {block} values")]
    Size {
        /// Block size.
        block: usize,
    },
}

/// Values a SIMD group rounds.
const LANES: usize = 32;

/// `encoding` as the kernels read it: the element and scale types, the values a block, its rule and its floor.
pub fn blocks(encoding: &BlockEncoding) -> Result<Vec<u8>> {
    let block = encoding.block();
    // A block is reduced within a SIMD group.
    if !block.is_power_of_two() || block > LANES {
        return Err(Error::capability(BlockError::Size { block }));
    }
    let kind = |ty: Minifloat| -> u32 {
        match ty {
            Minifloat::E4M3 => 0,
            Minifloat::E2M1 => 1,
            Minifloat::E8M0 => 2,
        }
    };
    let rule = match encoding.rule() {
        ScaleRule::PowerUp => 0_u32,
        ScaleRule::Nearest => 1,
    };
    let block = u32::try_from(block).map_err(|_| Error::capability(BlockError::Size { block }))?;
    let words = [
        kind(encoding.element()),
        kind(encoding.scale()),
        block,
        rule,
    ];
    let mut bytes: Vec<u8> = words.iter().flat_map(|w| w.to_ne_bytes()).collect();
    bytes.extend(encoding.floor().to_ne_bytes());
    Ok(bytes)
}

/// Records `template` over `count` values, a thread a value in whole SIMD groups, with `buffers` and then the blocks and the count.
///
/// # Safety
///
/// The buffers must hold what the kernel reads and writes of `count` values.
unsafe fn launch<const N: usize>(
    backend: &Backend,
    batch: &mut Batch,
    (template, dtype): (&'static str, DType),
    encoding: &BlockEncoding,
    buffers: [(View, Use); N],
    count: usize,
) -> Result<()> {
    if count == 0 {
        return Ok(());
    }
    let threads = count.next_multiple_of(LANES);
    let launch = Launch {
        kernel: Kernel::new(Family::Blocks, template, &[Scalar::new(dtype)?.to_string()]),
        grid: Grid::Threads([threads, 1, 1]),
        group: [threads.min(256), 1, 1],
    };
    let arguments = Arguments::in_order(buffers, [])
        .bytes(N, blocks(encoding)?)
        .constant(N + 1, constant(count)?.to_ne_bytes());
    // SAFETY: as for this function.
    unsafe { base::launch(backend, batch, &launch, arguments) }
}

impl RoundBlocks for Backend {
    fn round_blocks(
        &self,
        batch: &mut Batch,
        dtype: DType,
        encoding: &BlockEncoding,
        x: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        let count = check_round_blocks::<Self>(dtype, encoding, x, out)?;
        let buffers = [(view(x), Use::Read), (view(out), Use::Write)];
        // SAFETY: the checked sizes say that both hold `count` values.
        unsafe {
            launch(
                self,
                batch,
                ("round_blocks", dtype),
                encoding,
                buffers,
                count,
            )
        }
    }

    fn pack_blocks(
        &self,
        batch: &mut Batch,
        dtype: DType,
        encoding: &BlockEncoding,
        x: &Buffer,
        values: &mut Buffer,
        scales: &mut Buffer,
    ) -> Result<()> {
        let count = check_pack_blocks::<Self>(dtype, encoding, x, values, scales)?;
        let views = [view(x), view(values), view(scales)];
        // SAFETY: the checked sizes say that `x` holds `count` values, and `values` and `scales` their packing.
        unsafe { pack(self, batch, (dtype, encoding), views, count) }
    }
}

/// Records `count` values of `x`, of `dtype`, rounded by `encoding` into `out`.
///
/// # Safety
///
/// Both views must hold the values.
#[cfg(feature = "quant-fp")]
pub unsafe fn round(
    backend: &Backend,
    batch: &mut Batch,
    (dtype, encoding): (DType, &BlockEncoding),
    [x, out]: [View; 2],
    count: usize,
) -> Result<()> {
    let buffers = [(x, Use::Read), (out, Use::Write)];
    // SAFETY: as for this function.
    unsafe {
        launch(
            backend,
            batch,
            ("round_blocks", dtype),
            encoding,
            buffers,
            count,
        )
    }
}

/// Records `count` values of `x`, of `dtype`, packed by `encoding` into `values` and `scales`.
///
/// # Safety
///
/// The views must hold the values and their packing.
pub unsafe fn pack(
    backend: &Backend,
    batch: &mut Batch,
    (dtype, encoding): (DType, &BlockEncoding),
    [x, values, scales]: [View; 3],
    count: usize,
) -> Result<()> {
    let buffers = [(x, Use::Read), (values, Use::Write), (scales, Use::Write)];
    // SAFETY: as for this function.
    unsafe {
        launch(
            backend,
            batch,
            ("pack_blocks", dtype),
            encoding,
            buffers,
            count,
        )
    }
}
