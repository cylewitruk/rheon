//! A gated reduction of blocks of rows, and keeping the best of scores.

use rheon_core::{Backend, DType, DeviceBuffer as _, Error, Result, TensorDesc};

use crate::attn::{BlockOrder, UNPICKED};

/// Block pooling and selection dimensions.
#[derive(Debug, thiserror::Error)]
pub enum PoolError {
    /// Block dimensions are zero or overflow.
    #[error("blocks of {params:?}")]
    Blocks {
        /// Supplied settings.
        params: PoolParams,
    },
    /// The requested selection does not fit.
    #[error("a choice of {params:?}")]
    Choice {
        /// Supplied settings.
        params: PickParams,
    },
    /// The mask does not divide into blocks.
    #[error("blocks of {block} places, {params:?}")]
    Mask {
        /// Block size.
        block: usize,
        /// Supplied settings.
        params: PickParams,
    },
}

/// Sizes and arithmetic of a [`PoolGated`] reduction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PoolParams {
    /// The output's type, `T`.
    pub dtype: DType,
    /// The type of the values and gates read: `T`, or `f32` for those kept wider.
    pub inputs: DType,
    /// Channels of a row.
    pub width: usize,
    /// Rows of a block.
    pub block: usize,
    /// The zero its weighted sums start from.
    pub from: SumFrom,
}

/// The zero a sum starts from, which it keeps where every term is `-0`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SumFrom {
    /// `+0`, as torch adds.
    Positive,
    /// `-0`, the same as adding from the first term.
    Negative,
}

impl SumFrom {
    /// The zero itself.
    pub const fn zero(self) -> f32 {
        match self {
            Self::Positive => 0.0,
            Self::Negative => -0.0,
        }
    }
}

impl PoolParams {
    /// Descriptor of `n` rows of values or gates.
    pub fn inputs(&self, n: usize) -> TensorDesc {
        TensorDesc::new(self.inputs, [n, self.width])
    }
}

/// Reducing each block of rows to one, each channel weighted by a softmax of gates over the block.
pub trait PoolGated: Backend {
    /// Encodes, for each block of `block` consecutive rows of `values` and `gates`, `[blocks · block, width]` of type `inputs`, and
    /// each channel `c`, `T(Σ_j w_j · v_j)`, where `w = softmax_j(g_j + offset_j)` over the block's rows `j`: the largest of the
    /// block's `g + offset` taken from each, then `exp`, their sum in order, and each divided by it, the weighted sum in order from
    /// [`PoolParams::from`], all in `f32`. `offset`, `[block, width]` `f32`, adds row `j`'s value to the block's row `j`; none adds nothing.
    fn pool_gated(
        &self,
        batch: &mut Self::Batch,
        params: &PoolParams,
        values: &Self::Buffer,
        gates: &Self::Buffer,
        offset: Option<&Self::Buffer>,
        out: &mut Self::Buffer,
    ) -> Result<()>;
}

/// Checks the sizes of a [`PoolGated::pool_gated`] call, before anything is encoded. Returns the number of blocks.
pub fn check_pool_gated<B: Backend>(
    params: &PoolParams,
    values: &B::Buffer,
    gates: &B::Buffer,
    offset: Option<&B::Buffer>,
    out: &B::Buffer,
) -> Result<usize> {
    let row = params
        .width
        .checked_mul(params.block)
        .filter(|&row| row > 0)
        .ok_or_else(|| Error::mismatch(PoolError::Blocks { params: *params }))?;
    let blocks = TensorDesc::count_rows(params.inputs, row, values.byte_len())?;
    params
        .inputs(blocks * params.block)
        .check_bytes(gates.byte_len())?;
    if let Some(offset) = offset {
        TensorDesc::new(DType::F32, [params.block, params.width]).check_bytes(offset.byte_len())?;
    }
    TensorDesc::new(params.dtype, [blocks, params.width]).check_bytes(out.byte_len())?;
    Ok(blocks)
}

/// Sizes of a [`PickBest`] choice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PickParams {
    /// Scores of a row, one for each of its places.
    pub places: usize,
    /// Places a row keeps.
    pub keep: usize,
    /// The order in which a row's places are written; [`MaskBlocks`] doesn't read it.
    pub order: BlockOrder,
}

/// Keeping each row's best scores, on the device.
pub trait PickBest: Backend {
    /// Encodes `out`, `[rows, keep]` little-endian `u32`: of each row's eligible places, its best `keep` by [`rheon_core::rank`]
    /// (higher first, the earlier of equal scores, NaN last), written in `order` (best first, or ascending by place), then [`UNPICKED`]. `scores` is `[rows,
    /// places]` `f32`. Row `r`'s eligible places are its first `min(counts[r], places)` (`u32`, one per row), and of those, if
    /// `mask` is given (`[rows, places]` `u8`), the ones whose byte isn't zero. A row with fewer than `keep` eligible places keeps them
    /// all. A score of -∞ is a score like any other; what a row holds past its count, which may be unwritten, changes nothing.
    fn pick_best(
        &self,
        batch: &mut Self::Batch,
        params: &PickParams,
        scores: &Self::Buffer,
        counts: &Self::Buffer,
        mask: Option<&Self::Buffer>,
        out: &mut Self::Buffer,
    ) -> Result<()>;
}

/// Checks the sizes of a [`PickBest::pick_best`] call, before anything is encoded. Returns the number of rows.
pub fn check_pick_best<B: Backend>(
    params: &PickParams,
    scores: &B::Buffer,
    counts: &B::Buffer,
    mask: Option<&B::Buffer>,
    out: &B::Buffer,
) -> Result<usize> {
    // A place must fit a pick.
    if params.places == 0 || params.keep == 0 || params.places > UNPICKED as usize {
        return Err(Error::mismatch(PoolError::Choice { params: *params }));
    }
    let rows = TensorDesc::count_rows(DType::F32, params.places, scores.byte_len())?;
    TensorDesc::new(DType::U32, [rows]).check_bytes(counts.byte_len())?;
    if let Some(mask) = mask {
        TensorDesc::new(DType::U8, [rows, params.places]).check_bytes(mask.byte_len())?;
    }
    TensorDesc::new(DType::U32, [rows, params.keep]).check_bytes(out.byte_len())?;
    Ok(rows)
}

/// Marking the places of picked blocks, on the device.
pub trait MaskBlocks: Backend {
    /// Encodes `out`, `[rows, places]` `u8`: of each row, 1 at the places of each block it picks in `picks` (`[rows, keep]` `u32`,
    /// blocks of `block` places, [`UNPICKED`] none), those before `places`, and 0 at the others.
    fn mask_blocks(
        &self,
        batch: &mut Self::Batch,
        params: &PickParams,
        block: usize,
        picks: &Self::Buffer,
        out: &mut Self::Buffer,
    ) -> Result<()>;
}

/// Checks the sizes of a [`MaskBlocks::mask_blocks`] call, before anything is encoded. Returns the number of rows.
pub fn check_mask_blocks<B: Backend>(
    params: &PickParams,
    block: usize,
    picks: &B::Buffer,
    out: &B::Buffer,
) -> Result<usize> {
    if block == 0 || params.keep == 0 {
        return Err(Error::mismatch(PoolError::Mask {
            block,
            params: *params,
        }));
    }
    let rows = TensorDesc::count_rows(DType::U32, params.keep, picks.byte_len())?;
    TensorDesc::new(DType::U8, [rows, params.places]).check_bytes(out.byte_len())?;
    Ok(rows)
}
