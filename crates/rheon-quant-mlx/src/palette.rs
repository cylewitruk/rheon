//! A matrix's scales and biases stored once each, as a palette of (scale, bias) entries, with an index into it per group.
//!
//! The palette holds `2^width` entries, `[2^width, 2]` values of the scales' type, each a scale then a bias: the matrix's distinct
//! pairs, ordered by their bits, then the last of them repeated, so that every index of `width` bits names an entry. The indices are
//! one per group, row-major, `width` bits each, low bits first, then [`PADDING`] bytes, so that any index lies in the
//! [`PADDING`] bytes read from the byte it starts in. When the matrix's weight is whole [`COPY_BLOCK`]s, the indices are padded
//! further, so that the palette and indices end on a block too and the next matrix of a record starts on one: as copies align records. `width` is the fewest bits that index every distinct pair: 0 for one pair.

use std::iter;

use rheon_core::{
    DType, Error, Result, TensorDesc, TensorView,
    records::{COPY_BLOCK, RECORD_ALIGN},
};

/// Scale and bias pairs and their packed indices.
#[derive(Debug, thiserror::Error)]
pub enum PaletteError {
    /// Scales and biases have incompatible layouts.
    #[error("scales {scales:?} and biases {biases:?} don't pair")]
    Pair {
        /// Scale tensor descriptor.
        scales: TensorDesc,
        /// Bias tensor descriptor.
        biases: TensorDesc,
    },
    /// No scale and bias pairs.
    #[error("a palette of no entries")]
    Empty,
    /// The palette requires more bits than the format supports.
    #[error("{entries} distinct scale and bias pairs exceed the 25-bit palette index")]
    Capacity {
        /// Available entries.
        entries: usize,
    },
    /// The entry count does not describe a supported power of two.
    #[error("a palette of {entries} entries")]
    Entries {
        /// Available entries.
        entries: usize,
    },
    /// The packed index buffer size overflows.
    #[error("{groups} indices of {width} bits")]
    Size {
        /// Number of groups.
        groups: usize,
        /// Bits per index.
        width: u8,
    },
    /// An index or position is outside the packing.
    #[error("index {at}, {value}, among {count} of {width} bits")]
    Index {
        /// Position in the packed indices.
        at: usize,
        /// Supplied value.
        value: usize,
        /// Number of entries.
        count: usize,
        /// Bits per index.
        width: u8,
    },
    /// Index count differs from the declared count.
    #[error("{packed} indices, not {count}")]
    Count {
        /// Number of indices supplied.
        packed: usize,
        /// Number of entries.
        count: usize,
    },
    /// Each entry must be a pair of floats.
    #[error("a palette must be [entries, 2] of a float type, not {palette:?}")]
    Pairs {
        /// Stored palette descriptor.
        palette: TensorDesc,
    },
    /// Indices must be packed as bytes.
    #[error("indices must be U8 [bytes], not {indices:?}")]
    Indices {
        /// Stored index tensor descriptor.
        indices: TensorDesc,
    },
    /// Indices exceed the buffer.
    #[error("{groups} indices of {width} bits from bit {offset} in {len} bytes")]
    Range {
        /// Number of groups.
        groups: usize,
        /// Bits per index.
        width: u8,
        /// Starting bit position.
        offset: usize,
        /// Requested length.
        len: usize,
    },
}

/// The encoding's name, as layouts and a copy's manifest give it.
pub const ENCODING: &str = "paletted";

/// The widest index: the most bits that 4 bytes hold from any bit offset.
pub const MAX_WIDTH: u8 = 25;

/// Bytes after the indices, at least.
pub const PADDING: usize = 4;

/// The scales and biases of one matrix as a palette and indices.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Palette {
    /// Bits per index.
    pub width: u8,
    /// The entries, `[2^width, 2]` values of the scales' type.
    pub palette: Vec<u8>,
    /// The packed indices, then [`PADDING`] bytes.
    pub indices: Vec<u8>,
}

impl Palette {
    /// The palette of `scales` and `biases`, one value each per group, of one type, of a matrix whose weight takes `weight` bytes.
    /// Fails if they differ in type or length, or if they have more distinct pairs than [`MAX_WIDTH`] bits index.
    pub fn new(scales: &TensorView<'_>, biases: &TensorView<'_>, weight: usize) -> Result<Self> {
        let dtype = scales.desc().dtype;
        if biases.desc().dtype != dtype || biases.desc().numel() != scales.desc().numel() {
            return Err(Error::mismatch(PaletteError::Pair {
                scales: scales.desc().clone(),
                biases: biases.desc().clone(),
            }));
        }
        let size = dtype.size_bytes();
        // Each pair as one key, the scale's bits above the bias's: sorting the keys orders the pairs by their bits.
        let bits = |value: &[u8]| {
            value
                .iter()
                .rev()
                .fold(0_u64, |b, &byte| b << 8 | u64::from(byte))
        };
        let keys: Vec<u64> = (scales.bytes().chunks_exact(size))
            .zip(biases.bytes().chunks_exact(size))
            .map(|(s, b)| bits(s) << 32 | bits(b))
            .collect();
        let mut distinct = keys.clone();
        distinct.sort_unstable();
        distinct.dedup();
        let width = width_for(distinct.len())?;
        let mut palette = Vec::with_capacity((1 << width) * 2 * size);
        let last = *distinct.last().unwrap_or(&0);
        for key in distinct
            .iter()
            .chain(iter::repeat_n(&last, (1 << width) - distinct.len()))
        {
            palette.extend_from_slice(&(key >> 32).to_le_bytes()[..size]);
            palette.extend_from_slice(&(key & 0xFFFF_FFFF).to_le_bytes()[..size]);
        }
        let place = |key: &u64| distinct.binary_search(key).unwrap_or(0);
        let mut indices = pack(keys.iter().map(place), keys.len(), width)?;
        indices.resize(indices_len(keys.len(), width, weight, palette.len())?, 0);
        Ok(Self {
            width,
            palette,
            indices,
        })
    }

    /// The palette's descriptor, for scales of `dtype`.
    pub fn palette_desc(dtype: DType, width: u8) -> TensorDesc {
        TensorDesc::new(dtype, [1_usize << width, 2])
    }

    /// The indices' descriptor, for `groups` groups after a weight of `weight` bytes and a palette of `palette`.
    pub fn indices_desc(
        groups: usize,
        width: u8,
        weight: usize,
        palette: usize,
    ) -> Result<TensorDesc> {
        Ok(TensorDesc::new(
            DType::U8,
            [indices_len(groups, width, weight, palette)?],
        ))
    }
}

/// The fewest bits that index `entries` distinct pairs. Fails for none, or for more than [`MAX_WIDTH`] bits index.
pub fn width_for(entries: usize) -> Result<u8> {
    let width = match entries {
        0 => return Err(Error::mismatch(PaletteError::Empty)),
        1 => 0,
        n => (n - 1).ilog2() + 1,
    };
    u8::try_from(width)
        .ok()
        .filter(|width| *width <= MAX_WIDTH)
        .ok_or_else(|| Error::capability(PaletteError::Capacity { entries }))
}

/// The width of a palette of `entries` entries: a power of two, up to `2^MAX_WIDTH`.
pub fn width_of(entries: usize) -> Result<u8> {
    let width = entries.trailing_zeros();
    if !entries.is_power_of_two() || width > u32::from(MAX_WIDTH) {
        return Err(Error::mismatch(PaletteError::Entries { entries }));
    }
    Ok(u8::try_from(width).unwrap_or(MAX_WIDTH))
}

/// Bytes of the indices of `groups` groups at `width` bits after a weight of `weight` bytes and a palette of `palette`: [`PADDING`]
/// after them, and if the weight is whole [`COPY_BLOCK`]s, as many more as end the palette and indices on a block.
pub fn indices_len(groups: usize, width: u8, weight: usize, palette: usize) -> Result<usize> {
    let least = packed_len(groups, width)?;
    if !weight.is_multiple_of(COPY_BLOCK) {
        return Ok(least);
    }
    // The indices start where the record places them: after the palette, at a multiple of `RECORD_ALIGN`.
    let palette = palette.next_multiple_of(RECORD_ALIGN);
    Ok((palette + least).next_multiple_of(COPY_BLOCK) - palette)
}

/// Bytes of `groups` indices of `width` bits, packed, then [`PADDING`].
pub fn packed_len(groups: usize, width: u8) -> Result<usize> {
    groups
        .checked_mul(usize::from(width))
        .and_then(|bits| bits.div_ceil(8).checked_add(PADDING))
        .ok_or_else(|| Error::mismatch(PaletteError::Size { groups, width }))
}

/// The index that starts at bit `bit` of `indices`, `width` bits wide.
///
/// # Panics
///
/// If `indices` doesn't hold [`PADDING`] bytes from the byte the index starts in.
pub fn index(indices: &[u8], bit: usize, width: u8) -> usize {
    let at = bit / 8;
    let word = u32::from_le_bytes([
        indices[at],
        indices[at + 1],
        indices[at + 2],
        indices[at + 3],
    ]);
    let mask = (1_u32 << width) - 1;
    ((word >> (bit % 8)) & mask) as usize
}

/// `count` indices of `width` bits, packed low bits first, then [`PADDING`] bytes. Fails if one doesn't fit its width, or `values`
/// holds other than `count`.
pub fn pack(values: impl IntoIterator<Item = usize>, count: usize, width: u8) -> Result<Vec<u8>> {
    let mut indices = vec![0_u8; packed_len(count, width)?];
    let mut packed = 0;
    for (at, value) in values.into_iter().enumerate() {
        if at >= count || value >> width != 0 {
            return Err(Error::mismatch(PaletteError::Index {
                at,
                value,
                count,
                width,
            }));
        }
        let bit = at * usize::from(width);
        for i in 0..usize::from(width) {
            if value >> i & 1 == 1 {
                indices[(bit + i) / 8] |= 1 << ((bit + i) % 8);
            }
        }
        packed += 1;
    }
    if packed != count {
        return Err(Error::mismatch(PaletteError::Count { packed, count }));
    }
    Ok(indices)
}

/// The width of the palette that `palette` describes, whose `indices` hold `groups` indices from bit `offset`. Fails unless the palette
/// is `[2^width, 2]` of a float type, `width` at most [`MAX_WIDTH`], and the indices are one-dimensional `U8` that hold every index
/// as [`check_indices`] says: so that no index reads outside the palette or the indices.
pub fn checked(
    palette: &TensorDesc,
    indices: &TensorDesc,
    offset: usize,
    groups: usize,
) -> Result<u8> {
    let (&[entries, 2], DType::F32 | DType::F16 | DType::BF16) =
        (palette.shape.as_slice(), palette.dtype)
    else {
        return Err(Error::mismatch(PaletteError::Pairs {
            palette: palette.clone(),
        }));
    };
    let width = width_of(entries)?;
    let (&[len], DType::U8) = (indices.shape.as_slice(), indices.dtype) else {
        return Err(Error::mismatch(PaletteError::Indices {
            indices: indices.clone(),
        }));
    };
    check_indices(len, offset, groups, width)?;
    Ok(width)
}

/// Fails unless `len` bytes hold `groups` indices of `width` bits from bit `offset`, each with the [`PADDING`] bytes read from the byte
/// it starts in.
pub fn check_indices(len: usize, offset: usize, groups: usize, width: u8) -> Result<()> {
    let last = groups
        .saturating_sub(1)
        .checked_mul(usize::from(width))
        .and_then(|bits| bits.checked_add(offset));
    match last {
        Some(last) if groups == 0 || last / 8 + PADDING <= len => Ok(()),
        _ => Err(Error::mismatch(PaletteError::Range {
            groups,
            width,
            offset,
            len,
        })),
    }
}

/// Every group's scale, then every group's bias, in order, from a palette and indices whose first index starts at bit `offset`: the
/// palette's values, their bits as they are.
pub fn decode(
    palette: &TensorView<'_>,
    indices: &[u8],
    offset: usize,
    groups: usize,
) -> Result<[Vec<u8>; 2]> {
    let held = TensorDesc::new(DType::U8, [indices.len()]);
    let width = checked(palette.desc(), &held, offset, groups)?;
    let size = palette.desc().dtype.size_bytes();
    let entries = palette.bytes();
    let (mut scales, mut biases) = (
        Vec::with_capacity(groups * size),
        Vec::with_capacity(groups * size),
    );
    for group in 0..groups {
        let at = index(indices, offset + group * usize::from(width), width);
        let entry = &entries[2 * at * size..][..2 * size];
        scales.extend_from_slice(&entry[..size]);
        biases.extend_from_slice(&entry[size..]);
    }
    Ok([scales, biases])
}
