//! A matrix's scales and biases stored once each, as a palette of (scale, bias) entries, with an index into it per group.
//!
//! The palette holds `2^width` entries, `[2^width, 2]` values of the scales' type, each a scale then a bias: the matrix's distinct
//! pairs, ordered by their bits, then the last of them repeated, so that every index of `width` bits names an entry. The indices are
//! one per group, row-major, `width` bits each, low bits first, then [`PADDING`] bytes, so that any index lies in the
//! [`PADDING`] bytes read from the byte it starts in. `width` is the fewest bits that index every distinct pair: 0 for one pair.

use std::collections::BTreeMap;

use rheon_core::{DType, Error, Result, TensorDesc, TensorView};

/// The widest index: the most bits that 4 bytes hold from any bit offset.
pub const MAX_WIDTH: u8 = 25;

/// Bytes after the indices.
pub const PADDING: usize = 4;

/// A group's scale and bias, as stored.
type Pair<'a> = (&'a [u8], &'a [u8]);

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
    /// The palette of `scales` and `biases`, one value each per group, of one type. Fails if they differ in type or length, or if
    /// they have more distinct pairs than [`MAX_WIDTH`] bits index.
    pub fn new(scales: &TensorView<'_>, biases: &TensorView<'_>) -> Result<Self> {
        let dtype = scales.desc().dtype;
        if biases.desc().dtype != dtype || biases.desc().numel() != scales.desc().numel() {
            return Err(Error::Shape(format!(
                "scales {:?} and biases {:?} don't pair",
                scales.desc(),
                biases.desc()
            )));
        }
        let size = dtype.size_bytes();
        let pairs: Vec<Pair<'_>> = (scales.bytes().chunks_exact(size))
            .zip(biases.bytes().chunks_exact(size))
            .collect();
        let bits = |value: &[u8]| {
            value
                .iter()
                .rev()
                .fold(0_u64, |b, &byte| b << 8 | u64::from(byte))
        };
        let distinct: BTreeMap<(u64, u64), Pair<'_>> = pairs
            .iter()
            .map(|&(s, b)| ((bits(s), bits(b)), (s, b)))
            .collect();
        let width = width_for(distinct.len())?;
        let entries = 1_usize << width;
        let mut palette = Vec::with_capacity(entries * 2 * size);
        let mut place = BTreeMap::new();
        for (at, (key, (scale, bias))) in distinct.iter().enumerate() {
            place.insert(*key, at);
            palette.extend_from_slice(scale);
            palette.extend_from_slice(bias);
        }
        let last = palette[palette.len() - 2 * size..].to_vec();
        while palette.len() < entries * 2 * size {
            palette.extend_from_slice(&last);
        }
        let indices = pack(
            pairs.iter().map(|(s, b)| place[&(bits(s), bits(b))]),
            pairs.len(),
            width,
        )?;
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

    /// The indices' descriptor, for `groups` groups.
    pub fn indices_desc(groups: usize, width: u8) -> Result<TensorDesc> {
        Ok(TensorDesc::new(DType::U8, [indices_len(groups, width)?]))
    }
}

/// The fewest bits that index `entries` distinct pairs. Fails for none, or for more than [`MAX_WIDTH`] bits index.
pub fn width_for(entries: usize) -> Result<u8> {
    let width = match entries {
        0 => return Err(Error::Shape("a palette of no entries".into())),
        1 => 0,
        n => (n - 1).ilog2() + 1,
    };
    u8::try_from(width)
        .ok()
        .filter(|width| *width <= MAX_WIDTH)
        .ok_or(Error::Unsupported(
            "palettes of more distinct scale and bias pairs than 25 bits index",
        ))
}

/// The width of a palette of `entries` entries: a power of two, up to `2^MAX_WIDTH`.
pub fn width_of(entries: usize) -> Result<u8> {
    let width = entries.trailing_zeros();
    if !entries.is_power_of_two() || width > u32::from(MAX_WIDTH) {
        return Err(Error::Shape(format!("a palette of {entries} entries")));
    }
    Ok(u8::try_from(width).unwrap_or(MAX_WIDTH))
}

/// Bytes of the indices of `groups` groups at `width` bits, padding included.
pub fn indices_len(groups: usize, width: u8) -> Result<usize> {
    groups
        .checked_mul(usize::from(width))
        .and_then(|bits| bits.div_ceil(8).checked_add(PADDING))
        .ok_or_else(|| Error::Shape(format!("{groups} indices of {width} bits")))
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
    let mut indices = vec![0_u8; indices_len(count, width)?];
    let mut packed = 0;
    for (at, value) in values.into_iter().enumerate() {
        if at >= count || value >> width != 0 {
            return Err(Error::Shape(format!(
                "index {at}, {value}, among {count} of {width} bits"
            )));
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
        return Err(Error::Shape(format!("{packed} indices, not {count}")));
    }
    Ok(indices)
}

/// Every group's (scale, bias), in order, from a palette and indices whose first index starts at bit `offset`: as `f32`.
pub fn pairs(
    palette: &TensorView<'_>,
    indices: &[u8],
    offset: usize,
    groups: usize,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let width = width_of(palette.desc().shape.first().copied().unwrap_or(0))?;
    let values = palette.to_f32s()?;
    // The last index is read from the byte it starts in.
    let last = offset + groups.saturating_sub(1) * usize::from(width);
    if groups > 0 && last / 8 + PADDING > indices.len() {
        return Err(Error::Shape(format!(
            "{groups} indices of {width} bits from bit {offset} in {} bytes",
            indices.len()
        )));
    }
    let (mut scales, mut biases) = (Vec::with_capacity(groups), Vec::with_capacity(groups));
    for group in 0..groups {
        let at = index(indices, offset + group * usize::from(width), width);
        scales.push(values[2 * at]);
        biases.push(values[2 * at + 1]);
    }
    Ok((scales, biases))
}
