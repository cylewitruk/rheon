//! MLX affine quantization.
//!
//! A weight matrix of `rows × cols` is stored as three tensors:
//!
//! - `weight`: `u32` words, `rows × cols × bits / 32`, each word packing `32 / bits` values, low bits first;
//! - `scales` and `biases`: one value per group of `group_size` consecutive elements of a row, `rows × cols /
//!   group_size`, both in the same float type.
//!
//! An element dequantizes to `scale × q + bias`. A stack of matrices (one per expert) adds a leading dimension
//! to all three tensors; [`AffineWeight::expert`] selects one. This crate validates that layout and gives the
//! CPU reference its arithmetic; the Metal backend runs MLX's own kernels on the same bytes.

#![forbid(unsafe_code)]

pub mod palette;

use std::{borrow::Cow, collections::BTreeMap, iter, ops::Range};

use half::bf16;

use rheon_core::{
    DType, Dense, DenseLayout, DenseMatrix, DenseTensors, Encoded, Encoding, Error, HostMatrix,
    Layout, PLAIN, QuantFormat, Result, TensorDesc, TensorSource, TensorView, escaped,
    unknown_encoding,
};

use crate::palette::Palette;
use serde::Deserialize;

/// The MLX affine format, as an op-family parameter: how one checkpoint quantizes its matrices.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
#[serde(try_from = "BTreeMap<String, Entry>")]
pub struct Affine {
    /// Parameters of the matrices without an entry of their own. `None` leaves them unquantized.
    pub default: Option<AffineParams>,
    /// Parameters of individual matrices, by name.
    pub overrides: BTreeMap<String, Option<AffineParams>>,
}

/// One entry of a config's quantization block.
#[derive(Deserialize)]
#[serde(untagged)]
enum Entry {
    /// Whether a matrix is quantized, by the defaults if so.
    Flag(bool),
    Number(u64),
    Text(String),
    Matrix {
        bits: u64,
        group_size: u64,
        #[serde(default)]
        mode: Option<String>,
    },
}

/// Reads a config's quantization block: `bits`, `group_size` and `mode`, then entries for individual matrices, by the
/// name of their tensors without the last part: their own parameters, or `false` if they aren't quantized.
impl TryFrom<BTreeMap<String, Entry>> for Affine {
    type Error = Error;

    fn try_from(block: BTreeMap<String, Entry>) -> Result<Self> {
        let affine = |name: &str, mode: Option<&str>| match mode {
            None | Some("affine") => Ok(()),
            Some(mode) => Err(Error::InvalidConfig(format!(
                "{name} is in mode {mode}, not affine"
            ))),
        };
        let params = |name: &str, bits: u64, group: u64| {
            u8::try_from(bits)
                .ok()
                .zip(usize::try_from(group).ok())
                .and_then(|(bits, group)| AffineParams::new(bits, group).ok())
                .ok_or_else(|| {
                    Error::InvalidConfig(format!("{name} has {bits} bits in groups of {group}"))
                })
        };
        let (mut bits, mut group) = (None, None);
        let mut overrides = BTreeMap::new();
        for (name, entry) in block {
            match (name.as_str(), entry) {
                ("bits", Entry::Number(n)) => bits = Some(n),
                ("group_size", Entry::Number(n)) => group = Some(n),
                ("mode", Entry::Text(mode)) => affine("the default", Some(&mode))?,
                (_, Entry::Flag(true)) => {}
                (_, Entry::Flag(false)) => {
                    overrides.insert(name, None);
                }
                (
                    _,
                    Entry::Matrix {
                        bits,
                        group_size,
                        mode,
                    },
                ) => {
                    affine(&name, mode.as_deref())?;
                    let params = params(&name, bits, group_size)?;
                    overrides.insert(name, Some(params));
                }
                (_, Entry::Number(_) | Entry::Text(_)) => {
                    return Err(Error::InvalidConfig(format!("quantization entry {name}")));
                }
            }
        }
        let default = match (bits, group) {
            (Some(bits), Some(group)) => params("the default", bits, group)?,
            _ => {
                return Err(Error::InvalidConfig(
                    "quantization without bits and group_size".into(),
                ));
            }
        };
        Ok(Self {
            default: Some(default),
            overrides,
        })
    }
}

impl Affine {
    /// The parameters of the matrix `name`, stored under `stored`: its own override, if it has one (`None` included), else that of
    /// `stored`, else the default.
    pub fn params(&self, name: &str, stored: &str) -> Option<AffineParams> {
        (self.overrides.get(name))
            .or_else(|| self.overrides.get(stored))
            .copied()
            .unwrap_or(self.default)
    }
}

impl QuantFormat for Affine {
    const NAME: &'static str = "mlx-affine";
    type Layout = AffineLayout;
    type Tensors<'a> = AffineTensors<'a>;

    fn unquantized(matrix: DenseMatrix<'_>) -> AffineTensors<'_> {
        AffineTensors::Dense(matrix.into())
    }

    fn part_names(layout: &AffineLayout, name: &str) -> Vec<String> {
        match layout {
            AffineLayout::Dense(layout) => Dense::part_names(layout, name),
            AffineLayout::Quantized { .. } => ["weight", "scales", "biases"]
                .map(|part| format!("{name}.{part}"))
                .into(),
            AffineLayout::Paletted { .. } => ["weight", "palette", "indices"]
                .map(|part| format!("{name}.{part}"))
                .into(),
        }
    }

    /// Its parameters are the override for `name`, else that for the name the source stores it under, else the default.
    fn matrix<'a>(&self, source: &'a impl TensorSource, name: &str) -> Result<AffineTensors<'a>> {
        match self.params(name, &source.stored(name)) {
            None => Ok(AffineTensors::Dense(Dense.matrix(source, name)?)),
            Some(params) if source.tensor(&format!("{name}.palette")).is_some() => {
                let part = |part| source.require(&format!("{name}.{part}"));
                let (weight, palette, indices) =
                    (part("weight")?, part("palette")?, part("indices")?);
                let shape = params.shape_paletted(weight.desc(), palette.desc(), indices.desc())?;
                Ok(AffineTensors::Paletted {
                    shape,
                    weight,
                    palette,
                    indices,
                    offset: 0,
                    params,
                })
            }
            Some(params) => {
                let part = |part| source.require(&format!("{name}.{part}"));
                let (weight, scales, biases) = (part("weight")?, part("scales")?, part("biases")?);
                let shape = params.shape(weight.desc(), scales.desc(), biases.desc())?;
                Ok(AffineTensors::Quantized {
                    shape,
                    weight,
                    scales,
                    biases,
                    params,
                })
            }
        }
    }

    type Encoding = AffineEncoding;

    /// [`PLAIN`], [`palette::ENCODING`] and [`escaped::ENCODING`].
    fn encoding(name: &str) -> Result<AffineEncoding> {
        match name {
            PLAIN => Ok(AffineEncoding::Plain),
            palette::ENCODING => Ok(AffineEncoding::Paletted),
            escaped::ENCODING => Ok(AffineEncoding::Escaped),
            _ => Err(unknown_encoding::<Self>(name)),
        }
    }
}

/// How one matrix of a checkpoint with [`Affine`] weights is stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AffineLayout {
    /// Quantized: packed values, then scales, then biases.
    Quantized {
        /// Bits and group size.
        params: AffineParams,
        /// Type of the scales and biases.
        scales: DType,
    },
    /// Quantized, its scales and biases as a [palette](palette): packed values, then the palette, then the indices.
    Paletted {
        /// Bits and group size.
        params: AffineParams,
        /// Type of the scales and biases.
        scales: DType,
        /// Bits per index.
        width: u8,
    },
    /// Left unquantized.
    Dense(DenseLayout),
}

impl Layout for AffineLayout {
    fn parts(&self, rows: usize, cols: usize) -> Result<Vec<TensorDesc>> {
        match self {
            Self::Dense(layout) => layout.parts(rows, cols),
            Self::Quantized { params, scales } => {
                if !cols.is_multiple_of(params.group_size) {
                    return Err(Error::Shape(format!(
                        "{cols} columns aren't whole groups of {}",
                        params.group_size
                    )));
                }
                let groups = TensorDesc::new(*scales, [rows, cols / params.group_size]);
                let words = TensorDesc::new(DType::U32, [rows, cols / params.per_word()]);
                Ok(vec![words, groups.clone(), groups])
            }
            Self::Paletted {
                params,
                scales,
                width,
            } => {
                if !cols.is_multiple_of(params.group_size) {
                    return Err(Error::Shape(format!(
                        "{cols} columns aren't whole groups of {}",
                        params.group_size
                    )));
                }
                let groups = rows
                    .checked_mul(cols / params.group_size)
                    .ok_or_else(|| Error::Shape(format!("{rows} × {cols}")))?;
                let words = TensorDesc::new(DType::U32, [rows, cols / params.per_word()]);
                let palette = Palette::palette_desc(*scales, *width);
                let indices =
                    Palette::indices_desc(groups, *width, words.byte_len(), palette.byte_len())?;
                Ok(vec![words, palette, indices])
            }
        }
    }

    fn quantized(&self) -> bool {
        matches!(self, Self::Quantized { .. } | Self::Paletted { .. })
    }

    /// Values, scales and biases are each by row; a palette is the whole matrix's.
    fn row_wise(&self) -> bool {
        match self {
            Self::Paletted { .. } => false,
            Self::Quantized { .. } => true,
            Self::Dense(layout) => layout.row_wise(),
        }
    }

    fn encoding(&self) -> Option<&'static str> {
        match self {
            Self::Paletted { .. } => Some(palette::ENCODING),
            Self::Quantized { .. } => None,
            Self::Dense(layout) => layout.encoding(),
        }
    }

    /// A paletted matrix decodes to a quantized one of the same parameters and scales; an unquantized one as its layout does.
    fn decoded(&self) -> Option<Self> {
        match *self {
            Self::Paletted { params, scales, .. } => Some(Self::Quantized { params, scales }),
            Self::Quantized { .. } => None,
            Self::Dense(layout) => layout.decoded().map(Self::Dense),
        }
    }
}

/// The encodings of affine matrices that copies name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AffineEncoding {
    /// Every matrix as it is: [`PLAIN`].
    Plain,
    /// Quantized matrices with palettes, as [`Paletting`]: [`palette::ENCODING`].
    Paletted,
    /// Unquantized `bf16` matrices [escaped](rheon_core::escaped): [`escaped::ENCODING`].
    Escaped,
}

impl Encoding<Affine> for AffineEncoding {
    fn keeps(&self) -> bool {
        *self == Self::Plain
    }

    fn encode(
        &self,
        layout: &AffineLayout,
        shape: [usize; 2],
        parts: &[TensorView<'_>],
    ) -> Result<Option<Encoded<AffineLayout>>> {
        match self {
            Self::Plain => Ok(None),
            Self::Paletted => Paletting.encode(layout, shape, parts),
            Self::Escaped => {
                let AffineLayout::Dense(layout) = layout else {
                    return Ok(None);
                };
                let escaped = rheon_core::escape(layout, shape, parts)?;
                Ok(escaped.map(|(layout, parts)| (AffineLayout::Dense(layout), parts)))
            }
        }
    }
}

/// Quantized matrices stored with their scales and biases as a [palette](palette), as a copy may store them; others as they are.
#[derive(Clone, Copy, Debug, Default)]
pub struct Paletting;

impl Encoding<Affine> for Paletting {
    /// Fails for a matrix with more distinct pairs than [`palette::MAX_WIDTH`] bits index.
    fn encode(
        &self,
        layout: &AffineLayout,
        _: [usize; 2],
        parts: &[TensorView<'_>],
    ) -> Result<Option<Encoded<AffineLayout>>> {
        let (AffineLayout::Quantized { params, scales }, [weight, scale, bias]) = (layout, parts)
        else {
            return Ok(None);
        };
        let palette = Palette::new(scale, bias, weight.bytes().len())?;
        let layout = AffineLayout::Paletted {
            params: *params,
            scales: *scales,
            width: palette.width,
        };
        Ok(Some((
            layout,
            vec![weight.bytes().to_vec(), palette.palette, palette.indices],
        )))
    }
}

/// The host tensors of one matrix in a checkpoint with [`Affine`] weights.
#[derive(Clone, Debug)]
pub enum AffineTensors<'a> {
    /// Quantized: the three tensors fit each other and `params`.
    Quantized {
        /// Rows and columns of the matrix.
        shape: [usize; 2],
        /// Packed values.
        weight: TensorView<'a>,
        /// Scale of each group.
        scales: TensorView<'a>,
        /// Bias of each group.
        biases: TensorView<'a>,
        /// The layout's parameters.
        params: AffineParams,
    },
    /// Quantized, with a [palette](palette): the three tensors fit each other and `params`.
    Paletted {
        /// Rows and columns of the matrix.
        shape: [usize; 2],
        /// Packed values.
        weight: TensorView<'a>,
        /// The palette, `[2^width, 2]`.
        palette: TensorView<'a>,
        /// The indices, of the whole matrix these rows are of.
        indices: TensorView<'a>,
        /// The bit of `indices` that the first row's first index starts at.
        offset: usize,
        /// The layout's parameters.
        params: AffineParams,
    },
    /// Left unquantized: plain or escaped.
    Dense(DenseTensors<'a>),
}

impl<'a> AffineTensors<'a> {
    /// The matrix in its plain layout, if it is paletted: [`decode`](palette::decode)d from the rows' first index on. `None` for others.
    pub fn decoded(&self) -> Result<Option<Decoded<'a>>> {
        let Self::Paletted {
            shape,
            weight,
            palette,
            indices,
            offset,
            params,
        } = self
        else {
            return Ok(None);
        };
        let groups = shape[0] * (shape[1] / params.group_size);
        let [scales, biases] = palette::decode(palette, indices.bytes(), *offset, groups)?;
        Ok(Some(Decoded {
            shape: *shape,
            weight: weight.clone(),
            groups: TensorDesc::new(
                palette.desc().dtype,
                [shape[0], shape[1] / params.group_size],
            ),
            scales,
            biases,
            params: *params,
        }))
    }
}

/// A paletted matrix decoded: its weight as it is, and a scale and a bias per group, the palette's bits.
#[derive(Clone, Debug)]
pub struct Decoded<'a> {
    shape: [usize; 2],
    weight: TensorView<'a>,
    groups: TensorDesc,
    scales: Vec<u8>,
    biases: Vec<u8>,
    params: AffineParams,
}

impl Decoded<'_> {
    /// Its scales and biases, `[rows, cols / group_size]` each.
    pub fn groups(&self) -> Result<[TensorView<'_>; 2]> {
        Ok([
            TensorView::new(self.groups.clone(), &self.scales)?,
            TensorView::new(self.groups.clone(), &self.biases)?,
        ])
    }

    /// Its tensors, quantized.
    pub fn tensors(&self) -> Result<AffineTensors<'_>> {
        let [scales, biases] = self.groups()?;
        Ok(AffineTensors::Quantized {
            shape: self.shape,
            weight: self.weight.clone(),
            scales,
            biases,
            params: self.params,
        })
    }
}

impl HostMatrix for AffineTensors<'_> {
    type Layout = AffineLayout;

    fn layout(&self) -> AffineLayout {
        match self {
            Self::Quantized { scales, params, .. } => AffineLayout::Quantized {
                params: *params,
                scales: scales.desc().dtype,
            },
            Self::Paletted {
                palette, params, ..
            } => AffineLayout::Paletted {
                params: *params,
                scales: palette.desc().dtype,
                width: palette::width_of(palette.desc().shape[0]).unwrap_or(0),
            },
            Self::Dense(matrix) => AffineLayout::Dense(matrix.layout()),
        }
    }

    fn shape(&self) -> [usize; 2] {
        match self {
            Self::Quantized { shape, .. } | Self::Paletted { shape, .. } => *shape,
            Self::Dense(matrix) => matrix.shape(),
        }
    }

    fn rows(&self, range: Range<usize>) -> Result<Self> {
        Ok(match self {
            Self::Quantized {
                shape,
                weight,
                scales,
                biases,
                params,
            } => Self::Quantized {
                shape: [range.len(), shape[1]],
                weight: weight.slice(range.clone())?,
                scales: scales.slice(range.clone())?,
                biases: biases.slice(range)?,
                params: *params,
            },
            Self::Paletted {
                shape,
                weight,
                palette,
                indices,
                offset,
                params,
            } => {
                let width = palette::width_of(palette.desc().shape[0])?;
                let per_row = shape[1] / params.group_size * usize::from(width);
                Self::Paletted {
                    shape: [range.len(), shape[1]],
                    weight: weight.slice(range.clone())?,
                    palette: palette.clone(),
                    indices: indices.clone(),
                    offset: offset + range.start * per_row,
                    params: *params,
                }
            }
            Self::Dense(matrix) => Self::Dense(matrix.rows(range)?),
        })
    }

    fn values(&self) -> Result<Vec<f32>> {
        match self {
            Self::Quantized {
                weight,
                scales,
                biases,
                params,
                ..
            } => Ok(AffineWeight::new(weight, scales, biases, *params)?.dequantize()),
            Self::Paletted {
                weight,
                palette,
                indices,
                offset,
                params,
                ..
            } => Ok(
                AffineWeight::paletted(weight, palette, indices, *offset, *params)?.dequantize(),
            ),
            Self::Dense(matrix) => matrix.values(),
        }
    }
}

/// Bits per element and elements per group, restricted to layouts this crate reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AffineParams {
    bits: u8,
    group_size: usize,
}

impl AffineParams {
    /// `bits` must be 1, 2, 4 or 8, and `group_size` 32, 64 or 128. MLX also has 3, 5 and 6 bits, whose values
    /// straddle words; they aren't supported yet.
    pub fn new(bits: u8, group_size: usize) -> Result<Self> {
        if !matches!(bits, 1 | 2 | 4 | 8) {
            return Err(Error::Unsupported(
                "MLX affine quantization with other than 1, 2, 4 or 8 bits",
            ));
        }
        if !matches!(group_size, 32 | 64 | 128) {
            return Err(Error::Unsupported(
                "MLX affine quantization with group size other than 32, 64 or 128",
            ));
        }
        Ok(Self { bits, group_size })
    }

    /// Bits per quantized element.
    pub const fn bits(self) -> u8 {
        self.bits
    }

    /// Consecutive elements of a row that share a scale and a bias.
    pub const fn group_size(self) -> usize {
        self.group_size
    }

    /// Rows and columns of the matrix that tensors with these descriptors hold. Fails unless they fit each other.
    pub fn shape(
        self,
        weight: &TensorDesc,
        scales: &TensorDesc,
        biases: &TensorDesc,
    ) -> Result<[usize; 2]> {
        let (DType::U32, &[rows, words]) = (weight.dtype, weight.shape.as_slice()) else {
            return Err(Error::Shape(format!(
                "quantized weight must be U32 [rows, words], not {weight:?}"
            )));
        };
        let cols = words
            .checked_mul(self.per_word())
            .filter(|cols| cols.is_multiple_of(self.group_size))
            .ok_or_else(|| {
                Error::Shape(format!(
                    "{words} words per row aren't whole groups of {}",
                    self.group_size
                ))
            })?;
        if rows == 0 || cols == 0 {
            return Err(Error::Shape(format!(
                "quantized weight {:?} is empty",
                weight.shape
            )));
        }
        let groups = [rows, cols / self.group_size];
        for (what, desc) in [("scales", scales), ("biases", biases)] {
            if desc.shape != groups {
                return Err(Error::Shape(format!(
                    "{what} must be {groups:?}, not {:?}",
                    desc.shape
                )));
            }
            if !matches!(desc.dtype, DType::F32 | DType::F16 | DType::BF16) {
                return Err(Error::Shape(format!("{what} of type {:?}", desc.dtype)));
            }
        }
        if scales.dtype != biases.dtype {
            return Err(Error::Shape(format!(
                "scales are {:?} but biases are {:?}",
                scales.dtype, biases.dtype
            )));
        }
        Ok([rows, cols])
    }

    /// Rows and columns of the matrix that a weight, a palette and its indices with these descriptors hold. Fails unless they fit
    /// each other: the palette `[2^width, 2]` of a float type, the indices `U8` of exactly the length a whole matrix's take.
    pub fn shape_paletted(
        self,
        weight: &TensorDesc,
        palette: &TensorDesc,
        indices: &TensorDesc,
    ) -> Result<[usize; 2]> {
        let &[entries, 2] = palette.shape.as_slice() else {
            return Err(Error::Shape(format!(
                "a palette must be [entries, 2], not {palette:?}"
            )));
        };
        if !matches!(palette.dtype, DType::F32 | DType::F16 | DType::BF16) {
            return Err(Error::Shape(format!(
                "a palette of type {:?}",
                palette.dtype
            )));
        }
        let width = palette::width_of(entries)?;
        let groups = TensorDesc::new(palette.dtype, [1, 1]);
        let [rows, cols] = (self.with_groups(weight, &groups))?;
        let groups = rows * (cols / self.group_size);
        let expected = Palette::indices_desc(groups, width, weight.byte_len(), palette.byte_len())?;
        if *indices != expected {
            return Err(Error::Shape(format!(
                "indices must be {expected:?}, not {indices:?}"
            )));
        }
        Ok([rows, cols])
    }

    /// Rows and columns of the matrix that a weight with this descriptor holds, its groups' tensors aside.
    fn with_groups(self, weight: &TensorDesc, groups: &TensorDesc) -> Result<[usize; 2]> {
        let rows = weight.shape.first().copied().unwrap_or(0);
        let words = weight.shape.get(1).copied().unwrap_or(0);
        let cols = words * self.per_word();
        let per_row = if cols.is_multiple_of(self.group_size) {
            cols / self.group_size
        } else {
            0
        };
        let groups = TensorDesc::new(groups.dtype, [rows, per_row]);
        self.shape(weight, &groups, &groups)
    }

    /// Quantizes `values`, a row-major matrix of `cols` columns, to this format with `bf16` scales and biases: each group's least
    /// value, rounded, is its bias, and the rest of its range over the largest level, rounded, its scale; each value takes the
    /// nearest level of those. MLX's format, not its quantizer's bytes. Fails unless rows are whole groups.
    pub fn quantize(self, values: &[f32], cols: usize) -> Result<Quantized> {
        if cols == 0 || !cols.is_multiple_of(self.group_size) || !values.len().is_multiple_of(cols)
        {
            return Err(Error::Shape(format!(
                "{} values in rows of {cols}, in groups of {}",
                values.len(),
                self.group_size
            )));
        }
        let top = f32::from(u8::try_from(self.mask()).unwrap_or(u8::MAX));
        let groups = values.len() / self.group_size;
        let mut out = Quantized {
            weight: Vec::with_capacity(values.len() / self.per_word()),
            scales: Vec::with_capacity(groups),
            biases: Vec::with_capacity(groups),
        };
        for group in values.chunks_exact(self.group_size) {
            let least = group.iter().copied().fold(f32::INFINITY, f32::min);
            let most = group.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let bias = bf16::from_f32(least);
            let scale = bf16::from_f32((most - bias.to_f32()).max(0.0) / top);
            let (b, s) = (bias.to_f32(), scale.to_f32());
            let level = |v: f32| {
                let q = if s > 0.0 { ((v - b) / s).round() } else { 0.0 };
                // Clamped to the levels, so the conversion is exact.
                #[expect(
                    clippy::cast_possible_truncation,
                    clippy::cast_sign_loss,
                    reason = "clamped"
                )]
                let q = q.clamp(0.0, top) as u32;
                q
            };
            for word in group.chunks_exact(self.per_word()) {
                let packed = (word.iter().enumerate()).fold(0_u32, |w, (i, &v)| {
                    w | level(v) << (i * usize::from(self.bits))
                });
                out.weight.push(packed);
            }
            out.scales.push(scale);
            out.biases.push(bias);
        }
        Ok(out)
    }

    /// Elements packed in one `u32` word.
    const fn per_word(self) -> usize {
        32 / self.bits as usize
    }

    const fn mask(self) -> u32 {
        (1 << self.bits) - 1
    }
}

/// A matrix that [`AffineParams::quantize`] quantized: its packed words, and each group's scale and bias, row-major as MLX stores them.
#[derive(Clone, Debug, PartialEq)]
pub struct Quantized {
    /// Packed values, low bits first.
    pub weight: Vec<u32>,
    /// Each group's scale.
    pub scales: Vec<bf16>,
    /// Each group's bias.
    pub biases: Vec<bf16>,
}

/// A quantized weight matrix borrowed from its tensors, with scales and biases decoded to `f32`.
#[derive(Clone, Debug)]
pub struct AffineWeight<'a> {
    packed: Cow<'a, [u8]>,
    scale_dtype: DType,
    scales: Vec<f32>,
    biases: Vec<f32>,
    rows: usize,
    cols: usize,
    params: AffineParams,
}

impl<'a> AffineWeight<'a> {
    /// Checks the three tensors of one matrix against each other and `params`.
    pub fn new(
        weight: &TensorView<'a>,
        scales: &TensorView<'_>,
        biases: &TensorView<'_>,
        params: AffineParams,
    ) -> Result<Self> {
        let [rows, cols] = params.shape(weight.desc(), scales.desc(), biases.desc())?;
        Ok(Self {
            packed: Cow::Borrowed(weight.bytes()),
            scale_dtype: scales.desc().dtype,
            scales: scales.to_f32s()?,
            biases: biases.to_f32s()?,
            rows,
            cols,
            params,
        })
    }

    /// Checks a weight, a palette and its indices against each other and `params`, the first index at bit `offset` of `indices`
    /// (which may hold more rows' than these), and [decodes](AffineTensors::decoded) them: the same matrix as quantized.
    pub fn paletted(
        weight: &TensorView<'a>,
        palette: &TensorView<'_>,
        indices: &TensorView<'_>,
        offset: usize,
        params: AffineParams,
    ) -> Result<Self> {
        let groups = TensorDesc::new(palette.desc().dtype, [1, 1]);
        let shape = params.with_groups(weight.desc(), &groups)?;
        let groups = shape[0] * (shape[1] / params.group_size);
        palette::checked(palette.desc(), indices.desc(), offset, groups)?;
        let tensors = AffineTensors::Paletted {
            shape,
            weight: weight.clone(),
            palette: palette.clone(),
            indices: indices.clone(),
            offset,
            params,
        };
        let decoded = tensors
            .decoded()?
            .ok_or_else(|| Error::Shape("a paletted matrix".into()))?;
        let [scales, biases] = decoded.groups()?;
        Self::new(weight, &scales, &biases, params)
    }

    /// The same matrix, owning its packed values.
    pub fn into_owned(self) -> AffineWeight<'static> {
        AffineWeight {
            packed: Cow::Owned(self.packed.into_owned()),
            scale_dtype: self.scale_dtype,
            scales: self.scales,
            biases: self.biases,
            rows: self.rows,
            cols: self.cols,
            params: self.params,
        }
    }

    /// Matrix `expert` of a stack: all three tensors carry a leading `[experts]` dimension. Only that expert's
    /// scales and biases are decoded.
    pub fn expert(
        weight: &TensorView<'a>,
        scales: &TensorView<'_>,
        biases: &TensorView<'_>,
        params: AffineParams,
        expert: usize,
    ) -> Result<Self> {
        let experts = |view: &TensorView<'_>| view.desc().shape.first().copied();
        if experts(scales) != experts(weight) || experts(biases) != experts(weight) {
            return Err(Error::Shape(format!(
                "stacks of different sizes: weight {:?}, scales {:?}, biases {:?}",
                weight.desc().shape,
                scales.desc().shape,
                biases.desc().shape
            )));
        }
        Self::new(
            &weight.index(expert)?,
            &scales.index(expert)?,
            &biases.index(expert)?,
            params,
        )
    }

    /// Output rows.
    pub const fn rows(&self) -> usize {
        self.rows
    }

    /// Input columns.
    pub const fn cols(&self) -> usize {
        self.cols
    }

    /// The layout's parameters.
    pub const fn params(&self) -> AffineParams {
        self.params
    }

    /// The quantized values of row `row`, in order.
    fn quantized_row(&self, row: usize) -> impl Iterator<Item = f32> {
        let params = self.params;
        let row_bytes = self.cols / params.per_word() * 4;
        self.packed[row * row_bytes..(row + 1) * row_bytes]
            .as_chunks()
            .0
            .iter()
            .flat_map(move |&b| {
                let word = u32::from_le_bytes(b);
                (0..params.per_word()).map(move |i| {
                    let q = (word >> (i * usize::from(params.bits))) & params.mask();
                    // At most 8 bits, so the conversion is exact.
                    #[expect(clippy::cast_precision_loss, reason = "at most 8 bits")]
                    let q = q as f32;
                    q
                })
            })
    }

    /// The scale and bias of each group of row `row`, in order.
    fn groups(&self, row: usize) -> impl Iterator<Item = (f32, f32)> {
        let n = self.cols / self.params.group_size;
        let range = row * n..(row + 1) * n;
        self.scales[range.clone()]
            .iter()
            .copied()
            .zip(self.biases[range].iter().copied())
    }

    /// Row `row`, dequantized as an embedding: each element is an `f32` fused multiply-add of scale, value and bias,
    /// rounded to the scales' own type, or kept in `f32` if that is `f16`. The fixtures of MLX's GPU answers pin it.
    ///
    /// # Panics
    ///
    /// If there is no such row.
    pub fn embedding(&self, row: usize) -> Vec<f32> {
        let round = |v: f32| match self.scale_dtype {
            DType::BF16 => bf16::from_f32(v).to_f32(),
            _ => v,
        };
        self.elements(row)
            .map(|(q, scale, bias)| round(scale.mul_add(q, bias)))
            .collect()
    }

    /// Row `row`, dequantized in `f32`.
    fn dequantized_row(&self, row: usize) -> impl Iterator<Item = f32> {
        self.elements(row).map(|(q, scale, bias)| scale * q + bias)
    }

    /// The quantized value, scale and bias of each element of row `row`.
    fn elements(&self, row: usize) -> impl Iterator<Item = (f32, f32, f32)> {
        let groups = self.groups(row);
        let repeated = groups.flat_map(|g| iter::repeat_n(g, self.params.group_size));
        self.quantized_row(row)
            .zip(repeated)
            .map(|(q, (scale, bias))| (q, scale, bias))
    }

    /// `x · W`, in `f32`: each output sums its column over the rows.
    pub fn vecmat(&self, x: &[f32]) -> Result<Vec<f32>> {
        self.check_outputs(x)?;
        Ok(self.sum_rows(x.iter().copied(), |row| self.dequantized_row(row)))
    }

    /// `x · W` for a row of `bf16` values, with the weights of [`matvec_rounded`](Self::matvec_rounded): MLX's GPU kernels
    /// use them for 4 rows or more. The same limits apply. 4 and 8 bits in groups of 64 have been compared with MLX.
    pub fn vecmat_rounded(&self, x: &[bf16]) -> Result<Vec<f32>> {
        let x: Vec<f32> = x.iter().map(|x| x.to_f32()).collect();
        self.vecmat_rounded_weights(&x)
    }

    /// `x · W`, in `f32`, with the weights of [`matvec_rounded`](Self::matvec_rounded): each output sums its column over the rows.
    pub fn vecmat_rounded_weights(&self, x: &[f32]) -> Result<Vec<f32>> {
        self.check_outputs(x)?;
        self.check_rounded()?;
        Ok(self.sum_rows(x.iter().copied(), |row| self.embedding(row)))
    }

    /// The sum of the rows that `row` gives, each times its value of `x`, in `f32` and in order.
    fn sum_rows<W: IntoIterator<Item = f32>>(
        &self,
        x: impl Iterator<Item = f32>,
        row: impl Fn(usize) -> W,
    ) -> Vec<f32> {
        let mut out = vec![0.0_f32; self.cols];
        for (at, x) in x.enumerate() {
            for (o, w) in out.iter_mut().zip(row(at)) {
                *o += x * w;
            }
        }
        out
    }

    /// The whole matrix, dequantized, row-major.
    pub fn dequantize(&self) -> Vec<f32> {
        (0..self.rows)
            .flat_map(|row| self.dequantized_row(row))
            .collect()
    }

    /// `W · x`, factored per group as MLX's quantized matrix-vector kernel does: `scale × Σ q·x + bias × Σ x`.
    /// Summation order within a group isn't MLX's, so results match the GPU within tolerance, not bitwise.
    pub fn matvec(&self, x: &[f32]) -> Result<Vec<f32>> {
        self.check_inputs(x)?;
        Ok((0..self.rows)
            .map(|row| {
                let mut q = self.quantized_row(row);
                x.chunks_exact(self.params.group_size)
                    .zip(self.groups(row))
                    .map(|(xs, (scale, bias))| {
                        let qx: f32 = xs.iter().zip(q.by_ref()).map(|(x, q)| q * x).sum();
                        scale * qx + bias * xs.iter().sum::<f32>()
                    })
                    .sum()
            })
            .collect())
    }

    /// `W · x` for a row of `bf16` values, with each weight first rounded to `bf16`, as MLX's GPU kernels do when they
    /// multiply many rows at once; sums are in `f32`. The weights are those of [`embedding`](Self::embedding), which has
    /// the same type here. The scales must be `bf16`: with others, the product's type isn't.
    ///
    /// It takes every layout this crate reads. Only groups of 64 have been compared with MLX, at 4 bits. The order of
    /// adding isn't MLX's, so a value next to a tie may round to the neighbouring `bf16` value.
    pub fn matvec_rounded(&self, x: &[bf16]) -> Result<Vec<f32>> {
        self.check_inputs(x)?;
        self.check_rounded()?;
        Ok((0..self.rows)
            .map(|row| {
                let weights = self.embedding(row);
                weights.iter().zip(x).map(|(w, x)| w * x.to_f32()).sum()
            })
            .collect())
    }

    /// Whether the rounded products read this matrix: its scales are `bf16`.
    pub const fn rounds(&self) -> bool {
        matches!(self.scale_dtype, DType::BF16)
    }

    fn check_rounded(&self) -> Result<()> {
        if self.rounds() {
            Ok(())
        } else {
            Err(Error::Unsupported(
                "rounded products of matrices whose scales aren't bf16",
            ))
        }
    }

    /// Checks that `x` has a value per row.
    fn check_outputs<T>(&self, x: &[T]) -> Result<()> {
        if x.len() == self.rows {
            Ok(())
        } else {
            Err(Error::Shape(format!(
                "{} inputs for {} rows",
                x.len(),
                self.rows
            )))
        }
    }

    /// Checks that `x` has a value per column.
    fn check_inputs<T>(&self, x: &[T]) -> Result<()> {
        if x.len() == self.cols {
            Ok(())
        } else {
            Err(Error::Shape(format!(
                "{} inputs for {} columns",
                x.len(),
                self.cols
            )))
        }
    }
}
