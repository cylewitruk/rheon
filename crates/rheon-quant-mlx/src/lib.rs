//! MLX affine quantization.
//!
//! A weight matrix of `rows × cols` is stored as three tensors:
//!
//! - `weight`: `u32` words, `rows × cols × bits / 32`. Each row is one stream of bits, read as a little-endian number: value `i` is
//!   bits `i · bits` to `(i + 1) · bits − 1` of it. At 1, 2, 4 and 8 bits a value stays in its word; at 3, 5 and 6 bits it may cross a
//!   byte and a word;
//! - `scales` and `biases`: one value per group of `group_size` consecutive elements of a row, `rows × cols /
//!   group_size`, both in the same float type.
//!
//! An element dequantizes to `scale × q + bias`. A stack of matrices (one per expert) adds a leading dimension
//! to all three tensors; [`AffineWeight::expert`] selects one. This crate validates that layout, quantizes to it
//! ([`AffineParams::quantize`]), encodes a matrix's distinct scale and bias pairs as a palette ([`palette`]), and gives the CPU reference its
//! arithmetic; the Metal backend runs MLX's own kernels on the same bytes, and the CUDA backend its own.

#![forbid(unsafe_code)]

pub mod fused;
pub mod palette;
#[cfg(feature = "testing")]
pub mod testing;

use std::{
    array, borrow::Cow, collections::BTreeMap, fmt, iter, num::ParseIntError, ops::Range, slice,
};

use half::bf16;

use rheon_core::{
    DType, Dense, DenseLayout, DenseMatrix, DenseTensors, Encoded, Encoding, Error, Files,
    FromFiles, HostMatrix, Layout, Numbers, PLAIN, QuantFormat, Result, TensorDesc, TensorSource,
    TensorView,
    arithmetic::{TOGETHER, dot_each, dots_into},
    escape, escaped, has_parts, part_of, unknown_encoding,
};

use crate::palette::Palette;
use serde::Deserialize;
use serde_json::{Error as JsonError, Map, Value, json};

/// MLX affine settings in a quantization block.
#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    /// Invalid quantization document.
    #[error("invalid affine document: {0}")]
    Document(#[from] JsonError),
    /// The dimensions fit their fields but the format cannot encode them.
    #[error("{} has {bits} bits in groups of {group}: {source}", .matrix.as_deref().unwrap_or("the default"))]
    Unsupported {
        /// Tensor stem, or None for defaults.
        matrix: Option<String>,
        /// Bits per value.
        bits: u8,
        /// Values per group.
        group: usize,
        /// Unsupported dimension.
        source: ParamsError,
    },
    /// The named entry uses a different quantization mode.
    #[error("{} is in mode {mode}, not affine", .matrix.as_deref().unwrap_or("the default"))]
    Mode {
        /// Tensor stem, or None for defaults.
        matrix: Option<String>,
        /// Requested quantization mode.
        mode: String,
    },
    /// The encoded parameters cannot be represented.
    #[error("{} has {bits} bits in groups of {group}", .matrix.as_deref().unwrap_or("the default"))]
    Parameters {
        /// Tensor stem, or None for defaults.
        matrix: Option<String>,
        /// Bits per value.
        bits: u64,
        /// Values per group.
        group: u64,
    },
    /// Expected a flag or a matrix description.
    #[error("quantization entry {name}")]
    Entry {
        /// Name in the input.
        name: String,
    },
    /// Incomplete defaults.
    #[error("quantization without bits and group_size ({bits:?}, {group:?})")]
    Missing {
        /// Bits per value.
        bits: Option<u64>,
        /// Values per group.
        group: Option<u64>,
    },
}

/// Affine declarations and their agreement with stored tensors.
#[derive(Debug, thiserror::Error)]
pub enum MetadataError {
    /// The parsed metadata describes an unsupported packing.
    #[error("affine settings in {from}: {source}")]
    Unsupported {
        /// Matrix or file metadata containing the declaration.
        from: String,
        /// Bits per weight.
        bits: u8,
        /// Values per group.
        group: usize,
        /// Invalid parameter.
        source: ParamsError,
    },
    /// A field cannot be parsed.
    #[error("invalid affine {name} {value:?}: {source}")]
    Number {
        /// Name in the input.
        name: &'static str,
        /// Supplied value.
        value: String,
        /// Original failure.
        source: ParseIntError,
    },
    /// Missing bit width or group size.
    #[error("affine numbers that can't be read: bits {bits:?}, group_size {group:?}")]
    MissingNumbers {
        /// Bits per value.
        bits: Option<String>,
        /// Values per group.
        group: Option<String>,
    },
    /// The declaration excludes a packed tensor.
    #[error("{name} is quantized, and said not to be{}", .stored.map_or_default(|p| format!(", with {p}")))]
    Quantized {
        /// Name in the input.
        name: String,
        /// Stored parameters.
        stored: Option<AffineParams>,
    },
    /// Declared and observed parameters differ.
    #[error("{name} is stored with {stored}, and said to have {said}")]
    Parameters {
        /// Name in the input.
        name: String,
        /// Stored parameters.
        stored: AffineParams,
        /// Declared settings.
        said: AffineParams,
    },
    /// The packed group size differs.
    #[error("{name} is stored with {got} bits a group, and said to have {said}, {of_said} a group")]
    Group {
        /// Name in the input.
        name: String,
        /// Observed value.
        got: usize,
        /// Declared settings.
        said: AffineParams,
        /// Bits per group implied by the declaration.
        of_said: usize,
    },
    /// The bit widths differ.
    #[error("{name} is stored with {bits} bits a value, and said to have {said}")]
    Width {
        /// Name in the input.
        name: String,
        /// Bits per value.
        bits: usize,
        /// Declared settings.
        said: AffineParams,
    },
    /// Declarations disagree.
    #[error("{}: {} by {}, {} by {from}", .matrix.as_deref().unwrap_or("quantized matrices"),
        declaration(*.previous), .sources.join(" and "), declaration(*.incoming))]
    Conflict {
        /// Tensor stem, or None for defaults.
        matrix: Option<String>,
        /// Earlier parameters, absent for an unquantized matrix.
        previous: Option<AffineParams>,
        /// Conflicting parameters.
        incoming: Option<AffineParams>,
        /// Prior configuration sources.
        sources: Vec<String>,
        /// Origin of the declaration.
        from: String,
    },
    /// A palette requires explicit parameters.
    #[error(
        "{name} has a palette, and nothing says its bits and group size: not config.json, its files' metadata or the call"
    )]
    Palette {
        /// Name in the input.
        name: String,
    },
    /// No unique parameters fit the tensors.
    #[error(
        "{name}'s tensors don't tell its bits and group size: {per_group} bits a group (columns {cols:?})"
    )]
    Ambiguous {
        /// Name in the input.
        name: String,
        /// Bits stored per group.
        per_group: usize,
        /// Number of columns.
        cols: Option<usize>,
    },
    /// Packed words cannot be split into groups.
    #[error("{name} has {words} packed words a row for {groups} groups")]
    Packed {
        /// Name in the input.
        name: String,
        /// Packed words per row.
        words: usize,
        /// Number of groups.
        groups: usize,
    },
    /// An invalid quantization block.
    #[error("{from} doesn't describe MLX's affine: {source}")]
    Block {
        /// Origin of the declaration.
        from: String,
        /// Original failure.
        source: ConfigError,
    },
    /// Invalid embedded JSON.
    #[error("{from}: {source}")]
    Json {
        /// Origin of the declaration.
        from: String,
        /// Original failure.
        source: JsonError,
    },
    /// An unquantized matrix was declared quantized.
    #[error("{name} isn't quantized, and is said to have {params}")]
    Dense {
        /// Name in the input.
        name: String,
        /// Operation settings.
        params: AffineParams,
    },
}

/// Unsupported MLX affine dimensions.
#[derive(Debug, thiserror::Error)]
pub enum ParamsError {
    /// Unsupported bit width.
    #[error("MLX affine quantization with {bits} bits (expected 1, 2, 3, 4, 5, 6 or 8)")]
    Bits {
        /// Bits per value.
        bits: u8,
    },
    /// Unsupported group size.
    #[error("MLX affine quantization with group size {group_size} (expected 32, 64 or 128)")]
    Group {
        /// Values per group.
        group_size: usize,
    },
}

/// Shape and element type requirements of an MLX matrix.
#[derive(Debug, thiserror::Error)]
pub enum LayoutError {
    /// Incomplete groups.
    #[error("{cols} columns aren't whole groups of {group}")]
    Groups {
        /// Number of columns.
        cols: usize,
        /// Values per group.
        group: usize,
    },
    /// The tensor size overflows.
    #[error("{rows} × {cols}")]
    Overflow {
        /// Number of rows.
        rows: usize,
        /// Number of columns.
        cols: usize,
    },
    /// The weights must be a matrix of words.
    #[error("quantized weight must be U32 [rows, words], not {weight:?}")]
    Weight {
        /// Weight tensor descriptor.
        weight: TensorDesc,
    },
    /// Row words do not hold whole groups.
    #[error("{words} words per row aren't whole groups of {group}")]
    Words {
        /// Packed words per row.
        words: usize,
        /// Values per group.
        group: usize,
    },
    /// Empty matrix.
    #[error("quantized weight {shape:?} is empty")]
    Empty {
        /// Requested shape.
        shape: Vec<usize>,
    },
    /// The scales or biases have the wrong shape.
    #[error("{what} must be {groups:?}, not {shape:?}")]
    GroupShape {
        /// Operand name.
        what: &'static str,
        /// Number of groups.
        groups: [usize; 2],
        /// Requested shape.
        shape: Vec<usize>,
    },
    /// The scales or biases must be floating point.
    #[error("{what} of type {dtype:?}")]
    Element {
        /// Operand name.
        what: &'static str,
        /// Element type.
        dtype: DType,
    },
    /// Scales and biases disagree on element type.
    #[error("scales are {scales:?} but biases are {biases:?}")]
    Types {
        /// Scale element type.
        scales: DType,
        /// Bias element type.
        biases: DType,
    },
    /// A palette must store pairs.
    #[error("a palette must be [entries, 2], not {palette:?}")]
    Palette {
        /// Stored palette descriptor.
        palette: TensorDesc,
    },
    /// Invalid palette element type.
    #[error("a palette of type {dtype:?}")]
    PaletteType {
        /// Element type.
        dtype: DType,
    },
    /// Index descriptor differs from the packed layout.
    #[error("indices must be {expected:?}, not {indices:?}")]
    Indices {
        /// Required value.
        expected: TensorDesc,
        /// Stored index tensor descriptor.
        indices: TensorDesc,
    },
    /// Input does not form whole groups.
    #[error("{values} values in rows of {cols}, in groups of {group}")]
    Input {
        /// Number of values.
        values: usize,
        /// Number of columns.
        cols: usize,
        /// Values per group.
        group: usize,
    },
    /// The level exceeds the mask.
    #[error("a level of {level} in {bits} bits")]
    Level {
        /// Unrepresentable quantization level.
        level: u8,
        /// Bits per value.
        bits: u8,
    },
    /// Packed rows must fill whole words.
    #[error("{cols} values of {bits} bits aren't whole words")]
    Packing {
        /// Number of columns.
        cols: usize,
        /// Bits per value.
        bits: u8,
    },
    /// A paletted matrix needs its own decoding path.
    #[error("a paletted matrix")]
    Paletted,
    /// Expert counts disagree.
    #[error("stacks of different sizes: weight {weight:?}, scales {scales:?}, biases {biases:?}")]
    Stack {
        /// Weight tensor shape.
        weight: Vec<usize>,
        /// Scale tensor shape.
        scales: Vec<usize>,
        /// Bias tensor shape.
        biases: Vec<usize>,
    },
}

/// Operands of an affine product.
#[derive(Debug, thiserror::Error)]
pub enum ProductError {
    /// The product cannot use rounded accumulation.
    #[error("rounded products of matrices whose scales aren't bf16")]
    Rounded,
    /// A product input is needed for each row.
    #[error("{inputs} inputs for {rows} rows")]
    Rows {
        /// Input count.
        inputs: usize,
        /// Number of rows.
        rows: usize,
    },
    /// A product input is needed for each column.
    #[error("{inputs} inputs for {cols} columns")]
    Columns {
        /// Input count.
        inputs: usize,
        /// Number of columns.
        cols: usize,
    },
}

/// The MLX affine format, as an op-family parameter: what a checkpoint's files say of its matrices. Which are quantized, and how they
/// are encoded, their tensors say; and where nothing says a quantized one's parameters, they follow from its tensors' shapes and its
/// columns, but for a [paletted](palette) one's.
#[derive(Clone, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(try_from = "BTreeMap<String, Entry>")]
pub struct Affine {
    /// Parameters of the quantized matrices without an entry of their own, if said.
    pub default: Option<AffineParams>,
    /// Parameters of individual matrices, by name: `None` for one said not to be quantized.
    pub overrides: BTreeMap<String, Option<AffineParams>>,
}

/// Every quantized matrix of one kind.
impl From<AffineParams> for Affine {
    fn from(params: AffineParams) -> Self {
        Self {
            default: Some(params),
            overrides: BTreeMap::new(),
        }
    }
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

impl TryFrom<&Value> for Affine {
    type Error = ConfigError;

    fn try_from(value: &Value) -> Result<Self, ConfigError> {
        Self::try_from(BTreeMap::<String, Entry>::deserialize(value)?)
    }
}

/// Reads a config's quantization block: `bits`, `group_size` and `mode`, then entries for individual matrices, by the
/// name of their tensors without the last part: their own parameters, or `false` if they aren't quantized. One of entries alone says
/// nothing of other matrices.
impl TryFrom<BTreeMap<String, Entry>> for Affine {
    type Error = ConfigError;

    fn try_from(block: BTreeMap<String, Entry>) -> Result<Self, ConfigError> {
        let affine = |matrix: Option<&str>, mode: Option<&str>| match mode {
            None | Some("affine") => Ok(()),
            Some(mode) => Err(ConfigError::Mode {
                matrix: matrix.map(str::to_owned),
                mode: mode.into(),
            }),
        };
        let params = |matrix: Option<&str>, bits: u64, group: u64| {
            let invalid = || ConfigError::Parameters {
                matrix: matrix.map(str::to_owned),
                bits,
                group,
            };
            let bits = u8::try_from(bits).map_err(|_| invalid())?;
            let group = usize::try_from(group).map_err(|_| invalid())?;
            AffineParams::new(bits, group).map_err(|source| ConfigError::Unsupported {
                matrix: matrix.map(str::to_owned),
                bits,
                group,
                source,
            })
        };
        let (mut bits, mut group) = (None, None);
        let mut overrides = BTreeMap::new();
        for (name, entry) in block {
            match (name.as_str(), entry) {
                ("bits", Entry::Number(n)) => bits = Some(n),
                ("group_size", Entry::Number(n)) => group = Some(n),
                ("mode", Entry::Text(mode)) => affine(None, Some(&mode))?,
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
                    affine(Some(&name), mode.as_deref())?;
                    let params = params(Some(&name), bits, group_size)?;
                    overrides.insert(name, Some(params));
                }
                (_, Entry::Number(_) | Entry::Text(_)) => {
                    return Err(ConfigError::Entry { name });
                }
            }
        }
        let default = match (bits, group) {
            (Some(bits), Some(group)) => Some(params(None, bits, group)?),
            (None, None) if !overrides.is_empty() => None,
            _ => {
                return Err(ConfigError::Missing { bits, group });
            }
        };
        Ok(Self { default, overrides })
    }
}

/// Readable matrix settings for a declaration conflict.
fn declaration(params: Option<AffineParams>) -> String {
    params.map_or_else(|| "not quantized".into(), |p| p.to_string())
}

/// Bits and a group size, as messages say them.
impl fmt::Display for AffineParams {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} bits in groups of {}", self.bits, self.group_size)
    }
}

/// The names of the numbers in a config's block and in files' metadata, and of the block in the latter.
const BITS: &str = "bits";
const GROUP_SIZE: &str = "group_size";
const BLOCK: &str = "quantization";

/// The parameters that `numbers` say, if they say any.
fn read_numbers(numbers: &Numbers, from: &str) -> Result<Option<AffineParams>> {
    let (bits, group) = match (numbers.get(BITS), numbers.get(GROUP_SIZE)) {
        (None, None) => return Ok(None),
        (bits, group) => (bits, group),
    };
    let (Some(bits), Some(group)) = (bits, group) else {
        return Err(Error::request(MetadataError::MissingNumbers {
            bits: bits.cloned(),
            group: group.cloned(),
        }));
    };
    let invalid = |name, value: &str, source| {
        Error::request(MetadataError::Number {
            name,
            value: value.into(),
            source,
        })
    };
    let bits = bits.parse().map_err(|e| invalid(BITS, bits, e))?;
    let group = group.parse().map_err(|e| invalid(GROUP_SIZE, group, e))?;
    AffineParams::new(bits, group).map(Some).map_err(|source| {
        Error::capability(MetadataError::Unsupported {
            from: from.into(),
            bits,
            group,
            source,
        })
    })
}

impl Affine {
    /// What it says of the matrix `name` of `source`: the first entry there is (`None` included) under a name it may be
    /// [called](TensorSource::called) by.
    fn named(&self, source: &impl TensorSource, name: &str) -> Option<&Option<AffineParams>> {
        if self.overrides.is_empty() {
            return None;
        }
        let called = source.called(name);
        called.iter().find_map(|name| self.overrides.get(&**name))
    }

    /// The parameters it says the quantized matrix `name` of `source`, of `cols` columns if known, has, if it says any: those of its
    /// entry, else the default. Fails if its entry says it isn't quantized, or if it is stored with others, naming both: as `source`
    /// [knows](TensorSource::numbers), or, an [`Error::Mismatch`], as its tensors and its columns tell.
    fn said(
        &self,
        source: &impl TensorSource,
        name: &str,
        cols: Option<usize>,
    ) -> Result<Option<AffineParams>> {
        let stored = stored_params(source, name, cols)?;
        let said = match self.named(source, name) {
            Some(None) => {
                return Err(Error::request(MetadataError::Quantized {
                    name: name.into(),
                    stored,
                }));
            }
            Some(params) => *params,
            None => self.default,
        };
        let Some(said) = said else { return Ok(None) };
        if let Some(stored) = stored {
            if stored == said {
                return Ok(Some(said));
            }
            let conflict = MetadataError::Parameters {
                name: name.into(),
                stored,
                said,
            };
            return Err(match known(source, name)? {
                Some(_) => Error::request(conflict),
                None => Error::mismatch(conflict),
            });
        }
        let of_said = usize::from(said.bits) * said.group_size;
        if let Some(got) = bits_per_group(source, name)?.filter(|got| *got != of_said) {
            return Err(Error::request(MetadataError::Group {
                name: name.into(),
                got,
                said,
                of_said,
            }));
        }
        let bits = cols.and_then(|cols| bits_of(source, name, cols));
        if let Some(bits) = bits.filter(|bits| *bits != usize::from(said.bits)) {
            return Err(Error::mismatch(MetadataError::Width {
                name: name.into(),
                bits,
                said,
            }));
        }
        Ok(Some(said))
    }

    /// Adds what `from` says, `other`, to what `sources` said before. Fails if they differ.
    fn and(&mut self, sources: &[String], from: &str, other: Self) -> Result<()> {
        let differ = |matrix: Option<&str>, previous, incoming| {
            Err(Error::request(MetadataError::Conflict {
                matrix: matrix.map(str::to_owned),
                previous,
                incoming,
                sources: sources.into(),
                from: from.into(),
            }))
        };
        match (self.default, other.default) {
            (Some(a), Some(b)) if a != b => {
                return differ(None, Some(a), Some(b));
            }
            (a, b) => self.default = a.or(b),
        }
        for (name, params) in other.overrides {
            match self.overrides.insert(name.clone(), params) {
                Some(before) if before != params => {
                    return differ(Some(&name), before, params);
                }
                _ => {}
            }
        }
        Ok(())
    }

    /// The parameters of the quantized matrix `name` of `source`, of `cols` columns if known: what `source` knows of it, else what this
    /// says, else what its tensors' shapes do.
    fn params(
        &self,
        source: &impl TensorSource,
        name: &str,
        cols: Option<usize>,
    ) -> Result<AffineParams> {
        if let Some(params) = known(source, name)? {
            return Ok(params);
        }
        if let Some(params) = self.said(source, name, cols)? {
            return Ok(params);
        }
        let Some(per_group) = bits_per_group(source, name)? else {
            return Err(Error::request(MetadataError::Palette { name: name.into() }));
        };
        let fits = |params: &AffineParams| {
            let words = source.tensor(&format!("{name}.weight"));
            let words = words.and_then(|words| words.desc().shape.last().copied());
            usize::from(params.bits) * params.group_size == per_group
                && cols.is_none_or(|cols| words.is_some_and(|n| params.words(cols) == Some(n)))
        };
        let mut fitting = AffineParams::every().filter(fits);
        match (fitting.next(), fitting.next()) {
            (Some(params), None) => Ok(params),
            _ => Err(Error::request(MetadataError::Ambiguous {
                name: name.into(),
                per_group,
                cols,
            })),
        }
    }
}

/// The parameters that `source` [knows](TensorSource::numbers) matrix `name` to have, apart from its tensors, if it does.
fn known(source: &impl TensorSource, name: &str) -> Result<Option<AffineParams>> {
    let known = source
        .numbers(name)
        .map(|numbers| read_numbers(numbers, name))
        .transpose()?;
    Ok(known.flatten())
}

/// The parameters that the quantized matrix `name` of `source` is stored with, if `source` knows them or its scales and its columns,
/// `cols`, tell.
fn stored_params(
    source: &impl TensorSource,
    name: &str,
    cols: Option<usize>,
) -> Result<Option<AffineParams>> {
    if let Some(params) = known(source, name)? {
        return Ok(Some(params));
    }
    let Some((cols, per_group)) = cols.zip(bits_per_group(source, name)?) else {
        return Ok(None);
    };
    let bits = bits_of(source, name, cols);
    Ok(bits.and_then(|bits| {
        let group = per_group.checked_div(bits)?;
        AffineParams::new(u8::try_from(bits).ok()?, group).ok()
    }))
}

/// The bits of a value of the matrix `name` of `source`, of `cols` columns, by its packed words, if they are whole.
fn bits_of(source: &impl TensorSource, name: &str, cols: usize) -> Option<usize> {
    let weight = source.tensor(&format!("{name}.weight"))?;
    let bits = weight.desc().shape.last()?.checked_mul(32)?;
    (cols > 0 && bits.is_multiple_of(cols)).then(|| bits / cols)
}

/// Whether the matrix `name` of `source` has a palette, or else scales; `None` if it has neither.
fn paletted(source: &impl TensorSource, name: &str) -> Option<bool> {
    let has = |part: &str| source.tensor(&format!("{name}.{part}")).is_some();
    if has("palette") {
        return Some(true);
    }
    has("scales").then_some(false)
}

/// Whether the weight of the matrix `name` of `source` is packed words.
fn packed(source: &impl TensorSource, name: &str) -> bool {
    let weight = source.tensor(&format!("{name}.weight"));
    weight.is_some_and(|weight| weight.desc().dtype == DType::U32)
}

/// The bits of a group's values of the matrix that `source` stores as `name`, one or a stack of them, by its packed words and its
/// scales; `None` if it has no scales, but a palette.
fn bits_per_group(source: &impl TensorSource, name: &str) -> Result<Option<usize>> {
    let last = |part: &str| {
        let view = source.tensor(&format!("{name}.{part}"));
        view.map(|view| view.desc().shape.last().copied().unwrap_or(0))
    };
    let Some(groups) = last("scales") else {
        return Ok(None);
    };
    let words = last("weight").unwrap_or(0);
    let bits = (words.checked_mul(32))
        .filter(|bits| groups > 0 && bits.is_multiple_of(groups))
        .ok_or_else(|| {
            Error::mismatch(MetadataError::Packed {
                name: name.into(),
                words,
                groups,
            })
        })?;
    Ok(Some(bits / groups))
}

impl FromFiles for Affine {
    /// What the config's `quantization` says, and `quantization_config`, which MLX writes as its twin; `bits` and `group_size` of the
    /// files' metadata, or a block of the config's kind there as `quantization`; and the call.
    fn from_files(files: &Files<'_>, said: Option<&Self>) -> Result<Self> {
        let block = |from: &str, block: &Value| {
            Self::try_from(block).map_err(|error| {
                Error::request(MetadataError::Block {
                    from: from.into(),
                    source: error,
                })
            })
        };
        let mut all: Vec<(String, Self)> = Vec::new();
        all.extend(said.map(|said| ("the call".to_owned(), said.clone())));
        for (name, section) in files.sections() {
            let from = format!("config.json's {name}");
            let read = block(&from, section)?;
            all.push((from, read));
        }
        for metadata in &files.metadata {
            let from = "the files' metadata".to_owned();
            if let Some(params) = read_numbers(metadata, &from)? {
                all.push((from.clone(), params.into()));
            }
            if let Some(text) = metadata.get(BLOCK) {
                let value = serde_json::from_str(text).map_err(|error| {
                    Error::request(MetadataError::Json {
                        from: from.clone(),
                        source: error,
                    })
                })?;
                all.push((from.clone(), block(&from, &value)?));
            }
        }
        let (mut made, mut sources) = (Self::default(), Vec::new());
        for (from, says) in all {
            made.and(&sources, &from, says)?;
            if !sources.contains(&from) {
                sources.push(from);
            }
        }
        Ok(made)
    }

    /// Its bits and its group size are those said, or their product is where its columns aren't known; a matrix with an entry of its own is
    /// quantized as that says, or isn't.
    fn agrees(&self, source: &impl TensorSource, name: &str, cols: Option<usize>) -> Result<()> {
        if Self::held(source, name) != Some(true) {
            if let Some(Some(params)) = self.named(source, name) {
                return Err(Error::request(MetadataError::Dense {
                    name: name.into(),
                    params: *params,
                }));
            }
            return match paletted(source, name) {
                None => Dense.agrees(source, name, cols),
                Some(_) => Ok(()),
            };
        }
        let parts = match paletted(source, name) {
            Some(true) => PALETTED_PARTS,
            _ => QUANTIZED_PARTS,
        };
        has_parts(source, name, "quantized", &parts)?;
        self.said(source, name, cols).map(drop)
    }

    /// A block of entries, with what this says: for each quantized one whose numbers this doesn't say, unless its tensors tell them, as
    /// all but a [palette]'s do.
    fn unsaid<'a>(
        &self,
        source: &impl TensorSource,
        matrices: impl IntoIterator<Item = (&'a str, &'a AffineLayout)>,
    ) -> BTreeMap<String, String> {
        let mut all = self.clone();
        for (name, layout) in matrices {
            let said = (self.named(source, name).copied()).unwrap_or(self.default);
            let tells = said.is_none() && matches!(layout, AffineLayout::Quantized { .. });
            if layout
                .params()
                .is_some_and(|params| !tells && said != Some(params))
            {
                all.overrides.insert(name.to_owned(), layout.params());
            }
        }
        if all == *self {
            return BTreeMap::new();
        }
        all.metadata_block()
    }
}

impl Affine {
    /// Files' metadata that says what this does, as a config's block.
    fn metadata_block(&self) -> BTreeMap<String, String> {
        let entries = self.overrides.iter().map(|(name, params)| {
            let entry = params.map_or(Value::Bool(false), AffineParams::entry);
            (name.clone(), entry)
        });
        let mut block = Map::from_iter(entries);
        if let Some(params) = self.default {
            block.insert(BITS.to_owned(), params.bits.into());
            block.insert(GROUP_SIZE.to_owned(), params.group_size.into());
        }
        BTreeMap::from([(BLOCK.to_owned(), Value::Object(block).to_string())])
    }
}

/// The tensors of a quantized matrix, after its name, in order; and of one with a palette.
const QUANTIZED_PARTS: [&str; 3] = ["weight", "scales", "biases"];
const PALETTED_PARTS: [&str; 3] = ["weight", "palette", "indices"];

impl QuantFormat for Affine {
    const NAME: &'static str = "affine";
    type Layout = AffineLayout;
    type Tensors<'a> = AffineTensors<'a>;

    fn unquantized(matrix: DenseMatrix<'_>) -> AffineTensors<'_> {
        AffineTensors::Dense(matrix.into())
    }

    fn part_names(layout: &AffineLayout, name: &str) -> Vec<String> {
        match layout {
            AffineLayout::Dense(layout) => Dense::part_names(layout, name),
            AffineLayout::Quantized { .. } => {
                QUANTIZED_PARTS.map(|part| format!("{name}.{part}")).into()
            }
            AffineLayout::Paletted { .. } => {
                PALETTED_PARTS.map(|part| format!("{name}.{part}")).into()
            }
        }
    }

    fn matrix_of(tensor: &str) -> Option<&str> {
        (part_of(tensor, &QUANTIZED_PARTS))
            .or_else(|| part_of(tensor, &PALETTED_PARTS))
            .or_else(|| Dense::matrix_of(tensor))
    }

    /// Quantized if its tensors are, with the parameters that `source` knows, else those this says, for `name` or for the name the source
    /// stores it under, else those that its tensors' shapes and `cols` give.
    fn matrix<'a>(
        &self,
        source: &'a impl TensorSource,
        name: &str,
        cols: Option<usize>,
    ) -> Result<AffineTensors<'a>> {
        let part = |part| source.require(&format!("{name}.{part}"));
        // Said not to be quantized, a matrix is its weight, whatever is beside it, unless that is quantized all the same.
        let plain = self.named(source, name) == Some(&None);
        let packed = packed(source, name);
        let paletted = match paletted(source, name) {
            Some(paletted) if packed || !plain => paletted,
            _ => {
                if packed && !plain {
                    part("scales")?;
                }
                return Dense.matrix(source, name, cols).map(AffineTensors::Dense);
            }
        };
        let weight = part("weight")?;
        let params = self.params(source, name, cols)?;
        if paletted {
            let (palette, indices) = (part("palette")?, part("indices")?);
            let shape = params.shape_paletted(weight.desc(), palette.desc(), indices.desc())?;
            return Ok(AffineTensors::Paletted {
                shape,
                weight,
                palette,
                indices,
                offset: 0,
                params,
            });
        }
        let (scales, biases) = (part("scales")?, part("biases")?);
        let shape = params.shape(weight.desc(), scales.desc(), biases.desc())?;
        Ok(AffineTensors::Quantized {
            shape,
            weight,
            scales,
            biases,
            params,
        })
    }

    /// Quantized if it has packed words, with scales or a palette; else as an unquantized one is held.
    fn held(source: &impl TensorSource, name: &str) -> Option<bool> {
        match paletted(source, name) {
            Some(_) => packed(source, name).then_some(true),
            None => Dense::held(source, name),
        }
    }

    /// A quantized one's scales', but `f32` for `f16` ones ([`AffineWeight::embedding`]).
    fn row_type(layout: &AffineLayout) -> DType {
        match layout {
            AffineLayout::Quantized { scales, .. } | AffineLayout::Paletted { scales, .. } => {
                match scales {
                    DType::BF16 => DType::BF16,
                    _ => DType::F32,
                }
            }
            AffineLayout::Dense(layout) => Dense::row_type(layout),
        }
    }

    /// `bits` and `group_size` if all the quantized ones are alike; else a block as a config's, as `quantization`: the parameters of the
    /// most, then each other's by its name.
    fn metadata<'a>(
        matrices: impl IntoIterator<Item = (&'a str, &'a AffineLayout)>,
    ) -> BTreeMap<String, String> {
        let quantized: Vec<(&str, AffineParams)> = (matrices.into_iter())
            .filter_map(|(name, layout)| Some((name, layout.params()?)))
            .collect();
        let count = |of: AffineParams| quantized.iter().filter(|(_, params)| *params == of).count();
        let Some(most) = AffineParams::every().max_by_key(|params| count(*params)) else {
            return BTreeMap::new();
        };
        match count(most) {
            0 => BTreeMap::new(),
            n if n == quantized.len() => most.numbers(),
            _ => {
                let others = quantized.iter().filter(|(_, params)| *params != most);
                let entries = others.map(|(name, params)| ((*name).to_owned(), Some(*params)));
                let all = Self {
                    default: Some(most),
                    overrides: entries.collect(),
                };
                all.metadata_block()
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
                    return Err(Error::mismatch(LayoutError::Groups {
                        cols,
                        group: params.group_size,
                    }));
                }
                let groups = TensorDesc::new(*scales, [rows, cols / params.group_size]);
                let words = TensorDesc::new(DType::U32, [rows, params.row_words(cols)?]);
                Ok(vec![words, groups.clone(), groups])
            }
            Self::Paletted {
                params,
                scales,
                width,
            } => {
                if !cols.is_multiple_of(params.group_size) {
                    return Err(Error::mismatch(LayoutError::Groups {
                        cols,
                        group: params.group_size,
                    }));
                }
                let groups = rows
                    .checked_mul(cols / params.group_size)
                    .ok_or_else(|| Error::mismatch(LayoutError::Overflow { rows, cols }))?;
                let words = TensorDesc::new(DType::U32, [rows, params.row_words(cols)?]);
                let palette = Palette::palette_desc(*scales, *width);
                let weight_bytes = (words.checked_byte_len())
                    .ok_or_else(|| Error::mismatch(LayoutError::Overflow { rows, cols }))?;
                let indices =
                    Palette::indices_desc(groups, *width, weight_bytes, palette.byte_len())?;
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

    /// Its `bits` and `group_size`.
    fn numbers(&self) -> Numbers {
        self.params().map_or_default(AffineParams::numbers)
    }
}

impl AffineLayout {
    /// Its parameters, if it is quantized.
    pub const fn params(&self) -> Option<AffineParams> {
        match self {
            Self::Quantized { params, .. } | Self::Paletted { params, .. } => Some(*params),
            Self::Dense(_) => None,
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
                let escaped = escape(layout, shape, parts)?;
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
    /// The bits and the group sizes this crate reads.
    const BITS: [u8; 7] = [1, 2, 3, 4, 5, 6, 8];
    const GROUPS: [usize; 3] = [32, 64, 128];

    /// Every one this crate reads.
    fn every() -> impl Iterator<Item = Self> {
        (Self::BITS.into_iter())
            .flat_map(|bits| Self::GROUPS.map(|group_size| Self { bits, group_size }))
    }

    /// The same as a config's entry for one matrix has them.
    fn entry(self) -> Value {
        json!({BITS: self.bits, GROUP_SIZE: self.group_size})
    }

    /// Its `bits` and `group_size`, as files' metadata has them.
    fn numbers(self) -> Numbers {
        Numbers::from([
            (BITS.to_owned(), self.bits.to_string()),
            (GROUP_SIZE.to_owned(), self.group_size.to_string()),
        ])
    }

    /// `bits` must be 1, 2, 3, 4, 5, 6 or 8, and `group_size` 32, 64 or 128.
    pub fn new(bits: u8, group_size: usize) -> Result<Self, ParamsError> {
        if !Self::BITS.contains(&bits) {
            return Err(ParamsError::Bits { bits });
        }
        if !Self::GROUPS.contains(&group_size) {
            return Err(ParamsError::Group { group_size });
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
            return Err(Error::mismatch(LayoutError::Weight {
                weight: weight.clone(),
            }));
        };
        let cols = self
            .cols(words)
            .filter(|cols| cols.is_multiple_of(self.group_size))
            .ok_or_else(|| {
                Error::mismatch(LayoutError::Words {
                    words,
                    group: self.group_size,
                })
            })?;
        if rows == 0 || cols == 0 {
            return Err(Error::mismatch(LayoutError::Empty {
                shape: weight.shape.clone(),
            }));
        }
        let groups = [rows, cols / self.group_size];
        for (what, desc) in [("scales", scales), ("biases", biases)] {
            if desc.shape != groups {
                return Err(Error::mismatch(LayoutError::GroupShape {
                    what,
                    groups,
                    shape: desc.shape.clone(),
                }));
            }
            if !matches!(desc.dtype, DType::F32 | DType::F16 | DType::BF16) {
                return Err(Error::mismatch(LayoutError::Element {
                    what,
                    dtype: desc.dtype,
                }));
            }
        }
        if scales.dtype != biases.dtype {
            return Err(Error::mismatch(LayoutError::Types {
                scales: scales.dtype,
                biases: biases.dtype,
            }));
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
            return Err(Error::mismatch(LayoutError::Palette {
                palette: palette.clone(),
            }));
        };
        if !matches!(palette.dtype, DType::F32 | DType::F16 | DType::BF16) {
            return Err(Error::mismatch(LayoutError::PaletteType {
                dtype: palette.dtype,
            }));
        }
        let width = palette::width_of(entries)?;
        let groups = TensorDesc::new(palette.dtype, [1, 1]);
        let [rows, cols] = (self.with_groups(weight, &groups))?;
        let groups = (rows.checked_mul(cols / self.group_size))
            .ok_or_else(|| Error::mismatch(LayoutError::Overflow { rows, cols }))?;
        let weight_bytes = (weight.checked_byte_len())
            .ok_or_else(|| Error::mismatch(LayoutError::Overflow { rows, cols }))?;
        let expected = Palette::indices_desc(groups, width, weight_bytes, palette.byte_len())?;
        if *indices != expected {
            return Err(Error::mismatch(LayoutError::Indices {
                expected,
                indices: indices.clone(),
            }));
        }
        Ok([rows, cols])
    }

    /// Rows and columns of the matrix that a weight with this descriptor holds, its groups' tensors aside.
    fn with_groups(self, weight: &TensorDesc, groups: &TensorDesc) -> Result<[usize; 2]> {
        let rows = weight.shape.first().copied().unwrap_or(0);
        let words = weight.shape.get(1).copied().unwrap_or(0);
        let cols = self.cols(words).unwrap_or(0);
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
            return Err(Error::mismatch(LayoutError::Input {
                values: values.len(),
                cols,
                group: self.group_size,
            }));
        }
        let top = u8::try_from(self.mask()).unwrap_or(u8::MAX);
        let groups = values.len() / self.group_size;
        let mut out = Quantized {
            weight: Vec::with_capacity(values.len() * usize::from(self.bits) / 32),
            scales: Vec::with_capacity(groups),
            biases: Vec::with_capacity(groups),
        };
        let mut levels = Vec::with_capacity(self.group_size);
        for group in values.chunks_exact(self.group_size) {
            let least = group.iter().copied().fold(f32::INFINITY, f32::min);
            let most = group.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let bias = bf16::from_f32(least);
            let scale = bf16::from_f32((most - bias.to_f32()).max(0.0) / f32::from(top));
            let (b, s) = (bias.to_f32(), scale.to_f32());
            let level = |v: f32| {
                let q = if s > 0.0 { ((v - b) / s).round() } else { 0.0 };
                // Clamped to the levels, so the conversion is exact.
                #[expect(
                    clippy::cast_possible_truncation,
                    clippy::cast_sign_loss,
                    reason = "clamped"
                )]
                let q = q.clamp(0.0, f32::from(top)) as u8;
                q
            };
            levels.clear();
            levels.extend(group.iter().map(|&v| level(v)));
            self.pack_into(&levels, &mut out.weight)?;
            out.scales.push(scale);
            out.biases.push(bias);
        }
        Ok(out)
    }

    /// Packs `levels`, each below `2^bits`, as a row's stream of bits: whole words, value `i` at bit `i · bits`. Fails unless they fill
    /// whole words, or if a level is too large.
    pub fn pack(self, levels: &[u8]) -> Result<Vec<u32>> {
        let mut out = Vec::with_capacity(self.row_words(levels.len())?);
        self.pack_into(levels, &mut out)?;
        Ok(out)
    }

    /// [`pack`](Self::pack), onto the end of `out`. Leaves `out` as it was if it fails.
    fn pack_into(self, levels: &[u8], out: &mut Vec<u32>) -> Result<()> {
        self.row_words(levels.len())?;
        if let Some(level) = levels.iter().find(|&&level| u32::from(level) > self.mask()) {
            return Err(Error::mismatch(LayoutError::Level {
                level: *level,
                bits: self.bits,
            }));
        }
        // Bits not yet written, low first, and how many.
        let (mut pending, mut held) = (0_u64, 0_u32);
        for &level in levels {
            pending |= u64::from(level) << held;
            held += u32::from(self.bits);
            if held >= 32 {
                // The low 32 bits are whole.
                #[expect(clippy::cast_possible_truncation, reason = "the low word")]
                out.push(pending as u32);
                pending >>= 32;
                held -= 32;
            }
        }
        Ok(())
    }

    /// `u32` words of a row of `cols` values, if they are whole.
    pub fn words(self, cols: usize) -> Option<usize> {
        let bits = cols.checked_mul(usize::from(self.bits))?;
        bits.is_multiple_of(32).then_some(bits / 32)
    }

    /// The same, as an error if they aren't.
    fn row_words(self, cols: usize) -> Result<usize> {
        self.words(cols).ok_or_else(|| {
            Error::mismatch(LayoutError::Packing {
                cols,
                bits: self.bits,
            })
        })
    }

    /// Values in a row of `words` words.
    fn cols(self, words: usize) -> Option<usize> {
        let bits = words.checked_mul(32)?;
        bits.is_multiple_of(usize::from(self.bits))
            .then(|| bits / usize::from(self.bits))
    }

    const fn mask(self) -> u32 {
        (1 << self.bits) - 1
    }
}

/// The values of a stream of bits, `bits` each, low bits first.
struct Values<'a> {
    bytes: slice::Iter<'a, u8>,
    /// Bits read and not yet taken, low first, and how many.
    pending: u32,
    held: u32,
    bits: u32,
}

impl Iterator for Values<'_> {
    type Item = u32;

    fn next(&mut self) -> Option<u32> {
        while self.held < self.bits {
            self.pending |= u32::from(*self.bytes.next()?) << self.held;
            self.held += 8;
        }
        let value = self.pending & ((1 << self.bits) - 1);
        self.pending >>= self.bits;
        self.held -= self.bits;
        Some(value)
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

/// A row of inputs, split into groups, each with its sum. Made by [`AffineWeight::inputs`].
#[derive(Clone, Debug)]
pub struct GroupedInputs<'a> {
    groups: Vec<(&'a [f32], f32)>,
    group_size: usize,
}

/// A value per group of a matrix, row-major: its scales or its biases.
#[derive(Clone, Debug)]
enum Groups<'a> {
    /// In a float type, `[rows, groups]`. Decoded when they are read.
    Stored(TensorView<'a>),
    Decoded(Vec<f32>),
}

impl<'a> Groups<'a> {
    /// The values of `tensor`. Fails if they aren't floats.
    fn stored(tensor: &TensorView<'a>) -> Result<Self> {
        // Decoding no rows checks the type.
        tensor.slice(0..0)?.to_f32s()?;
        Ok(Self::Stored(tensor.clone()))
    }

    /// The values of `rows`, with `per_row` in each.
    fn rows(&self, rows: Range<usize>, per_row: usize) -> Cow<'_, [f32]> {
        match self {
            Self::Stored(tensor) => {
                let rows = tensor.slice(rows).and_then(|rows| rows.to_f32s());
                Cow::Owned(rows.expect("checked when made"))
            }
            Self::Decoded(values) => {
                Cow::Borrowed(&values[rows.start * per_row..rows.end * per_row])
            }
        }
    }

    fn into_owned(self) -> Groups<'static> {
        Groups::Decoded(match self {
            Self::Stored(tensor) => tensor.to_f32s().expect("checked when made"),
            Self::Decoded(values) => values,
        })
    }
}

/// A quantized weight matrix. One made from tensors reads them where they are, and decodes a row's scales and biases when it uses
/// the row. An [owned](Self::into_owned) one has them decoded.
#[derive(Clone, Debug)]
pub struct AffineWeight<'a> {
    packed: Cow<'a, [u8]>,
    scale_dtype: DType,
    scales: Groups<'a>,
    biases: Groups<'a>,
    rows: usize,
    cols: usize,
    params: AffineParams,
}

impl<'a> AffineWeight<'a> {
    /// Checks the three tensors of one matrix against each other and `params`.
    pub fn new(
        weight: &TensorView<'a>,
        scales: &TensorView<'a>,
        biases: &TensorView<'a>,
        params: AffineParams,
    ) -> Result<Self> {
        let [rows, cols] = params.shape(weight.desc(), scales.desc(), biases.desc())?;
        Ok(Self {
            packed: Cow::Borrowed(weight.bytes()),
            scale_dtype: scales.desc().dtype,
            scales: Groups::stored(scales)?,
            biases: Groups::stored(biases)?,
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
            .ok_or_else(|| Error::mismatch(LayoutError::Paletted))?;
        let [scales, biases] = decoded.groups()?;
        let [rows, cols] = params.shape(weight.desc(), scales.desc(), biases.desc())?;
        Ok(Self {
            packed: Cow::Borrowed(weight.bytes()),
            scale_dtype: scales.desc().dtype,
            scales: Groups::stored(&scales)?.into_owned(),
            biases: Groups::stored(&biases)?.into_owned(),
            rows,
            cols,
            params,
        })
    }

    /// The same matrix, owning its packed values and its decoded scales and biases.
    pub fn into_owned(self) -> AffineWeight<'static> {
        AffineWeight {
            packed: Cow::Owned(self.packed.into_owned()),
            scale_dtype: self.scale_dtype,
            scales: self.scales.into_owned(),
            biases: self.biases.into_owned(),
            rows: self.rows,
            cols: self.cols,
            params: self.params,
        }
    }

    /// Matrix `expert` of a stack: all three tensors carry a leading `[experts]` dimension.
    pub fn expert(
        weight: &TensorView<'a>,
        scales: &TensorView<'a>,
        biases: &TensorView<'a>,
        params: AffineParams,
        expert: usize,
    ) -> Result<Self> {
        let experts = |view: &TensorView<'_>| view.desc().shape.first().copied();
        if experts(scales) != experts(weight) || experts(biases) != experts(weight) {
            return Err(Error::mismatch(LayoutError::Stack {
                weight: weight.desc().shape.clone(),
                scales: scales.desc().shape.clone(),
                biases: biases.desc().shape.clone(),
            }));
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

    /// The quantized values of row `row`, in order: read from its stream of bits a byte at a time, never past the row.
    fn quantized_row(&self, row: usize) -> impl Iterator<Item = f32> {
        Values {
            bytes: self.packed_row(row).iter(),
            pending: 0,
            held: 0,
            bits: u32::from(self.params.bits),
        }
        .map(|q| {
            // At most 8 bits, so the conversion is exact.
            #[expect(clippy::cast_precision_loss, reason = "at most 8 bits")]
            let q = q as f32;
            q
        })
    }

    /// Appends the quantized values of row `row` to `out`.
    fn unpack(&self, row: usize, out: &mut Vec<f32>) {
        match self.params.bits {
            // No value crosses a byte boundary, so the compiler can vectorize the unpacking.
            4 => out.extend(
                (self.packed_row(row).iter()).flat_map(|b| [b & 0xf, b >> 4].map(f32::from)),
            ),
            8 => out.extend(self.packed_row(row).iter().copied().map(f32::from)),
            _ => out.extend(self.quantized_row(row)),
        }
    }

    /// The packed bytes of row `row`.
    fn packed_row(&self, row: usize) -> &[u8] {
        let row_bytes = self.cols * usize::from(self.params.bits) / 8;
        &self.packed[row * row_bytes..][..row_bytes]
    }

    /// The scale and bias of each group of row `row`, in order.
    fn groups(&self, row: usize) -> impl Iterator<Item = (f32, f32)> {
        let [scales, biases] = self.rows_groups(row..row + 1);
        (0..scales.len()).map(move |group| (scales[group], biases[group]))
    }

    /// The scales and the biases of `rows`, each row's groups in order.
    fn rows_groups(&self, rows: Range<usize>) -> [Cow<'_, [f32]>; 2] {
        let per_row = self.cols / self.params.group_size;
        [&self.scales, &self.biases].map(|groups| groups.rows(rows.clone(), per_row))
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
        Ok(self.outputs(&[&self.inputs(x)?], 0..self.rows))
    }

    /// Prepares `x` for [`outputs`](Self::outputs).
    pub fn inputs<'x>(&self, x: &'x [f32]) -> Result<GroupedInputs<'x>> {
        self.check_inputs(x)?;
        let group_size = self.params.group_size;
        let groups = x.chunks_exact(group_size);
        Ok(GroupedInputs {
            groups: groups.map(|xs| (xs, xs.iter().sum())).collect(),
            group_size,
        })
    }

    /// The outputs `rows` of [`matvec`](Self::matvec) for each of `inputs`, one after another. Each row is unpacked once for all of
    /// them.
    ///
    /// # Panics
    ///
    /// If the matrix doesn't have those rows, or `inputs` were prepared for a matrix of another width or group size.
    pub fn outputs(&self, inputs: &[&GroupedInputs<'_>], rows: Range<usize>) -> Vec<f32> {
        for inputs in inputs {
            let width = inputs.groups.len() * inputs.group_size;
            assert_eq!(
                (width, inputs.group_size),
                (self.cols, self.params.group_size),
                "inputs prepared for another matrix"
            );
        }

        let mut outputs = vec![Vec::with_capacity(rows.len()); inputs.len()];
        let [scales, biases] = self.rows_groups(rows.clone());
        let per_row = self.cols / self.params.group_size;
        let mut values = Vec::new();
        for first in rows.clone().step_by(TOGETHER) {
            let part = first..(first + TOGETHER).min(rows.end);
            values.clear();
            for row in part.clone() {
                self.unpack(row, &mut values);
            }
            let groups = [&scales, &biases].map(|all| &all[(first - rows.start) * per_row..]);

            for (inputs, outputs) in inputs.iter().zip(&mut outputs) {
                if part.len() == TOGETHER {
                    outputs.extend(self.products::<TOGETHER>(0, &values, groups, inputs));
                } else {
                    let products = |row| self.products::<1>(row, &values, groups, inputs);
                    outputs.extend((0..part.len()).flat_map(products));
                }
            }
        }
        outputs.concat()
    }

    /// The products of `inputs` with `N` rows, starting at row `first` of those in `values`, unpacked, and `groups`, their scales
    /// and biases.
    fn products<const N: usize>(
        &self,
        first: usize,
        values: &[f32],
        [scales, biases]: [&[f32]; 2],
        inputs: &GroupedInputs<'_>,
    ) -> [f32; N] {
        let mut sums = [-0.0_f32; N];
        for (group, &(xs, total)) in inputs.groups.iter().enumerate() {
            let at = group * self.params.group_size;
            let rows: [&[f32]; N] =
                array::from_fn(|r| &values[(first + r) * self.cols + at..][..xs.len()]);
            for (r, (sum, product)) in sums.iter_mut().zip(dot_each(rows, xs)).enumerate() {
                let pair = (first + r) * inputs.groups.len() + group;
                *sum += scales[pair] * product + biases[pair] * total;
            }
        }
        sums
    }

    /// `W · x` for a row of `bf16` values, with each weight first rounded to `bf16`, as MLX's GPU kernels do when they
    /// multiply many rows at once; sums are in `f32`. The weights are those of [`embedding`](Self::embedding), which has
    /// the same type here. The scales must be `bf16`: with others, the product's type isn't.
    ///
    /// It takes every layout this crate reads. Only groups of 64 have been compared with MLX, at 3, 4, 5 and 6 bits. The order of
    /// adding isn't MLX's, so a value next to a tie may round to the neighbouring `bf16` value.
    pub fn matvec_rounded(&self, x: &[bf16]) -> Result<Vec<f32>> {
        self.check_inputs(x)?;
        self.check_rounded()?;
        let x: Vec<f32> = x.iter().map(|x| x.to_f32()).collect();
        Ok(self.outputs_rounded(&[&x], 0..self.rows))
    }

    /// The outputs `rows` of [`matvec_rounded`](Self::matvec_rounded) for each of `inputs`, one after another. They hold `bf16`
    /// values, and the matrix [`rounds`](Self::rounds). Each row is decoded once for all of them.
    ///
    /// # Panics
    ///
    /// If the matrix doesn't have those rows, doesn't round, or has another width than an input.
    pub fn outputs_rounded(&self, inputs: &[&[f32]], rows: Range<usize>) -> Vec<f32> {
        assert!(self.rounds(), "a matrix whose scales are `bf16`");
        for x in inputs {
            assert_eq!(x.len(), self.cols, "a row as wide as the matrix");
        }

        let mut outputs = vec![Vec::with_capacity(rows.len()); inputs.len()];
        for first in rows.clone().step_by(TOGETHER) {
            let part = first..(first + TOGETHER).min(rows.end);
            let part: Vec<_> = part.map(|row| self.embedding(row)).collect();
            for (x, outputs) in inputs.iter().zip(&mut outputs) {
                dots_into(part.iter().map(Vec::as_slice), x, outputs);
            }
        }
        outputs.concat()
    }

    /// Whether the rounded products read this matrix: its scales are `bf16`.
    pub const fn rounds(&self) -> bool {
        matches!(self.scale_dtype, DType::BF16)
    }

    fn check_rounded(&self) -> Result<()> {
        if self.rounds() {
            Ok(())
        } else {
            Err(Error::capability(ProductError::Rounded))
        }
    }

    /// Checks that `x` has a value per row.
    fn check_outputs<T>(&self, x: &[T]) -> Result<()> {
        if x.len() == self.rows {
            Ok(())
        } else {
            Err(Error::mismatch(ProductError::Rows {
                inputs: x.len(),
                rows: self.rows,
            }))
        }
    }

    /// Checks that `x` has a value per column.
    fn check_inputs<T>(&self, x: &[T]) -> Result<()> {
        if x.len() == self.cols {
            Ok(())
        } else {
            Err(Error::mismatch(ProductError::Columns {
                inputs: x.len(),
                cols: self.cols,
            }))
        }
    }
}
