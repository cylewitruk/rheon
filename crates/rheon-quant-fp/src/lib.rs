//! Weights in small floats with block scales.
//!
//! A checkpoint stores a quantized matrix `name` of `rows × cols` as two tensors of types without a [`DType`], read as their bytes:
//!
//! - FP8: `name.weight`, `F8_E4M3` `[rows, cols]`, and `name.scale`, `F8_E8M0`, a scale per block of `r × c`,
//!   `[ceil(rows / r), cols / c]`, the block the settings name;
//! - FP4: `name.weight`, `I8` `[rows, cols / 2]`, two E2M1 values to a byte as [`Minifloat::codes`] reads them, and `name.scale`,
//!   `F8_E8M0` `[rows, cols / b]`, a scale per `b` values of a row.
//!
//! A matrix whose weight has a [`DType`] isn't quantized. A value is its code's times its block's scale. A product with a quantized
//! matrix rounds its input first, as the settings say ([`BlockFloat::inputs`]); then, as the reference does, it adds each run of
//! elements' products that share both scales and multiplies the sum by the input's scale and then the weights' ([`Split`]). A
//! product that doesn't round its input is that of the decoded values.

#![forbid(unsafe_code)]

mod table;
#[cfg(feature = "testing")]
pub mod testing;

pub use table::{ScaledGather, ScaledRows};

use std::ops::Range;

use rheon_core::{
    BlockEncoding, DType, Dense, DenseLayout, DenseMatrix, DenseTensors, Error, Files, FromFiles,
    HostMatrix, Layout, Minifloat, Numbers, PLAIN, QuantFormat, Result, ScaleRule, TensorDesc,
    TensorSource, TensorView, Unchanged, part_of, unknown_encoding,
};
use serde::Deserialize;

/// What a block's largest magnitude is raised to when a product rounds its input in blocks: as checkpoints of FP8 weights with
/// `dynamic` inputs were made.
pub const INPUT_FLOOR: f32 = 1e-4;

/// The format, as an op-family parameter: one checkpoint's block of FP8 matrices, and how its products round their inputs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(try_from = "Settings")]
pub struct BlockFloat {
    /// Rows and columns of an FP8 matrix's block; zeros where a checkpoint's files say nothing of either: then none of its matrices is
    /// quantized.
    pub block: [usize; 2],
    /// How a product with a quantized matrix rounds its input; `None`, it doesn't.
    pub inputs: Option<BlockEncoding>,
    /// What routed experts' matrices are stored in, [`Minifloat::E2M1`] or [`Minifloat::E4M3`], if files say.
    pub experts: Option<Minifloat>,
}

/// The types that a `quantization_config` names for routed experts, and what they are.
const EXPERT_TYPES: [(&str, Minifloat); 2] = [("fp4", Minifloat::E2M1), ("fp8", Minifloat::E4M3)];

/// A checkpoint's `quantization_config`.
#[derive(Deserialize)]
struct Settings {
    quant_method: String,
    #[serde(default)]
    fmt: Option<String>,
    activation_scheme: String,
    weight_block_size: [usize; 2],
    #[serde(default)]
    scale_fmt: Option<String>,
    #[serde(default)]
    expert_dtype: Option<String>,
}

/// Reads `quant_method` `fp8`, `fmt` `e4m3` if named, `scale_fmt` `ue8m0` and `weight_block_size`. With `activation_scheme`
/// `dynamic`, a product rounds its input to E4M3 in blocks of the block's columns, each scale the power of two at or above the
/// block's largest magnitude, at least [`INPUT_FLOOR`], over 448. `expert_dtype`, if given, is `fp4` or `fp8`.
impl TryFrom<Settings> for BlockFloat {
    type Error = Error;

    fn try_from(settings: Settings) -> Result<Self> {
        let refuse = |what: &str, value: &str| {
            Err(Error::InvalidConfig(format!(
                "block-scaled weights with {what} {value}"
            )))
        };
        if settings.quant_method != "fp8" {
            return refuse("quant_method", &settings.quant_method);
        }
        if let Some(fmt) = settings.fmt.as_deref().filter(|fmt| *fmt != "e4m3") {
            return refuse("fmt", fmt);
        }
        if settings.scale_fmt.as_deref() != Some("ue8m0") {
            return refuse(
                "scale_fmt",
                settings.scale_fmt.as_deref().unwrap_or("unnamed"),
            );
        }
        let [rows, cols] = settings.weight_block_size;
        if rows == 0 || cols == 0 {
            return refuse("blocks of", &format!("{rows} × {cols}"));
        }
        let inputs = match settings.activation_scheme.as_str() {
            "dynamic" => BlockEncoding::new(
                Minifloat::E4M3,
                cols,
                Minifloat::E8M0,
                INPUT_FLOOR,
                ScaleRule::PowerUp,
            )?,
            other => return refuse("activation_scheme", other),
        };
        let mut experts = None;
        if let Some(dtype) = settings.expert_dtype.as_deref() {
            let known = EXPERT_TYPES.iter().find(|(name, _)| *name == dtype);
            let Some((_, known)) = known else {
                return refuse("expert_dtype", dtype);
            };
            experts = Some(*known);
        }
        Ok(Self {
            block: [rows, cols],
            inputs: Some(inputs),
            experts,
        })
    }
}

impl FromFiles for BlockFloat {
    /// What the config's `quantization_config` says, which nothing else does, and the call.
    fn from_files(files: &Files<'_>, said: Option<&Self>) -> Result<Self> {
        let mut read = None;
        for (name, section) in files.sections() {
            let from = format!("config.json's {name}");
            if name != "quantization_config" {
                return Err(Error::InvalidConfig(format!(
                    "{from} describes another quantization than blocks of small floats"
                )));
            }
            let section = Self::deserialize(section).map_err(|error| {
                Error::InvalidConfig(format!(
                    "{from} doesn't describe blocks of small floats: {error}"
                ))
            })?;
            read = Some((from, section));
        }
        match (read, said) {
            (Some((from, read)), Some(said)) => {
                // Either may say nothing of experts.
                let experts = said.experts.or(read.experts);
                let said = Self { experts, ..*said };
                let experts = read.experts.or(experts);
                if (Self { experts, ..read }) == said {
                    return Ok(said);
                }
                Err(Error::InvalidConfig(format!(
                    "block-scaled matrices: {read:?} by {from}, {said:?} by the call"
                )))
            }
            (Some((_, read)), None) => Ok(read),
            (None, Some(said)) => Ok(*said),
            (None, None) => Ok(Self {
                block: [0, 0],
                inputs: None,
                experts: None,
            }),
        }
    }

    /// A quantized one has files that say how, and an FP8 one a scale for each block they say.
    fn agrees(&self, source: &impl TensorSource, name: &str, _: Option<usize>) -> Result<()> {
        if Self::held(source, name) != Some(true) {
            return Ok(());
        }
        let [rows, cols] = self.block;
        if rows == 0 || cols == 0 {
            return Err(Error::InvalidConfig(format!(
                "{name} is in blocks of small floats, and config.json has no quantization_config, which says how its products round"
            )));
        }
        let raw = |part: &str| source.raw(&format!("{name}.{part}"));
        let (Some(("F8_E4M3", &[own, width], _)), Some((_, scales, _))) =
            (raw("weight"), raw("scale"))
        else {
            return Ok(());
        };
        if *scales == [own.div_ceil(rows), width / cols] && width.is_multiple_of(cols) {
            return Ok(());
        }
        Err(Error::InvalidConfig(format!(
            "{name}, {own} × {width}, is stored with {scales:?} scales, and said to have one a block of {rows} × {cols}"
        )))
    }

    /// And is of the type that they say routed experts are stored in.
    fn expert_agrees(
        &self,
        source: &impl TensorSource,
        name: &str,
        cols: Option<usize>,
    ) -> Result<()> {
        self.agrees(source, name, cols)?;
        let Some(said) = self.experts else {
            return Ok(());
        };
        let stored = (source.raw(&format!("{name}.weight"))).and_then(|(dtype, ..)| element(dtype));
        if stored == Some(said) {
            return Ok(());
        }
        let stored = stored.map_or_else(|| "unquantized".to_owned(), type_name);
        Err(Error::InvalidConfig(format!(
            "{name} is stored as {stored}, and its expert_dtype is said to be {}",
            type_name(said)
        )))
    }
}

/// What a quantized matrix holds whose weight's type is `dtype`, if one does.
fn element(dtype: &str) -> Option<Minifloat> {
    match dtype {
        "F8_E4M3" => Some(Minifloat::E4M3),
        "I8" => Some(Minifloat::E2M1),
        _ => None,
    }
}

/// `what`, as a config names it, or as it is if it names none.
fn type_name(what: Minifloat) -> String {
    let named = EXPERT_TYPES.iter().find(|(_, it)| *it == what);
    named.map_or_else(|| format!("{what:?}"), |(name, _)| (*name).to_owned())
}

/// The tensors of a quantized matrix, after its name, in order.
const PARTS: [&str; 2] = ["weight", "scale"];

impl QuantFormat for BlockFloat {
    const NAME: &'static str = "block-float";
    type Layout = BlockLayout;
    type Tensors<'a> = BlockTensors<'a>;

    fn unquantized(matrix: DenseMatrix<'_>) -> BlockTensors<'_> {
        BlockTensors {
            layout: BlockLayout::Dense(matrix.layout()),
            shape: matrix.shape(),
            parts: vec![matrix.view().clone()],
        }
    }

    fn part_names(layout: &BlockLayout, name: &str) -> Vec<String> {
        match layout {
            BlockLayout::Dense(layout) => Dense::part_names(layout, name),
            BlockLayout::Fp8 { .. } | BlockLayout::Fp4 { .. } => {
                PARTS.map(|part| format!("{name}.{part}")).into()
            }
        }
    }

    fn matrix_of(tensor: &str) -> Option<&str> {
        part_of(tensor, &PARTS).or_else(|| Dense::matrix_of(tensor))
    }

    /// FP8 if its weight is `F8_E4M3`, FP4 if `I8`, each with `F8_E8M0` scales; unquantized if its weight has a [`DType`]. An FP4
    /// matrix's block is its columns over its scales'.
    fn matrix<'a>(
        &self,
        source: &'a impl TensorSource,
        name: &str,
        cols: Option<usize>,
    ) -> Result<BlockTensors<'a>> {
        let [weight, scale] = PARTS.map(|part| format!("{name}.{part}"));
        let Some((dtype, shape, _)) = source.raw(&weight) else {
            return match Dense.matrix(source, name, cols)? {
                DenseTensors::Plain(matrix) => Ok(Self::unquantized(matrix)),
                DenseTensors::Escaped(_) => Err(escaped_refused()),
            };
        };
        let &[rows, stored] = shape else {
            return Err(Error::Shape(format!("{weight} is {shape:?}, not a matrix")));
        };
        let Some(("F8_E8M0", &[_, scales], _)) = source.raw(&scale) else {
            return Err(Error::InvalidConfig(format!(
                "{name} has no F8_E8M0 scales of a matrix"
            )));
        };
        let (layout, cols) = match dtype {
            "F8_E4M3" => (
                BlockLayout::Fp8 {
                    block: self.block,
                    offset: 0,
                    inputs: self.inputs,
                },
                stored,
            ),
            "I8" => {
                let cols = stored
                    .checked_mul(2)
                    .ok_or_else(|| Error::Shape(format!("{weight} of {stored} bytes a row")))?;
                let block = cols
                    .checked_div(scales)
                    .filter(|block| block * scales == cols);
                let block = block.ok_or_else(|| {
                    Error::Shape(format!("{cols} columns of {name} in {scales} blocks"))
                })?;
                (
                    BlockLayout::Fp4 {
                        block,
                        inputs: self.inputs,
                    },
                    cols,
                )
            }
            other => return Err(Error::Shape(format!("{weight} of type {other}"))),
        };
        let parts = [weight, scale].map(|name| source.any(&name));
        let [Some(values), Some(scales)] = parts else {
            return Err(Error::Shape(format!(
                "{name}'s tensors aren't whole values"
            )));
        };
        BlockTensors::new(layout, [rows, cols], &[values, scales])
    }

    /// Quantized if its weight is `F8_E4M3` or `I8`, with `F8_E8M0` scales; else unquantized if its weight is of floats.
    fn held(source: &impl TensorSource, name: &str) -> Option<bool> {
        let weight = format!("{name}.weight");
        if let Some((dtype, ..)) = source.raw(&weight) {
            let scaled = (source.raw(&format!("{name}.scale")))
                .is_some_and(|(dtype, ..)| dtype == "F8_E8M0");
            return (scaled && element(dtype).is_some()).then_some(true);
        }
        (source.tensor(&weight).is_some())
            .then(|| Dense::held(source, name))
            .flatten()
    }

    /// A quantized one's decode to `f32`.
    fn row_type(layout: &BlockLayout) -> DType {
        match layout {
            BlockLayout::Dense(layout) => Dense::row_type(layout),
            BlockLayout::Fp8 { .. } | BlockLayout::Fp4 { .. } => DType::F32,
        }
    }

    /// How they round their inputs, if they do.
    fn arithmetic(&self) -> Numbers {
        let rounds = self.inputs.map(|inputs| {
            let [element, scale] = [inputs.element(), inputs.scale()];
            let (block, floor) = (inputs.block(), inputs.floor());
            let how = format!(
                "rounded to {element:?} in blocks of {block}, scales {scale:?} by {:?} of at least {floor:e}",
                inputs.rule()
            );
            ("inputs".to_owned(), how)
        });
        rounds.into_iter().collect()
    }

    type Encoding = Unchanged;

    /// [`PLAIN`] alone.
    fn encoding(name: &str) -> Result<Unchanged> {
        if name == PLAIN {
            Ok(Unchanged)
        } else {
            Err(unknown_encoding::<Self>(name))
        }
    }
}

/// How one matrix of a checkpoint with [`BlockFloat`] weights is stored. Its tensors are bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockLayout {
    /// E4M3 values, `[rows, cols]`, and an E8M0 scale per block of `block`, `[ceil((offset + rows) / block[0]), cols / block[1]]`.
    Fp8 {
        /// Rows and columns of a block.
        block: [usize; 2],
        /// Rows of the first block before the first row: 0 for a whole matrix, more for rows of one that start inside a block.
        offset: usize,
        /// How a product rounds its input.
        inputs: Option<BlockEncoding>,
    },
    /// E2M1 values two to a byte, `[rows, cols / 2]`, and an E8M0 scale per `block` values of a row, `[rows, cols / block]`.
    Fp4 {
        /// Values of a row that share a scale.
        block: usize,
        /// How a product rounds its input.
        inputs: Option<BlockEncoding>,
    },
    /// Left unquantized.
    Dense(DenseLayout),
}

/// How a quantized [`BlockLayout`]'s values share their scales.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Scaling {
    /// The values' element type.
    pub element: Minifloat,
    /// Values of a row that share a scale.
    pub block: usize,
    /// Rows that share a row of scales.
    pub shared: usize,
    /// Rows of the first shared row of scales before the first row.
    pub offset: usize,
}

impl Scaling {
    /// The scale codes of `rows` rows of `cols` values, `cols / block` a row, from `stored`, the layout's scales, of which rows may
    /// share one row.
    ///
    /// # Panics
    ///
    /// If `stored` doesn't hold them.
    pub fn row_scales(&self, stored: &[u8], rows: usize, cols: usize) -> impl Iterator<Item = u8> {
        let per_row = cols / self.block;
        (0..rows).flat_map(move |row| {
            let at = (self.offset + row) / self.shared * per_row;
            stored[at..at + per_row].iter().copied()
        })
    }
}

impl BlockLayout {
    /// How its values share their scales; `None` for unquantized ones.
    pub const fn scaling(&self) -> Option<Scaling> {
        match *self {
            Self::Fp8 {
                block: [block_rows, block_cols],
                offset,
                ..
            } => Some(Scaling {
                element: Minifloat::E4M3,
                block: block_cols,
                shared: block_rows,
                offset,
            }),
            Self::Fp4 { block, .. } => Some(Scaling {
                element: Minifloat::E2M1,
                block,
                shared: 1,
                offset: 0,
            }),
            Self::Dense(_) => None,
        }
    }

    /// How a product with its matrices rounds its input; `None` for unquantized ones.
    pub const fn inputs(&self) -> Option<BlockEncoding> {
        match self {
            Self::Fp8 { inputs, .. } | Self::Fp4 { inputs, .. } => *inputs,
            Self::Dense(_) => None,
        }
    }
}

impl Layout for BlockLayout {
    fn parts(&self, rows: usize, cols: usize) -> Result<Vec<TensorDesc>> {
        let bytes = |shape: [usize; 2]| TensorDesc::new(DType::U8, shape);
        match *self {
            Self::Dense(layout @ DenseLayout::Plain(_)) => layout.parts(rows, cols),
            Self::Dense(DenseLayout::Escaped { .. }) => Err(escaped_refused()),
            Self::Fp8 {
                block: [block_rows, block_cols],
                offset,
                ..
            } => {
                let scale_rows = offset
                    .checked_add(rows)
                    .map(|end| end.div_ceil(block_rows.max(1)));
                match scale_rows {
                    Some(scale_rows)
                        if block_rows > 0
                            && block_cols > 0
                            && offset < block_rows
                            && cols.is_multiple_of(block_cols) =>
                    {
                        Ok(vec![
                            bytes([rows, cols]),
                            bytes([scale_rows, cols / block_cols]),
                        ])
                    }
                    _ => Err(Error::Shape(format!(
                        "{rows} × {cols} from row {offset} of blocks of {block_rows} × {block_cols}"
                    ))),
                }
            }
            Self::Fp4 { block, .. } => {
                if block == 0 || !block.is_multiple_of(2) || !cols.is_multiple_of(block) {
                    return Err(Error::Shape(format!("{cols} columns in blocks of {block}")));
                }
                Ok(vec![bytes([rows, cols / 2]), bytes([rows, cols / block])])
            }
        }
    }

    fn quantized(&self) -> bool {
        !matches!(self, Self::Dense(_))
    }

    /// Its values' type, as a `quantization_config` names it, and its blocks.
    fn numbers(&self) -> Numbers {
        let (fmt, block) = match self {
            Self::Fp8 { block, .. } => ("e4m3", format!("{} × {}", block[0], block[1])),
            Self::Fp4 { block, .. } => ("e2m1", block.to_string()),
            Self::Dense(_) => return Numbers::new(),
        };
        Numbers::from([("fmt".into(), fmt.into()), ("block".into(), block)])
    }

    /// Unless an FP8 matrix's rows share scales.
    fn row_wise(&self) -> bool {
        match self {
            Self::Fp8 { block, .. } => block[0] == 1,
            Self::Fp4 { .. } | Self::Dense(_) => true,
        }
    }
}

/// The host tensors of one matrix in a checkpoint with [`BlockFloat`] weights, checked against its layout.
#[derive(Clone, Debug)]
pub struct BlockTensors<'a> {
    layout: BlockLayout,
    shape: [usize; 2],
    /// In the order of the layout's [parts](Layout::parts).
    parts: Vec<TensorView<'a>>,
}

impl<'a> BlockTensors<'a> {
    /// The matrix of `shape` stored as `layout` in `parts`, in the order of its [parts](Layout::parts). Fails unless they are as the
    /// layout says.
    pub fn new(layout: BlockLayout, shape: [usize; 2], parts: &[TensorView<'a>]) -> Result<Self> {
        let [rows, cols] = shape;
        let wanted = layout.parts(rows, cols)?;
        if !parts.iter().map(TensorView::desc).eq(&wanted) {
            let got: Vec<_> = parts.iter().map(TensorView::desc).collect();
            return Err(Error::Shape(format!(
                "a {rows} × {cols} matrix of {layout:?} in {got:?}, not {wanted:?}"
            )));
        }
        Ok(Self {
            layout,
            shape,
            parts: parts.to_vec(),
        })
    }

    /// How a product with it rounds its input; `None` if it isn't quantized.
    pub const fn inputs(&self) -> Option<BlockEncoding> {
        self.layout.inputs()
    }

    /// Its tensors, in the order of its layout's [parts](Layout::parts).
    pub fn parts(&self) -> &[TensorView<'a>] {
        &self.parts
    }
}

impl HostMatrix for BlockTensors<'_> {
    type Layout = BlockLayout;

    fn layout(&self) -> BlockLayout {
        self.layout
    }

    fn shape(&self) -> [usize; 2] {
        self.shape
    }

    fn rows(&self, range: Range<usize>) -> Result<Self> {
        let [rows, cols] = self.shape;
        if range.start > range.end || range.end > rows {
            return Err(Error::Shape(format!("rows {range:?} of {rows}")));
        }
        let (layout, parts) = match (self.layout, self.parts.as_slice()) {
            (
                BlockLayout::Fp8 {
                    block,
                    offset,
                    inputs,
                },
                [values, scales],
            ) => {
                let (start, end) = (offset + range.start, offset + range.end);
                let layout = BlockLayout::Fp8 {
                    block,
                    offset: start % block[0],
                    inputs,
                };
                let scales = scales.slice(start / block[0]..end.div_ceil(block[0]))?;
                (layout, vec![values.slice(range.clone())?, scales])
            }
            (layout, parts) => (
                layout,
                parts
                    .iter()
                    .map(|part| part.slice(range.clone()))
                    .collect::<Result<_>>()?,
            ),
        };
        Self::new(layout, [range.len(), cols], &parts)
    }

    /// Each value its element times its block's scale ([`split`](BlockTensors::split)), exactly.
    fn values(&self) -> Result<Vec<f32>> {
        let Some(split) = self.split() else {
            return DenseMatrix::new(self.parts[0].clone())?.values();
        };
        if split.cols == 0 {
            return Ok(Vec::new());
        }
        Ok((0..self.shape[0]).flat_map(|row| split.row(row)).collect())
    }
}

/// A quantized matrix's values apart from their scales: each value is its element times its block's scale.
#[derive(Clone, Debug, PartialEq)]
pub struct Split {
    /// Each value's element, row-major.
    pub elements: Vec<f32>,
    /// Each row's blocks' scales, row-major.
    pub scales: Vec<f32>,
    /// Values of a row that share a scale.
    pub block: usize,
    /// Values of a row.
    pub cols: usize,
}

impl Split {
    /// Row `row`'s values, each its element times its block's scale, exactly.
    ///
    /// # Panics
    ///
    /// If there is no such row.
    pub fn row(&self, row: usize) -> Vec<f32> {
        let elements = &self.elements[row * self.cols..][..self.cols];
        let scales = &self.scales[row * (self.cols / self.block)..];
        let scales = scales
            .iter()
            .flat_map(|&scale| std::iter::repeat_n(scale, self.block));
        elements
            .iter()
            .zip(scales)
            .map(|(element, scale)| element * scale)
            .collect()
    }
}

impl BlockTensors<'_> {
    /// Its elements and its rows' blocks' scales, decoded; `None` if it isn't quantized. A product with the reference's order
    /// multiplies each block's sum by its scales, so that a large scale meets the sum, not each element.
    pub fn split(&self) -> Option<Split> {
        let [rows, cols] = self.shape;
        let scaling = self.layout.scaling()?;
        let (element, block) = (scaling.element, scaling.block);
        if cols == 0 {
            return Some(Split {
                elements: Vec::new(),
                scales: Vec::new(),
                block,
                cols,
            });
        }
        let scales = (scaling.row_scales(self.parts[1].bytes(), rows, cols))
            .map(|code| Minifloat::E8M0.decode(code))
            .collect();
        let values: Vec<f32> = (0..=u8::MAX).map(|code| element.decode(code)).collect();
        let elements = (element.codes(self.parts[0].bytes()))
            .take(rows * cols)
            .map(|code| values[usize::from(code)])
            .collect();
        Some(Split {
            elements,
            scales,
            block,
            cols,
        })
    }
}

/// Escaped matrices are the dense format's: block-scaled checkpoints don't hold them.
const fn escaped_refused() -> Error {
    Error::Unsupported("escaped matrices in a block-scaled checkpoint")
}
