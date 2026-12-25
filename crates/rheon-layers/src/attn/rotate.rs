//! Rotation of queries and keys by their position.

use std::f64::consts::PI;

use rheon_core::{Backend, DType, Error, Result, TensorDesc, backend::DeviceBuffer as _};

use crate::base::Contribution;

/// Invalid rotation dimensions or positions.
#[derive(Debug, thiserror::Error)]
pub enum RotationError {
    /// Rotation channels, width or stride are invalid.
    #[error("a rotation of {params:?}")]
    Channels {
        /// Supplied settings.
        params: RotateParams,
    },
    /// The position spans do not cover the input.
    #[error("{spans:?} for {rows} rows")]
    Positions {
        /// Position spans.
        spans: Vec<Span>,
        /// Number of rows.
        rows: usize,
    },
}

/// Frequencies of a rotation, one per pair of a head's turned channels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Frequencies {
    /// Channels that turn.
    pub dim: usize,
    /// The base of the wavelengths.
    pub theta: f64,
    /// How they are changed for longer sequences.
    pub scaling: Scaling,
}

impl Frequencies {
    /// `theta^-(2i / dim)` for each pair `i`, then scaled. Every step is rounded to `f32`.
    pub fn table(&self) -> Vec<f32> {
        (0..self.dim / 2)
            .map(|pair| {
                #[expect(clippy::cast_precision_loss, reason = "far below 2^24")]
                let exponent = (2 * pair) as f32 / self.dim as f32;
                // Closer than `f32`'s own power. Hosts may still differ in a last bit, so those that must agree share a table.
                #[expect(clippy::cast_possible_truncation, reason = "rounded")]
                let wave = f64::from(self.theta as f32).powf(f64::from(exponent)) as f32;
                self.scaling.scaled(1.0 / wave, pair, self)
            })
            .collect()
    }
}

/// Consecutive rows of one sequence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    /// Place of the first row in its sequence.
    pub start: usize,
    /// Number of rows.
    pub rows: usize,
}

/// Sizes of a rotation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RotateParams {
    /// Activation type, `T`.
    pub dtype: DType,
    /// Heads of a row.
    pub heads: usize,
    /// Channels of a head.
    pub dim: usize,
    /// The first channels of a head that turn, an even number; the others pass unchanged. All of them for most models.
    pub rotated: usize,
    /// Places from one row of a span to the next: 1, or a block's for keys that stand for blocks of rows.
    pub stride: usize,
    /// Which of a head's channels turn.
    pub channels: Channels,
    /// How the turned channels pair.
    pub pairs: Pairs,
}

/// Which of a head's channels turn: its first `rotated`, or its last.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Channels {
    /// The first.
    #[default]
    First,
    /// The last.
    Last,
}

/// How a rotation pairs the channels it turns: pair `i` is a first and a second channel, turned by frequency `i`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Pairs {
    /// Channel `i` of the first half with channel `i` of the second.
    #[default]
    Halves,
    /// Channels `2i` and `2i + 1`.
    Adjacent,
}

impl RotateParams {
    /// Native turn at a position. Round the angle in f32, then use f64 trigonometry.
    #[expect(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        reason = "specified f32 rounding points"
    )]
    pub fn turn(place: usize, frequency: f32, sign: f32) -> (f32, f32) {
        let angle = f64::from(place as f32 * frequency);
        (sign * angle.sin() as f32, angle.cos() as f32)
    }

    /// The channels of a head, `dim` wide, that turn, and pair `i`'s first and second of them.
    pub fn pair(&self, i: usize) -> (usize, usize) {
        let start = match self.channels {
            Channels::First => 0,
            Channels::Last => self.dim - self.rotated,
        };
        match self.pairs {
            Pairs::Halves => (start + i, start + self.rotated / 2 + i),
            Pairs::Adjacent => (start + 2 * i, start + 2 * i + 1),
        }
    }

    /// Whether it turns a head's first channels, paired by halves, as every backend does.
    pub fn plain(&self) -> bool {
        (self.channels, self.pairs) == (Channels::First, Pairs::Halves)
    }
}

/// Rotation of heads by their row's place.
pub trait Rotate: Backend {
    /// Encodes each head of each row of `x`, rotated: of its `rotated` channels that [`channels`](RotateParams::channels) names, pair
    /// `i` ([`RotateParams::pair`]) by `a = place · frequencies[i]`, where row `j` of a span is at `start + stride · j`.
    /// `T(first · cos(a) - second · sin(a))` and `T(second · cos(a) + first · sin(a))`, all in `f32`; the head's other channels are as
    /// they were. `frequencies` are `f32`, the first span's rows come first.
    fn rotate(
        &self,
        batch: &mut Self::Batch,
        params: &RotateParams,
        frequencies: &Self::Buffer,
        spans: &[Span],
        x: &Self::Buffer,
        out: &mut Self::Buffer,
    ) -> Result<()>;
}

/// Turning rows back by their place: the opposite of [`Rotate`], as a head's output carries the turned channels of the values it read.
pub trait Unrotate: Rotate {
    /// Encodes each head of each row of `x` turned by `-a` where [`Rotate::rotate`] turns it by `a`: `T(first · cos(a) + second ·
    /// sin(a))` and `T(second · cos(a) - first · sin(a))`, in `f32`. The head's other channels are as they were.
    fn unrotate(
        &self,
        batch: &mut Self::Batch,
        params: &RotateParams,
        frequencies: &Self::Buffer,
        spans: &[Span],
        x: &Self::Buffer,
        out: &mut Self::Buffer,
    ) -> Result<()>;
}

/// The input gradient of [`Rotate`].
pub trait RotateBack: Rotate {
    /// Encodes each head of each `f32` row of `dy` turned the opposite way, by `-a` where [`Rotate::rotate`] turned it by `a`:
    /// `first · cos(a) + second · sin(a)` and `second · cos(a) - first · sin(a)`, in `f32`. The head's other channels are as they were.
    fn rotate_back(
        &self,
        batch: &mut Self::Batch,
        params: &RotateParams,
        frequencies: &Self::Buffer,
        spans: &[Span],
        dy: &Self::Buffer,
        dx: Contribution<'_, Self>,
    ) -> Result<()>;
}

/// Checks the sizes of a [`Rotate::rotate`] call, before anything is encoded.
pub fn check_rotate<B: Backend>(
    params: &RotateParams,
    frequencies: &B::Buffer,
    spans: &[Span],
    x: &B::Buffer,
    out: &B::Buffer,
) -> Result<()> {
    let width = params.heads.checked_mul(params.dim).filter(|&w| w > 0);
    let turns = params.rotated.is_multiple_of(2) && (1..=params.dim).contains(&params.rotated);
    let width = width.filter(|_| turns && params.stride > 0);
    let width =
        width.ok_or_else(|| Error::mismatch(RotationError::Channels { params: *params }))?;
    TensorDesc::new(DType::F32, [params.rotated / 2]).check_bytes(frequencies.byte_len())?;
    let rows = TensorDesc::count_rows(params.dtype, width, x.byte_len())?;
    TensorDesc::new(params.dtype, [rows, width]).check_bytes(out.byte_len())?;
    let total = spans.iter().try_fold(0_usize, |all, span| {
        let last = span.rows.saturating_sub(1).checked_mul(params.stride)?;
        span.start.checked_add(last)?;
        all.checked_add(span.rows)
    });
    if total != Some(rows) {
        return Err(Error::mismatch(RotationError::Positions {
            spans: spans.to_vec(),
            rows,
        }));
    }
    Ok(())
}

/// How frequencies are changed for longer sequences.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Scaling {
    /// Not at all.
    None,
    /// Long waves are stretched by `factor`, short ones aren't, and those between are in between.
    Smoothed {
        /// The stretch.
        factor: f64,
        /// Waves longer than `original / low` are stretched in full.
        low: f64,
        /// Waves shorter than `original / high` aren't.
        high: f64,
        /// Positions that the model was made with.
        original: usize,
    },
    /// `YaRN`: pairs below a band keep their frequency, those above it are divided by `factor`,
    /// and those within it are mixed linearly. The band's ends are `dim · ln(original / (beta · 2π)) / (2 · ln(theta))` for
    /// `beta_fast` and `beta_slow`, the first floored and at least 0, the second ceiled and at most `dim - 1`, at least 10^-3 apart;
    /// in `f64`, the mix in `f32`. Attention isn't scaled. An `original` of 0 scales nothing.
    Yarn {
        /// The stretch.
        factor: f64,
        /// Positions that the model was made with.
        original: usize,
        /// Turns over `original` that end the band below.
        beta_fast: f64,
        /// Turns over `original` that end the band above.
        beta_slow: f64,
    },
}

impl Scaling {
    /// `frequency`, of pair `pair` of `frequencies`, scaled.
    fn scaled(self, frequency: f32, pair: usize, frequencies: &Frequencies) -> f32 {
        match self {
            Self::None => frequency,
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_precision_loss,
                reason = "rounded as the reference rounds"
            )]
            Self::Yarn {
                factor,
                original,
                beta_fast,
                beta_slow,
            } => {
                // As the reference, which scales nothing without positions it was made with.
                if original == 0 {
                    return frequency;
                }
                let dim = frequencies.dim as f64;
                let corrected = |turns: f64| {
                    dim * (original as f64 / (turns * 2.0 * PI)).ln()
                        / (2.0 * frequencies.theta.ln())
                };
                let low = corrected(beta_fast).floor().max(0.0);
                let high = corrected(beta_slow).ceil().min(dim - 1.0);
                let ramp =
                    ((pair as f32 - low as f32) / (high - low).max(1e-3) as f32).clamp(0.0, 1.0);
                let smooth = 1.0 - ramp;
                frequency / factor as f32 * (1.0 - smooth) + frequency * smooth
            }
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_precision_loss,
                reason = "rounded"
            )]
            Self::Smoothed {
                factor,
                low,
                high,
                original,
            } => {
                let length = (2.0 * PI) as f32 / frequency;
                let original = original as f64;
                if length > (original / low) as f32 {
                    return frequency / factor as f32;
                }
                if length < (original / high) as f32 {
                    return frequency;
                }
                let share = (original as f32 / length - low as f32) / (high - low) as f32;
                (1.0 - share) * frequency / factor as f32 + share * frequency
            }
        }
    }
}
