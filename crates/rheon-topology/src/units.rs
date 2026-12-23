//! Costs as a file writes them, kept in whole nanoseconds, bytes and operations, so that every host computes the same with them.

use rheon_settings::Error;
use serde::{Deserialize, Serialize};

/// Up to here a whole number is exact as the number a file has.
const LARGEST: f64 = 9_007_199_254_740_992.0;

/// `value` of `unit` as the whole number nearest to what an `f64` has of it, or why it can't be one.
fn whole(value: f64, unit: u64) -> Result<u64, Error> {
    #[expect(clippy::cast_precision_loss, reason = "units are far below 2^53")]
    let scaled = (value * unit as f64).round();
    // A little below zero would round to it.
    if value < 0.0 || !(0.0..LARGEST).contains(&scaled) {
        return Err(Error::new(format!(
            "{value} is negative, too large or no number"
        )));
    }

    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "whole, and in range"
    )]
    Ok(scaled as u64)
}

/// `whole` numbers in `unit`.
#[expect(clippy::cast_precision_loss, reason = "both are below 2^53")]
fn written(whole: u64, unit: u64) -> f64 {
    whole as f64 / unit as f64
}

/// A time, written in microseconds.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Deserialize, Serialize,
)]
#[serde(try_from = "f64", into = "f64")]
pub struct Micros(u64);

impl Micros {
    /// In nanoseconds.
    pub const fn nanos(self) -> u64 {
        self.0
    }
}

impl TryFrom<f64> for Micros {
    type Error = Error;

    fn try_from(micros: f64) -> Result<Self, Error> {
        whole(micros, 1_000).map(Self)
    }
}

impl From<Micros> for f64 {
    fn from(micros: Micros) -> Self {
        written(micros.0, 1_000)
    }
}

/// A size, written in GiB.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Deserialize, Serialize,
)]
#[serde(try_from = "f64", into = "f64")]
pub struct Gib(u64);

impl Gib {
    /// In bytes.
    pub const fn bytes(self) -> u64 {
        self.0
    }
}

impl TryFrom<f64> for Gib {
    type Error = Error;

    fn try_from(gib: f64) -> Result<Self, Error> {
        whole(gib, 1 << 30).map(Self)
    }
}

impl From<u32> for Gib {
    fn from(gib: u32) -> Self {
        Self(u64::from(gib) << 30)
    }
}

impl From<Gib> for f64 {
    fn from(gib: Gib) -> Self {
        written(gib.0, 1 << 30)
    }
}

/// A rate above zero, written in units of `UNIT` a second.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Deserialize, Serialize)]
#[serde(try_from = "f64", into = "f64")]
pub struct Rate<const UNIT: u64>(u64);

/// Bytes a second, written in Gb/s.
pub type GbitsS = Rate<125_000_000>;
/// Bytes a second, written in GB/s.
pub type GbytesS = Rate<1_000_000_000>;
/// Multiply-adds a second, written in thousands of millions.
pub type Gflops = Rate<1_000_000_000>;

impl<const UNIT: u64> Rate<UNIT> {
    /// Bytes, or operations, a second.
    pub const fn per_second(self) -> u64 {
        self.0
    }
}

impl<const UNIT: u64> TryFrom<f64> for Rate<UNIT> {
    type Error = Error;

    fn try_from(rate: f64) -> Result<Self, Error> {
        match whole(rate, UNIT)? {
            0 => Err(Error::new(format!(
                "{rate} isn't a rate, which is above zero"
            ))),
            rate => Ok(Self(rate)),
        }
    }
}

impl<const UNIT: u64> From<Rate<UNIT>> for f64 {
    fn from(rate: Rate<UNIT>) -> Self {
        written(rate.0, UNIT)
    }
}

/// Nanoseconds that `bytes` take at `per_second` bytes a second, a part of one counted whole.
pub fn nanos(bytes: u64, per_second: u64) -> u128 {
    (u128::from(bytes) * 1_000_000_000).div_ceil(per_second.into())
}
