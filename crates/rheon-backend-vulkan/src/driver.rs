//! What drives a Vulkan GPU, and how it is tuned.

use std::sync::Arc;

use rheon_cluster::{Driver, Map, Value};
use rheon_core::Result;
use rheon_devices::{Opens, Purpose};
use serde::{Deserialize, Serialize};

use crate::{Backend, moe};

/// A number of picks that no tile has.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("{0} picks a tile: expected 1..={max}", max = moe::TILE_PICKS)]
pub struct TilePicksError(pub usize);

/// Picks of a tile of a grouped projection: at least one, and as many as a tile has room for at most.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Deserialize, Serialize)]
#[serde(try_from = "usize", into = "usize")]
pub struct TilePicks(usize);

impl TilePicks {
    /// `picks` of them, if a tile may have so many.
    pub fn new(picks: usize) -> Result<Self, TilePicksError> {
        if (1..=moe::TILE_PICKS).contains(&picks) {
            Ok(Self(picks))
        } else {
            Err(TilePicksError(picks))
        }
    }

    /// How many.
    pub const fn get(self) -> usize {
        self.0
    }
}

impl TryFrom<usize> for TilePicks {
    type Error = TilePicksError;

    fn try_from(picks: usize) -> Result<Self, TilePicksError> {
        Self::new(picks)
    }
}

impl From<TilePicks> for usize {
    fn from(picks: TilePicks) -> Self {
        picks.0
    }
}

/// A Vulkan hardware GPU, counted before checking its capabilities.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Vulkan {
    ordinal: usize,
    /// Check forward pipelines when opening this device.
    preflight: bool,
    i915_wait: bool,
    min_picks_per_tile: Option<TilePicks>,
    freed_kept: Option<usize>,
}

impl Vulkan {
    /// The device `ordinal`, as Vulkan counts those of a host, tuned in no way.
    pub const fn ordinal(ordinal: usize) -> Self {
        Self {
            ordinal,
            preflight: false,
            i915_wait: false,
            min_picks_per_tile: None,
            freed_kept: None,
        }
    }

    /// Check the complete forward pipeline set when the builder opens this GPU.
    #[must_use]
    pub const fn inference(mut self) -> Self {
        self.preflight = true;
        self
    }

    /// Whether opening the device checks the forward pipelines as well as the expert ones.
    pub const fn preflight(&self) -> bool {
        self.preflight
    }

    /// Asks the i915 driver for a nonblocking wait for short submissions, where it is available ([`Backend::with_i915_wait`]).
    #[must_use]
    pub const fn with_i915_wait(mut self) -> Self {
        self.i915_wait = true;
        self
    }

    /// Groups the picks of a projection where a tile has `picks` of them on average or more ([`Backend::with_min_picks_per_tile`]); without
    /// this, none are grouped.
    #[must_use]
    pub const fn with_min_picks_per_tile(mut self, picks: TilePicks) -> Self {
        self.min_picks_per_tile = Some(picks);
        self
    }

    /// Keeps up to `bytes` of freed memory mapped for reuse ([`Backend::keep_freed`]); [as its purpose asks](Purpose::freed_kept) unless this is
    /// set.
    #[must_use]
    pub const fn with_freed_kept(mut self, bytes: usize) -> Self {
        self.freed_kept = Some(bytes);
        self
    }

    /// Which device it is, as Vulkan counts those of a host.
    pub const fn number(&self) -> usize {
        self.ordinal
    }

    /// Whether the i915 driver is asked for a wait.
    pub const fn i915_wait(&self) -> bool {
        self.i915_wait
    }

    /// The average picks a tile from which they are grouped, if they are.
    pub const fn min_picks_per_tile(&self) -> Option<TilePicks> {
        self.min_picks_per_tile
    }

    /// Bytes of freed memory kept for reuse by a device opened for `purpose`.
    pub const fn freed_kept(&self, purpose: Purpose) -> usize {
        match self.freed_kept {
            Some(bytes) => bytes,
            None => purpose.freed_kept(),
        }
    }
}

impl Driver for Vulkan {
    const NAME: &'static str = "vulkan";

    /// By its number: `vulkan0`.
    fn label(&self) -> String {
        format!("{}{}", Self::NAME, self.ordinal)
    }

    fn options(&self) -> Map<String, Value> {
        Map::from_iter([("ordinal".to_owned(), self.ordinal.into())])
    }
}

impl Opens for Vulkan {
    type Backend = Backend;
    type Hold = ();

    fn open(&self, purpose: Purpose) -> Result<(Arc<Backend>, ())> {
        let mut backend = if self.preflight() {
            Backend::inference(self.ordinal)?
        } else {
            Backend::on(self.ordinal)?
        };
        if let Some(picks) = self.min_picks_per_tile {
            backend = backend.with_min_picks_per_tile(picks);
        }
        if self.i915_wait {
            backend = backend.with_i915_wait()?;
        }
        backend.keep_freed(self.freed_kept(purpose));
        Ok((Arc::new(backend), ()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A routed decoder can check the forward pipelines with an expert store's memory defaults.
    #[test]
    fn forward_preflight_does_not_change_tuning() {
        let plain = Vulkan::ordinal(2).with_i915_wait();
        let inference = plain.inference();

        assert!(!plain.preflight());
        assert!(inference.preflight());
        assert_eq!(inference.options(), plain.options());
        assert_eq!(inference.label(), "vulkan2");
        assert_eq!(inference.i915_wait(), plain.i915_wait());
        assert_eq!(
            inference.freed_kept(Purpose::Experts),
            plain.freed_kept(Purpose::Experts)
        );
    }

    /// The original path is the default, and an occupancy counts live picks within a tile.
    #[test]
    fn grouping_is_opt_in_and_within_a_tile() {
        let plain = Vulkan::ordinal(2);
        assert_eq!(plain.min_picks_per_tile(), None);
        assert!(!plain.i915_wait());

        for picks in [0, 1, 5, 8, 9] {
            assert_eq!(TilePicks::new(picks).is_ok(), (1..=8).contains(&picks));
        }
        let picks = TilePicks::new(8).unwrap();
        let grouped = plain.with_min_picks_per_tile(picks);
        assert_eq!(grouped.min_picks_per_tile(), Some(picks));
        assert_eq!(grouped.options(), plain.options());
    }
}
