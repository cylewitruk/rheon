//! `[vulkan]`, which tunes [`Vulkan`].

use rheon::{
    builder::GpuChoice,
    vulkan::{TilePicks, Vulkan},
};
use rheon_settings::Section;
use serde::{Deserialize, Serialize};

use super::Mib;

/// `[vulkan]`.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(default)]
pub struct Tuning {
    /// Request a nonblocking i915 wait for short submissions where available.
    pub i915_wait: bool,
    /// Minimum average picks per tile, or no grouping if omitted.
    pub min_picks_per_tile: Option<TilePicks>,
    /// MiB of freed memory kept mapped for reuse; none for as much as the driver keeps.
    pub freed_kept_mib: Option<Mib>,
}

/// The driver's.
impl Default for Tuning {
    fn default() -> Self {
        let gpu = Vulkan::ordinal(0);
        Self {
            i915_wait: gpu.i915_wait(),
            min_picks_per_tile: gpu.min_picks_per_tile(),
            freed_kept_mib: None,
        }
    }
}

impl Section for Tuning {
    const NAME: &'static str = "vulkan";
}

impl Tuning {
    /// The driver of the GPU that `choice` names, tuned so.
    pub fn driver(self, choice: GpuChoice) -> Vulkan {
        let mut gpu = Vulkan::chosen(choice);
        if self.i915_wait {
            gpu = gpu.with_i915_wait();
        }
        if let Some(picks) = self.min_picks_per_tile {
            gpu = gpu.with_min_picks_per_tile(picks);
        }
        if let Some(kept) = self.freed_kept_mib {
            gpu = gpu.with_freed_kept(kept.bytes());
        }
        gpu
    }
}

#[cfg(test)]
mod tests {
    use rheon::builder::Purpose;
    use rheon_settings::{Layers, Result};

    use super::*;

    /// The driver of device 3 as `changes` tune it, and what of them nobody reads.
    fn read(changes: &[&str]) -> Result<(Vulkan, Vec<String>)> {
        let layers = (changes.iter()).try_fold(Layers::new(), |layers, c| layers.change(c))?;
        let mut settings = layers.settings()?;
        let gpu = settings.section::<Tuning>()?.driver(3.into());
        Ok((gpu, settings.unread()))
    }

    #[test]
    fn the_vulkan_driver_is_tuned_as_its_section_says() {
        let (plain, unread) = read(&[]).unwrap();
        assert_eq!((plain, unread), (Vulkan::ordinal(3), vec![]));
        assert_eq!(plain.freed_kept(Purpose::Experts), 1 << 30);

        let changes = [
            "vulkan.i915_wait=true",
            "vulkan.min_picks_per_tile=8",
            "vulkan.freed_kept_mib=12",
            "vulkan.min_pick_per_tile=4",
        ];
        let (gpu, unread) = read(&changes).unwrap();
        let wanted = Vulkan::ordinal(3)
            .with_i915_wait()
            .with_min_picks_per_tile(TilePicks::new(8).unwrap())
            .with_freed_kept(12 << 20);
        assert_eq!(gpu, wanted);
        assert_eq!(unread, ["vulkan.min_pick_per_tile"]);
    }

    #[test]
    fn a_vulkan_tile_has_no_more_picks_than_it_has_room_for() {
        for (picks, takes) in [(0, false), (1, true), (8, true), (9, false)] {
            let read = read(&[&format!("vulkan.min_picks_per_tile={picks}")]);
            assert_eq!(read.is_ok(), takes, "{picks}");
        }
    }
}
