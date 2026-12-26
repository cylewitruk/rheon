//! `[link]`, which tunes the links between hosts that `jaccl-rs` connects.

use rheon::settings::Section;
use rheon_transport_jaccl::{JacclRouted, Slots};
use serde::{Deserialize, Serialize};

/// `[link]`.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(default)]
pub struct Tuning {
    /// Frames of 4 KiB in each slot of the link for everything.
    pub large_frames: usize,
    /// The small link's, for requests and for replies, if there is one.
    pub small_frames: Option<[usize; 2]>,
    /// Frames of 4 KiB in each receive slot of a link over a routed set.
    pub routed_frames: usize,
    /// Whether a routed set measures every pair of its logical peers when it starts; every rank must say the same.
    pub measure: bool,
    /// On Linux, whether a routed set receives into memory the driver maps, and stages its sends there.
    pub mapped: [bool; 2],
    /// On Linux, the CPU a routed set's router runs on, if chosen.
    pub router_cpu: Option<usize>,
}

/// The links'.
impl Default for Tuning {
    fn default() -> Self {
        let Slots { large, small } = Slots::default();
        let routed = JacclRouted::new();
        Self {
            large_frames: large,
            small_frames: small,
            routed_frames: routed.slot_frames(),
            measure: routed.is_measured(),
            mapped: [false; 2],
            router_cpu: None,
        }
    }
}

impl Section for Tuning {
    const NAME: &'static str = "link";
}

impl Tuning {
    /// How the channels of a link between two hosts are cut.
    pub fn slots(&self) -> Slots {
        Slots {
            large: self.large_frames,
            small: self.small_frames,
        }
    }

    /// Routed sets, tuned so.
    pub fn routed(&self) -> JacclRouted {
        let [receives, staging] = self.mapped;
        let mut routed = JacclRouted::new()
            .frames(self.routed_frames)
            .mapped(receives, staging);
        if self.measure {
            routed = routed.measured();
        }
        if let Some(cpu) = self.router_cpu {
            routed = routed.router_cpu(cpu);
        }
        routed
    }
}

#[cfg(test)]
mod tests {
    use rheon::settings::Layers;

    use super::*;

    fn read(changes: &[&str]) -> Tuning {
        let layers =
            (changes.iter()).try_fold(Layers::new(), |layers, change| layers.change(change));
        let mut settings = layers.unwrap().settings().unwrap();
        settings.section().unwrap()
    }

    #[test]
    fn links_are_tuned_as_their_section_says() {
        let untuned = read(&[]);
        assert_eq!(untuned.slots(), Slots::default());
        assert_eq!(untuned.routed(), JacclRouted::new());

        let tuned = read(&[
            "link.large_frames=65",
            "link.small_frames=[3,7]",
            "link.routed_frames=9",
            "link.measure=true",
            "link.mapped=[true,false]",
            "link.router_cpu=2",
        ]);
        let slots = Slots {
            large: 65,
            small: Some([3, 7]),
        };
        assert_eq!(tuned.slots(), slots);
        let routed = JacclRouted::new()
            .frames(9)
            .measured()
            .mapped(true, false)
            .router_cpu(2);
        assert_eq!(tuned.routed(), routed);
    }
}
