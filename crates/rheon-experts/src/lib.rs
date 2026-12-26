//! Expert stores: where an expert's record comes from, and the slots it is loaded into.

#![forbid(unsafe_code)]

pub mod arena;
mod by_worth;
mod counts;
mod hosted;
mod keep;
mod reader;
pub mod recording;
mod resident;
mod slots;
mod stacked;
mod store;
pub use store::PlacementError;
#[cfg(feature = "testing")]
pub mod testing;

pub use counts::Fading;
pub use hosted::Hosted;
pub use keep::{Faded, Keep, Most, PolicyError, Popular, Popularity, Ranked, Recent};
pub use reader::{AccessError, MemoryReader, Reader, SourceReader};
pub use recording::Recording;
pub use resident::Resident;
pub use stacked::{Home, Part, Slice, Stacked, Stacks, Ways};
pub use store::{ArenaSlots, Clearing, EqualSlots, OnDemand, Room, SizedSlots, SlotSize};
