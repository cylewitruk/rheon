//! Expert stores: where an expert's record comes from, and the slots it is loaded into.

#![forbid(unsafe_code)]

mod by_worth;
mod counts;
mod hosted;
mod keep;
mod reader;
pub mod recording;
mod resident;
mod stacked;
mod store;
#[cfg(feature = "testing")]
pub mod testing;

pub use counts::Fading;
pub use hosted::Hosted;
pub use keep::{Faded, Keep, Most, Popular, Popularity, Recent};
pub use reader::{MemoryReader, Reader, SourceReader};
pub use recording::Recording;
pub use resident::Resident;
pub use stacked::{Home, Part, Slice, Stacked, Stacks, Ways};
pub use store::OnDemand;
