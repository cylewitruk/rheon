//! Expert stores: where an expert's record comes from, and the slots it is loaded into.

#![forbid(unsafe_code)]

mod counts;
mod hosted;
mod keep;
mod reader;
mod resident;
mod stacked;
mod store;

pub use counts::Fading;
pub use hosted::Hosted;
pub use keep::{Faded, Keep, Most, Popular, Popularity, Recent};
pub use reader::{MemoryReader, Reader, SourceReader};
pub use resident::Resident;
pub use stacked::{Part, Slice, Stacked, Stacks};
pub use store::OnDemand;
