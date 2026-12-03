//! Expert stores: where an expert's record comes from, and the slots it is loaded into.

#![forbid(unsafe_code)]

mod counts;
mod keep;
mod reader;
mod store;

pub use counts::Fading;
pub use keep::{Faded, Keep, Most, Popular, Popularity, Recent};
pub use reader::{MemoryReader, Reader, SourceReader};
pub use store::OnDemand;
