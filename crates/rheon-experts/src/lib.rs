//! Expert stores: where an expert's record comes from, and the slots it is loaded into.

#![forbid(unsafe_code)]

mod reader;
mod store;

pub use reader::{MemoryReader, Reader, SourceReader};
pub use store::OnDemand;
