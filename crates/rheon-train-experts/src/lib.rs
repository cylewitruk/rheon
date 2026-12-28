//! Owner-local training of terms on resident expert projections.
#![forbid(unsafe_code)]

mod checkpoint;
mod layout;
mod owner;
mod work;

pub use checkpoint::PreparedOwner;
pub use layout::{Layout, Product};
pub use owner::Owner;
pub use work::{Ranks, ResidentPass, TrainsExperts, UpdatePeers, owner_name};
