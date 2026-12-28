//! Owner-local training of terms on resident expert projections.
#![forbid(unsafe_code)]

mod layout;
mod owner;
mod work;

pub use layout::{Layout, Product};
pub use owner::Owner;
pub use work::{Ranks, ResidentPass, TrainsExperts, owner_name};
