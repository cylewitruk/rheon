//! Expert parallelism: ranks run the experts that the placement gives them, and the rank that routes asks the others for theirs.
//!
//! [`ExpertParallel`] is a plan pass. It splits each layer of experts into this rank's part and a request to each other rank that runs
//! some of them, and combines the replies in the route's order. [`serve`] is the loop of a rank that answers them.

#![forbid(unsafe_code)]

mod hello;
mod landing;
mod marks;
mod pass;
mod placement;
mod request;
mod serve;
#[cfg(feature = "testing")]
pub mod testing;

pub use hello::{
    Acknowledged, Answers, ExpertTensors, FromCatalog, HandshakeError, Has, MatrixTensors,
    Quantized, Runs, Told, agree, ask, described, differing, has, hear, of_rank, peers_agree,
    quantized, tell,
};
pub use landing::{Copied, Exchange, Landing, Never, Reads};
pub use marks::{Answered, LastAnswers, Mark, Marks, Sent};
pub use pass::{ExchangeError, ExpertParallel, Lowerer, ObservationError, Peers, SplitError};
pub use placement::Placement;
pub use request::{Asked, needed, pack, pack_into, packed_len, unpack};
pub use serve::{ServeError, serve, serve_by, serve_in_place, serve_with};
