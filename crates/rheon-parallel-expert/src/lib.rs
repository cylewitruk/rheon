//! Expert parallelism: ranks run the experts that the placement gives them, and the rank that routes asks the others for theirs.
//!
//! [`ExpertParallel`] is a plan pass. It splits each layer of experts into this rank's part and a share for each other target that runs
//! some of them, and combines the results in the route's order. What gets a share run is a provider ([`Provides`]): [`Linked`] asks other
//! ranks over links, and [`serve`] is the loop of a rank that answers.

#![forbid(unsafe_code)]

mod back_request;
mod hello;
mod landing;
mod linked;
mod marks;
mod offer;
mod pass;
mod placement;
mod provider;
mod request;
mod serve;
#[cfg(feature = "testing")]
pub mod testing;
mod update;

pub use back_request::{AskedBackward, BACKWARD_TAG, BackwardId, BackwardShare, PickGradients};
pub use hello::{
    Acknowledged, Answers, ExpertTensors, FromCatalog, HandshakeError, Has, MatrixTensors, PIECE,
    Quantized, Runs, Told, agree, ask, described, differing, has, hear, of_rank, offered,
    peers_agree, quantized, tell, told_lengths,
};
pub use landing::{Copied, Exchange, Landing, Never, Reads};
pub use linked::Linked;
pub use marks::{Answered, LastAnswers, Mark, Marks, Sent};
pub use offer::{CannotRun, Offer, can_run};
pub use pass::{
    BackwardLowerer, ExchangeError, ExpertCall, ExpertForward, ExpertParallel, ExpertPlan,
    ExpertWork, Lowerer, ObservationError, Peers, SplitError,
};
pub use placement::Placement;
pub use provider::{
    Placed, Provides, ProvidesBackward, Share, StillUsed, Underway, finish_when_free, give_up,
};
pub use request::{Asked, experts, needed, pack, pack_into, packed_len, unpack};
pub use serve::{
    ServeError, serve, serve_by, serve_in_place, serve_requests, serve_training, serve_training_by,
    serve_with,
};

pub use update::{
    HEAD as UPDATE_HEAD, OwnerVersion, UPDATE_BACKWARD, UPDATE_CONTROL, UPDATE_FORWARD, Update,
    UpdateError, UpdateOwner, serve_updates,
};
