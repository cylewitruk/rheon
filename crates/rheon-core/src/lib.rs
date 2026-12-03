//! Core types and traits for rheon.
//!
//! Dispatch is static throughout: backends, op families (in the `rheon-layers-*` crates), architectures and
//! expert stores are generic parameters, never trait objects. [`EngineApi`] is the one object-safe trait, so a
//! `rheon-dyn` adapter can box any engine without changing this crate.

#![forbid(unsafe_code)]

pub mod arch;
pub mod arithmetic;
pub mod backend;
pub mod capability;
pub mod dtype;
pub mod engine;
pub mod error;
pub mod experts;
pub mod host;
pub mod ir;
pub mod lower;
pub mod ops;
pub mod quant;
pub mod records;
pub mod sequence;
pub mod tensor;

pub use arch::{Architecture, Commit, SequenceState};
pub use arithmetic::{Profile, RecordArithmetic, WeightArithmetic};
pub use backend::{
    Backend, Batch, BatchId, BufferId, BufferWriter, CacheRows, Completion, DeviceBuffer, Frozen,
    Queue, QueueId, Signal,
};
pub use dtype::DType;
pub use engine::{EngineApi, TokenId};
pub use error::{Error, Result};
pub use experts::{ExpertKey, ExpertStore, Fill, Lease, Priority, Slot, SlotStatus};
pub use ops::{CombineOrder, PickId, Picks, RouteRow, Routing};
pub use quant::{Dense, DenseLayout, DenseMatrix, HostMatrix, Layout, QuantFormat};
pub use records::{
    Activations, Expert, ExpertCatalog, ExpertLayout, ExpertParams, Experts, LayerExperts,
    NoExpert, RecordLayout, RecordMatrix, RecordPart, Records, Set,
};
pub use sequence::{Boundary, Cut, Sequence, Staged, Step, StepSequence, StepSequences, Submitted};
pub use tensor::{TensorDesc, TensorSource, TensorView};
