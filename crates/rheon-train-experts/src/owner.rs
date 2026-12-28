//! One owner's immutable versions and in-progress gradients.

use std::{
    collections::{BTreeMap, btree_map::Entry},
    sync::{Arc, Mutex, MutexGuard, PoisonError},
};

use rheon_core::{
    Backend, Completion as _, DType, DeviceBuffer as _, Error, ExpertCatalog, QuantFormat,
    Queue as _, RecordArithmetic, Records as _, Result, Set, TensorDesc,
};
use rheon_layers::{
    base::{Term, TermBack, TermFile},
    moe::{Own, Swiglu, swiglu_record},
};
use rheon_parallel_expert::{BackwardId, OwnerVersion, Update, UpdateError};
use rheon_train::Optimizer;

use crate::layout::{Layout, Product, Slot};

/// A map of term records and their corresponding optimizer states.
type Slots<B, T, O> = BTreeMap<Product, (<T as Term<B>>::Record, <O as Optimizer<B>>::State)>;

/// An immutable base or candidate version.
pub struct Version<B: Backend, T: TermBack<B>, O: Optimizer<B>> {
    /// The version that selects these records.
    pub stamp: OwnerVersion,
    /// Terms and state kept together through an update.
    pub slots: Slots<B, T, O>,
}

/// The operand-independent provenance of an expert share.
#[derive(PartialEq)]
pub struct Picks {
    /// The same rows and weights in first-use row order.
    pub entries: Vec<(usize, u16, u32)>,
    /// How the matrices' weights participate.
    pub arithmetic: RecordArithmetic,
}

/// Work owned by one live update attempt, separate from published state.
pub struct Pending<B: Backend> {
    /// Who may access this attempt.
    pub update: Update,
    /// Each owner-local record's gradient so far.
    pub sums: BTreeMap<Product, Option<Vec<B::Buffer>>>,
    /// Forward metadata and consumed identities, retained until the attempt ends.
    pub forwards: BTreeMap<(u64, u32, u16), Option<Picks>>,
}

impl<B: Backend> Pending<B> {
    /// A forward's identity, as a map key.
    pub fn key(id: BackwardId) -> (u64, u32, u16) {
        (id.step, id.occurrence, id.layer)
    }
}

/// The state behind a local owner or its serving link.
pub struct State<B: Backend, T: TermBack<B>, O: Optimizer<B>> {
    /// The last selected committed version.
    pub base: Version<B, T, O>,
    /// A candidate that can only be selected by its exact version.
    pub candidate: Option<Version<B, T, O>>,
    /// The open attempt, until it prepares or is abandoned.
    pub pending: Option<Pending<B>>,
    /// The last accepted (base count, attempt), used to refuse delayed duplicates.
    pub last: Option<(u32, u64)>,
}

impl<B: Backend, T: TermBack<B>, O: Optimizer<B>> State<B, T, O> {
    /// Finds a specific base or candidate.
    pub fn version(&self, wanted: OwnerVersion) -> Result<&Version<B, T, O>> {
        if self.base.stamp == wanted {
            Ok(&self.base)
        } else {
            self.candidate
                .as_ref()
                .filter(|v| v.stamp == wanted)
                .ok_or_else(|| Error::mismatch(UpdateError::Version))
        }
    }
}

/// An executor, its frozen resident records, and privately trained projection terms.
pub struct Owner<B: Backend, Q: QuantFormat, T: TermBack<B>, O: Optimizer<B>, S> {
    /// The device that serves expert work.
    pub backend: Arc<B>,
    /// The owner-local training and service queue.
    pub queue: B::Queue,
    /// The expert records' layouts.
    pub catalog: Arc<ExpertCatalog<Set<Swiglu, Q, Own>>>,
    /// The fixed resident records.
    pub store: S,
    /// The optimizer of every local term.
    pub optimizer: O,
    state: Mutex<State<B, T, O>>,
    layout: Layout,
}

impl<B: Backend, Q: QuantFormat, T: TermBack<B>, O: Optimizer<B>, S> Owner<B, Q, T, O, S> {
    /// A fresh owner with zero optimizer state and an explicit, immutable term layout.
    pub fn new(
        rank: u16,
        on: (Arc<B>, B::Queue),
        catalog: Arc<ExpertCatalog<Set<Swiglu, Q, Own>>>,
        store: S,
        (terms, optimizer): (BTreeMap<Product, T::Record>, O),
    ) -> Result<Self>
    where
        T: TermFile<B>,
    {
        Self::with_term_layout(
            rank,
            on,
            catalog,
            store,
            (terms, optimizer),
            (T::KIND, T::configuration),
        )
    }

    /// Registers a term that supplies a stable kind and configuration without a file encoding.
    ///
    /// ```
    /// use std::{collections::BTreeMap, sync::Arc};
    /// use rheon_core::{Backend, Dense, ExpertCatalog, Result, Set};
    /// use rheon_layers::{base::TermBack, moe::{Own, Swiglu}};
    /// use rheon_train::Optimizer;
    /// use rheon_train_experts::{Owner, Product};
    ///
    /// fn owner<B: Backend, T: TermBack<B>, O: Optimizer<B>, S>(
    ///     on: (Arc<B>, B::Queue),
    ///     catalog: Arc<ExpertCatalog<Set<Swiglu, Dense, Own>>>,
    ///     store: S,
    ///     terms: BTreeMap<Product, T::Record>,
    ///     optimizer: O,
    /// ) -> Result<Owner<B, Dense, T, O, S>> {
    ///     Owner::with_term_layout(0, on, catalog, store, (terms, optimizer),
    ///         ("my_term", |_| BTreeMap::new()))
    /// }
    /// ```
    pub fn with_term_layout(
        rank: u16,
        on: (Arc<B>, B::Queue),
        catalog: Arc<ExpertCatalog<Set<Swiglu, Q, Own>>>,
        store: S,
        (terms, optimizer): (BTreeMap<Product, T::Record>, O),
        (kind, configuration): (&str, impl Fn(&T::Record) -> BTreeMap<&'static str, String>),
    ) -> Result<Self> {
        let (backend, queue) = on;
        let mut projections = Vec::with_capacity(terms.len());
        let mut slots = BTreeMap::new();
        for (product, term) in terms {
            let layer = catalog.layer(product.key.layer)?;
            let matrices = swiglu_record(layer.params(), layer.of(product.key)?)?;
            let matrix = &matrices[product.projection as usize];
            T::fits(&term, [matrix.rows, matrix.cols])?;
            let params = T::params(&term);
            projections.push(Slot {
                product,
                shape: [matrix.rows, matrix.cols],
                parameters: params.iter().map(|param| param.byte_len()).collect(),
                configuration: configuration(&term),
            });
            let state = optimizer.state(&backend, &params)?;
            slots.insert(product, (term, state));
        }

        Ok(Self {
            backend,
            queue,
            catalog,
            store,
            optimizer,
            state: Mutex::new(State {
                base: Version {
                    stamp: OwnerVersion::default(),
                    slots,
                },
                candidate: None,
                pending: None,
                last: None,
            }),
            layout: Layout::register(rank, kind, projections)?,
        })
    }

    /// What this owner can train.
    pub fn layout(&self) -> &Layout {
        &self.layout
    }

    /// Gives access to the records and optimizer states of exactly this version.
    pub fn read<R>(
        &self,
        version: OwnerVersion,
        read: impl FnOnce(&Slots<B, T, O>) -> R,
    ) -> Result<R> {
        Ok(read(&self.state().version(version)?.slots))
    }

    /// Serializes access to the local tapes and snapshots.
    pub(super) fn state(&self) -> MutexGuard<'_, State<B, T, O>> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Selects exactly the coordinator's base and starts a fresh try.
    pub fn begin(&self, update: Update, layout: &[u8]) -> Result<()> {
        update.candidate()?;
        if self.layout.bytes() != layout {
            return Err(Error::mismatch(UpdateError::Layout));
        }
        let mut state = self.state();
        let ordinal = (update.base.count, update.attempt.id);
        if state.last.is_some_and(|last| last >= ordinal) {
            return Err(Error::contract(UpdateError::Attempt));
        }

        state.version(update.base)?;
        if let Some(candidate) = state.candidate.take()
            && candidate.stamp == update.base
        {
            state.base = candidate;
        }
        state.last = Some(ordinal);
        state.pending = Some(Pending {
            update,
            sums: BTreeMap::new(),
            forwards: BTreeMap::new(),
        });
        Ok(())
    }

    /// Advances each record into a private candidate, even if it had zero picks.
    pub fn prepare(&self, update: Update) -> Result<()> {
        let stamp = update.candidate()?;
        let mut state = self.state();
        if state
            .pending
            .as_ref()
            .is_none_or(|work| work.update != update)
        {
            return Err(Error::contract(UpdateError::Attempt));
        }
        let pending = state
            .pending
            .take()
            .ok_or_else(|| Error::contract(UpdateError::Attempt))?;
        let backend = &*self.backend;
        let mut batch = self.queue.batch();
        let mut slots = BTreeMap::new();
        let mut zeros = BTreeMap::new();
        for (&key, (record, prior)) in &state.base.slots {
            let params = T::params(record);
            let gradients: Vec<_> = if let Some(Some(gradients)) = pending.sums.get(&key) {
                gradients.iter().collect()
            } else {
                for param in &params {
                    let bytes = param.byte_len();
                    if let Entry::Vacant(slot) = zeros.entry(bytes) {
                        slot.insert(backend.alloc(&TensorDesc::new(DType::U8, [bytes]))?);
                    }
                }
                params
                    .iter()
                    .map(|param| &zeros[&param.byte_len()])
                    .collect()
            };
            let (params, state) = self.optimizer.step(
                backend,
                &mut batch,
                (stamp.count, prior),
                &params,
                &gradients,
            )?;
            slots.insert(key, (T::rebuilt(record, params)?, state));
        }

        self.queue.commit(batch).wait_host()?;
        state.candidate = Some(Version { stamp, slots });
        Ok(())
    }

    /// Discards work or a candidate identified as unpublished by the coordinator.
    pub fn discard(&self, update: Update) {
        let mut state = self.state();
        if state
            .pending
            .as_ref()
            .is_some_and(|work| work.update == update)
        {
            state.pending = None;
        }
        if state.base.stamp == update.base
            && update.candidate().is_ok_and(|stamp| {
                state
                    .candidate
                    .as_ref()
                    .is_some_and(|candidate| candidate.stamp == stamp)
            })
        {
            state.candidate = None;
        }
    }
}
