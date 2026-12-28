//! Applies terms only to the resident experts that own them.

use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{Arc, Mutex, PoisonError},
};

use rheon_core::{
    Backend, Batch as _, CacheRows, DType, DeviceBuffer as _, Error, ExpertKey, Experts,
    LayerExperts, ParamUse, QuantFormat, ReadBack, RecordArithmetic, Records as _, Result, Set,
    TensorDesc,
    capability::ResidentStore,
    pass::{ParameterOwner, TrainAttempt},
};
use rheon_layers::{
    base::{AddGradient, CopyRows, Elementwise, LinearGrad, TermBack, TermSlot},
    ffn::{self, Projection, SwigluGrads, SwigluParams, SwigluTerms, SwigluWeights},
    moe::{
        ExpertBackward, ExpertRows, MoeBlock, MoeCombine, MoeExpertsBack, Own, Swiglu,
        swiglu_record,
        terms::{
            EXPERT_TERM_ADD, LeasedMatrices, Picked, PickedBack, PickedSwiglu, expert_back_with,
            expert_with,
        },
    },
};
use rheon_parallel_expert::{
    BackwardId, ExpertCall, ExpertForward, ExpertParallel, ExpertPlan, ExpertWork, OwnerVersion,
    Placement, ServeError, Update, UpdateError,
};
use rheon_train::{Optimizer, add_partial};

use crate::{
    Owner, Product,
    owner::{Pending, Picks, State, Version},
};

/// The resident owner and update state of a single-rank training pass.
pub struct Ranks<B: Backend, Q: QuantFormat, T: TermBack<B>, O: Optimizer<B>, S> {
    /// The routing rank's expert owner.
    pub local: Arc<Owner<B, Q, T, O, S>>,
    placement: Placement,
    layers: BTreeSet<u16>,
    selected: Mutex<OwnerVersion>,
    active: Mutex<Option<Update>>,
}

impl<B, Q, T, O, S> Ranks<B, Q, T, O, S>
where
    B: Backend,
    Q: QuantFormat,
    T: TermBack<B>,
    O: Optimizer<B>,
{
    /// Configures a pass whose experts and terms belong to the routing rank.
    pub fn local(local: Arc<Owner<B, Q, T, O, S>>, placement: &Placement) -> Result<Self> {
        let rank = placement.routing();
        let layout = local.layout();
        if layout.rank() != rank || placement.owners().any(|(_, owner)| owner != rank) {
            return Err(Error::mismatch(UpdateError::Layout));
        }
        let layers = layout
            .products()
            .iter()
            .map(|product| product.key.layer)
            .collect();

        Ok(Self {
            local,
            placement: placement.clone(),
            layers,
            selected: Mutex::default(),
            active: Mutex::default(),
        })
    }

    /// The pass using this owner and its resident store.
    pub fn into_pass(self) -> ResidentPass<B, Q, T, O, S>
    where
        S: ResidentStore<B> + Clone,
    {
        ExpertParallel::new(
            Arc::clone(&self.local.backend),
            self.placement.clone(),
            Arc::new(()),
            self.local.store.clone(),
        )
        .working(self)
    }

    /// The selected version of this owner's terms.
    pub fn selected(&self) -> OwnerVersion {
        *self.selected.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The training stamp or the selected base of an inference forward.
    fn update(&self, id: Option<BackwardId>) -> Result<Update> {
        if id.is_some() && !self.layers.is_empty() {
            self.active_update()
        } else {
            let base = self.selected();
            Ok(Update {
                attempt: TrainAttempt {
                    id: 0,
                    base: base.count,
                },
                base,
            })
        }
    }

    /// The update whose local expert tape can be changed.
    fn active_update(&self) -> Result<Update> {
        self.active
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .ok_or_else(|| Error::contract(UpdateError::Attempt))
    }
}

impl<B, Q, T, O, S> ExpertPlan for Ranks<B, Q, T, O, S>
where
    B: Backend,
    Q: QuantFormat,
    T: TermBack<B>,
    O: Optimizer<B>,
{
    fn trains(&self, layer: u16) -> bool {
        self.layers.contains(&layer)
    }

    fn training_uses(&self, uses: &mut Vec<ParamUse>) {
        uses.extend(self.layers.iter().copied().map(ParamUse::Experts));
    }

    fn parameter_owners(&self, into: &mut Vec<ParameterOwner>) {
        if !self.layers.is_empty() {
            let layout = self.local.layout();
            into.push(ParameterOwner {
                name: owner_name(layout.rank()),
                instance: layout.instance(),
                version: self.selected().id,
            });
        }
    }

    fn begin(&self, attempt: TrainAttempt) -> Result<()> {
        if self.layers.is_empty() {
            return Ok(());
        }
        let mut active = self.active.lock().unwrap_or_else(PoisonError::into_inner);
        if active.is_some() {
            return Err(Error::contract(UpdateError::Attempt));
        }
        let update = Update {
            attempt,
            base: self.selected(),
        };
        self.local.begin(update, self.local.layout().bytes())?;

        *active = Some(update);
        Ok(())
    }

    fn prepare(&self, attempt: TrainAttempt) -> Result<()> {
        if self.layers.is_empty() {
            return Ok(());
        }
        let update = self.active_update()?;
        if update.attempt != attempt {
            return Err(Error::contract(UpdateError::Attempt));
        }
        self.local.prepare(update)
    }

    fn publish(&self, attempt: TrainAttempt) {
        let mut active = self.active.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(update) = active.filter(|update| update.attempt == attempt) {
            let stamp = OwnerVersion {
                id: attempt.id,
                count: attempt.base + 1,
            };
            *self.selected.lock().unwrap_or_else(PoisonError::into_inner) = stamp;
            debug_assert_eq!(update.candidate().ok(), Some(stamp));
            *active = None;
        }
    }

    fn discard(&self, attempt: TrainAttempt) {
        let mut active = self.active.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(update) = active.filter(|update| update.attempt == attempt) {
            self.local.discard(update);
            *active = None;
        }
    }
}

/// The name of this parameter owner.
pub fn owner_name(rank: u16) -> String {
    format!("expert-{rank}")
}

type Family<Q> = Set<Swiglu, Q, Own>;

/// Expert parallelism backed by one resident owner.
pub type ResidentPass<B, Q, T, O, S> =
    ExpertParallel<B, Family<Q>, (), S, (), Ranks<B, Q, T, O, S>>;

/// Forward and backward share the same native product bounds.
///
/// ```compile_fail,E0277
/// use rheon_core::Dense;
/// use rheon_layers::moe::MoeCombine;
/// use rheon_train_experts::TrainsExperts;
///
/// fn needs_owner<B: TrainsExperts<Dense>>() {}
/// fn can_route<B: MoeCombine>() {
///     needs_owner::<B>();
/// }
/// ```
#[diagnostic::on_unimplemented(
    message = "`{Self}` cannot train resident expert projections in `{Q}`",
    label = "this owner needs `TrainsExperts<{Q}>`"
)]
pub trait TrainsExperts<Q: QuantFormat>:
    MoeBlock<Swiglu, Q>
    + MoeExpertsBack<Swiglu, Q>
    + MoeCombine
    + LeasedMatrices<Q>
    + PickedSwiglu
    + LinearGrad
    + AddGradient
    + Elementwise
    + CopyRows
    + ReadBack
{
}

impl<B, Q> TrainsExperts<Q> for B
where
    B: MoeBlock<Swiglu, Q>
        + MoeExpertsBack<Swiglu, Q>
        + MoeCombine
        + LeasedMatrices<Q>
        + PickedSwiglu
        + LinearGrad
        + AddGradient
        + Elementwise
        + CopyRows
        + ReadBack,
    Q: QuantFormat,
{
}

impl<B, Q, T, O, S> ExpertForward<B, Family<Q>> for Ranks<B, Q, T, O, S>
where
    B: TrainsExperts<Q>,
    Q: QuantFormat,
    T: TermBack<B>,
    O: Optimizer<B>,
{
    fn forward(
        &self,
        backend: &B,
        batch: &mut B::Batch,
        call: ExpertCall<'_, B, Family<Q>>,
        x: &B::Buffer,
        out: &mut B::Buffer,
    ) -> Result<()> {
        self.local
            .forward_rows(backend, batch, self.update(call.id)?, call, x, out)
    }
}

impl<B, Q, T, O, S> ExpertWork<B, Family<Q>> for Ranks<B, Q, T, O, S>
where
    B: TrainsExperts<Q>,
    Q: QuantFormat,
    T: TermBack<B>,
    O: Optimizer<B>,
{
    fn backward(
        &self,
        backend: &B,
        batch: &mut B::Batch,
        call: ExpertCall<'_, B, Family<Q>>,
        back: ExpertBackward<'_, B>,
    ) -> Result<()> {
        if self.layers.is_empty() {
            return ().backward(backend, batch, call, back);
        }
        self.local
            .backward_rows(backend, batch, self.update(call.id)?, call, back)
    }
}

/// The picked rows reindexed in first-use order, independent of wire compaction.
fn provenance<B: Backend>(call: &ExpertCall<'_, B, impl Experts>) -> Picks {
    let mut rows = BTreeMap::new();
    let mut entries = Vec::new();
    for expert in &call.experts {
        let key = expert.lease.key();
        for (at, pick) in expert.picks.iter().enumerate() {
            let next = rows.len();
            let row = *rows.entry(pick.row).or_insert(next);
            let weight = expert.weights.get(at).copied().unwrap_or(1.0);
            entries.push((row, key.expert, weight.to_bits()));
        }
    }
    Picks {
        entries,
        arithmetic: call.arithmetic.clone(),
    }
}

/// One expert's term records.
fn slots<B, T, O>(version: &Version<B, T, O>, key: ExpertKey) -> SwigluTerms<'_, T::Record>
where
    B: Backend,
    T: TermBack<B>,
    O: Optimizer<B>,
{
    let at = |projection| {
        version
            .slots
            .get(&Product { key, projection })
            .map(|(record, _)| (record, EXPERT_TERM_ADD))
    };
    SwigluWeights {
        gate: at(Projection::Gate),
        up: at(Projection::Up),
        down: at(Projection::Down),
    }
}

/// Whether any of a SwiGLU's projection slots is present.
fn adapted<R>(slots: &SwigluTerms<'_, R>) -> bool {
    slots.gate.is_some() || slots.up.is_some() || slots.down.is_some()
}

/// Leases the term path's three native matrix handles.
fn matrices<B: TrainsExperts<Q>, Q: QuantFormat>(
    backend: &B,
    batch: &mut B::Batch,
    records: &LayerExperts<Family<Q>>,
    expert: &ExpertRows<B>,
) -> Result<SwigluWeights<B::Matrix>> {
    batch.wait(expert.lease.loaded());
    let [gate, up, down] = swiglu_record(records.params(), records.of(expert.lease.key())?)?;
    Ok(SwigluWeights {
        gate: backend.leased_matrix(gate, &expert.lease)?,
        up: backend.leased_matrix(up, &expert.lease)?,
        down: backend.leased_matrix(down, &expert.lease)?,
    })
}

/// Copies the selected rows to one native contiguous operand.
fn picked_rows<B: CopyRows>(
    backend: &B,
    batch: &mut B::Batch,
    rows: &B::Buffer,
    desc: &TensorDesc,
    indices: &[usize],
    stride: usize,
) -> Result<B::Buffer> {
    let mut selected = backend.alloc_unset(desc)?;
    backend.copy_indexed(batch, stride, rows, indices, &mut selected)?;
    Ok(selected)
}

/// Concatenates expert-ordered outputs into the caller's exact buffer.
fn pack_rows<B: CopyRows>(
    backend: &B,
    batch: &mut B::Batch,
    width: usize,
    parts: &[B::Buffer],
    out: &mut B::Buffer,
) -> Result<()> {
    let rows: Vec<_> = parts
        .iter()
        .map(|buffer| CacheRows {
            buffer,
            start: 0,
            rows: buffer.byte_len() / width,
        })
        .collect();
    backend.copy_rows(batch, width, &rows, out)
}

impl<B, Q, T, O, S> Owner<B, Q, T, O, S>
where
    B: TrainsExperts<Q>,
    Q: QuantFormat,
    T: TermBack<B>,
    O: Optimizer<B>,
{
    /// Records a forward and checks its leased routing layout.
    fn forward_rows(
        &self,
        backend: &B,
        batch: &mut B::Batch,
        update: Update,
        call: ExpertCall<'_, B, Family<Q>>,
        x: &B::Buffer,
        out: &mut B::Buffer,
    ) -> Result<()> {
        let mut state = self.state();
        let learn = (update.attempt.id != 0 && !call.experts.is_empty())
            .then(|| call.id.ok_or_else(|| Error::contract(UpdateError::Forward)))
            .transpose()?;
        let saved = learn.map(|id| (Pending::<B>::key(id), provenance(&call)));
        if let Some((key, _)) = &saved
            && active(&mut state, update)?.forwards.contains_key(key)
        {
            return Err(Error::contract(UpdateError::Attempt));
        }

        let version = state.version(update.base)?;
        let encoded = if call
            .experts
            .iter()
            .any(|expert| adapted(&slots(version, expert.lease.key())))
        {
            let ExpertCall {
                records,
                arithmetic,
                experts,
                ..
            } = call;
            let params = records.params();
            let width = params.rows(1).byte_len();
            let mut results = Vec::with_capacity(experts.len());
            batch.atomically(|batch| {
                for expert in experts {
                    let terms = slots(version, expert.lease.key());
                    let count = expert.picks.len();
                    let mut rows = backend.alloc_unset(&params.rows(count))?;
                    if adapted(&terms) {
                        let weights = weights(&expert);
                        let indices: Vec<_> = expert.picks.iter().map(|pick| pick.row).collect();
                        let x =
                            picked_rows(backend, batch, x, &params.rows(count), &indices, width)?;
                        let matrices = matrices(backend, batch, records, &expert)?;
                        expert_with::<B, Q, T>(
                            backend,
                            batch,
                            params,
                            (&matrices, arithmetic),
                            terms,
                            &Picked {
                                x: &x,
                                weights: &weights,
                            },
                            &mut rows,
                        )?;
                        batch.retain(expert.lease);
                    } else {
                        backend.moe_experts(
                            batch,
                            params,
                            records,
                            arithmetic,
                            x,
                            vec![expert],
                            &mut rows,
                        )?;
                    }
                    results.push(rows);
                }
                pack_rows(backend, batch, width, &results, out)
            })
        } else {
            ().forward(backend, batch, call, x, out)
        };
        if encoded.is_err() && learn.is_some() {
            state.pending = None;
        }
        encoded?;
        if let Some((key, saved)) = saved {
            active(&mut state, update)?
                .forwards
                .insert(key, Some(saved));
        }
        Ok(())
    }

    /// Uses a captured forward at most once, leaving only owner-local term gradients.
    fn backward_rows(
        &self,
        backend: &B,
        batch: &mut B::Batch,
        update: Update,
        call: ExpertCall<'_, B, Family<Q>>,
        back: ExpertBackward<'_, B>,
    ) -> Result<()> {
        if update.attempt.id == 0 && self.layout().products().is_empty() {
            self.state().version(update.base)?;
            if back.inputs.is_none() && back.weights.is_none() {
                return Err(Error::capability(ServeError::Frozen));
            }
            return ().backward(backend, batch, call, back);
        }

        let id = call
            .id
            .ok_or_else(|| Error::contract(UpdateError::Forward))?;
        let mut state = self.state();
        let key = Pending::<B>::key(id);
        let pending = active(&mut state, update)?;
        // Keep the consumed identity. A malformed backward for a live forward invalidates the
        // attempt, while a stale or duplicate request has no effect on otherwise valid work.
        let saved = pending
            .forwards
            .get_mut(&key)
            .and_then(Option::take)
            .ok_or_else(|| Error::mismatch(UpdateError::Forward))?;
        if saved != provenance(&call) {
            state.pending = None;
            return Err(Error::mismatch(UpdateError::Forward));
        }
        let State { base, pending, .. } = &mut *state;
        let pending = pending
            .as_mut()
            .ok_or_else(|| Error::contract(UpdateError::Attempt))?;
        let encoded = Self::differentiate(backend, batch, (base, pending), call, back);
        if encoded.is_err() {
            state.pending = None;
        }
        encoded
    }

    /// Records frozen or adapted expert backwards after the forward identity has been claimed.
    fn differentiate(
        backend: &B,
        batch: &mut B::Batch,
        (base, pending): (&Version<B, T, O>, &mut Pending<B>),
        call: ExpertCall<'_, B, Family<Q>>,
        back: ExpertBackward<'_, B>,
    ) -> Result<()> {
        if !call
            .experts
            .iter()
            .any(|expert| adapted(&slots(base, expert.lease.key())))
        {
            if back.inputs.is_some() || back.weights.is_some() {
                ().backward(backend, batch, call, back)?;
            }
            return Ok(());
        }

        let ExpertCall {
            records,
            arithmetic,
            experts,
            ..
        } = call;
        let ExpertBackward {
            x,
            dy,
            inputs,
            weights,
            ..
        } = back;
        let params = records.params();
        let dx_width = params.hidden * size_of::<f32>();
        let (mut input_parts, mut weight_parts) = (Vec::new(), Vec::new());
        batch.atomically(|batch| {
            for expert in experts {
                let count = expert.picks.len();
                let mut dx = inputs
                    .as_ref()
                    .map(|_| backend.alloc_unset(&f32_rows(params, count)))
                    .transpose()?;
                let mut dw = weights
                    .as_ref()
                    .map(|_| backend.alloc_unset(&TensorDesc::new(DType::F32, [count])))
                    .transpose()?;
                let terms = slots(base, expert.lease.key());
                if adapted(&terms) {
                    Self::backward_one(
                        backend,
                        batch,
                        (records, arithmetic),
                        (x, dy),
                        expert,
                        terms,
                        (dx.as_mut(), dw.as_mut()),
                        pending,
                    )?;
                } else if dx.is_some() || dw.is_some() {
                    backend.moe_experts_back(
                        batch,
                        params,
                        records,
                        arithmetic,
                        vec![expert],
                        ExpertBackward {
                            listed: None,
                            x,
                            dy,
                            inputs: dx.as_mut(),
                            weights: dw.as_mut(),
                        },
                    )?;
                }
                input_parts.extend(dx);
                weight_parts.extend(dw);
            }
            if let Some(out) = inputs {
                pack_rows(backend, batch, dx_width, &input_parts, out)?;
            }
            if let Some(out) = weights {
                pack_rows(backend, batch, size_of::<f32>(), &weight_parts, out)?;
            }
            Ok(())
        })
    }

    /// Replays the three products of one adapted expert and folds its gradient into the attempt.
    #[expect(
        clippy::too_many_arguments,
        reason = "all projection operands and destinations"
    )]
    fn backward_one(
        backend: &B,
        batch: &mut B::Batch,
        (records, arithmetic): (&LayerExperts<Family<Q>>, &RecordArithmetic),
        (x, dy): (&B::Buffer, &B::Buffer),
        expert: ExpertRows<B>,
        terms: SwigluTerms<'_, T::Record>,
        (dx, dw): (Option<&mut B::Buffer>, Option<&mut B::Buffer>),
        pending: &mut Pending<B>,
    ) -> Result<()> {
        let params = records.params();
        let key = expert.lease.key();
        let weights = weights(&expert);
        let indices: Vec<_> = expert.picks.iter().map(|pick| pick.row).collect();
        let count = indices.len();
        let x = picked_rows(
            backend,
            batch,
            x,
            &params.rows(count),
            &indices,
            params.rows(1).byte_len(),
        )?;
        let dy = picked_rows(
            backend,
            batch,
            dy,
            &f32_rows(params, count),
            &indices,
            f32_rows(params, 1).byte_len(),
        )?;
        let matrices = matrices(backend, batch, records, &expert)?;
        let allocate = |slot: TermSlot<&T::Record>| {
            slot.map(|(record, at)| T::grads(backend, record).map(|grad| (grad, at)))
                .transpose()
        };
        let mut grads: SwigluGrads<T::Grads> = SwigluWeights {
            gate: allocate(terms.gate)?,
            up: allocate(terms.up)?,
            down: allocate(terms.down)?,
        };

        expert_back_with::<B, Q, T>(
            backend,
            batch,
            params,
            (&matrices, arithmetic),
            ffn::trained(&terms, &mut grads)?,
            PickedBack {
                picked: Picked {
                    x: &x,
                    weights: &weights,
                },
                dy: &dy,
                dx,
                dw,
            },
        )?;
        batch.retain(expert.lease);
        for (projection, grad) in [
            (Projection::Gate, grads.gate),
            (Projection::Up, grads.up),
            (Projection::Down, grads.down),
        ] {
            if let Some((grad, _)) = grad {
                let part = T::gradients(T::finish(backend, batch, grad)?);
                add_partial(
                    backend,
                    batch,
                    pending.sums.entry(Product { key, projection }).or_default(),
                    part,
                )?;
            }
        }
        Ok(())
    }
}

/// The pending states of an active attempt only.
fn active<B: Backend, T: TermBack<B>, O: Optimizer<B>>(
    state: &mut State<B, T, O>,
    update: Update,
) -> Result<&mut Pending<B>> {
    state
        .pending
        .as_mut()
        .filter(|work| work.update == update)
        .ok_or_else(|| Error::contract(UpdateError::Attempt))
}

/// Rows of f32 cotangents of the expert's input or output.
fn f32_rows(params: &SwigluParams, rows: usize) -> TensorDesc {
    TensorDesc::new(DType::F32, [rows, params.hidden])
}

/// Picks of an expert in order, with default weight one.
fn weights<B: Backend>(expert: &ExpertRows<B>) -> Vec<f32> {
    if expert.weights.is_empty() {
        vec![1.0; expert.picks.len()]
    } else {
        expert.weights.clone()
    }
}
