//! A decoder's statistics and backward: its training plans' own stages lowered, and its terms' records trained.

use std::{
    collections::{BTreeMap, BTreeSet},
    num::{NonZeroUsize, ParseIntError},
    ops::Range,
    sync::Arc,
};

use rheon_core::{
    Backend, Boundary, Cut, DType, DeviceBuffer as _, Error, ParamKey, ParamUse, ProductKey, Queue,
    ReadBack, RecordArithmetic, Result, TensorDesc, TensorFile,
    capability::{Stats, Trains},
    ir::{
        self, Back, Backward, Bindings, Block, Bound, Effect, GradientUse, Passing, Stage,
        StepPlan, Training, ValueId, ValueKind, Wiring,
    },
    lower::{Captures, LowerCx},
    params::Lent,
};
use rheon_layers::{
    base::{
        Adapted, AddAt, AddGradient, Contribution, CopyRows, ExactTerm, Gather, LinearGrad,
        ProductGrads, SavesTerms, SlotVisit, TermBack, TermFile, TermRecords, TermSlot, TokenStats,
        TokenStatsBack, Version, copy_gradient, decode, encode, within,
    },
    residual::{Residual, ResidualBack, Streams as _},
};
use rheon_mixers::{StatesBack, TokenMixer, TokenMixerBack, TokenMixerSlots};
use rheon_states::{Freeze, Or, Pairing, Place, StateBack, States};

use super::{
    Decoder, DraftShortcut, FeedParams, FeedTerms, FeedWeights, KeptOf, MixerState, StateOf,
    TermsOf, TokenMixerParams, TokenMixerTerms, TokenMixerWeights, mixer_states,
};
use crate::{
    Asked, Blocking, DecoderError, DraftJoin, Ends, EndsBack, EndsSlots, EndsStats, ExpertPart,
    Feed, FeedBack, FeedSlots, JoinSlots, Model, StateBeside as _, TokenPart, TokenSlots, Work,
    experts::ExpertPartBack,
};

/// Training operands, product addresses and replacement records.
#[derive(Debug, thiserror::Error)]
pub enum TrainingError {
    /// The term address has an invalid part index.
    #[error("a term of no part, at {product}")]
    Part {
        /// Product address.
        product: ProductKey,
        /// Original failure.
        source: ParseIntError,
    },
    /// The term address has an invalid declaration index.
    #[error("a term of no declaration, at {product}")]
    Declaration {
        /// Product address.
        product: ProductKey,
        /// Original failure.
        source: ParseIntError,
    },
    /// Draft join training is unsupported.
    #[error("training a term of the layer that guesses' join")]
    Join,
    /// The lent gradient has no corresponding term.
    #[error("a gradient lent for {name}, which no term has")]
    Gradient {
        /// Name in the input.
        name: String,
    },
    /// Required backward wiring is missing.
    #[error("a backward without its {operand}")]
    Operand {
        /// Operation input.
        operand: &'static str,
    },
    /// No term exists at this product.
    #[error("cannot {operation} a missing term at {product}")]
    Missing {
        /// Requested action on the term.
        operation: &'static str,
        /// Product address.
        product: ProductKey,
    },
    /// The term has no parameters to update.
    #[error("a term at {product} with nothing to step")]
    NoParameters {
        /// Product address.
        product: ProductKey,
    },
    /// Two updates target one product.
    #[error("two terms for {product}")]
    Duplicate {
        /// Product address.
        product: ProductKey,
    },
    /// The incoming term set differs from the model.
    #[error("terms at {extra:?}, which the model hasn't, and none at the model's {missing:?}")]
    Products {
        /// Unexpected products.
        extra: Vec<String>,
        /// Absent products.
        missing: Vec<String>,
    },
    /// A term has a different addition point.
    #[error("the term at {product} added {at:?}, not {own_at:?} as the model's")]
    Placement {
        /// Product address.
        product: ProductKey,
        /// Requested index.
        at: AddAt,
        /// Model addition point.
        own_at: AddAt,
    },
    /// A backward cannot pass values or use several states.
    #[error("the backward of a part that uses several states or passes values")]
    MultiState,
}

/// The rows of each block of `blocking`, none for the whole chunk.
const fn rows_a_block(blocking: Blocking) -> Option<NonZeroUsize> {
    match blocking {
        Blocking::Whole => None,
        Blocking::Rows(rows) => Some(rows),
    }
}

/// The blocking of a head's statistics that take `block` rows at once, or the whole chunk.
const fn blocking(block: Option<NonZeroUsize>) -> Blocking {
    match block {
        None => Blocking::Whole,
        Some(rows) => Blocking::Rows(rows),
    }
}

/// Its head's statistics, of its training plans.
impl<M: Model, B, E: ExpertPart<B, M::Quant>, T: ExactTerm<B>, S: TermsOf<M, B>> Stats<B>
    for Decoder<M, B, E, T, S>
where
    B: Residual<M::Shortcut> + Residual<DraftShortcut<M>> + TokenStats + CopyRows,
    M::TokenMixer: TokenMixer<B, M::Quant>,
    M::Feed: Feed<B, M::Quant>,
    M::Tokens: TokenPart<B, M::Quant>,
    M::Ends: EndsStats<B, M::Quant, T>,
    M::Join: DraftJoin<B, M::Quant>,
{
    fn owns_stats(&self, block: &Block) -> bool {
        matches!(
            block,
            Block::HeadStats {
                targets: ValueKind::Tokens,
                ..
            }
        )
    }

    fn lower_stats(&self, stage: &Stage, cx: &mut LowerCx<'_, B, Self::State>) -> Result<()> {
        let Block::HeadStats { block, .. } = stage.block else {
            return Err(Error::capability(DecoderError::Block {
                block: stage.block.name(),
            }));
        };
        let (b, ends) = (&*self.backend, &self.loaded.ends);
        let (x, targets) = (
            cx.values.buffer(stage.inputs[0])?,
            cx.values.buffer(stage.inputs[1])?,
        );
        let rows = TensorDesc::count_rows(DType::U32, 1, targets.byte_len())?;
        let mut stats = b.alloc_unset(&TensorDesc::new(DType::F32, [rows, 2]))?;
        let head = M::Ends::borrow(&self.terms.ends);
        let inputs = [x, targets];
        let ends = (&ends.1, &head);
        <M::Ends as EndsStats<B, M::Quant, T>>::score_stats(
            b,
            cx.batch,
            &self.loaded.ends.0,
            ends,
            blocking(block),
            inputs,
            &mut stats,
        )?;
        cx.values.bind(stage.outputs[0], Bound::Buffer(stats))
    }

    fn statistics(&self, rows: usize) -> Result<Training> {
        let (b, ends) = (&*self.backend, &self.loaded.ends);
        let head = M::Ends::borrow(&self.terms.ends);
        let shape = [rows, self.loaded.shortcut.hidden()];
        let (wanted, budget) = self.head;
        let path = <M::Ends as EndsStats<B, M::Quant, T>>::path(
            b,
            (&ends.0, &head),
            shape,
            wanted,
            budget,
        )?;
        Ok(Training {
            uses: Vec::new(),
            head: rows_a_block(path),
        })
    }
}

/// Where a trained term's product is used: its part's, its declaration's, or the head's.
fn used(product: &ProductKey) -> Result<ParamUse> {
    match product.segments() {
        [parts, at, ..] if parts == "parts" => at.parse().map(ParamUse::Part).map_err(|source| {
            Error::request(TrainingError::Part {
                product: product.clone(),
                source,
            })
        }),
        [ends, ..] if ends == "ends" => Ok(ParamUse::Ends),
        [declared, at, ..] if declared == "declared" => {
            at.parse().map(ParamUse::Declared).map_err(|source| {
                Error::request(TrainingError::Declaration {
                    product: product.clone(),
                    source,
                })
            })
        }
        _ => Err(Error::capability(TrainingError::Join)),
    }
}

/// The records that a part's slots with terms read, by the slots' addresses: the part's own, and those of the declaration it runs,
/// by its number, if it reads any; or the head's.
struct Owners<'r, R> {
    own: TermRecords<&'r R>,
    declared: Option<(String, TermRecords<&'r R>)>,
}

impl<'r, R> Owners<'r, R> {
    /// Of `own` records alone.
    const fn own(own: TermRecords<&'r R>) -> Self {
        Self {
            own,
            declared: None,
        }
    }

    /// The same, beside `records` of declaration `declaration`'s.
    fn and_declared(self, declaration: u32, records: TermRecords<&'r R>) -> Self {
        Self {
            declared: Some((declaration.to_string(), records)),
            ..self
        }
    }

    /// The key of the record that the slot at `key` reads, and where it is added, if it has a term.
    fn of(&self, key: ProductKey) -> Result<Option<(ParamKey, AddAt)>> {
        if let Some((_, at)) = self.own.get(&key) {
            return Ok(Some((ParamKey::Term(key), *at)));
        }
        let Some((name, records)) = &self.declared else {
            return Ok(None);
        };
        let Some((_, at)) = records.get(&key) else {
            return Ok(None);
        };
        let rest = key.segments().get(2..).unwrap_or_default();
        let owner = ["declared", name.as_str()]
            .into_iter()
            .chain(rest.iter().map(String::as_str));
        Ok(Some((ParamKey::Term(ProductKey::new(owner)?), *at)))
    }
}

/// A visit that puts in each slot that has a term in `owners` the gradient in progress that `lent` lends for its record's key.
fn lend<'a, R, G, W, K>(
    lent: &'a impl Lent<G, W, K>,
    owners: &'a Owners<'_, R>,
) -> impl SlotVisit<G> + 'a {
    move |path: &[&str], slot: &mut TermSlot<G>| {
        if let Some((key, at)) = owners.of(ProductKey::new(path)?)?
            && let Some(grads) = lent.take(&key)
        {
            *slot = Some((grads, at));
        }
        Ok(())
    }
}

/// A visit that gives each slot's gradient in progress back to `lent`, under its record's key in `owners`.
fn give_back<'a, R, G, W, K>(
    lent: &'a impl Lent<G, W, K>,
    owners: &'a Owners<'_, R>,
) -> impl SlotVisit<G> + 'a {
    move |path: &[&str], slot: &mut TermSlot<G>| {
        if let Some((grads, _)) = slot.take() {
            let key = ProductKey::new(path)?;
            // Of a slot with no declaration's terms beside it, its own.
            let owner = if owners.declared.is_none() {
                ParamKey::Term(key)
            } else {
                let (owner, _) = owners.of(key)?.ok_or_else(|| {
                    Error::contract(TrainingError::Gradient {
                        name: path.join("."),
                    })
                })?;
                owner
            };
            lent.give(&owner, grads);
        }
        Ok(())
    }
}

/// The records of a mixer of `layer`'s `terms`, walked with `effects`, by their addresses in part `at`.
fn token_mixer_records<'t, M: Model, B: Backend, R: Send + Sync>(
    layer: (&TokenMixerParams<M, B>, &TokenMixerWeights<M, B>),
    effects: &[Effect],
    at: &str,
    terms: &'t TokenMixerTerms<M, B, R>,
) -> Result<TermRecords<&'t R>>
where
    M::TokenMixer: TokenMixerSlots<B, M::Quant>,
{
    let mut records = Gather::new();
    let mut borrowed = M::TokenMixer::borrow(terms);
    M::TokenMixer::slots(
        layer,
        &mut borrowed,
        effects,
        &mut within(at, &mut within("parts", &mut records)),
    )?;
    Ok(records.records())
}

/// The records of a feed of `layer`'s `terms`, by their addresses in part `at`.
fn feed_records<'t, M: Model, B: Backend, R: Send + Sync>(
    layer: (&FeedParams<M, B>, &FeedWeights<M, B>),
    at: &str,
    terms: &'t FeedTerms<M, B, R>,
) -> Result<TermRecords<&'t R>>
where
    M::Feed: FeedSlots<B, M::Quant>,
{
    let mut records = Gather::new();
    let mut borrowed = M::Feed::borrow(terms);
    M::Feed::slots(
        layer,
        &mut borrowed,
        &mut within(at, &mut within("parts", &mut records)),
    )?;
    Ok(records.records())
}

/// An `f32` gradient of `rows` rows of `width` values, to be written.
fn gradient<B: Backend>(backend: &B, [rows, width]: [usize; 2]) -> Result<B::Buffer> {
    backend.alloc_unset(&TensorDesc::new(DType::F32, [rows, width]))
}

/// What the gradient of rows of `desc`'s shape is: the same shape, `f32`.
fn gradient_of<B: Backend>(backend: &B, desc: &TensorDesc) -> Result<B::Buffer> {
    backend.alloc_unset(&TensorDesc::new(DType::F32, desc.shape.clone()))
}

/// Value `id` of the wiring, which the stage must have.
fn needed(value: Option<ValueId>, what: &'static str) -> Result<ValueId> {
    value.ok_or_else(|| Error::contract(TrainingError::Operand { operand: what }))
}

impl<M: Model, B, E: ExpertPartBack<B, M::Quant>, T, S: TermsOf<M, B>> Trains<B>
    for Decoder<M, B, E, T, S>
where
    B: Residual<M::Shortcut>
        + Residual<DraftShortcut<M>>
        + ResidualBack<M::Shortcut>
        + TokenStatsBack
        + CopyRows
        + AddGradient
        + LinearGrad,
    T: ExactTerm<B> + TermBack<B>,
    M::TokenMixer: TokenMixerBack<B, M::Quant> + TokenMixerSlots<B, M::Quant>,
    <M::TokenMixer as TokenMixer<B, M::Quant>>::State: StateBack<B>,
    StateOf<M, B>: Freeze<B>,
    M::Feed: FeedBack<B, M::Quant> + FeedSlots<B, M::Quant>,
    M::Tokens: TokenSlots<B, M::Quant>,
    M::Ends: EndsBack<B, M::Quant, T> + EndsSlots<B, M::Quant>,
    M::Join: JoinSlots<B, M::Quant>,
{
    type Grads = T::Grads;
    type Gradient = T::Gradient;
    type Record = T::Record;
    type Written = <MixerState<M, B> as StateBack<B>>::Written;
    type KeptGrad = <MixerState<M, B> as StateBack<B>>::KeptGrad;

    fn forward_cuts(&self, forward: &StepPlan<B>) -> Vec<Cut> {
        let mut cuts = ir::part_cuts(forward, forward);
        let (routes, _) = self.experts.cuts(&self.backend, forward);
        cuts.extend(routes);
        Cut::ordered(cuts)
    }

    fn training_land<Q: Queue<B>>(
        &self,
        at: &mut Boundary<'_, B, Q>,
        plan: &StepPlan<B>,
        stage: usize,
        values: &mut Bindings<B>,
        captures: &mut Captures<B>,
    ) -> Result<()> {
        self.experts
            .training_land(&self.backend, at, (plan, stage), values, captures)
    }

    fn finish_forward(
        &self,
        plan: &StepPlan<B>,
        backward: &Backward<B>,
        values: &mut Bindings<B>,
        captures: &mut Captures<B>,
    ) -> Result<()> {
        self.experts
            .finish_forward(&self.backend, plan, backward, values, captures)
    }

    fn state(&self) -> Result<Self::State> {
        Decoder::state(self)
    }

    /// A mixer's state's; none of a token part's or of the layer that guesses', which no backward reads.
    fn kept_grads(
        &self,
        states: &[u16],
        chunks: &[Range<usize>],
    ) -> Result<Vec<Option<Self::KeptGrad>>> {
        let places: Vec<Place> = (chunks.iter())
            .map(|c| Place {
                start: c.start,
                rows: c.len(),
            })
            .collect();
        let asked = |state: usize| u16::try_from(state).is_ok_and(|state| states.contains(&state));
        (self.states.iter().enumerate())
            .map(|(state, params)| match params {
                Pairing::Plain(p) if asked(state) => match StateOf::<M, B>::whose(p) {
                    Or::First(p) => {
                        MixerState::<M, B>::kept_grad(&self.backend, p, &places).map(Some)
                    }
                    Or::Second(_) => Ok(None),
                },
                _ => Ok(None),
            })
            .collect()
    }

    fn take_kept(grad: &mut Self::KeptGrad, chunk: Range<usize>) -> Option<Self::Written> {
        let place = Place {
            start: chunk.start,
            rows: chunk.len(),
        };
        MixerState::<M, B>::take_kept(grad, place)
    }

    fn uses(&self, keys: &[ParamKey], rows: usize) -> Result<Training> {
        self.uses_alongside(keys, rows, &[])
    }

    fn uses_alongside(
        &self,
        keys: &[ParamKey],
        rows: usize,
        other: &[ParamUse],
    ) -> Result<Training> {
        let records = self.term_records()?;
        let mut uses = BTreeSet::new();
        for key in keys {
            let ParamKey::Term(product) = key;
            let (record, _) = records.get(product).ok_or_else(|| {
                Error::request(TrainingError::Missing {
                    operation: "train",
                    product: product.clone(),
                })
            })?;
            if T::params(record).is_empty() {
                return Err(Error::request(TrainingError::NoParameters {
                    product: product.clone(),
                }));
            }
            uses.insert(used(product)?);
        }
        let asked = Asked {
            dx: uses
                .iter()
                .chain(other)
                .any(|used| {
                    matches!(
                        used,
                        ParamUse::Part(_) | ParamUse::Declared(_) | ParamUse::Experts(_)
                    )
                })
                .then_some(false),
            head: false,
            terms: uses.contains(&ParamUse::Ends),
        };
        let (b, ends) = (&*self.backend, &self.loaded.ends);
        let head = M::Ends::borrow(&self.terms.ends);
        let shape = [rows, self.loaded.shortcut.hidden()];
        let path = <M::Ends as EndsBack<B, M::Quant, T>>::path(
            b,
            (&ends.0, &head),
            shape,
            self.head,
            asked,
        )?;
        Ok(Training {
            uses: uses.into_iter().collect(),
            head: rows_a_block(path),
        })
    }

    fn grads(&self, key: &ParamKey) -> Result<T::Grads> {
        T::grads(&self.backend, self.record(key)?)
    }

    fn finish(&self, batch: &mut B::Batch, grads: T::Grads) -> Result<T::Gradient> {
        T::finish(&self.backend, batch, grads)
    }

    fn gradients(gradient: T::Gradient) -> Vec<B::Buffer> {
        T::gradients(gradient)
    }

    fn params(&self, key: &ParamKey) -> Result<Vec<&B::Buffer>> {
        Ok(T::params(self.record(key)?))
    }

    fn rebuilt(&self, key: &ParamKey, params: Vec<B::Buffer>) -> Result<T::Record> {
        T::rebuilt(self.record(key)?, params)
    }

    fn publish(&mut self, records: Vec<(ParamKey, T::Record)>) -> Result<()> {
        let mut new = BTreeMap::new();
        for (ParamKey::Term(product), record) in records {
            if new.insert(product.clone(), record).is_some() {
                return Err(Error::request(TrainingError::Duplicate { product }));
            }
        }
        self.replace_records(new)?;
        // A model of its own: sequences of the one before are refused.
        self.states = self.states.to_vec().into();
        Ok(())
    }

    /// Not of a part that uses several states or passes values, nor of an entry or merge that reads a mix written back already.
    fn owns_back(&self, back: &Back) -> bool {
        match back.of {
            Block::Attention {
                sublayer,
                passing: Passing::NONE,
            } => self.work(sublayer).is_ok_and(|work| {
                matches!(work, Work::TokenMixer((uses, ..)) if uses.states.len() == 1 && uses.passing() == Passing::NONE)
            }),
            Block::FeedForward { .. }
            | Block::Add
            | Block::ResidualEnter {
                previous: false, ..
            }
            | Block::ResidualExit { .. }
            | Block::ResidualMerge {
                norm: 0,
                previous: false,
            }
            | Block::HeadStats {
                targets: ValueKind::Tokens,
                ..
            } => true,
            _ => self.experts.owns_back(&back.of),
        }
    }

    fn lower_back(
        &self,
        stage: &Stage,
        lent: &impl Lent<T::Grads, Self::Written, Self::KeptGrad>,
        cx: &mut LowerCx<'_, B, Self::State>,
    ) -> Result<()> {
        if !cx
            .sequences
            .iter()
            .all(|s| Arc::ptr_eq(s.model(), &self.states))
        {
            return Err(Error::contract(DecoderError::Sequence));
        }
        let Block::Back(back) = &stage.block else {
            return Err(Error::capability(DecoderError::Block {
                block: stage.block.name(),
            }));
        };
        let wiring = back.wiring(&stage.inputs, &stage.outputs)?;
        match &back.of {
            Block::Attention { sublayer, .. } => {
                self.attention_back(*sublayer, (back, &wiring), lent, cx)
            }
            Block::FeedForward {
                sublayer,
                arithmetic,
            } => self.feed_back((*sublayer, arithmetic), (back.forward, &wiring), lent, cx),
            Block::HeadStats { block, .. } => self.head_back(*block, &wiring, lent, cx),
            Block::Add => {
                let seed = needed(wiring.gradients[0], "sum's gradient")?;
                for output in wiring.contributions.iter().flatten().copied() {
                    let dy = cx.values.buffer(seed)?;
                    let copy = copy_gradient(&*self.backend, cx.batch, dy)?;
                    cx.values.bind(output, Bound::Buffer(copy))?;
                }
                Ok(())
            }
            Block::Router { .. } | Block::Moe { .. } => {
                self.experts.lower_back(&self.backend, back, &wiring, cx)
            }
            _ => self.residual_back(&back.of, &wiring, cx),
        }
    }
}

/// A decoder's terms, replaced and saved.
impl<M: Model, B: Backend, E: ExpertPart<B, M::Quant>, T, S: TermsOf<M, B>> Decoder<M, B, E, T, S>
where
    T: ExactTerm<B> + TermBack<B>,
    M::TokenMixer: TokenMixerSlots<B, M::Quant>,
    M::Feed: FeedSlots<B, M::Quant>,
    M::Tokens: TokenSlots<B, M::Quant>,
    M::Ends: EndsSlots<B, M::Quant>,
    M::Join: JoinSlots<B, M::Quant>,
{
    /// Puts each of `records` in its product's slot, a slot of a term that it fits as. Fails, changing nothing, if the slots' visit
    /// fails, or a record has no slot or doesn't fit as the one there.
    fn replace_records(&mut self, mut records: BTreeMap<ProductKey, T::Record>) -> Result<()> {
        // First the visit of the terms borrowed, which changes nothing: slots of other kinds fail here, and each record is checked
        // against the one it replaces.
        let full = self.term_records()?;
        for (product, record) in &records {
            let (old, _) = full.get(product).ok_or_else(|| {
                Error::request(TrainingError::Missing {
                    operation: "replace",
                    product: product.clone(),
                })
            })?;
            T::fits_as(record, old)?;
        }
        // Then the visit that replaces, whose visitor never fails, so neither does the visit.
        self.visit_records(&mut |path: &[&str], slot: &mut TermSlot<T::Record>| {
            if let (Some((own, _)), Ok(product)) = (slot.as_mut(), ProductKey::new(path))
                && let Some(record) = records.remove(&product)
            {
                *own = record;
            }
            Ok(())
        })
    }

    /// Visits the slots of the model's own terms, its declarations' among them, with `visit`.
    fn visit_records(&mut self, visit: &mut impl SlotVisit<T::Record>) -> Result<()> {
        let terms = &mut self.terms;
        super::visit_slots::<M, B, T::Record>(
            &self.loaded,
            &mut terms.parts,
            Some(self.shared.split_mut()),
            &mut terms.ends,
            &mut terms.join,
            visit,
        )
    }
}

impl<M: Model, B: ReadBack, E: ExpertPart<B, M::Quant>, T, S: TermsOf<M, B>> SavesTerms<B>
    for Decoder<M, B, E, T, S>
where
    T: ExactTerm<B> + TermBack<B> + TermFile<B>,
    M::TokenMixer: TokenMixerSlots<B, M::Quant>,
    M::Feed: FeedSlots<B, M::Quant>,
    M::Tokens: TokenSlots<B, M::Quant>,
    M::Ends: EndsSlots<B, M::Quant>,
    M::Join: JoinSlots<B, M::Quant>,
{
    fn write_terms(&self, adapted: &Adapted) -> Result<TensorFile> {
        encode::<B, T>(&self.backend, adapted, self.term_records()?)
    }

    fn read_terms(&mut self, file: &TensorFile, base: &Version) -> Result<Adapted> {
        let (adapted, read) = decode::<B, T>(&self.backend, file, base)?;
        let own = self.term_records()?;
        let names = |products: Vec<&ProductKey>| -> Vec<String> {
            products.iter().map(ToString::to_string).collect()
        };
        let extra = names(read.keys().filter(|p| !own.contains_key(*p)).collect());
        let missing = names(own.keys().filter(|p| !read.contains_key(*p)).collect());
        if !extra.is_empty() || !missing.is_empty() {
            return Err(Error::request(TrainingError::Products { extra, missing }));
        }
        for (product, (_, at)) in &read {
            let (_, own_at) = own[product];
            if *at != own_at {
                return Err(Error::request(TrainingError::Placement {
                    product: product.clone(),
                    at: *at,
                    own_at,
                }));
            }
        }
        let records = read
            .into_iter()
            .map(|(product, (record, _))| (product, record))
            .collect();
        self.replace_records(records)?;
        // A model of its own: sequences of the one before are refused.
        self.states = self.states.to_vec().into();
        Ok(adapted)
    }
}

/// The context a decoder's stages lower in.
type Cx<'a, 'c, M, B> = LowerCx<'a, B, States<B, KeptOf<M, B>>>;

impl<M: Model, B, E: ExpertPartBack<B, M::Quant>, T, S: TermsOf<M, B>> Decoder<M, B, E, T, S>
where
    B: Residual<M::Shortcut>
        + Residual<DraftShortcut<M>>
        + ResidualBack<M::Shortcut>
        + TokenStatsBack
        + CopyRows
        + AddGradient
        + LinearGrad,
    T: ExactTerm<B> + TermBack<B>,
    M::TokenMixer: TokenMixerBack<B, M::Quant> + TokenMixerSlots<B, M::Quant>,
    <M::TokenMixer as TokenMixer<B, M::Quant>>::State: StateBack<B>,
    StateOf<M, B>: Freeze<B>,
    M::Feed: FeedBack<B, M::Quant> + FeedSlots<B, M::Quant>,
    M::Tokens: TokenSlots<B, M::Quant>,
    M::Ends: EndsBack<B, M::Quant, T> + EndsSlots<B, M::Quant>,
    M::Join: JoinSlots<B, M::Quant>,
{
    /// The record of the term at `key`.
    fn record(&self, key: &ParamKey) -> Result<&T::Record> {
        let ParamKey::Term(product) = key;
        let records = self.term_records()?;
        let found = records.get(product).map(|(record, _)| *record);
        found.ok_or_else(|| {
            Error::request(TrainingError::Missing {
                operation: "read",
                product: product.clone(),
            })
        })
    }

    /// The backward of part `sublayer`'s mixer.
    fn attention_back(
        &self,
        sublayer: u16,
        (back, wiring): (&Back, &Wiring),
        lent: &impl Lent<T::Grads, <Self as Trains<B>>::Written, <Self as Trains<B>>::KeptGrad>,
        cx: &mut Cx<'_, '_, M, B>,
    ) -> Result<()> {
        let b = &*self.backend;
        let Work::TokenMixer((mixer, params, weights)) = self.work(sublayer)? else {
            return Err(super::other_kind(sublayer));
        };
        let ([used], Passing::NONE) = (&mixer.states[..], mixer.passing()) else {
            return Err(Error::capability(TrainingError::MultiState));
        };
        let Work::TokenMixer(terms) = self.part_terms(sublayer)? else {
            return Err(super::other_kind(sublayer));
        };
        let kept = super::kept_of(cx, back.forward, self.owner(sublayer))?;
        let at = sublayer.to_string();
        let layer = (params, &**weights);
        let x = cx.values.buffer(needed(wiring.inputs[0], "input")?)?;
        let dy = wiring.gradients[0]
            .map(|dy| cx.values.buffer(dy))
            .transpose()?;
        let rows = TensorDesc::count_rows(
            self.loaded.shortcut.dtype(),
            self.loaded.shortcut.hidden(),
            x.byte_len(),
        )?;
        let mut dx = match wiring.contributions[0] {
            Some(_) => Some(gradient(b, [rows, self.loaded.shortcut.hidden()])?),
            None => None,
        };
        let shape = cx.shape();
        let sequences = cx.sequences.iter().len();
        let mut states = mixer_states::<M, B>(sublayer, cx.sequences.read(used.state)?)?;
        // Each slot's owner: the part, or the declaration it runs.
        let effects = [used.effect];
        let mut owners = Owners::own(token_mixer_records::<M, B, T::Record>(
            layer, &effects, &at, terms,
        )?);
        if let Some(declaration) = self.owner(sublayer).declaration
            && let Some(Work::TokenMixer(shared)) = self.declared_terms(declaration)
        {
            let records = token_mixer_records::<M, B, T::Record>(layer, &effects, &at, shared)?;
            owners = owners.and_declared(declaration, records);
        }
        // What the forward ran with, its declaration's terms among them.
        let terms = self.token_mixer_terms(sublayer, layer)?;
        // The places of what the step wrote, where this stage adds there or takes them.
        let given = (back.states.iter())
            .any(|g: &GradientUse| g.state == used.state && (g.reads || g.adds_step));
        // Each sequence's gradient of what the state keeps, where this stage adds to it.
        let adds_kept = (back.states.iter()).any(|g| g.state == used.state && g.adds_kept);
        let mut kept_grads = adds_kept.then(|| lent.kept(used.state, sequences));
        let mut places = given.then(|| lent.places(used.state, sequences));
        // Whatever lending or encoding gives, every loan goes back.
        let mut grads = <M::TokenMixer as TokenMixer<B, M::Quant>>::Terms::<T::Grads>::default();
        let encoded = M::TokenMixer::slots(
            layer,
            &mut grads,
            &[used.effect],
            &mut within(&at, &mut within("parts", &mut lend(lent, &owners))),
        )
        .and_then(|()| {
            let states = StatesBack {
                effect: used.effect,
                held: &mut states,
                written: places.as_deref_mut(),
                kept_grads: kept_grads.as_deref_mut(),
            };
            M::TokenMixer::encode_back::<T>(
                b,
                cx.batch,
                params,
                (weights, &terms, &mut grads, kept.as_ref()),
                shape,
                states,
                (x, dy),
                dx.as_mut().map(Contribution::written),
            )
        });
        if let Some(places) = places {
            lent.give_places(used.state, places);
        }
        if let Some(kept_grads) = kept_grads {
            lent.give_kept(used.state, kept_grads);
        }
        let returned = M::TokenMixer::slots(
            layer,
            &mut grads,
            &[used.effect],
            &mut within(&at, &mut within("parts", &mut give_back(lent, &owners))),
        );
        encoded?;
        returned?;
        match (wiring.contributions[0], dx) {
            (Some(at), Some(dx)) => cx.values.bind(at, Bound::Buffer(dx)),
            _ => Ok(()),
        }
    }

    /// The backward of part `sublayer`'s feed, of products of `arithmetic`, whose forward stage is at `forward`.
    fn feed_back(
        &self,
        (sublayer, arithmetic): (u16, &RecordArithmetic),
        (forward, wiring): (Option<usize>, &Wiring),
        lent: &impl Lent<T::Grads, <Self as Trains<B>>::Written, <Self as Trains<B>>::KeptGrad>,
        cx: &mut Cx<'_, '_, M, B>,
    ) -> Result<()> {
        let b = &*self.backend;
        let (Work::Feed((params, weights)) | Work::Experts(_, Some((params, weights)))) =
            self.work(sublayer)?
        else {
            return Err(super::other_kind(sublayer));
        };
        let none = Default::default();
        let terms = match self.part_terms(sublayer)? {
            Work::Feed(terms) | Work::Experts(_, Some(terms)) => terms,
            Work::Experts(_, None) => &none,
            _ => return Err(super::other_kind(sublayer)),
        };
        let kept = super::kept_of(cx, forward, self.owner(sublayer))?;
        let at = sublayer.to_string();
        let layer = (params, &**weights);
        let x = cx.values.buffer(needed(wiring.inputs[0], "input")?)?;
        let dy = cx
            .values
            .buffer(needed(wiring.gradients[0], "output's gradient")?)?;
        let rows = TensorDesc::count_rows(
            self.loaded.shortcut.dtype(),
            self.loaded.shortcut.hidden(),
            x.byte_len(),
        )?;
        let mut dx = match wiring.contributions[0] {
            Some(_) => Some(gradient(b, [rows, self.loaded.shortcut.hidden()])?),
            None => None,
        };
        // Each slot's owner: the part, or the declaration it runs.
        let mut owners = Owners::own(feed_records::<M, B, T::Record>(layer, &at, terms)?);
        if let Some(declaration) = self.owner(sublayer).declaration
            && let Some(Work::Feed(shared)) = self.declared_terms(declaration)
        {
            let records = feed_records::<M, B, T::Record>(layer, &at, shared)?;
            owners = owners.and_declared(declaration, records);
        }
        // What the forward ran with, its declaration's terms among them.
        let terms = self.feed_terms(sublayer, layer)?;
        // Whatever lending or encoding gives, every loan goes back.
        let mut grads = <M::Feed as Feed<B, M::Quant>>::Terms::<T::Grads>::default();
        let encoded = M::Feed::slots(
            layer,
            &mut grads,
            &mut within(&at, &mut within("parts", &mut lend(lent, &owners))),
        )
        .and_then(|()| {
            M::Feed::encode_back::<T>(
                b,
                cx.batch,
                params,
                weights,
                (&terms, &mut grads, kept.as_ref()),
                arithmetic,
                [x, dy],
                dx.as_mut().map(Contribution::written),
            )
        });
        let returned = M::Feed::slots(
            layer,
            &mut grads,
            &mut within(&at, &mut within("parts", &mut give_back(lent, &owners))),
        );
        encoded?;
        returned?;
        match (wiring.contributions[0], dx) {
            (Some(at), Some(dx)) => cx.values.bind(at, Bound::Buffer(dx)),
            _ => Ok(()),
        }
    }

    /// The backward of the head's statistics, over blocks of `block` rows.
    fn head_back(
        &self,
        block: Option<NonZeroUsize>,
        wiring: &Wiring,
        lent: &impl Lent<T::Grads, <Self as Trains<B>>::Written, <Self as Trains<B>>::KeptGrad>,
        cx: &mut Cx<'_, '_, M, B>,
    ) -> Result<()> {
        let (b, ends) = (&*self.backend, &self.loaded.ends);
        let x = cx.values.buffer(needed(wiring.inputs[0], "rows")?)?;
        let targets = cx.values.buffer(needed(wiring.inputs[1], "targets")?)?;
        let dstats = cx
            .values
            .buffer(needed(wiring.gradients[0], "statistics' gradient")?)?;
        let rows = TensorDesc::count_rows(DType::U32, 1, targets.byte_len())?;
        let mut dx = match wiring.contributions[0] {
            Some(_) => Some(gradient(b, [rows, self.loaded.shortcut.hidden()])?),
            None => None,
        };
        let mut records = Gather::new();
        let mut borrowed = M::Ends::borrow(&self.terms.ends);
        M::Ends::slots(&ends.1, &mut borrowed, &mut within("ends", &mut records))?;
        let owners = Owners::own(records.records());
        let head = M::Ends::borrow(&self.terms.ends);
        // Whatever lending or encoding gives, every loan goes back.
        let mut grads = <M::Ends as Ends<B, M::Quant>>::Terms::<T::Grads>::default();
        let encoded = M::Ends::slots(
            &ends.1,
            &mut grads,
            &mut within("ends", &mut lend(lent, &owners)),
        )
        .and_then(|()| {
            let asked = ProductGrads::input(dx.as_mut().map(Contribution::written));
            <M::Ends as EndsBack<B, M::Quant, T>>::score_stats_back(
                b,
                cx.batch,
                &ends.0,
                (&ends.1, &head, &mut grads),
                blocking(block),
                [x, targets],
                dstats,
                asked,
            )
        });
        let returned = M::Ends::slots(
            &ends.1,
            &mut grads,
            &mut within("ends", &mut give_back(lent, &owners)),
        );
        encoded?;
        returned?;
        match (wiring.contributions[0], dx) {
            (Some(at), Some(dx)) => cx.values.bind(at, Bound::Buffer(dx)),
            _ => Ok(()),
        }
    }

    /// The backward of a residual stage, `of`.
    fn residual_back(&self, of: &Block, wiring: &Wiring, cx: &mut Cx<'_, '_, M, B>) -> Result<()> {
        let (b, shortcut) = (&*self.backend, &self.loaded.shortcut);
        let v = &*cx.values;
        match *of {
            Block::ResidualEnter {
                sublayer,
                previous: false,
            } => {
                let weights = self.joins(sublayer)?;
                let streams = v.buffer(needed(wiring.inputs[0], "streams")?)?;
                let dinput = wiring.gradients[0].map(|d| v.buffer(d)).transpose()?;
                let dmix = wiring.gradients[1].map(|d| v.mix(d)).transpose()?;
                let Some(at) = wiring.contributions[0] else {
                    return Ok(());
                };
                let rows = shortcut.stream_rows(streams)?;
                let mut dstreams = gradient_of(b, &shortcut.streams(rows))?;
                let written = Contribution::written(&mut dstreams);
                b.enter_back(cx.batch, shortcut, weights, streams, dinput, dmix, written)?;
                cx.values.bind(at, Bound::Buffer(dstreams))
            }
            Block::ResidualExit { .. } => {
                // Those that this kind's backward reads.
                let kept = |input: usize| wiring.inputs[input].map(|x| v.buffer(x)).transpose();
                let saved = [kept(0)?, kept(1)?];
                let mix = v.mix(needed(wiring.inputs[2], "mix")?)?;
                let dnext = v.buffer(needed(wiring.gradients[0], "next streams' gradient")?)?;
                let width = shortcut.count().checked_mul(shortcut.hidden()).unwrap_or(0);
                let rows = TensorDesc::count_rows(DType::F32, width, dnext.byte_len())?;
                let mut dstreams = match wiring.contributions[0] {
                    Some(_) => Some(gradient_of(b, &shortcut.streams(rows))?),
                    None => None,
                };
                let mut doutput = match wiring.contributions[1] {
                    Some(_) => Some(gradient_of(b, &shortcut.rows(rows))?),
                    None => None,
                };
                let gradients = [
                    dstreams.as_mut().map(Contribution::written),
                    doutput.as_mut().map(Contribution::written),
                ];
                let dmix = b.exit_back(cx.batch, shortcut, saved, mix, dnext, gradients)?;
                for (at, buffer) in wiring.contributions.iter().zip([dstreams, doutput]) {
                    if let (Some(at), Some(buffer)) = (at, buffer) {
                        cx.values.bind(*at, Bound::Buffer(buffer))?;
                    }
                }
                match wiring.contributions[2] {
                    Some(at) => cx.values.bind(at, Bound::Mix(dmix)),
                    None => Ok(()),
                }
            }
            Block::ResidualMerge {
                norm: 0,
                previous: false,
            } => {
                let streams = v.buffer(needed(wiring.inputs[0], "streams")?)?;
                let dout = v.buffer(needed(wiring.gradients[0], "output's gradient")?)?;
                let Some(at) = wiring.contributions[0] else {
                    return Ok(());
                };
                let rows = shortcut.stream_rows(streams)?;
                let mut dstreams = gradient_of(b, &shortcut.streams(rows))?;
                let written = Contribution::written(&mut dstreams);
                b.merge_back(
                    cx.batch,
                    shortcut,
                    &self.loaded.last,
                    streams,
                    dout,
                    written,
                )?;
                cx.values.bind(at, Bound::Buffer(dstreams))
            }
            _ => Err(Error::capability(DecoderError::Block { block: of.name() })),
        }
    }
}
