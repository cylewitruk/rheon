//! Terms on a declaration that several parts run: where a decoder keeps them, and how each run reads them beside its own.

use std::{collections::BTreeMap, mem};

use rheon_core::{Backend, Error, Result, ir::Effect};
use rheon_layers::base::{SlotVisit, Term, TermSlot};
use rheon_mixers::{TokenMixer, TokenMixerSlots};

use super::{
    FeedParams, FeedTerms, FeedWeights, Part, PartTerms, StateOf, TokenMixerParams,
    TokenMixerTerms, TokenMixerWeights,
};
use crate::{Feed, FeedSlots, Model, TokenPart, Work, part_number};

/// Shared declaration, term and slot agreement.
#[derive(Debug, thiserror::Error)]
pub enum SharedError {
    /// A part-only decoder has no declaration terms.
    #[error("a declaration's terms on a decoder of parts' own")]
    Own,
    /// The slot walk changed after resolution.
    #[error("a part's walk of {at} slots, resolved for {expected}")]
    Walk {
        /// Part index.
        at: usize,
        /// Required value.
        expected: usize,
    },
    /// The declaration count differs from the part count.
    #[error("declarations of {actual} parts for a model of {expected}")]
    Parts {
        /// Observed value.
        actual: usize,
        /// Required value.
        expected: usize,
    },
    /// Parts of one declaration have different kinds.
    #[error("declaration {declaration} run by parts {first} and {other} of other kinds")]
    Kinds {
        /// Declaration index.
        declaration: u32,
        /// First part using this declaration.
        first: u16,
        /// Other part index.
        other: u16,
    },
    /// A term targets a product this part does not run.
    #[error("a term of declaration {declaration} at {name}, a product its part {part} doesn't run")]
    Unused {
        /// Declaration index.
        declaration: u32,
        /// Name in the input.
        name: String,
        /// Part index.
        part: u16,
    },
    /// The shared and part slot walks differ.
    #[error(
        "part {part} walks the slots of declaration {declaration} as {shared:?}, and its own as {own:?}"
    )]
    Slots {
        /// Declaration index.
        declaration: u32,
        /// Part index.
        part: u16,
        /// Shared term slots.
        shared: Vec<String>,
        /// Part term slots.
        own: Vec<String>,
    },
    /// A product has both a shared term and its own.
    #[error(
        "part {part}'s product {name} with a term of its own and one of declaration {declaration}"
    )]
    Duplicate {
        /// Part index.
        part: u16,
        /// Name in the input.
        name: String,
        /// Declaration index.
        declaration: u32,
    },
    /// The terms have the wrong kind.
    #[error("terms of another kind of part")]
    TermKind,
    /// The terms have the wrong kind for the part.
    #[error("terms of another kind of part for part {at}")]
    PartKind {
        /// Part index.
        at: u16,
    },
}

/// How a decoder reads each part's terms: a type of its own, chosen when its terms are installed.
pub trait TermsOf<M: Model, B: Backend>: 'static {
    /// The terms of a mixer of `layer`: its own, or, where it runs a declaration that has terms, its own over the declaration's.
    fn token_mixer<'t, R: Send + Sync>(
        layer: (&TokenMixerParams<M, B>, &TokenMixerWeights<M, B>),
        own: &'t TokenMixerTerms<M, B, R>,
        overlay: Option<Overlay<'t, TokenMixerTerms<M, B, R>>>,
    ) -> Result<TokenMixerTerms<M, B, &'t R>>
    where
        M::TokenMixer: TokenMixer<B, M::Quant>;

    /// The same, of a feed.
    fn feed<'t, R: Send + Sync>(
        layer: (&FeedParams<M, B>, &FeedWeights<M, B>),
        own: &'t FeedTerms<M, B, R>,
        overlay: Option<Overlay<'t, FeedTerms<M, B, R>>>,
    ) -> Result<FeedTerms<M, B, &'t R>>
    where
        M::Feed: Feed<B, M::Quant>;
}

/// Each part's own terms alone: a model's terms installed whole ([`Decoder::with_terms`](super::Decoder::with_terms)). It asks
/// nothing of a part beyond running.
#[derive(Debug)]
pub struct Own;

/// Each part's own terms over those of the declaration it runs, if that is run more than once and has any: a model's terms
/// installed by address ([`Decoder::with_term_records`](super::Decoder::with_term_records)).
#[derive(Debug)]
pub struct Overlaid;

/// What a part reads of its declaration's terms `X`: them, which slots of its walk they fill, by their place in it, and the effects
/// it walks them with.
#[derive(Debug)]
pub struct Overlay<'t, X> {
    terms: &'t X,
    taken: &'t [bool],
    effects: &'t [Effect],
}

/// A part of an own decoder has no declaration's terms.
fn none_shared() -> Error {
    Error::request(SharedError::Own)
}

impl<M: Model, B: Backend> TermsOf<M, B> for Own {
    fn token_mixer<'t, R: Send + Sync>(
        _: (&TokenMixerParams<M, B>, &TokenMixerWeights<M, B>),
        own: &'t TokenMixerTerms<M, B, R>,
        overlay: Option<Overlay<'t, TokenMixerTerms<M, B, R>>>,
    ) -> Result<TokenMixerTerms<M, B, &'t R>>
    where
        M::TokenMixer: TokenMixer<B, M::Quant>,
    {
        match overlay {
            None => Ok(M::TokenMixer::borrow(own)),
            Some(_) => Err(none_shared()),
        }
    }

    fn feed<'t, R: Send + Sync>(
        _: (&FeedParams<M, B>, &FeedWeights<M, B>),
        own: &'t FeedTerms<M, B, R>,
        overlay: Option<Overlay<'t, FeedTerms<M, B, R>>>,
    ) -> Result<FeedTerms<M, B, &'t R>>
    where
        M::Feed: Feed<B, M::Quant>,
    {
        match overlay {
            None => Ok(M::Feed::borrow(own)),
            Some(_) => Err(none_shared()),
        }
    }
}

impl<M: Model, B: Backend> TermsOf<M, B> for Overlaid
where
    M::TokenMixer: TokenMixerSlots<B, M::Quant>,
    M::Feed: FeedSlots<B, M::Quant>,
{
    /// The declaration's slots that the part takes are moved into its own terms' places, matched by place: a piece walks its slots
    /// in one order for a layer and its effects ([`SlotVisit`]), and the places were matched by name when the terms were installed.
    /// Two walks with the part's effects, which allocate nothing for up to eight slots taken and paths of fewer than eight segments.
    fn token_mixer<'t, R: Send + Sync>(
        layer: (&TokenMixerParams<M, B>, &TokenMixerWeights<M, B>),
        own: &'t TokenMixerTerms<M, B, R>,
        overlay: Option<Overlay<'t, TokenMixerTerms<M, B, R>>>,
    ) -> Result<TokenMixerTerms<M, B, &'t R>>
    where
        M::TokenMixer: TokenMixer<B, M::Quant>,
    {
        let mut terms = M::TokenMixer::borrow(own);
        let Some(overlay) = overlay else {
            return Ok(terms);
        };
        let mut shared = M::TokenMixer::borrow(overlay.terms);
        let mut take = Take::new(overlay.taken);
        M::TokenMixer::slots(layer, &mut shared, overlay.effects, &mut take)?;
        let mut put = take.put()?;
        M::TokenMixer::slots(layer, &mut terms, overlay.effects, &mut put)?;
        put.finish()?;
        Ok(terms)
    }

    fn feed<'t, R: Send + Sync>(
        layer: (&FeedParams<M, B>, &FeedWeights<M, B>),
        own: &'t FeedTerms<M, B, R>,
        overlay: Option<Overlay<'t, FeedTerms<M, B, R>>>,
    ) -> Result<FeedTerms<M, B, &'t R>>
    where
        M::Feed: Feed<B, M::Quant>,
    {
        let mut terms = M::Feed::borrow(own);
        let Some(overlay) = overlay else {
            return Ok(terms);
        };
        let mut shared = M::Feed::borrow(overlay.terms);
        let mut take = Take::new(overlay.taken);
        M::Feed::slots(layer, &mut shared, &mut take)?;
        let mut put = take.put()?;
        M::Feed::slots(layer, &mut terms, &mut put)?;
        put.finish()?;
        Ok(terms)
    }
}

/// The slots moved between two walks that this many hold without allocating.
const ROOM: usize = 8;

/// Slots moved from one walk to another, in order.
struct Moved<'t, R> {
    held: [TermSlot<&'t R>; ROOM],
    spilled: Vec<TermSlot<&'t R>>,
    len: usize,
}

impl<'t, R> Moved<'t, R> {
    fn push(&mut self, slot: TermSlot<&'t R>) {
        match self.held.get_mut(self.len) {
            Some(held) => *held = slot,
            None => self.spilled.push(slot),
        }
        self.len += 1;
    }

    fn get(&self, at: usize) -> TermSlot<&'t R> {
        match self.held.get(at) {
            Some(held) => *held,
            None => self.spilled[at - ROOM],
        }
    }
}

/// A walk that takes the slots that `taken` marks, by their place in it.
struct Take<'a, 't, R> {
    taken: &'a [bool],
    at: usize,
    moved: Moved<'t, R>,
}

impl<'a, 't, R> Take<'a, 't, R> {
    const fn new(taken: &'a [bool]) -> Self {
        Self {
            taken,
            at: 0,
            moved: Moved {
                held: [None; ROOM],
                spilled: Vec::new(),
                len: 0,
            },
        }
    }

    /// The walk that puts what this one took in the same places of another. Fails unless this one met every place marked.
    fn put(self) -> Result<Put<'a, 't, R>> {
        walked(self.at, self.taken)?;
        Ok(Put {
            taken: self.taken,
            at: 0,
            next: 0,
            moved: self.moved,
        })
    }
}

impl<'t, R> SlotVisit<&'t R> for Take<'_, 't, R> {
    fn slot(&mut self, _: &[&str], slot: &mut TermSlot<&'t R>) -> Result<()> {
        if marked(self.taken, self.at) {
            self.moved.push(slot.take());
        }
        self.at += 1;
        Ok(())
    }
}

/// A walk that puts what [`Take`] took in the same places.
struct Put<'a, 't, R> {
    taken: &'a [bool],
    at: usize,
    next: usize,
    moved: Moved<'t, R>,
}

impl<R> Put<'_, '_, R> {
    /// Fails unless it met every place marked.
    fn finish(&self) -> Result<()> {
        walked(self.at, self.taken)
    }
}

impl<'t, R> SlotVisit<&'t R> for Put<'_, 't, R> {
    fn slot(&mut self, _: &[&str], slot: &mut TermSlot<&'t R>) -> Result<()> {
        if marked(self.taken, self.at) {
            *slot = self.moved.get(self.next);
            self.next += 1;
        }
        self.at += 1;
        Ok(())
    }
}

/// Whether `taken` marks the slot at place `at` of a walk.
fn marked(taken: &[bool], at: usize) -> bool {
    taken.get(at).copied().unwrap_or(false)
}

/// Fails unless a walk of `at` slots is the one `taken` was resolved for.
fn walked(at: usize, taken: &[bool]) -> Result<()> {
    if at == taken.len() {
        Ok(())
    } else {
        Err(Error::contract(SharedError::Walk {
            at,
            expected: taken.len(),
        }))
    }
}

/// The parts of a model's trunk that run each declaration run more than once, of a mixer or a feed, and the effects of those that
/// run a mixer: made once, when its decoder is built.
#[derive(Debug, Default)]
pub struct Runs {
    /// Each such declaration's parts, in order.
    by_declaration: BTreeMap<u32, Box<[u16]>>,
    /// Each part's such declaration, if it runs one.
    of_part: Box<[Option<u32>]>,
    /// Each part's effects, if it runs such a mixer's declaration; none for others.
    effects: Box<[Box<[Effect]>]>,
}

impl Runs {
    /// Of `declared`, each of `parts`' declaration, or none: every part its own. Fails unless there is one for each part, and the
    /// parts of a declaration are of one kind.
    pub fn new<M: Model, B: Backend>(declared: &[u32], parts: &[Part<M, B>]) -> Result<Self>
    where
        M::TokenMixer: TokenMixer<B, M::Quant>,
        M::Feed: Feed<B, M::Quant>,
        M::Tokens: TokenPart<B, M::Quant, StateOf<M, B>>,
    {
        if declared.is_empty() {
            return Ok(Self::default());
        }
        if declared.len() != parts.len() {
            return Err(Error::request(SharedError::Parts {
                actual: declared.len(),
                expected: parts.len(),
            }));
        }
        let mut runs: BTreeMap<u32, Vec<u16>> = BTreeMap::new();
        for (at, &declaration) in declared.iter().enumerate() {
            let at = part_number(at)?;
            runs.entry(declaration).or_default().push(at);
        }
        let mut effects = vec![Box::default(); parts.len()];
        let mut of_part = vec![None; parts.len()];
        let mut by_declaration = BTreeMap::new();
        for (declaration, at) in runs {
            let first = &parts[usize::from(at[0])].work;
            if let Some(&other) = (at.iter()).find(|&&n| {
                mem::discriminant(&parts[usize::from(n)].work) != mem::discriminant(first)
            }) {
                return Err(Error::request(SharedError::Kinds {
                    declaration,
                    first: at[0],
                    other,
                }));
            }
            // Only those run more than once, of a mixer or a feed, take terms of their own.
            if at.len() < 2 || !matches!(first, Work::TokenMixer(_) | Work::Feed(_)) {
                continue;
            }
            for &n in &at {
                of_part[usize::from(n)] = Some(declaration);
                if let Work::TokenMixer((uses, ..)) = &parts[usize::from(n)].work {
                    effects[usize::from(n)] = uses.effects().into_boxed_slice();
                }
            }
            by_declaration.insert(declaration, at.into_boxed_slice());
        }
        Ok(Self {
            by_declaration,
            of_part: of_part.into_boxed_slice(),
            effects: effects.into_boxed_slice(),
        })
    }

    /// Each declaration run more than once, of a mixer or a feed, and its parts.
    pub fn declarations(&self) -> impl Iterator<Item = (u32, &[u16])> {
        self.by_declaration.iter().map(|(&d, at)| (d, &at[..]))
    }

    /// The parts that run declaration `declaration`, if it is run more than once, of a mixer or a feed.
    pub fn runs_of(&self, declaration: u32) -> Option<&[u16]> {
        self.by_declaration.get(&declaration).map(|at| &at[..])
    }

    /// The declaration that part `at` runs, if it runs one more than once, of a mixer or a feed.
    pub fn declaration(&self, at: u16) -> Option<u32> {
        self.of_part.get(usize::from(at)).copied().flatten()
    }

    /// The effects of part `at`, which runs a mixer's declaration run more than once.
    pub fn effects(&self, at: u16) -> &[Effect] {
        self.effects
            .get(usize::from(at))
            .map_or(&[], |effects| effects)
    }
}

/// For each part of a trunk that runs a declaration with terms: the declaration, and which of its walk's slots they fill, by place.
pub type Taken = BTreeMap<u16, (u32, Box<[bool]>)>;

/// What a decoder keeps of terms `P` on declarations run more than once: each one's, and which slots of each part's walk they fill.
#[derive(Debug)]
pub struct Shared<P> {
    runs: Runs,
    declared: BTreeMap<u32, P>,
    taken: Taken,
}

impl<P> Shared<P> {
    /// None, of `runs`.
    pub const fn new(runs: Runs) -> Self {
        Self {
            runs,
            declared: BTreeMap::new(),
            taken: BTreeMap::new(),
        }
    }

    /// None, of records of another type.
    pub fn rebind<Q>(self) -> Shared<Q> {
        Shared::new(self.runs)
    }

    /// Which parts run which declarations.
    pub const fn runs(&self) -> &Runs {
        &self.runs
    }

    /// Each declaration's terms.
    pub const fn declared(&self) -> &BTreeMap<u32, P> {
        &self.declared
    }

    /// Which parts run which declarations, and each declaration's terms, to replace.
    pub fn split_mut(&mut self) -> (&Runs, &mut BTreeMap<u32, P>) {
        (&self.runs, &mut self.declared)
    }

    /// Takes `declared` as each declaration's terms, and `taken` as what each part reads of them.
    pub fn install(&mut self, declared: BTreeMap<u32, P>, taken: Taken) {
        self.declared = declared;
        self.taken = taken;
    }

    /// What part `at` reads of its declaration's terms, if it reads any.
    pub fn overlay(&self, at: u16) -> Option<(&P, &[bool], &[Effect])> {
        let (declaration, taken) = self.taken.get(&at)?;
        let terms = self.declared.get(declaration)?;
        Some((terms, taken, self.runs.effects(at)))
    }
}

impl<'t, X> Overlay<'t, X> {
    /// Terms `terms`, of which a walk with `effects` takes the slots `taken` marks.
    pub const fn new(terms: &'t X, taken: &'t [bool], effects: &'t [Effect]) -> Self {
        Self {
            terms,
            taken,
            effects,
        }
    }
}

/// Of the terms of each declaration in `declared`, which slots of each of its parts' walks they fill. Fails for a term on a product
/// that one of its parts doesn't run, or doesn't fit it as `T`, or on a product that the part has a term of its own on.
pub fn resolve<M, B, T>(
    backend: &B,
    parts: &[Part<M, B>],
    own: &[PartTerms<M, B, T::Record>],
    runs: &Runs,
    declared: &BTreeMap<u32, PartTerms<M, B, T::Record>>,
) -> Result<Taken>
where
    M: Model,
    B: Backend,
    T: Term<B>,
    M::TokenMixer: TokenMixerSlots<B, M::Quant>,
    M::Feed: FeedSlots<B, M::Quant>,
    M::Tokens: TokenPart<B, M::Quant, StateOf<M, B>>,
{
    let mut taken = BTreeMap::new();
    for (declaration, at) in runs.declarations() {
        let Some(terms) = declared.get(&declaration) else {
            continue;
        };
        // What its first part walks: every one of its terms, as they were installed by it.
        let first = walk::<M, B, T::Record>(parts, terms, at[0], runs)?;
        if !first.iter().any(|(_, full)| *full) {
            continue;
        }
        for &n in at {
            // Every term must be on a product that this part runs too.
            let walked = walk::<M, B, T::Record>(parts, terms, n, runs)?;
            for (name, _) in first.iter().filter(|(_, full)| *full) {
                if !walked.iter().any(|(other, full)| other == name && *full) {
                    return Err(Error::request(SharedError::Unused {
                        declaration,
                        name: name.clone(),
                        part: n,
                    }));
                }
            }
            check::<M, B, T>(backend, &parts[usize::from(n)], terms, runs.effects(n))?;

            // Its own terms' walk and its declaration's must visit the same slots in the same order, as a step matches them by place;
            // and a product takes one term, its part's or its declaration's.
            let mine = walk::<M, B, T::Record>(parts, &own[usize::from(n)], n, runs)?;
            if !(walked.iter().map(|(name, _)| name)).eq(mine.iter().map(|(name, _)| name)) {
                return Err(Error::request(SharedError::Slots {
                    declaration,
                    part: n,
                    shared: names(&walked),
                    own: names(&mine),
                }));
            }
            for ((name, shared), (_, local)) in walked.iter().zip(&mine) {
                if *shared && *local {
                    return Err(Error::request(SharedError::Duplicate {
                        part: n,
                        name: name.clone(),
                        declaration,
                    }));
                }
            }

            // Matched by name here, by place in the part's walk with each step.
            let marks = walked.iter().map(|(_, full)| *full).collect();
            taken.insert(n, (declaration, marks));
        }
    }
    Ok(taken)
}

/// The names of `slots`, in order.
fn names(slots: &[(String, bool)]) -> Vec<String> {
    slots.iter().map(|(name, _)| name.clone()).collect()
}

/// Fails unless each of `terms` fits the product that part `part` runs.
fn check<M, B, T>(
    backend: &B,
    part: &Part<M, B>,
    terms: &PartTerms<M, B, T::Record>,
    effects: &[Effect],
) -> Result<()>
where
    M: Model,
    B: Backend,
    T: Term<B>,
    M::TokenMixer: TokenMixer<B, M::Quant>,
    M::Feed: Feed<B, M::Quant>,
    M::Tokens: TokenPart<B, M::Quant, StateOf<M, B>>,
{
    match (&part.work, terms) {
        (Work::TokenMixer((_, params, weights)), Work::TokenMixer(terms)) => {
            M::TokenMixer::check_terms::<T>(backend, (params, weights), terms, effects)
        }
        (Work::Feed((params, weights)), Work::Feed(terms)) => {
            M::Feed::check_terms::<T>(backend, params, weights, terms)
        }
        _ => Err(Error::request(SharedError::TermKind)),
    }
}

/// Each slot that part `at` walks in `terms`, by its name in the part, and whether it is full.
fn walk<M, B, R: Send + Sync>(
    parts: &[Part<M, B>],
    terms: &PartTerms<M, B, R>,
    at: u16,
    runs: &Runs,
) -> Result<Vec<(String, bool)>>
where
    M: Model,
    M::TokenMixer: TokenMixerSlots<B, M::Quant>,
    M::Feed: FeedSlots<B, M::Quant>,
    M::Tokens: TokenPart<B, M::Quant, StateOf<M, B>>,
    B: Backend,
{
    let mut slots = Vec::new();
    let mut note = |path: &[&str], slot: &mut TermSlot<&R>| {
        slots.push((path.join("."), slot.is_some()));
        Ok(())
    };
    match (&parts[usize::from(at)].work, terms) {
        (Work::TokenMixer((_, params, weights)), Work::TokenMixer(terms)) => {
            let mut terms = M::TokenMixer::borrow(terms);
            M::TokenMixer::slots((params, weights), &mut terms, runs.effects(at), &mut note)?;
        }
        (Work::Feed((params, weights)), Work::Feed(terms)) => {
            let mut terms = M::Feed::borrow(terms);
            M::Feed::slots((params, weights), &mut terms, &mut note)?;
        }
        _ => {
            return Err(Error::request(SharedError::PartKind { at }));
        }
    }
    Ok(slots)
}
