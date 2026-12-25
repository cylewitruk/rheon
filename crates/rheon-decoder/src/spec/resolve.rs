//! A spec resolved once, into what the decoder runs: its parts as a layout, each naming its declaration, and its states and values
//! numbered.

use std::{
    collections::{BTreeMap, BTreeSet},
    fmt,
};

use rheon_core::{
    Activations, DType, Error, QuantFormat, RecordArithmetic, Result, TensorSource,
    ir::{Effect, StateUse},
};

use rheon_devices::VisitDevices;
use rheon_layers::moe::check_route_sizes;

use super::{
    Choices, Declaration, Desc, DescribesEnds, Drafted, ExpertsChoice as _, FeedChoice as _,
    JoinChoice as _, Name, Named, NamedJoin, NamedShortcut, PartKind, PartRef, Passed, RoutesOf,
    Run, Spec, StateRef, UsedState, WhichEnds,
};
use crate::{DraftLayout, Layout, ProductsOf, Uses, Work, part_number};

/// Declaration, ordering and state requirements of a decoder spec.
#[derive(Debug, PartialEq, thiserror::Error)]
pub enum ResolveError {
    /// The description does not yet have a row type.
    #[error("a spec whose rows' type isn't known yet")]
    Unresolved,
    /// Experts require routing settings.
    #[error("a spec of experts without their routes")]
    Routes,
    /// The row type cannot be inferred.
    #[error(
        "the rows' type: the spec says none, and these tensors hold neither of its ends' tables; say it with `Spec::rows`"
    )]
    RowType,
    /// The activation row is invalid.
    #[error("rows of {hidden} values of {dtype:?}")]
    Rows {
        /// Hidden width.
        hidden: usize,
        /// Element type.
        dtype: DType,
    },
    /// The residual shortcut is missing.
    #[error("a spec without its shortcut")]
    Shortcut,
    /// The ends are missing.
    #[error("a spec without its ends")]
    Ends,
    /// The final merge is missing.
    #[error("a spec without its last merge")]
    Last,
    /// The draft lacks its final merge.
    #[error("a layer that guesses without its last merge")]
    DraftMerge,
    /// A draft part cannot name its own states or pass values.
    #[error(
        "part {part} of a layer that guesses names states or passes values: its states are its own"
    )]
    DraftState {
        /// Part index in the description.
        part: usize,
    },
    /// Only mixers can name states.
    #[error("part {at}, of kind {kind:?}, is given states: only a token mixer can name them")]
    Kind {
        /// Requested index.
        at: usize,
        /// Kind of the offending part.
        kind: PartKind,
    },
    /// The part uses a state twice.
    #[error("part {at} uses state `{name}` twice")]
    Repeated {
        /// Requested index.
        at: usize,
        /// Name in the input.
        name: String,
    },
    /// Two parts write the same state.
    #[error("state `{name}` written by two parts")]
    Writers {
        /// Name in the input.
        name: String,
    },
    /// The part cannot read its private state.
    #[error("part {part} reads a state of its own, which it can only write")]
    OwnRead {
        /// Part index in the description.
        part: u16,
    },
    /// A named state has no writer.
    #[error("part {part} uses state `{name}`, which no part writes")]
    NoWriter {
        /// Part index in the description.
        part: u16,
        /// Name in the input.
        name: String,
    },
    /// A state is read before its writer runs.
    #[error("part {part} reads state `{name}` in the step before its writer runs")]
    EarlyRead {
        /// Part index in the description.
        part: u16,
        /// Name in the input.
        name: String,
    },
    /// A value is read before it is written.
    #[error("part {part} reads value `{name}`, which no part before it writes")]
    ValueRead {
        /// Part index in the description.
        part: u16,
        /// Name in the input.
        name: String,
    },
    /// A value has several writers.
    #[error("value `{name}` written twice")]
    ValueWritten {
        /// Name in the input.
        name: String,
    },
    /// Only mixers can pass step values.
    #[error("part {part}, of kind {kind:?}, passes values of the step")]
    Passing {
        /// Part index in the description.
        part: u16,
        /// Kind of the offending part.
        kind: PartKind,
    },
    /// The state index space is exhausted.
    #[error("state index {at} exceeds the index space")]
    States {
        /// Requested index.
        at: usize,
    },
    /// The value index space is exhausted.
    #[error("value index {at} exceeds the index space")]
    Values {
        /// Requested index.
        at: usize,
    },
    /// The declaration does not describe experts.
    #[error("a part of experts that runs declaration {at}, of another kind")]
    NotExperts {
        /// Requested index.
        at: u32,
    },
    /// An expert declaration has several runs.
    #[error(
        "declaration {at} of experts runs twice; experts that run in several passes aren't built"
    )]
    Shared {
        /// Requested index.
        at: u32,
    },
    /// A declaration has no entry name.
    #[error("declaration {at} without the name of its entry into the streams")]
    Entry {
        /// Requested index.
        at: usize,
    },
    /// Two expert declarations use the same layer.
    #[error("two declarations of experts numbered {layer}")]
    Duplicate {
        /// Layer index.
        layer: u16,
    },
}

/// A spec, resolved: the parts it runs as the decoder's layout, the declaration each runs, which part writes each state, the numbers of
/// its named states and values, the weights its products use, and its settings. It knows no backend; loading borrows it.
pub struct Resolved<C: Choices> {
    hidden: usize,
    rows: Option<DType>,
    routes: Option<RoutesOf<C>>,
    shortcut: Desc<C::Shortcut>,
    ends: Desc<C::Ends>,
    last: String,
    within: Option<String>,
    stops: Vec<u32>,
    declarations: Vec<Declaration<C>>,
    layout: Layout,
    declared: Vec<u32>,
    writers: Vec<u16>,
    states: BTreeMap<String, u16>,
    values: Vec<String>,
    draft: Option<ResolvedDraft<C>>,
    weights: Weights,
}

/// The weights that a resolved spec's products use, as its descriptions choose them: each part's feed's, by the part's number, stored
/// for a part without one; each part of experts', by key; and the join's.
#[derive(Default)]
struct Weights {
    feeds: Vec<RecordArithmetic>,
    experts: BTreeMap<u16, RecordArithmetic>,
    join: RecordArithmetic,
}

/// A spec's layer that guesses, resolved: how it joins the trunk, the name its tensors are under, its declarations, its parts as the
/// decoder lays them out, after the trunk's, and the declaration each runs.
pub struct ResolvedDraft<C: Choices> {
    join: Desc<C::Join>,
    name: Name,
    last: String,
    declarations: Vec<Declaration<C>>,
    layout: DraftLayout,
    declared: Vec<u32>,
}

impl<C: Choices> ResolvedDraft<C> {
    /// How it joins the trunk.
    pub const fn join(&self) -> &Desc<C::Join> {
        &self.join
    }

    /// Its parts, after the trunk's, and the waiting row's state.
    pub const fn layout(&self) -> &DraftLayout {
        &self.layout
    }

    /// The declaration that each of its parts runs, of [`declarations`](Self::declarations).
    pub fn declared(&self) -> &[u32] {
        &self.declared
    }

    /// Its declarations, by number, apart from the trunk's.
    pub fn declarations(&self) -> &[Declaration<C>] {
        &self.declarations
    }

    /// Its tensors' name in full, under `prefix` unless it is from the root.
    pub fn name(&self, prefix: Option<&str>) -> String {
        self.name.full(prefix)
    }

    /// Its last merge's name in full, under `prefix` unless the layer's name is from the root.
    pub fn last(&self, prefix: Option<&str>) -> String {
        self.name.child(&self.last).full(prefix)
    }
}

impl<C: Choices> Resolved<C> {
    /// The parts it runs, in order, as the decoder lays them out.
    pub fn layout(&self) -> &Layout {
        &self.layout
    }

    /// The declaration that each part runs, as the layout numbers parts.
    pub fn declared(&self) -> &[u32] {
        &self.declared
    }

    /// The part that writes each state, by the state's number.
    pub fn writers(&self) -> &[u16] {
        &self.writers
    }

    /// The number of the state named `name`, if a part of the trunk writes one so named.
    pub fn state(&self, name: &str) -> Option<u16> {
        self.states.get(name).copied()
    }

    /// The number of the value named `name`, if a part writes one so named.
    pub fn value(&self, name: &str) -> Option<u16> {
        let at = self.values.iter().position(|value| value == name)?;
        u16::try_from(at).ok()
    }

    /// The values' names, by number.
    pub fn values(&self) -> &[String] {
        &self.values
    }

    /// Its declarations, by number: the trunk's.
    pub fn declarations(&self) -> &[Declaration<C>] {
        &self.declarations
    }

    /// Its layer that guesses, if it has one.
    pub const fn draft(&self) -> Option<&ResolvedDraft<C>> {
        self.draft.as_ref()
    }

    /// Whether a part that runs, the trunk's or the layer that guesses', runs the experts numbered `key`.
    pub fn runs_experts(&self, key: u16) -> bool {
        self.running_experts().any(|own| own == key)
    }

    /// The key of each part of experts that runs, the trunk's and then the layer that guesses': the order in which a step runs them.
    pub fn running_experts(&self) -> impl Iterator<Item = u16> {
        let draft = self.draft.iter().flat_map(|draft| &draft.layout.parts);
        self.layout
            .iter()
            .chain(draft)
            .filter_map(|work| match work {
                Work::Experts(key, _) => Some(*key),
                _ => None,
            })
    }

    /// Every declaration: the trunk's, then the layer that guesses'.
    pub fn every_declaration(&self) -> impl Iterator<Item = &Declaration<C>> {
        let drafted = self.draft.iter().flat_map(|draft| &draft.declarations);
        self.declarations.iter().chain(drafted)
    }

    /// The weights that the products of `of` use, as its descriptions choose them, a choice for each in their record's order: of a
    /// part's feed, its own or the one beside its experts, by the part's number, the layer that guesses' after the trunk's; of the
    /// experts numbered `layer`, as their records lay them out ([`ExpertsChoice::arithmetic`](super::ExpertsChoice::arithmetic)); of
    /// the join. As stored for products it doesn't have.
    pub fn arithmetic(&self, of: ProductsOf) -> RecordArithmetic {
        let weights = &self.weights;
        let chosen = match of {
            ProductsOf::Feed(part) => weights.feeds.get(usize::from(part)),
            ProductsOf::Experts(layer) => weights.experts.get(&layer),
            ProductsOf::Join => Some(&weights.join),
        };
        chosen.cloned().unwrap_or_default()
    }

    /// Its rows' width.
    pub const fn hidden(&self) -> usize {
        self.hidden
    }

    /// The type of its rows, if the spec said it or it is [typed](Self::typed).
    pub const fn rows(&self) -> Option<DType> {
        self.rows
    }

    /// Its rows, once their type is known.
    pub fn activations(&self) -> Result<Activations> {
        let dtype = self
            .rows
            .ok_or_else(|| Error::contract(ResolveError::Unresolved))?;
        Ok(Activations {
            dtype,
            width: self.hidden,
        })
    }

    /// How rows are routed to its experts. Fails for a spec that doesn't say.
    pub fn routes(&self) -> Result<&RoutesOf<C>> {
        (self.routes.as_ref()).ok_or_else(|| Error::request(ResolveError::Routes))
    }

    /// The type of its rows: the one the spec says, or else the one `format` reads the first of its ends' tables that `source` holds
    /// in. Fails if neither says it, as when a rank holds neither table, or for rows of no width or of a type that isn't of numbers
    /// with fractions.
    pub fn row_type<Q: QuantFormat>(&self, format: &Q, source: &impl TensorSource) -> Result<DType>
    where
        Desc<C::Ends>: DescribesEnds,
    {
        let (hidden, prefix) = (self.hidden, self.within());
        let dtype = match self.rows {
            Some(dtype) => dtype,
            None => (self
                .ends
                .stored_rows(WhichEnds::Both, format, source, prefix, hidden)?)
            .ok_or_else(|| Error::request(ResolveError::RowType))?,
        };
        if hidden == 0 || !dtype.is_float() {
            return Err(Error::mismatch(ResolveError::Rows { hidden, dtype }));
        }
        Ok(dtype)
    }

    /// The same, its rows' type known ([`row_type`](Self::row_type)): what is known of the model before anything is loaded.
    pub fn typed<Q: QuantFormat>(mut self, format: &Q, source: &impl TensorSource) -> Result<Self>
    where
        Desc<C::Ends>: DescribesEnds,
    {
        self.rows = Some(self.row_type(format, source)?);
        Ok(self)
    }

    /// How parts join the streams.
    pub const fn shortcut(&self) -> &Desc<C::Shortcut> {
        &self.shortcut
    }

    /// Its ends.
    pub const fn ends(&self) -> &Desc<C::Ends> {
        &self.ends
    }

    /// The tokens that end a reply.
    pub fn stops(&self) -> &[u32] {
        &self.stops
    }

    /// The prefix of names, if it has one.
    pub fn within(&self) -> Option<&str> {
        self.within.as_deref()
    }

    /// The last merge's name, under the prefix.
    pub fn last(&self) -> String {
        self.under(&self.last)
    }

    /// `name`, under the spec's prefix if it has one.
    pub fn under(&self, name: &str) -> String {
        match &self.within {
            Some(prefix) => format!("{prefix}.{name}"),
            None => name.into(),
        }
    }

    /// The names of every matrix that loading it reads, a norm's weight among them, in full ([`Named`]): each declaration's piece's
    /// (of experts, their router only where they run) and its entry's, the last merge's ([`NamedShortcut::last_names`]) and the ends'; and its layer that guesses' declarations',
    /// join's and last merge's, its residual named as its join says ([`NamedJoin`]).
    pub fn names(&self) -> BTreeSet<String>
    where
        Desc<C::TokenMixer>: Named,
        Desc<C::Feed>: Named,
        Desc<C::Tokens>: Named,
        Desc<C::Shortcut>: NamedShortcut,
        Desc<C::Ends>: Named,
        Desc<C::Join>: NamedJoin,
        Desc<C::Experts>: Named,
    {
        let (mut names, within) = (BTreeSet::new(), self.within());
        for declaration in &self.declarations {
            let (pieces, entry) = self.named(declaration);
            names.extend(pieces);
            if let Some(entry) = entry {
                names.extend(self.shortcut.names(Some(&entry.full(within))));
            }
        }
        names.extend(self.shortcut.last_names(Some(&self.last())));
        names.extend(self.ends.names(within));

        if let Some(draft) = &self.draft {
            for declaration in &draft.declarations {
                let (pieces, entry) = self.named(declaration);
                names.extend(pieces);
                if let Some(entry) = entry {
                    let entry = entry.full(within);
                    names.extend(draft.join.entry_names(&self.shortcut, Some(&entry)));
                }
            }
            names.extend(draft.join.names(Some(&draft.name(within))));
            let last = draft.last(within);
            names.extend(draft.join.last_names(&self.shortcut, Some(&last)));
        }
        names
    }

    /// The names of `declaration`'s piece's matrices in full, and its entry's name.
    fn named<'d>(&self, declaration: &'d Declaration<C>) -> (Vec<String>, Option<&'d Name>)
    where
        Desc<C::TokenMixer>: Named,
        Desc<C::Feed>: Named,
        Desc<C::Tokens>: Named,
        Desc<C::Experts>: Named,
    {
        let within = self.within();
        match declaration {
            Declaration::TokenMixer(declared) => {
                let name = declared.name.full(within);
                (declared.piece.names(Some(&name)), declared.entry.as_ref())
            }
            Declaration::Feed(declared) => {
                let name = declared.name.full(within);
                (declared.piece.names(Some(&name)), declared.entry.as_ref())
            }
            Declaration::Tokens(declared) => {
                let name = declared.name.full(within);
                (declared.piece.names(Some(&name)), declared.entry.as_ref())
            }
            // Their router where they run, which loading reads, and the feed beside them: their records are the catalog's.
            Declaration::Experts(declared) => {
                let mut pieces = Vec::new();
                if self.runs_experts(declared.key) {
                    pieces = declared.piece.names(Some(&declared.name.full(within)));
                }
                if let Some(beside) = &declared.beside {
                    pieces.extend(beside.feed.names(Some(&beside.name.full(within))));
                }
                (pieces, declared.entry.as_ref())
            }
            // Nothing: their records are the catalog's.
            Declaration::Records(_) => (Vec::new(), None),
        }
    }

    /// Has `visit` ask of each device that its pieces run on beside the model's own ([`Named::devices`]), its layer that guesses' after the
    /// others'.
    pub fn devices(&self, visit: &mut impl VisitDevices) -> Result<()>
    where
        Desc<C::TokenMixer>: Named,
        Desc<C::Feed>: Named,
        Desc<C::Tokens>: Named,
        Desc<C::Shortcut>: Named,
        Desc<C::Ends>: Named,
        Desc<C::Join>: Named,
        Desc<C::Experts>: Named,
    {
        for declaration in self.every_declaration() {
            match declaration {
                Declaration::TokenMixer(declared) => declared.piece.devices(visit)?,
                Declaration::Feed(declared) => declared.piece.devices(visit)?,
                Declaration::Tokens(declared) => declared.piece.devices(visit)?,
                Declaration::Experts(declared) => {
                    declared.piece.devices(visit)?;
                    if let Some(beside) = &declared.beside {
                        beside.feed.devices(visit)?;
                    }
                }
                Declaration::Records(_) => {}
            }
        }
        self.shortcut.devices(visit)?;
        self.ends.devices(visit)?;
        match &self.draft {
            Some(draft) => draft.join.devices(visit),
            None => Ok(()),
        }
    }

    /// The names of the tables that its token parts read, in full ([`Named::tables`]): no matrices of the format.
    pub fn tables(&self) -> BTreeSet<String>
    where
        Desc<C::Tokens>: Named,
    {
        let within = self.within();
        let tokens = self
            .every_declaration()
            .filter_map(|declaration| match declaration {
                Declaration::Tokens(declared) => Some(declared),
                _ => None,
            });
        let tables =
            tokens.flat_map(|declared| declared.piece.tables(Some(&declared.name.full(within))));
        tables.collect()
    }
}

impl<C: Choices> fmt::Debug for Resolved<C> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Resolved")
            .field("hidden", &self.hidden)
            .field("rows", &self.rows)
            .field("stops", &self.stops)
            .field("layout", &self.layout)
            .field("declared", &self.declared)
            .field("writers", &self.writers)
            .field("states", &self.states)
            .field("values", &self.values)
            .finish_non_exhaustive()
    }
}

impl<C: Choices> Spec<C> {
    /// The spec resolved, once: its runs as parts, their states numbered in the order their writers run and their values in the order
    /// they are written; its layer that guesses, if it has one, after them, its states after theirs and the waiting row's last. Fails
    /// without its ends, its shortcut or its last merge's name, or a layer that guesses without its own, or that reads the past other
    /// than in its first part, over pairs of its own, or runs other parts than feeds and experts after it; for a declaration without the
    /// name of its entry into the streams, but a part that reads the step's tokens, which has none; for states given to a part that
    /// isn't a mixer, or a feed, experts or a part of tokens that pass values; for experts without the spec's routes, routes to none
    /// of the experts or to more than there are, or to more than a `u16` numbers; for two declarations of experts numbered alike, the
    /// layer that guesses' among them, or experts run twice; for a named state that no part writes, or two do, used twice by one
    /// part, or read in the step before its writer runs, or a state of a part's own that it reads; for a value read before it is
    /// written, or written twice; or for more parts than the decoder numbers, or states or values than a `u16` does.
    pub fn resolve(self) -> Result<Resolved<C>> {
        let shortcut = self
            .shortcut
            .ok_or_else(|| Error::request(ResolveError::Shortcut))?;
        let ends = self
            .ends
            .ok_or_else(|| Error::request(ResolveError::Ends))?;
        let last = self
            .last
            .ok_or_else(|| Error::request(ResolveError::Last))?;
        let drafted = self.draft.iter().flat_map(|draft| &draft.declared);
        check_entries(&self.declared)?;
        check_experts(self.declared.iter().chain(drafted), self.routes.is_some())?;
        if let Some(routes) = &self.routes {
            check_route_sizes(routes.experts, routes.top)?;
        }

        let runs = taken(self.runs, 0)?;
        let mut numbering = Numbering::default();
        numbering.name(&runs)?;
        let mut layout = Layout::with_capacity(runs.len());
        let mut declared = Vec::with_capacity(runs.len());
        let mut ran = BTreeSet::new();
        for (at, run) in runs.iter().enumerate() {
            declared.push(run.part.at);
            layout.push(work(
                &self.declared,
                run,
                part_number(at)?,
                &mut ran,
                &mut numbering,
            )?);
        }
        let draft = (self.draft)
            .map(|draft| draft.resolve(layout.len(), numbering.next))
            .transpose()?;
        let weights = Weights::of(&self.declared, (&layout, &declared), draft.as_ref());
        Ok(Resolved {
            hidden: self.hidden,
            rows: self.rows,
            routes: self.routes,
            shortcut,
            ends,
            last,
            within: self.within,
            stops: self.stops,
            declarations: self.declared,
            layout,
            declared,
            writers: numbering.writers,
            states: numbering.states,
            values: numbering.values.into_names(),
            draft,
            weights,
        })
    }
}

impl Weights {
    /// Those that `declarations` choose, run by the trunk's parts of `layout` as `declared` says, and by the parts of `draft`, if
    /// there is one, after them.
    fn of<C: Choices>(
        declarations: &[Declaration<C>],
        (layout, declared): (&Layout, &[u32]),
        draft: Option<&ResolvedDraft<C>>,
    ) -> Self {
        let mut weights = Self::default();
        weights.feeds_of(declarations, layout, declared);
        if let Some(draft) = draft {
            let (parts, declared) = (&draft.layout.parts, &draft.declared);
            weights.feeds_of(&draft.declarations, parts, declared);
            weights.join = C::Join::arithmetic(&draft.join);
        }

        // Experts by key, which names one declaration of them, run or for their records alone, the layer that guesses' among them.
        let drafted = draft.into_iter().flat_map(|draft| &draft.declarations);
        let experts = declarations
            .iter()
            .chain(drafted)
            .filter_map(Declaration::experts);
        for experts in experts {
            let chosen = C::Experts::arithmetic(experts.piece);
            weights.experts.insert(experts.key, chosen);
        }
        weights
    }

    /// Adds the weights of the feed of each of the parts of `layout`, numbered on from those it has, each running its declaration of
    /// `declarations` as `declared` says.
    fn feeds_of<C: Choices>(
        &mut self,
        declarations: &[Declaration<C>],
        layout: &Layout,
        declared: &[u32],
    ) {
        let parts = layout.iter().zip(declared);
        let feeds = parts.map(|(work, &at)| match (work, &declarations[at as usize]) {
            (Work::Feed(()), Declaration::Feed(feed)) => C::Feed::arithmetic(&feed.piece),
            (Work::Experts(..), Declaration::Experts(experts)) => match &experts.beside {
                Some(beside) => C::Feed::arithmetic(&beside.feed),
                None => RecordArithmetic::default(),
            },
            _ => RecordArithmetic::default(),
        });
        self.feeds.extend(feeds);
    }
}

impl<C: Choices> Drafted<C> {
    /// It resolved after a trunk of `parts` parts and `states` states: its parts numbered on from the trunk's, its states on from the
    /// trunk's, the waiting row's after them. Fails for a part that names a state or passes values, or unless its first part alone
    /// reads the past, over pairs of its own ([`DraftLayout::check`]).
    fn resolve(self, parts: usize, states: usize) -> Result<ResolvedDraft<C>> {
        let last = (self.last).ok_or_else(|| Error::request(ResolveError::DraftMerge))?;
        check_entries(&self.declared)?;

        // Its states are its own, so none is named; nor is a value, which no part of it passes.
        let runs = taken(self.runs, parts)?;
        let names = |run: &Taken| {
            let named = (run.states.iter()).any(|used| matches!(used.state, StateRef::Named(_)));
            named || run.passed != Passed::default()
        };
        if let Some(at) = runs.iter().position(names) {
            return Err(Error::request(ResolveError::DraftState {
                part: parts + at,
            }));
        }
        let mut numbering = Numbering::from(states);
        let (mut layout, mut declared, mut ran) = (Layout::new(), Vec::new(), BTreeSet::new());
        for (at, run) in runs.iter().enumerate() {
            declared.push(run.part.at);
            let part = part_number(parts + at)?;
            layout.push(work(&self.declared, run, part, &mut ran, &mut numbering)?);
        }
        let layout = DraftLayout {
            parts: layout,
            waiting: state_number(numbering.next)?,
        };
        layout.check(part_number(parts)?, |state| {
            (states..numbering.next).contains(&usize::from(state))
        })?;
        Ok(ResolvedDraft {
            join: self.join,
            name: self.name,
            last,
            declarations: self.declared,
            layout,
            declared,
        })
    }
}

/// A run whose states are known: those given to a mixer, or by default its own.
struct Taken {
    part: PartRef,
    states: Vec<UsedState>,
    passed: Passed,
}

/// `runs`, numbered on from part `first`, their states known. Fails for states given to a part that isn't a mixer, or a named state
/// that a part uses twice.
fn taken(runs: Vec<Run>, first: usize) -> Result<Vec<Taken>> {
    let take = |(at, run): (usize, Run)| {
        let at = first + at;
        let states = match (run.part.kind, run.states) {
            (PartKind::TokenMixer, Some(given)) => given,
            (PartKind::TokenMixer | PartKind::Tokens, None) => vec![UsedState::own()],
            (PartKind::Feed | PartKind::Experts, None) => Vec::new(),
            (kind, Some(_)) => {
                return Err(Error::request(ResolveError::Kind { at, kind }));
            }
        };
        let mut named = BTreeSet::new();
        for used in &states {
            if let StateRef::Named(name) = &used.state
                && !named.insert(name)
            {
                return Err(Error::request(ResolveError::Repeated {
                    at,
                    name: name.to_owned(),
                }));
            }
        }
        Ok(Taken {
            part: run.part,
            states,
            passed: run.passed,
        })
    };
    runs.into_iter().enumerate().map(take).collect()
}

/// What runs use, numbered: states in the order their writers run, values in the order they are written.
#[derive(Default)]
struct Numbering {
    /// The named states' numbers.
    states: BTreeMap<String, u16>,
    /// The next state's number.
    next: usize,
    /// The part that writes each state numbered here, in order.
    writers: Vec<u16>,
    /// The values' numbers.
    values: Values,
}

/// Numbering on from state `next`.
impl From<usize> for Numbering {
    fn from(next: usize) -> Self {
        Self {
            next,
            ..Self::default()
        }
    }
}

/// Values' numbers, by name.
#[derive(Default)]
struct Values(BTreeMap<String, u16>);

impl Values {
    /// Their names, by number.
    fn into_names(self) -> Vec<String> {
        let mut names = vec![String::new(); self.0.len()];
        for (name, at) in self.0 {
            names[usize::from(at)] = name;
        }
        names
    }
}

impl Numbering {
    /// Names the states that `runs` write, with the numbers that [`state`](Self::state) gives them as they run, so that a part may
    /// read what is kept of one before its writer runs. Fails for a state that two parts write.
    fn name(&mut self, runs: &[Taken]) -> Result<()> {
        let uses = runs.iter().flat_map(|run| &run.states);
        let written = uses.filter(|used| used.effect == Effect::Writes);
        for (n, used) in written.enumerate() {
            if let StateRef::Named(name) = &used.state
                && (self.states)
                    .insert(name.clone(), state_number(self.next + n)?)
                    .is_some()
            {
                return Err(Error::request(ResolveError::Writers {
                    name: name.to_owned(),
                }));
            }
        }
        Ok(())
    }

    /// `used` by part `part`, numbered: a state written takes the next number, a state read its name's. Fails for a state of the
    /// part's own that it reads, a named one that no part writes, or one read in the step before its writer runs.
    fn state(&mut self, part: u16, used: &UsedState) -> Result<StateUse> {
        if used.effect == Effect::Writes {
            let state = state_number(self.next)?;
            self.next += 1;
            self.writers.push(part);
            return Ok(written(state));
        }

        let StateRef::Named(name) = &used.state else {
            return Err(Error::request(ResolveError::OwnRead { part }));
        };
        let state = *self.states.get(name).ok_or_else(|| {
            Error::request(ResolveError::NoWriter {
                part,
                name: name.to_owned(),
            })
        })?;
        // A part reads the step's rows of a state only after its writer; what is kept, whenever.
        if used.effect == Effect::ReadsStep && usize::from(state) >= self.next {
            return Err(Error::request(ResolveError::EarlyRead {
                part,
                name: name.to_owned(),
            }));
        }
        Ok(StateUse {
            state,
            effect: used.effect,
        })
    }

    /// The number of value `name`, which part `part` reads. Fails for one that no part before it writes.
    fn read(&self, part: u16, name: &str) -> Result<u16> {
        (self.values.0.get(name).copied()).ok_or_else(|| {
            Error::request(ResolveError::ValueRead {
                part,
                name: name.into(),
            })
        })
    }

    /// The number of value `name`, written: the next. Fails for one written before.
    fn write(&mut self, name: &str) -> Result<u16> {
        let values = &mut self.values.0;
        let at = value_number(values.len())?;
        if values.insert(name.into(), at).is_some() {
            return Err(Error::request(ResolveError::ValueWritten {
                name: name.into(),
            }));
        }
        Ok(at)
    }
}

/// What part `part` does that runs `run` of `declared`, its states and values numbered by `numbering`; `ran`, the experts run so far.
/// Fails for a feed, experts or a part of tokens that pass values, or experts run twice.
fn work<C: Choices>(
    declared: &[Declaration<C>],
    run: &Taken,
    part: u16,
    ran: &mut BTreeSet<u32>,
    numbering: &mut Numbering,
) -> Result<Work<Uses, (), StateUse>> {
    let kind = run.part.kind;
    if kind != PartKind::TokenMixer && run.passed != Passed::default() {
        return Err(Error::request(ResolveError::Passing { part, kind }));
    }
    let states = (run.states.iter())
        .map(|used| numbering.state(part, used))
        .collect::<Result<Vec<_>>>()?;

    Ok(match kind {
        PartKind::Feed => Work::Feed(()),
        PartKind::Experts => experts_run(declared, run.part.at, ran)?,
        PartKind::Tokens => {
            let [own] = states[..] else {
                unreachable!("a part of tokens writes one state of its own")
            };
            Work::Tokens(own)
        }
        PartKind::TokenMixer => {
            let reads = (run.passed.reads.iter())
                .map(|value| numbering.read(part, value))
                .collect::<Result<_>>()?;
            let writes = (run.passed.writes.iter())
                .map(|value| numbering.write(value))
                .collect::<Result<_>>()?;
            Work::TokenMixer(Uses {
                states,
                reads,
                writes,
            })
        }
    })
}

/// State `state`, written.
const fn written(state: u16) -> StateUse {
    StateUse {
        state,
        effect: Effect::Writes,
    }
}

/// State `at`'s number. Fails past what a `u16` numbers.
fn state_number(at: usize) -> Result<u16> {
    u16::try_from(at).map_err(|_| Error::request(ResolveError::States { at }))
}

/// Value `at`'s number. Fails past what a `u16` numbers.
fn value_number(at: usize) -> Result<u16> {
    u16::try_from(at).map_err(|_| Error::request(ResolveError::Values { at }))
}

/// The part of experts that runs declaration `at` of `declared`, numbered in the store as declared; `ran`, those run so far. Fails for
/// a declaration of another kind, or one that ran before: experts that run in several passes would need a number of each run apart.
fn experts_run<C: Choices>(
    declared: &[Declaration<C>],
    at: u32,
    ran: &mut BTreeSet<u32>,
) -> Result<Work<Uses, (), StateUse>> {
    let Some(Declaration::Experts(experts)) = declared.get(at as usize) else {
        return Err(Error::request(ResolveError::NotExperts { at }));
    };
    if !ran.insert(at) {
        return Err(Error::request(ResolveError::Shared { at }));
    }
    Ok(Work::Experts(
        experts.key,
        experts.beside.as_ref().map(|_| ()),
    ))
}

/// Fails for a declaration without the name of its entry into the streams: every one that loads enters them by weights of its own, but
/// a part of tokens, which enters them by none, and experts declared for their records alone, of which the decoder loads nothing.
fn check_entries<C: Choices>(declared: &[Declaration<C>]) -> Result<()> {
    let entries = declared.iter().map(|declaration| match declaration {
        Declaration::TokenMixer(declared) => Some(&declared.entry),
        Declaration::Feed(declared) => Some(&declared.entry),
        Declaration::Experts(declared) => Some(&declared.entry),
        Declaration::Tokens(_) | Declaration::Records(_) => None,
    });
    match entries
        .into_iter()
        .position(|entry| entry.is_some_and(Option::is_none))
    {
        Some(at) => Err(Error::request(ResolveError::Entry { at })),
        None => Ok(()),
    }
}

/// Fails for declarations of experts, run or for their records alone, without the spec's routes, or two of them numbered alike in the
/// store.
fn check_experts<'d, C: Choices>(
    declared: impl Iterator<Item = &'d Declaration<C>>,
    routed: bool,
) -> Result<()> {
    let mut keys = BTreeSet::new();
    for experts in declared.filter_map(Declaration::experts) {
        if !routed {
            return Err(Error::request(ResolveError::Routes));
        }
        if !keys.insert(experts.key) {
            return Err(Error::request(ResolveError::Duplicate {
                layer: experts.key,
            }));
        }
    }
    Ok(())
}
