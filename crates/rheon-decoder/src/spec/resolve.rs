//! A spec resolved once, into what the decoder runs: its parts as a layout, each naming its declaration, and its states numbered.

use std::{
    collections::{BTreeMap, BTreeSet},
    fmt,
};

use rheon_core::{
    Activations, DType, Error, ExpertArithmetic, Experts, QuantFormat, RecordArithmetic, Result,
    TensorSource,
    ir::{Effect, StateUse},
};

use rheon_layers::moe::check_route_sizes;

use super::{
    Choices, Declaration, Desc, Drafted, Name, Named, NamedJoin, NamedShortcut, PartKind, RoutesOf,
    RowType, Run, Spec, States, fresh,
};
use crate::{DraftLayout, Layout, Uses, Work, experts_arithmetic, part_number};

/// A spec, resolved: the parts it runs as the decoder's layout, the declaration each runs, which part writes each state, and its
/// settings. It knows no backend; loading borrows it.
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
    draft: Option<ResolvedDraft<C>>,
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
        let dtype = self.rows.ok_or_else(|| {
            Error::InvalidConfig("a spec whose rows' type isn't known yet".into())
        })?;
        Ok(Activations {
            dtype,
            width: self.hidden,
        })
    }

    /// How rows are routed to its experts. Fails for a spec that doesn't say.
    pub fn routes(&self) -> Result<&RoutesOf<C>> {
        (self.routes.as_ref())
            .ok_or_else(|| Error::InvalidConfig("a spec of experts without their routes".into()))
    }

    /// The type of its rows: the one the spec says, or else the one `format` reads the first of its ends' tables that `source` holds
    /// in. Fails if neither says it, as when a rank holds neither table, or for rows of no width or of a type that isn't of numbers
    /// with fractions.
    pub fn row_type<Q: QuantFormat>(&self, format: &Q, source: &impl TensorSource) -> Result<DType>
    where
        Desc<C::Ends>: RowType,
    {
        let (hidden, prefix) = (self.hidden, self.within());
        let dtype = match self.rows {
            Some(dtype) => dtype,
            None => (self.ends.stored_rows(format, source, prefix, hidden)?).ok_or_else(|| {
                Error::InvalidConfig(
                    "the rows' type: the spec says none, and these tensors hold neither of its ends' tables; say it with `Spec::rows`"
                        .into(),
                )
            })?,
        };
        if hidden == 0 || !dtype.is_float() {
            return Err(Error::InvalidConfig(format!(
                "rows of {hidden} values of {dtype:?}"
            )));
        }
        Ok(dtype)
    }

    /// The same, its rows' type known ([`row_type`](Self::row_type)): what is known of the model before anything is loaded.
    pub fn typed<Q: QuantFormat>(mut self, format: &Q, source: &impl TensorSource) -> Result<Self>
    where
        Desc<C::Ends>: RowType,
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
        Desc<C::Mixer>: Named,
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
        Desc<C::Mixer>: Named,
        Desc<C::Feed>: Named,
        Desc<C::Tokens>: Named,
        Desc<C::Experts>: Named,
    {
        let within = self.within();
        match declaration {
            Declaration::Mixer(declared) => {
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

/// Its routed experts run with their weights as stored, as the decoder's do unless a model chooses others.
impl<C: Choices, X: Experts> ExpertArithmetic<X> for Resolved<C> {
    fn expert_arithmetic(&self, _: u16) -> Vec<RecordArithmetic> {
        vec![experts_arithmetic()]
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
            .finish_non_exhaustive()
    }
}

impl<C: Choices> Spec<C> {
    /// The spec resolved, once: its runs as parts, their states numbered in the order their parts run, what they pass checked; its layer
    /// that guesses, if it has one, after them, its states after theirs and the waiting row's last. Fails without its ends, its
    /// shortcut or its last merge's name, or a layer that guesses without its own, or that reads the past other than in its first
    /// part, over pairs, or runs other parts than feeds and experts after it; for a declaration without the name of its entry into
    /// the streams, but a part that reads the step's tokens, which has none; for a feed, experts or a part of tokens that pass values;
    /// for experts without the spec's routes, routes to none of the experts or to more than there are, or to more than a `u16` numbers;
    /// for two declarations of experts numbered alike, the layer that guesses' among them, or experts run twice; for a state that no
    /// part writes, or two do, used twice by one part, or read in the step before its writer runs; for a value read before it is
    /// written, or written twice; or for more parts than the decoder numbers, or states than a `u16` does.
    pub fn resolve(self) -> Result<Resolved<C>> {
        let missing = |what: &str| Error::InvalidConfig(format!("a spec without its {what}"));
        let shortcut = self.shortcut.ok_or_else(|| missing("shortcut"))?;
        let ends = self.ends.ok_or_else(|| missing("ends"))?;
        let last = self.last.ok_or_else(|| missing("last merge"))?;
        let drafted = self.draft.iter().flat_map(|draft| &draft.declared);
        check_entries(&self.declared)?;
        check_experts(self.declared.iter().chain(drafted), self.routes.is_some())?;
        if let Some(routes) = &self.routes {
            check_route_sizes(routes.experts, routes.top)?;
        }

        // The states that runs name, which they write; fresh states take the lowest numbers free after them, in order of runs.
        let mut writers = BTreeMap::new();
        for (at, run) in self.runs.iter().enumerate() {
            if let Some(States::Given(uses)) = &run.states {
                for used in uses.iter().filter(|used| used.effect == Effect::Writes) {
                    let part = part_number(at)?;
                    if writers.insert(used.state, part).is_some() {
                        return Err(Error::InvalidConfig(format!(
                            "state {} written by two parts",
                            used.state
                        )));
                    }
                }
            }
        }
        let named: BTreeSet<u16> = writers.keys().copied().collect();
        let mut free = (0..=u16::MAX).filter(|state| !named.contains(state));
        let mut layout = Layout::with_capacity(self.runs.len());
        let mut declared = Vec::with_capacity(self.runs.len());
        let mut ran = BTreeSet::new();
        for (at, run) in self.runs.into_iter().enumerate() {
            let part = part_number(at)?;
            // A state of the part's own, numbered after those taken, which it writes.
            let fresh = || {
                let state = free.next().ok_or_else(too_many_states)?;
                writers.insert(state, part);
                Ok(written(state))
            };
            declared.push(run.part.at);
            layout.push(work(&self.declared, run, at, &mut ran, fresh)?);
        }
        let writers = dense(writers)?;
        check_uses(&layout, &writers)?;
        let draft = (self.draft)
            .map(|draft| draft.resolve(layout.len(), writers.len()))
            .transpose()?;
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
            writers,
            draft,
        })
    }
}

impl<C: Choices> Drafted<C> {
    /// It resolved after a trunk of `parts` parts and `states` states: its parts numbered on from the trunk's, each a state of its own
    /// numbered on from the trunk's, the waiting row's after them.
    fn resolve(self, parts: usize, states: usize) -> Result<ResolvedDraft<C>> {
        let last = (self.last).ok_or_else(|| {
            Error::InvalidConfig("a layer that guesses without its last merge".into())
        })?;
        check_entries(&self.declared)?;

        let mut next = states;
        let (mut layout, mut declared, mut ran) = (Layout::new(), Vec::new(), BTreeSet::new());
        for (at, part) in self.parts.into_iter().enumerate() {
            part_number(parts + at)?;
            let own = || {
                let state = u16::try_from(next).map_err(|_| too_many_states())?;
                next += 1;
                Ok(written(state))
            };
            declared.push(part.at);
            layout.push(work(&self.declared, fresh(part), at, &mut ran, own)?);
        }
        // Its own states, pairs, are those after the trunk's.
        let waiting = u16::try_from(next).map_err(|_| too_many_states())?;
        let layout = DraftLayout {
            parts: layout,
            waiting,
        };
        layout.check(part_number(parts)?, |state| {
            (states..next).contains(&usize::from(state))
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

/// What part `at` does that runs `run` of `declared`; `ran`, the experts run so far; a state of its own made by `fresh`. Fails for a
/// feed, experts or a part of tokens that pass values, or experts run twice.
fn work<C: Choices>(
    declared: &[Declaration<C>],
    run: Run,
    at: usize,
    ran: &mut BTreeSet<u32>,
    mut fresh: impl FnMut() -> Result<StateUse>,
) -> Result<Work<Uses, (), StateUse>> {
    Ok(match (run.part.kind, run.states) {
        (PartKind::Feed | PartKind::Experts | PartKind::Tokens, _)
            if run.passed != super::Passed::default() =>
        {
            return Err(Error::InvalidConfig(format!(
                "part {at}, of kind {:?}, passes values of the step",
                run.part.kind
            )));
        }
        (PartKind::Feed, _) => Work::Feed(()),
        (PartKind::Experts, _) => experts_run(declared, run.part.at, ran)?,
        // Never given states, which running it refuses.
        (PartKind::Tokens, _) => Work::Tokens(fresh()?),
        (PartKind::Mixer, states) => {
            let states = match states {
                Some(States::Given(uses)) => uses,
                Some(States::Fresh) | None => vec![fresh()?],
            };
            Work::Mixer(Uses {
                states,
                reads: run.passed.reads,
                writes: run.passed.writes,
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

fn too_many_states() -> Error {
    Error::InvalidConfig("more states than a u16 numbers".into())
}

/// The part of experts that runs declaration `at` of `declared`, numbered in the store as declared; `ran`, those run so far. Fails for
/// a declaration of another kind, or one that ran before: experts that run in several passes would need a number of each run apart.
fn experts_run<C: Choices>(
    declared: &[Declaration<C>],
    at: u32,
    ran: &mut BTreeSet<u32>,
) -> Result<Work<Uses, (), StateUse>> {
    let Some(Declaration::Experts(experts)) = declared.get(at as usize) else {
        return Err(Error::InvalidConfig(format!(
            "a part of experts that runs declaration {at}, of another kind"
        )));
    };
    if !ran.insert(at) {
        return Err(Error::InvalidConfig(format!(
            "declaration {at} of experts runs twice; experts that run in several passes aren't built"
        )));
    }
    Ok(Work::Experts(
        experts.key,
        experts.beside.as_ref().map(|_| ()),
    ))
}

/// Fails for a declaration without the name of its entry into the streams: every one that loads enters them by weights of its own, but
/// a part of tokens, which enters them by none.
fn check_entries<C: Choices>(declared: &[Declaration<C>]) -> Result<()> {
    let entries = declared.iter().map(|declaration| match declaration {
        Declaration::Mixer(declared) => Some(&declared.entry),
        Declaration::Feed(declared) => Some(&declared.entry),
        Declaration::Experts(declared) => Some(&declared.entry),
        Declaration::Tokens(_) => None,
    });
    match entries
        .into_iter()
        .position(|entry| entry.is_some_and(Option::is_none))
    {
        Some(at) => Err(Error::InvalidConfig(format!(
            "declaration {at} without the name of its entry into the streams"
        ))),
        None => Ok(()),
    }
}

/// Fails for declarations of experts without the spec's routes, or two of them numbered alike in the store.
fn check_experts<'d, C: Choices>(
    declared: impl Iterator<Item = &'d Declaration<C>>,
    routed: bool,
) -> Result<()> {
    let mut keys = BTreeSet::new();
    for declaration in declared {
        let Declaration::Experts(experts) = declaration else {
            continue;
        };
        if !routed {
            return Err(Error::InvalidConfig(
                "a spec without its routes of its experts".into(),
            ));
        }
        if !keys.insert(experts.key) {
            return Err(Error::InvalidConfig(format!(
                "two declarations of experts numbered {}",
                experts.key
            )));
        }
    }
    Ok(())
}

/// Each state's writer, by number, if the states are numbered `0..n`.
fn dense(writers: BTreeMap<u16, u16>) -> Result<Vec<u16>> {
    let gap = writers
        .keys()
        .enumerate()
        .find(|&(at, &state)| usize::from(state) != at);
    if let Some((at, _)) = gap {
        return Err(Error::InvalidConfig(format!("no part writes state {at}")));
    }
    Ok(writers.into_values().collect())
}

/// Fails for a state that no part writes, used twice by one part, or read in the step before its writer runs; or for a value read
/// before it is written, or written twice.
fn check_uses(layout: &Layout, writers: &[u16]) -> Result<()> {
    let mut written = BTreeSet::new();
    for (at, work) in layout.iter().enumerate() {
        let Work::Mixer(uses) = work else {
            continue;
        };
        for (n, used) in uses.states.iter().enumerate() {
            let writer = writers.get(usize::from(used.state)).ok_or_else(|| {
                Error::InvalidConfig(format!(
                    "part {at} uses state {}, which no part writes",
                    used.state
                ))
            })?;
            if uses.states[..n]
                .iter()
                .any(|other| other.state == used.state)
            {
                return Err(Error::InvalidConfig(format!(
                    "part {at} uses state {} twice",
                    used.state
                )));
            }
            // A part reads the step's rows of a state only after its writer; what is kept, whenever.
            if used.effect == Effect::ReadsStep && usize::from(*writer) >= at {
                return Err(Error::InvalidConfig(format!(
                    "part {at} reads state {} in the step before part {writer} writes it",
                    used.state
                )));
            }
        }
        for value in &uses.reads {
            if !written.contains(value) {
                return Err(Error::InvalidConfig(format!(
                    "part {at} reads value {value}, which no part before it writes"
                )));
            }
        }
        for &value in &uses.writes {
            if !written.insert(value) {
                return Err(Error::InvalidConfig(format!("value {value} written twice")));
            }
        }
    }
    Ok(())
}
