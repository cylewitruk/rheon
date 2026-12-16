//! A spec resolved once, into what the decoder runs: its parts as a layout, each naming its declaration, and its states numbered.

use std::{
    collections::{BTreeMap, BTreeSet},
    fmt,
};

use rheon_core::{
    DType, Error, Result,
    ir::{Effect, StateUse},
};

use super::{Choices, Declaration, Desc, Named, PartKind, Spec, States};
use crate::{Layout, Uses, Work};

/// A spec, resolved: the parts it runs as the decoder's layout, the declaration each runs, which part writes each state, and its
/// settings. It knows no backend; loading borrows it.
pub struct Resolved<C: Choices> {
    hidden: usize,
    rows: Option<DType>,
    shortcut: Desc<C::Shortcut>,
    ends: Desc<C::Ends>,
    last: String,
    within: Option<String>,
    stops: Vec<u32>,
    declarations: Vec<Declaration<C>>,
    layout: Layout,
    declared: Vec<u32>,
    writers: Vec<u16>,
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

    /// Its declarations, by number.
    pub fn declarations(&self) -> &[Declaration<C>] {
        &self.declarations
    }

    /// Its rows' width.
    pub const fn hidden(&self) -> usize {
        self.hidden
    }

    /// The type of its rows, if the spec said it.
    pub const fn rows(&self) -> Option<DType> {
        self.rows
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
    /// and its entry's, the last merge's and the ends'.
    pub fn names(&self) -> BTreeSet<String>
    where
        Desc<C::Mixer>: Named,
        Desc<C::Feed>: Named,
        Desc<C::Shortcut>: Named,
        Desc<C::Ends>: Named,
    {
        let mut names = BTreeSet::new();
        for declaration in &self.declarations {
            let (pieces, entry) = match declaration {
                Declaration::Mixer(declared) => {
                    let name = self.under(&declared.name);
                    (declared.piece.names(Some(&name)), &declared.entry)
                }
                Declaration::Feed(declared) => {
                    let name = self.under(&declared.name);
                    (declared.piece.names(Some(&name)), &declared.entry)
                }
            };
            names.extend(pieces);
            if let Some(entry) = entry {
                names.extend(self.shortcut.names(Some(&self.under(entry))));
            }
        }
        names.extend(self.shortcut.names(Some(&self.last())));
        names.extend(self.ends.names(self.within()));
        names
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
    /// The spec resolved, once: its runs as parts, their states numbered, what they pass checked. Fails without its ends, its
    /// shortcut or its last merge's name; for a declaration without the name of its entry into the streams, or a feed that passes
    /// values; for
    /// a state that no part writes, or two do, used twice by one part, or read in the step before its writer runs; for a value read
    /// before it is written, or written twice; or for more parts or states than a `u16` numbers.
    pub fn resolve(self) -> Result<Resolved<C>> {
        let missing = |what: &str| Error::InvalidConfig(format!("a spec without its {what}"));
        let shortcut = self.shortcut.ok_or_else(|| missing("shortcut"))?;
        let ends = self.ends.ok_or_else(|| missing("ends"))?;
        let last = self.last.ok_or_else(|| missing("last merge"))?;
        let too_many = |what: &str| Error::InvalidConfig(format!("more {what} than a u16 numbers"));
        // As many parts as the decoder numbers.
        u16::try_from(self.runs.len()).map_err(|_| too_many("parts"))?;
        // Every declaration that loads enters the streams by weights of its own.
        let entries = self.declared.iter().map(|declaration| match declaration {
            Declaration::Mixer(declared) => &declared.entry,
            Declaration::Feed(declared) => &declared.entry,
        });
        if let Some(at) = entries.into_iter().position(Option::is_none) {
            return Err(Error::InvalidConfig(format!(
                "declaration {at} without the name of its entry into the streams"
            )));
        }

        // The states that runs name, which they write; fresh states take the lowest numbers free after them, in order of runs.
        let mut writers = BTreeMap::new();
        for (at, run) in self.runs.iter().enumerate() {
            if let Some(States::Given(uses)) = &run.states {
                for used in uses.iter().filter(|used| used.effect == Effect::Writes) {
                    let part = u16::try_from(at).map_err(|_| too_many("parts"))?;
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
        for (at, run) in self.runs.into_iter().enumerate() {
            let part = u16::try_from(at).map_err(|_| too_many("parts"))?;
            let work = match (run.part.kind, run.states) {
                (PartKind::Feed, _) if run.passed != super::Passed::default() => {
                    return Err(Error::InvalidConfig(format!(
                        "part {at}, a feed, passes values of the step"
                    )));
                }
                (PartKind::Feed, _) => Work::Feed(()),
                (PartKind::Mixer, states) => {
                    let states = match states {
                        Some(States::Given(uses)) => uses,
                        Some(States::Fresh) | None => {
                            let state = free.next().ok_or_else(|| too_many("states"))?;
                            writers.insert(state, part);
                            vec![StateUse {
                                state,
                                effect: Effect::Writes,
                            }]
                        }
                    };
                    Work::Mixer(Uses {
                        states,
                        reads: run.passed.reads,
                        writes: run.passed.writes,
                    })
                }
            };
            layout.push(work);
            declared.push(run.part.at);
        }
        let writers = dense(writers)?;
        check_uses(&layout, &writers)?;
        Ok(Resolved {
            hidden: self.hidden,
            rows: self.rows,
            shortcut,
            ends,
            last,
            within: self.within,
            stops: self.stops,
            declarations: self.declared,
            layout,
            declared,
            writers,
        })
    }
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
