//! The part that writes each state, of a layout.

use std::collections::BTreeMap;

use rheon_core::ir::Effect;
use rheon_decoder::{DraftLayout, Layout, Work};

/// The part that writes a state: its name, `part.{n}` of the layout, `draft.part.{n}` of the layer that guesses' or `draft.waiting`;
/// and the place of the state among the part's uses.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Writer {
    /// The part's name.
    pub part: String,
    /// The place of the state among the part's uses.
    pub used: usize,
}

impl Writer {
    /// Its name with the state's place: `{part}.use.{used}`, for a part that writes more than one state.
    pub fn by_use(&self) -> String {
        format!("{}.use.{}", self.part, self.used)
    }
}

/// The part that writes each state, by the state's number: of `layout`, then of `draft`'s parts, and `draft`'s row that waits.
pub fn writers(layout: &Layout, draft: Option<&DraftLayout>) -> BTreeMap<u16, Writer> {
    let mut writers = BTreeMap::new();
    let mut named = |under: &str, parts: &Layout| {
        for (at, work) in parts.iter().enumerate() {
            let used = match work {
                Work::TokenMixer(uses) => uses.states.clone(),
                Work::Tokens(used) => vec![*used],
                Work::Feed(()) | Work::Experts(..) => Vec::new(),
            };
            let written =
                (used.iter().enumerate()).filter(|(_, used)| used.effect == Effect::Writes);
            for (place, used) in written {
                let part = format!("{under}part.{at}");
                writers.insert(used.state, Writer { part, used: place });
            }
        }
    };

    named("", layout);
    if let Some(draft) = draft {
        named("draft.", &draft.parts);
        let waiting = Writer {
            part: "draft.waiting".into(),
            used: 0,
        };
        writers.insert(draft.waiting, waiting);
    }
    writers
}
