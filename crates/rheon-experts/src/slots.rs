//! A store's slots by number.

use std::{
    ops::{Index, IndexMut},
    sync::Arc,
};

use rheon_core::{Backend, Slot};

/// Slots by number. A number may have none: its slot has gone, and another may take it.
#[derive(Debug)]
pub struct Slots<B: Backend>(Vec<Option<Arc<Slot<B>>>>);

impl<B: Backend> Slots<B> {
    /// Numbers there are, with a slot or without.
    pub const fn numbers(&self) -> usize {
        self.0.len()
    }

    /// Slot `at`, if there is one.
    pub fn get(&self, at: usize) -> Option<&Arc<Slot<B>>> {
        self.0.get(at)?.as_ref()
    }

    /// The slots, each with its number.
    pub fn iter(&self) -> impl Iterator<Item = (usize, &Arc<Slot<B>>)> {
        let slots = self.0.iter().enumerate();
        slots.filter_map(|(at, slot)| Some((at, slot.as_ref()?)))
    }

    /// Gives number `at`, which has none, or is the next, a slot.
    pub fn put(&mut self, at: usize, slot: Arc<Slot<B>>) {
        if at == self.0.len() {
            self.0.push(Some(slot));
        } else {
            self.0[at] = Some(slot);
        }
    }

    /// Takes slot `at` from its number, if there is one.
    pub fn take(&mut self, at: usize) -> Option<Arc<Slot<B>>> {
        self.0.get_mut(at)?.take()
    }
}

impl<B: Backend> FromIterator<Arc<Slot<B>>> for Slots<B> {
    fn from_iter<I: IntoIterator<Item = Arc<Slot<B>>>>(slots: I) -> Self {
        Self(slots.into_iter().map(Some).collect())
    }
}

impl<B: Backend> Index<usize> for Slots<B> {
    type Output = Arc<Slot<B>>;

    fn index(&self, at: usize) -> &Self::Output {
        self.get(at).expect("a number with a slot")
    }
}

impl<B: Backend> IndexMut<usize> for Slots<B> {
    fn index_mut(&mut self, at: usize) -> &mut Self::Output {
        self.0[at].as_mut().expect("a number with a slot")
    }
}
