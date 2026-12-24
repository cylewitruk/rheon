//! What a step's backward lends its stages.

use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    sync::{Mutex, PoisonError},
};

use rheon_core::{Error, ParamKey, Result, params::Lent};

/// A backward stage did not use a gradient as planned.
#[derive(Debug, thiserror::Error)]
pub enum LoanError {
    /// The borrower did not return a gradient.
    #[error("{key}, lent and not given back")]
    Outstanding {
        /// Requested key.
        key: ParamKey,
    },
    /// No stage trained this record.
    #[error("{key}, which no stage of the backward trains")]
    Unused {
        /// Requested key.
        key: ParamKey,
    },
}

/// A step's trained records' gradients in progress, by key, and the places of the gradient of what each sequence's step wrote of a
/// state, lent to the stages that add to them.
#[derive(Debug)]
pub struct Folds<G, W> {
    grads: Mutex<BTreeMap<ParamKey, G>>,
    taken: Mutex<BTreeSet<ParamKey>>,
    places: Mutex<HashMap<u16, Vec<Option<W>>>>,
}

impl<G, W> Folds<G, W> {
    /// Of `grads`, and no places yet.
    pub fn new(grads: BTreeMap<ParamKey, G>) -> Self {
        Self {
            grads: Mutex::new(grads),
            taken: Mutex::new(BTreeSet::new()),
            places: Mutex::new(HashMap::new()),
        }
    }

    /// The gradients in progress, in key order; refused if one is still lent, or no stage took it, which no stage trains.
    pub fn into_grads(self) -> Result<BTreeMap<ParamKey, G>> {
        let grads = (self.grads.into_inner()).unwrap_or_else(PoisonError::into_inner);
        let taken = (self.taken.into_inner()).unwrap_or_else(PoisonError::into_inner);
        if let Some(key) = taken.iter().find(|&key| !grads.contains_key(key)) {
            return Err(Error::contract(LoanError::Outstanding { key: key.clone() }));
        }
        if let Some(key) = grads.keys().find(|&key| !taken.contains(key)) {
            return Err(Error::contract(LoanError::Unused { key: key.clone() }));
        }
        Ok(grads)
    }
}

impl<G, W> Lent<G, W> for Folds<G, W> {
    fn take(&self, key: &ParamKey) -> Option<G> {
        let mut grads = self.grads.lock().unwrap_or_else(PoisonError::into_inner);
        let taken = grads.remove(key);
        if taken.is_some() {
            let mut keys = self.taken.lock().unwrap_or_else(PoisonError::into_inner);
            keys.insert(key.clone());
        }
        taken
    }

    fn give(&self, key: &ParamKey, grads: G) {
        let mut all = self.grads.lock().unwrap_or_else(PoisonError::into_inner);
        all.insert(key.clone(), grads);
    }

    fn places(&self, state: u16, sequences: usize) -> Vec<Option<W>> {
        let mut places = self.places.lock().unwrap_or_else(PoisonError::into_inner);
        places
            .remove(&state)
            .unwrap_or_else(|| (0..sequences).map(|_| None).collect())
    }

    fn give_places(&self, state: u16, given: Vec<Option<W>>) {
        let mut places = self.places.lock().unwrap_or_else(PoisonError::into_inner);
        places.insert(state, given);
    }
}
