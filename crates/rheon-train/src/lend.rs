//! What a step's backward lends its stages.

use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    mem,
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

/// A step's trained records' gradients in progress, by key; the places of the gradient of what each sequence's step wrote of a
/// state; and each sequence's gradient of what a state keeps: lent to the stages that add to them.
#[derive(Debug)]
pub struct Folds<G, W, K> {
    grads: Mutex<BTreeMap<ParamKey, G>>,
    taken: Mutex<BTreeSet<ParamKey>>,
    places: Mutex<HashMap<u16, Vec<Option<W>>>>,
    kept: Mutex<HashMap<u16, Vec<Option<K>>>>,
}

impl<G, W, K> Folds<G, W, K> {
    /// Of `grads`, and no places or gradients of what is kept yet.
    pub fn new(grads: BTreeMap<ParamKey, G>) -> Self {
        Self {
            grads: Mutex::new(grads),
            taken: Mutex::new(BTreeSet::new()),
            places: Mutex::new(HashMap::new()),
            kept: Mutex::new(HashMap::new()),
        }
    }

    /// The same, each state's places beginning as `places` has them, and its gradients of what is kept as `kept`.
    #[must_use]
    pub fn with(
        self,
        places: HashMap<u16, Vec<Option<W>>>,
        kept: HashMap<u16, Vec<Option<K>>>,
    ) -> Self {
        Self {
            places: Mutex::new(places),
            kept: Mutex::new(kept),
            ..self
        }
    }

    /// Takes each state's gradients of what is kept, as the stages gave them back.
    pub fn take_kept(&self) -> HashMap<u16, Vec<Option<K>>> {
        let mut kept = self.kept.lock().unwrap_or_else(PoisonError::into_inner);
        mem::take(&mut *kept)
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

impl<G, W, K> Lent<G, W, K> for Folds<G, W, K> {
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

    fn kept(&self, state: u16, sequences: usize) -> Vec<Option<K>> {
        let mut kept = self.kept.lock().unwrap_or_else(PoisonError::into_inner);
        kept.remove(&state)
            .unwrap_or_else(|| (0..sequences).map(|_| None).collect())
    }

    fn give_kept(&self, state: u16, given: Vec<Option<K>>) {
        let mut kept = self.kept.lock().unwrap_or_else(PoisonError::into_inner);
        kept.insert(state, given);
    }
}
