//! Responses held for `previous_response_id`: each one's whole item history, its input resolved and its output as sent; the oldest
//! is dropped first.

use std::{
    collections::VecDeque,
    sync::{Arc, Mutex, PoisonError},
};

use serde_json::Value;

/// The held responses.
#[derive(Debug, Default)]
pub struct Store {
    most: usize,
    held: Mutex<VecDeque<(String, Arc<Vec<Value>>)>>,
}

impl Store {
    /// A store of at most `most` responses; none, for 0.
    pub fn new(most: usize) -> Self {
        Self {
            most,
            held: Mutex::default(),
        }
    }

    /// The history of response `id`, if it is held.
    pub fn get(&self, id: &str) -> Option<Arc<Vec<Value>>> {
        let held = self.held.lock().unwrap_or_else(PoisonError::into_inner);
        held.iter()
            .find(|(held, _)| held == id)
            .map(|(_, history)| Arc::clone(history))
    }

    /// Holds response `id` with its `history`, dropping the oldest beyond the most held.
    pub fn hold(&self, id: String, history: Vec<Value>) {
        if self.most == 0 {
            return;
        }
        let mut held = self.held.lock().unwrap_or_else(PoisonError::into_inner);
        while held.len() >= self.most {
            held.pop_front();
        }
        held.push_back((id, Arc::new(history)));
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn the_oldest_is_dropped_first_and_none_are_held_at_zero() {
        let store = Store::new(2);
        for id in ["a", "b", "c"] {
            store.hold(id.to_owned(), vec![json!(id)]);
        }
        assert!(store.get("a").is_none());
        assert_eq!(store.get("c").as_deref(), Some(&vec![json!("c")]));
        let none = Store::new(0);
        none.hold("a".to_owned(), Vec::new());
        assert!(none.get("a").is_none());
    }
}
