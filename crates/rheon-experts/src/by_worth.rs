//! A store's slots by what its rule thinks their experts are worth, kept between requests.

use std::{
    cmp::{Ordering, Reverse},
    collections::{BTreeSet, BinaryHeap},
    ops::Range,
};

use rheon_core::{Backend, ExpertKey, Slot, SlotStatus};

use crate::{Keep, slots::Slots};

/// Slots that hold an expert, by layer, each layer's in the order its rule drops them, and the slots not seen to hold one. A layer's
/// order is made again only when the rule says its worths may have changed, or slots joined it.
pub struct ByWorth {
    /// The expert each slot was last seen to hold, since it was given it.
    seen: Vec<Option<ExpertKey>>,
    /// Slots not seen to hold an expert since they were given one, or never given one.
    unseen: BTreeSet<usize>,
    /// By layer.
    layers: Vec<Order>,
    /// The merge of the layers' orders, kept to be used again.
    next: BinaryHeap<Reverse<Next>>,
}

/// A layer's slots that hold an expert.
#[derive(Default)]
struct Order {
    /// The rule's count of the layer's changes when its slots were put in order; none if slots joined it since.
    changes: Option<u64>,
    /// Its slots, with their experts' worth, by worth, then by place.
    slots: Vec<Ranked>,
}

/// A slot, its expert, and what that is worth.
#[derive(Clone, Copy)]
struct Ranked {
    worth: f64,
    at: usize,
    key: ExpertKey,
}

impl Ranked {
    /// By worth, then by place: the order in which a rule that drops the least worth first, of equal ones the first by place, drops
    /// them.
    fn cmp(&self, other: &Self) -> Ordering {
        self.worth
            .total_cmp(&other.worth)
            .then(self.at.cmp(&other.at))
    }
}

/// A layer's next slot, in the merge of all layers' orders.
struct Next {
    ranked: Ranked,
    layer: usize,
    place: usize,
}

impl PartialEq for Next {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for Next {}

impl PartialOrd for Next {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Next {
    fn cmp(&self, other: &Self) -> Ordering {
        self.ranked.cmp(&other.ranked)
    }
}

impl ByWorth {
    /// For `slots` slots, none seen to hold an expert.
    pub fn new(slots: usize) -> Self {
        Self {
            seen: vec![None; slots],
            unseen: (0..slots).collect(),
            layers: Vec::new(),
            next: BinaryHeap::new(),
        }
    }

    /// Slot `at` is given another expert to load.
    pub fn given(&mut self, at: usize) {
        if self.seen.len() <= at {
            self.seen.resize(at + 1, None);
        }
        self.leaves(at);
        self.unseen.insert(at);
    }

    /// There is no slot `at` any more.
    pub fn gone(&mut self, at: usize) {
        self.leaves(at);
        self.unseen.remove(&at);
    }

    /// Slot `at` doesn't hold what it was seen to, if anything.
    fn leaves(&mut self, at: usize) {
        if let Some(key) = self.seen.get_mut(at).and_then(Option::take) {
            // What is left stays in order.
            let order = &mut self.layers[usize::from(key.layer)];
            order.slots.retain(|ranked| ranked.at != at);
        }
    }

    /// The slots that will hold no expert: their loads failed or never began, or were given up, as `serves` says of an expert and place.
    pub fn lost<B: Backend>(
        &self,
        slots: &Slots<B>,
        serves: impl Fn(ExpertKey, usize) -> bool,
    ) -> impl Iterator<Item = usize> {
        let unseen = self.unseen.iter().copied();
        unseen.filter(move |&at| match slots[at].status() {
            SlotStatus::Free | SlotStatus::Failed(_) => true,
            SlotStatus::Loading(key) => !serves(key, at),
            SlotStatus::Resident(_) => false,
        })
    }

    /// Up to `count` slots `among` these that nothing uses and that hold no expert, by place.
    pub fn empty<B: Backend>(
        &mut self,
        slots: &Slots<B>,
        among: Range<usize>,
        count: usize,
    ) -> Vec<usize> {
        let mut free = Vec::new();
        if count == 0 {
            return free;
        }

        // Of those not seen to hold an expert: those that hold one now join their layer.
        let mut found = Vec::new();
        for &at in self.unseen.range(among) {
            let slot = &slots[at];
            match slot.status() {
                SlotStatus::Resident(key) => found.push((at, key)),
                SlotStatus::Free | SlotStatus::Loading(_) | SlotStatus::Failed(_) => {
                    if !Slot::is_busy(slot) {
                        free.push(at);
                        if free.len() == count {
                            break;
                        }
                    }
                }
            }
        }
        for (at, key) in found {
            self.holds(at, key);
        }
        free
    }

    /// Up to `count` slots `among` these that nothing uses, in the order in which a scan for each would give them, each taken before the
    /// next: those that hold no expert, by place, then those whose experts `rule` drops, by [worth](Keep::worth), then by place.
    pub fn free<B: Backend, K: Keep>(
        &mut self,
        slots: &Slots<B>,
        rule: &K,
        among: Range<usize>,
        count: usize,
    ) -> (Vec<usize>, Vec<usize>) {
        let (free, mut held) = (self.empty(slots, among.clone(), count), Vec::new());
        let more = count - free.len();
        if more == 0 {
            return (free, held);
        }

        // Layers whose worths may have changed, or that slots joined, are put in order again.
        for (layer, order) in (0..=u16::MAX).zip(&mut self.layers) {
            if order.slots.is_empty() {
                continue;
            }
            let changes = rule.changes(layer);
            if order.changes == Some(changes) {
                continue;
            }
            for ranked in &mut order.slots {
                ranked.worth = rule.worth(ranked.key);
            }
            order.slots.sort_by(Ranked::cmp);
            order.changes = Some(changes);
        }

        // The layers' orders merged, passing over others and slots in use.
        let layers = &self.layers;
        let next = |layer: usize, from: usize| {
            let rest = layers[layer].slots.iter().enumerate().skip(from);
            let mut idle =
                rest.filter(|(_, r)| among.contains(&r.at) && !Slot::is_busy(&slots[r.at]));
            idle.next().map(|(place, &ranked)| {
                Reverse(Next {
                    ranked,
                    layer,
                    place,
                })
            })
        };
        self.next.clear();
        self.next
            .extend((0..layers.len()).filter_map(|layer| next(layer, 0)));
        while held.len() < more {
            let Some(Reverse(Next {
                ranked,
                layer,
                place,
            })) = self.next.pop()
            else {
                break;
            };
            held.push(ranked.at);
            self.next.extend(next(layer, place + 1));
        }
        (free, held)
    }

    /// Slot `at` is seen to hold `key`.
    fn holds(&mut self, at: usize, key: ExpertKey) {
        self.unseen.remove(&at);
        self.seen[at] = Some(key);
        let layer = usize::from(key.layer);
        if self.layers.len() <= layer {
            self.layers.resize_with(layer + 1, Order::default);
        }
        let order = &mut self.layers[layer];
        order.slots.push(Ranked {
            worth: 0.0,
            at,
            key,
        });
        order.changes = None;
    }
}
