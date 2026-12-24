//! Values that mixture-of-experts plan stages pass to each other.
//!
//! The op families that use them live in `rheon_layers::moe`; these are in core because the plan's
//! [`Bound`](crate::ir::Bound) holds them.

use std::collections::BTreeMap;

use crate::{Error, Result};

/// A route and its picks or weights disagree.
#[derive(Debug, thiserror::Error)]
pub enum RouteError {
    /// The pick is outside this route.
    #[error("{pick:?} is not in the route")]
    UnknownPick {
        /// Pick.
        pick: PickId,
    },
    /// The pick occurs more than once.
    #[error("{pick:?} is repeated")]
    RepeatedPick {
        /// Pick.
        pick: PickId,
    },
    /// A pick is missing.
    #[error("not every pick of the route is covered")]
    Incomplete,
    /// A row needs one weight per ID.
    #[error("{ids} route ids, {weights} weights")]
    Row {
        /// Ids.
        ids: usize,
        /// Number of weights.
        weights: usize,
    },
    /// An explicit list needs one weight per pick.
    #[error("{weights} weights for {picks} picks")]
    Weights {
        /// Picks.
        picks: usize,
        /// Number of weights.
        weights: usize,
    },
}

/// The order in which a row's picks are added up. Part of an architecture's arithmetic contract: changing it
/// changes floating-point association.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum CombineOrder {
    /// Ascending expert id, ties by pick position.
    #[default]
    ExpertId,
    /// Pick order.
    Pick,
}

/// One row's picked experts, in pick order.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RouteRow {
    /// Expert ids.
    pub ids: Vec<u16>,
    /// Combine weight of each pick.
    pub weights: Vec<f32>,
}

/// Top-k routing for a step: one row per token, with the combine order its architecture requires.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Routing {
    /// Picks of each row.
    pub rows: Vec<RouteRow>,
    /// Order in which each row's picks are added; set by the architecture that produced the route.
    pub order: CombineOrder,
}

impl Routing {
    /// Pick positions of row `row` in [combine order](Self::order).
    pub fn combine_order(&self, row: usize) -> Vec<usize> {
        let ids = &self.rows[row].ids;
        let mut order: Vec<usize> = (0..ids.len()).collect();
        match self.order {
            CombineOrder::ExpertId => order.sort_by_key(|&i| (ids[i], i)),
            CombineOrder::Pick => {}
        }
        order
    }

    /// Where each pick of the route is in `picks`, by row, then position. Fails unless `picks` holds every pick
    /// of the route exactly once, and no others.
    pub fn locate(&self, picks: impl IntoIterator<Item = PickId>) -> Result<Vec<Vec<usize>>> {
        let mut found: Vec<Vec<Option<usize>>> =
            self.rows.iter().map(|r| vec![None; r.ids.len()]).collect();
        for (at, pick) in picks.into_iter().enumerate() {
            let place = found
                .get_mut(pick.row)
                .and_then(|row| row.get_mut(pick.position));
            match place {
                Some(place @ None) => *place = Some(at),
                Some(Some(_)) => return Err(Error::mismatch(RouteError::RepeatedPick { pick })),
                None => {
                    return Err(Error::mismatch(RouteError::UnknownPick { pick }));
                }
            }
        }
        found
            .into_iter()
            .map(|row| row.into_iter().collect())
            .collect::<Option<_>>()
            .ok_or_else(|| Error::mismatch(RouteError::Incomplete))
    }

    /// Checks that every row's ids and weights pair up.
    pub fn validate(&self) -> Result<()> {
        match self.rows.iter().find(|r| r.ids.len() != r.weights.len()) {
            None => Ok(()),
            Some(r) => Err(Error::mismatch(RouteError::Row {
                ids: r.ids.len(),
                weights: r.weights.len(),
            })),
        }
    }
}

/// Fails unless `weights`, of `picks` picks, are none, each pick's being 1, or one for each pick.
pub fn check_weights(picks: usize, weights: usize) -> Result<()> {
    if weights == 0 || weights == picks {
        Ok(())
    } else {
        Err(Error::mismatch(RouteError::Weights { picks, weights }))
    }
}

/// One pick of a route.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct PickId {
    /// Row of the route.
    pub row: usize,
    /// Position within that row's picks.
    pub position: usize,
}

/// A subset of a route's picks with their experts, e.g. those one rank owns, by row, then position.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Picks {
    /// Rows in the route they come from.
    pub rows: usize,
    /// Each pick and the expert it names.
    pub picks: Vec<(PickId, u16)>,
    /// Each pick's weight in the route, in the order of `picks`, for experts that apply it themselves.
    pub weights: Vec<f32>,
}

impl Picks {
    /// Every pick of `route`.
    pub fn all(route: &Routing) -> Self {
        Self::select(route, |_| true)
    }

    /// The picks of `route` whose expert ids satisfy `keep`, with their weights.
    pub fn select(route: &Routing, mut keep: impl FnMut(u16) -> bool) -> Self {
        let (picks, weights) = route
            .rows
            .iter()
            .enumerate()
            .flat_map(|(row, r)| {
                let ids = r.ids.iter().zip(&r.weights).enumerate();
                ids.map(move |(position, (&id, &weight))| ((PickId { row, position }, id), weight))
            })
            .filter(|&((_, id), _)| keep(id))
            .unzip();
        Self {
            rows: route.rows.len(),
            picks,
            weights,
        }
    }

    /// Fails unless there are no weights, each pick's being 1, or one for each pick.
    pub fn check_weights(&self) -> Result<()> {
        check_weights(self.picks.len(), self.weights.len())
    }

    /// The picks each expert serves and their weights, by ascending expert id; with no weights, 1 each.
    pub fn by_expert_weighted(&self) -> BTreeMap<u16, Vec<(PickId, f32)>> {
        let mut experts = BTreeMap::<_, Vec<_>>::new();
        for (at, &(pick, expert)) in self.picks.iter().enumerate() {
            let weight = self.weights.get(at).copied().unwrap_or(1.0);
            experts.entry(expert).or_default().push((pick, weight));
        }
        experts
    }
}

#[cfg(test)]
mod tests {
    use std::assert_matches;

    use super::*;

    fn route(order: CombineOrder) -> Routing {
        let row = |ids: &[u16]| RouteRow {
            ids: ids.to_vec(),
            weights: vec![0.25; ids.len()],
        };
        Routing {
            rows: vec![row(&[7, 2, 7, 1]), row(&[2, 9])],
            order,
        }
    }

    const fn pick(row: usize, position: usize) -> PickId {
        PickId { row, position }
    }

    #[test]
    fn expert_id_order_sorts_by_id_then_pick() {
        let route = route(CombineOrder::ExpertId);
        assert_eq!(route.combine_order(0), [3, 1, 0, 2]);
        assert_eq!(route.combine_order(1), [0, 1]);
    }

    #[test]
    fn pick_order_keeps_picks_as_routed() {
        assert_eq!(route(CombineOrder::Pick).combine_order(0), [0, 1, 2, 3]);
    }

    #[test]
    fn default_order_is_expert_id() {
        assert_eq!(Routing::default().order, CombineOrder::ExpertId);
    }

    #[test]
    fn an_expert_serves_picks_in_several_rows() {
        let picks = Picks::select(&route(CombineOrder::Pick), |id| id != 1);
        assert_eq!((picks.rows, picks.picks.len()), (2, 5));
        assert_eq!(
            (picks.by_expert_weighted().into_iter())
                .map(|(expert, served)| (
                    expert,
                    served.into_iter().map(|(pick, _)| pick).collect()
                ))
                .collect::<Vec<(u16, Vec<PickId>)>>(),
            [
                (2, vec![pick(0, 1), pick(1, 0)]),
                (7, vec![pick(0, 0), pick(0, 2)]),
                (9, vec![pick(1, 1)]),
            ]
        );
    }

    #[test]
    fn picks_are_located_by_row_and_position() {
        let route = Routing {
            rows: vec![
                RouteRow {
                    ids: vec![4, 1],
                    weights: vec![0.5; 2],
                },
                RouteRow::default(),
                RouteRow {
                    ids: vec![4],
                    weights: vec![1.0],
                },
            ],
            ..Routing::default()
        };
        let (a, b, c) = (pick(0, 0), pick(0, 1), pick(2, 0));
        assert_eq!(
            route.locate([c, b, a]).unwrap(),
            [vec![2, 1], vec![], vec![0]]
        );
        for picks in [
            &[a, b][..],
            &[a, b, b],
            &[a, b, c, c],
            &[a, b, pick(1, 0)],
            &[a, b, c, pick(3, 0)],
        ] {
            assert_matches!(
                route.locate(picks.iter().copied()),
                Err(Error::Mismatch(_)),
                "{picks:?}"
            );
        }
    }

    #[test]
    fn any_row_with_unpaired_weights_is_invalid() {
        let mut route = route(CombineOrder::Pick);
        route.validate().unwrap();
        route.rows[1].weights.pop();
        assert_matches!(route.validate(), Err(Error::Mismatch(_)));
    }
}
