//! What the tests of experts share: a feed-forward layer's settings, keys and arithmetic, and routes as a router writes them.

#![allow(dead_code, reason = "each test uses some of it")]

use rheon_backend_metal::{Backend, Buffer};
use rheon_core::{
    Backend as _, CombineOrder, DType, ExpertKey, RecordArithmetic, RouteRow, Routing,
    WeightArithmetic,
};
use rheon_layers::ffn::{SwigluArithmetic, SwigluParams};
use rheon_testing::values::rows_view as view;

/// Both orders a combine sums picks in.
pub const ORDERS: [CombineOrder; 2] = [CombineOrder::ExpertId, CombineOrder::Pick];

/// A feed-forward layer of `hidden` and `intermediate` widths, not stacked.
pub fn params(
    dtype: DType,
    hidden: usize,
    intermediate: usize,
    clamp: Option<f32>,
) -> SwigluParams {
    SwigluParams {
        dtype,
        hidden,
        intermediate,
        clamp,
        stacked: false,
        arithmetic: SwigluArithmetic::DEFAULT,
    }
}

/// Expert `expert` of layer 0.
pub const fn key(expert: u16) -> ExpertKey {
    ExpertKey { layer: 0, expert }
}

/// Every matrix of an expert calculated as `arithmetic` says.
pub fn choices(arithmetic: WeightArithmetic) -> RecordArithmetic {
    RecordArithmetic::from([arithmetic; 3])
}

/// A route as a router writes it.
pub fn written(backend: &Backend, route: &Routing) -> Buffer {
    let rows = route.rows.iter().flat_map(|row| {
        let ids = row.ids.iter().flat_map(|&id| u32::from(id).to_le_bytes());
        ids.chain(row.weights.iter().flat_map(|w| w.to_le_bytes()))
    });
    let rows: Vec<u8> = rows.collect();
    backend
        .upload(&view(DType::U32, route.rows.len(), &rows))
        .unwrap()
}

/// A route of one pick per row, of experts `ids`.
pub fn one_each(ids: &[u32]) -> Routing {
    Routing {
        rows: ids
            .iter()
            .map(|&id| RouteRow {
                ids: vec![u16::try_from(id).unwrap()],
                weights: vec![1.0],
            })
            .collect(),
        ..Routing::default()
    }
}

/// Rows of three picks of four experts: some rows have an expert twice, and all have each.
pub fn three_each(rows: usize, order: CombineOrder) -> Routing {
    let row = |at: usize| {
        let ids = [at * 7 + 3, at * 5 + 1, at / 3].map(|id| u16::try_from(id % 4).unwrap());
        let weights = [3, 5, 7].map(|by| f32::from(u16::try_from((at * by + 1) % 11).unwrap()));
        RouteRow {
            ids: ids.into(),
            weights: weights.map(|w| (w - 4.0) / 3.0).into(),
        }
    };
    Routing {
        rows: (0..rows).map(row).collect(),
        order,
    }
}
