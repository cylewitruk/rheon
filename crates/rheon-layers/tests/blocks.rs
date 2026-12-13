//! The best blocks a row reads, given their scores, as both indexes pick them.

use std::cell::Cell;

use rheon_core::rank;
use rheon_layers::attn::{BlockOrder, best_blocks};

/// The blocks picked of `scores`, and how many times a score was asked.
fn picked(scores: &[f32], keep: usize, order: BlockOrder) -> (Vec<usize>, usize) {
    let asked = Cell::new(0);
    let score = |block: usize| {
        asked.set(asked.get() + 1);
        scores[block]
    };
    let (mut scratch, mut out) = (Vec::new(), Vec::new());
    best_blocks(scores.len(), keep, order, score, &mut scratch, &mut out);
    (out, asked.get())
}

#[test]
fn every_block_kept_is_read_by_score_or_by_place() {
    // Blocks of 4 within a budget of 8, at place 8: both complete blocks are kept, the later scoring higher.
    let scores = [1.0, 2.0];
    assert_eq!(picked(&scores, 2, BlockOrder::ByScore), (vec![1, 0], 2));
    assert_eq!(picked(&scores, 2, BlockOrder::ByPlace), (vec![0, 1], 0));
    // More kept than there are.
    assert_eq!(picked(&scores, 5, BlockOrder::ByScore), (vec![1, 0], 2));
    // One block, in either order.
    assert_eq!(picked(&[f32::NAN], 3, BlockOrder::ByScore), (vec![0], 0));
    assert_eq!(picked(&[f32::NAN], 1, BlockOrder::ByPlace), (vec![0], 0));
}

#[test]
fn none_kept_asks_no_score() {
    for order in [BlockOrder::ByScore, BlockOrder::ByPlace] {
        assert_eq!(picked(&[3.0, 1.0], 0, order), (vec![], 0));
        assert_eq!(picked(&[], 2, order), (vec![], 0));
    }
}

#[test]
fn ties_go_to_the_earlier_block_and_nan_is_worst() {
    assert_eq!(picked(&[1.0, 1.0, 1.0], 2, BlockOrder::ByScore).0, [0, 1]);
    assert_eq!(picked(&[-0.0, 0.0], 1, BlockOrder::ByScore).0, [0]);
    assert_eq!(picked(&[0.0, -0.0], 1, BlockOrder::ByScore).0, [0]);
    assert_eq!(
        picked(&[f32::NAN, 0.5, -1.0], 2, BlockOrder::ByScore).0,
        [1, 2]
    );
    assert_eq!(
        picked(&[f32::NAN, 0.5, -1.0], 2, BlockOrder::ByPlace).0,
        [1, 2]
    );
    assert_eq!(picked(&[f32::NAN, f32::NAN], 1, BlockOrder::ByScore).0, [0]);
}

#[test]
fn the_best_kept_are_the_first_of_all_sorted() {
    // A fixed spread of scores, ties and NaN among them.
    let scores: Vec<f32> = (0..40_u16)
        .map(|i| match i % 7 {
            0 => f32::NAN,
            3 => 0.0,
            _ => f32::from(i * 37 % 23) - 11.0,
        })
        .collect();
    let mut sorted: Vec<(f32, usize)> = scores.iter().copied().zip(0..).collect();
    sorted.sort_by(rank);
    for keep in 0..=scores.len() {
        let want: Vec<usize> = sorted[..keep].iter().map(|&(_, block)| block).collect();
        assert_eq!(picked(&scores, keep, BlockOrder::ByScore).0, want, "{keep}");
        let mut by_place = want.clone();
        by_place.sort_unstable();
        assert_eq!(
            picked(&scores, keep, BlockOrder::ByPlace).0,
            by_place,
            "{keep}"
        );
    }
}
