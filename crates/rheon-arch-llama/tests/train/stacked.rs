//! Stacked `A`s in training: a model whose terms on one input run together, and keep `x · Aᵀ` for their backward, trains as the
//! one whose terms run one by one, bitwise; and only what a backward reads is kept.

use rheon_backend_cpu::low_rank_counts;
use rheon_layers::base::Stacked;

use super::*;

type Stacking = Decoder<LlamaModel<Dense>, Backend, NoExperts, Stacked<LowRank>>;

/// The model with the fixture's terms, stacked.
fn stacked_model() -> (Stacking, Config) {
    adapted_as::<Stacked<LowRank>>(|_, a, b| (a, b))
}

/// `n` updates of the fixture's, and their losses' bits.
fn losses<A: Trains<Backend>>(
    trainer: &mut Trainer<Backend, A, Queue, CrossEntropy, Adam>,
    n: usize,
) -> Vec<u32> {
    (0..n)
        .map(|_| trainer.update(&update()).unwrap().unwrap().to_bits())
        .collect()
}

#[test]
fn stacked_terms_train_as_the_terms_one_by_one_whether_they_keep_x_a_or_not() {
    let all = products();
    let (_dir, _path, run) = new_run();
    let mut one = trainer(fixture_model(), &all, adam());
    let want = (
        losses(&mut one, 2),
        snapshot(one.model()),
        moments(&one, &run),
    );
    for keeping in [true, false] {
        let mut stacked = trainer(stacked_model(), &all, adam()).keeping(keeping);
        let before = low_rank_counts();
        let got = (
            losses(&mut stacked, 2),
            snapshot(stacked.model()),
            moments(&stacked, &run),
        );
        let made = low_rank_counts();
        assert!(got == want, "keeping {keeping}");
        // Per sequence, each layer's queries, keys and values, and its gate and up: 15; two sequences an update, two updates.
        let kept = if keeping { 60 } else { 0 };
        assert_eq!(stacked.captured(), [kept, kept], "keeping {keeping}");
        // The forward's groups of `A`s: two a layer, three layers, two sequences, two updates.
        assert_eq!(made.down[0] - before.down[0], 24, "keeping {keeping}");
        assert_eq!(made.down[1] - before.down[1], 60, "keeping {keeping}");
        // Every other product's `x · Aᵀ`, a layer's output and down and the head's, is made whole in the forward, the head's again
        // in its remake, and each again in its backward: eight and seven a sequence, four sequences. Kept, no grouped one is made
        // again; else each of the fifteen is, in its remake and in its backward.
        let again = if keeping { 0 } else { 60 };
        assert_eq!(made.whole - before.whole, 32 + again, "keeping {keeping}");
        assert_eq!(
            made.back_made - before.back_made,
            28 + again,
            "keeping {keeping}"
        );
        // A forward's each, and a remake's from each kept `h`.
        let up = if keeping { 120 } else { 60 };
        assert_eq!(made.up - before.up, up, "keeping {keeping}");
    }
}

#[test]
fn a_frozen_prefix_keeps_nothing_and_a_layer_training_its_queries_alone_keeps_only_theirs() {
    // The last layer's queries alone: the layers below have no backward, and the layer's keys and values don't train.
    let queries = ["parts.4.keys.queries".to_owned()];
    let mut stacked = trainer(stacked_model(), &queries, adam());
    let mut one = trainer(fixture_model(), &queries, adam());
    assert_eq!(losses(&mut stacked, 1), losses(&mut one, 1));
    assert_eq!(snapshot(stacked.model()), snapshot(one.model()));
    // One `h` a sequence, two sequences.
    assert_eq!(stacked.captured(), [2, 2]);
}
