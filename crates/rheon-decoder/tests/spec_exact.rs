//! Models composed in code are exact on the CPU where each piece they chose claims it, dense or of routed experts, whichever way the
//! experts run. The bytes that show it are the cut tests of the pieces and of the models built of them; these hold the claims.

use rheon_backend_cpu::Backend;
use rheon_core::{Dense, capability::ExactOn};
use rheon_decoder::{
    ConcatJoin, Copied, Gated, NGrams, NoDraft, NoFeed, NoTokens, Scaled, StreamJoin, Table,
    spec::{Built, Composed, RoutedExperts},
};
use rheon_experts::Resident;
use rheon_layers::{
    attn,
    moe::{
        Best, ByParts, Early, Fused, Listed, OfScores, OnHost, Own, Packed, Parted, Softmax, Swiglu,
    },
    residual::{GatedStreams, HyperConnections, Plain},
};
use rheon_mixers::{Attention, Either, GatedDelta, GatedGrouped, Indexed, PartialRotary, RmsHeads};

fn exact<A: ExactOn<Backend>>() {}

/// A dense model of choices `C`.
type DenseOf<C> = Built<C, Backend, Dense, ()>;

/// Attention over the rows an index picks, of gated keys, its heads normed and turned in part.
type Indexing = Attention<GatedGrouped, Indexed, attn::Softmax, RmsHeads, PartialRotary>;

/// Attention and a gated feed beside routed experts, routed by `R` and run as `W` and `E` say.
type Routed<R, W, E = Own> =
    Composed<Attention, Gated, Plain, Table, NoTokens, NoDraft, RoutedExperts<Swiglu, R, W, E>>;

/// A model of them, its experts all held.
type RoutedOf<R, W, E = Own> = Built<Routed<R, W, E>, Backend, Dense, Resident<Backend>>;

#[test]
fn a_dense_spec_model_of_exact_pieces_is_exact() {
    // Attention and a gated feed, as Llama's; attention alone.
    exact::<DenseOf<Composed<Attention>>>();
    exact::<DenseOf<Composed<Attention, NoFeed>>>();

    // Two kinds of mixers, one indexed, a scaled feed, gated streams, n-grams and a join of streams, as Qwen4's pieces.
    exact::<
        DenseOf<
            Composed<
                Either<GatedDelta, Indexing>,
                Scaled<Gated>,
                GatedStreams,
                Table<Copied>,
                NGrams,
                StreamJoin,
            >,
        >,
    >();

    // Hyper-connections and a join side by side, as GLM-5's.
    exact::<
        DenseOf<Composed<Attention, Gated, HyperConnections, Table<Copied>, NoTokens, ConcatJoin>>,
    >();
}

#[test]
fn a_routed_spec_model_of_exact_pieces_is_exact_however_its_experts_run() {
    // Parted routes land on the host.
    exact::<RoutedOf<Parted<Softmax, Best, OfScores>, OnHost>>();

    // Packed routes, landed on the host or listed on the device.
    exact::<RoutedOf<Packed<Softmax, Best, OfScores>, OnHost>>();
    exact::<RoutedOf<Packed<Softmax, Best, OfScores>, Listed>>();

    // Experts run by parts.
    exact::<RoutedOf<Parted<Softmax, Best, OfScores>, OnHost, ByParts>>();

    // The fused route, its routes landed on the host, listed on the device, or started early.
    exact::<RoutedOf<Fused, OnHost>>();
    exact::<RoutedOf<Fused, Listed>>();
    exact::<RoutedOf<Fused, Early>>();
}
