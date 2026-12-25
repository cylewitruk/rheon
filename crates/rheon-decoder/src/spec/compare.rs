//! What ranks compare of a spec: each chosen piece written as a tree by a name of its own and its settings, recursively, arithmetic
//! included and names of tensors left out ([`Compared`]); a spec of such pieces written whole ([`ComparedChoices`]); and the first place
//! where two ranks' trees differ ([`agree`]).

use std::fmt;

use rheon_core::{Error, Result};
use rheon_layers::{
    attn::{Frequencies, PooledIndex, Softmax as Combine, sources::All},
    embed::NGramHash,
    moe::{
        Best, Fused, OfScores, Packed, Parted, Raw, RoundedSoftmax, Sigmoid, Softmax, SqrtSoftplus,
        Swiglu, Table as ByTable,
    },
    residual::{GatedStreams, HyperConnections, Plain},
};
use rheon_mixers::{
    Attention, Either, GatedDelta, GatedGrouped, Grouped, Indexed, NoNorms, NoRotation, Or,
    PartialRotary, RmsHeads, Rotary,
};
use serde_json::json;
pub use serde_json::{Map, Value};

use super::{
    Choices, Declaration, Desc, Describe, ExpertsChoice, ExpertsSpec, GatedSpec, GroupedSpec,
    Resolved, RouteSpec, TokenTable,
};
use crate::{
    Apart, ConcatJoin, Gated, Layout, NGrams, NoDraft, NoExperts, NoFeed, NoTokens, Scaled,
    StreamJoin, Table, Work,
};

/// What piece it is and what it computes, written for another rank to compare. Asked only of a model run over ranks.
#[diagnostic::on_unimplemented(
    message = "`{Self}` can't be compared with another rank's",
    label = "this doesn't implement `Compared`",
    note = "a model composed in code runs over ranks when every chosen piece implements `rheon_decoder::spec::Compared`; building and running it alone don't ask for it"
)]
pub trait Compared: Describe {
    /// Its name, which it keeps whatever its Rust type is called.
    const PIECE: &'static str;

    /// Its settings and those of its pieces, recursively ([`tree`]), with every arithmetic choice, numbers with fractions written
    /// [`exact`]ly; never the names of its tensors. Nothing for a piece without settings.
    fn compared(desc: &Self::Description) -> Value;

    /// It, whole: its name, and apart from it its settings. One that only says how or where another runs is written as that other.
    fn tree(desc: &Self::Description) -> Value {
        json!({ "piece": Self::PIECE, "settings": Self::compared(desc) })
    }
}

/// What a piece without a description is named by where it is compared: a route's scores.
#[diagnostic::on_unimplemented(
    message = "`{Self}` has no name to be compared by",
    label = "this doesn't implement `ComparedKind`"
)]
pub trait ComparedKind: 'static {
    /// Its name, which it keeps whatever its Rust type is called.
    const PIECE: &'static str;
}

/// Piece `P` described by `desc`, as ranks compare it ([`Compared::tree`]).
pub fn tree<P: Compared>(desc: &Desc<P>) -> Value {
    P::tree(desc)
}

/// `value`, a number with a fraction, written so that it reads back as itself and isn't rounded on its way to another rank: the
/// shortest decimal that is it, `-0.0`, `inf` and `NaN` among them, as text.
pub fn exact(value: impl fmt::Debug) -> Value {
    Value::String(format!("{value:?}"))
}

/// A model's choices, each of which is [`Compared`]: what a spec of them is written as for ranks to compare.
///
/// A choice that isn't compared can't run over ranks:
///
/// ```compile_fail,E0277
/// use rheon_decoder::spec::{ComparedChoices, Composed, Describe};
///
/// struct Mine;
///
/// impl Describe for Mine {
///     type Description = ();
/// }
///
/// fn over_ranks<C: ComparedChoices>() {}
///
/// over_ranks::<Composed<Mine>>();
/// ```
#[diagnostic::on_unimplemented(
    message = "a model of choices `{Self}` can't be compared with another rank's",
    label = "this doesn't implement `ComparedChoices`",
    note = "every chosen piece, the experts' route among them, implements `rheon_decoder::spec::Compared`"
)]
pub trait ComparedChoices: Choices + Sized {
    /// `resolved` written whole: its width, its rows' type if known, how parts join the streams, its ends, stops and routes, each
    /// declaration's piece (experts with their key) and each part it runs, and its layer that guesses' join, declarations and parts.
    /// Its tensors' names aren't, nor whether the host gathers a table's rows.
    fn compared(resolved: &Resolved<Self>) -> Value;
}

impl<C> ComparedChoices for C
where
    C: Choices<
            TokenMixer: Compared,
            Feed: Compared,
            Tokens: Compared,
            Shortcut: Compared,
            Ends: Compared,
            Join: Compared,
            Experts: Compared + ExpertsChoice<Route: Compared, Expert: Compared>,
        >,
{
    fn compared(resolved: &Resolved<Self>) -> Value {
        let routes = resolved.routes().ok().map(|routes| {
            let route = tree::<<C::Experts as ExpertsChoice>::Route>(&routes.route);
            json!({ "experts": routes.experts, "top": routes.top, "route": route })
        });
        let draft = resolved.draft().map(|draft| {
            json!({
                "join": tree::<C::Join>(draft.join()),
                "declarations": declarations::<C>(draft.declarations()),
                "runs": runs(&draft.layout().parts, draft.declared()),
                "waiting": draft.layout().waiting,
            })
        });
        json!({
            "hidden": resolved.hidden(),
            "rows": resolved.rows().map(|rows| named(&rows)),
            "joins": tree::<C::Shortcut>(resolved.shortcut()),
            "ends": tree::<C::Ends>(resolved.ends()),
            "stops": resolved.stops(),
            "routes": routes,
            "declarations": declarations::<C>(resolved.declarations()),
            "runs": runs(resolved.layout(), resolved.declared()),
            "draft": draft,
        })
    }
}

/// Each of `declared`'s pieces, as compared: experts with their key; those declared for their records alone by their expert alone, as
/// no part runs their router.
fn declarations<C>(declared: &[Declaration<C>]) -> Vec<Value>
where
    C: Choices<
            TokenMixer: Compared,
            Feed: Compared,
            Tokens: Compared,
            Experts: Compared + ExpertsChoice<Expert: Compared>,
        >,
{
    (declared.iter())
        .map(|declaration| match declaration {
            Declaration::TokenMixer(declared) => {
                json!({ "token_mixer": tree::<C::TokenMixer>(&declared.piece) })
            }
            Declaration::Feed(declared) => json!({ "feed": tree::<C::Feed>(&declared.piece) }),
            Declaration::Experts(declared) => {
                let beside = (declared.beside.as_ref()).map(|beside| tree::<C::Feed>(&beside.feed));
                json!({
                    "experts": tree::<C::Experts>(&declared.piece),
                    "key": declared.key,
                    "beside": beside,
                })
            }
            Declaration::Tokens(declared) => {
                json!({ "tokens": tree::<C::Tokens>(&declared.piece) })
            }
            Declaration::Records(declared) => {
                let expert = C::Experts::expert(&declared.piece);
                json!({
                    "records": tree::<<C::Experts as ExpertsChoice>::Expert>(expert),
                    "key": declared.key,
                })
            }
        })
        .collect()
}

/// Each part of `layout`, as compared: the declaration it runs, of `declared`, and the states and values it uses.
fn runs(layout: &Layout, declared: &[u32]) -> Vec<Value> {
    (layout.iter().zip(declared))
        .map(|(work, declaration)| match work {
            Work::TokenMixer(uses) => {
                let states = uses
                    .states
                    .iter()
                    .map(|used| json!([used.state, named(&used.effect)]));
                json!({
                    "declaration": declaration,
                    "states": states.collect::<Vec<_>>(),
                    "reads": uses.reads,
                    "writes": uses.writes,
                })
            }
            Work::Feed(()) => json!({ "declaration": declaration }),
            Work::Experts(key, beside) => {
                json!({ "declaration": declaration, "key": key, "beside": beside.is_some() })
            }
            Work::Tokens(used) => {
                json!({ "declaration": declaration, "state": [used.state, named(&used.effect)] })
            }
        })
        .collect()
}

/// Fails, naming the first place where `there`, another rank's spec as [`ComparedChoices`] writes it, differs from `here`, this rank's:
/// its rows' type, or else the path to the setting and its value on each, or that one lacks it.
pub fn agree(here: &Value, there: &Value) -> Result<()> {
    let Some((path, values)) = first_difference(Some(here), Some(there), String::new()) else {
        return Ok(());
    };
    let [here, there] = values.map(Option::<&Value>::cloned);
    Err(Error::request(Difference { path, here, there }))
}

/// First difference between the descriptions of two ranks. A missing value differs from JSON null.
#[derive(Debug, thiserror::Error)]
#[error("{}: {} here, {} there", self.description(), .here.as_ref().map_or_else(|| "nothing".into(), Value::to_string), .there.as_ref().map_or_else(|| "nothing".into(), Value::to_string))]
pub struct Difference {
    /// Path in the compared description.
    pub path: String,
    /// Local setting, if present.
    pub here: Option<Value>,
    /// Peer setting, if present.
    pub there: Option<Value>,
}

impl Difference {
    /// Name the differing field in the peer diagnostic.
    fn description(&self) -> String {
        if self.path == "rows" {
            "the ranks' rows differ".into()
        } else {
            format!("the ranks' specs differ at `{}`", self.path)
        }
    }
}

/// Where `here` and `there` first differ, under `path`, and what each is there, if it has anything: an object's keys in order, then
/// those `there` alone has; a list's places in order, then those only the longer has.
fn first_difference<'v>(
    here: Option<&'v Value>,
    there: Option<&'v Value>,
    path: String,
) -> Option<(String, [Option<&'v Value>; 2])> {
    match (here, there) {
        (Some(Value::Object(ours)), Some(Value::Object(theirs))) => {
            let keys = ours
                .keys()
                .chain(theirs.keys().filter(|key| !ours.contains_key(*key)));
            keys.into_iter()
                .find_map(|key| first_difference(ours.get(key), theirs.get(key), under(&path, key)))
        }
        (Some(Value::Array(ours)), Some(Value::Array(theirs))) => (0..ours.len().max(theirs.len()))
            .find_map(|at| first_difference(ours.get(at), theirs.get(at), under(&path, at))),
        _ => (here != there).then_some((path, [here, there])),
    }
}

/// `key` under `path`, or alone at the root.
fn under(path: &str, key: impl fmt::Display) -> String {
    if path.is_empty() {
        key.to_string()
    } else {
        format!("{path}.{key}")
    }
}

/// A choice of a kind's, as compared: its name.
pub fn named(value: &impl fmt::Debug) -> Value {
    Value::String(format!("{value:?}"))
}

// ---- the pieces there are ----

macro_rules! compared_as {
    ($piece:literal: $($ty:ty),+) => {
        $(
            impl Compared for $ty {
                const PIECE: &'static str = $piece;

                fn compared(desc: &Self::Description) -> Value {
                    match *desc {}
                }
            }
        )+
    };
}

compared_as!("none": NoFeed, NoTokens, NoDraft, NoExperts);

/// Without settings.
macro_rules! compared_alone {
    ($($ty:ty => $piece:literal),+ $(,)?) => {
        $(
            impl Compared for $ty {
                const PIECE: &'static str = $piece;

                fn compared((): &()) -> Value {
                    Value::Null
                }
            }
        )+
    };
}

compared_alone!(All => "all", Combine => "softmax", NoNorms => "no_norms", NoRotation => "no_rotation");

/// Named alone.
macro_rules! kinds {
    ($($ty:ty => $piece:literal),+ $(,)?) => {
        $(
            impl ComparedKind for $ty {
                const PIECE: &'static str = $piece;
            }
        )+
    };
}

kinds!(
    Raw => "raw",
    Sigmoid => "sigmoid",
    SqrtSoftplus => "sqrt_softplus",
    Softmax => "softmax",
    RoundedSoftmax => "rounded_softmax",
);

compared_alone!(Best => "best");

/// Its length, as a token map's: not its entries, of which there may be millions.
impl Compared for ByTable {
    const PIECE: &'static str = "table";

    fn compared(desc: &TokenTable) -> Value {
        json!({ "entries": desc.entries().len() })
    }
}

/// The piece that it is, whichever arm that is of.
impl<A: Compared, C: Compared> Compared for Either<A, C> {
    const PIECE: &'static str = "either";

    fn compared(desc: &Or<Desc<A>, Desc<C>>) -> Value {
        match desc {
            Or::First(first) => A::compared(first),
            Or::Second(second) => C::compared(second),
        }
    }

    fn tree(desc: &Or<Desc<A>, Desc<C>>) -> Value {
        match desc {
            Or::First(first) => tree::<A>(first),
            Or::Second(second) => tree::<C>(second),
        }
    }
}

impl<K, A, C, N, R> Compared for Attention<K, A, C, N, R>
where
    K: Compared,
    A: Compared,
    C: Compared,
    N: Compared,
    R: Compared,
{
    const PIECE: &'static str = "attention";

    fn compared(desc: &Self::Description) -> Value {
        let heads = &desc.heads;
        json!({
            "heads": {
                "heads": heads.heads,
                "key_heads": heads.key_heads,
                "key": heads.key,
                "value": heads.value,
                "scale": exact(heads.scale),
            },
            "shift": desc.shift,
            "keys": tree::<K>(&desc.keys),
            "reading": tree::<A>(&desc.reading),
            "combine": tree::<C>(&desc.combine),
            "norms": tree::<N>(&desc.norms),
            "rotation": tree::<R>(&desc.rotation),
        })
    }
}

/// Whether its products have biases, and whether it makes keys of its own.
fn grouped(desc: &GroupedSpec) -> Value {
    json!({ "biased": desc.biased, "keyed": desc.keyed })
}

impl Compared for Grouped {
    const PIECE: &'static str = "grouped";

    fn compared(desc: &GroupedSpec) -> Value {
        grouped(desc)
    }
}

impl Compared for GatedGrouped {
    const PIECE: &'static str = "gated_grouped";

    fn compared(desc: &Self::Description) -> Value {
        grouped(&desc.grouped)
    }
}

/// A rotation's frequencies, as compared.
pub fn frequencies(desc: &Frequencies) -> Value {
    json!({ "dim": desc.dim, "theta": exact(desc.theta), "scaling": named(&desc.scaling) })
}

impl Compared for Rotary {
    const PIECE: &'static str = "rotary";

    fn compared(desc: &Frequencies) -> Value {
        frequencies(desc)
    }
}

impl Compared for PartialRotary {
    const PIECE: &'static str = "partial_rotary";

    fn compared(desc: &Frequencies) -> Value {
        frequencies(desc)
    }
}

impl Compared for RmsHeads {
    const PIECE: &'static str = "rms_heads";

    fn compared(desc: &Self::Description) -> Value {
        json!({ "eps": exact(desc.eps), "norm": named(&desc.norm) })
    }
}

/// A pooled index, as compared: each of its sizes, and whether a row reads its unfinished block.
pub fn pooled_index(index: &PooledIndex) -> Value {
    json!({
        "heads": index.heads,
        "dim": index.dim,
        "topk": index.topk,
        "block": index.block,
        "tail": index.tail,
    })
}

/// Its index, the frequencies it turns by, and its norms.
impl Compared for Indexed {
    const PIECE: &'static str = "indexed";

    fn compared(desc: &Self::Description) -> Value {
        json!({
            "index": pooled_index(&desc.index),
            "frequencies": frequencies(&desc.frequencies),
            "eps": exact(desc.eps),
            "norm": named(&desc.norm),
        })
    }
}

impl Compared for GatedDelta {
    const PIECE: &'static str = "gated_delta";

    fn compared(desc: &Self::Description) -> Value {
        json!({
            "key_heads": desc.key_heads,
            "value_heads": desc.value_heads,
            "key_dim": desc.key_dim,
            "value_dim": desc.value_dim,
            "taps": desc.taps,
            "norm_eps": exact(desc.norm_eps),
            "gate": named(&desc.gate),
            "arithmetic": named(&desc.arithmetic),
        })
    }
}

/// A gated feed's or a SwiGLU expert's sizes, arithmetic and weights.
fn gated(desc: &GatedSpec) -> Value {
    json!({
        "intermediate": desc.intermediate,
        "clamp": desc.clamp.map(exact),
        "gate_up": named(&desc.gate_up),
        "arithmetic": named(&desc.arithmetic),
        "biased": desc.biased,
        "weights": named(&desc.weights),
    })
}

impl Compared for Gated {
    const PIECE: &'static str = "gated";

    fn compared(desc: &GatedSpec) -> Value {
        gated(desc)
    }
}

impl Compared for Swiglu {
    const PIECE: &'static str = "swiglu";

    fn compared(desc: &GatedSpec) -> Value {
        gated(desc)
    }
}

impl<F: Compared> Compared for Scaled<F> {
    const PIECE: &'static str = "scaled";

    fn compared(desc: &Self::Description) -> Value {
        json!({ "feed": tree::<F>(&desc.feed) })
    }
}

impl Compared for Plain {
    const PIECE: &'static str = "plain";

    fn compared(desc: &Self::Description) -> Value {
        json!({ "eps": exact(desc.eps), "rounding": named(&desc.rounding) })
    }
}

impl Compared for GatedStreams {
    const PIECE: &'static str = "gated_streams";

    fn compared(desc: &Self::Description) -> Value {
        json!({
            "streams": desc.streams,
            "rank": desc.rank,
            "eps": exact(desc.eps),
            "norm": named(&desc.norm),
        })
    }
}

/// Its streams, balancing, epsilons and each choice of its arithmetic.
impl Compared for HyperConnections {
    const PIECE: &'static str = "hyper_connections";

    fn compared(desc: &Self::Description) -> Value {
        let a = &desc.arithmetic;
        json!({
            "streams": desc.streams,
            "rounds": desc.rounds,
            "norm_eps": exact(desc.norm_eps),
            "mix_eps": exact(desc.mix_eps),
            "arithmetic": {
                "pre": named(&a.pre),
                "mixes": named(&a.mixes),
                "norm": named(&a.norm),
                "write_back": named(&a.write_back),
                "merge": named(&a.merge),
            },
        })
    }
}

/// Its streams and norms: its residual is the trunk's, compared with it.
impl Compared for StreamJoin {
    const PIECE: &'static str = "stream_join";

    fn compared(desc: &Self::Description) -> Value {
        json!({ "streams": desc.streams, "eps": exact(desc.eps), "norm": named(&desc.norm) })
    }
}

/// Its norms, its residual, which is its own, and its product's weights.
impl Compared for ConcatJoin {
    const PIECE: &'static str = "concat_join";

    fn compared(desc: &Self::Description) -> Value {
        json!({
            "eps": exact(desc.eps),
            "residual": tree::<Plain>(&desc.residual),
            "weights": named(&desc.weights),
        })
    }
}

/// Its hash, its tables' sizes, its convolution, streams and norms: not where its tables' rows are.
impl<R: 'static> Compared for NGrams<R> {
    const PIECE: &'static str = "ngrams";

    fn compared(desc: &Self::Description) -> Value {
        json!({
            "hash": ngram_hash(&desc.hash),
            "rows": desc.rows,
            "width": desc.width,
            "taps": desc.taps,
            "dilation": desc.dilation,
            "streams": desc.streams,
            "eps": exact(desc.eps),
            "norm": named(&desc.norm),
        })
    }
}

/// A hash of n-grams, as compared: every setting of it.
pub fn ngram_hash(hash: &NGramHash) -> Value {
    json!({
        "n": hash.n,
        "tables": hash.tables,
        "multipliers": hash.multipliers,
        "sizes": hash.sizes,
        "offsets": hash.offsets,
        "fill": hash.fill,
        "stop": hash.stop,
    })
}

/// Its sizes alone: how it picks rows and takes their statistics doesn't change its scores.
impl<P: 'static, S: 'static> Compared for Table<P, S> {
    const PIECE: &'static str = "table";

    fn compared(desc: &Self::Description) -> Value {
        json!({
            "vocab": desc.vocab,
            "logits": desc.logits.map(|logits| named(&logits)),
            "tied": desc.tied,
        })
    }
}

/// As the piece that both halves are, where they are described alike: which half runs where is each rank's own.
impl<E: Compared, H: Compared> Compared for Apart<E, H> {
    const PIECE: &'static str = "apart";

    fn compared(desc: &Self::Description) -> Value {
        json!({ "embedding": tree::<E>(&desc.embedding), "head": tree::<H>(&desc.head) })
    }

    fn tree(desc: &Self::Description) -> Value {
        let (embedding, head) = (tree::<E>(&desc.embedding), tree::<H>(&desc.head));
        if embedding == head {
            embedding
        } else {
            json!({ "piece": Self::PIECE, "settings": Self::compared(desc) })
        }
    }
}

/// Each expert's piece, how the router is read, and whether it picks by a bias; not how they run nor whether a checkpoint may lack
/// them, which change nothing they compute.
impl<K: Compared, R: Describe, W: 'static, E: 'static> Compared
    for super::RoutedExperts<K, R, W, E>
{
    const PIECE: &'static str = "routed";

    fn compared(desc: &ExpertsSpec<Desc<K>>) -> Value {
        json!({
            "expert": tree::<K>(&desc.expert),
            "router": {
                "rounded": desc.router.rounded,
                "pick": desc.router.pick.is_some(),
            },
        })
    }
}

/// A route of scores `S` and picks `P`, weighed by `W`.
fn route<S: ComparedKind, P: Compared, W: Compared>(desc: &RouteSpec<Desc<W>, Desc<P>>) -> Value {
    json!({
        "score": S::PIECE,
        "pick": tree::<P>(&desc.pick),
        "weigh": tree::<W>(&desc.weigh),
        "rounded": desc.rounded,
        "order": named(&desc.order),
    })
}

impl<S: ComparedKind, P: Compared, W: Compared> Compared for Parted<S, P, W> {
    const PIECE: &'static str = "parted";

    fn compared(desc: &Self::Description) -> Value {
        route::<S, P, W>(desc)
    }
}

impl<S: ComparedKind, P: Compared, W: Compared> Compared for Packed<S, P, W> {
    const PIECE: &'static str = "packed";

    fn compared(desc: &Self::Description) -> Value {
        route::<S, P, W>(desc)
    }
}

/// As the route it computes, a sigmoid's best picks weighed of their scores; named apart, as its kernel isn't that route's parts.
impl Compared for Fused {
    const PIECE: &'static str = "fused";

    fn compared(desc: &Self::Description) -> Value {
        route::<Sigmoid, Best, OfScores>(desc)
    }
}

impl Compared for OfScores {
    const PIECE: &'static str = "of_scores";

    fn compared(desc: &Self::Description) -> Value {
        json!({
            "normalize": named(&desc.normalize),
            "epsilon": exact(desc.epsilon),
            "scale": exact(desc.scale),
            "rounded": desc.rounded,
        })
    }
}

#[cfg(test)]
mod tests {
    use rheon_layers::{
        attn::{Frequencies, PooledIndex, Scaling},
        ffn::SwigluArithmetic,
        residual::{HyperArithmetic, Merge, MixesFrom, NormRounding, PreFrom, WriteBack},
    };

    use rheon_testing::cause;

    use super::*;

    use crate::spec::{GateUp, GatedStreamsSpec, HyperSpec, IndexedSpec, NormWeight, RmsHeadsSpec};

    /// A piece of one's own whose settings hold a `piece`.
    struct Claims;

    /// A piece named what [`Claims`] claims, without settings.
    struct Claimed;

    impl Describe for Claims {
        type Description = ();
    }

    impl Describe for Claimed {
        type Description = ();
    }

    impl Compared for Claims {
        const PIECE: &'static str = "claims";

        fn compared((): &()) -> Value {
            json!({ "piece": "claimed" })
        }
    }

    impl Compared for Claimed {
        const PIECE: &'static str = "claimed";

        fn compared((): &()) -> Value {
            Value::Null
        }
    }

    /// `tree` as another rank reads it: written as the agreement is, and parsed.
    fn sent(tree: &Value) -> Value {
        serde_json::from_slice(&serde_json::to_vec(tree).unwrap()).unwrap()
    }

    #[test]
    fn pieces_are_told_apart_by_their_names_whatever_their_settings_say() {
        let frequencies = Frequencies {
            dim: 4,
            theta: 10_000.0,
            scaling: Scaling::None,
        };
        let [whole, partial] = [
            tree::<Rotary>(&frequencies),
            tree::<PartialRotary>(&frequencies),
        ];
        assert_ne!(whole, partial);
        assert_eq!(whole["piece"], "rotary");
        assert_eq!(whole["settings"]["dim"], 4);
        assert_eq!(
            tree::<Combine>(&()),
            json!({ "piece": "softmax", "settings": null })
        );

        // A setting named as a piece is a setting.
        let error = agree(&tree::<Claims>(&()), &tree::<Claimed>(&())).unwrap_err();
        assert_eq!(cause::<Difference>(&error).path, "piece");
    }

    #[test]
    fn numbers_with_fractions_reach_another_rank_as_they_are() {
        let gated = |clamp| GatedSpec {
            clamp,
            ..GatedSpec::new(8, SwigluArithmetic::DEFAULT)
        };
        for clamp in [
            0.11,
            1.0 / 3.0,
            -0.0,
            f32::INFINITY,
            f32::NAN,
            f32::MIN_POSITIVE,
        ] {
            let here = tree::<Gated>(&gated(Some(clamp)));
            agree(&here, &sent(&here)).unwrap();
        }

        // The next number there is, or the other zero, differs.
        let next = f32::from_bits(0.11_f32.to_bits() + 1);
        for [ours, theirs] in [[0.11, next], [0.0, -0.0]] {
            let here = tree::<Gated>(&gated(Some(ours)));
            let there = sent(&tree::<Gated>(&gated(Some(theirs))));
            let error = agree(&here, &there).unwrap_err();
            assert_eq!(cause::<Difference>(&error).path, "settings.clamp");
        }
    }

    #[test]
    fn a_gated_feeds_stacking_is_compared_as_described() {
        let gated = |gate_up| {
            tree::<Gated>(&GatedSpec {
                gate_up,
                ..GatedSpec::new(8, SwigluArithmetic::DEFAULT)
            })
        };
        let choices = [GateUp::Apart, GateUp::Stacked, GateUp::AsLaidOut];
        for here in choices {
            agree(&gated(here), &sent(&gated(here))).unwrap();
        }

        // Each pair of choices differs at the choice, not at what a checkpoint lays out.
        for (at, here) in choices.into_iter().enumerate() {
            for there in choices.into_iter().skip(at + 1) {
                let error = agree(&gated(here), &sent(&gated(there))).unwrap_err();

                let diff = cause::<Difference>(&error);
                assert_eq!(diff.path, "settings.gate_up");
                assert_eq!(diff.here, Some(json!(format!("{here:?}"))));
                assert_eq!(diff.there, Some(json!(format!("{there:?}"))));
            }
        }
    }

    #[test]
    fn the_first_difference_is_named_by_its_path() {
        let here = json!({ "rows": "F32", "declarations": [{ "feed": { "intermediate": 8 } }], "stops": [1], "beside": null });
        agree(&here, &here.clone()).unwrap();

        let mut there = here.clone();
        there["declarations"][0]["feed"]["intermediate"] = 16.into();
        let error = agree(&here, &there).unwrap_err();
        let diff = cause::<Difference>(&error);
        assert_eq!(diff.path, "declarations.0.feed.intermediate");
        assert_eq!(diff.here, Some(json!(8)));
        assert_eq!(diff.there, Some(json!(16)));

        // A list longer there, a setting only one has, and one that is nothing on one and missing on the other.
        let mut there = here.clone();
        there["stops"] = json!([1, null]);
        let error = agree(&here, &there).unwrap_err();
        let diff = cause::<Difference>(&error);
        assert_eq!(diff.path, "stops.1");
        assert_eq!(diff.here, None);
        assert_eq!(diff.there, Some(Value::Null));
        let mut there = here.clone();
        there["hidden"] = 8.into();
        let error = agree(&here, &there).unwrap_err();
        let diff = cause::<Difference>(&error);
        assert_eq!(diff.path, "hidden");
        assert_eq!(diff.here, None);
        assert_eq!(diff.there, Some(json!(8)));
        let mut there = here.clone();
        there.as_object_mut().unwrap().remove("beside");
        let error = agree(&here, &there).unwrap_err();
        let diff = cause::<Difference>(&error);
        assert_eq!(diff.path, "beside");
        assert_eq!(diff.here, Some(Value::Null));
        assert_eq!(diff.there, None);

        // The rows' type, by name.
        let mut there = here.clone();
        there["rows"] = "BF16".into();
        let error = agree(&here, &there).unwrap_err();
        let diff = cause::<Difference>(&error);
        assert_eq!(diff.path, "rows");
        assert_eq!(diff.here, Some(json!("F32")));
        assert_eq!(diff.there, Some(json!("BF16")));
    }

    #[test]
    fn norms_stored_less_one_are_told_apart_from_norms_as_applied() {
        let index = PooledIndex {
            heads: 2,
            dim: 4,
            topk: 4,
            block: 2,
            tail: true,
        };
        let frequencies = Frequencies {
            dim: 4,
            theta: 10_000.0,
            scaling: Scaling::None,
        };

        // Each piece's tree with its norms as applied, then less one.
        let heads = |norm| {
            tree::<RmsHeads>(&RmsHeadsSpec {
                norm,
                ..RmsHeadsSpec::new(1e-6)
            })
        };
        let indexed = |norm| {
            let spec = IndexedSpec {
                norm,
                ..IndexedSpec::new(index, frequencies, 1e-6)
            };
            tree::<Indexed>(&spec)
        };
        let streams = |norm| {
            let spec = GatedStreamsSpec {
                norm,
                ..GatedStreamsSpec::new(4, 8, 1e-6)
            };
            tree::<GatedStreams>(&spec)
        };
        // The index, each of its settings by name.
        let index = json!({ "heads": 2, "dim": 4, "topk": 4, "block": 2, "tail": true });
        assert_eq!(indexed(NormWeight::AsApplied)["settings"]["index"], index);

        let both = [NormWeight::AsApplied, NormWeight::LessOne];
        for [applied, less_one] in [both.map(heads), both.map(indexed), both.map(streams)] {
            agree(&applied, &sent(&applied)).unwrap();
            let error = agree(&applied, &sent(&less_one)).unwrap_err();
            let diff = cause::<Difference>(&error);
            assert_eq!(diff.path, "settings.norm");
            assert_eq!(diff.here, Some(json!("AsApplied")));
            assert_eq!(diff.there, Some(json!("LessOne")));
        }
    }

    #[test]
    fn hyper_connections_are_told_apart_by_each_choice_of_their_arithmetic() {
        let hyper = |arithmetic| {
            tree::<HyperConnections>(&HyperSpec {
                arithmetic,
                ..HyperSpec::new(4, 20, 1e-6, 1e-6)
            })
        };
        let plain = hyper(HyperArithmetic::DEFAULT);
        agree(&plain, &sent(&plain)).unwrap();

        // Each choice made otherwise alone, named by its path.
        let other = |change: fn(&mut HyperArithmetic)| {
            let mut arithmetic = HyperArithmetic::DEFAULT;
            change(&mut arithmetic);
            arithmetic
        };
        let others = [
            ("pre", other(|a| a.pre = PreFrom::Previous)),
            ("mixes", other(|a| a.mixes = MixesFrom::Raw)),
            ("norm", other(|a| a.norm = NormRounding::Once)),
            ("write_back", other(|a| a.write_back = WriteBack::Once)),
            ("merge", other(|a| a.merge = Merge::ByPre)),
        ];
        for (choice, other) in others {
            let error = agree(&plain, &sent(&hyper(other))).unwrap_err();

            assert_eq!(
                cause::<Difference>(&error).path,
                format!("settings.arithmetic.{choice}")
            );
        }
    }
}
