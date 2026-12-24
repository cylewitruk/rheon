//! Qwen4's models as specs: layers of gated delta attention or indexed attention between gated streams, n-grams before some of them,
//! then routed experts beside a scaled shared one, or a gated feed; a layer that guesses where the config says; under the names its
//! checkpoints give them.

use std::convert::Infallible;

use rheon_arch_qwen35::{Experts, delta, experts, names, routes, shared};
use rheon_core::{Error, ExpertCatalog, QuantFormat, Result, TensorSource};
use rheon_decoder::{
    Copied, Gated, NGrams, NoExperts, NoTokens, Scaled, StreamJoin, Table, part_number,
    spec::{
        AttentionSpec, Built, Choices, Composed, Desc, Describe, ExpertsSpec, GatedGroupedSpec,
        GatedSpec, GatedStreamsSpec, HeadSizes, IndexedSpec, Layer, NGramsSpec, Name, NormWeight,
        OfScoresSpec, Resolved, RmsHeadsSpec, RouteSpec, RoutedExperts, RoutesSpec, ScaledSpec,
        Spec, StreamJoinSpec, TableSpec,
    },
};
use rheon_experts::Home;
use rheon_layers::{
    attn::Frequencies,
    ffn::SwigluArithmetic,
    moe::{Best, Listed, Normalize, OfScores, Packed, Softmax, Swiglu},
    residual::GatedStreams,
};
use rheon_mixers::Or;

use crate::{Config, ConfigError, FeedKind, LayerKind, TokenMixer, hash};

/// Qwen4 composition and the selected decoder choices.
#[derive(Debug, thiserror::Error)]
pub enum SpecError {
    /// Routed choices require an expert feed.
    #[error("a Qwen4 without experts")]
    MissingExperts,
    /// Dense choices do not use n-gram tables.
    #[error("a dense Qwen4 with n-grams")]
    DenseTables,
    /// Dense choices cannot route experts.
    #[error("a Qwen4 with experts")]
    Routed,
    /// Layer numbering overflows.
    #[error("too many layers ({layers})")]
    Depth {
        /// Number of layers.
        layers: usize,
    },
    /// Missing n-gram settings.
    #[error("no n-grams")]
    MissingTables,
    /// An indexed mixer requires an index.
    #[error("indexed attention without an index")]
    MissingIndex,
}

/// How rows are routed to the experts: finished on the device, which every layer that lands reads, so that every arm reads the same
/// picks.
pub type Route = Packed<Softmax, Best, OfScores>;

/// Qwen4 with experts' pieces: gated delta or indexed attention, routed experts by route `R` beside a shared one scaled by its gate,
/// run as `W` says where routes stay on the device, gated streams, table ends, n-grams and a join of the layer that guesses.
pub type Qwen4Choices<R = Route, W = Listed> = Composed<
    TokenMixer,
    Scaled<Gated>,
    GatedStreams,
    Table<Copied>,
    NGrams,
    StreamJoin,
    RoutedExperts<Swiglu, R, W>,
>;

/// Dense Qwen4's: the same, but a gated feed in place of experts, and no n-grams.
pub type DenseChoices =
    Composed<TokenMixer, Gated, GatedStreams, Table<Copied>, NoTokens, StreamJoin, NoExperts>;

/// A Qwen4 with experts on backend `B`, with weights in format `Q`, whose experts come from store `S`, built of its spec, its n-gram
/// tables in memory or of rows `H` that the host gathers.
///
/// It is exact on the CPU:
///
/// ```
/// use rheon_arch_qwen4::Qwen4;
/// use rheon_backend_cpu::Backend;
/// use rheon_core::{Dense, capability::ExactOn};
/// use rheon_experts::Resident;
///
/// fn exact<A: ExactOn<Backend>>() {}
/// exact::<Qwen4<Backend, Dense, Resident<Backend>>>();
/// ```
pub type Qwen4<B, Q, S, H = Infallible> = Built<Qwen4Choices, B, Q, S, H>;

/// A Qwen4 without experts.
pub type Qwen4Plain<B, Q> = Built<DenseChoices, B, Q, ()>;

/// What differs between Qwen4's models: its routed one's choices ([`Qwen4Choices`]) and its dense one's ([`DenseChoices`]).
pub trait Follows:
    Choices<
        TokenMixer = TokenMixer,
        Shortcut = GatedStreams,
        Ends = Table<Copied>,
        Join = StreamJoin,
    > + Sized
{
    /// What follows a mixer, described: the same for every layer.
    type After: Clone;

    /// It, of `c`: refused where `c` isn't of this model, n-grams or experts for the dense one, a dense feed for the other.
    fn after(c: &Config) -> Result<Self::After>;

    /// `spec`, its rows routed as `after` says: the routed one's, normalized as its config says, its routers rounded.
    fn routes(spec: Spec<Self>, after: &Self::After) -> Spec<Self>;

    /// Each token part and the layer it comes before: the routed one's n-grams, each of its place among those the config lists; none
    /// for the dense one.
    fn tokens(c: &Config) -> Result<Vec<(usize, Desc<Self::Tokens>)>>;

    /// Declares what follows `layer`'s mixer, under `mlp`: a gated feed, or experts numbered as the layer is beside a scaled feed.
    fn follows<'a, 's>(
        layer: &'a mut Layer<'s, Self>,
        after: &Self::After,
    ) -> &'a mut Layer<'s, Self>;

    /// Declares the layer that guesses' experts for their records alone, numbered `key`, from the root; none for the dense one.
    fn declare_draft_experts(spec: &mut Spec<Self>, after: &Self::After, key: u16);
}

/// The routed experts, the shared one beside them, and how rows are routed to them.
#[derive(Clone, Debug)]
pub struct WithExperts {
    experts: ExpertsSpec<GatedSpec>,
    shared: ScaledSpec<GatedSpec>,
    routes: RoutesSpec<RouteSpec<OfScoresSpec>>,
}

impl<R, W> Follows for Qwen4Choices<R, W>
where
    R: Describe<Description = RouteSpec<OfScoresSpec>>,
    W: 'static,
{
    type After = WithExperts;

    fn after(c: &Config) -> Result<WithExperts> {
        let FeedKind::Experts {
            experts: count,
            top,
            inner,
            shared: beside,
            normalize,
        } = c.feed
        else {
            return Err(Error::request(SpecError::MissingExperts));
        };
        let normalize = if normalize {
            Normalize::Always
        } else {
            Normalize::Never
        };
        Ok(WithExperts {
            experts: experts(inner),
            shared: shared(beside),
            routes: routes(count, top, normalize),
        })
    }

    fn routes(spec: Spec<Self>, after: &WithExperts) -> Spec<Self> {
        spec.routes(after.routes.clone())
    }

    fn tokens(c: &Config) -> Result<Vec<(usize, NGramsSpec)>> {
        let layers = c.ngrams.as_ref().map_or(&[][..], |n| &n.layers[..]);
        (layers.iter().enumerate())
            .map(|(at, &layer)| Ok((layer, ngrams(c, at)?)))
            .collect()
    }

    fn follows<'a, 's>(
        layer: &'a mut Layer<'s, Self>,
        after: &WithExperts,
    ) -> &'a mut Layer<'s, Self> {
        layer
            .experts(after.experts.clone(), "mlp")
            .beside(after.shared.clone(), "mlp")
    }

    fn declare_draft_experts(spec: &mut Spec<Self>, after: &WithExperts, key: u16) {
        spec.declare_records(after.experts.clone(), Name::root(DRAFT_FEED), key);
    }
}

impl Follows for DenseChoices {
    type After = GatedSpec;

    fn after(c: &Config) -> Result<GatedSpec> {
        if c.ngrams.is_some() {
            return Err(Error::request(SpecError::DenseTables));
        }
        let FeedKind::Dense { inner } = c.feed else {
            return Err(Error::request(SpecError::Routed));
        };
        Ok(GatedSpec::new(inner, SwigluArithmetic::DEFAULT))
    }

    fn routes(spec: Spec<Self>, _: &GatedSpec) -> Spec<Self> {
        spec
    }

    fn tokens(_: &Config) -> Result<Vec<(usize, Desc<NoTokens>)>> {
        Ok(Vec::new())
    }

    fn follows<'a, 's>(
        layer: &'a mut Layer<'s, Self>,
        after: &GatedSpec,
    ) -> &'a mut Layer<'s, Self> {
        layer.feed(after.clone(), "mlp")
    }

    fn declare_draft_experts(_: &mut Spec<Self>, _: &GatedSpec, _: u16) {}
}

/// Where a checkpoint keeps its layer that guesses, from the root.
const DRAFT: &str = "mtp";

/// The feed of the layer that guesses, from the root.
const DRAFT_FEED: &str = "mtp.layers.0.mlp";

/// What a spec has of the layer that guesses.
#[derive(Clone, Copy)]
enum Drafted {
    /// Nothing.
    None,
    /// The layer, which runs.
    Runs,
    /// Its experts' records alone.
    ExpertsOnly,
}

/// The model of `c`, its tensors where `home` says: its layer that guesses runs where `c` guesses. Fails for settings that don't make
/// sense together ([`Config::validate`]), for a config of the other model, or for more layers than the decoder numbers parts for.
pub fn spec<C: Follows>(c: &Config, home: Home) -> Result<Spec<C>> {
    let drafted = if c.guessing {
        Drafted::Runs
    } else {
        Drafted::None
    };
    spec_of(c, home, drafted)
}

/// Its experts' records alone, of every part, run or not: the layer that guesses' too where `c` guesses, declared and run nowhere,
/// whether or not rheon runs a layer of its kind; the rest is checked as the model that runs without guessing. What a migration takes.
pub fn records<C: Follows>(c: &Config, home: Home) -> Result<Spec<C>> {
    let drafted = if c.guessing {
        Drafted::ExpertsOnly
    } else {
        Drafted::None
    };
    let trunk = Config {
        guessing: false,
        ..c.clone()
    };
    spec_of(&trunk, home, drafted)
}

/// The routed experts of a checkpoint, whose tensors `source` names as the authors do, with gaps for those it lacks: those of the
/// layer that guesses too where `config` guesses ([`records`]). Reads only their descriptors.
pub fn catalog<Q: QuantFormat>(
    config: &Config,
    format: &Q,
    source: &impl TensorSource,
) -> Result<ExpertCatalog<Experts<Q>>> {
    let records = records::<Qwen4Choices>(config, names::<Q>(source)?)?;
    let resolved = records.resolve()?.typed(format, source)?;
    held(&resolved, format, source)
}

/// The experts of `resolved` that `source` holds in `format`, with gaps for the others.
pub fn held<Q: QuantFormat>(
    resolved: &Resolved<Qwen4Choices>,
    format: &Q,
    source: &impl TensorSource,
) -> Result<ExpertCatalog<Experts<Q>>> {
    let experts = resolved.experts()?;
    ExpertCatalog::held(
        format,
        source,
        (experts.iter()).map(|(names, params)| (names, *params)),
    )
}

fn spec_of<C: Follows>(c: &Config, home: Home, drafted: Drafted) -> Result<Spec<C>> {
    c.validate().map_err(ConfigError::into_execution)?;
    let after = C::after(c)?;
    // Token parts by the layer they come before, each still of its place among those the config lists; a layer listed twice has the
    // first's alone, as a file's settings do.
    let mut tokens = C::tokens(c)?;
    tokens.sort_by_key(|(before, _)| *before);
    tokens.dedup_by_key(|(before, _)| *before);

    // Every part the decoder numbers, and the key of the layer that guesses' experts, fit before anything is declared.
    let runs = matches!(drafted, Drafted::Runs);
    let parts = c
        .layers
        .len()
        .saturating_mul(2)
        .saturating_add(tokens.len())
        .saturating_add(if runs { 2 } else { 0 });
    if let Some(last) = parts.checked_sub(1) {
        part_number(last)?;
    }
    let draft_key = u16::try_from(c.layers.len()).map_err(|_| {
        Error::request(SpecError::Depth {
            layers: c.layers.len(),
        })
    })?;

    // Each kind of mixer's description, made before the layers are, so that declaring them can't fail; an index's only where a layer
    // reads by one, as a model of gated delta alone needs none.
    let recurrent = Or::First(delta(&c.delta));
    let attending = if c.layers.contains(&LayerKind::Indexed) {
        Some(Or::Second(indexed(c, 0)?))
    } else {
        None
    };
    let mut mixers = (c.layers.iter()).map(|kind| match kind {
        LayerKind::Delta => Some((recurrent.clone(), "linear_attn")),
        LayerKind::Indexed => attending.clone().map(|mixer| (mixer, "self_attn")),
    });
    let mut tokens = tokens.into_iter().peekable();
    let mut at = 0;

    // Tied ends name the embedding for both, so that a head stored beside it isn't read.
    let embedding = Name::under("embed_tokens");
    let head = if c.tied {
        embedding.clone()
    } else {
        Name::root(home.head)
    };
    let mut spec = C::routes(Spec::new(c.hidden), &after)
        .joins(gated_streams(c))
        .ends(TableSpec {
            vocab: c.vocab,
            logits: None,
            embedding,
            head,
            tied: c.tied,
        })
        // Each layer's n-grams, where it has them, its mixer, then what follows it. There are as many mixers as layers.
        .layers(c.layers.len(), |layer| {
            if let Some((_, part)) = tokens.next_if(|(before, _)| *before == at) {
                layer.tokens(part, "ple");
            }
            at += 1;
            let Some(Some((mixer, under))) = mixers.next() else {
                return;
            };
            layer
                .token_mixer(mixer, under)
                .after("attn_hyper_connection");
            C::follows(layer, &after).after("mlp_hyper_connection");
        })
        .last("hyper_connection_mixer")
        .stops(&c.ends);
    if let Some(dtype) = c.dtype {
        spec = spec.rows(dtype);
    }

    // The layer that guesses, from the root: indexed attention over pairs, its feed numbered after the trunk's layers, its join and its
    // last merge.
    match drafted {
        Drafted::Runs => {
            // `validate` made sure that it reads by an index.
            let shifted = Or::Second(indexed(c, 1)?);
            spec = spec.draft(stream_join(c), Name::root(DRAFT), |draft| {
                draft.layer("layers.0", |layer| {
                    layer
                        .token_mixer(shifted, "self_attn")
                        .after("attn_hyper_connection");
                    C::follows(layer, &after).after("mlp_hyper_connection");
                });
                draft.last("hyper_connection_mixer");
            });
        }
        Drafted::ExpertsOnly => C::declare_draft_experts(&mut spec, &after, draft_key),
        Drafted::None => {}
    }

    // `within` joins names to the prefix with a dot of its own; a checkpoint whose names start at the root has none.
    let prefix = home.prefix.strip_suffix('.').unwrap_or(home.prefix);
    Ok(if prefix.is_empty() {
        spec
    } else {
        spec.within(prefix)
    })
}

/// Its streams, their norms stored less one.
fn gated_streams(c: &Config) -> GatedStreamsSpec {
    let s = &c.streams;
    GatedStreamsSpec {
        norm: NormWeight::LessOne,
        ..GatedStreamsSpec::new(s.streams, s.rank, s.norm_eps)
    }
}

/// How its layer that guesses joins the trunk, its norms stored less one.
fn stream_join(c: &Config) -> StreamJoinSpec {
    StreamJoinSpec {
        norm: NormWeight::LessOne,
        ..StreamJoinSpec::new(c.streams.streams, c.norm_eps)
    }
}

/// The `at`-th n-grams, by their place among them: their hash as the authors derive it, their norms stored less one.
fn ngrams(c: &Config, at: usize) -> Result<NGramsSpec> {
    let n = (c.ngrams.as_ref()).ok_or_else(|| Error::request(SpecError::MissingTables))?;
    let (hash, rows) = hash::hash(n, c.vocab, at)?;
    let width = n.embed / hash.ids();
    let spec = NGramsSpec::new(
        hash,
        [rows, width],
        [n.taps, n.n],
        c.streams.streams,
        c.norm_eps,
    );
    Ok(NGramsSpec {
        norm: NormWeight::LessOne,
        ..spec
    })
}

/// Indexed attention, its rows turned `shift` places past their own: gated keys, norms of heads and the index's stored less one, and
/// heads that turn in part, as the index's do.
fn indexed(
    c: &Config,
    shift: usize,
) -> Result<AttentionSpec<GatedGroupedSpec, IndexedSpec, (), RmsHeadsSpec, Frequencies>> {
    let settings = (c.index).ok_or_else(|| Error::request(SpecError::MissingIndex))?;
    let a = &c.attend;
    Ok(AttentionSpec {
        heads: HeadSizes {
            heads: a.heads,
            key_heads: a.key_heads,
            key: a.key,
            value: a.value,
            scale: a.scale,
        },
        shift,
        keys: GatedGroupedSpec::default(),
        reading: IndexedSpec {
            norm: NormWeight::LessOne,
            ..IndexedSpec::new(settings.index, c.frequencies, settings.eps)
        },
        combine: (),
        norms: RmsHeadsSpec {
            norm: NormWeight::LessOne,
            ..RmsHeadsSpec::new(c.norm_eps)
        },
        rotation: c.frequencies,
    })
}
