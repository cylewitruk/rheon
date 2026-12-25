//! Models described in code: each piece by a description that knows no backend or format, every learned weight by a declaration
//! apart from where it runs, and a model by the parts it runs, in order, each a declaration's.
//!
//! A spec carries no profile. The weights a piece's products use are a choice in its description, which a family's spec builder makes
//! of its settings' profile, as stored by default: a feed's ([`FeedChoice`]), an expert's as its record lays them out
//! ([`DescribesExpert::arithmetic`]), and a join's ([`JoinChoice`]). Ranks compare them, and a serving rank is told its experts'.

use std::{
    collections::BTreeMap,
    fmt,
    marker::PhantomData,
    sync::atomic::{AtomicU64, Ordering},
};

use rheon_core::{
    Backend, DType, Error, QuantFormat, RecordArithmetic, Result, WeightArithmetic, ir::Effect,
};
use rheon_devices::VisitDevices;
use rheon_layers::{
    attn::{Frequencies, PooledIndex, Softmax, sources::All},
    base::ExactLinear,
    ffn::{ExactFeedForward, SwigluArithmetic, SwigluWeights},
    residual::{
        GatedStreams, HyperArithmetic, HyperConnections, NormRounding, Plain, ResidualKind,
    },
    ssm::{ExactGatedDelta, GatedDeltaArithmetic, OutputGate},
};
use rheon_mixers::{
    Attention, Either, GatedDelta, GatedGrouped, Grouped, Indexed, NoNorms, NoRotation, Or,
    PartialRotary, RmsHeads, Rotary,
};

use crate::{
    Apart, ConcatJoin, Copied, ExactPiece, Gated, Halves, Never, NoDraft, NoExperts, NoFeed,
    NoTokens, Scaled, StreamJoin, Table, Whole,
};

mod build;
mod compare;
mod experts;
mod load;
mod resolve;
mod tokens;

pub use build::{AssemblyError, Built, Described, Running, build, build_shared, build_with};
pub use compare::{
    Compared, ComparedChoices, ComparedKind, Difference, Map, Value, agree, exact, frequencies,
    named, ngram_hash, pooled_index, tree,
};
pub use experts::{
    CatalogMismatch, DenseKind, DescribesExpert, ExpertSpecError, ExpertsChoice, ExpertsOn,
    ExpertsSpec, HostRouter, OfScoresSpec, PickChoice, PickSizes, RouteChoice, RouteOn, RouteSpec,
    RoutedExperts, RoutedKind, RouterSpec, RoutesSpec, TokenTable, WeighChoice,
};
pub use load::{
    DescribesEnds, DraftKind, LayerLoadError, LoadCx, LoadEmbeds, LoadEnds, LoadFeed,
    LoadHeadNorms, LoadJoin, LoadJoinShortcut, LoadKeys, LoadOn, LoadReading, LoadRotation,
    LoadScores, LoadShortcut, LoadTokenMixer, LoadedDeclaration, LoadedDraftSpec, LoadedSpec,
    SpecState, StateParamsOf, WhichEnds, load,
};
pub use resolve::{ResolveError, Resolved, ResolvedDraft};
pub use tokens::{
    InMemory, LoadTokens, NGramsNames, NGramsSpec, OpenTables, TokenLoadError, TokenPartOf,
    TokensChoice,
};

/// Ownership of declarations by a spec.
#[derive(Debug, thiserror::Error)]
pub enum SpecError {
    /// A declaration belongs to another spec.
    #[error("declaration {declaration} is of another spec")]
    Foreign {
        /// Declaration index.
        declaration: u32,
    },
}

/// What a piece is, apart from any backend or format: plain data that a spec holds. The model's width and the type of its rows
/// aren't a piece's; they are the spec's.
#[diagnostic::on_unimplemented(
    message = "`{Self}` has no description, so a spec can't hold it",
    label = "this doesn't implement `Describe`"
)]
pub trait Describe: 'static {
    /// Its sizes and settings, and the names of its tensors under its own.
    type Description: Clone + fmt::Debug + PartialEq + Send + Sync + 'static;
}

/// A piece's description.
pub type Desc<P> = <P as Describe>::Description;

/// A description that names the matrices its piece loads, a norm's weight among them: each name in full, as a format names the
/// matrix that a tensor is a part of ([`QuantFormat::matrix_of`](rheon_core::QuantFormat::matrix_of)).
pub trait Named {
    /// Their names, under `under`: a piece's own name, or the ends' prefix (which names from the root ignore).
    fn names(&self, under: Option<&str>) -> Vec<String>;

    /// The names of the tables it reads, which are no matrices of the format, under `under`: none by default.
    fn tables(&self, under: Option<&str>) -> Vec<String> {
        let _ = under;
        Vec::new()
    }

    /// Has `visit` ask of each device that its piece runs on beside the model's own, those within that piece's after it: none by default. A
    /// piece made of others gives theirs. The builder opens them before anything is loaded.
    fn devices(&self, visit: &mut impl VisitDevices) -> Result<()> {
        let _ = visit;
        Ok(())
    }
}

/// A shortcut's description, which names the matrices of an entry into the streams ([`Named`]) and those of the last merge apart.
pub trait NamedShortcut: Named {
    /// The last merge's, under `under`: by default an entry's.
    fn last_names(&self, under: Option<&str>) -> Vec<String> {
        self.names(under)
    }
}

/// A shortcut's description, which says the settings of residuals of kind `K` apart from any backend: for a model composed in code,
/// what it loads and which of its parts' mixes it reads ([`Streams::mix_reads`](rheon_layers::residual::Streams::mix_reads)).
#[diagnostic::on_unimplemented(
    message = "`{Self}` doesn't describe residuals of kind `{K}`",
    label = "this doesn't implement `DescribesShortcut<{K}>`"
)]
pub trait DescribesShortcut<K: ResidualKind>: NamedShortcut {
    /// Its settings, for rows of `dtype` and `hidden`.
    fn params(&self, dtype: DType, hidden: usize) -> K::Params;
}

/// A join's description, which names its matrices ([`Named`]) and those of the residual of the layer that guesses: as the trunk's
/// description names them, or by its own.
pub trait NamedJoin: Named {
    /// An entry's, under `under`, of a trunk whose residual `trunk` describes.
    fn entry_names<S: NamedShortcut>(&self, trunk: &S, under: Option<&str>) -> Vec<String>;

    /// The last merge's, under `under`, of a trunk whose residual `trunk` describes.
    fn last_names<S: NamedShortcut>(&self, trunk: &S, under: Option<&str>) -> Vec<String>;
}

/// How a norm's weight is stored: as it is applied, or less one (`w`, applied as `1 + w`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum NormWeight {
    /// As it is applied.
    #[default]
    AsApplied,
    /// Less one.
    LessOne,
}

/// A model's pieces, one a slot, apart from backend and format.
pub trait Choices: 'static {
    /// What reads the past.
    type TokenMixer: Describe;
    /// What else a layer does: a [`FeedChoice`].
    type Feed: FeedChoice;
    /// What adds to the streams from the step's tokens: [`NoTokens`], or a [`TokensChoice`] of one's own.
    type Tokens: TokensChoice;
    /// How a part's output joins the stream.
    type Shortcut: Describe;
    /// From tokens to the first stream, and from the last to scores.
    type Ends: Describe;
    /// How a layer that guesses joins the trunk: a [`JoinChoice`].
    type Join: JoinChoice;
    /// Routed experts: [`NoExperts`] for a dense model, or [`RoutedExperts`].
    type Experts: ExpertsChoice;
}

/// A feed whose description chooses the weights of its products.
///
/// A piece described, but no choice of feed, isn't one:
///
/// ```compile_fail,E0277
/// use rheon_decoder::spec::{Composed, Describe, Spec};
/// use rheon_mixers::Attention;
///
/// struct Mine;
///
/// impl Describe for Mine {
///     type Description = ();
/// }
///
/// let spec = Spec::<Composed<Attention, Mine>>::new(64);
/// ```
#[diagnostic::on_unimplemented(
    message = "`{Self}` isn't a choice of feed",
    label = "this doesn't implement `FeedChoice`"
)]
pub trait FeedChoice: Describe {
    /// The weights that its products use, as `desc` chooses them, a choice for each in their record's order.
    fn arithmetic(desc: &Self::Description) -> RecordArithmetic;
}

/// A join of a layer that guesses whose description chooses the weights of its products.
///
/// A piece described, but no choice of join, isn't one:
///
/// ```compile_fail,E0277
/// use rheon_decoder::{Gated, NoTokens, Table, spec::{Composed, Describe, Spec}};
/// use rheon_layers::residual::Plain;
/// use rheon_mixers::Attention;
///
/// struct Mine;
///
/// impl Describe for Mine {
///     type Description = ();
/// }
///
/// let spec = Spec::<Composed<Attention, Gated, Plain, Table, NoTokens, Mine>>::new(64);
/// ```
#[diagnostic::on_unimplemented(
    message = "`{Self}` isn't a choice of join",
    label = "this doesn't implement `JoinChoice`"
)]
pub trait JoinChoice: Describe {
    /// The weights that its products use, as `desc` chooses them, a choice for each in their record's order.
    fn arithmetic(desc: &Self::Description) -> RecordArithmetic;
}

/// Choices alike `P`: each slot described as `P`'s is, its experts of the same kind and routed by a route described the same. A spec of
/// `P` is a spec of them ([`Spec::chosen`]): the same descriptions, and nothing more. What a piece does with its description is its
/// own: it must read the tensors it describes as `P`'s piece does, by the same names and shapes, and gives `P`'s bytes only if it
/// computes as that piece does.
///
/// Choices whose experts run otherwise are alike:
///
/// ```
/// use rheon_decoder::{
///     Gated, NoDraft, NoTokens, Table,
///     spec::{Alike, Choices, Composed, RoutedExperts},
/// };
/// use rheon_layers::{
///     moe::{Best, Listed, OfScores, OnHost, Packed, Softmax, Swiglu},
///     residual::Plain,
/// };
/// use rheon_mixers::Attention;
///
/// type Route = Packed<Softmax, Best, OfScores>;
/// type Of<W> = Composed<Attention, Gated, Plain, Table, NoTokens, NoDraft, RoutedExperts<Swiglu, Route, W>>;
///
/// fn alike<P: Choices, C: Alike<P>>() {}
/// alike::<Of<Listed>, Of<OnHost>>();
/// ```
///
/// Choices with a piece described otherwise aren't, as a feed where `P` has none:
///
/// ```compile_fail
/// use rheon_decoder::{Gated, NoFeed};
/// use rheon_decoder::spec::{Alike, Choices, Composed};
/// use rheon_mixers::Attention;
///
/// fn alike<P: Choices, C: Alike<P>>() {}
/// alike::<Composed<Attention, NoFeed>, Composed<Attention, Gated>>();
/// ```
pub trait Alike<P: Choices>:
    Choices<
        TokenMixer: Describe<Description = Desc<P::TokenMixer>>,
        Feed: Describe<Description = Desc<P::Feed>>,
        Tokens: Describe<Description = Desc<P::Tokens>>,
        Shortcut: Describe<Description = Desc<P::Shortcut>>,
        Ends: Describe<Description = Desc<P::Ends>>,
        Join: Describe<Description = Desc<P::Join>>,
        Experts: Describe<Description = Desc<P::Experts>>
                     + ExpertsChoice<
            Kind = <P::Experts as ExpertsChoice>::Kind,
            Route: Describe<Description = Desc<<P::Experts as ExpertsChoice>::Route>>,
        >,
    >
{
}

/// Any choices that meet the trait's bounds, which an impl repeats.
impl<P, C> Alike<P> for C
where
    P: Choices,
    C: Choices<
            TokenMixer: Describe<Description = Desc<P::TokenMixer>>,
            Feed: Describe<Description = Desc<P::Feed>>,
            Tokens: Describe<Description = Desc<P::Tokens>>,
            Shortcut: Describe<Description = Desc<P::Shortcut>>,
            Ends: Describe<Description = Desc<P::Ends>>,
            Join: Describe<Description = Desc<P::Join>>,
            Experts: Describe<Description = Desc<P::Experts>>
                         + ExpertsChoice<
                Kind = <P::Experts as ExpertsChoice>::Kind,
                Route: Describe<Description = Desc<<P::Experts as ExpertsChoice>::Route>>,
            >,
        >,
{
}

/// The choices named, and the plain ones for the rest.
///
/// A piece without a description can't be one, so no spec holds it:
///
/// ```compile_fail
/// use rheon_decoder::spec::{Composed, Spec};
///
/// struct Undescribed;
///
/// let spec = Spec::<Composed<Undescribed>>::new(64);
/// ```
pub struct Composed<
    TokenMixer,
    Feed = Gated,
    Shortcut = Plain,
    Ends = Table,
    Tokens = NoTokens,
    Join = NoDraft,
    Experts = NoExperts,
>(PhantomData<Slots<TokenMixer, Feed, Shortcut, Ends, Tokens, Join, Experts>>);

/// [`Composed`]'s slots, as a type.
type Slots<M, F, S, E, T, J, X> = fn() -> (M, F, S, E, T, J, X);

impl<M, F, S, E, T, J, X> Choices for Composed<M, F, S, E, T, J, X>
where
    M: Describe,
    F: FeedChoice,
    S: Describe,
    E: Describe,
    T: TokensChoice,
    J: JoinChoice,
    X: ExpertsChoice,
{
    type TokenMixer = M;
    type Feed = F;
    type Tokens = T;
    type Shortcut = S;
    type Ends = E;
    type Join = J;
    type Experts = X;
}

// ---- descriptions of the pieces there are ----

impl Describe for NoFeed {
    type Description = Never;
}

impl FeedChoice for NoFeed {
    fn arithmetic(desc: &Never) -> RecordArithmetic {
        match *desc {}
    }
}

/// It runs nothing.
impl<B: Backend, Q: QuantFormat> ExactPiece<B, Q> for NoFeed {}

impl Describe for NoTokens {
    type Description = Never;
}

/// It runs nothing.
impl<B: Backend, Q: QuantFormat> ExactPiece<B, Q> for NoTokens {}

impl Describe for NoDraft {
    type Description = Never;
}

impl JoinChoice for NoDraft {
    fn arithmetic(desc: &Never) -> RecordArithmetic {
        match *desc {}
    }
}

/// It runs nothing.
impl<B: Backend, Q: QuantFormat> ExactPiece<B, Q> for NoDraft {}

impl Describe for NoExperts {
    type Description = Never;
}

/// It runs nothing: it owns no blocks and makes no cuts.
impl<B: Backend, Q: QuantFormat> ExactPiece<B, Q> for NoExperts {}

/// The description of the kind a piece is.
impl<A: Describe, C: Describe> Describe for Either<A, C> {
    type Description = Or<Desc<A>, Desc<C>>;
}

/// The kind's own.
impl<A: FeedChoice, C: FeedChoice> FeedChoice for Either<A, C> {
    fn arithmetic(desc: &Self::Description) -> RecordArithmetic {
        match desc {
            Or::First(own) => A::arithmetic(own),
            Or::Second(own) => C::arithmetic(own),
        }
    }
}

/// Both of its kinds claim it.
impl<B, Q, A, C> ExactPiece<B, Q> for Either<A, C>
where
    B: Backend,
    Q: QuantFormat,
    A: ExactPiece<B, Q>,
    C: ExactPiece<B, Q>,
{
}

/// The sizes of attention's heads, and what scores are scaled by.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HeadSizes {
    /// Query heads.
    pub heads: usize,
    /// Key and value heads, each shared by as many query heads, in order.
    pub key_heads: usize,
    /// Channels of a query and of a key.
    pub key: usize,
    /// Channels of a value.
    pub value: usize,
    /// What scores are scaled by.
    pub scale: f32,
}

/// Attention's description: its heads, and each of its pieces'.
#[derive(Clone, Debug, PartialEq)]
pub struct AttentionSpec<K, A, C, N, R> {
    /// Its heads.
    pub heads: HeadSizes,
    /// Places that a row is turned past its own: 0, or 1 for a layer whose row stands for a pair.
    pub shift: usize,
    /// Of the keys.
    pub keys: K,
    /// Of the reading.
    pub reading: A,
    /// Of the combine.
    pub combine: C,
    /// Of the norms.
    pub norms: N,
    /// Of the rotation.
    pub rotation: R,
}

impl<K, A, C, N, R> Describe for Attention<K, A, C, N, R>
where
    K: Describe,
    A: Describe,
    C: Describe,
    N: Describe,
    R: Describe,
{
    type Description = AttentionSpec<Desc<K>, Desc<A>, Desc<C>, Desc<N>, Desc<R>>;
}

/// Each of its pieces claims it.
impl<B, Q, K, A, C, N, R> ExactPiece<B, Q> for Attention<K, A, C, N, R>
where
    B: Backend,
    Q: QuantFormat,
    K: ExactPiece<B, Q>,
    A: ExactPiece<B, Q>,
    C: ExactPiece<B, Q>,
    N: ExactPiece<B, Q>,
    R: ExactPiece<B, Q>,
{
}

/// [`Grouped`]'s products: their names under the layer's, whether they have biases, and whether the layer makes keys of its own.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GroupedSpec {
    /// The queries', keys', values' and output's names.
    pub names: [String; 4],
    /// Whether its products have biases.
    pub biased: bool,
    /// Whether the layer makes keys and values of its own, or only reads another layer's.
    pub keyed: bool,
}

impl Default for GroupedSpec {
    /// `q_proj`, `k_proj`, `v_proj` and `o_proj`, without biases, keyed.
    fn default() -> Self {
        Self {
            names: ["q_proj", "k_proj", "v_proj", "o_proj"].map(String::from),
            biased: false,
            keyed: true,
        }
    }
}

impl Describe for Grouped {
    type Description = GroupedSpec;
}

/// Its products give each row alone, biased or not.
impl<B: ExactLinear<Q>, Q: QuantFormat> ExactPiece<B, Q> for Grouped {}

impl Describe for All {
    type Description = ();
}

/// A row's read sums in an order fixed by the row's own reads ([`Attend`](rheon_layers::attn::Attend)).
impl<B: Backend, Q: QuantFormat> ExactPiece<B, Q> for All {}

impl Describe for Softmax {
    type Description = ();
}

/// Each row's weights of its own scores.
impl<B: Backend, Q: QuantFormat> ExactPiece<B, Q> for Softmax {}

impl Describe for NoNorms {
    type Description = ();
}

/// It does nothing.
impl<B: Backend, Q: QuantFormat> ExactPiece<B, Q> for NoNorms {}

impl Describe for NoRotation {
    type Description = ();
}

/// It does nothing.
impl<B: Backend, Q: QuantFormat> ExactPiece<B, Q> for NoRotation {}

/// Its frequencies, of which loading makes the table that layers share.
impl Describe for Rotary {
    type Description = Frequencies;
}

/// A row turns by its place alone.
impl<B: Backend, Q: QuantFormat> ExactPiece<B, Q> for Rotary {}

/// Its frequencies, of which loading makes the table that layers share: it turns as many channels of a head as they are wide.
impl Describe for PartialRotary {
    type Description = Frequencies;
}

/// A row turns by its place alone.
impl<B: Backend, Q: QuantFormat> ExactPiece<B, Q> for PartialRotary {}

/// [`GatedGrouped`]'s description: [`Grouped`]'s, each head's gates stored in the queries' matrix, a head's queries and then its gates.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GatedGroupedSpec {
    /// Its products, the queries' holding the gates too.
    pub grouped: GroupedSpec,
}

impl Describe for GatedGrouped {
    type Description = GatedGroupedSpec;
}

/// Its products give each row alone, biased or not; its gates act on each row.
impl<B: ExactLinear<Q>, Q: QuantFormat> ExactPiece<B, Q> for GatedGrouped {}

/// [`RmsHeads`]' description.
#[derive(Clone, Debug, PartialEq)]
pub struct RmsHeadsSpec {
    /// The norms' epsilon.
    pub eps: f32,
    /// How their weights are stored.
    pub norm: NormWeight,
    /// The queries' norm's name and the keys', under the attention's.
    pub names: [String; 2],
}

impl RmsHeadsSpec {
    /// Of epsilon `eps`, its norms `q_norm` and `k_norm`, stored as they are applied.
    pub fn new(eps: f32) -> Self {
        Self {
            eps,
            norm: NormWeight::AsApplied,
            names: ["q_norm", "k_norm"].map(String::from),
        }
    }
}

impl Describe for RmsHeads {
    type Description = RmsHeadsSpec;
}

/// Each head of a row is normed alone, its sum in an order fixed by its width ([`RmsNormOnce`](rheon_layers::base::RmsNormOnce)).
impl<B: Backend, Q: QuantFormat> ExactPiece<B, Q> for RmsHeads {}

/// [`Indexed`]'s description: its index, the attention's frequencies, of which as many channels of an index head turn, the epsilon and
/// storage of its norms, and its tensors' names under the attention's.
#[derive(Clone, Debug, PartialEq)]
pub struct IndexedSpec {
    /// Its sizes and budget.
    pub index: PooledIndex,
    /// The attention's frequencies: their table is shared.
    pub frequencies: Frequencies,
    /// The norms' epsilon.
    pub eps: f32,
    /// How their weights are stored.
    pub norm: NormWeight,
    /// The projection's, `[(heads + 1) · dim, hidden]`, the queries' rows then the key's; the queries' norm's and the key's.
    pub names: [String; 3],
}

impl IndexedSpec {
    /// Of `index` and the attention's `frequencies`, its norms of epsilon `eps`, stored as they are applied, named as Qwen4's
    /// checkpoints name them: `indexer.index_qk_proj`, `indexer.q_layernorm` and `indexer.k_layernorm`.
    pub fn new(index: PooledIndex, frequencies: Frequencies, eps: f32) -> Self {
        Self {
            index,
            frequencies,
            eps,
            norm: NormWeight::AsApplied,
            names: ["index_qk_proj", "q_layernorm", "k_layernorm"].map(|n| format!("indexer.{n}")),
        }
    }
}

impl Describe for Indexed {
    type Description = IndexedSpec;
}

/// Its products give each row alone, a row scores and picks blocks of its own reads, and ties go to the earlier block.
impl<B: ExactLinear<Q>, Q: QuantFormat> ExactPiece<B, Q> for Indexed {}

/// [`GatedDelta`]'s description: its sizes but its rows', which are the spec's, where it rounds, and its tensors' names.
#[derive(Clone, Debug, PartialEq)]
pub struct GatedDeltaSpec {
    /// Heads of `q` and `k`.
    pub key_heads: usize,
    /// Heads of `v`, a whole multiple of the key heads.
    pub value_heads: usize,
    /// Width of a key head.
    pub key_dim: usize,
    /// Width of a value head.
    pub value_dim: usize,
    /// Taps of the convolution.
    pub taps: usize,
    /// Epsilon of the output norm.
    pub norm_eps: f32,
    /// The activation of the output's gate.
    pub gate: OutputGate,
    /// Where it rounds, and which weights its products use.
    pub arithmetic: GatedDeltaArithmetic,
    /// Its tensors' names, under the layer's.
    pub names: GatedDeltaNames,
}

/// [`GatedDeltaSpec`]'s tensors: matrices, a norm's weight and the convolution's among them, named as a format names them, and tensors
/// of a value a head, named in full.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GatedDeltaNames {
    /// The products': `q | k | v`'s, the output gate's, the strengths', the decay inputs' and the output's.
    pub products: [String; 5],
    /// The convolution's, stored `[channels, taps]`, with dimensions of one beside.
    pub conv: String,
    /// The output norm's.
    pub norm: String,
    /// The decay's, stored as `A_log`.
    pub decay: String,
    /// The bias of the decay's input.
    pub bias: String,
}

impl Default for GatedDeltaNames {
    /// `in_proj_qkv`, `in_proj_z`, `in_proj_b`, `in_proj_a` and `out_proj`; `conv1d`, `norm`, `A_log` and `dt_bias`.
    fn default() -> Self {
        Self {
            products: [
                "in_proj_qkv",
                "in_proj_z",
                "in_proj_b",
                "in_proj_a",
                "out_proj",
            ]
            .map(String::from),
            conv: "conv1d".into(),
            norm: "norm".into(),
            decay: "A_log".into(),
            bias: "dt_bias".into(),
        }
    }
}

impl Describe for GatedDelta {
    type Description = GatedDeltaSpec;
}

/// One kernel, whose sequences don't depend on each other nor on how their rows are cut.
impl<B: ExactGatedDelta<Q>, Q: QuantFormat> ExactPiece<B, Q> for GatedDelta {}

/// [`Gated`]'s description.
#[derive(Clone, Debug, PartialEq)]
pub struct GatedSpec {
    /// Width between the projections.
    pub intermediate: usize,
    /// Limit on the activation's inputs, if any.
    pub clamp: Option<f32>,
    /// Whether gate and up are one product of both widths, as a reference may compute them: apart, stacked, or as laid out.
    pub gate_up: GateUp,
    /// Where its activation rounds.
    pub arithmetic: SwigluArithmetic,
    /// Whether its products have biases.
    pub biased: bool,
    /// The weights that its products use, each of them.
    pub weights: WeightArithmetic,
    /// Gate's, up's and down's names.
    pub names: [String; 3],
}

impl GatedSpec {
    /// Of width `intermediate`, its products `gate_proj`, `up_proj` and `down_proj`, without biases, apart, of their weights as
    /// stored, rounding as `arithmetic` says.
    pub fn new(intermediate: usize, arithmetic: SwigluArithmetic) -> Self {
        Self {
            intermediate,
            clamp: None,
            gate_up: GateUp::Apart,
            arithmetic,
            biased: false,
            weights: WeightArithmetic::Stored,
            names: ["gate_proj", "up_proj", "down_proj"].map(String::from),
        }
    }

    /// The weights that its products use, in their record's order: gate, up, down.
    fn record(&self) -> RecordArithmetic {
        let weights = self.weights;
        SwigluWeights {
            gate: weights,
            up: weights,
            down: weights,
        }
        .into()
    }
}

/// How a gated feed's gate and up are computed: apart, or as one product of both widths, as a reference may. How a backend groups
/// their products' terms may depend on it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GateUp {
    /// Apart.
    #[default]
    Apart,
    /// Stacked, however they are stored.
    Stacked,
    /// Stacked where the checkpoint stores both in one layout, else apart: read when the feed is loaded. Not for routed experts, whose
    /// settings are their part's, whatever each record's layout.
    AsLaidOut,
}

impl GateUp {
    /// Whether they are stacked, where it says so without the checkpoint.
    pub const fn fixed(self) -> Option<bool> {
        match self {
            Self::Apart => Some(false),
            Self::Stacked => Some(true),
            Self::AsLaidOut => None,
        }
    }
}

impl Describe for Gated {
    type Description = GatedSpec;
}

impl FeedChoice for Gated {
    fn arithmetic(desc: &GatedSpec) -> RecordArithmetic {
        desc.record()
    }
}

/// Its feed-forward and its biased products give each row alone.
impl<B: ExactFeedForward<Q> + ExactLinear<Q>, Q: QuantFormat> ExactPiece<B, Q> for Gated {}

/// [`Scaled`]'s description: its feed's, under a name of its own, and its gate's name, both under the part's.
#[derive(Clone, Debug, PartialEq)]
pub struct ScaledSpec<D> {
    /// Of the feed.
    pub feed: D,
    /// The feed's name, under the part's.
    pub under: String,
    /// The gate's, a matrix `[1, hidden]`, under the part's.
    pub gate: String,
}

impl<F: Describe> Describe for Scaled<F> {
    type Description = ScaledSpec<Desc<F>>;
}

/// Its feed's: its gate's weights are as stored.
impl<F: FeedChoice> FeedChoice for Scaled<F> {
    fn arithmetic(desc: &Self::Description) -> RecordArithmetic {
        F::arithmetic(&desc.feed)
    }
}

/// Its feed claims it, and its gate is a product of each row.
impl<B, Q, F> ExactPiece<B, Q> for Scaled<F>
where
    B: ExactLinear<Q>,
    Q: QuantFormat,
    F: ExactPiece<B, Q>,
{
}

/// [`Plain`]'s settings, the model's for every part. Each part's norm is named where the part is declared.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlainSpec {
    /// Of the norms.
    pub eps: f32,
    /// Where they round.
    pub rounding: NormRounding,
}

impl Describe for Plain {
    type Description = PlainSpec;
}

/// [`GatedStreams`]' description: its streams, the rank of their mixers, the epsilon and storage of their norms, and the names of a
/// mixer's tensors under its own. An entry's mixer injects a part's output; the last merge's doesn't.
#[derive(Clone, Debug, PartialEq)]
pub struct GatedStreamsSpec {
    /// Streams.
    pub streams: usize,
    /// Rank of a mixer.
    pub rank: usize,
    /// The norms' epsilon.
    pub eps: f32,
    /// How their weights are stored.
    pub norm: NormWeight,
    /// The norm's, the mix down's, up's and the injection's.
    pub names: [String; 4],
}

impl GatedStreamsSpec {
    /// Of `streams` mixed at rank `rank`, their norms of epsilon `eps`, stored as they are applied, named as Qwen4's checkpoints name
    /// them: `hc_norm`, `input_mix_weight_down`, `input_mix_weight_up` and `block_inject_weight`.
    pub fn new(streams: usize, rank: usize, eps: f32) -> Self {
        Self {
            streams,
            rank,
            eps,
            norm: NormWeight::AsApplied,
            names: [
                "hc_norm",
                "input_mix_weight_down",
                "input_mix_weight_up",
                "block_inject_weight",
            ]
            .map(String::from),
        }
    }
}

impl Describe for GatedStreams {
    type Description = GatedStreamsSpec;
}

/// [`HyperConnections`]' description: their streams, rounds of balancing, the epsilons of their norms and mixes, and their arithmetic;
/// and the names of an entry's tensors, patterns of the entry's last segment (`{}`), beside it. The last merge is a norm.
///
/// A backend without them builds no model of them:
///
/// ```compile_fail,E0277
/// use std::sync::Arc;
///
/// use rheon_core::{Dense, Result, TensorSource};
/// use rheon_decoder::{
///     Ends, Feed, Gated, Table,
///     spec::{AttentionSpec, Composed, GatedSpec, GroupedSpec, LoadEnds, LoadFeed, LoadTokenMixer, Resolved, TableSpec, build},
/// };
/// use rheon_layers::{
///     attn::Frequencies,
///     base::Linear,
///     residual::{HyperConnections, Plain, Residual},
/// };
/// use rheon_mixers::{Attention, TokenMixer};
///
/// type Hyper = Composed<Attention, Gated, HyperConnections>;
///
/// fn built<B>(resolved: Resolved<Hyper>, backend: Arc<B>, source: &impl TensorSource) -> Result<()>
/// where
///     B: Linear<Dense> + Residual<Plain>,
///     Attention: TokenMixer<B, Dense>,
///     Gated: Feed<B, Dense>,
///     Table: Ends<B, Dense>,
///     AttentionSpec<GroupedSpec, (), (), (), Frequencies>: LoadTokenMixer<B, Dense, Attention>,
///     GatedSpec: LoadFeed<B, Dense, Gated>,
///     TableSpec: LoadEnds<B, Dense, Table>,
/// {
///     build(resolved, backend, &Dense, source).map(drop)
/// }
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct HyperSpec {
    /// Streams.
    pub streams: usize,
    /// Rounds of balancing.
    pub rounds: usize,
    /// The norms' epsilon.
    pub norm_eps: f32,
    /// The mixes' epsilon.
    pub mix_eps: f32,
    /// Where they read what, and round.
    pub arithmetic: HyperArithmetic,
    /// Patterns of the names of an entry's norm (its weight `{name}.weight`), its mixing matrix, its mixes' offsets and their scales
    /// (each a tensor of that name).
    pub names: [String; 4],
    /// Norms named apart, by the last segment of the entry they belong to, beside it. Any other entry's norm is named by its pattern.
    pub norms: BTreeMap<String, String>,
}

impl HyperSpec {
    /// Of `streams`, balanced in `rounds`, norms of epsilon `norm_eps` and mixes of `mix_eps`, of the default arithmetic, named as
    /// DeepSeek-V4.1's checkpoints name them: `{}_norm`, `hc_{}_fn`, `hc_{}_base` and `hc_{}_scale`, no norm apart.
    pub fn new(streams: usize, rounds: usize, norm_eps: f32, mix_eps: f32) -> Self {
        Self {
            streams,
            rounds,
            norm_eps,
            mix_eps,
            arithmetic: HyperArithmetic::DEFAULT,
            names: ["{}_norm", "hc_{}_fn", "hc_{}_base", "hc_{}_scale"].map(String::from),
            norms: BTreeMap::new(),
        }
    }
}

impl Describe for HyperConnections {
    type Description = HyperSpec;
}

/// [`StreamJoin`]'s description: the streams it joins, the epsilon and storage of its norms, and its tensors' names under the layer
/// that guesses'. Its residual is the trunk's.
#[derive(Clone, Debug, PartialEq)]
pub struct StreamJoinSpec {
    /// Streams of a row.
    pub streams: usize,
    /// The norms' epsilon.
    pub eps: f32,
    /// How their weights are stored.
    pub norm: NormWeight,
    /// The embedding's norm's, the streams' norm's, the embedding's product's and the streams' product's.
    pub names: [String; 4],
}

impl StreamJoinSpec {
    /// Of `streams`, its norms of epsilon `eps`, stored as they are applied, named as Qwen4's checkpoints name them:
    /// `pre_fc_norm_embedding`, `pre_fc_norm_hidden`, `fc_embedding` and `fc_hidden`.
    pub fn new(streams: usize, eps: f32) -> Self {
        Self {
            streams,
            eps,
            norm: NormWeight::AsApplied,
            names: [
                "pre_fc_norm_embedding",
                "pre_fc_norm_hidden",
                "fc_embedding",
                "fc_hidden",
            ]
            .map(String::from),
        }
    }
}

impl Describe for StreamJoin {
    type Description = StreamJoinSpec;
}

/// Its products' weights as stored.
impl JoinChoice for StreamJoin {
    fn arithmetic(_: &StreamJoinSpec) -> RecordArithmetic {
        RecordArithmetic::default()
    }
}

/// Its products give each row alone; it norms and joins each row alone.
impl<B: ExactLinear<Q>, Q: QuantFormat> ExactPiece<B, Q> for StreamJoin {}

/// [`ConcatJoin`]'s description: the epsilon of its norms, its own residual, the weights its product uses, and its tensors' names under
/// the layer that guesses'.
///
/// A backend without that plain residual builds no model of it, whatever the trunk's residual:
///
/// ```compile_fail,E0277
/// use std::sync::Arc;
///
/// use rheon_core::{Dense, Result, TensorSource};
/// use rheon_decoder::{
///     ConcatJoin, Ends, Feed, Gated, NoTokens, Table,
///     spec::{
///         AttentionSpec, Composed, ConcatJoinSpec, GatedSpec, GroupedSpec, HyperSpec, LoadEnds, LoadFeed, LoadJoin, LoadJoinShortcut, LoadTokenMixer,
///         LoadShortcut, Resolved, TableSpec, build,
///     },
/// };
/// use rheon_layers::{
///     attn::Frequencies,
///     base::{CopyRows, Linear, RmsNorm},
///     residual::{HyperConnections, Residual},
/// };
/// use rheon_mixers::{Attention, TokenMixer};
///
/// type Joined = Composed<Attention, Gated, HyperConnections, Table, NoTokens, ConcatJoin>;
///
/// fn built<B>(resolved: Resolved<Joined>, backend: Arc<B>, source: &impl TensorSource) -> Result<()>
/// where
///     B: Linear<Dense> + RmsNorm + CopyRows + Residual<HyperConnections>,
///     Attention: TokenMixer<B, Dense>,
///     Gated: Feed<B, Dense>,
///     Table: Ends<B, Dense>,
///     AttentionSpec<GroupedSpec, (), (), (), Frequencies>: LoadTokenMixer<B, Dense, Attention>,
///     GatedSpec: LoadFeed<B, Dense, Gated>,
///     HyperSpec: LoadShortcut<B, Dense, HyperConnections>,
///     TableSpec: LoadEnds<B, Dense, Table>,
///     ConcatJoinSpec: LoadJoin<B, Dense, ConcatJoin> + LoadJoinShortcut<B, Dense, ConcatJoin, HyperConnections>,
/// {
///     build(resolved, backend, &Dense, source).map(drop)
/// }
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct ConcatJoinSpec {
    /// The norms' epsilon.
    pub eps: f32,
    /// Of its residual, which is its own.
    pub residual: PlainSpec,
    /// The weights that its product uses.
    pub weights: WeightArithmetic,
    /// The embedding's norm's, the row's norm's and the product's.
    pub names: [String; 3],
}

impl ConcatJoinSpec {
    /// Its norms and residual of epsilon `eps`, the residual rounding twice, its product's weights as stored, named as GLM-5's and
    /// DeepSeek-V3's checkpoints name them: `enorm`, `hnorm` and `eh_proj`.
    pub fn new(eps: f32) -> Self {
        Self {
            eps,
            residual: PlainSpec {
                eps,
                rounding: NormRounding::Twice,
            },
            weights: WeightArithmetic::Stored,
            names: ["enorm", "hnorm", "eh_proj"].map(String::from),
        }
    }
}

impl Describe for ConcatJoin {
    type Description = ConcatJoinSpec;
}

impl JoinChoice for ConcatJoin {
    fn arithmetic(desc: &ConcatJoinSpec) -> RecordArithmetic {
        [desc.weights].into()
    }
}

/// Its product gives each row alone; it norms and joins each row alone.
impl<B: ExactLinear<Q>, Q: QuantFormat> ExactPiece<B, Q> for ConcatJoin {}

/// A tensor's name: under the spec's prefix ([`Spec::within`]), or from the checkpoint's root, as many heads are.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Name {
    /// The name.
    pub path: String,
    /// Whether it is from the root, not under the prefix.
    pub from_root: bool,
}

impl Name {
    /// `path`, under the spec's prefix.
    pub fn under(path: &str) -> Self {
        Self {
            path: path.into(),
            from_root: false,
        }
    }

    /// `path`, from the checkpoint's root.
    pub fn root(path: &str) -> Self {
        Self {
            path: path.into(),
            from_root: true,
        }
    }

    /// `part` under it, from where it is.
    fn child(&self, part: &str) -> Self {
        Self {
            path: format!("{}.{part}", self.path),
            from_root: self.from_root,
        }
    }

    /// `part` under it, or itself if `part` is empty.
    fn part(&self, part: &str) -> Self {
        if part.is_empty() {
            self.clone()
        } else {
            self.child(part)
        }
    }
}

/// [`Table`]'s description. Both ends keep their names, tied or not: a checkpoint may hold a tied matrix under either, or both.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TableSpec {
    /// Tokens in the vocabulary.
    pub vocab: usize,
    /// The scores' type, if not the rows'.
    pub logits: Option<DType>,
    /// The embedding's name.
    pub embedding: Name,
    /// The head's name.
    pub head: Name,
    /// Whether the two ends may be one matrix.
    pub tied: bool,
}

impl<P: 'static, S: 'static> Describe for Table<P, S> {
    type Description = TableSpec;
}

/// A token's row is looked up alone, and its head's products give each row alone. How it picks rows claims it apart.
impl<B, Q, P, S> ExactPiece<B, Q> for Table<P, S>
where
    B: ExactLinear<Q>,
    Q: QuantFormat,
    P: 'static,
    S: 'static,
{
}

impl<E: Describe, H: Describe> Describe for Apart<E, H> {
    type Description = Halves<Desc<E>, Desc<H>>;
}

/// Both of its halves claim it.
impl<B, Q, E, H> ExactPiece<B, Q> for Apart<E, H>
where
    B: Backend,
    Q: QuantFormat,
    E: ExactPiece<B, Q>,
    H: ExactPiece<B, Q>,
{
}

/// It picks no rows.
impl<B: Backend, Q: QuantFormat> ExactPiece<B, Q> for Whole {}

/// It copies the rows it picks.
impl<B: Backend, Q: QuantFormat> ExactPiece<B, Q> for Copied {}

// ---- declarations ----

/// Which spec a handle is of.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct SpecId(u64);

impl SpecId {
    fn next() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        Self(NEXT.fetch_add(1, Ordering::Relaxed))
    }
}

/// A part's learned weights, declared once: its piece's description and the weights by which it enters the streams, named.
pub enum Declaration<C: Choices> {
    /// What reads the past.
    TokenMixer(Declared<Desc<C::TokenMixer>>),
    /// What else a layer does.
    Feed(Declared<Desc<C::Feed>>),
    /// Routed experts, and a feed beside them.
    Experts(DeclaredExperts<Desc<C::Experts>, Desc<C::Feed>>),
    /// What adds to the streams from the step's tokens, which enters them by no weights of its own.
    Tokens(Declared<Desc<C::Tokens>>),
    /// Routed experts declared for their records alone ([`Spec::declare_records`]).
    Records(DeclaredRecords<Desc<C::Experts>>),
}

impl<C: Choices> Declaration<C> {
    /// The routed experts it declares, to run or for their records alone; none for another kind.
    fn experts(&self) -> Option<ExpertsDeclared<'_, Desc<C::Experts>>> {
        let (piece, name, key) = match self {
            Self::Experts(declared) => (&declared.piece, &declared.name, declared.key),
            Self::Records(declared) => (&declared.piece, &declared.name, declared.key),
            Self::TokenMixer(_) | Self::Feed(_) | Self::Tokens(_) => return None,
        };
        Some(ExpertsDeclared { piece, name, key })
    }
}

/// Routed experts declared, to run or for their records alone: what their records are of.
struct ExpertsDeclared<'d, D> {
    piece: &'d D,
    name: &'d Name,
    key: u16,
}

impl<D> Clone for ExpertsDeclared<'_, D> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<D> Copy for ExpertsDeclared<'_, D> {}

impl<C: Choices> Clone for Declaration<C> {
    fn clone(&self) -> Self {
        match self {
            Self::TokenMixer(declared) => Self::TokenMixer(declared.clone()),
            Self::Feed(declared) => Self::Feed(declared.clone()),
            Self::Experts(declared) => Self::Experts(declared.clone()),
            Self::Tokens(declared) => Self::Tokens(declared.clone()),
            Self::Records(declared) => Self::Records(declared.clone()),
        }
    }
}

impl<C: Choices> fmt::Debug for Declaration<C> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TokenMixer(declared) => f.debug_tuple("TokenMixer").field(declared).finish(),
            Self::Feed(declared) => f.debug_tuple("Feed").field(declared).finish(),
            Self::Experts(declared) => f.debug_tuple("Experts").field(declared).finish(),
            Self::Tokens(declared) => f.debug_tuple("Tokens").field(declared).finish(),
            Self::Records(declared) => f.debug_tuple("Records").field(declared).finish(),
        }
    }
}

impl<C: Choices> PartialEq for Declaration<C> {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::TokenMixer(a), Self::TokenMixer(b)) => a == b,
            (Self::Feed(a), Self::Feed(b)) => a == b,
            (Self::Experts(a), Self::Experts(b)) => a == b,
            (Self::Tokens(a), Self::Tokens(b)) => a == b,
            (Self::Records(a), Self::Records(b)) => a == b,
            _ => false,
        }
    }
}

/// A piece's description, the name of its tensors, and that of its part's entry into the streams (a norm, for [`Plain`]), if it has
/// one.
#[derive(Clone, Debug, PartialEq)]
pub struct Declared<D> {
    /// The piece.
    pub piece: D,
    /// Its tensors' name, the prefix of each of its products'.
    pub name: Name,
    /// The weights by which its part enters the streams, once named.
    pub entry: Option<Name>,
}

/// A part of routed experts declared: their description, the name of their tensors and of their entry into the streams, the number that
/// names them in the store ([`ExpertKey`](rheon_core::ExpertKey)'s layer), and the feed beside them, if there is one.
#[derive(Clone, Debug, PartialEq)]
pub struct DeclaredExperts<D, F> {
    /// The experts.
    pub piece: D,
    /// Their tensors' name, the prefix of their router's and their records'.
    pub name: Name,
    /// The weights by which their part enters the streams, once named.
    pub entry: Option<Name>,
    /// Their number in the store: the layer they are declared in, or the one given with them.
    pub key: u16,
    /// The feed beside them, on the same rows, whose output is added to theirs.
    pub beside: Option<Beside<F>>,
}

/// Routed experts declared for their records alone: their description, the name of their tensors, and their number in the store.
#[derive(Clone, Debug, PartialEq)]
pub struct DeclaredRecords<D> {
    /// The experts.
    pub piece: D,
    /// Their tensors' name, the prefix of their records'.
    pub name: Name,
    /// Their number in the store.
    pub key: u16,
}

/// A feed beside routed experts: its description and its tensors' name.
#[derive(Clone, Debug, PartialEq)]
pub struct Beside<F> {
    /// The feed.
    pub feed: F,
    /// Its tensors' name.
    pub name: Name,
}

/// What a declaration is: [`TokenMixerOf`], [`FeedOf`], [`ExpertsOf`] or [`TokensOf`].
pub trait Kind: 'static {
    /// As a part.
    const PART: PartKind;
}

/// A mixer's declaration.
#[derive(Debug)]
pub enum TokenMixerOf {}

/// A feed's declaration.
#[derive(Debug)]
pub enum FeedOf {}

/// A declaration of routed experts.
#[derive(Debug)]
pub enum ExpertsOf {}

/// A declaration of a part that reads the step's tokens.
#[derive(Debug)]
pub enum TokensOf {}

impl Kind for TokenMixerOf {
    const PART: PartKind = PartKind::TokenMixer;
}

impl Kind for FeedOf {
    const PART: PartKind = PartKind::Feed;
}

impl Kind for ExpertsOf {
    const PART: PartKind = PartKind::Experts;
}

impl Kind for TokensOf {
    const PART: PartKind = PartKind::Tokens;
}

/// Which slot a part fills.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PartKind {
    /// The mixer's.
    TokenMixer,
    /// The feed's.
    Feed,
    /// Routed experts'.
    Experts,
    /// A part's that reads the step's tokens.
    Tokens,
}

/// A handle to a declaration of `K` in one spec: cheap and `Copy`.
pub struct Handle<K> {
    spec: SpecId,
    at: u32,
    kind: PhantomData<fn() -> K>,
}

impl<K> Clone for Handle<K> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<K> Copy for Handle<K> {}

impl<K> fmt::Debug for Handle<K> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Handle({:?}, {})", self.spec, self.at)
    }
}

impl<K> PartialEq for Handle<K> {
    fn eq(&self, other: &Self) -> bool {
        (self.spec, self.at) == (other.spec, other.at)
    }
}

impl<K> Eq for Handle<K> {}

impl<K> Handle<K> {
    /// Its declaration's number in its spec.
    pub const fn at(&self) -> u32 {
        self.at
    }
}

/// A declaration as a part runs it, of whatever kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PartRef {
    spec: SpecId,
    at: u32,
    kind: PartKind,
}

impl PartRef {
    /// Its declaration's number in its spec.
    pub const fn at(&self) -> u32 {
        self.at
    }

    /// Which slot it fills.
    pub const fn kind(&self) -> PartKind {
        self.kind
    }
}

impl<K: Kind> From<Handle<K>> for PartRef {
    fn from(handle: Handle<K>) -> Self {
        Self {
            spec: handle.spec,
            at: handle.at,
            kind: K::PART,
        }
    }
}

/// A state that a run uses: one of its own, or one named in the spec, which one run writes and others read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StateRef {
    /// Its own, which it writes.
    Own,
    /// The one of this name.
    Named(String),
}

/// A state that a run uses, and what it does with it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UsedState {
    /// Which state.
    pub state: StateRef,
    /// What the run does with it.
    pub effect: Effect,
}

impl UsedState {
    /// A state of its own, which it writes.
    pub const fn own() -> Self {
        Self {
            state: StateRef::Own,
            effect: Effect::Writes,
        }
    }

    /// The state named `name`, of which it does `effect`.
    pub fn named(name: &str, effect: Effect) -> Self {
        Self {
            state: StateRef::Named(name.into()),
            effect,
        }
    }
}

/// The values of the step a run reads and writes, by name: none by default.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Passed {
    /// The values it reads, each written by an earlier run.
    pub reads: Vec<String>,
    /// The values it writes, each once in the model.
    pub writes: Vec<String>,
}

/// A part that runs: a declaration, the states it uses if they are given, and the values it passes. Two runs of one declaration
/// share its weights, not their states of their own.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Run {
    /// What runs.
    pub part: PartRef,
    /// The states it uses, in order, if they are given: a mixer's alone. By default a mixer or a part of tokens writes one of its own.
    pub states: Option<Vec<UsedState>>,
    /// The values of the step it reads and writes: a mixer's alone.
    pub passed: Passed,
}

impl Run {
    /// A run of `part`, its states by default and passing nothing.
    fn of(part: PartRef) -> Self {
        Self {
            part,
            states: None,
            passed: Passed::default(),
        }
    }
}

/// A layer's parts, declared together, as each runs: in order, with the states and values it was declared with.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LayerParts(Vec<Run>);

impl LayerParts {
    /// Its parts' runs, in order.
    pub fn runs(&self) -> &[Run] {
        &self.0
    }
}

/// How the rows of a model of choices `C` are routed to its experts: their description.
pub type RoutesOf<C> = RoutesSpec<Desc<<<C as Choices>::Experts as ExpertsChoice>::Route>>;

/// A model described in code, of choices `C`: the model's settings, its declarations, and the parts it runs, in order.
pub struct Spec<C: Choices> {
    id: SpecId,
    hidden: usize,
    rows: Option<DType>,
    routes: Option<RoutesOf<C>>,
    shortcut: Option<Desc<C::Shortcut>>,
    ends: Option<Desc<C::Ends>>,
    last: Option<String>,
    within: Option<String>,
    stops: Vec<u32>,
    declared: Vec<Declaration<C>>,
    runs: Vec<Run>,
    draft: Option<Drafted<C>>,
    /// Layers declared so far: the next is named after them.
    layers: usize,
}

/// A layer that guesses, as a spec declares it ([`Spec::draft`]): how it joins the trunk, the name its tensors are under, its own
/// declarations, the parts it runs, in order, and its last merge's name under its own.
struct Drafted<C: Choices> {
    join: Desc<C::Join>,
    name: Name,
    declared: Vec<Declaration<C>>,
    runs: Vec<Run>,
    last: Option<String>,
}

impl<P: Choices> Spec<P> {
    /// This spec, of choices `C` alike its own: every description moved over unchanged.
    pub fn chosen<C: Alike<P>>(self) -> Spec<C> {
        Spec {
            id: self.id,
            hidden: self.hidden,
            rows: self.rows,
            routes: self.routes,
            shortcut: self.shortcut,
            ends: self.ends,
            last: self.last,
            within: self.within,
            stops: self.stops,
            declared: self.declared.into_iter().map(Declaration::chosen).collect(),
            runs: self.runs,
            draft: self.draft.map(|draft| Drafted {
                join: draft.join,
                name: draft.name,
                declared: draft
                    .declared
                    .into_iter()
                    .map(Declaration::chosen)
                    .collect(),
                runs: draft.runs,
                last: draft.last,
            }),
            layers: self.layers,
        }
    }
}

impl<P: Choices> Declaration<P> {
    /// This declaration, of choices `C` alike its own.
    fn chosen<C: Alike<P>>(self) -> Declaration<C> {
        match self {
            Self::TokenMixer(declared) => Declaration::TokenMixer(declared),
            Self::Feed(declared) => Declaration::Feed(declared),
            Self::Experts(declared) => Declaration::Experts(declared),
            Self::Tokens(declared) => Declaration::Tokens(declared),
            Self::Records(declared) => Declaration::Records(declared),
        }
    }
}

impl<C: Choices> Spec<C> {
    /// A model whose rows are `hidden` wide, with nothing declared yet.
    pub fn new(hidden: usize) -> Self {
        Self {
            id: SpecId::next(),
            hidden,
            rows: None,
            routes: None,
            shortcut: None,
            ends: None,
            last: None,
            within: None,
            stops: Vec::new(),
            declared: Vec::new(),
            runs: Vec::new(),
            draft: None,
            layers: 0,
        }
    }

    /// The type of its rows; by default, the one its embedding is stored in.
    #[must_use]
    pub const fn rows(mut self, dtype: DType) -> Self {
        self.rows = Some(dtype);
        self
    }

    /// How rows are routed to its experts, the same for every part of them: how many each part has, how many a row picks, and the
    /// route's settings.
    #[must_use]
    pub fn routes(mut self, routes: RoutesOf<C>) -> Self {
        self.routes = Some(routes);
        self
    }

    /// How parts join the streams, the same for every part.
    #[must_use]
    pub fn joins(mut self, shortcut: Desc<C::Shortcut>) -> Self {
        self.shortcut = Some(shortcut);
        self
    }

    /// Its ends.
    #[must_use]
    pub fn ends(mut self, ends: Desc<C::Ends>) -> Self {
        self.ends = Some(ends);
        self
    }

    /// The name of the weights by which the streams are merged into the row the head reads.
    #[must_use]
    pub fn last(mut self, name: &str) -> Self {
        self.last = Some(name.into());
        self
    }

    /// The prefix of every name but those from the root ([`Name::root`]), as `model` is many checkpoints'.
    #[must_use]
    pub fn within(mut self, prefix: &str) -> Self {
        self.within = Some(prefix.into());
        self
    }

    /// The tokens that end a reply.
    #[must_use]
    pub fn stops(mut self, tokens: &[u32]) -> Self {
        self.stops = tokens.into();
        self
    }

    /// Its layer that guesses, after the trunk: joined to the trunk as `join` describes, its tensors named under `name`, its layers and
    /// last merge as `draft` declares them. Its declarations are its own, apart from the trunk's; each of its parts runs once, in
    /// order, as it was declared. Its layers are numbered on from the trunk's declared so far, as their experts are in
    /// the store.
    #[must_use]
    pub fn draft(
        mut self,
        join: Desc<C::Join>,
        name: Name,
        draft: impl FnOnce(&mut Drafting<C>),
    ) -> Self {
        let mut drafting = Drafting {
            id: self.id,
            number: self.layers,
            drafted: Drafted {
                join,
                name,
                declared: Vec::new(),
                runs: Vec::new(),
                last: None,
            },
        };
        draft(&mut drafting);
        self.draft = Some(drafting.drafted);
        self
    }

    /// Declares a mixer `piece`, its tensors named `name`, its part entering the streams by `entry`; runs it nowhere yet.
    pub fn declare_token_mixer(
        &mut self,
        piece: Desc<C::TokenMixer>,
        name: &str,
        entry: &str,
    ) -> Handle<TokenMixerOf> {
        let declared = declared(piece, Name::under(name), Some(Name::under(entry)));
        self.declare(Declaration::TokenMixer(declared))
    }

    /// Declares a feed `piece`, its tensors named `name`, its part entering the streams by `entry`; runs it nowhere yet.
    pub fn declare_feed(
        &mut self,
        piece: Desc<C::Feed>,
        name: &str,
        entry: &str,
    ) -> Handle<FeedOf> {
        let declared = declared(piece, Name::under(name), Some(Name::under(entry)));
        self.declare(Declaration::Feed(declared))
    }

    /// Declares routed experts `piece`, their tensors named `name`, their part entering the streams by `entry`, numbered `key` in the
    /// store; runs them nowhere yet. Their records are taken wherever experts are asked for, run or not.
    pub fn declare_experts(
        &mut self,
        piece: Desc<C::Experts>,
        name: Name,
        entry: Name,
        key: u16,
    ) -> Handle<ExpertsOf> {
        self.declare(Declaration::Experts(DeclaredExperts {
            piece,
            name,
            entry: Some(entry),
            key,
            beside: None,
        }))
    }

    /// Declares routed experts `piece` for their records alone, their tensors named `name`, numbered `key` in the store: their records
    /// are taken wherever experts are asked for, as a migration takes them, and a catalog may lack them where `piece` says they are
    /// optional. No part runs them, and the decoder loads nothing of them: no router, no entry into the streams, no feed beside them. A
    /// store may still hold them, as experts its rank owns.
    pub fn declare_records(&mut self, piece: Desc<C::Experts>, name: Name, key: u16) {
        let records = DeclaredRecords { piece, name, key };
        self.declared.push(Declaration::Records(records));
    }

    fn declare<K>(&mut self, declaration: Declaration<C>) -> Handle<K> {
        declare(&mut self.declared, self.id, declaration)
    }

    /// Declares `count` layers, each's parts as `layer` declares them; runs none of them. Layers are numbered on from those declared
    /// before, and the `n`th's names are under `layers.n`.
    pub fn declare_layers(
        &mut self,
        count: usize,
        mut layer: impl FnMut(&mut Layer<'_, C>),
    ) -> Vec<LayerParts> {
        let first = self.layers;
        self.layers += count;
        (first..first + count)
            .map(|n| {
                let mut declaring = Layer {
                    declared: &mut self.declared,
                    id: self.id,
                    number: n,
                    prefix: Name::under(&format!("layers.{n}")),
                    runs: Vec::new(),
                };
                layer(&mut declaring);
                LayerParts(declaring.runs)
            })
            .collect()
    }

    /// Declares `count` layers as [`declare_layers`](Self::declare_layers) does, and runs each once, in order: an ordinary model.
    #[must_use]
    pub fn layers(mut self, count: usize, layer: impl FnMut(&mut Layer<'_, C>)) -> Self {
        let layers = self.declare_layers(count, layer);
        self.runs
            .extend(layers.into_iter().flat_map(|layer| layer.0));
        self
    }

    /// Runs `layers`' parts again, in order, each with the states and values it was declared with: a state of its own is another, and
    /// a named state written again is refused when the spec is resolved. Fails, running none, for a part of another spec's.
    pub fn run(&mut self, layers: &[LayerParts]) -> Result<()> {
        let runs = || layers.iter().flat_map(LayerParts::runs);
        runs().try_for_each(|run| self.check(run.part))?;
        self.runs.extend(runs().cloned());
        Ok(())
    }

    /// Runs `part` once: using `states`, or its states by default if none are given, reading and writing values as `passed` says.
    /// Fails for a part of another spec's.
    pub fn run_part(
        &mut self,
        part: impl Into<PartRef>,
        states: Option<Vec<UsedState>>,
        passed: Passed,
    ) -> Result<()> {
        let part = part.into();
        self.check(part)?;
        self.runs.push(Run {
            part,
            states,
            passed,
        });
        Ok(())
    }

    fn check(&self, part: PartRef) -> Result<()> {
        if part.spec == self.id {
            Ok(())
        } else {
            Err(Error::request(SpecError::Foreign {
                declaration: part.at,
            }))
        }
    }

    /// Its rows' width.
    pub const fn hidden(&self) -> usize {
        self.hidden
    }

    /// How rows are routed to its experts, once said.
    pub const fn routes_of(&self) -> Option<&RoutesOf<C>> {
        self.routes.as_ref()
    }

    /// How parts join the streams, once said.
    pub const fn shortcut(&self) -> Option<&Desc<C::Shortcut>> {
        self.shortcut.as_ref()
    }

    /// Its ends, once said.
    pub const fn ends_of(&self) -> Option<&Desc<C::Ends>> {
        self.ends.as_ref()
    }

    /// The last merge's name, once said.
    pub fn last_name(&self) -> Option<&str> {
        self.last.as_deref()
    }

    /// The prefix of every name but those from the root ([`Name::root`]), once said.
    pub fn prefix(&self) -> Option<&str> {
        self.within.as_deref()
    }

    /// Its declarations, by number: the trunk's, not its layer that guesses'.
    pub fn declarations(&self) -> &[Declaration<C>] {
        &self.declared
    }

    /// The parts it runs, in order: the trunk's.
    pub fn runs(&self) -> &[Run] {
        &self.runs
    }

    /// Its layer that guesses' declarations, by number, if it has one.
    pub fn draft_declarations(&self) -> Option<&[Declaration<C>]> {
        self.draft.as_ref().map(|draft| &draft.declared[..])
    }
}

impl<C: Choices> fmt::Debug for Spec<C> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let draft = (self.draft.as_ref()).map(|draft| (&draft.join, &draft.name, &draft.declared));
        f.debug_struct("Spec")
            .field("hidden", &self.hidden)
            .field("rows", &self.rows)
            .field("routes", &self.routes)
            .field("shortcut", &self.shortcut)
            .field("ends", &self.ends)
            .field("last", &self.last)
            .field("within", &self.within)
            .field("stops", &self.stops)
            .field("declared", &self.declared)
            .field("runs", &self.runs)
            .field("draft", &draft)
            .finish_non_exhaustive()
    }
}

/// `part`, under `under` if it is given.
pub fn joined(under: Option<&str>, part: &str) -> String {
    match under {
        Some(under) => format!("{under}.{part}"),
        None => part.into(),
    }
}

fn declared<D>(piece: D, name: Name, entry: Option<Name>) -> Declared<D> {
    Declared { piece, name, entry }
}

/// `declaration`, pushed onto `declared`, those of spec `id`.
fn declare<C: Choices, K>(
    declared: &mut Vec<Declaration<C>>,
    id: SpecId,
    declaration: Declaration<C>,
) -> Handle<K> {
    let at = u32::try_from(declared.len()).expect("fewer than 2³² declarations");
    declared.push(declaration);
    Handle {
        spec: id,
        at,
        kind: PhantomData,
    }
}

/// A layer that guesses being declared ([`Spec::draft`]): its layers, each run once in order, and its last merge.
pub struct Drafting<C: Choices> {
    id: SpecId,
    /// The number of its next layer.
    number: usize,
    drafted: Drafted<C>,
}

impl<C: Choices> Drafting<C> {
    /// Declares a layer of it, its names under `name` under the layer that guesses', or under the layer that guesses' own if `name` is
    /// empty, its parts as `layer` declares them; runs each once, in order, after those declared before.
    pub fn layer(&mut self, name: &str, layer: impl FnOnce(&mut Layer<'_, C>)) -> &mut Self {
        let drafted = &mut self.drafted;
        let mut declaring = Layer {
            declared: &mut drafted.declared,
            id: self.id,
            number: self.number,
            prefix: drafted.name.part(name),
            runs: Vec::new(),
        };
        layer(&mut declaring);
        drafted.runs.extend(declaring.runs);
        self.number += 1;
        self
    }

    /// The name of the weights by which its streams are merged into the row the head reads, under the layer that guesses'.
    pub fn last(&mut self, name: &str) -> &mut Self {
        self.drafted.last = Some(name.into());
        self
    }
}

/// A layer being declared: each piece named declares its weights under the layer's name, or as the layer's own if its name is empty;
/// [`after`](Self::after) names its part's entry into the streams, and [`uses`](Self::uses) and [`passes`](Self::passes) what its runs
/// use and pass.
pub struct Layer<'s, C: Choices> {
    declared: &'s mut Vec<Declaration<C>>,
    id: SpecId,
    /// Its number among the spec's layers.
    number: usize,
    prefix: Name,
    runs: Vec<Run>,
}

impl<C: Choices> Layer<'_, C> {
    /// Declares a mixer `piece`, its tensors named `name` under the layer's.
    pub fn token_mixer(&mut self, piece: Desc<C::TokenMixer>, name: &str) -> &mut Self {
        let declared = declared(piece, self.prefix.part(name), None);
        self.push::<TokenMixerOf>(Declaration::TokenMixer(declared))
    }

    /// Declares a feed `piece`, its tensors named `name` under the layer's.
    pub fn feed(&mut self, piece: Desc<C::Feed>, name: &str) -> &mut Self {
        let declared = declared(piece, self.prefix.part(name), None);
        self.push::<FeedOf>(Declaration::Feed(declared))
    }

    /// Declares a part `piece` that reads the step's tokens, its tensors named `name` under the layer's. It writes a state of its own
    /// and enters the streams by no weights of its own.
    pub fn tokens(&mut self, piece: Desc<C::Tokens>, name: &str) -> &mut Self {
        let declared = declared(piece, self.prefix.part(name), None);
        self.push::<TokensOf>(Declaration::Tokens(declared))
    }

    /// Declares routed experts `piece`, their tensors named `name` under the layer's, numbered in the store as the layer is.
    ///
    /// # Panics
    ///
    /// For a layer numbered past what a `u16` numbers.
    pub fn experts(&mut self, piece: Desc<C::Experts>, name: &str) -> &mut Self {
        let key = u16::try_from(self.number).expect("fewer than 2¹⁶ layers");
        let declared = DeclaredExperts {
            piece,
            name: self.prefix.part(name),
            entry: None,
            key,
            beside: None,
        };
        self.push::<ExpertsOf>(Declaration::Experts(declared))
    }

    /// Declares a feed `feed` beside the experts declared last, on the same rows, its tensors named `name` under the layer's.
    ///
    /// # Panics
    ///
    /// If the part declared last isn't experts.
    pub fn beside(&mut self, feed: Desc<C::Feed>, name: &str) -> &mut Self {
        let name = self.prefix.part(name);
        let last = self
            .runs
            .last()
            .expect("experts declared before a feed beside them");
        let Declaration::Experts(declared) = &mut self.declared[last.part.at as usize] else {
            panic!("a feed beside a part that isn't experts");
        };
        declared.beside = Some(Beside { feed, name });
        self
    }

    /// Declares `declaration` as the layer's next part.
    fn push<K: Kind>(&mut self, declaration: Declaration<C>) -> &mut Self {
        let handle: Handle<K> = declare(self.declared, self.id, declaration);
        self.runs.push(Run::of(handle.into()));
        self
    }

    /// Names the weights by which the part declared last enters the streams, under the layer's name.
    ///
    /// # Panics
    ///
    /// If no part of the layer is declared yet, or the last reads the step's tokens, which enters them by no weights.
    pub fn after(&mut self, entry: &str) -> &mut Self {
        let last = self.runs.last().expect("a part declared before its entry");
        let entry = Some(self.prefix.child(entry));
        match &mut self.declared[last.part.at as usize] {
            Declaration::TokenMixer(declared) => declared.entry = entry,
            Declaration::Feed(declared) => declared.entry = entry,
            Declaration::Experts(declared) => declared.entry = entry,
            Declaration::Tokens(_) => panic!("a part of tokens enters the streams by no weights"),
            Declaration::Records(_) => unreachable!("a layer runs no records alone"),
        }
        self
    }

    /// Names the states that the part declared last uses, in order: a mixer's alone, which by default writes one of its own.
    ///
    /// # Panics
    ///
    /// If no part of the layer is declared yet.
    pub fn uses(&mut self, states: impl IntoIterator<Item = UsedState>) -> &mut Self {
        let last = self
            .runs
            .last_mut()
            .expect("a part declared before its uses");
        last.states = Some(states.into_iter().collect());
        self
    }

    /// Names the values of the step that the part declared last reads and writes: a mixer's alone.
    ///
    /// # Panics
    ///
    /// If no part of the layer is declared yet.
    pub fn passes(&mut self, passed: Passed) -> &mut Self {
        let last = self
            .runs
            .last_mut()
            .expect("a part declared before what it passes");
        last.passed = passed;
        self
    }
}
