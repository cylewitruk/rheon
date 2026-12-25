//! Loading a resolved spec onto a backend: each declaration's weights once, each state's settings, the ends and the last merge.
//!
//! Each slot has a trait that a piece's description implements for the running piece it makes.

use std::{
    any::Any,
    cell::{Cell, RefCell},
    convert::Infallible,
    ops::Range,
    ptr,
    rc::Rc,
    sync::Arc,
};

use rheon_core::{
    Backend, DType, Error, HostMatrix as _, QuantFormat, Result, TableRows, TensorSource,
    ir::{Effect, StateUse},
};
use rheon_devices::{Devices, DevicesError, Opens, VisitDevices, Works};
use rheon_layers::{
    attn::{
        Attend, AttendParams, AttendPicked, ExpandBlocks, Frequencies, PickBest, PoolKeys,
        PooledIndex, RectifiedScores, Rotate, Softmax, sources::All,
    },
    base::{
        BiasedLinear, CopyRows, Elementwise, Embedding, Linear, Product, RmsNorm, RmsNormOnce,
        load::{Loader, check_matrix, row_type, u32s},
    },
    ffn::{SwigluParams, SwigluWeights},
    residual::{
        GatedParams, GatedStreams, GatedWeights as StreamWeights, HyperConnections, HyperParams,
        HyperWeights, Plain, PlainParams, PlainWeights, ResidualKind,
    },
    ssm::{self, GatedDeltaParams, GatedDeltaWeights},
};
use rheon_mixers::{
    Attention, AttentionParams, AttentionWeights, Either, GatedDelta, GatedDeltaLayer,
    GatedGrouped, GatedGroupedWeights, Grouped, GroupedWeights, HeadNorms, Indexed, IndexedParams,
    IndexedWeights, Keys, NoNorms, NoRotation, Or, PartialRotary, Reading, RmsHeads,
    RmsHeadsWeights, Rotary, Rotation, TokenMixer, one_use,
};
use rheon_states::{PooledParams, Recurrent, RecurrentParams, Rows, State};
use rheon_topology::{DeviceId, DeviceRef};

use super::{
    AttentionSpec, Choices, ConcatJoinSpec, Declaration, Desc, DescribesShortcut, GatedDeltaSpec,
    GatedGroupedSpec, GatedSpec, GatedStreamsSpec, GroupedSpec, HyperSpec, IndexedSpec, LoadTokens,
    Name, Named, NamedJoin, NamedShortcut, NormWeight, OpenTables, PlainSpec, Resolved,
    RmsHeadsSpec, ScaledSpec, StreamJoinSpec, TableSpec, TokenPartOf, joined,
};
use crate::{
    Apart, ConcatJoin, ConcatJoinParams, ConcatJoinWeights, DraftJoin, Embeds, Ends, Feed, Gated,
    GatedWeights, Halves, JoinKind, Layout, Never, NoDraft, NoFeed, Scaled, ScaledParams,
    ScaledWeights, Scores, StateBeside as _, StreamJoin, StreamJoinParams, StreamJoinWeights,
    Table, TableParams, TableWeights, TokenPart, Work, ends::check_logits,
};

/// State layout and operands of a layer loaded from a spec.
#[derive(Debug, thiserror::Error)]
pub enum LayerLoadError {
    /// The state index lies outside the declared range.
    #[error("state {state} isn't of {numbered:?}")]
    State {
        /// State identifier.
        state: u16,
        /// State range.
        numbered: Range<usize>,
    },
    /// The writer count differs from the mixer state count.
    #[error("a run that writes {writes} states, of a mixer that keeps {expected}")]
    Writes {
        /// Number of states written.
        writes: usize,
        /// Required value.
        expected: usize,
    },
    /// A layer reads a state that a layer on another device keeps.
    #[error(
        "layer {reader} runs on {here} and reads a state of layer {writer}, which keeps it on {there}"
    )]
    Device {
        /// The layer that reads.
        reader: String,
        /// Where it runs.
        here: String,
        /// The layer that writes.
        writer: String,
        /// Where that runs.
        there: String,
    },
    /// The state has no settings.
    #[error("no settings of state {state}")]
    MissingState {
        /// State identifier.
        state: usize,
    },
    /// The part has no entry name.
    #[error("a part without its entry's name")]
    Entry,
    /// Key projections and state writes disagree.
    #[error("attention with own keys {keyed}, writing {writes} states")]
    Keys {
        /// Whether the layer provides keys.
        keyed: bool,
        /// Number of states written.
        writes: usize,
    },
    /// An index must write its own state.
    #[error("an index that doesn't write its state")]
    IndexWrite,
    /// Index dimensions overflow.
    #[error("an index of {index:?}")]
    Index {
        /// Pooled index settings.
        index: PooledIndex,
    },
    /// Gated attention dimensions overflow.
    #[error("gated attention of {attend:?}")]
    Gate {
        /// Attention settings.
        attend: AttendParams,
    },
    /// A rotation exceeds its head width.
    #[error("heads of width {key} that rotate {dim}")]
    Rotation {
        /// Head width.
        key: usize,
        /// Rotated channels.
        dim: usize,
    },
    /// The rotated channels do not fit the head.
    #[error("heads of width {key} of which {dim} turn")]
    Channels {
        /// Head width.
        key: usize,
        /// Rotated channels.
        dim: usize,
    },
    /// A feed-forward layer has no intermediate width.
    #[error("a feed of no width between its products")]
    EmptyFeed,
    /// Delta attention must write its own state.
    #[error("gated delta attention that doesn't write its own state")]
    DeltaWrite,
    /// Stream dimensions overflow.
    #[error("{streams} streams of {hidden}")]
    Streams {
        /// Stream layout.
        streams: usize,
        /// Hidden width.
        hidden: usize,
    },
    /// The vocabulary is empty.
    #[error("ends of no tokens")]
    EmptyTable,
    /// The two halves of the ends are of different vocabularies.
    #[error("an embedding of {embedding} tokens and a head of {head}")]
    Vocab {
        /// Tokens that have a row.
        embedding: usize,
        /// Tokens that are scored.
        head: usize,
    },
}

/// Where a spec loads: on the backend that its model runs on, and, for pieces that name other devices of the host, on those open beside it.
///
/// ```
/// use std::sync::Arc;
///
/// use rheon_backend_cpu::Backend;
/// use rheon_decoder::spec::LoadOn;
/// use rheon_devices::Devices;
///
/// let backend = Arc::new(Backend::new());
/// let alone = LoadOn::from(Arc::clone(&backend));
///
/// let devices = Devices::new();
/// let beside = LoadOn::from(backend).beside(&devices);
/// ```
pub struct LoadOn<'a, B> {
    /// The backend.
    pub backend: Arc<B>,
    devices: Option<&'a Devices>,
}

/// On it alone.
impl<B> From<Arc<B>> for LoadOn<'_, B> {
    fn from(backend: Arc<B>) -> Self {
        Self {
            backend,
            devices: None,
        }
    }
}

impl<B> LoadOn<'_, B> {
    /// And on those that `devices` has open.
    #[must_use]
    pub fn beside(self, devices: &Devices) -> LoadOn<'_, B> {
        LoadOn {
            backend: self.backend,
            devices: Some(devices),
        }
    }
}

/// What loading has at hand: what reads tensors onto the backend, the model's row type and width, and what several parts read, made
/// once: rotation tables, and arrays of ids; and the other devices of the host that pieces [name](Named::devices).
pub struct LoadCx<'a, B: Backend, Q, T> {
    /// What reads tensors.
    pub loader: Loader<'a, B, Q, T>,
    /// The rows' type.
    pub dtype: DType,
    /// The rows' width.
    pub hidden: usize,
    /// The loader's backend, and the devices that are open beside it, if any are given.
    host: Option<(&'a Arc<B>, &'a Devices)>,
    made: Rc<RefCell<Made<B>>>,
    /// The same of each backend of the load, by where that is in memory, whichever parts it is for.
    everywhere: Rc<Shared<*const ()>>,
    ways: Rc<Ways>,
}

/// What several parts on one device read.
struct Made<B: Backend> {
    tables: Vec<(Frequencies, Arc<B::Buffer>)>,
    ids: Vec<Uploaded<[u32], B>>,
}

impl<B: Backend> Default for Made<B> {
    fn default() -> Self {
        Self {
            tables: Vec::new(),
            ids: Vec::new(),
        }
    }
}

/// An array on the host, and its upload.
type Uploaded<T, B> = (Arc<T>, Arc<<B as Backend>::Buffer>);

/// Something for each of several backends or devices, `K`, its type its backend's.
type Shared<K> = RefCell<Vec<(K, Box<dyn Any>)>>;

/// What leads from the parts loaded in one place to other devices, and the same of the parts that are loaded there from it. A part
/// within a part elsewhere has ways of its own: its work is recorded within that part's, which may not wait for itself.
#[derive(Default)]
struct Ways {
    to: Shared<DeviceId>,
    beyond: Shared<DeviceId>,
}

/// What `all` has of type `V` for `key`.
fn held<K: PartialEq, V: Clone + 'static>(all: &Shared<K>, key: &K) -> Option<V> {
    let all = all.borrow();
    let mut own = all.iter().filter(|(of, _)| of == key);
    own.find_map(|(_, value)| value.downcast_ref::<V>().cloned())
}

/// Has `all` have `value` for `key`.
fn hold<K, V: 'static>(all: &Shared<K>, key: K, value: V) {
    all.borrow_mut().push((key, Box::new(value)));
}

/// The same, made if there is none yet.
fn shared<K: PartialEq + Clone, V: Clone + Default + 'static>(all: &Shared<K>, key: &K) -> V {
    held(all, key).unwrap_or_else(|| {
        let made = V::default();
        hold(all, key.clone(), made.clone());
        made
    })
}

/// Where `backend` is, which tells it from the others of a load.
const fn place<B>(backend: &B) -> *const () {
    ptr::from_ref(backend).cast()
}

impl<'a, B: Backend, Q, T> LoadCx<'a, B, Q, T> {
    /// What reads tensors by `loader` for rows of `dtype`, `hidden` wide, nothing shared made yet.
    pub fn new(loader: Loader<'a, B, Q, T>, dtype: DType, hidden: usize) -> Self {
        let everywhere = Rc::default();
        Self {
            loader,
            dtype,
            hidden,
            host: None,
            made: shared(&everywhere, &place(loader.backend)),
            everywhere,
            ways: Rc::default(),
        }
    }

    /// The same, for pieces that name other devices of the host: those that are open beside the loader's backend, which `on` has too.
    #[must_use]
    pub fn beside(mut self, on: &'a LoadOn<'_, B>) -> Self {
        self.host = on.devices.map(|devices| (&on.backend, devices));
        self
    }

    /// The array `ids` uploaded, `u32`: on the first ask in a load, shared after by every ask with the same `Arc`.
    pub fn ids(&mut self, ids: &Arc<[u32]>) -> Result<Arc<B::Buffer>> {
        let mut made = self.made.borrow_mut();
        if let Some((_, uploaded)) = made.ids.iter().find(|(own, _)| Arc::ptr_eq(own, ids)) {
            return Ok(Arc::clone(uploaded));
        }
        let uploaded = Arc::new(u32s(self.loader.backend, ids)?);
        made.ids.push((Arc::clone(ids), Arc::clone(&uploaded)));
        Ok(uploaded)
    }

    /// The loader's backend, and the devices open beside it. Fails without any, for `device`.
    fn host(&self, device: &DeviceId) -> Result<(&'a Arc<B>, &'a Devices)> {
        let closed = || Error::request(DevicesError::Closed(device.name()));
        self.host.ok_or_else(closed)
    }

    /// The backend of `device`. Fails unless it is open.
    pub fn backend<D: Opens>(&self, device: &DeviceRef<D>) -> Result<Arc<D::Backend>> {
        self.host(device.id())?.1.get(device)
    }

    /// Has `load` load a part on `device`, from the same tensors. What several parts there read is made once there.
    pub fn on<D: Opens, R>(
        &self,
        device: &DeviceRef<D>,
        load: impl FnOnce(&mut LoadCx<'_, D::Backend, Q, T>) -> Result<R>,
    ) -> Result<R> {
        let id = device.id();
        let (_, devices) = self.host(id)?;
        let backend = devices.get(device)?;

        let loader = Loader {
            backend: &*backend,
            format: self.loader.format,
            source: self.loader.source,
        };
        load(&mut LoadCx {
            loader,
            dtype: self.dtype,
            hidden: self.hidden,
            host: Some((&backend, devices)),
            made: shared(&self.everywhere, &place(&*backend)),
            everywhere: Rc::clone(&self.everywhere),
            ways: shared(&self.ways.beyond, id),
        })
    }

    /// What leads from this backend to `device` for the parts loaded here: what `make` makes of both backends on the first ask, shared
    /// after. It ends before the devices do.
    pub fn way<D: Opens, W: Works>(
        &self,
        device: &DeviceRef<D>,
        make: impl FnOnce(&Arc<B>, Arc<D::Backend>) -> Result<W>,
    ) -> Result<Arc<W>> {
        let id = device.id();
        let (here, devices) = self.host(id)?;
        if let Some(way) = held(&self.ways.to, id) {
            return Ok(way);
        }
        let way = Arc::new(make(here, devices.get(device)?)?);
        devices.ends(id, Arc::clone(&way));
        // `make` may have asked for the same, which is there then.
        if let Some(way) = held(&self.ways.to, id) {
            return Ok(way);
        }
        hold(&self.ways.to, id.clone(), Arc::clone(&way));
        Ok(way)
    }
}

impl<B: Linear<Q>, Q: QuantFormat, T: TensorSource> LoadCx<'_, B, Q, T> {
    /// The rotation table of `frequencies`: made on the first ask in a load, shared after.
    pub fn table(&mut self, frequencies: &Frequencies) -> Result<Arc<B::Buffer>> {
        let mut made = self.made.borrow_mut();
        if let Some((_, table)) = made.tables.iter().find(|(own, _)| own == frequencies) {
            return Ok(Arc::clone(table));
        }
        let table = Arc::new(self.loader.f32s(&frequencies.table())?);
        made.tables.push((*frequencies, Arc::clone(&table)));
        Ok(table)
    }
}

/// The settings of a state that mixer `M` keeps.
pub type StateParamsOf<M, B, Q> = <<M as TokenMixer<B, Q>>::State as State<B>>::Params;

/// What the mixers of a model of choices `C` keep on `B` with weights in format `Q`.
type MixerState<C, B, Q> = <<C as Choices>::TokenMixer as TokenMixer<B, Q>>::State;

/// The states of a model of choices `C` on `B` with weights in format `Q`, its token parts' tables of rows `H`: its mixer's, or either
/// that or its token parts'.
pub type SpecState<C, B, Q, H> =
    <TokenPartOf<C, H> as TokenPart<B, Q>>::Beside<MixerState<C, B, Q>>;

/// Their settings.
type SpecStateParams<C, B, Q, H> = <SpecState<C, B, Q, H> as State<B>>::Params;

/// The settings and weights of the token part that choices `C` run on `B` with weights in `Q`, of rows `H` that the host gathers.
type TokensLoaded<C, B, Q, H> = (
    <TokenPartOf<C, H> as TokenPart<B, Q>>::Params,
    <TokenPartOf<C, H> as TokenPart<B, Q>>::Weights,
);

/// How a mixer's description loads mixer `M`.
#[diagnostic::on_unimplemented(
    message = "`{Self}` can't load `{M}` on `{B}` with weights in format `{Q}`",
    label = "this doesn't implement `LoadTokenMixer<{B}, {Q}, {M}>`"
)]
pub trait LoadTokenMixer<B: Backend, Q: QuantFormat, M: TokenMixer<B, Q>>: Named {
    /// The settings of each state that a run of it writes, in the order of `uses`, its states: none, one or several. Fails unless it
    /// writes as many as it keeps.
    fn states<T: TensorSource>(
        &self,
        cx: &LoadCx<'_, B, Q, T>,
        uses: &[StateUse],
    ) -> Result<Vec<StateParamsOf<M, B, Q>>>;

    /// Its settings and weights, its tensors named under `name`.
    fn load<T: TensorSource>(
        &self,
        cx: &mut LoadCx<'_, B, Q, T>,
        name: &str,
    ) -> Result<(M::Params, M::Weights)>;
}

/// How a feed's description loads feed `F`.
#[diagnostic::on_unimplemented(
    message = "`{Self}` can't load `{F}` on `{B}` with weights in format `{Q}`",
    label = "this doesn't implement `LoadFeed<{B}, {Q}, {F}>`"
)]
pub trait LoadFeed<B: Backend, Q: QuantFormat, F: Feed<B, Q>>: Named {
    /// Its settings and weights, its tensors named under `name`.
    fn load<T: TensorSource>(
        &self,
        cx: &mut LoadCx<'_, B, Q, T>,
        name: &str,
    ) -> Result<(F::Params, F::Weights)>;
}

/// How a shortcut's description loads residuals of kind `K`.
#[diagnostic::on_unimplemented(
    message = "`{Self}` can't load residuals of kind `{K}` on `{B}`",
    label = "this doesn't implement `LoadShortcut<{B}, {Q}, {K}>`"
)]
pub trait LoadShortcut<B: Backend, Q: QuantFormat, K: ResidualKind>: DescribesShortcut<K> {
    /// The weights by which a part enters the streams, named `name`.
    fn entry<T: TensorSource>(
        &self,
        cx: &mut LoadCx<'_, B, Q, T>,
        name: &str,
    ) -> Result<K::Weights<B>>;

    /// The weights of the last merge, named `name`.
    fn last<T: TensorSource>(&self, cx: &mut LoadCx<'_, B, Q, T>, name: &str)
    -> Result<K::Last<B>>;
}

/// How the residual of the layer that guesses joins its streams, of choices `C`: as its join says
/// ([`JoinKind::Shortcut`]), over the trunk's.
pub type DraftKind<C> = <<C as Choices>::Join as JoinKind>::Shortcut<<C as Choices>::Shortcut>;

/// The residual of the layer that guesses that join `J` gives a trunk joined as `K` is.
type JoinedKind<J, K> = <J as JoinKind>::Shortcut<K>;

/// How a join's description loads join `J` of a layer that guesses.
#[diagnostic::on_unimplemented(
    message = "`{Self}` can't load the join `{J}` on `{B}` with weights in format `{Q}`",
    label = "this doesn't implement `LoadJoin<{B}, {Q}, {J}>`"
)]
pub trait LoadJoin<B: Backend, Q: QuantFormat, J: DraftJoin<B, Q>>: Named {
    /// Its settings and weights, its tensors named under `name`, the layer that guesses'.
    fn load<T: TensorSource>(
        &self,
        cx: &mut LoadCx<'_, B, Q, T>,
        name: &str,
    ) -> Result<(J::Params, J::Weights)>;
}

/// How a join's description loads the residual of a layer that guesses over a trunk joined as `K`, as join `J` has it
/// ([`JoinKind::Shortcut`]), on the backend that the layer's parts join on: by the trunk's description, handed in, or by its own.
#[diagnostic::on_unimplemented(
    message = "`{Self}` can't load the residual that join `{J}` has over residuals of kind `{K}` on `{B}`",
    label = "this doesn't implement `LoadJoinShortcut<{B}, {Q}, {J}, {K}>`"
)]
pub trait LoadJoinShortcut<B: Backend, Q: QuantFormat, J: JoinKind, K: ResidualKind>:
    NamedJoin
{
    /// The settings of its residual, of a trunk that `trunk` describes, for rows of `dtype` and `hidden`.
    fn params<D: LoadShortcut<B, Q, K>>(
        &self,
        trunk: &D,
        dtype: DType,
        hidden: usize,
    ) -> <JoinedKind<J, K> as ResidualKind>::Params;

    /// The weights by which a part of the layer that guesses enters its streams, named `name`, of a trunk that `trunk` describes.
    fn entry<D: LoadShortcut<B, Q, K>, T: TensorSource>(
        &self,
        trunk: &D,
        cx: &mut LoadCx<'_, B, Q, T>,
        name: &str,
    ) -> Result<<JoinedKind<J, K> as ResidualKind>::Weights<B>>;

    /// The weights of its last merge, named `name`, of a trunk that `trunk` describes.
    fn last<D: LoadShortcut<B, Q, K>, T: TensorSource>(
        &self,
        trunk: &D,
        cx: &mut LoadCx<'_, B, Q, T>,
        name: &str,
    ) -> Result<<JoinedKind<J, K> as ResidualKind>::Last<B>>;
}

/// What a description of ends is asked about: one that describes both may be used for either alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WhichEnds {
    /// The two, as one piece.
    Both,
    /// What makes the rows of tokens.
    Embedding,
    /// What scores rows.
    Head,
}

/// What an ends' description, or one of a half of them, says apart from any backend: its vocabulary, the rows that it fits, and their type
/// where the spec doesn't say it, as its tables are stored. Asked of one half, it says nothing of what that half doesn't read.
pub trait DescribesEnds: Named {
    /// Tokens in its vocabulary.
    fn vocab(&self) -> usize;

    /// Fails unless the settings of `which` fit rows of `dtype`: asked before anything is loaded.
    fn check(&self, which: WhichEnds, dtype: DType) -> Result<()>;

    /// The names that `which` may read, under `under`, as [`Named::names`] says them of both.
    fn names_of(&self, which: WhichEnds, under: Option<&str>) -> Vec<String>;

    /// The type that `format` reads the first table of `which` that `source` holds in, `hidden` wide, under `prefix`; none if it holds
    /// none of them.
    fn stored_rows<Q: QuantFormat>(
        &self,
        which: WhichEnds,
        format: &Q,
        source: &impl TensorSource,
        prefix: Option<&str>,
        hidden: usize,
    ) -> Result<Option<DType>>;
}

/// How an ends' description loads ends `E`.
#[diagnostic::on_unimplemented(
    message = "`{Self}` can't load `{E}` on `{B}` with weights in format `{Q}`",
    label = "this doesn't implement `LoadEnds<{B}, {Q}, {E}>`"
)]
pub trait LoadEnds<B: Backend, Q: QuantFormat, E: Ends<B, Q>>: DescribesEnds {
    /// Its settings and weights, its names under `prefix`.
    fn load<T: TensorSource>(
        &self,
        cx: &mut LoadCx<'_, B, Q, T>,
        prefix: Option<&str>,
    ) -> Result<(E::Params, E::Weights)>;
}

/// How a description loads `E`, what makes the rows of tokens.
#[diagnostic::on_unimplemented(
    message = "`{Self}` can't load the embedding `{E}` on `{B}` with weights in format `{Q}`",
    label = "this doesn't implement `LoadEmbeds<{B}, {Q}, {E}>`"
)]
pub trait LoadEmbeds<B: Backend, Q: QuantFormat, E: Embeds<B, Q>>: DescribesEnds {
    /// Its settings and weights alone, its names under `prefix`.
    fn load<T: TensorSource>(
        &self,
        cx: &mut LoadCx<'_, B, Q, T>,
        prefix: Option<&str>,
    ) -> Result<(E::Params, E::Weights)>;
}

/// How a description loads `H`, what scores rows.
#[diagnostic::on_unimplemented(
    message = "`{Self}` can't load the head `{H}` on `{B}` with weights in format `{Q}`",
    label = "this doesn't implement `LoadScores<{B}, {Q}, {H}>`"
)]
pub trait LoadScores<B: Backend, Q: QuantFormat, H: Scores<B, Q>>: DescribesEnds {
    /// Its settings and weights alone, its names under `prefix`.
    fn load<T: TensorSource>(
        &self,
        cx: &mut LoadCx<'_, B, Q, T>,
        prefix: Option<&str>,
    ) -> Result<(H::Params, H::Weights)>;
}

/// A rotation's description, which makes rotation `R` for heads of keys `key` wide.
#[diagnostic::on_unimplemented(
    message = "`{Self}` can't load rotation `{R}` on `{B}` with weights in format `{Q}`",
    label = "this doesn't implement `LoadRotation<{B}, {Q}, {R}>`"
)]
pub trait LoadRotation<B: Backend, Q: QuantFormat, R: Rotation<B>>: Named {
    /// Fails unless it turns keys `key` wide.
    fn check(&self, key: usize) -> Result<()>;

    /// Its settings and weights, its tensors named under `name`, its attention's.
    fn load<T: TensorSource>(
        &self,
        cx: &mut LoadCx<'_, B, Q, T>,
        name: &str,
    ) -> Result<(R::Params, R::Weights)>;
}

/// How attention's keys' description loads keys `K`.
#[diagnostic::on_unimplemented(
    message = "`{Self}` can't load keys `{K}` on `{B}` with weights in format `{Q}`",
    label = "this doesn't implement `LoadKeys<{B}, {Q}, {K}>`"
)]
pub trait LoadKeys<B: Backend, Q: QuantFormat, K: Keys<B, Q>>: Named {
    /// Whether a layer makes keys and values of its own, or only reads another layer's.
    fn keyed(&self) -> bool;

    /// Its weights, for heads `attend`, its tensors named under `name`, its attention's.
    fn load<T: TensorSource>(
        &self,
        cx: &mut LoadCx<'_, B, Q, T>,
        attend: &AttendParams,
        name: &str,
    ) -> Result<K::Weights>;
}

/// How the description of attention's reading loads reading `A`.
///
/// A description loads its own reading, not another:
///
/// ```compile_fail,E0277
/// use rheon_backend_cpu::Backend;
/// use rheon_core::Dense;
/// use rheon_decoder::spec::{IndexedSpec, LoadReading};
/// use rheon_layers::attn::sources::All;
///
/// fn loads<D: LoadReading<Backend, Dense, All>>() {}
///
/// loads::<IndexedSpec>();
/// ```
#[diagnostic::on_unimplemented(
    message = "`{Self}` can't load reading `{A}` on `{B}` with weights in format `{Q}`",
    label = "this doesn't implement `LoadReading<{B}, {Q}, {A}>`"
)]
pub trait LoadReading<B: Backend, Q: QuantFormat, A: Reading<B, Q>>: Named {
    /// The settings of each state that a run of heads `attend` writes, of the keys' settings `keys`, in the order of `uses`, its
    /// states. Fails for uses that it can't keep.
    fn states<K: State<B>>(
        &self,
        attend: &AttendParams,
        keys: K::Params,
        uses: &[StateUse],
    ) -> Result<Vec<<A::State<K> as State<B>>::Params>>;

    /// Its settings and weights, for heads `attend`, its tensors named under `name`, its attention's.
    fn load<T: TensorSource>(
        &self,
        cx: &mut LoadCx<'_, B, Q, T>,
        attend: &AttendParams,
        name: &str,
    ) -> Result<(A::Params, A::Weights)>;
}

/// How the description of attention's norms of heads loads norms `N`.
#[diagnostic::on_unimplemented(
    message = "`{Self}` can't load norms of heads `{N}` on `{B}` with weights in format `{Q}`",
    label = "this doesn't implement `LoadHeadNorms<{B}, {Q}, {N}>`"
)]
pub trait LoadHeadNorms<B: Backend, Q: QuantFormat, N: HeadNorms<B>>: Named {
    /// Its settings and weights, for heads `attend`, its tensors named under `name`, its attention's.
    fn load<T: TensorSource>(
        &self,
        cx: &mut LoadCx<'_, B, Q, T>,
        attend: &AttendParams,
        name: &str,
    ) -> Result<(N::Params, N::Weights)>;
}

/// The settings and weights of ends `E`.
pub type EndsOf<E, B, Q> = (<E as Ends<B, Q>>::Params, <E as Ends<B, Q>>::Weights);

/// The settings and weights of a declaration, and the weights by which its part enters streams joined as `K`, the trunk's by default;
/// of a token part's tables, rows `H` that the host gathers.
pub enum LoadedDeclaration<
    C: Choices,
    B: Backend,
    Q: QuantFormat,
    H: TableRows = Infallible,
    K: ResidualKind = <C as Choices>::Shortcut,
> where
    C::TokenMixer: TokenMixer<B, Q>,
    C::Feed: Feed<B, Q>,
    TokenPartOf<C, H>: TokenPart<B, Q>,
{
    /// A mixer's.
    TokenMixer(
        <C::TokenMixer as TokenMixer<B, Q>>::Params,
        <C::TokenMixer as TokenMixer<B, Q>>::Weights,
        K::Weights<B>,
    ),
    /// A feed's.
    Feed(
        <C::Feed as Feed<B, Q>>::Params,
        <C::Feed as Feed<B, Q>>::Weights,
        K::Weights<B>,
    ),
    /// Routed experts': the feed beside them, if they have one; their routers and records are their part's.
    Experts(Option<FeedOf<C::Feed, B, Q>>, K::Weights<B>),
    /// A token part's, and whether the host gathers its tables' rows.
    Tokens(TokensLoaded<C, B, Q, H>, bool),
    /// Nothing, of experts declared for their records alone: it keeps their place among the declarations.
    Records,
}

/// The settings and weights of feed `F`.
pub type FeedOf<F, B, Q> = (<F as Feed<B, Q>>::Params, <F as Feed<B, Q>>::Weights);

/// A spec loaded: each declaration's weights once, each state's settings, the residual's, the ends and the last merge; its token parts'
/// tables in memory or of rows `H` that the host gathers.
pub struct LoadedSpec<C: Choices, B: Backend, Q: QuantFormat, H: TableRows = Infallible>
where
    C::TokenMixer: TokenMixer<B, Q>,
    C::Feed: Feed<B, Q>,
    C::Shortcut: ResidualKind,
    C::Ends: Ends<B, Q>,
    C::Join: DraftJoin<B, Q>,
    TokenPartOf<C, H>: TokenPart<B, Q>,
{
    /// The rows' type.
    pub dtype: DType,
    /// Each state's settings, by number.
    pub states: Vec<SpecStateParams<C, B, Q, H>>,
    /// Each declaration's, by number.
    pub declarations: Vec<LoadedDeclaration<C, B, Q, H>>,
    /// How parts join the streams.
    pub shortcut: <C::Shortcut as ResidualKind>::Params,
    /// The last merge's weights.
    pub last: <C::Shortcut as ResidualKind>::Last<B>,
    /// The ends.
    pub ends: EndsOf<C::Ends, B, Q>,
    /// The layer that guesses, if the spec has one.
    pub draft: Option<LoadedDraftSpec<C, B, Q, H>>,
}

/// A declaration of a layer that guesses, loaded, its part entering its streams as its join says.
type DraftDeclaration<C, B, Q, H> = LoadedDeclaration<C, B, Q, H, DraftKind<C>>;

/// The settings and weights of join `J`.
type JoinOf<J, B, Q> = (
    <J as DraftJoin<B, Q>>::Params,
    <J as DraftJoin<B, Q>>::Weights,
);

/// A spec's layer that guesses, loaded: the settings of each of its states, after the trunk's, each of its declarations' weights, its
/// residual's settings, its join and its last merge.
pub struct LoadedDraftSpec<C: Choices, B: Backend, Q: QuantFormat, H: TableRows = Infallible>
where
    C::TokenMixer: TokenMixer<B, Q>,
    C::Feed: Feed<B, Q>,
    C::Shortcut: ResidualKind,
    C::Join: DraftJoin<B, Q>,
    TokenPartOf<C, H>: TokenPart<B, Q>,
{
    /// Each of its states' settings, in order: the waiting row's isn't among them.
    pub states: Vec<SpecStateParams<C, B, Q, H>>,
    /// Each of its declarations', by number.
    pub declarations: Vec<DraftDeclaration<C, B, Q, H>>,
    /// How its parts join its streams.
    pub shortcut: <DraftKind<C> as ResidualKind>::Params,
    /// Its join.
    pub join: JoinOf<C::Join, B, Q>,
    /// Its last merge's weights.
    pub last: <DraftKind<C> as ResidualKind>::Last<B>,
}

/// Loads `resolved` from `source`, whose matrices `format` stores, `on` a backend: each declaration once, however many parts run it, its
/// layer that guesses' too; a token part's tables' rows those `open` opens, else read into memory. The devices that its pieces
/// [name](Named::devices) have to be open beside it.
pub fn load<C, B, Q, T, O>(
    resolved: &Resolved<C>,
    on: &LoadOn<'_, B>,
    format: &Q,
    source: &T,
    open: &O,
) -> Result<LoadedSpec<C, B, Q, O::Rows>>
where
    C: Choices,
    B: Linear<Q>,
    Q: QuantFormat,
    T: TensorSource,
    O: OpenTables,
    C::TokenMixer: TokenMixer<B, Q>,
    C::Feed: Feed<B, Q>,
    C::Shortcut: ResidualKind,
    C::Ends: Ends<B, Q>,
    C::Join: DraftJoin<B, Q>,
    TokenPartOf<C, O::Rows>: TokenPart<B, Q>,
    Desc<C::TokenMixer>: LoadTokenMixer<B, Q, C::TokenMixer>,
    Desc<C::Feed>: LoadFeed<B, Q, C::Feed>,
    Desc<C::Tokens>: LoadTokens<B, Q, TokenPartOf<C, O::Rows>, O::Rows>,
    Desc<C::Shortcut>: LoadShortcut<B, Q, C::Shortcut>,
    Desc<C::Ends>: LoadEnds<B, Q, C::Ends>,
    Desc<C::Join>: LoadJoin<B, Q, C::Join> + LoadJoinShortcut<B, Q, C::Join, C::Shortcut>,
{
    let (hidden, prefix) = (resolved.hidden(), resolved.within());
    let dtype = resolved.row_type(format, source)?;
    resolved.ends().check(WhichEnds::Both, dtype)?;
    let reads = Loader {
        backend: &*on.backend,
        format,
        source,
    };
    let mut cx = LoadCx::new(reads, dtype, hidden).beside(on);
    let shortcut = resolved.shortcut();

    // Each state's settings, as the part that writes it says, and each declaration once.
    let runs = (
        resolved.layout(),
        resolved.declared(),
        resolved.declarations(),
    );
    let states = states_of::<C, B, Q, T, O>(&cx, runs, 0..resolved.writers().len())?;
    let mut declarations = Vec::with_capacity(resolved.declarations().len());
    for declaration in resolved.declarations() {
        let entry = |cx: &mut LoadCx<'_, B, Q, T>, name: &str| shortcut.entry(cx, name);
        declarations.push(declared(declaration, &mut cx, prefix, open, entry)?);
    }
    let last = shortcut.last(&mut cx, &resolved.last())?;
    let ends = resolved.ends().load(&mut cx, prefix)?;

    // The layer that guesses: its states after the trunk's, its declarations' entries as its join says.
    let draft = match resolved.draft() {
        Some(draft) => {
            let (layout, join) = (draft.layout(), draft.join());
            let runs = (&layout.parts, draft.declared(), draft.declarations());
            let numbered = states.len()..usize::from(layout.waiting);
            let states = states_of::<C, B, Q, T, O>(&cx, runs, numbered)?;
            let mut declarations = Vec::with_capacity(draft.declarations().len());
            for declaration in draft.declarations() {
                let entry =
                    |cx: &mut LoadCx<'_, B, Q, T>, name: &str| join.entry(shortcut, cx, name);
                declarations.push(declared(declaration, &mut cx, prefix, open, entry)?);
            }
            Some(LoadedDraftSpec {
                states,
                declarations,
                shortcut: join.params(shortcut, dtype, hidden),
                join: join.load(&mut cx, &draft.name(prefix))?,
                last: join.last(shortcut, &mut cx, &draft.last(prefix))?,
            })
        }
        None => None,
    };
    Ok(LoadedSpec {
        dtype,
        states,
        declarations,
        shortcut: shortcut.params(dtype, hidden),
        last,
        ends,
        draft,
    })
}

/// The settings of the states numbered `numbered`, in order, as the parts of `layout` that write them say, each running its declaration
/// of `declarations` as `declared` says.
#[expect(clippy::type_complexity, reason = "the settings of a model's states")]
fn states_of<C, B, Q, T, O>(
    cx: &LoadCx<'_, B, Q, T>,
    (layout, declared, declarations): (&Layout, &[u32], &[Declaration<C>]),
    numbered: Range<usize>,
) -> Result<Vec<SpecStateParams<C, B, Q, O::Rows>>>
where
    C: Choices,
    B: Backend,
    Q: QuantFormat,
    T: TensorSource,
    O: OpenTables,
    C::TokenMixer: TokenMixer<B, Q>,
    TokenPartOf<C, O::Rows>: TokenPart<B, Q>,
    Desc<C::TokenMixer>: LoadTokenMixer<B, Q, C::TokenMixer>,
    Desc<C::Tokens>: LoadTokens<B, Q, TokenPartOf<C, O::Rows>, O::Rows>,
{
    let mut states: Vec<Option<SpecStateParams<C, B, Q, O::Rows>>> = Vec::new();
    states.resize_with(numbered.len(), || None);
    let mut put = |state: u16, own| {
        let at = usize::from(state).checked_sub(numbered.start);
        let slot = at.and_then(|at| states.get_mut(at)).ok_or_else(|| {
            Error::contract(LayerLoadError::State {
                state,
                numbered: numbered.clone(),
            })
        })?;
        *slot = Some(SpecState::<C, B, Q, O::Rows>::of(own));
        Ok::<_, Error>(())
    };
    for (work, &at) in layout.iter().zip(declared) {
        let (uses, declared) = match (work, &declarations[at as usize]) {
            (Work::TokenMixer(uses), Declaration::TokenMixer(declared)) => (uses, declared),
            (Work::Tokens(used), Declaration::Tokens(declared)) => {
                put(used.state, Or::Second(declared.piece.state(cx)?))?;
                continue;
            }
            _ => continue,
        };
        let written = uses
            .states
            .iter()
            .filter(|used| used.effect == Effect::Writes);
        let made = declared.piece.states(cx, &uses.states)?;
        let writes = written.clone().count();
        if made.len() != writes {
            return Err(Error::contract(LayerLoadError::Writes {
                writes,
                expected: made.len(),
            }));
        }
        for (used, params) in written.zip(made) {
            put(used.state, Or::First(params))?;
        }
    }
    one_device((layout, declared, declarations))?;
    (states.into_iter().zip(numbered))
        .map(|(params, state)| {
            params.ok_or_else(|| Error::contract(LayerLoadError::MissingState { state }))
        })
        .collect()
}

/// Fails unless each layer that reads a state runs where the layer that writes it does.
fn one_device<C>(
    (layout, declared, declarations): (&Layout, &[u32], &[Declaration<C>]),
) -> Result<()>
where
    C: Choices,
    Desc<C::TokenMixer>: Named,
{
    let mixers = layout.iter().zip(declared).filter_map(|(work, &at)| {
        let (Work::TokenMixer(uses), Declaration::TokenMixer(own)) =
            (work, &declarations[at as usize])
        else {
            return None;
        };
        Some((uses, own))
    });
    let runs = mixers.map(|(uses, own)| {
        let mut on = Vec::new();
        own.piece.devices(&mut on)?;
        Ok((uses, &own.name, on))
    });
    let runs = runs.collect::<Result<Vec<_>>>()?;

    let named = |on: &[DeviceId]| {
        let names: Vec<_> = on.iter().map(DeviceId::name).collect();
        if names.is_empty() {
            "the model's device".to_owned()
        } else {
            names.join(", in ")
        }
    };
    for (uses, reader, here) in &runs {
        for used in uses
            .states
            .iter()
            .filter(|used| used.effect != Effect::Writes)
        {
            let kept = StateUse {
                effect: Effect::Writes,
                ..*used
            };
            let writer = runs.iter().find(|(uses, ..)| uses.states.contains(&kept));
            let Some((_, writer, there)) = writer.filter(|(.., there)| there != here) else {
                continue;
            };
            return Err(Error::request(LayerLoadError::Device {
                reader: reader.full(None),
                here: named(here),
                writer: writer.full(None),
                there: named(there),
            }));
        }
    }
    Ok(())
}

/// `declaration`'s weights, its names under `prefix`, its tables' rows those `open` opens, its part entering streams joined as `K` by
/// the weights `entry` loads of a name.
fn declared<C, B, Q, T, O, K>(
    declaration: &Declaration<C>,
    cx: &mut LoadCx<'_, B, Q, T>,
    prefix: Option<&str>,
    open: &O,
    mut entry: impl FnMut(&mut LoadCx<'_, B, Q, T>, &str) -> Result<K::Weights<B>>,
) -> Result<LoadedDeclaration<C, B, Q, O::Rows, K>>
where
    C: Choices,
    B: Backend,
    Q: QuantFormat,
    T: TensorSource,
    O: OpenTables,
    K: ResidualKind,
    C::TokenMixer: TokenMixer<B, Q>,
    C::Feed: Feed<B, Q>,
    TokenPartOf<C, O::Rows>: TokenPart<B, Q>,
    Desc<C::TokenMixer>: LoadTokenMixer<B, Q, C::TokenMixer>,
    Desc<C::Feed>: LoadFeed<B, Q, C::Feed>,
    Desc<C::Tokens>: LoadTokens<B, Q, TokenPartOf<C, O::Rows>, O::Rows>,
{
    let mut entered = |cx: &mut LoadCx<'_, B, Q, T>, name: &Option<Name>| {
        let name = (name.as_ref()).ok_or_else(|| Error::request(LayerLoadError::Entry))?;
        entry(cx, &name.full(prefix))
    };
    Ok(match declaration {
        Declaration::TokenMixer(declared) => {
            let (params, weights) = declared.piece.load(cx, &declared.name.full(prefix))?;
            LoadedDeclaration::TokenMixer(params, weights, entered(cx, &declared.entry)?)
        }
        Declaration::Feed(declared) => {
            let (params, weights) = declared.piece.load(cx, &declared.name.full(prefix))?;
            LoadedDeclaration::Feed(params, weights, entered(cx, &declared.entry)?)
        }
        Declaration::Experts(declared) => {
            let beside = (declared.beside.as_ref())
                .map(|beside| beside.feed.load(cx, &beside.name.full(prefix)))
                .transpose()?;
            LoadedDeclaration::Experts(beside, entered(cx, &declared.entry)?)
        }
        Declaration::Tokens(declared) => {
            let opening = Opening {
                open,
                opened: Cell::new(false),
            };
            let loaded = declared
                .piece
                .load(cx, &declared.name.full(prefix), &opening)?;
            LoadedDeclaration::Tokens(loaded, opening.opened.get())
        }
        Declaration::Records(_) => LoadedDeclaration::Records,
    })
}

/// What `open` opens, noting whether it opened a table.
struct Opening<'o, O> {
    open: &'o O,
    opened: Cell<bool>,
}

impl<O: OpenTables> OpenTables for Opening<'_, O> {
    type Rows = O::Rows;

    fn open(&self, names: &[String]) -> Result<Option<O::Rows>> {
        let opened = self.open.open(names)?;
        self.opened.set(self.opened.get() || opened.is_some());
        Ok(opened)
    }
}

// ---- the pieces there are ----

/// Attention of keys, a reading, norms and a rotation that have descriptions.
impl<B, Q, K, A, N, R, DK, DA, DN, DR> LoadTokenMixer<B, Q, Attention<K, A, Softmax, N, R>>
    for AttentionSpec<DK, DA, (), DN, DR>
where
    B: Linear<Q>,
    Q: QuantFormat,
    K: Keys<B, Q, State = Rows>,
    A: Reading<B, Q>,
    N: HeadNorms<B>,
    R: Rotation<B>,
    Attention<K, A, Softmax, N, R>: TokenMixer<
            B,
            Q,
            Params = AttentionParams<A::Params, (), N::Params, R::Params>,
            Weights = AttentionWeights<K::Weights, (), N::Weights, R::Weights, A::Weights>,
            State = A::State<Rows>,
        >,
    DK: LoadKeys<B, Q, K>,
    DA: LoadReading<B, Q, A>,
    DN: LoadHeadNorms<B, Q, N>,
    DR: LoadRotation<B, Q, R>,
{
    /// Its reading's, of keys and values of its own if it is keyed; of none if it reads another layer's.
    fn states<T: TensorSource>(
        &self,
        cx: &LoadCx<'_, B, Q, T>,
        uses: &[StateUse],
    ) -> Result<Vec<<A::State<Rows> as State<B>>::Params>> {
        let writes = uses
            .iter()
            .filter(|used| used.effect == Effect::Writes)
            .count();
        // A keyed layer writes its keys, or reads them where another run of it wrote them; one without keys only reads.
        let keyed = self.keys.keyed();
        if writes > usize::from(keyed) {
            return Err(Error::request(LayerLoadError::Keys { keyed, writes }));
        }

        let attend = attend(self, cx.dtype);
        let keys = Grouped::state(&attend, None)?;
        self.reading.states::<Rows>(&attend, keys, uses)
    }

    fn load<T: TensorSource>(
        &self,
        cx: &mut LoadCx<'_, B, Q, T>,
        name: &str,
    ) -> Result<(
        AttentionParams<A::Params, (), N::Params, R::Params>,
        AttentionWeights<K::Weights, (), N::Weights, R::Weights, A::Weights>,
    )> {
        let attend = attend(self, cx.dtype);
        attend.widths()?;
        self.rotation.check(self.heads.key)?;

        let keys = self.keys.load(cx, &attend, name)?;
        let (reading, read) = self.reading.load(cx, &attend, name)?;
        let (norms, normed) = self.norms.load(cx, &attend, name)?;
        let (rotation, turned) = self.rotation.load(cx, name)?;
        let params = AttentionParams {
            hidden: cx.hidden,
            attend,
            reading,
            combine: (),
            norms,
            rotation,
            shift: self.shift,
        };
        let weights = AttentionWeights {
            keys,
            reading: read,
            combine: (),
            norms: normed,
            rotation: turned,
        };
        Ok((params, weights))
    }
}

/// Every row: the keys' state alone, one for each run that writes it.
impl<B: Backend + Attend<All>, Q: QuantFormat> LoadReading<B, Q, All> for () {
    fn states<K: State<B>>(
        &self,
        _: &AttendParams,
        keys: K::Params,
        uses: &[StateUse],
    ) -> Result<Vec<K::Params>> {
        let writes = uses
            .iter()
            .filter(|used| used.effect == Effect::Writes)
            .count();
        Ok(vec![keys; writes])
    }

    fn load<T: TensorSource>(
        &self,
        _: &mut LoadCx<'_, B, Q, T>,
        _: &AttendParams,
        _: &str,
    ) -> Result<((), ())> {
        Ok(((), ()))
    }
}

/// The rows an index picks: its pooled rows beside the keys', which its one run writes. Its queries' and key's products are rows of one
/// matrix, its norms a head's width, and its turn the attention's table.
impl<B, Q> LoadReading<B, Q, Indexed> for IndexedSpec
where
    B: AttendPicked
        + PoolKeys
        + RectifiedScores
        + PickBest
        + ExpandBlocks
        + Rotate
        + RmsNormOnce
        + BiasedLinear<Q>
        + CopyRows,
    Q: QuantFormat,
    Frequencies: LoadRotation<B, Q, PartialRotary>,
{
    fn states<K: State<B>>(
        &self,
        attend: &AttendParams,
        keys: K::Params,
        uses: &[StateUse],
    ) -> Result<Vec<(K::Params, PooledParams)>> {
        if one_use(uses)?.effect != Effect::Writes {
            return Err(Error::request(LayerLoadError::IndexWrite));
        }
        Ok(vec![(keys, Indexed::state(attend.dtype, &self.params())?)])
    }

    fn load<T: TensorSource>(
        &self,
        cx: &mut LoadCx<'_, B, Q, T>,
        _: &AttendParams,
        name: &str,
    ) -> Result<(IndexedParams, IndexedWeights<B::Matrix, B>)> {
        // Its heads turn in part, as the attention's do.
        let params = self.params();
        let i = &params.index;
        LoadRotation::<B, Q, PartialRotary>::check(&self.frequencies, i.dim)?;
        let queries = i.heads.checked_mul(i.dim);
        let rows = queries.and_then(|queries| queries.checked_add(i.dim));
        let (Some(queries), Some(rows)) = (queries, rows) else {
            return Err(Error::mismatch(LayerLoadError::Index { index: *i }));
        };

        let frequencies = cx.table(&self.frequencies)?;
        let [projection, q_norm, k_norm] = self.named(Some(name));
        let product = |range| {
            let matrix = cx.loader.rows(&projection, [rows, cx.hidden], &[range])?;
            Ok::<_, Error>(Product { matrix, bias: None })
        };
        let weights = IndexedWeights {
            queries: product(0..queries)?,
            key: product(queries..rows)?,
            q_norm: self.norm.load(cx, &q_norm, i.dim)?,
            k_norm: self.norm.load(cx, &k_norm, i.dim)?,
            frequencies,
        };
        Ok((params, weights))
    }
}

impl IndexedSpec {
    /// The reading's settings: as many channels of a head turn as its frequencies are wide.
    const fn params(&self) -> IndexedParams {
        IndexedParams {
            index: self.index,
            rotated: self.frequencies.dim,
            eps: self.eps,
        }
    }

    /// The projection's name, the queries' norm's and the key's, under `under`.
    fn named(&self, under: Option<&str>) -> [String; 3] {
        self.names.each_ref().map(|part| joined(under, part))
    }
}

impl Named for IndexedSpec {
    fn names(&self, under: Option<&str>) -> Vec<String> {
        self.named(under).into()
    }
}

impl NormWeight {
    /// The weight of norm `name`, `{name}.weight`, `len` values, as a buffer of `f32` as it is applied.
    pub fn load<B: Linear<Q>, Q: QuantFormat, T: TensorSource>(
        self,
        cx: &LoadCx<'_, B, Q, T>,
        name: &str,
        len: usize,
    ) -> Result<B::Buffer> {
        let name = format!("{name}.weight");
        match self {
            Self::AsApplied => cx.loader.tensor(&name, &[len]),
            Self::LessOne => {
                let mut values = cx.loader.values(&name, &[len])?;
                for w in &mut values {
                    *w += 1.0;
                }
                cx.loader.f32s(&values)
            }
        }
    }
}

impl<B, Q> LoadKeys<B, Q, Grouped> for GroupedSpec
where
    B: Linear<Q>,
    Q: QuantFormat,
    Grouped: Keys<B, Q, Weights = GroupedWeights<B::Matrix, B>>,
{
    fn keyed(&self) -> bool {
        self.keyed
    }

    fn load<T: TensorSource>(
        &self,
        cx: &mut LoadCx<'_, B, Q, T>,
        attend: &AttendParams,
        name: &str,
    ) -> Result<GroupedWeights<B::Matrix, B>> {
        let named = self.named(Some(name));
        let shape = [attend.widths()?.queries, cx.hidden];
        let queries = cx.loader.product(&named.queries, shape, self.biased)?;
        self.weights(cx, attend, &named, queries)
    }
}

impl GroupedSpec {
    /// Its weights, for heads `attend`, its products named `named`, of `queries` and the other products.
    fn weights<B: Linear<Q>, Q: QuantFormat, T: TensorSource>(
        &self,
        cx: &LoadCx<'_, B, Q, T>,
        attend: &AttendParams,
        named: &GroupedNames,
        queries: Product<B::Matrix, B>,
    ) -> Result<GroupedWeights<B::Matrix, B>> {
        let (widths, hidden) = (attend.widths()?, cx.hidden);
        let product = |name: &str, shape| cx.loader.product(name, shape, self.biased);
        let keyed = match &named.keyed {
            Some([k, v]) => Some([
                product(k, [widths.keys, hidden])?,
                product(v, [widths.values, hidden])?,
            ]),
            None => None,
        };
        Ok(GroupedWeights {
            queries,
            keyed,
            output: product(&named.output, [hidden, widths.read])?,
        })
    }
}

/// [`Grouped`]'s, the queries' matrix `[heads · (key + value), hidden]`: each head's queries, then its gates.
impl<B, Q> LoadKeys<B, Q, GatedGrouped> for GatedGroupedSpec
where
    B: Linear<Q>,
    Q: QuantFormat,
    GatedGrouped: Keys<B, Q, Weights = GatedGroupedWeights<B::Matrix, B>>,
{
    fn keyed(&self) -> bool {
        self.grouped.keyed
    }

    fn load<T: TensorSource>(
        &self,
        cx: &mut LoadCx<'_, B, Q, T>,
        attend: &AttendParams,
        name: &str,
    ) -> Result<GatedGroupedWeights<B::Matrix, B>> {
        let (heads, key, value, hidden) = (attend.heads, attend.key, attend.value, cx.hidden);
        let (grouped, loader) = (&self.grouped, &cx.loader);
        let named = grouped.named(Some(name));

        // Each head's rows: its queries, then its gates.
        let head = key.checked_add(value);
        let rows = head.and_then(|head| heads.checked_mul(head));
        let (Some(head), Some(rows)) = (head, rows) else {
            return Err(Error::mismatch(LayerLoadError::Gate { attend: *attend }));
        };
        let of = |start: usize, width: usize| -> Vec<_> {
            (0..heads)
                .map(|h| h * head + start..h * head + start + width)
                .collect()
        };
        let (query_rows, gate_rows) = (of(0, key), of(key, value));

        // The bias of both, read once.
        let stored = &named.queries;
        let bias = (grouped.biased)
            .then(|| loader.values(&format!("{stored}.bias"), &[rows]))
            .transpose()?;
        let product = |ranges: &[Range<usize>]| {
            let picked = |all: &Vec<f32>| {
                let picked: Vec<f32> = (ranges.iter())
                    .flat_map(|range| all[range.clone()].iter().copied())
                    .collect();
                loader.f32s(&picked)
            };
            Ok::<_, Error>(Product {
                matrix: loader.rows(stored, [rows, hidden], ranges)?,
                bias: bias.as_ref().map(picked).transpose()?,
            })
        };
        let (queries, gates) = (product(&query_rows)?, product(&gate_rows)?);
        Ok(GatedGroupedWeights {
            grouped: grouped.weights(cx, attend, &named, queries)?,
            gates,
        })
    }
}

/// [`GroupedSpec`]'s: the queries' matrix holds the gates.
impl Named for GatedGroupedSpec {
    fn names(&self, under: Option<&str>) -> Vec<String> {
        self.grouped.names(under)
    }
}

/// None.
impl<B: Backend, Q: QuantFormat> LoadHeadNorms<B, Q, NoNorms> for () {
    fn load<T: TensorSource>(
        &self,
        _: &mut LoadCx<'_, B, Q, T>,
        _: &AttendParams,
        _: &str,
    ) -> Result<((), ())> {
        Ok(((), ()))
    }
}

/// Each norm's weight is a tensor of a head's width, `{name}.weight`, stored as the description says.
impl<B, Q> LoadHeadNorms<B, Q, RmsHeads> for RmsHeadsSpec
where
    B: Linear<Q> + RmsNormOnce,
    Q: QuantFormat,
{
    fn load<T: TensorSource>(
        &self,
        cx: &mut LoadCx<'_, B, Q, T>,
        attend: &AttendParams,
        name: &str,
    ) -> Result<(f32, RmsHeadsWeights<B>)> {
        let [queries, keys] = self.named(Some(name));
        let norm = |name: &str| self.norm.load(cx, name, attend.key);
        let weights = RmsHeadsWeights {
            queries: norm(&queries)?,
            keys: norm(&keys)?,
        };
        Ok((self.eps, weights))
    }
}

impl RmsHeadsSpec {
    /// The queries' norm's name and the keys', under `under`.
    fn named(&self, under: Option<&str>) -> [String; 2] {
        self.names.each_ref().map(|norm| joined(under, norm))
    }
}

impl Named for RmsHeadsSpec {
    fn names(&self, under: Option<&str>) -> Vec<String> {
        self.named(under).into()
    }
}

/// Its pieces'.
impl<K: Named, A: Named, C: Named, N: Named, R: Named> Named for AttentionSpec<K, A, C, N, R> {
    fn names(&self, under: Option<&str>) -> Vec<String> {
        let mut names = self.keys.names(under);
        names.extend(self.reading.names(under));
        names.extend(self.combine.names(under));
        names.extend(self.norms.names(under));
        names.extend(self.rotation.names(under));
        names
    }

    fn devices(&self, visit: &mut impl VisitDevices) -> Result<()> {
        self.keys.devices(visit)?;
        self.reading.devices(visit)?;
        self.combine.devices(visit)?;
        self.norms.devices(visit)?;
        self.rotation.devices(visit)
    }
}

/// [`GroupedSpec`]'s products, named in full.
struct GroupedNames {
    queries: String,
    /// The keys' and the values', if the layer makes its own.
    keyed: Option<[String; 2]>,
    output: String,
}

impl GroupedSpec {
    /// Its products' names, under `under`.
    fn named(&self, under: Option<&str>) -> GroupedNames {
        let [q, k, v, o] = &self.names;
        GroupedNames {
            queries: joined(under, q),
            keyed: self.keyed.then(|| [joined(under, k), joined(under, v)]),
            output: joined(under, o),
        }
    }
}

/// Its queries' and output's, and its keys' and values' if it makes its own.
impl Named for GroupedSpec {
    fn names(&self, under: Option<&str>) -> Vec<String> {
        let GroupedNames {
            queries,
            keyed,
            output,
        } = self.named(under);
        [queries, output]
            .into_iter()
            .chain(keyed.into_iter().flatten())
            .collect()
    }
}

/// None: a piece of no weights.
impl Named for () {
    fn names(&self, _: Option<&str>) -> Vec<String> {
        Vec::new()
    }
}

/// None: its table is made, not read.
impl Named for Frequencies {
    fn names(&self, _: Option<&str>) -> Vec<String> {
        Vec::new()
    }
}

/// Attention's sizes of heads, of rows of `dtype`.
fn attend<K, A, C, N, R>(spec: &AttentionSpec<K, A, C, N, R>, dtype: DType) -> AttendParams {
    let heads = &spec.heads;
    AttendParams {
        dtype,
        heads: heads.heads,
        key_heads: heads.key_heads,
        key: heads.key,
        value: heads.value,
        scale: heads.scale,
    }
}

/// A full rotation of keys as wide as its frequencies, which must be even.
impl<B: Linear<Q>, Q: QuantFormat> LoadRotation<B, Q, Rotary> for Frequencies
where
    Rotary: Rotation<B, Params = (), Weights = Arc<B::Buffer>>,
{
    fn check(&self, key: usize) -> Result<()> {
        if key.is_multiple_of(2) && self.dim == key {
            Ok(())
        } else {
            Err(Error::request(LayerLoadError::Rotation {
                key,
                dim: self.dim,
            }))
        }
    }

    fn load<T: TensorSource>(
        &self,
        cx: &mut LoadCx<'_, B, Q, T>,
        _: &str,
    ) -> Result<((), Arc<B::Buffer>)> {
        Ok(((), cx.table(self)?))
    }
}

/// A rotation of the first channels of each head, as many as its frequencies are wide, an even number.
impl<B: Linear<Q>, Q: QuantFormat> LoadRotation<B, Q, PartialRotary> for Frequencies
where
    PartialRotary: Rotation<B, Params = usize, Weights = Arc<B::Buffer>>,
{
    fn check(&self, key: usize) -> Result<()> {
        let dim = self.dim;
        if dim > 0 && dim.is_multiple_of(2) && dim <= key {
            Ok(())
        } else {
            Err(Error::request(LayerLoadError::Channels { key, dim }))
        }
    }

    fn load<T: TensorSource>(
        &self,
        cx: &mut LoadCx<'_, B, Q, T>,
        _: &str,
    ) -> Result<(usize, Arc<B::Buffer>)> {
        Ok((self.dim, cx.table(self)?))
    }
}

/// None.
impl<B: Backend, Q: QuantFormat> LoadRotation<B, Q, NoRotation> for () {
    fn check(&self, _: usize) -> Result<()> {
        Ok(())
    }

    fn load<T: TensorSource>(&self, _: &mut LoadCx<'_, B, Q, T>, _: &str) -> Result<((), ())> {
        Ok(((), ()))
    }
}

impl<B, Q> LoadFeed<B, Q, Gated> for GatedSpec
where
    B: Linear<Q>,
    Q: QuantFormat,
    Gated: Feed<B, Q, Params = SwigluParams, Weights = GatedWeights<B::Matrix, B>>,
{
    fn load<T: TensorSource>(
        &self,
        cx: &mut LoadCx<'_, B, Q, T>,
        name: &str,
    ) -> Result<(SwigluParams, GatedWeights<B::Matrix, B>)> {
        let (hidden, inner) = (cx.hidden, self.intermediate);
        if inner == 0 {
            return Err(Error::request(LayerLoadError::EmptyFeed));
        }
        let [gate, up, down] = self.named(Some(name));

        // Stacked as described, or where gate and up are stored in one layout.
        let stacked = match self.gate_up.fixed() {
            Some(stacked) => stacked,
            None => cx.loader.layout(&gate, hidden)? == cx.loader.layout(&up, hidden)?,
        };

        let product = |name: &str, shape| cx.loader.product(name, shape, self.biased);
        let weights = SwigluWeights {
            gate: product(&gate, [inner, hidden])?,
            up: product(&up, [inner, hidden])?,
            down: product(&down, [hidden, inner])?,
        };
        let params = SwigluParams {
            dtype: cx.dtype,
            hidden,
            intermediate: inner,
            clamp: self.clamp,
            stacked,
            arithmetic: self.arithmetic,
        };
        let weights = if self.biased {
            GatedWeights::Biased(weights)
        } else {
            GatedWeights::Plain(SwigluWeights {
                gate: weights.gate.matrix,
                up: weights.up.matrix,
                down: weights.down.matrix,
            })
        };
        Ok((params, weights))
    }
}

impl GatedSpec {
    /// Gate's, up's and down's names, under `under`.
    fn named(&self, under: Option<&str>) -> [String; 3] {
        self.names.each_ref().map(|part| joined(under, part))
    }
}

impl Named for GatedSpec {
    fn names(&self, under: Option<&str>) -> Vec<String> {
        self.named(under).into()
    }
}

/// The feed's, under its own name, and the gate's.
impl<B, Q, F, D> LoadFeed<B, Q, Scaled<F>> for ScaledSpec<D>
where
    B: Linear<Q> + Elementwise,
    Q: QuantFormat,
    F: Feed<B, Q>,
    D: LoadFeed<B, Q, F>,
{
    fn load<T: TensorSource>(
        &self,
        cx: &mut LoadCx<'_, B, Q, T>,
        name: &str,
    ) -> Result<(
        ScaledParams<F::Params>,
        ScaledWeights<F::Weights, B::Matrix>,
    )> {
        let (feed, weights) = self.feed.load(cx, &joined(Some(name), &self.under))?;
        let gate = (cx.loader).matrix(&joined(Some(name), &self.gate), 1, cx.hidden)?;
        let params = ScaledParams {
            feed,
            dtype: cx.dtype,
            hidden: cx.hidden,
        };
        Ok((
            params,
            ScaledWeights {
                feed: weights,
                gate,
            },
        ))
    }
}

impl<D: Named> Named for ScaledSpec<D> {
    fn names(&self, under: Option<&str>) -> Vec<String> {
        let mut names = self.feed.names(Some(&joined(under, &self.under)));
        names.push(joined(under, &self.gate));
        names
    }

    fn devices(&self, visit: &mut impl VisitDevices) -> Result<()> {
        self.feed.devices(visit)
    }
}

/// The kind's own.
impl<B, Q, A, C, DA, DC> LoadTokenMixer<B, Q, Either<A, C>> for Or<DA, DC>
where
    B: Backend,
    Q: QuantFormat,
    A: TokenMixer<B, Q>,
    C: TokenMixer<B, Q>,
    DA: LoadTokenMixer<B, Q, A>,
    DC: LoadTokenMixer<B, Q, C>,
{
    fn states<T: TensorSource>(
        &self,
        cx: &LoadCx<'_, B, Q, T>,
        uses: &[StateUse],
    ) -> Result<Vec<StateParamsOf<Either<A, C>, B, Q>>> {
        Ok(match self {
            Self::First(own) => (own.states(cx, uses)?.into_iter()).map(Or::First).collect(),
            Self::Second(own) => (own.states(cx, uses)?.into_iter())
                .map(Or::Second)
                .collect(),
        })
    }

    fn load<T: TensorSource>(
        &self,
        cx: &mut LoadCx<'_, B, Q, T>,
        name: &str,
    ) -> Result<(Or<A::Params, C::Params>, Or<A::Weights, C::Weights>)> {
        Ok(match self {
            Self::First(own) => {
                let (params, weights) = own.load(cx, name)?;
                (Or::First(params), Or::First(weights))
            }
            Self::Second(own) => {
                let (params, weights) = own.load(cx, name)?;
                (Or::Second(params), Or::Second(weights))
            }
        })
    }
}

/// The kind's own.
impl<B, Q, A, C, DA, DC> LoadFeed<B, Q, Either<A, C>> for Or<DA, DC>
where
    B: Backend,
    Q: QuantFormat,
    A: Feed<B, Q>,
    C: Feed<B, Q>,
    DA: LoadFeed<B, Q, A>,
    DC: LoadFeed<B, Q, C>,
{
    fn load<T: TensorSource>(
        &self,
        cx: &mut LoadCx<'_, B, Q, T>,
        name: &str,
    ) -> Result<(Or<A::Params, C::Params>, Or<A::Weights, C::Weights>)> {
        Ok(match self {
            Self::First(own) => {
                let (params, weights) = own.load(cx, name)?;
                (Or::First(params), Or::First(weights))
            }
            Self::Second(own) => {
                let (params, weights) = own.load(cx, name)?;
                (Or::Second(params), Or::Second(weights))
            }
        })
    }
}

/// The kind's own.
impl<A: Named, C: Named> Named for Or<A, C> {
    fn names(&self, under: Option<&str>) -> Vec<String> {
        match self {
            Self::First(own) => own.names(under),
            Self::Second(own) => own.names(under),
        }
    }

    fn tables(&self, under: Option<&str>) -> Vec<String> {
        match self {
            Self::First(own) => own.tables(under),
            Self::Second(own) => own.tables(under),
        }
    }

    fn devices(&self, visit: &mut impl VisitDevices) -> Result<()> {
        match self {
            Self::First(own) => own.devices(visit),
            Self::Second(own) => own.devices(visit),
        }
    }
}

/// The convolution is turned to be read tap by tap.
impl<B, Q> LoadTokenMixer<B, Q, GatedDelta> for GatedDeltaSpec
where
    B: Linear<Q>,
    Q: QuantFormat,
    GatedDelta: TokenMixer<
            B,
            Q,
            Params = GatedDeltaLayer,
            Weights = GatedDeltaWeights<B::Matrix, B>,
            State = Recurrent,
        >,
{
    /// Its own, which it writes.
    fn states<T: TensorSource>(
        &self,
        cx: &LoadCx<'_, B, Q, T>,
        uses: &[StateUse],
    ) -> Result<Vec<RecurrentParams>> {
        if one_use(uses)?.effect != Effect::Writes {
            return Err(Error::request(LayerLoadError::DeltaWrite));
        }
        Ok(vec![self.layer(cx.dtype, cx.hidden).state()?])
    }

    fn load<T: TensorSource>(
        &self,
        cx: &mut LoadCx<'_, B, Q, T>,
        name: &str,
    ) -> Result<(GatedDeltaLayer, GatedDeltaWeights<B::Matrix, B>)> {
        let layer = self.layer(cx.dtype, cx.hidden);
        let p = &layer.params;
        p.checked()?;

        let (channels, taps, hidden) = (p.channels(), p.taps, p.hidden);
        let [qkv, gate, strengths, decays, output] =
            (self.names.products.each_ref()).map(|part| joined(Some(name), part));
        let [conv, norm, decay, bias] = [
            &self.names.conv,
            &self.names.norm,
            &self.names.decay,
            &self.names.bias,
        ]
        .map(|part| joined(Some(name), part));
        let loader = &cx.loader;

        // Stored channel by channel; read tap by tap.
        let conv = loader.values(&format!("{conv}.weight"), &[channels, taps])?;
        let conv = ssm::tap_major(&conv, taps);

        let heads = [p.value_heads];
        let weights = GatedDeltaWeights {
            qkv: loader.matrix(&qkv, channels, hidden)?,
            z: loader.matrix(&gate, p.values(), hidden)?,
            b: loader.matrix(&strengths, p.value_heads, hidden)?,
            a: loader.matrix(&decays, p.value_heads, hidden)?,
            o: loader.matrix(&output, hidden, p.values())?,
            conv: loader.f32s(&conv)?,
            decay: loader.tensor(&decay, &heads)?,
            bias: loader.tensor(&bias, &heads)?,
            norm: loader.tensor(&format!("{norm}.weight"), &[p.value_dim])?,
        };
        Ok((layer, weights))
    }
}

impl GatedDeltaSpec {
    /// The layer's settings, of rows of `dtype`, `hidden` wide.
    const fn layer(&self, dtype: DType, hidden: usize) -> GatedDeltaLayer {
        GatedDeltaLayer {
            params: GatedDeltaParams {
                dtype,
                hidden,
                key_heads: self.key_heads,
                value_heads: self.value_heads,
                key_dim: self.key_dim,
                value_dim: self.value_dim,
                taps: self.taps,
                norm_eps: self.norm_eps,
                gate: self.gate,
            },
            arithmetic: self.arithmetic,
        }
    }
}

/// Its products', its convolution's and its norm's: its tensors of a value a head aren't matrices.
impl Named for GatedDeltaSpec {
    fn names(&self, under: Option<&str>) -> Vec<String> {
        let names = &self.names;
        (names.products.iter())
            .chain([&names.conv, &names.norm])
            .map(|part| joined(under, part))
            .collect()
    }
}

/// None: no piece is described so.
impl Named for Never {
    fn names(&self, _: Option<&str>) -> Vec<String> {
        match *self {}
    }
}

/// None to load: a model without a feed declares none.
impl<B: Backend, Q: QuantFormat> LoadFeed<B, Q, NoFeed> for Never
where
    NoFeed: Feed<B, Q>,
{
    fn load<T: TensorSource>(
        &self,
        _: &mut LoadCx<'_, B, Q, T>,
        _: &str,
    ) -> Result<(
        <NoFeed as Feed<B, Q>>::Params,
        <NoFeed as Feed<B, Q>>::Weights,
    )> {
        match *self {}
    }
}

/// An entry's or the last merge's norm, the matrix that its name names.
impl Named for PlainSpec {
    fn names(&self, under: Option<&str>) -> Vec<String> {
        under.map(String::from).into_iter().collect()
    }
}

/// The last merge's norm is named as an entry's.
impl NamedShortcut for PlainSpec {}

impl DescribesShortcut<Plain> for PlainSpec {
    fn params(&self, dtype: DType, hidden: usize) -> PlainParams {
        PlainParams {
            dtype,
            hidden,
            norm_eps: self.eps,
            rounding: self.rounding,
        }
    }
}

/// Each norm's weight is a tensor of the width of rows, `{name}.weight`.
impl<B: Linear<Q>, Q: QuantFormat> LoadShortcut<B, Q, Plain> for PlainSpec {
    fn entry<T: TensorSource>(
        &self,
        cx: &mut LoadCx<'_, B, Q, T>,
        name: &str,
    ) -> Result<PlainWeights<B>> {
        let norm = cx.loader.tensor(&format!("{name}.weight"), &[cx.hidden])?;
        Ok(PlainWeights { norm })
    }

    fn last<T: TensorSource>(&self, cx: &mut LoadCx<'_, B, Q, T>, name: &str) -> Result<B::Buffer> {
        cx.loader.tensor(&format!("{name}.weight"), &[cx.hidden])
    }
}

/// An entry's mixer's: its norm's, its mixes down and up, and its injection.
impl Named for GatedStreamsSpec {
    fn names(&self, under: Option<&str>) -> Vec<String> {
        self.names.iter().map(|part| joined(under, part)).collect()
    }
}

/// The last merge's mixer has no injection.
impl NamedShortcut for GatedStreamsSpec {
    fn last_names(&self, under: Option<&str>) -> Vec<String> {
        let [norm, down, up, _] = &self.names;
        [norm, down, up].map(|part| joined(under, part)).into()
    }
}

/// Its norms' and its products'.
impl Named for StreamJoinSpec {
    fn names(&self, under: Option<&str>) -> Vec<String> {
        self.names.iter().map(|part| joined(under, part)).collect()
    }
}

/// Its residual is the trunk's, named as the trunk's description names it.
impl NamedJoin for StreamJoinSpec {
    fn entry_names<S: NamedShortcut>(&self, trunk: &S, under: Option<&str>) -> Vec<String> {
        trunk.names(under)
    }

    fn last_names<S: NamedShortcut>(&self, trunk: &S, under: Option<&str>) -> Vec<String> {
        trunk.last_names(under)
    }
}

/// Its norms' weights are `{name}.weight`, the streams' a row each, stored as the description says; its products are `[hidden,
/// hidden]`.
impl<B, Q> LoadJoin<B, Q, StreamJoin> for StreamJoinSpec
where
    B: Linear<Q> + RmsNormOnce + CopyRows + Elementwise,
    Q: QuantFormat,
{
    fn load<T: TensorSource>(
        &self,
        cx: &mut LoadCx<'_, B, Q, T>,
        name: &str,
    ) -> Result<(StreamJoinParams, StreamJoinWeights<B::Matrix, B>)> {
        let (hidden, streams) = (cx.hidden, self.streams);
        let wide = (streams.checked_mul(hidden))
            .ok_or_else(|| Error::mismatch(LayerLoadError::Streams { streams, hidden }))?;
        let [embed_norm, stream_norm, embed, stream] =
            self.names.each_ref().map(|part| joined(Some(name), part));
        let weights = StreamJoinWeights {
            embed_norm: self.norm.load(cx, &embed_norm, hidden)?,
            stream_norm: self.norm.load(cx, &stream_norm, wide)?,
            embed: cx.loader.matrix(&embed, hidden, hidden)?,
            stream: cx.loader.matrix(&stream, hidden, hidden)?,
        };
        let params = StreamJoinParams {
            dtype: cx.dtype,
            hidden,
            streams,
            eps: self.eps,
        };
        Ok((params, weights))
    }
}

/// The trunk's, loaded by the trunk's description.
impl<B: Backend, Q: QuantFormat, K: ResidualKind> LoadJoinShortcut<B, Q, StreamJoin, K>
    for StreamJoinSpec
{
    fn params<D: LoadShortcut<B, Q, K>>(
        &self,
        trunk: &D,
        dtype: DType,
        hidden: usize,
    ) -> K::Params {
        trunk.params(dtype, hidden)
    }

    fn entry<D: LoadShortcut<B, Q, K>, T: TensorSource>(
        &self,
        trunk: &D,
        cx: &mut LoadCx<'_, B, Q, T>,
        name: &str,
    ) -> Result<K::Weights<B>> {
        trunk.entry(cx, name)
    }

    fn last<D: LoadShortcut<B, Q, K>, T: TensorSource>(
        &self,
        trunk: &D,
        cx: &mut LoadCx<'_, B, Q, T>,
        name: &str,
    ) -> Result<K::Last<B>> {
        trunk.last(cx, name)
    }
}

impl ConcatJoinSpec {
    /// The embedding's norm's, the row's norm's and the product's names, under `under`.
    fn named(&self, under: Option<&str>) -> [String; 3] {
        self.names.each_ref().map(|part| joined(under, part))
    }
}

/// Its norms' and its product's.
impl Named for ConcatJoinSpec {
    fn names(&self, under: Option<&str>) -> Vec<String> {
        self.named(under).into()
    }
}

/// Its residual is its own, named as its description names it, whatever the trunk's.
impl NamedJoin for ConcatJoinSpec {
    fn entry_names<S: NamedShortcut>(&self, _: &S, under: Option<&str>) -> Vec<String> {
        self.residual.names(under)
    }

    fn last_names<S: NamedShortcut>(&self, _: &S, under: Option<&str>) -> Vec<String> {
        self.residual.last_names(under)
    }
}

/// Its norms' weights are `{name}.weight`, stored as they are applied, a row each; its product is `[hidden, 2 · hidden]`.
impl<B, Q> LoadJoin<B, Q, ConcatJoin> for ConcatJoinSpec
where
    B: Linear<Q> + RmsNorm + CopyRows,
    Q: QuantFormat,
{
    fn load<T: TensorSource>(
        &self,
        cx: &mut LoadCx<'_, B, Q, T>,
        name: &str,
    ) -> Result<(ConcatJoinParams, ConcatJoinWeights<B::Matrix, B>)> {
        let hidden = cx.hidden;
        let [embed_norm, row_norm, join] = self.named(Some(name));
        let norm = NormWeight::AsApplied;
        let weights = ConcatJoinWeights {
            embed_norm: norm.load(cx, &embed_norm, hidden)?,
            row_norm: norm.load(cx, &row_norm, hidden)?,
            join: cx.loader.matrix(&join, hidden, 2 * hidden)?,
        };
        let params = ConcatJoinParams {
            dtype: cx.dtype,
            hidden,
            eps: self.eps,
        };
        Ok((params, weights))
    }
}

/// Its own, loaded by its description, whatever the trunk's.
impl<B: Linear<Q>, Q: QuantFormat, K: ResidualKind> LoadJoinShortcut<B, Q, ConcatJoin, K>
    for ConcatJoinSpec
{
    fn params<D: LoadShortcut<B, Q, K>>(&self, _: &D, dtype: DType, hidden: usize) -> PlainParams {
        self.residual.params(dtype, hidden)
    }

    fn entry<D: LoadShortcut<B, Q, K>, T: TensorSource>(
        &self,
        _: &D,
        cx: &mut LoadCx<'_, B, Q, T>,
        name: &str,
    ) -> Result<PlainWeights<B>> {
        LoadShortcut::<B, Q, Plain>::entry(&self.residual, cx, name)
    }

    fn last<D: LoadShortcut<B, Q, K>, T: TensorSource>(
        &self,
        _: &D,
        cx: &mut LoadCx<'_, B, Q, T>,
        name: &str,
    ) -> Result<B::Buffer> {
        LoadShortcut::<B, Q, Plain>::last(&self.residual, cx, name)
    }
}

/// None: no join is described so.
impl NamedJoin for Never {
    fn entry_names<S: NamedShortcut>(&self, _: &S, _: Option<&str>) -> Vec<String> {
        match *self {}
    }

    fn last_names<S: NamedShortcut>(&self, _: &S, _: Option<&str>) -> Vec<String> {
        match *self {}
    }
}

/// None to load: a model without a layer that guesses declares none.
impl<B: Backend, Q: QuantFormat> LoadJoin<B, Q, NoDraft> for Never {
    fn load<T: TensorSource>(&self, _: &mut LoadCx<'_, B, Q, T>, _: &str) -> Result<((), ())> {
        match *self {}
    }
}

/// None, as [`LoadJoin`].
impl<B: Backend, Q: QuantFormat, K: ResidualKind> LoadJoinShortcut<B, Q, NoDraft, K> for Never {
    fn params<D: LoadShortcut<B, Q, K>>(&self, _: &D, _: DType, _: usize) -> K::Params {
        match *self {}
    }

    fn entry<D: LoadShortcut<B, Q, K>, T: TensorSource>(
        &self,
        _: &D,
        _: &mut LoadCx<'_, B, Q, T>,
        _: &str,
    ) -> Result<K::Weights<B>> {
        match *self {}
    }

    fn last<D: LoadShortcut<B, Q, K>, T: TensorSource>(
        &self,
        _: &D,
        _: &mut LoadCx<'_, B, Q, T>,
        _: &str,
    ) -> Result<K::Last<B>> {
        match *self {}
    }
}

impl DescribesShortcut<GatedStreams> for GatedStreamsSpec {
    fn params(&self, dtype: DType, hidden: usize) -> GatedParams {
        GatedParams {
            dtype,
            hidden,
            streams: self.streams,
            rank: self.rank,
            norm_eps: self.eps,
        }
    }
}

/// A mixer's matrices are `{name}.{part}.weight`, kept in their type where they share one that the backends take, `bf16` or `f32`,
/// else as `f32`.
impl<B: Linear<Q>, Q: QuantFormat> LoadShortcut<B, Q, GatedStreams> for GatedStreamsSpec {
    fn entry<T: TensorSource>(
        &self,
        cx: &mut LoadCx<'_, B, Q, T>,
        name: &str,
    ) -> Result<StreamWeights<B>> {
        self.mixer(cx, name, true)
    }

    fn last<T: TensorSource>(
        &self,
        cx: &mut LoadCx<'_, B, Q, T>,
        name: &str,
    ) -> Result<StreamWeights<B>> {
        self.mixer(cx, name, false)
    }
}

impl GatedStreamsSpec {
    /// The mixer `name`, which injects if `inject`. Fails, before reading anything, unless its streams and rank are positive.
    fn mixer<B: Linear<Q>, Q: QuantFormat, T: TensorSource>(
        &self,
        cx: &LoadCx<'_, B, Q, T>,
        name: &str,
        inject: bool,
    ) -> Result<StreamWeights<B>> {
        let (streams, rank, loader) = (self.streams, self.rank, &cx.loader);
        let wide = self.params(cx.dtype, cx.hidden).width()?;

        // `{name}.{part}.weight`: the mixes down and up, then the injection, if it injects.
        let [norm, down, up, injected] = &self.names;
        let shaped = [
            (down, [rank, wide]),
            (up, [wide, rank]),
            (injected, [streams, wide]),
        ];
        let matrices: Vec<(String, [usize; 2])> = (shaped[..2 + usize::from(inject)].iter())
            .map(|(part, shape)| (format!("{name}.{part}.weight"), *shape))
            .collect();

        // As stored if they share a type that backends take, else widened to `f32`.
        let dtype = |(part, _): &(String, [usize; 2])| {
            (loader.source.require(part)).map(|view| view.desc().dtype)
        };
        let first = dtype(&matrices[0])?;
        let mut alike = true;
        for matrix in &matrices[1..] {
            alike &= dtype(matrix)? == first;
        }
        let stored = if alike && [DType::BF16, DType::F32].contains(&first) {
            first
        } else {
            DType::F32
        };

        let mut read = matrices.iter().map(|(part, shape)| {
            if stored == DType::F32 {
                loader.tensor(part, shape)
            } else {
                Ok(loader.stored(part, shape)?.0)
            }
        });
        let mut next = || {
            read.next()
                .unwrap_or_else(|| unreachable!("a matrix a part"))
        };
        Ok(StreamWeights {
            stored,
            norm: self.norm.load(cx, &joined(Some(name), norm), wide)?,
            down: next()?,
            up: next()?,
            inject: inject.then(&mut next).transpose()?,
        })
    }
}

impl HyperSpec {
    /// The names of entry `entry`'s norm, mixing matrix, offsets and scales, under what the entry is under: the norm named apart for the
    /// entry's last segment, if it is, and otherwise each pattern of that segment.
    fn beside(&self, entry: &str) -> [String; 4] {
        let (under, word) = match entry.rsplit_once('.') {
            Some((under, word)) => (Some(under), word),
            None => (None, entry),
        };
        let [norm, mix, base, scale] = &self.names;
        let expand = |pattern: &str| pattern.replace("{}", word);

        // The norm named apart, if it is; else by its pattern.
        let norm = (self.norms.get(word)).map_or_else(|| expand(norm), String::clone);
        [norm, expand(mix), expand(base), expand(scale)].map(|name| joined(under, &name))
    }
}

/// An entry's norm, mixing matrix, offsets and scales, beside it.
impl Named for HyperSpec {
    fn names(&self, under: Option<&str>) -> Vec<String> {
        under.map_or_else(Vec::new, |entry| self.beside(entry).into())
    }
}

/// The last merge is a norm, named as the spec names it.
impl NamedShortcut for HyperSpec {
    fn last_names(&self, under: Option<&str>) -> Vec<String> {
        under.map(String::from).into_iter().collect()
    }
}

impl DescribesShortcut<HyperConnections> for HyperSpec {
    fn params(&self, dtype: DType, hidden: usize) -> HyperParams {
        HyperParams {
            dtype,
            hidden,
            streams: self.streams,
            norm_eps: self.norm_eps,
            mix_eps: self.mix_eps,
            rounds: self.rounds,
            arithmetic: self.arithmetic,
        }
    }
}

/// An entry's norm and the last merge's are `{name}.weight`, of the width of rows; an entry's mixing matrix, `[mixes, streams ·
/// hidden]`, its offsets, `[mixes]`, and their scales, `[3]`, are tensors of their names. All are read as `f32`. An entry of no streams,
/// or of more than a number holds, is refused before anything is read.
impl<B: Linear<Q>, Q: QuantFormat> LoadShortcut<B, Q, HyperConnections> for HyperSpec {
    fn entry<T: TensorSource>(
        &self,
        cx: &mut LoadCx<'_, B, Q, T>,
        name: &str,
    ) -> Result<HyperWeights<B>> {
        let [mixes, wide] = self.params(cx.dtype, cx.hidden).mix_shape()?;
        let [norm, mix, base, scale] = self.beside(name);
        Ok(HyperWeights {
            norm: NormWeight::AsApplied.load(cx, &norm, cx.hidden)?,
            mix: cx.loader.tensor(&mix, &[mixes, wide])?,
            base: cx.loader.tensor(&base, &[mixes])?,
            scale: cx.loader.tensor(&scale, &[3])?,
        })
    }

    fn last<T: TensorSource>(&self, cx: &mut LoadCx<'_, B, Q, T>, name: &str) -> Result<B::Buffer> {
        NormWeight::AsApplied.load(cx, name, cx.hidden)
    }
}

impl Name {
    /// The name in full: under `prefix`, unless it is from the root.
    pub fn full(&self, prefix: Option<&str>) -> String {
        match prefix.filter(|_| !self.from_root) {
            Some(prefix) => format!("{prefix}.{}", self.path),
            None => self.path.clone(),
        }
    }
}

/// Its embedding's and its head's, the same name or two.
impl Named for TableSpec {
    fn names(&self, under: Option<&str>) -> Vec<String> {
        self.names_of(WhichEnds::Both, under)
    }
}

/// The rows' type is the embedding's, or the head's where a source holds no embedding. A half of tied ones may be under either name, its
/// own first.
impl DescribesEnds for TableSpec {
    fn vocab(&self) -> usize {
        self.vocab
    }

    fn check(&self, which: WhichEnds, dtype: DType) -> Result<()> {
        if self.vocab == 0 {
            return Err(Error::request(LayerLoadError::EmptyTable));
        }
        match which {
            WhichEnds::Embedding => Ok(()),
            WhichEnds::Both | WhichEnds::Head => check_logits(&self.params(dtype), false),
        }
    }

    fn names_of(&self, which: WhichEnds, under: Option<&str>) -> Vec<String> {
        let (embedding, head) = (self.embedding.full(under), self.head.full(under));
        let mut names = match which {
            WhichEnds::Both => vec![embedding, head],
            WhichEnds::Embedding if self.tied => vec![embedding, head],
            WhichEnds::Embedding => vec![embedding],
            WhichEnds::Head if self.tied => vec![head, embedding],
            WhichEnds::Head => vec![head],
        };
        names.dedup();
        names
    }

    fn stored_rows<Q: QuantFormat>(
        &self,
        which: WhichEnds,
        format: &Q,
        source: &impl TensorSource,
        prefix: Option<&str>,
        hidden: usize,
    ) -> Result<Option<DType>> {
        let names = self.names_of(which, prefix);
        let first = names.iter().find(|name| Q::held(source, name).is_some());
        first
            .map(|name| row_type(format, source, name, hidden))
            .transpose()
    }
}

impl TableSpec {
    /// It, making the rows of tokens alone, and the head that `head` describes beside it, for [`Apart`].
    pub const fn with_head<H>(self, head: H) -> Halves<Self, H> {
        Halves {
            embedding: self,
            head,
        }
    }

    /// Its table's settings, for rows of `dtype`.
    const fn params(&self, dtype: DType) -> TableParams {
        TableParams {
            dtype,
            vocab: self.vocab,
            logits: self.logits,
        }
    }

    /// The matrix that half `which` of it is: the first of its names that is there, or its own.
    fn half<B: Linear<Q>, Q: QuantFormat, T: TensorSource>(
        &self,
        cx: &LoadCx<'_, B, Q, T>,
        which: WhichEnds,
        prefix: Option<&str>,
    ) -> Result<Arc<B::Matrix>> {
        let names = self.names_of(which, prefix);
        let held = |name: &&String| Q::held(cx.loader.source, name).is_some();
        let name = names.iter().find(held).unwrap_or(&names[0]);
        self.matrix(cx, name)
    }

    /// Its matrix `name`.
    fn matrix<B: Linear<Q>, Q: QuantFormat, T: TensorSource>(
        &self,
        cx: &LoadCx<'_, B, Q, T>,
        name: &str,
    ) -> Result<Arc<B::Matrix>> {
        cx.loader.matrix(name, self.vocab, cx.hidden).map(Arc::new)
    }
}

/// Tied ends are one matrix, under either name; if two names are there and their matrices differ in layout or in any stored part,
/// they aren't tied, whatever the description says. Name the embedding for both to tie them whatever else is stored. Matrices of
/// other shapes are refused.
impl<B, Q, P, S> LoadEnds<B, Q, Table<P, S>> for TableSpec
where
    B: Embedding<Q>,
    Q: QuantFormat,
    P: 'static,
    S: 'static,
{
    fn load<T: TensorSource>(
        &self,
        cx: &mut LoadCx<'_, B, Q, T>,
        prefix: Option<&str>,
    ) -> Result<(TableParams, TableWeights<B::Matrix>)> {
        let (embedding, head) = (self.embedding.full(prefix), self.head.full(prefix));
        let loader = &cx.loader;
        let there = |name: &str| Q::held(loader.source, name).is_some();
        let only = match [&embedding, &head].map(|name| there(name)) {
            _ if !self.tied => None,
            [false, true] => Some(&head),
            [true, true] if embedding != head && !equal(loader, cx.hidden, &embedding, &head)? => {
                None
            }
            _ => Some(&embedding),
        };

        let weights = match only {
            Some(name) => {
                let embedding = self.matrix(cx, name)?;
                TableWeights {
                    head: Arc::clone(&embedding),
                    embedding,
                }
            }
            None => TableWeights {
                embedding: self.matrix(cx, &embedding)?,
                head: self.matrix(cx, &head)?,
            },
        };
        Ok((self.params(cx.dtype), weights))
    }
}

/// Its embedding, or the head where the two are tied and only that is there.
impl<B, Q, P, S> LoadEmbeds<B, Q, Table<P, S>> for TableSpec
where
    B: Embedding<Q>,
    Q: QuantFormat,
    P: 'static,
    S: 'static,
{
    fn load<T: TensorSource>(
        &self,
        cx: &mut LoadCx<'_, B, Q, T>,
        prefix: Option<&str>,
    ) -> Result<(TableParams, Arc<B::Matrix>)> {
        let matrix = self.half(cx, WhichEnds::Embedding, prefix)?;
        Ok((self.params(cx.dtype), matrix))
    }
}

/// Its head, or the embedding where the two are tied and only that is there.
impl<B, Q, P, S> LoadScores<B, Q, Table<P, S>> for TableSpec
where
    B: Linear<Q>,
    Q: QuantFormat,
    P: 'static,
    S: 'static,
{
    fn load<T: TensorSource>(
        &self,
        cx: &mut LoadCx<'_, B, Q, T>,
        prefix: Option<&str>,
    ) -> Result<(TableParams, Arc<B::Matrix>)> {
        let matrix = self.half(cx, WhichEnds::Head, prefix)?;
        Ok((self.params(cx.dtype), matrix))
    }
}

/// What each half reads, once.
impl<E: DescribesEnds, H: DescribesEnds> Named for Halves<E, H> {
    fn names(&self, under: Option<&str>) -> Vec<String> {
        self.names_of(WhichEnds::Both, under)
    }

    fn devices(&self, visit: &mut impl VisitDevices) -> Result<()> {
        self.embedding.devices(visit)?;
        self.head.devices(visit)
    }
}

/// Of one vocabulary. The rows' type is the first's, or the second's where a source holds no table of the first.
impl<E: DescribesEnds, H: DescribesEnds> DescribesEnds for Halves<E, H> {
    fn vocab(&self) -> usize {
        self.head.vocab()
    }

    fn check(&self, which: WhichEnds, dtype: DType) -> Result<()> {
        let (embedding, head) = (self.embedding.vocab(), self.head.vocab());
        if which == WhichEnds::Both && embedding != head {
            return Err(Error::request(LayerLoadError::Vocab { embedding, head }));
        }
        if which != WhichEnds::Head {
            self.embedding.check(WhichEnds::Embedding, dtype)?;
        }
        if which != WhichEnds::Embedding {
            self.head.check(WhichEnds::Head, dtype)?;
        }
        Ok(())
    }

    fn names_of(&self, which: WhichEnds, under: Option<&str>) -> Vec<String> {
        let mut names = Vec::new();
        if which != WhichEnds::Head {
            names = self.embedding.names_of(WhichEnds::Embedding, under);
        }
        if which != WhichEnds::Embedding {
            let own = self.head.names_of(WhichEnds::Head, under);
            let own = own.into_iter().filter(|name| !names.contains(name));
            let own: Vec<_> = own.collect();
            names.extend(own);
        }
        names
    }

    fn stored_rows<Q: QuantFormat>(
        &self,
        which: WhichEnds,
        format: &Q,
        source: &impl TensorSource,
        prefix: Option<&str>,
        hidden: usize,
    ) -> Result<Option<DType>> {
        if which != WhichEnds::Head {
            let own = WhichEnds::Embedding;
            let first = (self.embedding).stored_rows(own, format, source, prefix, hidden)?;
            if first.is_some() || which == own {
                return Ok(first);
            }
        }
        (self.head).stored_rows(WhichEnds::Head, format, source, prefix, hidden)
    }
}

/// Each half's own.
impl<B, Q, E, H, DE, DH> LoadEnds<B, Q, Apart<E, H>> for Halves<DE, DH>
where
    B: Backend,
    Q: QuantFormat,
    E: Embeds<B, Q>,
    H: Scores<B, Q>,
    DE: LoadEmbeds<B, Q, E>,
    DH: LoadScores<B, Q, H>,
{
    fn load<T: TensorSource>(
        &self,
        cx: &mut LoadCx<'_, B, Q, T>,
        prefix: Option<&str>,
    ) -> Result<(Halves<E::Params, H::Params>, Halves<E::Weights, H::Weights>)> {
        let (embeds, embedding) = self.embedding.load(cx, prefix)?;
        let (scores, head) = self.head.load(cx, prefix)?;
        let params = Halves {
            embedding: embeds,
            head: scores,
        };
        Ok((params, Halves { embedding, head }))
    }
}

/// Whether two matrices of `cols` columns are stored alike, byte by byte. Fails if their shapes differ.
fn equal<B, Q: QuantFormat, T: TensorSource>(
    loader: &Loader<'_, B, Q, T>,
    cols: usize,
    a: &str,
    b: &str,
) -> Result<bool> {
    let stored = |name: &str| {
        let matrix = loader.format.matrix(loader.source, name, Some(cols))?;
        Ok::<_, Error>((matrix.layout(), matrix.shape()))
    };
    let ((first, shape), (second, other)) = (stored(a)?, stored(b)?);
    check_matrix(b, other, shape)?;
    if first != second {
        return Ok(false);
    }
    let parts = Q::part_names(&first, a)
        .into_iter()
        .zip(Q::part_names(&second, b));
    for (a, b) in parts {
        if loader.source.require_any(&a)?.bytes() != loader.source.require_any(&b)?.bytes() {
            return Ok(false);
        }
    }
    Ok(true)
}
