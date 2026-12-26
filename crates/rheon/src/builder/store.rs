//! What makes a rank's store of experts, for the builder's [`cached_in`](super::ExpertChoices::cached_in): [`MakeStore`], in two
//! phases, and [`Cache`], the one a builder takes unless told otherwise. A cache is made of four parts, each of which can be replaced:
//!
//! | Part | Chosen with | Unless told otherwise | Others |
//! | ---- | ---- | ---- | ---- |
//! | Where its slots lie | The cache's name | [`EqualSlots`] | [`Arena`], [`SizedSlots`], [`FromSettings`] |
//! | What is evicted | [`evicted_by`](Cache::evicted_by) | [`Faded`] | Any [`Keep`] ([`MakeRule`]) |
//! | What it is read from | [`read_by`](Cache::read_by) | [`Disks`] | [`Given`] ([`MakeReader`]) |
//! | How it is loaded | [`loaded_by`](Cache::loaded_by) | [`OnDemand`] | [`LoadingStrategy`] |
//!
//! Each `_by` takes a part, and its `_using` makes the one named, by its `Default`:
//!
//! ```
//! use rheon::{builder::store::{Arena, Disks, Faded, OnDemand}, experts_store::Clearing};
//!
//! let _ = Arena::default()
//!     .clearing(Clearing::Least)
//!     .evicted_by(Faded)
//!     .read_using::<Disks>()
//!     .loaded_using::<OnDemand>();
//! ```
//!
//! An arena and slots of a few sizes evict what is worth least, so a rule that doesn't say what that is doesn't compile:
//!
//! ```compile_fail,E0277
//! use rheon::{builder::store::Arena, experts_store::Recent};
//!
//! let _ = Arena::default().evicted_using::<Recent>();
//! ```
//!
//! What can't make a store of the model's experts on the builder's backend is refused when the engine is built, here one that asks for
//! memory that the backend pins:
//!
//! ```compile_fail,E0277
//! # use std::sync::Arc;
//! # use rheon::{Backend, Dense, Engine, ExpertKey, Experts, Pins, Result, experts_store::Resident, family::Tensors};
//! # use rheon::{layers::base::ChooseTokens, safetensors::Checkpoint, testing::{self, MadeUpRouted, RoutedOps}};
//! # use rheon::builder::{Opens, RoutedBackend, store::{ExpertFiles, Made, MakeStore}};
//! # use rheon::cluster::{Device, InMemory};
//! struct Pinned;
//!
//! impl<B: Backend + Pins, X: Experts, T> MakeStore<B, X, T> for Pinned {
//!     // …
//! #     type Settings = ();
//! #     type Opened = ();
//! #     type Store = Resident<B>;
//! #     fn open(self, _: ExpertFiles<'_, X, T>, (): &()) -> Result<()> { Ok(()) }
//! #     fn has((): &(), _: ExpertKey) -> bool { true }
//! #     fn size((): &(), _: &[ExpertKey], (): &()) -> Result<[usize; 2]> { Ok([0; 2]) }
//! #     fn make((): (), _: &Arc<B>, _: &[ExpertKey], (): &()) -> Result<Made<Resident<B>>> { todo!() }
//! #     fn room(_: &Resident<B>) -> [usize; 2] { [0; 2] }
//! }
//!
//! # fn unpinned<D>(gpu: &Device<D, InMemory>, tensors: Tensors<'_, Checkpoint<Vec<u8>>>)
//! # where D: Opens<Backend: RoutedBackend<testing::Experts> + RoutedOps + ChooseTokens> {
//! let ready = Engine::for_model::<MadeUpRouted>()
//!     .with_tensors(tensors.stored_as::<Dense>())
//!     .on(gpu)
//!     .with_experts(|experts| experts.cached_in(Pinned))
//!     .build();
//! # }
//! ```

pub mod layout;
mod loading;

use std::{
    fs::File,
    io::BufWriter,
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};

use rheon_core::{
    Backend, Blocks, Error, ExpertCatalog, ExpertKey, ExpertStore, Experts, Lease, Priority,
    Result, TensorSource, prepare::bytes,
};
use rheon_experts::{
    self as experts, Clearing, Fading, Keep, Ranked, Reader, Recording, SlotSize, SourceReader,
    Stacked, Ways,
};
use rheon_experts_ssd::{self as ssd, Origin as _, Reads, Source, contiguous};
use rheon_settings::Sections;

use super::{
    StoreError,
    sections::{CacheSettings, FadingSettings, LayoutSettings, SizesSettings, SourceSettings},
};

pub use layout::{EvictedBy, MakeLayout};
pub use loading::{LoadingStrategy, OnDemand};

/// The store that a builder makes unless told otherwise, of experts `X` on backend `B`, of tensors `T`.
pub type Store<B, X, T> = <EqualSlots as MakeStore<B, X, T>>::Store;

/// A model's experts, as a store's sources are opened for them: in a folder, if they have one, and among the tensors `T` that the
/// builder is given.
pub struct ExpertFiles<'a, X: Experts, T> {
    /// The experts: every one, those that only another rank holds too, or on a rank that serves, those that its folder describes.
    pub catalog: Arc<ExpertCatalog<X>>,
    /// The folder they are in, which other sources are copies of; none for tensors given without one.
    pub dir: Option<&'a Path>,
    /// Every way in which it, or another folder of them, may keep them.
    pub ways: &'a Ways,
    /// The tensors of that folder, as the model reads its experts' of them: each expert's slice of a stack named as its own.
    pub view: &'a Stacked<&'a T>,
}

/// What makes a rank's store of experts `X` among tensors `T` on backend `B`: first it opens what the experts are read from, which says those the rank
/// holds, then, once it is known which of them the rank runs, it makes the store for those. Beside the store it gives what the builder
/// does with one: readying what the rank runs, and what a report says of it. The store may outlive what it was made of, as threads
/// read for it.
#[diagnostic::on_unimplemented(
    message = "`{Self}` doesn't make a store of the experts `{X}` on the backend `{B}` of the tensors `{T}`",
    label = "chosen with `cached_in`",
    note = "a store's maker implements `rheon::builder::store::MakeStore`, as `EqualSlots` does"
)]
pub trait MakeStore<B: Backend, X: Experts, T>: Sized {
    /// What it reads of the settings.
    type Settings: Sections;
    /// What experts are read from, opened.
    type Opened;
    /// The store.
    type Store: ExpertStore<B> + 'static;

    /// Opens what the experts of `files` are read from.
    fn open(self, files: ExpertFiles<'_, X, T>, settings: &Self::Settings) -> Result<Self::Opened>;

    /// Whether what it `opened` holds the expert `key`.
    fn has(opened: &Self::Opened, key: ExpertKey) -> bool;

    /// The slots that any expert may use of a store made of what it `opened`, without those that some take for good, if they are a fixed
    /// number whichever experts it is made for. A step can't ask for more experts at once. By default it doesn't say.
    fn slots(opened: &Self::Opened, settings: &Self::Settings) -> Result<Option<usize>> {
        let _ = (opened, settings);
        Ok(None)
    }

    /// The room that a store made of what it `opened` for `owned` will take, as [`room`](Self::room) says it then: asked before any store
    /// is made, so that what doesn't fit is refused before it takes anything.
    fn size(
        opened: &Self::Opened,
        owned: &[ExpertKey],
        settings: &Self::Settings,
    ) -> Result<[usize; 2]>;

    /// The file that the store will record in, if it will, which no other store may. By default none.
    fn records(settings: &Self::Settings) -> Option<&Path> {
        let _ = settings;
        None
    }

    /// Makes the store on `backend` for `owned`, the experts that the rank runs, by layer and number, each of which it
    /// [has](Self::has): loads those that are to be loaded first, and has them stay if they are to and it can.
    fn make(
        opened: Self::Opened,
        backend: &Arc<B>,
        owned: &[ExpertKey],
        settings: &Self::Settings,
    ) -> Result<Made<Self::Store>>;

    /// The room of `store`: its slots, and bytes of each.
    fn room(store: &Self::Store) -> [usize; 2];

    /// What `store` read so far. By default it doesn't say.
    fn read(store: &Self::Store) -> BySource {
        let _ = store;
        BySource::default()
    }
}

/// A store made for what its rank runs.
pub struct Made<S> {
    /// The store.
    pub store: Arc<S>,
    /// Whether it holds the experts that the rank runs for good.
    pub stays: bool,
    /// Its recording, if it records. Last, so that if nobody saves it, it saves what the rest let go of.
    pub saved: Option<Saved>,
}

impl<S> Made<S> {
    /// The same store as `into` makes of it.
    fn map<N>(self, into: impl FnOnce(Arc<S>) -> N) -> Made<N> {
        Made {
            store: Arc::new(into(self.store)),
            stays: self.stays,
            saved: self.saved,
        }
    }

    /// Saves the store's recording, if it records.
    pub fn save(&self) -> Result<(), StoreError> {
        self.saved.as_ref().map_or(Ok(()), Saved::save)
    }
}

/// What was read so far, by source, in the order of the sources.
#[derive(Clone, Debug, Default)]
pub struct BySource {
    /// Bytes of experts read from each.
    pub bytes: Vec<u64>,
    /// The reads from each, by how.
    pub reads: Vec<Reads>,
}

/// What opens a reader of experts `X` among tensors `T` for a store that loads them when they are asked for ([`Cache::read_by`]).
#[diagnostic::on_unimplemented(
    message = "`{Self}` doesn't open a reader of the experts `{X}` of the tensors `{T}`",
    label = "chosen with `read_by` or `read_using`",
    note = "a reader's maker implements `rheon::builder::store::MakeReader`, as `Disks` and `Given` do; `Given` reads tensors that it can hold, such as an `Arc` of them"
)]
pub trait MakeReader<X: Experts, T>: Sized {
    /// What it reads of the settings.
    type Settings: Sections;
    /// The reader.
    type Reader: Reader + 'static;

    /// Opens it for the experts of `files`.
    fn open(self, files: ExpertFiles<'_, X, T>, settings: &Self::Settings) -> Result<Self::Reader>;

    /// What `reader` read so far. By default it doesn't say.
    fn read(reader: &Self::Reader) -> BySource {
        let _ = reader;
        BySource::default()
    }
}

/// What makes a rule of which experts a store keeps ([`Cache::evicted_by`]): a rule made already makes itself.
pub trait MakeRule {
    /// What it reads of the settings.
    type Settings: Sections;
    /// The rule.
    type Rule: Keep + 'static;

    /// Makes it as `settings` say.
    fn rule(self, settings: &Self::Settings) -> Result<Self::Rule>;
}

impl<K: Keep + 'static> MakeRule for K {
    type Settings = ();
    type Rule = K;

    fn rule(self, (): &()) -> Result<K> {
        Ok(self)
    }
}

/// Makes the rule that drops the least used as uses fade ([`experts::Faded`]), fading as the settings say.
#[derive(Clone, Copy, Debug, Default)]
pub struct Faded;

impl MakeRule for Faded {
    type Settings = FadingSettings;
    type Rule = experts::Faded;

    fn rule(self, settings: &FadingSettings) -> Result<experts::Faded> {
        let [fast, slow, weight] = settings.fading;
        experts::Faded::new(Fading {
            half_lives: [fast, slow],
            weight,
        })
    }
}

/// Opens the disks that experts are read from past the system's cache ([`ssd::Disks`]).
#[derive(Clone, Copy, Debug, Default)]
pub struct Disks;

impl<X: Experts, T> MakeReader<X, T> for Disks {
    type Settings = SourceSettings;
    type Reader = ssd::Disks<X>;

    /// Each of `sources` in turn, each found as it keeps the experts, each one's origin agreeing with that of the experts'
    /// folder and with every other's; or that folder alone if none are named. Fails for experts without a folder.
    fn open(
        self,
        files: ExpertFiles<'_, X, T>,
        settings: &SourceSettings,
    ) -> Result<ssd::Disks<X>> {
        let ExpertFiles {
            catalog, dir, ways, ..
        } = files;
        let dir = dir.ok_or_else(|| Error::request(StoreError::Folder))?;
        let mut disks = ssd::Disks::new(catalog)
            .kept(ways)
            .whole_records(settings.whole_records);
        if settings.sources.is_empty() {
            return disks.with(Source::open(dir)?);
        }
        // Every source's origin agrees with the experts' folder's and every other's.
        let reference = Source::open(dir)?;
        let mut opened: Vec<Source> = Vec::with_capacity(settings.sources.len());
        for dir in &settings.sources {
            let source = Source::open(dir)?.of(&reference)?;
            for other in &opened {
                contiguous::agree(&source.origin()?, &other.origin()?, dir)?;
            }
            opened.push(source);
        }
        for source in opened {
            disks = disks.with(source)?;
        }
        Ok(disks)
    }

    fn read(reader: &ssd::Disks<X>) -> BySource {
        BySource {
            bytes: reader.bytes(),
            reads: reader.reads_by_source(),
        }
    }
}

/// Reads experts from the tensors the builder is given, as the model reads them, in place of their folder's files: one that holds them in
/// memory, or that has mapped them. A store holds what it reads from for as long as it lives, so it holds a clone of the tensors: an
/// `Arc` of them shares them, where a bare `TensorFile` would be copied whole.
#[derive(Clone, Copy, Debug, Default)]
pub struct Given;

impl<X, T> MakeReader<X, T> for Given
where
    X: Experts,
    T: TensorSource + Clone + Send + Sync + 'static,
{
    type Settings = ();
    type Reader = SourceReader<X, Stacked<T>>;

    /// What `files` view, held: each expert's tensors as the model reads them, a slice of a stack among them. It has an expert of the
    /// catalog if they hold every tensor of its record.
    fn open(self, files: ExpertFiles<'_, X, T>, (): &()) -> Result<Self::Reader> {
        let view = Stacked {
            source: files.view.source.clone(),
            stacks: files.view.stacks.clone(),
        };
        Ok(SourceReader::new(files.catalog, view))
    }
}

/// Makes a store that holds experts in slots laid out as `L` says, evicts by the rule that `E` makes, reads from what `R` opens, and loads
/// by the strategy `S`. Named by its layout: [`EqualSlots`], [`Arena`], [`SizedSlots`], or [`FromSettings`].
#[derive(Clone, Copy, Debug)]
pub struct Cache<L, E = Faded, R = Disks, S = OnDemand> {
    layout: L,
    eviction: E,
    reader: R,
    loading: S,
}

/// Slots that are each as large as the largest expert: `store.gib` of them, or `store.slots`. The cache that a builder takes unless told
/// otherwise.
pub type EqualSlots<E = Faded, R = Disks, S = OnDemand> = Cache<layout::Equal, E, R, S>;

/// Slots that are each as large as their expert, in an arena of `store.gib`: for experts of unlike sizes. Neighbours that are worth least
/// together leave for one that fits nowhere, unless [`clearing`](Cache::clearing) says otherwise.
pub type Arena<E = Faded, R = Disks, S = OnDemand> = Cache<layout::Arena, E, R, S>;

/// Slots of a few sizes, so many of each ([`of`](Cache::of)): for experts of a few sizes, whose uses are known well enough to divide the
/// memory by.
pub type SizedSlots<E = Faded, R = Disks, S = OnDemand> = Cache<layout::Sized, E, R, S>;

/// Whichever of [`EqualSlots`], [`Arena`] and [`SizedSlots`] `store.layout` says, made of the same parts otherwise
/// ([`laid_out_as_set`](Cache::laid_out_as_set)): for a program whose user chooses. Its rule has to be [`Ranked`], as it may be any.
#[derive(Clone, Copy, Debug)]
pub struct FromSettings<E = Faded, R = Disks, S = OnDemand>(EqualSlots<E, R, S>);

impl Default for FromSettings {
    fn default() -> Self {
        EqualSlots::default().laid_out_as_set()
    }
}

/// Evicting what is used least as uses fade, reading the experts' disks, and loading on demand.
impl<L: Default> Default for Cache<L> {
    fn default() -> Self {
        Self::laid_out(L::default())
    }
}

impl<L> Cache<L> {
    /// The same, with slots laid out by `layout`.
    pub const fn laid_out(layout: L) -> Self {
        Self {
            layout,
            eviction: Faded,
            reader: Disks,
            loading: OnDemand,
        }
    }
}

impl SizedSlots {
    /// So many slots of each of `sizes`, one of which holds the largest expert.
    pub fn of(sizes: impl IntoIterator<Item = SlotSize>) -> Self {
        Self::laid_out(layout::Sized(sizes.into_iter().collect()))
    }
}

impl<E, R, S> EqualSlots<E, R, S> {
    /// The same, but laid out as the settings say.
    pub const fn laid_out_as_set(self) -> FromSettings<E, R, S> {
        FromSettings(self)
    }
}

impl<E, R, S> Arena<E, R, S> {
    /// The same, where those experts leave that `clearing` says for one that fits nowhere.
    #[must_use]
    pub const fn clearing(mut self, clearing: Clearing) -> Self {
        self.layout.clearing = clearing;
        self
    }
}

impl<L, E, R, S> Cache<L, E, R, S> {
    /// The same, evicting by the rule that `eviction` makes, or by one made already ([`Keep`]).
    pub fn evicted_by<N: MakeRule>(self, eviction: N) -> Cache<L, N, R, S>
    where
        L: EvictedBy<N::Rule>,
    {
        Cache {
            layout: self.layout,
            eviction,
            reader: self.reader,
            loading: self.loading,
        }
    }

    /// The same, evicting [by](Self::evicted_by) the default `N`.
    pub fn evicted_using<N: MakeRule + Default>(self) -> Cache<L, N, R, S>
    where
        L: EvictedBy<N::Rule>,
    {
        self.evicted_by(N::default())
    }

    /// The same, reading experts with what `reader` opens ([`MakeReader`]).
    pub fn read_by<N>(self, reader: N) -> Cache<L, E, N, S> {
        Cache {
            layout: self.layout,
            eviction: self.eviction,
            reader,
            loading: self.loading,
        }
    }

    /// The same, reading [by](Self::read_by) the default `N`.
    pub fn read_using<N: Default>(self) -> Cache<L, E, N, S> {
        self.read_by(N::default())
    }

    /// The same, whose experts get into its slots as `loading` says ([`LoadingStrategy`]).
    pub fn loaded_by<N>(self, loading: N) -> Cache<L, E, R, N> {
        Cache {
            layout: self.layout,
            eviction: self.eviction,
            reader: self.reader,
            loading,
        }
    }

    /// The same, loading [by](Self::loaded_by) the default `N`.
    pub fn loaded_using<N: Default>(self) -> Cache<L, E, R, N> {
        self.loaded_by(N::default())
    }

    /// The same, laid out by `layout`.
    fn within<N>(self, layout: N) -> Cache<N, E, R, S> {
        Cache {
            layout,
            eviction: self.eviction,
            reader: self.reader,
            loading: self.loading,
        }
    }

    /// The same, its reader opened for the experts of `files`.
    fn opened<X: Experts, T>(
        self,
        files: ExpertFiles<'_, X, T>,
        settings: &R::Settings,
    ) -> Result<Cache<L, E, R::Reader, S>>
    where
        R: MakeReader<X, T>,
    {
        Ok(Cache {
            reader: self.reader.open(files, settings)?,
            layout: self.layout,
            eviction: self.eviction,
            loading: self.loading,
        })
    }
}

// The rule, the reader and the store of a cache's parts, and the store made.
type RuleOf<E> = <E as MakeRule>::Rule;
type ReaderOf<X, T, R> = <R as MakeReader<X, T>>::Reader;
type LoadedOf<B, S, R, K, L> =
    <S as LoadingStrategy<B>>::Store<R, K, <L as MakeLayout<B, K>>::Room>;
type MadeOf<B, S, R, E, L> = Made<LoadedOf<B, S, R, RuleOf<E>, L>>;

impl<L, E: MakeRule, R: Reader + 'static, S> Cache<L, E, R, S> {
    /// The room that `settings` give it for `owned`; none for a rank that runs no experts.
    fn size_for<B: Backend>(
        &self,
        owned: &[ExpertKey],
        settings: &L::Settings,
    ) -> Result<[usize; 2]>
    where
        L: MakeLayout<B, E::Rule>,
    {
        let largest = self.reader.size();
        if owned.is_empty() {
            return Ok([0, largest]);
        }
        self.layout.size(settings, largest)
    }

    /// The store for `owned`, with `room`, as `settings` say. Its experts stay if `load.stay` and it has room for every
    /// one of them.
    fn started<B: Backend, A, Q>(
        self,
        backend: &Arc<B>,
        owned: &[ExpertKey],
        room: [usize; 2],
        settings: &CacheSettings<A, E::Settings, Q, S::Settings>,
    ) -> Result<MadeOf<B, S, R, E, L>>
    where
        L: MakeLayout<B, E::Rule>,
        S: LoadingStrategy<B>,
    {
        let rule = self.eviction.rule(&settings.eviction)?;
        let cache = self.layout.store(backend, room, self.reader, rule)?;

        // As it is to be before anything is loaded.
        let cache = if settings.store.all_ready {
            cache.with_all_ready()
        } else {
            cache
        };
        let record = (settings.store.record.as_ref()).map(|to| (Recording::new(), to.clone()));
        if let Some((recording, _)) = &record {
            cache.record(Arc::clone(recording));
        }
        let stays = settings.stay.stay && cache.room_for(owned)? == owned.len();
        cache.set_stay(stays);

        let store = self.loading.start(cache, owned, &settings.loading)?;
        Ok(Made {
            store: Arc::new(store),
            stays,
            // Only now, as a file there already is replaced even if this is dropped.
            saved: record.map(|(recording, to)| Saved::new(recording, to)),
        })
    }
}

impl<B, X, T, L, E, R, S> MakeStore<B, X, T> for Cache<L, E, R, S>
where
    B: Backend,
    X: Experts,
    L: MakeLayout<B, E::Rule>,
    E: MakeRule,
    R: MakeReader<X, T>,
    S: LoadingStrategy<B>,
{
    type Settings = CacheSettings<L::Settings, E::Settings, R::Settings, S::Settings>;
    type Opened = Cache<L, E, R::Reader, S>;
    type Store = LoadedOf<B, S, R::Reader, E::Rule, L>;

    fn open(self, files: ExpertFiles<'_, X, T>, settings: &Self::Settings) -> Result<Self::Opened> {
        self.opened(files, &settings.reader)
    }

    fn has(opened: &Self::Opened, key: ExpertKey) -> bool {
        opened.reader.has(key)
    }

    fn slots(opened: &Self::Opened, settings: &Self::Settings) -> Result<Option<usize>> {
        let slots = (opened.layout).slots(&settings.layout, opened.reader.size())?;
        Ok(slots.and_then(|slots| opened.loading.slots(slots, &settings.loading)))
    }

    fn size(
        opened: &Self::Opened,
        owned: &[ExpertKey],
        settings: &Self::Settings,
    ) -> Result<[usize; 2]> {
        opened.size_for::<B>(owned, &settings.layout)
    }

    fn records(settings: &Self::Settings) -> Option<&Path> {
        settings.store.record.as_deref()
    }

    fn make(
        opened: Self::Opened,
        backend: &Arc<B>,
        owned: &[ExpertKey],
        settings: &Self::Settings,
    ) -> Result<Made<Self::Store>> {
        let room = opened.size_for::<B>(owned, &settings.layout)?;
        opened.started(backend, owned, room, settings)
    }

    fn room(store: &Self::Store) -> [usize; 2] {
        S::cache(store).room()
    }

    fn read(store: &Self::Store) -> BySource {
        R::read(S::cache(store).reader())
    }
}

/// A store whose slots are laid out in one of three ways, each of which it holds by a store of its own.
pub enum LaidOut<Q, A, Z> {
    /// Each as large as the largest expert.
    Equal(Q),
    /// Each as large as its expert.
    Arena(A),
    /// Each of one of a few sizes.
    Sized(Z),
}

/// What an expression is of the store that a [`LaidOut`] holds.
macro_rules! whichever {
    ($laid:expr, $store:pat => $of:expr) => {
        match $laid {
            LaidOut::Equal($store) => $of,
            LaidOut::Arena($store) => $of,
            LaidOut::Sized($store) => $of,
        }
    };
}

impl<B, Q, A, Z> ExpertStore<B> for LaidOut<Q, A, Z>
where
    B: Backend,
    Q: ExpertStore<B>,
    A: ExpertStore<B>,
    Z: ExpertStore<B>,
{
    fn request(&self, layer: u16, ids: &[u16], prio: Priority) -> Result<Vec<Lease<B>>> {
        whichever!(self, store => store.request(layer, ids, prio))
    }

    fn request_for(
        &self,
        layer: u16,
        ids: &[u16],
        rows: usize,
        used: &[usize],
        prio: Priority,
    ) -> Result<Vec<Lease<B>>> {
        whichever!(self, store => store.request_for(layer, ids, rows, used, prio))
    }

    fn stay(&self, layer: u16) -> Result<Vec<Lease<B>>> {
        whichever!(self, store => store.stay(layer))
    }

    fn kept(&self, layer: u16, need: usize) -> Result<Vec<Lease<B>>> {
        whichever!(self, store => store.kept(layer, need))
    }
}

/// Slots of the sizes that `given` says.
fn slot_sizes(given: &SizesSettings) -> Result<layout::Sized> {
    let sizes = given.sizes.iter().map(|size| {
        Ok(SlotSize {
            bytes: bytes(size.kib, 1024)?,
            slots: size.slots,
        })
    });
    Ok(layout::Sized(sizes.collect::<Result<_>>()?))
}

impl<B, X, T, E, R, S> MakeStore<B, X, T> for FromSettings<E, R, S>
where
    B: Blocks,
    X: Experts,
    E: MakeRule<Rule: Ranked>,
    R: MakeReader<X, T>,
    S: LoadingStrategy<B>,
{
    type Settings = CacheSettings<LayoutSettings, E::Settings, R::Settings, S::Settings>;
    type Opened = EqualSlots<E, R::Reader, S>;
    type Store = LaidOut<
        Arc<LoadedOf<B, S, ReaderOf<X, T, R>, RuleOf<E>, layout::Equal>>,
        Arc<LoadedOf<B, S, ReaderOf<X, T, R>, RuleOf<E>, layout::Arena>>,
        Arc<LoadedOf<B, S, ReaderOf<X, T, R>, RuleOf<E>, layout::Sized>>,
    >;

    fn open(self, files: ExpertFiles<'_, X, T>, settings: &Self::Settings) -> Result<Self::Opened> {
        self.0.opened(files, &settings.reader)
    }

    fn has(opened: &Self::Opened, key: ExpertKey) -> bool {
        opened.reader.has(key)
    }

    fn slots(opened: &Self::Opened, settings: &Self::Settings) -> Result<Option<usize>> {
        let largest = opened.reader.size();
        let slots = match &settings.layout {
            LayoutSettings::Equal(room) => {
                MakeLayout::<B, E::Rule>::slots(&layout::Equal, room, largest)?
            }
            LayoutSettings::Arena(room) => {
                MakeLayout::<B, E::Rule>::slots(&layout::Arena::default(), room, largest)?
            }
            LayoutSettings::Sized(sizes) => {
                MakeLayout::<B, E::Rule>::slots(&slot_sizes(sizes)?, &(), largest)?
            }
        };
        let loading = &opened.loading;
        Ok(slots.and_then(|slots| loading.slots(slots, &settings.loading)))
    }

    fn size(
        opened: &Self::Opened,
        owned: &[ExpertKey],
        settings: &Self::Settings,
    ) -> Result<[usize; 2]> {
        let largest = opened.reader.size();
        if owned.is_empty() {
            return Ok([0, largest]);
        }
        match &settings.layout {
            LayoutSettings::Equal(room) => {
                MakeLayout::<B, E::Rule>::size(&layout::Equal, room, largest)
            }
            LayoutSettings::Arena(room) => {
                MakeLayout::<B, E::Rule>::size(&layout::Arena::default(), room, largest)
            }
            LayoutSettings::Sized(sizes) => {
                MakeLayout::<B, E::Rule>::size(&slot_sizes(sizes)?, &(), largest)
            }
        }
    }

    fn records(settings: &Self::Settings) -> Option<&Path> {
        settings.store.record.as_deref()
    }

    fn make(
        opened: Self::Opened,
        backend: &Arc<B>,
        owned: &[ExpertKey],
        settings: &Self::Settings,
    ) -> Result<Made<Self::Store>> {
        let room = <Self as MakeStore<B, X, T>>::size(&opened, owned, settings)?;
        Ok(match &settings.layout {
            LayoutSettings::Equal(_) => {
                let cache = opened.within(layout::Equal);
                let made = cache.started(backend, owned, room, settings)?;
                made.map(LaidOut::Equal)
            }
            LayoutSettings::Arena(_) => {
                let cache = opened.within(layout::Arena::default());
                let made = cache.started(backend, owned, room, settings)?;
                made.map(LaidOut::Arena)
            }
            LayoutSettings::Sized(sizes) => {
                let cache = opened.within(slot_sizes(sizes)?);
                let made = cache.started(backend, owned, room, settings)?;
                made.map(LaidOut::Sized)
            }
        })
    }

    fn room(store: &Self::Store) -> [usize; 2] {
        whichever!(store, store => S::cache(store).room())
    }

    fn read(store: &Self::Store) -> BySource {
        whichever!(store, store => R::read(S::cache(store).reader()))
    }
}

/// A store's recording, to be saved to its file once the engine has let go of what it held ([`Saved::save`]); if it isn't, it is
/// saved as well as it can be when this is dropped.
pub struct Saved {
    recording: Arc<Recording>,
    to: PathBuf,
    /// Whether [`Saved::save`] was called: then dropping it saves nothing, as what that call made of it stands.
    tried: AtomicBool,
}

/// How long saving waits for loads still under way to end.
const SETTLING: Duration = Duration::from_secs(10);

impl Saved {
    /// Saves `recording` in the file `to`.
    pub const fn new(recording: Arc<Recording>, to: PathBuf) -> Self {
        Self {
            recording,
            to,
            tried: AtomicBool::new(false),
        }
    }

    /// The recording.
    pub const fn recording(&self) -> &Arc<Recording> {
        &self.recording
    }

    /// Saves the recording, once every load issued has ended: after the engine has let go of what it held.
    pub fn save(&self) -> Result<(), StoreError> {
        self.tried.store(true, Ordering::Relaxed);
        if !self.recording.settled(SETTLING) {
            return Err(StoreError::Unsettled(SETTLING));
        }
        self.write()
    }

    /// Create and flush the recording, preserving which operation failed.
    fn write(&self) -> Result<(), StoreError> {
        let file = File::create(&self.to).map_err(|source| StoreError::Create {
            path: self.to.clone(),
            source,
        })?;
        self.recording
            .write(BufWriter::new(file))
            .map_err(|source| StoreError::Write {
                path: self.to.clone(),
                source,
            })
    }
}

impl Drop for Saved {
    /// Saves what nobody tried to, as well as it can.
    fn drop(&mut self) {
        if self.tried.load(Ordering::Relaxed) {
            return;
        }
        if let Err(error) = self.write() {
            eprintln!("{error}");
        }
    }
}

#[cfg(test)]
mod tests {
    use std::{assert_matches, error::Error as _, fs};

    use rheon_core::TensorFile;
    use rheon_experts::Stacks;
    use rheon_experts_ssd::contiguous::{self, VerificationError, Writing};
    use rheon_testing::cause;
    use serde_json::json;

    use super::*;
    #[cfg(feature = "backend-cpu")]
    use crate::builder::sections::RoomSettings;
    use crate::migrate::fixture::{Folder, catalog};

    fn settings(sources: &[&Path]) -> SourceSettings {
        serde_json::from_value(json!({"whole_records": true, "sources": sources})).unwrap()
    }

    /// The disks that `settings` name for the experts of `dir`, if they have a folder, as `catalog` has them.
    fn disks<X: Experts>(
        catalog: &Arc<ExpertCatalog<X>>,
        dir: Option<&Path>,
        settings: &SourceSettings,
    ) -> Result<ssd::Disks<X>> {
        let view = Stacked {
            source: &TensorFile::default(),
            stacks: Stacks::default(),
        };
        let files = ExpertFiles {
            catalog: Arc::clone(catalog),
            dir,
            ways: &Ways::default(),
            view: &view,
        };
        Disks.open(files, settings)
    }

    #[cfg(feature = "backend-cpu")]
    #[test]
    fn a_store_holds_what_its_budget_holds_or_exactly_its_slots() {
        let catalog = catalog();
        let experts = Folder::new("slots", false);
        let backend = Arc::new(rheon_backend_cpu::Backend::new());
        let held = catalog
            .layout(ExpertKey {
                layer: 0,
                expert: 0,
            })
            .unwrap()
            .size();
        let mut given_settings: RoomSettings = serde_json::from_value(json!({"gib": 0})).unwrap();
        for (given, want) in [(None, 0), (Some(3), 3)] {
            given_settings.slots = given;
            let disks = disks(&catalog, Some(&experts.0), &settings(&[])).unwrap();
            let rule = experts::Recent::default();
            let by =
                <layout::Equal as MakeLayout<rheon_backend_cpu::Backend, experts::Recent>>::size;
            let room = by(&layout::Equal, &given_settings, disks.size()).unwrap();
            let store = layout::Equal.store(&backend, room, disks, rule).unwrap();
            assert_eq!(
                (store.slots(), store.slot_bytes()),
                (want, held),
                "{given:?}"
            );
        }
    }

    #[test]
    fn sources_are_read_as_named_and_checked_as_copies_of_the_experts_folder() {
        let catalog = catalog();
        let experts = Folder::new("experts", false);
        let beside = Folder::new("beside", false);
        let copy = beside.0.join("copy");
        contiguous::write(
            &catalog,
            &experts.0,
            &Ways::default(),
            &copy,
            &Writing::default(),
        )
        .unwrap();
        let plain = Folder::new("plain", false);
        let opened = |named: &[&Path]| disks(&catalog, Some(&experts.0), &settings(named));
        // None named: the experts' folder alone. Then the copy alone, then both.
        for (named, count) in [
            (vec![], 1),
            (vec![copy.as_path()], 1),
            (vec![&experts.0, copy.as_path()], 2),
            (vec![&plain.0], 1),
        ] {
            let disks = opened(&named).unwrap();
            assert!(disks.has(ExpertKey {
                layer: 0,
                expert: 1
            }));
            assert_eq!(disks.bytes().len(), count, "{named:?}");
        }
        // A plain folder or a copy of another checkpoint isn't a copy of the experts' folder.
        let other = Folder::new("other", true);
        let other_copy = beside.0.join("other-copy");
        contiguous::write(
            &catalog,
            &other.0,
            &Ways::default(),
            &other_copy,
            &Writing::default(),
        )
        .unwrap();
        for named in [&other.0, &other_copy] {
            let got = opened(&[named]);
            assert_matches!(got, Err(ref error) if matches!(cause::<VerificationError>(error),VerificationError::OriginFile {..}), "{named:?}");
        }
        // The experts' folder is opened as what it is, named or not: a manifest there that can't be read fails.
        fs::write(experts.0.join(contiguous::MANIFEST), b"not json").unwrap();
        for named in [vec![], vec![experts.0.as_path()]] {
            assert!(opened(&named).is_err(), "{named:?}");
        }
        fs::remove_file(experts.0.join(contiguous::MANIFEST)).unwrap();
        // Two sources that agree with the experts' folder, sharing none of its file names, but not with each other.
        let (one, two) = (Folder::new("one", false), Folder::new("two", true));
        for folder in [&one, &two] {
            fs::rename(
                folder.0.join("a.safetensors"),
                folder.0.join("x.safetensors"),
            )
            .unwrap();
        }
        for named in [one.0.as_path(), two.0.as_path()] {
            opened(&[named]).unwrap();
        }
        let both = opened(&[&one.0, &two.0]);
        assert_matches!(both, Err(ref error) if matches!(cause::<VerificationError>(error),VerificationError::OriginFile {..}));
        // `copies` is refused, naming its replacement.
        let got = serde_json::from_value::<SourceSettings>(json!({"copies": [copy]}));
        let error = got.unwrap_err();
        assert!(error.is_data());
        assert!(error.to_string().contains("store.sources"), "{error}");
        serde_json::from_value::<SourceSettings>(json!({"copies": null})).unwrap();
    }

    #[test]
    fn experts_without_a_folder_arent_read_from_disks() {
        let catalog = catalog();
        let got = disks(&catalog, None, &settings(&[]));
        assert_matches!(got, Err(Error::Request(cause)) if matches!(cause.source().and_then(|e|e.downcast_ref()),Some(StoreError::Folder)));
    }

    #[cfg(feature = "backend-cpu")]
    mod asks {
        use std::{borrow::Cow, ops::Range};

        use super::*;

        /// A reader that knows whether it has an expert without its parts, which it can't say.
        struct Knows;

        impl Reader for Knows {
            fn size(&self) -> usize {
                0
            }

            fn has(&self, key: ExpertKey) -> bool {
                key.expert == 1
            }

            fn parts(&self, key: ExpertKey) -> Result<Vec<Range<usize>>> {
                panic!("{key:?}'s parts")
            }

            fn read(&self, key: ExpertKey, _: usize) -> Result<Cow<'_, [u8]>> {
                panic!("{key:?}'s bytes")
            }
        }

        /// Opens it.
        struct OpensKnows;

        impl<X: Experts, T> MakeReader<X, T> for OpensKnows {
            type Settings = ();
            type Reader = Knows;

            fn open(self, _: ExpertFiles<'_, X, T>, (): &()) -> Result<Knows> {
                Ok(Knows)
            }
        }

        #[test]
        fn a_store_asks_its_reader_alone_whether_it_has_an_expert() {
            /// Whether a store of the experts of `_` over [`Knows`] has expert `expert`.
            fn has<X: Experts>(_: &ExpertCatalog<X>, expert: u16) -> bool {
                type Over = EqualSlots<Faded, OpensKnows>;
                let key = ExpertKey { layer: 0, expert };
                <Over as MakeStore<rheon_backend_cpu::Backend, X, ()>>::has(
                    &EqualSlots::default().read_by(Knows),
                    key,
                )
            }
            let catalog = catalog();
            assert!(has(&catalog, 1) && !has(&catalog, 0));
        }
    }
}
