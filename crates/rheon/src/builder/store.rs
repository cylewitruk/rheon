//! What makes a rank's store of experts, for the builder's [`cached_in`](super::ExpertChoices::cached_in): [`MakeStore`], in two
//! phases, and [`Cache`], which holds as much as it is told to. A cache is made of four parts, each of which can be replaced:
//!
//! | Part | Chosen with | Unless told otherwise | Others |
//! | ---- | ---- | ---- | ---- |
//! | Where its slots lie | The cache's name | None: a cache has no room unless told | [`EqualSlots`], [`Arena`], [`SizedSlots`] |
//! | What is evicted | [`evicted_by`](Cache::evicted_by) | [`Faded`] | Any [`Keep`] ([`MakeRule`]) |
//! | What it is read from | [`read_by`](Cache::read_by) | [`Disks`] | [`Given`] ([`MakeReader`]) |
//! | How it is loaded | [`loaded_by`](Cache::loaded_by) | [`OnDemand`] | [`LoadingStrategy`] |
//!
//! Each `_by` takes a part, and its `_using` makes the one named, by its `Default`:
//!
//! ```
//! use rheon::{builder::store::{Arena, Disks, Faded, OnDemand}, cluster::gib, experts_store::Clearing};
//!
//! let _ = Arena::with_room(gib(40))
//!     .clearing(Clearing::Least)
//!     .evicted_by(Faded::new().with_half_lives(4.0, 16.0))
//!     .read_using::<Disks>()
//!     .loaded_by(OnDemand::new().with_readers(8).with_preload());
//! ```
//!
//! An arena and slots of a few sizes evict what is worth least, so a rule that doesn't say what that is doesn't compile:
//!
//! ```compile_fail,E0277
//! use rheon::{builder::store::Arena, cluster::gib, experts_store::Recent};
//!
//! let _ = Arena::with_room(gib(40)).evicted_using::<Recent>();
//! ```
//!
//! How much memory a model's experts may take is nobody's to guess, so an engine with routed experts doesn't build until it is told
//! what keeps them:
//!
//! ```compile_fail,E0277
//! # use rheon::{Dense, Engine, builder::{Opens, RoutedBackend}, cluster::{Device, InMemory}, family::Tensors};
//! # use rheon::{layers::base::ChooseTokens, safetensors::Checkpoint, testing::{self, MadeUpRouted, RoutedOps}};
//! # fn roomless<D>(gpu: &Device<D, InMemory>, tensors: Tensors<Checkpoint<Vec<u8>>>)
//! # where D: Opens<Backend: RoutedBackend<testing::Experts> + RoutedOps + ChooseTokens> {
//! let ready = Engine::for_model::<MadeUpRouted>()
//!     .with_tensors(tensors.stored_as::<Dense>())
//!     .on(gpu)
//!     .build();
//! # }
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
//! #     type Opened = ();
//! #     type Store = Resident<B>;
//! #     fn open(self, _: ExpertFiles<'_, X, T>) -> Result<()> { Ok(()) }
//! #     fn has((): &(), _: ExpertKey) -> bool { true }
//! #     fn size((): &(), _: &[ExpertKey]) -> Result<[usize; 2]> { Ok([0; 2]) }
//! #     fn make((): (), _: &Arc<B>, _: &[ExpertKey]) -> Result<Made<Resident<B>>> { todo!() }
//! #     fn room(_: &Resident<B>) -> [usize; 2] { [0; 2] }
//! }
//!
//! # fn unpinned<D>(gpu: &Device<D, InMemory>, tensors: Tensors<Checkpoint<Vec<u8>>>)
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

use rheon_cluster::Gib;
use rheon_core::{
    Backend, Error, ExpertCatalog, ExpertKey, ExpertStore, Experts, Result, TensorSource,
};
use rheon_experts::{
    self as experts, Clearing, Fading, Keep, Reader, Recording, SlotSize, SourceReader, Stacked,
    Ways,
};
use rheon_experts_ssd::{self as ssd, Origin as _, Reads, Source, contiguous};

use self::layout::Budget;
use super::StoreError;

pub use layout::{EvictedBy, MakeLayout};
pub use loading::{LoadingStrategy, OnDemand};

/// The store that [`EqualSlots`] make, of experts `X` on backend `B`, of tensors `T`.
pub type Store<B, X, T> = <EqualSlots as MakeStore<B, X, T>>::Store;

/// No store yet: what a builder starts with. A dense model needs none, and one with routed experts doesn't build with it.
#[derive(Clone, Copy, Debug, Default)]
pub struct NoStore;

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
    pub view: &'a Stacked<Arc<T>>,
}

/// What makes a rank's store of experts `X` among tensors `T` on backend `B`: first it opens what the experts are read from, which says those the rank
/// holds, then, once it is known which of them the rank runs, it makes the store for those. Beside the store it gives what the builder
/// does with one: readying what the rank runs, and what a report says of it. The store may outlive what it was made of, as threads
/// read for it.
#[diagnostic::on_unimplemented(
    message = "`{Self}` doesn't make a store of the experts `{X}` on the backend `{B}` of the tensors `{T}`",
    label = "chosen with `cached_in`",
    note = "a model with routed experts needs a store: add `cached_in(EqualSlots::with_room(…))`",
    note = "a store's maker implements `rheon::builder::store::MakeStore`, as `EqualSlots` does"
)]
pub trait MakeStore<B: Backend, X: Experts, T>: Sized {
    /// What experts are read from, opened, with all that the store is still to be made by.
    type Opened;
    /// The store.
    type Store: ExpertStore<B> + 'static;

    /// Opens what the experts of `files` are read from.
    fn open(self, files: ExpertFiles<'_, X, T>) -> Result<Self::Opened>;

    /// Whether what it `opened` holds the expert `key`.
    fn has(opened: &Self::Opened, key: ExpertKey) -> bool;

    /// The slots that any expert may use of a store made of what it `opened`, without those that some take for good, if they are a fixed
    /// number whichever experts it is made for. A step can't ask for more experts at once. By default it doesn't say.
    fn slots(opened: &Self::Opened) -> Result<Option<usize>> {
        let _ = opened;
        Ok(None)
    }

    /// The room that a store made of what it `opened` for `owned` will take, as [`room`](Self::room) says it then: asked before any store
    /// is made, so that what doesn't fit is refused before it takes anything.
    fn size(opened: &Self::Opened, owned: &[ExpertKey]) -> Result<[usize; 2]>;

    /// The file that a store made of what it `opened` will record in, if it will, which no other store may. By default none.
    fn records(opened: &Self::Opened) -> Option<&Path> {
        let _ = opened;
        None
    }

    /// Makes the store on `backend` for `owned`, the experts that the rank runs, by layer and number, each of which it
    /// [has](Self::has): loads those that are to be loaded first, and has them stay if they are to and it can.
    fn make(
        opened: Self::Opened,
        backend: &Arc<B>,
        owned: &[ExpertKey],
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
    /// The same store as `into` makes of it, for a maker that is made of others.
    pub fn map<N>(self, into: impl FnOnce(Arc<S>) -> N) -> Made<N> {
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
    note = "a reader's maker implements `rheon::builder::store::MakeReader`, as `Disks` and `Given` do; `Given` holds the tensors it reads, so they must be the builder's own, not borrowed"
)]
pub trait MakeReader<X: Experts, T>: Sized {
    /// The reader.
    type Reader: Reader + 'static;

    /// Opens it for the experts of `files`.
    fn open(self, files: ExpertFiles<'_, X, T>) -> Result<Self::Reader>;

    /// What `reader` read so far. By default it doesn't say.
    fn read(reader: &Self::Reader) -> BySource {
        let _ = reader;
        BySource::default()
    }
}

/// What makes a rule of which experts a store keeps ([`Cache::evicted_by`]): a rule made already makes itself.
pub trait MakeRule {
    /// The rule.
    type Rule: Keep + 'static;

    /// Makes it.
    fn rule(self) -> Result<Self::Rule>;
}

impl<K: Keep + 'static> MakeRule for K {
    type Rule = K;

    fn rule(self) -> Result<K> {
        Ok(self)
    }
}

/// Makes the rule that drops the least used as uses fade ([`experts::Faded`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Faded {
    fading: Fading,
}

impl Default for Faded {
    fn default() -> Self {
        Self::new()
    }
}

impl Faded {
    /// Two counts of uses: one halves in 8 steps of a layer, and the other, which counts a fifth as much, in 32.
    pub const fn new() -> Self {
        Self {
            fading: Fading {
                half_lives: [8.0, 32.0],
                weight: 0.2,
            },
        }
    }

    /// The counts halve in `fast` and in `slow` steps of a layer.
    #[must_use]
    pub const fn with_half_lives(mut self, fast: f64, slow: f64) -> Self {
        self.fading.half_lives = [fast, slow];
        self
    }

    /// The slow count counts `weight` times what the fast one does.
    #[must_use]
    pub const fn with_slow_weight(mut self, weight: f64) -> Self {
        self.fading.weight = weight;
        self
    }

    /// How uses fade.
    pub const fn fading(&self) -> Fading {
        self.fading
    }
}

impl MakeRule for Faded {
    type Rule = experts::Faded;

    fn rule(self) -> Result<experts::Faded> {
        experts::Faded::new(self.fading)
    }
}

/// Opens the disks that experts are read from past the system's cache ([`ssd::Disks`]): the experts' own folder, unless it is told
/// [others](Self::of).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Disks {
    sources: Vec<PathBuf>,
    whole_records: bool,
}

impl Disks {
    /// Those of `folders`, in that order: safetensors files, or contiguous copies. None reads the experts' own folder.
    pub fn of<P: Into<PathBuf>>(folders: impl IntoIterator<Item = P>) -> Self {
        Self {
            sources: folders.into_iter().map(Into::into).collect(),
            whole_records: false,
        }
    }

    /// Reads an expert that a source holds in one range as one, in pieces.
    #[must_use]
    pub const fn with_whole_records(mut self) -> Self {
        self.whole_records = true;
        self
    }

    /// The folders that it was told; none for the experts' own.
    pub fn sources(&self) -> &[PathBuf] {
        &self.sources
    }

    /// Whether an expert that a source holds in one range is read as one.
    pub const fn reads_whole_records(&self) -> bool {
        self.whole_records
    }
}

impl<X: Experts, T> MakeReader<X, T> for Disks {
    type Reader = ssd::Disks<X>;

    /// Each of its sources in turn, each found as it keeps the experts, each one's origin agreeing with that of the experts'
    /// folder and with every other's; or that folder alone if it has none. Fails for experts without a folder.
    fn open(self, files: ExpertFiles<'_, X, T>) -> Result<ssd::Disks<X>> {
        let ExpertFiles {
            catalog, dir, ways, ..
        } = files;
        let dir = dir.ok_or_else(|| Error::request(StoreError::Folder))?;
        let mut disks = ssd::Disks::new(catalog)
            .kept(ways)
            .whole_records(self.whole_records);
        if self.sources.is_empty() {
            return disks.with(Source::open(dir)?);
        }
        // Every source's origin agrees with the experts' folder's and every other's.
        let reference = Source::open(dir)?;
        let mut opened: Vec<Source> = Vec::with_capacity(self.sources.len());
        for dir in &self.sources {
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
/// memory, or that has mapped them. The store shares them, and holds them for as long as it lives.
#[derive(Clone, Copy, Debug, Default)]
pub struct Given;

impl<X, T> MakeReader<X, T> for Given
where
    X: Experts,
    T: TensorSource + Send + Sync + 'static,
{
    type Reader = SourceReader<X, Stacked<Arc<T>>>;

    /// What `files` view, held: each expert's tensors as the model reads them, a slice of a stack among them. It has an expert of the
    /// catalog if they hold every tensor of its record.
    fn open(self, files: ExpertFiles<'_, X, T>) -> Result<Self::Reader> {
        Ok(SourceReader::new(files.catalog, files.view.clone()))
    }
}

/// Makes a store that holds experts in slots laid out as `L` says, evicts by the rule that `E` makes, reads from what `R` opens, and loads
/// by the strategy `S`. Named by its layout: [`EqualSlots`], [`Arena`] or [`SizedSlots`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Cache<L, E = Faded, R = Disks, S = OnDemand> {
    layout: L,
    eviction: E,
    reader: R,
    loading: S,
    keeping: Keeping,
}

/// What a cache does with its slots, whatever it is made of.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Keeping {
    /// Whether each is kept ready, in use or not.
    ready: bool,
    /// Whether what is loaded stays, if every expert the rank runs has room.
    stays: bool,
    /// The file that calls and loads are recorded in, if they are.
    recording: Option<PathBuf>,
}

/// Slots that are each as large as the largest expert.
pub type EqualSlots<E = Faded, R = Disks, S = OnDemand> = Cache<layout::Equal, E, R, S>;

/// Slots that are each as large as their expert, in an arena: for experts of unlike sizes. Neighbours that are worth least together leave
/// for one that fits nowhere, unless [`clearing`](Cache::clearing) says otherwise.
pub type Arena<E = Faded, R = Disks, S = OnDemand> = Cache<layout::Arena, E, R, S>;

/// Slots of a few sizes, so many of each ([`of`](Cache::of)): for experts of a few sizes, whose uses are known well enough to divide the
/// memory by.
pub type SizedSlots<E = Faded, R = Disks, S = OnDemand> = Cache<layout::Sized, E, R, S>;

impl EqualSlots {
    /// As many as `memory` holds.
    pub fn with_room(memory: Gib) -> Self {
        Self::laid_out(layout::Equal(Budget::Memory(memory)))
    }

    /// `slots` of them: for stores that are to have as much room as each other, however large an expert is.
    pub fn with_slots(slots: u32) -> Self {
        Self::laid_out(layout::Equal(Budget::Slots(slots)))
    }
}

impl Arena {
    /// Of `memory`.
    pub fn with_room(memory: Gib) -> Self {
        Self::laid_out(layout::Arena::of(Budget::Memory(memory)))
    }

    /// Of as many bytes as `slots` slots of the largest expert take.
    pub fn with_slots(slots: u32) -> Self {
        Self::laid_out(layout::Arena::of(Budget::Slots(slots)))
    }
}

impl SizedSlots {
    /// So many slots of each of `sizes`, one of which holds the largest expert.
    pub fn of(sizes: impl IntoIterator<Item = SlotSize>) -> Self {
        Self::laid_out(layout::Sized(sizes.into_iter().collect()))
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

impl<L> Cache<L> {
    /// Slots laid out by `layout`, which evicts what is used least as uses fade, reads the experts' disks, and loads on demand.
    pub fn laid_out(layout: L) -> Self {
        Self {
            layout,
            eviction: Faded::new(),
            reader: Disks::default(),
            loading: OnDemand::new(),
            keeping: Keeping {
                ready: true,
                stays: false,
                recording: None,
            },
        }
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
            keeping: self.keeping,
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
            keeping: self.keeping,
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
            keeping: self.keeping,
        }
    }

    /// The same, loading [by](Self::loaded_by) the default `N`.
    pub fn loaded_using<N: Default>(self) -> Cache<L, E, R, N> {
        self.loaded_by(N::default())
    }

    /// The same, keeping only the slots in use ready, rather than all of them.
    #[must_use]
    pub const fn without_ready_slots(mut self) -> Self {
        self.keeping.ready = false;
        self
    }

    /// The same, holding its experts for good, where it has room for all that the rank runs: layers whose experts are all loaded then run
    /// from the route on the device, without landing. Elsewhere they land.
    #[must_use]
    pub const fn with_experts_staying(mut self) -> Self {
        self.keeping.stays = true;
        self
    }

    /// The same, recording its calls and loads for a replay, which is saved in the file `to`.
    #[must_use]
    pub fn with_recording(mut self, to: impl Into<PathBuf>) -> Self {
        self.keeping.recording = Some(to.into());
        self
    }

    /// Whether every slot is kept ready.
    pub const fn keeps_slots_ready(&self) -> bool {
        self.keeping.ready
    }

    /// Whether its experts are to stay.
    pub const fn keeps_experts(&self) -> bool {
        self.keeping.stays
    }

    /// The file that it is to record in, if it is.
    pub fn recording(&self) -> Option<&Path> {
        self.keeping.recording.as_deref()
    }
}

// The rule and the store of a cache's parts.
type RuleOf<E> = <E as MakeRule>::Rule;
type LoadedOf<B, S, R, K, L> =
    <S as LoadingStrategy<B>>::Store<R, K, <L as MakeLayout<B, K>>::Room>;

impl<B, X, T, L, E, R, S> MakeStore<B, X, T> for Cache<L, E, R, S>
where
    B: Backend,
    X: Experts,
    L: MakeLayout<B, E::Rule>,
    E: MakeRule,
    R: MakeReader<X, T>,
    S: LoadingStrategy<B>,
{
    type Opened = Cache<L, E, R::Reader, S>;
    type Store = LoadedOf<B, S, R::Reader, RuleOf<E>, L>;

    fn open(self, files: ExpertFiles<'_, X, T>) -> Result<Self::Opened> {
        Ok(Cache {
            reader: self.reader.open(files)?,
            layout: self.layout,
            eviction: self.eviction,
            loading: self.loading,
            keeping: self.keeping,
        })
    }

    fn has(opened: &Self::Opened, key: ExpertKey) -> bool {
        opened.reader.has(key)
    }

    fn slots(opened: &Self::Opened) -> Result<Option<usize>> {
        let slots = opened.layout.slots(opened.reader.size())?;
        Ok(slots.and_then(|slots| opened.loading.slots(slots)))
    }

    /// None for a rank that runs no experts.
    fn size(opened: &Self::Opened, owned: &[ExpertKey]) -> Result<[usize; 2]> {
        let largest = opened.reader.size();
        if owned.is_empty() {
            return Ok([0, largest]);
        }
        opened.layout.size(largest)
    }

    fn records(opened: &Self::Opened) -> Option<&Path> {
        opened.recording()
    }

    fn make(
        opened: Self::Opened,
        backend: &Arc<B>,
        owned: &[ExpertKey],
    ) -> Result<Made<Self::Store>> {
        let room = <Self as MakeStore<B, X, T>>::size(&opened, owned)?;
        let Cache {
            layout,
            eviction,
            reader,
            loading,
            keeping,
        } = opened;
        let cache = layout.store(backend, room, reader, eviction.rule()?)?;

        // As it is to be before anything is loaded.
        let cache = if keeping.ready {
            cache.with_all_ready()
        } else {
            cache
        };
        let record = keeping.recording.map(|to| (Recording::new(), to));
        if let Some((recording, _)) = &record {
            cache.record(Arc::clone(recording));
        }
        let stays = keeping.stays && cache.room_for(owned)? == owned.len();
        cache.set_stay(stays);

        let store = loading.start(cache, owned)?;
        Ok(Made {
            store: Arc::new(store),
            stays,
            // Only now, as a file there already is replaced even if this is dropped.
            saved: record.map(|(recording, to)| Saved::new(recording, to)),
        })
    }

    fn room(store: &Self::Store) -> [usize; 2] {
        S::cache(store).room()
    }

    fn read(store: &Self::Store) -> BySource {
        R::read(S::cache(store).reader())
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

    #[cfg(feature = "backend-cpu")]
    use rheon_cluster::gib;
    use rheon_core::TensorFile;
    use rheon_experts::Stacks;
    use rheon_experts_ssd::contiguous::{self, VerificationError, Writing};
    use rheon_testing::cause;

    use super::*;
    use crate::migrate::fixture::{Folder, catalog};

    /// The disks of `sources`, for the experts of `dir`, if they have a folder, as `catalog` has them.
    fn disks<X: Experts>(
        catalog: &Arc<ExpertCatalog<X>>,
        dir: Option<&Path>,
        sources: &[&Path],
    ) -> Result<ssd::Disks<X>> {
        let view = Stacked {
            source: Arc::new(TensorFile::default()),
            stacks: Stacks::default(),
        };
        let files = ExpertFiles {
            catalog: Arc::clone(catalog),
            dir,
            ways: &Ways::default(),
            view: &view,
        };
        Disks::of(sources).with_whole_records().open(files)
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
        for (budget, want) in [(Budget::Memory(gib(0)), 0), (Budget::Slots(3), 3)] {
            let disks = disks(&catalog, Some(&experts.0), &[]).unwrap();
            let rule = experts::Recent::default();
            let layout = layout::Equal(budget);
            let by =
                <layout::Equal as MakeLayout<rheon_backend_cpu::Backend, experts::Recent>>::size;
            let room = by(&layout, disks.size()).unwrap();
            let store = layout.store(&backend, room, disks, rule).unwrap();
            assert_eq!(
                (store.slots(), store.slot_bytes()),
                (want, held),
                "{budget:?}"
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
        let opened = |named: &[&Path]| disks(&catalog, Some(&experts.0), named);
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
    }

    #[test]
    fn experts_without_a_folder_arent_read_from_disks() {
        let catalog = catalog();
        let got = disks(&catalog, None, &[]);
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
            type Reader = Knows;

            fn open(self, _: ExpertFiles<'_, X, T>) -> Result<Knows> {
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
                    &EqualSlots::with_slots(0).read_by(Knows),
                    key,
                )
            }
            let catalog = catalog();
            assert!(has(&catalog, 1) && !has(&catalog, 0));
        }
    }
}
