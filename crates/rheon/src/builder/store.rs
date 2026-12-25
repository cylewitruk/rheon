//! What makes a rank's store of experts, for the builder's [`cached_in`](super::ExpertChoices::cached_in): [`MakeStore`], in two
//! phases, and [`OnDemand`], the one a builder takes unless told otherwise, over what makes its reader ([`MakeReader`]: [`Disks`], or
//! [`Given`] for the tensors the builder is given) and its rule of what is kept ([`MakeRule`]).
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
    Backend, Completion as _, Error, ExpertCatalog, ExpertKey, ExpertStore, Experts, Priority,
    Result, TensorSource, prepare::bytes,
};
use rheon_experts::{
    self as experts, Fading, Keep, Reader, Recording, SourceReader, Stacked, Ways,
};
use rheon_experts_ssd::{self as ssd, Origin as _, Reads, Source, contiguous};
use rheon_settings::Sections;

use super::{
    StoreError,
    sections::{FadingSettings, OnDemandSettings, SourceSettings, StoreSettings},
};

/// The store that a builder makes unless told otherwise, of experts `X` on backend `B`, of tensors `T`.
pub type Store<B, X, T> = <OnDemand as MakeStore<B, X, T>>::Store;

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
    note = "a store's maker implements `rheon::builder::store::MakeStore`, as `OnDemand` does"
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

/// What opens a reader of experts `X` among tensors `T` for a store that loads them when they are asked for ([`OnDemand::reading`]).
#[diagnostic::on_unimplemented(
    message = "`{Self}` doesn't open a reader of the experts `{X}` of the tensors `{T}`",
    label = "chosen with `OnDemand::reading`",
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

/// What makes a rule of which experts a store keeps ([`OnDemand::keeping`]): a rule made already makes itself.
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

/// Makes a store that loads experts into its slots when they are asked for ([`experts::OnDemand`]), over the reader that `R` opens,
/// keeping what `K`'s rule says.
#[derive(Clone, Copy, Debug)]
pub struct OnDemand<K = Faded, R = Disks> {
    rule: K,
    reader: R,
}

/// Keeping what is used most as uses fade, over the experts' disks.
impl Default for OnDemand {
    fn default() -> Self {
        Self::keeping(Faded)
    }
}

impl<K> OnDemand<K> {
    /// Keeping what `rule` says, or the rule it makes, over the experts' [`Disks`].
    pub const fn keeping(rule: K) -> Self {
        Self {
            rule,
            reader: Disks,
        }
    }
}

impl<K, R> OnDemand<K, R> {
    /// The same over the reader that `reader` opens.
    pub fn reading<S>(self, reader: S) -> OnDemand<K, S> {
        OnDemand {
            rule: self.rule,
            reader,
        }
    }
}

impl<B, X, T, K, R> MakeStore<B, X, T> for OnDemand<K, R>
where
    B: Backend,
    X: Experts,
    K: MakeRule,
    R: MakeReader<X, T>,
{
    type Settings = OnDemandSettings<K::Settings, R::Settings>;
    type Opened = (R::Reader, K);
    type Store = experts::OnDemand<B, R::Reader, K::Rule>;

    fn open(self, files: ExpertFiles<'_, X, T>, settings: &Self::Settings) -> Result<Self::Opened> {
        Ok((self.reader.open(files, &settings.reader)?, self.rule))
    }

    fn has((reader, _): &Self::Opened, key: ExpertKey) -> bool {
        reader.has(key)
    }

    /// As many as `store.gib` holds, or `store.slots`.
    fn slots((reader, _): &Self::Opened, settings: &Self::Settings) -> Result<Option<usize>> {
        slots(&settings.store, reader.size()).map(Some)
    }

    /// Its [slots](Self::slots), each as large as the largest record that it reads; none for a rank that runs no experts.
    fn size(
        (reader, _): &Self::Opened,
        owned: &[ExpertKey],
        settings: &Self::Settings,
    ) -> Result<[usize; 2]> {
        let slots = if owned.is_empty() {
            0
        } else {
            slots(&settings.store, reader.size())?
        };
        Ok([slots, reader.size()])
    }

    fn records(settings: &Self::Settings) -> Option<&Path> {
        settings.store.record.as_deref()
    }

    /// They stay if `load.stay` and it has room for every one of them, and are loaded first, as many as it has room for, if
    /// `load.preload`.
    fn make(
        (reader, rule): Self::Opened,
        backend: &Arc<B>,
        owned: &[ExpertKey],
        settings: &Self::Settings,
    ) -> Result<Made<Self::Store>> {
        let opened = (reader, rule);
        let [slots, _] = <Self as MakeStore<B, X, T>>::size(&opened, owned, settings)?;
        let (reader, rule) = opened;
        let rule = rule.rule(&settings.rule)?;
        let store = on_demand(backend, slots, reader, rule, &settings.store)?;
        let made = Made {
            stays: settings.load.stay && owned.len() <= store.slots(),
            saved: (store.recording().zip(settings.store.record.as_ref()))
                .map(|(recording, to)| Saved::new(Arc::clone(recording), to.clone())),
            store: Arc::new(store),
        };
        made.store.set_stay(made.stays);
        if settings.load.preload {
            preload(&*made.store, owned, made.store.slots())?;
        }
        Ok(made)
    }

    fn room(store: &Self::Store) -> [usize; 2] {
        [store.slots(), store.slot_bytes()]
    }

    fn read(store: &Self::Store) -> BySource {
        R::read(store.reader())
    }
}

/// The slots of `size` bytes that `settings.gib` holds, or `settings.slots`; none of no size, as of a reader that has no experts.
fn slots(settings: &StoreSettings, size: usize) -> Result<usize> {
    match settings.slots {
        Some(slots) => usize::try_from(slots).map_err(Error::request),
        None => Ok(bytes(settings.gib, 1 << 30)?.checked_div(size).unwrap_or(0)),
    }
}

/// The store of the experts that `reader` reads on `backend`, of `slots` slots, as `settings` say.
fn on_demand<B: Backend, R: Reader + 'static, K: Keep + 'static>(
    backend: &Arc<B>,
    slots: usize,
    reader: R,
    rule: K,
    settings: &StoreSettings,
) -> Result<experts::OnDemand<B, R, K>> {
    let slots = u32::try_from(slots).map_err(Error::request)?;
    let pieces = experts::OnDemand::with_rule(Arc::clone(backend), slots, reader, rule)?
        .with_pieces(bytes(settings.piece_kb, 1024)?)
        .with_soonest(settings.soonest)
        .with_guessing(settings.guess_readers)
        .with_workers(settings.readers)?;
    let store = if settings.all_ready {
        pieces.with_all_ready()
    } else {
        pieces
    };
    Ok(match settings.record {
        Some(_) => store.with_recording(Recording::new()),
        None => store,
    })
}

/// Loads `owned` into `store`, which has room for `room`, layer by layer, as many as it has room for.
fn preload<B: Backend>(
    store: &impl ExpertStore<B>,
    owned: &[ExpertKey],
    room: usize,
) -> Result<()> {
    for (layer, ids) in preloaded(owned, room) {
        for lease in store.request(layer, &ids, Priority::Demand)? {
            lease.loaded().wait_host()?;
        }
    }
    Ok(())
}

/// The experts that [`preload`] loads of `owned`, with room for `room`: each layer's together.
fn preloaded(owned: &[ExpertKey], room: usize) -> impl Iterator<Item = (u16, Vec<u16>)> {
    (owned[..room.min(owned.len())].chunk_by(|a, b| a.layer == b.layer))
        .map(|layer| (layer[0].layer, layer.iter().map(|key| key.expert).collect()))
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
        let mut store: StoreSettings =
            serde_json::from_value(json!({"gib": 0, "readers": 1})).unwrap();
        for (given, want) in [(None, 0), (Some(3), 3)] {
            store.slots = given;
            let disks = disks(&catalog, Some(&experts.0), &settings(&[])).unwrap();
            let slots = slots(&store, disks.size()).unwrap();
            let store =
                on_demand(&backend, slots, disks, experts::Recent::default(), &store).unwrap();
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

    #[test]
    fn preloading_goes_layer_by_layer_and_fills_its_room() {
        // None of the first layer's; the room ends inside the third.
        let owned: Vec<ExpertKey> = (1..3)
            .flat_map(|layer| [0, 2].map(|expert| ExpertKey { layer, expert }))
            .collect();
        let preloaded = |room| preloaded(&owned, room).collect::<Vec<_>>();
        assert_eq!(preloaded(3), [(1, vec![0, 2]), (2, vec![0])]);
        assert_eq!(preloaded(0), []);
        assert_eq!(preloaded(10), [(1, vec![0, 2]), (2, vec![0, 2])]);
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
                type Over = OnDemand<Faded, OpensKnows>;
                let key = ExpertKey { layer: 0, expert };
                <Over as MakeStore<rheon_backend_cpu::Backend, X, ()>>::has(&(Knows, Faded), key)
            }
            let catalog = catalog();
            assert!(has(&catalog, 1) && !has(&catalog, 0));
        }
    }
}
