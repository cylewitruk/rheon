//! `[store]` and `[load]`, which tune the [cache](rheon::builder::store::Cache) that keeps a rank's experts: how its slots are laid out among
//! what is said of it, so that a program has [one type](AnyCache) for them all.

use std::{
    path::{Path, PathBuf},
    sync::Arc,
};

use rheon::{
    Backend, Blocks, ExpertKey, ExpertStore, Experts, Lease, Priority, Result,
    builder::store::{
        Arena, BySource, Cache, Disks, EqualSlots, EvictedBy, ExpertFiles, Faded, Made, MakeStore,
        OnDemand, SizedSlots,
        layout::{self, Budget},
    },
    cluster::gib,
    experts_store::{self as experts, Fading, SlotSize},
};
use rheon_settings::{self as settings, Section, Settings};
use serde::{Deserialize, Serialize};

use super::{Kib, Memory};

/// What `[store]` and `[load]` say.
#[derive(Clone, Debug)]
pub struct Tuning {
    /// How the slots are laid out, and their room.
    pub layout: Layout,
    /// The rest of `[store]`.
    pub store: Store,
    /// `[load]`.
    pub load: Load,
}

/// Where the slots lie, as `store.layout` names it, and what that reads: `store.gib` is no more read for slots of a few sizes than
/// `store.sizes` is for others.
#[derive(Clone, Debug)]
pub enum Layout {
    /// `equal`, as by default: each as large as the largest expert.
    Equal(Room),
    /// `arena`: each as large as its expert, for experts of unlike sizes.
    Arena(Room),
    /// `sized`: each of one of a few sizes, for experts of a few sizes.
    Sized(Sizes),
}

/// The names of the layouts.
#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize)]
#[serde(rename_all = "kebab-case")]
enum Name {
    #[default]
    Equal,
    Arena,
    Sized,
}

/// The part of `[store]` that says which.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(default)]
struct Named {
    layout: Name,
}

/// The part of `[store]` that says how much room slots have that a budget is divided into.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Room {
    /// GiB of slots: the host's, so it has no default.
    pub gib: u32,
    /// Slots, exactly, in place of those `gib` holds: for measurements that compare stores of equal room. An arena gets as many bytes.
    /// None unless set.
    #[serde(default)]
    pub slots: Option<u32>,
}

/// The part of `[store]` that says how many slots there are of each of a few sizes.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Sizes {
    /// Each size, and how many: the host's, so it has no default.
    pub sizes: Vec<SlotsOf>,
}

/// So many slots of one size.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SlotsOf {
    /// KiB of each.
    pub kib: Kib,
    /// How many there are.
    pub slots: usize,
}

/// `[store]`, but for its room.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(default)]
pub struct Store {
    /// The folders experts are read from, in that order: safetensors files, or contiguous copies. None named reads the engine's
    /// own folder of experts. The host's.
    pub sources: Vec<PathBuf>,
    /// Whether an expert a source holds in one range is read as one, in pieces.
    pub whole_records: bool,
    /// KiB a thread reads before it takes the most urgent piece; 0 reads whole tensors.
    pub piece_kb: Kib,
    /// Whether threads read the guess needed soonest first, rather than the oldest.
    pub soonest: bool,
    /// The most threads that read guesses at a time; 0 lets them all.
    pub guess_readers: usize,
    /// Threads that read.
    pub readers: usize,
    /// Whether every slot is kept ready.
    pub all_ready: bool,
    /// How uses of experts fade: the fast and slow half-lives, in steps of a layer, and the slow one's weight.
    pub fading: [f64; 3],
    /// A file to save a recording of the store's calls and loads in, for replay: the host's. None records nothing.
    pub record: Option<PathBuf>,
}

/// The parts'.
impl Default for Store {
    fn default() -> Self {
        let (disks, loading) = (Disks::default(), OnDemand::new());
        let Fading { half_lives, weight } = Faded::new().fading();
        let cache = EqualSlots::with_slots(0);
        Self {
            sources: disks.sources().to_vec(),
            whole_records: disks.reads_whole_records(),
            piece_kb: Memory(loading.piece_kib()),
            soonest: loading.is_soonest_first(),
            guess_readers: loading.guess_readers(),
            readers: loading.readers(),
            all_ready: cache.keeps_slots_ready(),
            fading: [half_lives[0], half_lives[1], weight],
            record: cache.recording().map(Into::into),
        }
    }
}

/// `[load]`.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(default)]
pub struct Load {
    /// Whether the experts this host runs are loaded first, as many as its store has room for, layer by layer.
    pub preload: bool,
    /// Whether layers whose experts are all loaded run from the route on the device, without landing, where the store has room for every
    /// expert the host runs, so that none of them is dropped; then it holds them for good. Elsewhere they land.
    pub stay: bool,
}

/// The section of each part of what is said.
macro_rules! sections {
    ($($section:ty => $name:literal),+ $(,)?) => {$(
        impl Section for $section {
            const NAME: &'static str = $name;
        }
    )+};
}

sections!(Named => "store", Room => "store", Sizes => "store", Store => "store", Load => "load");

impl Tuning {
    /// Reads them. Fails if the room isn't said.
    pub fn read(settings: &mut Settings) -> settings::Result<Self> {
        let layout = match settings.section::<Named>()?.layout {
            Name::Equal => Layout::Equal(settings.section()?),
            Name::Arena => Layout::Arena(settings.section()?),
            Name::Sized => Layout::Sized(settings.section()?),
        };
        Ok(Self {
            layout,
            store: settings.section()?,
            load: settings.section()?,
        })
    }

    /// The cache, tuned so.
    pub fn cache(self) -> AnyCache {
        let Self {
            layout,
            store,
            load,
        } = self;
        let disks = store.disks();
        match layout {
            Layout::Equal(room) => {
                AnyCache::Equal(store.cache(&load, layout::Equal(room.budget()), disks))
            }
            Layout::Arena(room) => {
                let arena = layout::Arena::of(room.budget());
                AnyCache::Arena(store.cache(&load, arena, disks))
            }
            Layout::Sized(sizes) => AnyCache::Sized(store.cache(&load, sizes.layout(), disks)),
        }
    }
}

impl Room {
    /// The slots that are cut from it.
    pub const fn budget(&self) -> Budget {
        match self.slots {
            Some(slots) => Budget::Slots(slots),
            None => Budget::Memory(gib(self.gib)),
        }
    }
}

impl Sizes {
    /// Those slots.
    pub fn layout(&self) -> layout::Sized {
        let slots = self.sizes.iter().map(|size| SlotSize {
            bytes: size.kib.bytes(),
            slots: size.slots,
        });
        layout::Sized(slots.collect())
    }
}

impl Store {
    /// What opens the disks that experts are read from.
    pub fn disks(&self) -> Disks {
        let disks = Disks::of(&self.sources);
        if self.whole_records {
            disks.with_whole_records()
        } else {
            disks
        }
    }

    /// A cache whose slots lie as `layout` says, of experts that `reader` reads, as these and `load` say.
    pub fn cache<L, R>(&self, load: &Load, layout: L, reader: R) -> Cache<L, Faded, R>
    where
        L: EvictedBy<experts::Faded>,
    {
        let mut loading = OnDemand::new()
            .with_piece_kib(self.piece_kb.into())
            .with_guess_readers(self.guess_readers)
            .with_readers(self.readers);
        if self.soonest {
            loading = loading.with_soonest_first();
        }
        if load.preload {
            loading = loading.with_preload();
        }

        let [fast, slow, weight] = self.fading;
        let faded = Faded::new()
            .with_half_lives(fast, slow)
            .with_slow_weight(weight);

        let mut cache = Cache::laid_out(layout)
            .evicted_by(faded)
            .read_by(reader)
            .loaded_by(loading);
        if !self.all_ready {
            cache = cache.without_ready_slots();
        }
        if load.stay {
            cache = cache.with_experts_staying();
        }
        if let Some(path) = &self.record {
            cache = cache.with_recording(path);
        }
        cache
    }
}

/// What makes a cache laid out in one of three ways, for a program whose user chooses.
#[derive(Clone, Debug)]
pub enum AnyCache {
    /// Each slot as large as the largest expert.
    Equal(EqualSlots),
    /// Each as large as its expert.
    Arena(Arena),
    /// Each of one of a few sizes.
    Sized(SizedSlots),
}

/// A store whose slots are laid out in one of three ways, each of which it holds by a store of its own; or what each was opened as.
pub enum LaidOut<Q, A, Z> {
    /// Each as large as the largest expert.
    Equal(Q),
    /// Each as large as its expert.
    Arena(A),
    /// Each of one of a few sizes.
    Sized(Z),
}

/// What `$of` is of the store that a [`LaidOut`] holds, `$make` being what makes it.
macro_rules! whichever {
    ($laid:expr, $store:pat => $of:expr) => {
        match $laid {
            LaidOut::Equal($store) => $of,
            LaidOut::Arena($store) => $of,
            LaidOut::Sized($store) => $of,
        }
    };
    ($laid:expr, $make:ident, $store:pat => $of:expr) => {
        match $laid {
            LaidOut::Equal($store) => {
                type $make = EqualSlots;
                $of
            }
            LaidOut::Arena($store) => {
                type $make = Arena;
                $of
            }
            LaidOut::Sized($store) => {
                type $make = SizedSlots;
                $of
            }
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

/// What the maker `S` of a store on backend `B`, of experts `X` among tensors `T`, opens, and the store that it makes.
type OpenedBy<S, B, X, T> = <S as MakeStore<B, X, T>>::Opened;
type MadeBy<S, B, X, T> = Arc<<S as MakeStore<B, X, T>>::Store>;

impl<B: Blocks, X: Experts, T> MakeStore<B, X, T> for AnyCache {
    type Opened = LaidOut<
        OpenedBy<EqualSlots, B, X, T>,
        OpenedBy<Arena, B, X, T>,
        OpenedBy<SizedSlots, B, X, T>,
    >;
    type Store =
        LaidOut<MadeBy<EqualSlots, B, X, T>, MadeBy<Arena, B, X, T>, MadeBy<SizedSlots, B, X, T>>;

    fn open(self, files: ExpertFiles<'_, X, T>) -> Result<Self::Opened> {
        Ok(match self {
            Self::Equal(cache) => LaidOut::Equal(MakeStore::<B, X, T>::open(cache, files)?),
            Self::Arena(cache) => LaidOut::Arena(MakeStore::<B, X, T>::open(cache, files)?),
            Self::Sized(cache) => LaidOut::Sized(MakeStore::<B, X, T>::open(cache, files)?),
        })
    }

    fn has(opened: &Self::Opened, key: ExpertKey) -> bool {
        whichever!(opened, Maker, opened => <Maker as MakeStore<B, X, T>>::has(opened, key))
    }

    fn slots(opened: &Self::Opened) -> Result<Option<usize>> {
        whichever!(opened, Maker, opened => <Maker as MakeStore<B, X, T>>::slots(opened))
    }

    fn size(opened: &Self::Opened, owned: &[ExpertKey]) -> Result<[usize; 2]> {
        whichever!(opened, Maker, opened => <Maker as MakeStore<B, X, T>>::size(opened, owned))
    }

    fn records(opened: &Self::Opened) -> Option<&Path> {
        whichever!(opened, Maker, opened => <Maker as MakeStore<B, X, T>>::records(opened))
    }

    fn make(
        opened: Self::Opened,
        backend: &Arc<B>,
        owned: &[ExpertKey],
    ) -> Result<Made<Self::Store>> {
        Ok(match opened {
            LaidOut::Equal(opened) => {
                <EqualSlots as MakeStore<B, X, T>>::make(opened, backend, owned)?
                    .map(LaidOut::Equal)
            }
            LaidOut::Arena(opened) => {
                <Arena as MakeStore<B, X, T>>::make(opened, backend, owned)?.map(LaidOut::Arena)
            }
            LaidOut::Sized(opened) => {
                <SizedSlots as MakeStore<B, X, T>>::make(opened, backend, owned)?
                    .map(LaidOut::Sized)
            }
        })
    }

    fn room(store: &Self::Store) -> [usize; 2] {
        whichever!(store, Maker, store => <Maker as MakeStore<B, X, T>>::room(store))
    }

    fn read(store: &Self::Store) -> BySource {
        whichever!(store, Maker, store => <Maker as MakeStore<B, X, T>>::read(store))
    }
}

#[cfg(test)]
mod tests {
    use std::assert_matches;

    use rheon_settings::Layers;

    use super::*;
    use crate::settings::testing::read;

    #[test]
    fn the_cache_is_tuned_as_its_sections_say() {
        let equal = |changes: &[&str]| match read(changes, Tuning::read).cache() {
            AnyCache::Equal(cache) => cache,
            other => panic!("{other:?}"),
        };
        assert_eq!(equal(&["store.gib=3"]), EqualSlots::with_room(gib(3)));

        let tuned = equal(&[
            "store.gib=3",
            "store.slots=5",
            "store.sources=[\"a\",\"b\"]",
            "store.whole_records=true",
            "store.piece_kb=64",
            "store.soonest=true",
            "store.guess_readers=2",
            "store.readers=6",
            "store.all_ready=false",
            "store.fading=[4,16,0.5]",
            "store.record=/a/file",
            "load.preload=true",
            "load.stay=true",
        ]);
        let faded = Faded::new()
            .with_half_lives(4.0, 16.0)
            .with_slow_weight(0.5);
        let loading = OnDemand::new()
            .with_piece_kib(64)
            .with_soonest_first()
            .with_guess_readers(2)
            .with_readers(6)
            .with_preload();
        let wanted = EqualSlots::with_slots(5)
            .evicted_by(faded)
            .read_by(Disks::of(["a", "b"]).with_whole_records())
            .loaded_by(loading)
            .without_ready_slots()
            .with_experts_staying()
            .with_recording("/a/file");
        assert_eq!(tuned, wanted);
    }

    /// What one layout reads isn't read for another, so that a report names it; and what has no default is asked for.
    #[test]
    fn a_layout_reads_what_is_its_own() {
        let given = |layout: &str| {
            let layers = Layers::new()
                .toml("[store]\ngib = 1\nsizes = [{ kib = 1, slots = 2 }]")
                .change(&format!("store.layout={layout}"));
            let mut settings = layers.unwrap().settings().unwrap();
            let cache = Tuning::read(&mut settings).unwrap().cache();
            (cache, settings.unread())
        };
        let (equal, unread) = given("equal");
        assert_matches!(equal, AnyCache::Equal(_));
        assert_eq!(unread, ["store.sizes"]);
        let (arena, unread) = given("arena");
        assert_matches!(arena, AnyCache::Arena(cache) if cache == Arena::with_room(gib(1)));
        assert_eq!(unread, ["store.sizes"]);
        let (sized, unread) = given("sized");
        let size = SlotSize {
            bytes: 1 << 10,
            slots: 2,
        };
        assert_matches!(sized, AnyCache::Sized(cache) if cache == SizedSlots::of([size]));
        assert_eq!(unread, ["store.gib"]);

        for (layout, wants) in [("equal", "gib"), ("arena", "gib"), ("sized", "sizes")] {
            let layers = Layers::new().change(&format!("store.layout={layout}"));
            let mut settings = layers.unwrap().settings().unwrap();
            let error = Tuning::read(&mut settings).unwrap_err().to_string();
            assert!(error.contains(wants), "{layout}: {error}");
        }
    }
}
