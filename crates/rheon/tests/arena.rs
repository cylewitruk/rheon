//! A store written from scratch, with what any crate has: an arena, which puts experts of unlike sizes into a few blocks of memory,
//! each where it first fits, and clears neighbours for one that fits nowhere. Through the builder, alone and over two ranks, on
//! the CPU and on Metal, and over three on the CPU, it gives the tokens and log probabilities of the builder's own store, though it has
//! room for two experts of twelve and leaves gaps. So does the builder's store whose slots are packed, on each rank as its settings say.

#![cfg(unix)]

use std::{
    cmp::Reverse,
    collections::{BTreeMap, BTreeSet, btree_map::Entry},
    fs,
    ops::Range,
    path::Path,
    sync::{
        Arc, Mutex, MutexGuard, PoisonError,
        atomic::{AtomicUsize, Ordering},
        mpsc::{self, Receiver, Sender},
    },
    thread,
};

use rheon::{
    Blocks, BufferWriter as _, DType, Engine, Error, ExpertCatalog, ExpertKey, ExpertStore,
    Experts, Fill, Lease, Priority, Resource, Result, Slot, SlotStatus,
    builder::{
        LinkedExperts, ServedExperts,
        placement::{AssignExperts, Offer, Owners},
        sections::SourceSettings,
        store::{
            Arena as InTheArena, Disks, ExpertFiles, FromSettings, Made, MakeReader as _, MakeStore,
        },
    },
    cpu, experts_ssd as ssd,
    experts_store::{Clearing, Reader},
    family::Tensors,
    quant_mlx::{Affine, AffineParams},
    records::RECORD_ALIGN,
    safetensors::Checkpoint,
    settings::{Layers, Section, Settings},
    testing::{
        Config, MadeUpRouted, ROUTED, ROUTED_PRESET, device_of,
        forms::{copies, folder, said},
        weights, worker,
    },
    transport::inproc,
};
use rheon_testing::folder::Folder;
use serde::{Deserialize, Serialize};
use serde_json::json;

/// What an arena reads of the settings.
#[derive(Clone, Debug, Deserialize, Serialize)]
struct ArenaSettings {
    /// Its blocks.
    blocks: usize,
    /// KiB of each.
    kib: usize,
    /// Threads that load.
    readers: usize,
}

impl Section for ArenaSettings {
    const NAME: &'static str = "arena";
}

fn lock<T>(of: &Mutex<T>) -> MutexGuard<'_, T> {
    of.lock().unwrap_or_else(PoisonError::into_inner)
}

/// What an arena did.
#[derive(Debug, Default)]
struct Did {
    /// Records let go of for others.
    evicted: AtomicUsize,
    /// Records that took the place of several.
    cleared: AtomicUsize,
    /// Gaps in front of a record, once a request's were placed.
    gaps: AtomicUsize,
    /// The sizes of the records it placed.
    sizes: Mutex<BTreeSet<usize>>,
}

impl Did {
    /// Placed a record of `size` bytes where `gone` others were.
    fn placed(&self, size: usize, gone: usize) {
        self.evicted.fetch_add(gone, Ordering::Relaxed);
        self.cleared
            .fetch_add(usize::from(gone > 1), Ordering::Relaxed);
        lock(&self.sizes).insert(size);
    }

    /// What it let go of, how often several for one, and its gaps.
    fn counts(&self) -> [usize; 3] {
        [&self.evicted, &self.cleared, &self.gaps].map(|count| count.load(Ordering::Relaxed))
    }
}

/// Makes an arena, which tells what it did.
#[derive(Clone, Default)]
struct InArena(Arc<Did>);

/// A record in a block.
struct Placed<B: Blocks> {
    end: usize,
    /// When it was last asked for.
    asked: u64,
    slot: Arc<Slot<B>>,
}

/// A block's records, by where they start.
type Records<B> = BTreeMap<usize, Placed<B>>;

/// A place for a record: its block, where it starts, and where the records start that go for it.
struct Place {
    block: usize,
    start: usize,
    gone: Vec<usize>,
}

/// Leases by their experts' numbers, and the loads that they wait for.
type Leased<B> = (BTreeMap<u16, Lease<B>>, Vec<Fill<B>>);

/// Where records are.
struct Places<B: Blocks> {
    blocks: Vec<(B::Block, Records<B>)>,
    /// Bytes of each block.
    len: usize,
    /// Requests so far.
    asked: u64,
    did: Arc<Did>,
}

impl<B: Blocks> Places<B> {
    /// The record of `key`, if it is there or on its way.
    fn find(&mut self, key: ExpertKey) -> Option<&mut Placed<B>> {
        let mut records = self
            .blocks
            .iter_mut()
            .flat_map(|(_, held)| held.values_mut());
        records.find(|record| match record.slot.status() {
            SlotStatus::Loading(held) | SlotStatus::Resident(held) => held == key,
            SlotStatus::Free | SlotStatus::Failed(_) => false,
        })
    }

    /// The first place for `size` bytes that is free, or else the one of those asked for longest ago, of what nothing uses.
    fn place(&self, size: usize) -> Option<Place> {
        let mut best: Option<(u64, Place)> = None;
        for (block, (_, held)) in self.blocks.iter().enumerate() {
            // At the front, and behind each record.
            let starts = [0]
                .into_iter()
                .chain(held.values().map(|record| record.end));
            for start in starts {
                let (mut gone, mut asked) = (Vec::new(), 0);
                let mut behind = held.range(start..);
                let fits = loop {
                    let next = behind.next();
                    if start + size <= next.map_or(self.len, |(at, _)| *at) {
                        break true;
                    }
                    match next {
                        Some((at, record)) if !Slot::is_busy(&record.slot) => {
                            gone.push(*at);
                            asked = record.asked.max(asked);
                        }
                        _ => break false,
                    }
                };
                if fits && best.as_ref().is_none_or(|(least, _)| asked < *least) {
                    best = Some((asked, Place { block, start, gone }));
                }
            }
        }
        best.map(|(_, place)| place)
    }

    /// Makes room for `size` bytes of `key`'s record, and begins to load it there.
    fn load(&mut self, backend: &B, key: ExpertKey, size: usize) -> Result<(Lease<B>, Fill<B>)> {
        let Place { block, start, gone } = self
            .place(size)
            .ok_or(Error::Pinned(Resource::ExpertStore))?;
        let (block, held) = &mut self.blocks[block];
        self.did.placed(size, gone.len());
        for at in gone {
            held.remove(&at);
        }
        // Nothing used them, so the bytes are there.
        let mut slot = Slot::over(0, B::take(block, start..start + size)?)?;
        let fill = Slot::assign(&mut slot, key, backend)?;
        let lease = Slot::lease(&slot)?;
        let placed = Placed {
            end: (start + size).next_multiple_of(RECORD_ALIGN),
            asked: self.asked,
            slot,
        };
        held.insert(start, placed);
        Ok((lease, fill))
    }

    /// Leases on the experts `wanted`, each of so many bytes, by their number, and the loads of those that weren't there.
    fn all(&mut self, backend: &B, wanted: &[(ExpertKey, usize)]) -> Result<Leased<B>> {
        let (mut leases, mut fills) = (BTreeMap::new(), Vec::new());
        let asked = self.asked;
        for (key, _) in wanted {
            if let Some(record) = self.find(*key) {
                record.asked = asked;
                leases.insert(key.expert, Slot::lease(&record.slot)?);
            }
        }
        for &(key, size) in wanted {
            if let Entry::Vacant(lacking) = leases.entry(key.expert) {
                let (lease, fill) = self.load(backend, key, size)?;
                lacking.insert(lease);
                fills.push(fill);
            }
        }
        Ok((leases, fills))
    }

    /// Notes the gaps in front of records.
    fn count_gaps(&self) {
        for (_, held) in &self.blocks {
            let ends = [0]
                .into_iter()
                .chain(held.values().map(|record| record.end));
            let gaps = ends.zip(held.keys()).filter(|(end, start)| end < start);
            self.did.gaps.fetch_add(gaps.count(), Ordering::Relaxed);
        }
    }
}

/// Experts in a few blocks, loaded by threads of its own.
struct Arena<B: Blocks, X: Experts> {
    backend: Arc<B>,
    disks: Arc<ssd::Disks<X>>,
    places: Mutex<Places<B>>,
    /// Loads for its threads, which end with it.
    loads: Sender<Fill<B>>,
    room: [usize; 2],
}

/// Where the parts of `key`'s record go, and its bytes.
fn parts(reader: &impl Reader, key: ExpertKey) -> Result<(Vec<Range<usize>>, usize)> {
    let runs = reader.runs(key)?;
    let size = runs.iter().map(|run| run.end).max().unwrap_or(0);
    Ok((runs, size))
}

/// Loads what comes, until no more can.
fn load<B: Blocks>(reader: &impl Reader, fills: &Mutex<Receiver<Fill<B>>>) {
    loop {
        let next = lock(fills).recv();
        let Ok(fill) = next else { return };
        let read = || {
            let (runs, _) = parts(reader, fill.key())?;
            runs.iter().enumerate().try_for_each(|(run, range)| {
                let read = |to: &mut [u8]| reader.read_run_into(fill.key(), run, 0, to);
                fill.writer().write_with(range.start, range.len(), read)
            })
        };
        let outcome = read();
        fill.finish(outcome);
    }
}

impl<B: Blocks, X: Experts> ExpertStore<B> for Arena<B, X> {
    fn request(&self, layer: u16, ids: &[u16], prio: Priority) -> Result<Vec<Lease<B>>> {
        if prio == Priority::Prefetch {
            return Ok(Vec::new());
        }
        let wanted = ids.iter().map(|&expert| {
            let key = ExpertKey { layer, expert };
            Ok((key, parts(&*self.disks, key)?.1))
        });
        let mut wanted: Vec<_> = wanted.collect::<Result<_>>()?;
        wanted.sort_by_key(|(key, size)| (Reverse(*size), key.expert));
        wanted.dedup();
        let mut places = lock(&self.places);
        places.asked += 1;
        let (leases, fills) = match places.all(&self.backend, &wanted) {
            // Not around those that are there: each anew, in a room as clear as it can be.
            Err(Error::Pinned(_)) => {
                for (_, held) in &mut places.blocks {
                    held.retain(|_, record| Slot::is_busy(&record.slot));
                }
                places.all(&self.backend, &wanted)?
            }
            all => all?,
        };
        places.count_gaps();
        drop(places);
        for fill in fills {
            // Without its threads, which a panic ends, a load is abandoned.
            drop(self.loads.send(fill));
        }
        Ok(ids.iter().map(|id| leases[id].clone()).collect())
    }
}

impl<B: Blocks, X: Experts, T> MakeStore<B, X, T> for InArena {
    type Settings = ArenaSettings;
    type Opened = (ssd::Disks<X>, Self);
    type Store = Arena<B, X>;

    fn open(self, files: ExpertFiles<'_, X, T>, _: &ArenaSettings) -> Result<Self::Opened> {
        Ok((Disks.open(files, &SourceSettings::default())?, self))
    }

    fn has((disks, _): &Self::Opened, key: ExpertKey) -> bool {
        disks.has(key)
    }

    fn size(_: &Self::Opened, _: &[ExpertKey], settings: &ArenaSettings) -> Result<[usize; 2]> {
        Ok([settings.blocks, settings.kib << 10])
    }

    fn make(
        (disks, Self(did)): Self::Opened,
        backend: &Arc<B>,
        _: &[ExpertKey],
        settings: &ArenaSettings,
    ) -> Result<Made<Arena<B, X>>> {
        let len = settings.kib << 10;
        assert!(len <= backend.largest_block());
        let blocks = (0..settings.blocks).map(|_| Ok((backend.block(len)?, BTreeMap::new())));
        let places = Places {
            blocks: blocks.collect::<Result<_>>()?,
            len,
            asked: 0,
            did,
        };
        let (loads, fills) = mpsc::channel();
        let (disks, fills) = (Arc::new(disks), Arc::new(Mutex::new(fills)));
        for _ in 0..settings.readers {
            let (disks, fills) = (Arc::clone(&disks), Arc::clone(&fills));
            thread::spawn(move || load(&*disks, &fills));
        }
        Ok(Made {
            store: Arc::new(Arena {
                backend: Arc::clone(backend),
                disks,
                places: Mutex::new(places),
                loads,
                room: [settings.blocks, len],
            }),
            stays: false,
            saved: None,
        })
    }

    fn room(store: &Arena<B, X>) -> [usize; 2] {
        store.room
    }
}

/// The prompt every run reads.
const PROMPT: [u32; 10] = [1, 70, 33, 202, 8, 104, 6, 1, 33, 250];
/// Tokens decoded after it, at most.
const NEW: usize = 12;

/// The bytes of the records of a layer's experts, each twice: quantized in 4 bits and in 8, and plain.
const SIZES: [usize; 3] = [18 << 10, 30 << 10, 96 << 10];

/// A model whose experts are plain, in 8 bits and in 4, in turn.
fn unlike() -> Folder {
    let config = Config {
        hidden: 64,
        inner: 128,
        ..Config::routed()
    };
    let is = |name: &str, kind: usize| {
        let expert = name.split_once(".experts.");
        let number = expert.map(|(_, rest)| rest.split_once('.').unwrap().0);
        number.is_some_and(|number| number.parse::<usize>().unwrap() % 3 == kind)
    };
    let params = |bits| AffineParams::new(bits, 32).unwrap();
    let mut file = weights(&config);
    for (kind, bits) in [(1, 8), (2, 4)] {
        let picks = |name: &str| is(name, kind);
        [file, _] = copies(&file, params(bits), DType::F32, picks);
    }
    let eight = file
        .tensors
        .keys()
        .filter_map(|name| name.strip_suffix(".scales"));
    let eight = eight.filter(|name| is(name, 1));
    let mut numbers = json!({"bits": 4, "group_size": 32});
    for name in eight {
        numbers[name] = json!({"bits": 8, "group_size": 32});
    }
    let mut document = serde_json::to_value(&config).unwrap();
    document["model_type"] = ROUTED.into();
    document["quantization"] = numbers;
    folder("arena", &document.to_string(), &file)
}

/// The made-up family's preset, or an arena of `blocks` blocks of `kib` KiB each; reading a token a step, so that a step needs two
/// experts of a layer.
fn settings(arena: Option<[usize; 2]>) -> Settings {
    let layers = match arena {
        None => Layers::new().toml(ROUTED_PRESET),
        Some([blocks, kib]) => [("blocks", blocks), ("kib", kib), ("readers", 2)]
            .into_iter()
            .try_fold(Layers::new(), |layers, (name, value)| {
                layers.change(&format!("arena.{name}={value}"))
            })
            .unwrap(),
    };
    layers.change("engine.chunk=1").unwrap().settings().unwrap()
}

/// What the model in `$dir` says alone on `$backend`, with `$settings` and what `$choose` chooses.
macro_rules! alone {
    ($backend:expr, $dir:expr, $settings:expr, $choose:expr) => {{
        let dir: &Path = $dir;
        let tensors = Checkpoint::read(dir).unwrap();
        let mut ready = Engine::for_model::<MadeUpRouted>()
            .with_tensors(Tensors::new(dir, &tensors).stored_as::<Affine>())
            .on(&device_of($backend))
            .with_experts($choose)
            .with_settings($settings)
            .build()
            .unwrap();
        let got = said(ready.engine(), &PROMPT, NEW);
        ready.finish(Ok(())).unwrap();
        got
    }};
}

/// Checks that an arena alone on `$backend` says what the builder's own store does, though it lets experts go, several for one, and
/// has gaps.
macro_rules! says_the_same {
    ($backend:expr) => {{
        let made = unlike();
        let want = alone!($backend, &made.0, settings(None), |experts| experts);
        assert!(want[0].1.len() > 200, "{} tokens", want[0].1.len());
        // Room for two experts of any size, of twelve: in one block, and in two.
        for room in [[1, 200], [2, 130]] {
            let arena = InArena::default();
            let cached = arena.clone();
            let got = alone!($backend, &made.0, settings(Some(room)), |experts| experts
                .cached_in(cached));
            assert_eq!(got, want, "{room:?}");
            let did = arena.0.counts();
            eprintln!("{room:?}: {did:?} let go of, several for one, gaps");
            assert!(did.iter().all(|count| *count > 0), "{room:?}: {did:?}");
            assert!(lock(&arena.0.sizes).iter().eq(&SIZES));
        }
    }};
}

/// Checks that the builder's store on `$backend` with its slots packed, in the bytes of two of the largest, says what it does with room
/// for all of them, whichever experts leave.
macro_rules! packed_says_the_same {
    ($backend:expr) => {{
        let made = unlike();
        let want = alone!($backend, &made.0, settings(None), |experts| experts);
        for clearing in [Clearing::default(), Clearing::Least] {
            let settings = Layers::new()
                .toml(ROUTED_PRESET)
                .change("store.slots=2")
                .and_then(|layers| layers.change("engine.chunk=1"));
            let settings = settings.unwrap().settings().unwrap();
            let got = alone!($backend, &made.0, settings, |experts| experts
                .cached_in(InTheArena::default().clearing(clearing)));
            assert_eq!(got, want, "{clearing:?}");
        }
    }};
}

#[test]
fn packed_slots_say_what_equal_ones_do() {
    packed_says_the_same!(cpu::Backend::new());
}

#[cfg(all(feature = "backend-metal", target_os = "macos"))]
#[test]
fn packed_slots_on_metal_say_what_equal_ones_do() {
    packed_says_the_same!(rheon::metal::Backend::new().unwrap());
}

#[test]
fn an_arena_says_what_the_builders_store_does() {
    says_the_same!(cpu::Backend::new());
}

#[cfg(all(feature = "backend-metal", target_os = "macos"))]
#[test]
fn an_arena_on_metal_says_what_the_builders_store_does() {
    says_the_same!(rheon::metal::Backend::new().unwrap());
}

/// Every layer's experts run by the ranks written here.
#[derive(Clone)]
struct Written(Vec<u16>);

impl AssignExperts for Written {
    type Settings = ();

    fn assign<X: Experts>(
        self,
        catalog: &ExpertCatalog<X>,
        _: &[Offer],
        (): &(),
    ) -> Result<Owners> {
        let layers = catalog.layers().map(|(layer, _)| layer);
        Ok(layers.map(|layer| (layer, self.0.clone())).collect())
    }
}

/// What the model in `$dir` says where each layer's expert `e` runs on rank `$placed[e]`, every rank on a backend that `$backend` makes
/// and with an arena with a room of `$rooms`; and what each arena did.
macro_rules! over_ranks {
    ($backend:expr, $dir:expr, $placed:expr, $rooms:expr) => {{
        let (dir, placed, rooms): (&Path, &[u16], &[[usize; 2]]) = ($dir, $placed, $rooms);
        let tensors = Checkpoint::read(dir).unwrap();
        let arenas: Vec<_> = rooms.iter().map(|_| InArena::default()).collect();
        let (asks, answers): (Vec<_>, Vec<_>) = rooms[1..].iter().map(|_| inproc::link()).unzip();
        let said = thread::scope(|scope| {
            let others = answers.into_iter().zip(&rooms[1..]).zip(&arenas[1..]);
            for ((link, room), arena) in others {
                let tensors = &tensors;
                scope.spawn(move || {
                    let served = worker(
                        &device_of($backend),
                        ServedExperts::of_model::<MadeUpRouted>(
                            Tensors::new(dir, tensors).stored_as::<Affine>(),
                        )
                        .cached_in(arena.clone()),
                    )
                    .with_settings(settings(Some(*room)))
                    .run_over(link)
                    .unwrap();
                    assert!(served.answered > 0, "{served:?}");
                    assert_eq!(served.room, [room[0], room[1] << 10]);
                });
            }
            let mut ready = Engine::for_model::<MadeUpRouted>()
                .with_tensors(Tensors::new(dir, &tensors).stored_as::<Affine>())
                .on(&device_of($backend))
                .with_experts(|experts| experts.cached_in(arenas[0].clone()))
                .with_experts(|experts| {
                    experts.provided_by(LinkedExperts::over(asks).placed_by(Written(placed.into())))
                })
                .with_settings(settings(Some(rooms[0])))
                .build()
                .unwrap();
            let got = said(ready.engine(), &PROMPT, NEW);
            ready.finish(Ok(got)).unwrap()
        });
        let did: Vec<[usize; 3]> = arenas.iter().map(|arena| arena.0.counts()).collect();
        (said, did)
    }};
}

/// Checks that ranks of which each expert `e` of a layer runs on `$placed[e]`, in arenas of `$rooms`, say what one rank does.
macro_rules! ranks_say_the_same {
    ($backend:expr, $([$placed:expr, $rooms:expr]),+) => {{
        let made = unlike();
        let want = alone!($backend, &made.0, settings(None), |experts| experts);
        $(
            let (got, did) = over_ranks!($backend, &made.0, &$placed, &$rooms);
            assert_eq!(got, want, "{:?}", $placed);
            eprintln!("{:?}: {did:?} let go of, several for one, gaps", $placed);
            assert!(did.iter().all(|[gone, ..]| *gone > 0), "{did:?}");
            let both = |[_, cleared, gaps]: &[usize; 3]| *cleared > 0 && *gaps > 0;
            assert!(did.iter().any(both), "{did:?}");
        )+
    }};
}

/// Each rank's room is for two of the experts that it runs of a layer.
#[test]
fn arenas_of_two_and_three_ranks_say_what_one_rank_does() {
    ranks_say_the_same!(
        cpu::Backend::new(),
        [[0, 0, 0, 1, 1, 1], [[1, 130], [1, 130]]],
        [[0, 1, 2, 1, 2, 0], [[1, 120], [1, 130], [1, 50]]]
    );
}

#[cfg(all(feature = "backend-metal", target_os = "macos"))]
#[test]
fn arenas_of_two_ranks_on_metal_say_what_one_rank_does() {
    ranks_say_the_same!(
        rheon::metal::Backend::new().unwrap(),
        [[0, 0, 0, 1, 1, 1], [[1, 130], [1, 130]]]
    );
}

/// The settings of a rank whose slots take the room of two of the largest experts, laid out as `layout` changes say, that loads what it
/// can first and records.
fn laid_out(layout: &[&str], record: &Path) -> Settings {
    let record = format!("store.record={:?}", record.to_str().unwrap());
    let changes = ["store.slots=2", "engine.chunk=1", "load.preload=true"];
    let changes = changes.iter().chain(layout).copied().chain([&*record]);
    let layers = Layers::new().toml(ROUTED_PRESET);
    changes
        .fold(layers, |layers, change| layers.change(change).unwrap())
        .settings()
        .unwrap()
}

/// Checks that two ranks on `$backend`, the slots of each laid out as its settings say, say what one rank does, and that each has the room
/// of its layout, and records.
macro_rules! layouts_say_the_same {
    ($backend:expr) => {{
        let made = unlike();
        let dir: &Path = &made.0;
        let want = alone!($backend, dir, settings(None), |experts| experts);
        let tensors = Checkpoint::read(dir).unwrap();

        // The other rank's device is packed by its own settings alone.
        let (equal, packed) = (&["store.layout=equal"][..], &["store.layout=arena"][..]);
        let own = &["devices.given.store.layout=arena"][..];
        let largest = SIZES[2];
        let rooms = |layout: &[&str]| match layout == equal {
            true => [2, largest],
            false => [1, 2 * largest],
        };
        for [first, other] in [[equal, own], [packed, equal], [packed, packed]] {
            let records = [0, 1].map(|rank| dir.join(format!("rank{rank}.jsonl")));
            let (ask, answer) = inproc::link();
            let got = thread::scope(|scope| {
                let (tensors, record) = (&tensors, &records[1]);
                scope.spawn(move || {
                    let tensors = Tensors::new(dir, tensors).stored_as::<Affine>();
                    let experts = ServedExperts::of_model::<MadeUpRouted>(tensors);
                    let experts = experts.cached_in(FromSettings::default());
                    let served = worker(&device_of($backend), experts)
                        .with_settings(laid_out(other, record))
                        .run_over(answer)
                        .unwrap();
                    assert!(served.answered > 0, "{served:?}");
                    assert_eq!(served.room, rooms(other), "{other:?}");
                });

                let provider = LinkedExperts::over(vec![ask]);
                let provider = provider.placed_by(Written(vec![0, 0, 0, 1, 1, 1]));
                let mut ready = Engine::for_model::<MadeUpRouted>()
                    .with_tensors(Tensors::new(dir, tensors).stored_as::<Affine>())
                    .on(&device_of($backend))
                    .with_experts(|experts| {
                        experts
                            .cached_in(FromSettings::default())
                            .provided_by(provider)
                    })
                    .with_settings(laid_out(first, &records[0]))
                    .build()
                    .unwrap();
                let got = said(ready.engine(), &PROMPT, NEW);
                ready.finish(Ok(got)).unwrap()
            });
            assert_eq!(got, want, "{first:?} {other:?}");
            for record in &records {
                // More loads than there are experts on a rank: they left, and came back.
                let lines = fs::read_to_string(record).unwrap();
                let loads = lines.matches(r#""e":"committed""#).count();
                assert!(loads > 6, "{first:?} {other:?}: {loads}");
                fs::remove_file(record).unwrap();
            }
        }
    }};
}

#[test]
fn ranks_of_unlike_layouts_say_what_one_rank_does() {
    layouts_say_the_same!(cpu::Backend::new());
}

#[cfg(all(feature = "backend-metal", target_os = "macos"))]
#[test]
fn ranks_of_unlike_layouts_on_metal_say_what_one_rank_does() {
    layouts_say_the_same!(rheon::metal::Backend::new().unwrap());
}
