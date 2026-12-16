//! The small GLM-5 with made-up weights on each device backend, from tokens to logits: against the CPU's, and steps that don't change
//! them. Each test is written once, generic over the backend, and declared on each that has what it asks for.

use std::{
    assert_matches,
    fmt::Debug,
    ops::Range,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

use rheon_arch_glm5::{
    mixers::Latent,
    testing::{
        LatentMixer,
        steps::{self as made, Engine, Format, LAYERS, Made, OnDemandStore, VOCAB, config},
    },
};
use rheon_backend_cpu::Backend as Cpu;
use rheon_core::{
    Commit, DType, Error, ExpertKey,
    Profile::{self, Native},
    TensorView,
    ir::{Block, StepShape},
};
use rheon_experts::Resident;
use rheon_layers::moe::OnHost;
use rheon_quant_mlx::Affine;
use rheon_testing::values::{floats, near_largest as near};

/// What the model asks of a backend, which the tests read from.
trait Runs: Debug + made::Runs {}

impl<B: Debug + made::Runs> Runs for B {}

/// A device backend, and what its own methods do that the tests use.
struct Device<B> {
    /// A backend of its own.
    open: fn() -> B,
    /// The profiles it runs.
    profiles: &'static [Profile],
    /// Keeps memory that is freed, at most this many bytes.
    keep_freed: fn(&B, usize),
    /// Bytes of memory that are kept, and not used.
    kept_bytes: fn(&B) -> usize,
}

impl<B> Device<B> {
    /// A backend of its own, shared.
    fn backend(&self) -> Arc<B> {
        Arc::new((self.open)())
    }
}

/// The types and formats the model is made in.
const KINDS: [(DType, Format); 4] = [
    (DType::F32, Format::Dense),
    (DType::BF16, Format::Dense),
    (DType::F32, Format::FourBit),
    (DType::BF16, Format::FourBit),
];

/// Tokens that don't repeat soon.
fn tokens(count: usize) -> Vec<u32> {
    let tokens = (0..count).map(|i| (i * 7 + i * i + i / 5) % VOCAB);
    tokens.map(|token| u32::try_from(token).unwrap()).collect()
}

/// How far a row of `dtype` may be from the CPU's, relative to its largest.
fn part(dtype: DType) -> f32 {
    if dtype == DType::F32 {
        1e-4
    } else {
        1.0 / 16.0
    }
}

/// The model on the device, whose store has room for one layer's experts and a half.
fn on<B: Runs>(
    device: &Device<B>,
    dtype: DType,
    format: Format,
    profile: Profile,
) -> Engine<B, OnDemandStore<B>, OnHost> {
    on_with(device, dtype, format, profile)
}

/// The same, its latent attention `L`'s.
fn on_with<B: Runs, L: LatentMixer<B, Affine>>(
    device: &Device<B>,
    dtype: DType,
    format: Format,
    profile: Profile,
) -> Engine<B, OnDemandStore<B>, OnHost, L> {
    let made = Made::new(dtype, format);
    let config = config(dtype).with_profile(profile);
    Engine::on_demand_with(device.backend(), config, &made, 12)
}

/// A prompt, a long one, a draft, and decoded tokens: which of 40 tokens each step reads, and whether it is a draft.
fn pieces() -> impl Iterator<Item = (Range<usize>, bool)> {
    let pieces = [(0..9, false), (9..30, false), (30..34, true)];
    pieces
        .into_iter()
        .chain((34..40).map(|at| (at..at + 1, false)))
}

/// The shape of a step of the rows in `range`: a check, if a draft.
fn shape(range: &Range<usize>, draft: bool) -> StepShape {
    if draft {
        StepShape::Verify {
            draft: range.len() - 1,
        }
    } else {
        made::shape(range.len())
    }
}

fn logits_agree_with_the_cpus<B: Runs>(device: &Device<B>) {
    for (dtype, format) in KINDS {
        for &profile in device.profiles {
            let made = Made::new(dtype, format);
            let config = || config(dtype).with_profile(profile);
            let model = on(device, dtype, format, profile);
            let cpu = Engine::on_demand(Arc::new(Cpu::new()), config(), &made, 12);
            let tokens = tokens(40);
            let (mut got, mut want) = (model.start(), cpu.start());
            for (range, draft) in pieces() {
                let (piece, shape) = (&tokens[range.clone()], shape(&range, draft));
                let got = model.run(shape, &mut got, piece).unwrap();
                let want = cpu.run(shape, &mut want, piece).unwrap();
                let name = format!("{dtype:?}, {format:?}, {profile:?}, {range:?}");
                let (got, want) = (floats(dtype, &got), floats(dtype, &want));
                assert!(want.iter().all(|v| v.is_finite()), "{name}");
                let values = range.len() * VOCAB;
                assert_eq!([got.len(), want.len()], [values; 2], "{name}");
                // Each row by its own largest.
                for (got, want) in got.chunks(VOCAB).zip(want.chunks(VOCAB)) {
                    near(&name, got, want, part(dtype));
                }
            }
        }
    }
}

/// Steps with the layer that guesses, over `tokens` (24): a prompt in two chunks, a check that keeps part of its rows, two decoded
/// tokens, a check that keeps every row, and a decoded token after it. Each is its tokens, the rows it keeps and the token after
/// them, if known.
fn guessing_steps(tokens: &[u32]) -> [(&[u32], usize, Option<u32>); 7] {
    [
        (&tokens[..9], 9, None),
        (&tokens[9..20], 11, None),
        (&tokens[20..23], 2, Some(5)),
        (&[5], 1, Some(tokens[23])),
        (&tokens[23..], 1, Some(3)),
        (&[3, 9], 2, Some(11)),
        (&[11], 1, Some(4)),
    ]
}

/// The layer that guesses gives what it gives on the CPU, over [`guessing_steps`].
fn guesses_agree_with_the_cpus<B: Runs>(device: &Device<B>) {
    for (dtype, format) in KINDS {
        for &profile in device.profiles {
            let made = Made::new(dtype, format);
            let config = || made::drafting(dtype).with_profile(profile);
            let model = Engine::on_demand(device.backend(), made::guessing(config()), &made, 12);
            let cpu = Engine::on_demand(Arc::new(Cpu::new()), made::guessing(config()), &made, 12);
            let tokens = tokens(24);
            let (mut got, mut want) = (model.start(), cpu.start());
            for (at, (piece, kept, next)) in guessing_steps(&tokens).into_iter().enumerate() {
                let name = format!("{dtype:?}, {format:?}, {profile:?}, step {at}");
                let got = model.guess(&mut got, piece, kept, next).unwrap();
                let want = cpu.guess(&mut want, piece, kept, next).unwrap();
                assert_eq!(got.guess.is_some(), next.is_some(), "{name}");
                let both = [(got.logits, want.logits)]
                    .into_iter()
                    .chain(got.guess.zip(want.guess));
                for (got, want) in both {
                    let (got, want) = (floats(dtype, &got), floats(dtype, &want));
                    assert!(want.iter().all(|v| v.is_finite()), "{name}");
                    assert!(!want.is_empty() && got.len() == want.len(), "{name}");
                    for (got, want) in got.chunks(VOCAB).zip(want.chunks(VOCAB)) {
                        near(&name, got, want, part(dtype));
                    }
                }
            }
        }
    }
}

/// Below and above the index's `topk`, and the 16 rows that replays tell apart: the same bytes however a prompt is cut.
fn how_a_prompt_is_cut_changes_nothing<B: Runs>(device: &Device<B>) {
    cuts_change_nothing::<B, Latent>(device);
}

/// The same, the model's latent attention `L`'s.
fn cuts_change_nothing<B: Runs, L: LatentMixer<B, Affine>>(device: &Device<B>) {
    let tokens = tokens(40);
    for (dtype, format) in KINDS {
        let model = on_with::<B, L>(device, dtype, format, Native);
        let read = |cuts: &[usize]| {
            let mut sequence = model.start();
            let mut logits = Vec::new();
            let mut rest = &tokens[..];
            for &rows in cuts {
                let (piece, after) = rest.split_at(rows);
                logits.extend(model.run(made::shape(rows), &mut sequence, piece).unwrap());
                rest = after;
            }
            logits.extend(model.decode(&mut sequence, rest));
            logits.extend(model.decode(&mut sequence, &[8, 2, 5]));
            logits
        };
        let decoded = read(&[]);
        for cuts in [&[40][..], &[16, 24], &[17, 23], &[3, 1, 17, 16], &[33]] {
            assert!(read(cuts) == decoded, "{dtype:?}, {format:?}, {cuts:?}");
        }
    }
}

fn sequences_in_one_step_equal_their_solo_runs<B: Runs>(device: &Device<B>) {
    sequences_are_their_own::<B, Latent>(device);
}

/// The same, the model's latent attention `L`'s.
fn sequences_are_their_own<B: Runs, L: LatentMixer<B, Affine>>(device: &Device<B>) {
    for (dtype, format) in KINDS {
        let model = on_with::<B, L>(device, dtype, format, Native);
        let tokens = tokens(12);
        let [mut a, mut b, mut c, mut d] = [(); 4].map(|()| model.start());
        for (a, b) in [(&mut a, &mut b), (&mut c, &mut d)] {
            model.decode(a, &tokens[..9]);
            model.decode(b, &tokens[9..11]);
        }
        let shape = StepShape::Decode { sequences: 2 };
        let together = model
            .step(shape, &mut [&mut a, &mut b], &[&[7], &[2]], &[1, 1])
            .unwrap();
        let alone = [model.decode(&mut c, &[7]), model.decode(&mut d, &[2])].concat();
        assert!(together.logits == alone, "{dtype:?}, {format:?}");
        assert_eq!(model.decode(&mut a, &[3]), model.decode(&mut c, &[3]));
        assert_eq!(model.decode(&mut b, &[4]), model.decode(&mut d, &[4]));
    }
}

fn drafts_forks_and_checkpoints_change_nothing<B: Runs>(device: &Device<B>) {
    drafts_change_nothing::<B, Latent>(device);
}

/// The same, the model's latent attention `L`'s.
fn drafts_change_nothing<B: Runs, L: LatentMixer<B, Affine>>(device: &Device<B>) {
    for (dtype, format) in KINDS {
        let model = on_with::<B, L>(device, dtype, format, Native);
        let tokens = tokens(12);
        let mut plain = model.start();
        let first = model.decode(&mut plain, &tokens[..9]);
        let rest = model.decode(&mut plain, &tokens[9..]);
        // A check of which each first part is kept: then the rest, one by one.
        let row = rest.len() / 3;
        for kept in 1..=3 {
            let mut draft = model.start();
            assert!(model.decode(&mut draft, &tokens[..9]) == first);
            let shape = StepShape::Verify { draft: 2 };
            let ran = model
                .step(shape, &mut [&mut draft], &[&tokens[9..]], &[kept])
                .unwrap();
            assert!(ran.logits == rest, "{dtype:?}, {format:?}");
            let commits = (ran.commits, draft.position());
            assert_eq!(commits, (vec![Commit::Truncated], 9 + kept));
            // Another one goes on from the same rows, and completes a block that they began.
            let mut fork = model.start();
            fork.restore(draft.checkpoint()).unwrap();
            model.decode(&mut fork, &[8, 8, 8, 1]);
            let later = model.decode(&mut draft, &tokens[9 + kept..]);
            assert!(later == rest[kept * row..], "{dtype:?}, {format:?}, {kept}");
        }
    }
}

/// Past the rows that a memory has room for at first.
fn a_conversation_that_outgrows_its_memory_goes_on_the_same<B: Runs>(device: &Device<B>) {
    for (dtype, format) in KINDS {
        let model = on(device, dtype, format, Native);
        let tokens = tokens(530);
        let mut whole = model.start();
        let all = model.run(made::shape(530), &mut whole, &tokens).unwrap();
        let row = all.len() / 530;
        let logits = |from: usize, to: usize| &all[from * row..to * row];
        let mut pieces = model.start();
        let prompt = model
            .run(made::shape(250), &mut pieces, &tokens[..250])
            .unwrap();
        assert!(prompt == logits(0, 250));
        assert!(model.decode(&mut pieces, &tokens[250..256]) == *logits(250, 256));
        let checkpoint = pieces.checkpoint();
        assert!(model.decode(&mut pieces, &tokens[256..262]) == *logits(256, 262));
        let mut fork = model.start();
        fork.restore(checkpoint).unwrap();
        assert!(model.decode(&mut fork, &tokens[256..259]) == *logits(256, 259));
        let rest = model
            .run(made::shape(268), &mut pieces, &tokens[262..])
            .unwrap();
        assert!(rest == *logits(262, 530));
        assert!(model.decode(&mut fork, &tokens[259..262]) == *logits(259, 262));
    }
}

/// Memory that is used again holds NaN, or what other conversations left.
fn what_freed_memory_holds_changes_nothing<B: Runs>(device: &Device<B>) {
    for (dtype, format) in KINDS {
        let made = Made::new(dtype, format);
        let tokens = tokens(48);
        let run = |backend: &Arc<B>| {
            let delta = config(dtype).delta;
            let native = config(dtype).with_profile(Native);
            let model = Engine::on_demand(Arc::clone(backend), native, &made, 12);
            let mut sequence = model.start();
            // Of the sizes that the next states have, which come next.
            let spoil = || {
                for desc in [delta.window(), delta.state()] {
                    let nan = vec![0xff; desc.byte_len()];
                    let nan = TensorView::new(desc, &nan).unwrap();
                    let held: Vec<_> = (0..16).map(|_| backend.upload(&nan).unwrap()).collect();
                    drop(held);
                }
            };
            spoil();
            let mut logits = model
                .run(made::shape(17), &mut sequence, &tokens[..17])
                .unwrap();
            spoil();
            logits.extend(model.decode(&mut sequence, &tokens[17..30]));
            // A step that is thrown away.
            let shape = StepShape::Verify { draft: 3 };
            model
                .step(shape, &mut [&mut sequence], &[&tokens[40..44]], &[0])
                .unwrap();
            spoil();
            logits.extend(model.decode(&mut sequence, &tokens[30..]));
            logits
        };
        let fresh = run(&device.backend());
        let backend = device.backend();
        (device.keep_freed)(&backend, 1 << 28);
        for _ in 0..2 {
            assert!(run(&backend) == fresh, "{dtype:?}, {format:?}");
            assert!((device.kept_bytes)(&backend) > 0);
        }
    }
}

/// Experts all loaded, and some of them kept below a layer, each asked for by the host: the same as those loaded on demand.
fn every_store_of_experts_gives_the_same<B: Runs>(device: &Device<B>) {
    for (dtype, format) in KINDS {
        let made = Made::new(dtype, format);
        let backend = device.backend();
        let config = || config(dtype).with_profile(Native);
        let tokens = tokens(24);
        // Of any store: a prompt, then decoded tokens.
        macro_rules! run {
            ($model:expr) => {{
                let model = $model;
                let mut sequence = model.start();
                let prompt = model
                    .run(made::shape(17), &mut sequence, &tokens[..17])
                    .unwrap();
                [prompt, model.decode(&mut sequence, &tokens[17..])].concat()
            }};
        }
        let want = run!(&on(device, dtype, format, Native));
        let keys = made::experts_of(&config());
        let store = Resident::load(&*backend, &made.reader(&config()), keys).unwrap();
        let resident = Engine::new(Arc::clone(&backend), config(), &made, store, |_, _, _| {
            Ok(OnHost)
        });
        assert!(run!(&resident) == want, "{dtype:?}, {format:?}");
        for (below, slots) in [(0, 8), (3, 12), (6, 18), (6, 8)] {
            let store = made.keeping(Arc::clone(&backend), &config(), below, slots);
            let kept = Engine::new(Arc::clone(&backend), config(), &made, store, |_, _, _| {
                Ok(OnHost)
            });
            assert!(
                run!(&kept) == want,
                "{dtype:?}, {format:?}, {below}, {slots}"
            );
        }
    }
}

/// A failed load, an unknown token, and a step that isn't submitted: what comes after is as if they hadn't been.
fn steps_that_fail_change_nothing<B: Runs>(device: &Device<B>) {
    let (dtype, format) = (DType::BF16, Format::FourBit);
    let made = Made::new(dtype, format);
    let config = config(dtype).with_profile(Native);
    let backend = device.backend();
    let fails = Arc::new(AtomicBool::new(false));
    let store = made.failing(Arc::clone(&backend), &config, 8, Arc::clone(&fails));
    let model = Engine::new(backend, config, &made, store, |_, _, _| Ok(OnHost));
    let tokens = tokens(12);
    let mut plain = model.start();
    let want = model.decode(&mut plain, &tokens);

    let mut sequence = model.start();
    let mut got = model.decode(&mut sequence, &tokens[..6]);
    fails.store(true, Ordering::SeqCst);
    // All eight can't be there.
    let shape = StepShape::Verify { draft: 5 };
    let failed = model.step(shape, &mut [&mut sequence], &[&tokens[..6]], &[6]);
    assert_matches!(failed.map(|_| ()), Err(Error::Upstream(_)));
    fails.store(false, Ordering::SeqCst);
    got.extend(model.decode(&mut sequence, &tokens[6..8]));

    let unknown = u32::try_from(VOCAB).unwrap();
    let failed = model.step(made::shape(1), &mut [&mut sequence], &[&[unknown]], &[1]);
    assert!(failed.is_err());
    assert_eq!(sequence.position(), 8);
    got.extend(model.decode(&mut sequence, &tokens[8..]));
    assert!(got == want);
}

/// What a plan of the model has, so that the tests above run all of its blocks.
fn the_model_has_every_block<B: Runs>(device: &Device<B>) {
    let model = on(device, DType::BF16, Format::FourBit, Native);
    let blocks = model.blocks(made::shape(1));
    let count = |of: fn(&Block) -> bool| blocks.iter().filter(|block| of(block)).count();
    assert_eq!(count(|b| matches!(b, Block::Attention { .. })), LAYERS);
    assert_eq!(count(|b| matches!(b, Block::Router { .. })), LAYERS - 1);
    assert_eq!(count(|b| matches!(b, Block::Moe { .. })), LAYERS - 1);
    assert_eq!(count(|b| matches!(b, Block::FeedForward { .. })), LAYERS);
    assert_eq!(
        count(|b| matches!(b, Block::ResidualStep { .. })),
        2 * LAYERS - 1
    );
    let keys = made::experts_of(&config(DType::BF16));
    assert_eq!(keys.count(), 6 * (LAYERS - 1));
    let key = made::experts_of(&config(DType::BF16)).next();
    assert_matches!(
        key,
        Some(ExpertKey {
            layer: 1,
            expert: 0
        })
    );
}

/// What reads experts from disk, which is Unix's.
#[cfg(unix)]
mod disk {
    use std::{borrow::Cow, ops::Range, sync::Arc};

    use rheon_arch_glm5::{
        Config,
        testing::steps::{self as made, Engine, Format, Made, config},
    };
    use rheon_core::{
        Completion as _, DType, ExpertKey, ExpertStore as _, Priority, Profile::Native,
        ir::StepShape,
    };
    use rheon_experts::{Hosted, OnDemand, Reader, Resident};
    use rheon_experts_ssd::{Disks, Safetensors};
    use rheon_layers::moe::OnHost;

    use super::{Device, KINDS, Runs, tokens};

    /// A reader that the test shares, to read what it counts.
    struct Shared<R>(Arc<R>);

    impl<R: Reader> Reader for Shared<R> {
        fn size(&self) -> usize {
            self.0.size()
        }

        fn parts(&self, key: ExpertKey) -> rheon_core::Result<Vec<Range<usize>>> {
            self.0.parts(key)
        }

        fn read(&self, key: ExpertKey, part: usize) -> rheon_core::Result<Cow<'_, [u8]>> {
            self.0.read(key, part)
        }

        fn read_into(
            &self,
            key: ExpertKey,
            part: usize,
            at: usize,
            to: &mut [u8],
        ) -> rheon_core::Result<()> {
            self.0.read_into(key, part, at, to)
        }
    }

    /// The made-up model's checkpoint on disk, and its experts read from there.
    fn on_disk(made: &Made, config: &Config) -> (tempfile::TempDir, Arc<Disks<made::Packed>>) {
        let dir = tempfile::tempdir().unwrap();
        made.write_to(dir.path());
        let disks = Disks::new(made.catalog(config))
            .with(Safetensors::open(dir.path()).unwrap())
            .unwrap();
        (dir, Arc::new(disks))
    }

    /// A device miss that host memory serves reads nothing from the disk; once host memory has given the expert up, it is read
    /// from the disk again, once.
    pub fn disk_reads_are_counted_through_host_memory<B: Runs>(device: &Device<B>) {
        let (dtype, format) = (DType::BF16, Format::FourBit);
        let made = Made::new(dtype, format);
        let config = config(dtype).with_profile(Native);
        let (_dir, disks) = on_disk(&made, &config);
        let key = |expert: u16| ExpertKey { layer: 1, expert };
        let record = disks
            .parts(key(0))
            .unwrap()
            .iter()
            .map(ExactSizeIterator::len)
            .sum::<usize>() as u64;
        // A slot on the device, and room for two records in host memory.
        let hosted = Hosted::new(
            Shared(Arc::clone(&disks)),
            2 * usize::try_from(record).unwrap(),
        );
        let store = OnDemand::new(device.backend(), 1, hosted).unwrap();
        let read = |expert: u16| {
            let before = disks.bytes()[0];
            let leases = store.request(1, &[expert], Priority::Demand).unwrap();
            leases[0].loaded().wait_host().unwrap();
            disks.bytes()[0] - before
        };
        // 0 comes back from host memory; 2 pushes out 1, which is read again.
        assert_eq!(
            [read(0), read(1), read(0), read(2), read(1)],
            [record, record, 0, record, record]
        );
    }

    /// Experts read from the disk through host memory with room for a few, into a device store of fewer than the model has, so that
    /// they leave the device and host memory and come back: the bytes of resident ones, also after a fork from a checkpoint; and what
    /// each attention layer holds after them, copied in lowering, as the architecture shows its state only to lowering.
    pub fn experts_from_disk_and_host_memory_equal_resident_ones<B: Runs>(device: &Device<B>) {
        for (dtype, format) in KINDS {
            let made = Made::new(dtype, format);
            let backend = device.backend();
            let config = || config(dtype).with_profile(Native);
            let tokens = tokens(32);
            macro_rules! run {
                ($model:expr) => {{
                    let model = $model;
                    let mut sequence = model.start();
                    let mut logits = model
                        .run(made::shape(17), &mut sequence, &tokens[..17])
                        .unwrap();
                    logits.extend(model.decode(&mut sequence, &tokens[17..24]));
                    let mut fork = model.start();
                    fork.restore(sequence.checkpoint()).unwrap();
                    logits.extend(model.decode(&mut fork, &tokens[24..]));
                    logits.extend(model.decode(&mut sequence, &tokens[24..29]));
                    // A check of three rows that keeps two: at 31, in the middle of a block, from the second slot of each state.
                    let shape = StepShape::Verify { draft: 2 };
                    let ran = model.step(shape, &mut [&mut sequence], &[&tokens[29..32]], &[2]).unwrap();
                    logits.extend(ran.logits);
                    assert_eq!(sequence.position(), 31);
                    // What each attention layer holds after all of it, copied once the step's moves have run.
                    let shape = made::shape(1);
                    let (ran, held) = model.step_copying(shape, &mut [&mut sequence], &[&[5]], &[1]).unwrap();
                    logits.extend(ran.logits);
                    // The same 31 tokens decoded one by one: the state of the first slot of each, and the same rows.
                    let mut plain = model.start();
                    model.decode(&mut plain, &tokens[..31]);
                    let (_, plainly) = model.step_copying(shape, &mut [&mut plain], &[&[5]], &[1]).unwrap();
                    assert!(plainly == held, "a check that keeps two rows holds what decoding them holds");
                    (logits, held)
                }};
            }
            let keys = made::experts_of(&config());
            let store = Resident::load(&*backend, &made.reader(&config()), keys).unwrap();
            let want = run!(&Engine::new(
                Arc::clone(&backend),
                config(),
                &made,
                store,
                |_, _, _| Ok(OnHost)
            ));
            let (_dir, disks) = on_disk(&made, &config());
            // Room for five records in host memory, and eight slots on the device, of the 18 experts of three layers.
            let hosted = Hosted::new(Shared(Arc::clone(&disks)), 5 * disks.size());
            let store = OnDemand::new(Arc::clone(&backend), 8, hosted).unwrap();
            let got = run!(&Engine::new(
                Arc::clone(&backend),
                config(),
                &made,
                store,
                |_, _, _| Ok(OnHost)
            ));
            assert!(got.0 == want.0, "{dtype:?}, {format:?}: logits");
            // Each delta layer's window and state; each latent layer's 31 latents, the unfinished block's index key and gate, and
            // 15 pooled keys.
            let c = config();
            let size = dtype.size_bytes();
            let (latent, dim) = (c.latent.latent * size, c.latent.index.unwrap().dim * size);
            let delta = [c.delta.window().byte_len(), c.delta.state().byte_len()];
            let layer = [delta.to_vec(), vec![31 * latent, dim, dim, 15 * dim]].concat();
            let lengths: Vec<usize> = want.1.iter().map(Vec::len).collect();
            assert_eq!(
                lengths,
                [layer.clone(), layer].concat(),
                "{dtype:?}, {format:?}"
            );
            assert!(got.1 == want.1, "{dtype:?}, {format:?}: state");
            assert!(disks.bytes()[0] > 0);
        }
    }
}

/// What a backend runs that has replays, and experts that the device finds or starts early with: Metal, for now.
#[cfg(target_os = "macos")]
mod listed {
    use std::sync::Arc;

    use rheon_arch_glm5::testing::steps::{
        self as made, Engine, Format, LAYERS, Made, Ran, config,
    };
    use rheon_core::{
        Cut, DType,
        Profile::{self, Replay},
    };
    use rheon_experts::Resident;
    use rheon_layers::moe::{Kept, Lists, MoeEarly, Swiglu};
    use rheon_quant_mlx::Affine;

    use super::{Device, KINDS, Runs, on, tokens};

    /// A replay rounds a prompt of up to 16 rows as it rounds decoded ones, and a longer one's rows that choose otherwise.
    pub fn a_replays_short_prompts_equal_decoding<B: Runs>(device: &Device<B>) {
        let model = on(device, DType::BF16, Format::FourBit, Replay);
        let tokens = tokens(33);
        let (mut short, mut long, mut decoded) = (model.start(), model.start(), model.start());
        let want = model.decode(&mut decoded, &tokens);
        let pieces = [&tokens[..16], &tokens[16..32], &tokens[32..]];
        let got: Vec<u8> = pieces
            .iter()
            .flat_map(|piece| {
                model
                    .run(made::shape(piece.len()), &mut short, piece)
                    .unwrap()
            })
            .collect();
        assert!(got == want);
        let got = model.run(made::shape(33), &mut long, &tokens).unwrap();
        assert!(got != want);
    }

    /// Experts that are all loaded, which the device finds; some, with which a layer starts early; and those that the host asks for.
    pub fn every_way_to_run_experts_gives_the_same<B: Runs + MoeEarly<Swiglu, Affine>>(
        device: &Device<B>,
    ) {
        for (dtype, format) in KINDS {
            for &profile in device.profiles {
                experts(device, dtype, format, profile);
            }
        }
    }

    fn experts<B: Runs + MoeEarly<Swiglu, Affine>>(
        device: &Device<B>,
        dtype: DType,
        format: Format,
        profile: Profile,
    ) {
        let made = Made::new(dtype, format);
        let backend = device.backend();
        let config = || config(dtype).with_profile(profile);
        let tokens = tokens(24);
        let host = on(device, dtype, format, profile);
        let mut sequence = host.start();
        let want = [
            host.run(made::shape(17), &mut sequence, &tokens[..17])
                .unwrap(),
            host.decode(&mut sequence, &tokens[17..]),
        ]
        .concat();

        let keys = made::experts_of(&config());
        let store = Resident::load(&*backend, &made.reader(&config()), keys).unwrap();
        let listed = Engine::new(Arc::clone(&backend), config(), &made, store, Lists::new);
        let (cuts, lands) = listed.cuts(made::shape(1));
        assert_eq!(cuts.len(), LAYERS - 1);
        // Quantized and unquantized experts alike are found by the device.
        assert!(
            cuts.iter().all(|cut| matches!(cut, Cut::Submit(_))),
            "{format:?}"
        );
        assert!(lands.is_empty(), "{format:?}");
        let mut sequence = listed.start();
        let got = [
            listed
                .run(made::shape(17), &mut sequence, &tokens[..17])
                .unwrap(),
            listed.decode(&mut sequence, &tokens[17..]),
        ]
        .concat();
        assert!(got == want, "{dtype:?}, {format:?}");

        for (below, slots) in [(0, 8), (3, 12), (6, 18), (6, 8)] {
            let store = made.keeping(Arc::clone(&backend), &config(), below, slots);
            let kept = Engine::new(Arc::clone(&backend), config(), &made, store, Kept::new);
            let mut sequence = kept.start();
            let mut early = 0;
            let mut got = Vec::new();
            for piece in [
                &tokens[..17],
                &tokens[17..18],
                &tokens[18..20],
                &tokens[20..],
            ] {
                let shape = made::shape(piece.len());
                let ran = kept.step(shape, &mut [&mut sequence], &[piece], &[piece.len()]);
                let Ran {
                    logits, segments, ..
                } = ran.unwrap();
                early += segments - LAYERS;
                got.extend(logits);
            }
            assert!(got == want, "{dtype:?}, {format:?}, {below}, {slots}");
            assert_eq!(early > 0, below > 0, "{format:?}, {below}");
        }
    }
}

/// The model's latent attention by parts: what makes a model exact holds of it too.
mod by_parts {
    use rheon_arch_glm5::mixers::{ByParts, LatentParts};
    use rheon_quant_mlx::Affine;

    use super::{Device, Runs};

    pub fn how_a_prompt_is_cut_changes_nothing<B: Runs + LatentParts<Affine>>(device: &Device<B>) {
        super::cuts_change_nothing::<B, ByParts>(device);
    }

    pub fn sequences_in_one_step_equal_their_solo_runs<B: Runs + LatentParts<Affine>>(
        device: &Device<B>,
    ) {
        super::sequences_are_their_own::<B, ByParts>(device);
    }

    pub fn drafts_forks_and_checkpoints_change_nothing<B: Runs + LatentParts<Affine>>(
        device: &Device<B>,
    ) {
        super::drafts_change_nothing::<B, ByParts>(device);
    }
}

/// Declares the tests of [`by_parts`] on the [`Device`] an expression gives, in a module of that name, each with the attributes after
/// it.
macro_rules! by_parts_on {
    ($device:expr $(, #[$attr:meta])* $(,)?) => {
        mod by_parts {
            use super::*;

            rheon_testing::tests_on! {
                [$(#[$attr])*] $device, [super::super::by_parts]:
                how_a_prompt_is_cut_changes_nothing,
                sequences_in_one_step_equal_their_solo_runs,
                drafts_forks_and_checkpoints_change_nothing,
            }
        }
    };
}

/// Declares the tests that every device backend runs, on the [`Device`] an expression gives, each with the attributes after it.
macro_rules! on_each_device {
    ($device:expr $(, #[$attr:meta])* $(,)?) => {
        rheon_testing::tests_on! {
            [$(#[$attr])*] $device, [super]:
            logits_agree_with_the_cpus,
            guesses_agree_with_the_cpus,
            how_a_prompt_is_cut_changes_nothing,
            sequences_in_one_step_equal_their_solo_runs,
            drafts_forks_and_checkpoints_change_nothing,
            a_conversation_that_outgrows_its_memory_goes_on_the_same,
            what_freed_memory_holds_changes_nothing,
            every_store_of_experts_gives_the_same,
            steps_that_fail_change_nothing,
            the_model_has_every_block,
        }
        rheon_testing::tests_on! {
            [#[cfg(unix)] $(#[$attr])*] $device, [super::disk]:
            disk_reads_are_counted_through_host_memory,
            experts_from_disk_and_host_memory_equal_resident_ones,
        }
    };
}

/// The made-up model's runs that are recorded, and the CPU's, which hold anywhere; and the same of the model whose latent attention is
/// by parts.
mod recordings {
    use std::{ops::Range, sync::Arc};

    use rheon_arch_glm5::{
        Config, ExpertLimits, GlmRouted, Preset, ProductLimits,
        mixers::{ByParts, Latent, LatentParts},
        testing::{
            Composed, LatentMixer,
            steps::{self as made, Engine, Made, OnDemandStore, Seq, config},
        },
    };
    use rheon_backend_cpu::Backend as Cpu;
    use rheon_backend_cuda::Backend as Cuda;
    use rheon_core::{
        Backend, DType, Dense,
        Profile::{Native, Replay},
        capability::ExactOn,
        ir::StepShape,
    };
    use rheon_decoder::Decoder;
    use rheon_experts::Resident;
    use rheon_layers::moe::OnHost;
    use rheon_quant_mlx::Affine;

    use super::{Format, KINDS, Runs, VOCAB, guessing_steps, pieces, shape, tokens};

    /// Checks bytes against those recorded under a name, without the backend's.
    pub trait Check: Fn(&str, &[u8]) {}

    impl<F: Fn(&str, &[u8])> Check for F {}

    /// As recorded on the CPU.
    fn on_cpu(name: &str, got: &[u8]) {
        rheon_testing::recorded!().check(&format!("{name}_cpu"), got);
    }

    /// Compared with those recorded on the CPU, never recorded: by parts, the whole op's bytes.
    fn compared_on_cpu(name: &str, got: &[u8]) {
        rheon_testing::recorded!().compare(&format!("{name}_cpu"), got);
    }

    /// Each kind's logits in both profiles, over a prompt in pieces, a draft and decoded tokens, on `backend`, its latent attention
    /// `L`'s.
    pub fn logits<B: Runs, L: LatentMixer<B, Affine>>(
        backend: impl Fn() -> Arc<B>,
        check: impl Check,
    ) {
        let tokens = tokens(40);
        for (dtype, format) in KINDS {
            for profile in [Replay, Native] {
                let made = Made::new(dtype, format);
                let config = config(dtype).with_profile(profile);
                let got = over(&engine::<B, L>(backend(), config, &made), &tokens, pieces());
                check(&format!("glm5_{dtype:?}_{format:?}_{profile:?}"), &got);
            }
        }
    }

    /// Four-bit logits and guesses of a replay with product limits, on `backend`, its latent attention `L`'s. Their long chunks round
    /// some products' weights, the join's among them, so they aren't those of a replay without limits.
    pub fn limited_logits<B: Runs, L: LatentMixer<B, Affine>>(
        backend: impl Fn() -> Arc<B>,
        check: impl Check,
    ) {
        let (dtype, format) = (DType::BF16, Format::FourBit);
        let tokens = tokens(60);
        let made = Made::new(dtype, format);
        let replay = || config(dtype).with_profile(Replay);
        let drafting = || made::drafting(dtype).with_profile(Replay);
        let engine = |config| engine::<B, L>(backend(), config, &made);

        // Without the layer that guesses.
        let limited = over(&engine(limited(replay())), &tokens, limited_pieces());
        let unlimited = over(&engine(replay()), &tokens, limited_pieces());
        // A 16-row chunk keeps a decode step's weights; one of 17 rows rounds the experts', and one of 21 more.
        let rows = |range: Range<usize>| range.start * VOCAB * 2..range.end * VOCAB * 2;
        assert_eq!(limited[rows(0..16)], unlimited[rows(0..16)]);
        assert_ne!(limited[rows(16..33)], unlimited[rows(16..33)]);
        assert_ne!(limited[rows(33..54)], unlimited[rows(33..54)]);
        check("glm5_limits_BF16_FourBit_Replay", &limited);

        // With it: the join's product is rounded in the long chunk too, which only the check after it reads.
        let limited = guessed(
            &engine(made::guessing(self::limited(drafting()))),
            limited_steps(&tokens),
        );
        let unlimited = guessed(&engine(made::guessing(drafting())), limited_steps(&tokens));
        assert_ne!(limited, unlimited, "limits that round nothing pin nothing");
        check("glm5_limits_guesses_BF16_FourBit_Replay", &limited);
    }

    /// Each kind's logits and guesses with the layer that guesses, in both profiles, over [`guessing_steps`], on `backend`, its latent
    /// attention `L`'s.
    pub fn guesses<B: Runs, L: LatentMixer<B, Affine>>(
        backend: impl Fn() -> Arc<B>,
        check: impl Check,
    ) {
        let tokens = tokens(24);
        for (dtype, format) in KINDS {
            for profile in [Replay, Native] {
                let made = Made::new(dtype, format);
                let config = made::guessing(made::drafting(dtype).with_profile(profile));
                let got = guessed(
                    &engine::<B, L>(backend(), config, &made),
                    guessing_steps(&tokens),
                );
                check(
                    &format!("glm5_guesses_{dtype:?}_{format:?}_{profile:?}"),
                    &got,
                );
            }
        }
    }

    /// Each kind in both profiles, over a prompt in pieces, a draft and decoded tokens, on `backend`: what each latent and delta
    /// layer holds before each step, which a sequence goes on from, and the logits, the same by parts as whole.
    pub fn by_parts_holds_what_the_whole_op_does<B: Runs + LatentParts<Affine>>(
        backend: impl Fn() -> Arc<B>,
    ) {
        let tokens = tokens(40);
        for (dtype, format) in KINDS {
            for profile in [Replay, Native] {
                let made = Made::new(dtype, format);
                let config = || config(dtype).with_profile(profile);
                let whole = engine::<B, Latent>(backend(), config(), &made);
                let parts = engine::<B, ByParts>(backend(), config(), &made);
                let (mut held, mut composed) = (whole.start(), parts.start());
                let mut steps = 0;
                for (range, draft) in pieces() {
                    let name = format!("{dtype:?}, {format:?}, {profile:?}, {range:?}");
                    let (piece, shape) = (&tokens[range.clone()], shape(&range, draft));
                    let want = copying(&whole, &mut held, piece, shape);
                    let got = copying(&parts, &mut composed, piece, shape);
                    assert!(got.1 == want.1, "{name}: what the layers hold");
                    assert!(got.0 == want.0, "{name}: the logits");
                    steps += usize::from(!want.1.is_empty());
                }
                assert!(steps > 0);
            }
        }
    }

    /// The logits of a step of `piece`, of shape `shape`, which keeps every row, and what each layer held before it.
    fn copying<B: Runs, L: LatentMixer<B, Affine>>(
        engine: &Engine<B, OnDemandStore<B>, OnHost, L>,
        sequence: &mut Seq<B>,
        piece: &[u32],
        shape: StepShape,
    ) -> (Vec<u8>, Vec<Vec<u8>>) {
        let rows = [piece.len()];
        let ran = engine.step_copying(shape, &mut [sequence], &[piece], &rows);
        let (ran, held) = ran.unwrap();
        (ran.logits, held)
    }

    #[test]
    fn logits_are_those_recorded() {
        logits::<_, Latent>(|| Arc::new(Cpu::new()), on_cpu);
    }

    #[test]
    fn limited_logits_are_those_recorded() {
        limited_logits::<_, Latent>(|| Arc::new(Cpu::new()), on_cpu);
    }

    #[test]
    fn guesses_are_those_recorded() {
        guesses::<_, Latent>(|| Arc::new(Cpu::new()), on_cpu);
    }

    #[test]
    fn by_parts_logits_are_those_recorded() {
        logits::<_, ByParts>(|| Arc::new(Cpu::new()), compared_on_cpu);
    }

    #[test]
    fn by_parts_limited_logits_are_those_recorded() {
        limited_logits::<_, ByParts>(|| Arc::new(Cpu::new()), compared_on_cpu);
    }

    #[test]
    fn by_parts_guesses_are_those_recorded() {
        guesses::<_, ByParts>(|| Arc::new(Cpu::new()), compared_on_cpu);
    }

    /// The model whose latent attention is by parts is exact where the whole op's is: on the CPU and CUDA, in each format.
    #[test]
    fn by_parts_is_exact_where_the_whole_op_is() {
        fn exact<B: Backend, A: ExactOn<B>>() {}
        exact::<Cpu, ByPartsModel<Cpu, Dense, Resident<Cpu>>>();
        exact::<Cpu, ByPartsModel<Cpu, Affine, OnDemandStore<Cpu>>>();
        exact::<Cuda, ByPartsModel<Cuda, Dense, Resident<Cuda>>>();
        exact::<Cuda, ByPartsModel<Cuda, Affine, OnDemandStore<Cuda>>>();
    }

    #[test]
    fn by_parts_holds_what_the_whole_op_does_on_the_cpu() {
        by_parts_holds_what_the_whole_op_does(|| Arc::new(Cpu::new()));
    }

    /// GLM-5 on `B` of its own parts in format `Q`, its latent attention by parts, its experts from `S`.
    pub type ByPartsModel<B, Q, S> = Decoder<Composed<Preset<Q>>, B, GlmRouted<B, Preset<Q>, S>>;

    /// The model of `made` with `config` on `backend`, its latent attention `L`'s.
    pub fn engine<B: Runs, L: LatentMixer<B, Affine>>(
        backend: Arc<B>,
        config: Config,
        made: &Made,
    ) -> Engine<B, OnDemandStore<B>, OnHost, L> {
        Engine::on_demand_with(backend, config, made, 12)
    }

    /// The logits of each step over `tokens`: the rows of each range, a check if it says so.
    pub fn over<B: Runs, L: LatentMixer<B, Affine>>(
        engine: &Engine<B, OnDemandStore<B>, OnHost, L>,
        tokens: &[u32],
        steps: impl IntoIterator<Item = (Range<usize>, bool)>,
    ) -> Vec<u8> {
        let mut sequence = engine.start();
        let mut logits = Vec::new();
        for (range, draft) in steps {
            let (piece, shape) = (&tokens[range.clone()], shape(&range, draft));
            logits.extend(engine.run(shape, &mut sequence, piece).unwrap());
        }
        logits
    }

    /// Each step's logits, then its guess's, one after another: steps of tokens, the rows they keep and the token after them.
    pub fn guessed<'a, B: Runs, L: LatentMixer<B, Affine>>(
        engine: &Engine<B, OnDemandStore<B>, OnHost, L>,
        steps: impl IntoIterator<Item = (&'a [u32], usize, Option<u32>)>,
    ) -> Vec<u8> {
        let mut sequence = engine.start();
        let mut logits = Vec::new();
        for (piece, kept, next) in steps {
            let ran = engine.guess(&mut sequence, piece, kept, next).unwrap();
            logits.extend(
                ran.logits
                    .into_iter()
                    .chain(ran.guess.into_iter().flatten()),
            );
        }
        logits
    }

    /// Limits under which, in the made-up model, a 16-row chunk keeps a decode step's weights; a 17-row one rounds routed
    /// experts' (34 picks among 6) and stores every other product's; and a 21-row one rounds the weights of products 128 wide or
    /// narrower (the join's among them), of the keys and of routed experts, and stores those of wider ones (delta's stacked
    /// inputs).
    fn limits() -> ProductLimits {
        ProductLimits {
            forward: vec![(128, 18)],
            wide: 1 << 20,
            transposed: 18,
            experts: ExpertLimits {
                sorted: 32,
                picks: 32,
                per_expert: 4,
            },
        }
    }

    /// `config` with [`limits`].
    fn limited(mut config: Config) -> Config {
        config.limits = Some(limits());
        config
    }

    /// Chunks of 16, 17 and 21 rows, a draft, and two decoded tokens: which of 60 tokens each step reads, and whether it is a draft.
    fn limited_pieces() -> impl Iterator<Item = (Range<usize>, bool)> {
        let pieces = [
            (0..16, false),
            (16..33, false),
            (33..54, false),
            (54..58, true),
        ];
        pieces
            .into_iter()
            .chain((58..60).map(|at| (at..at + 1, false)))
    }

    /// With the layer that guesses: a 21-row chunk of `tokens` and a check, as [`guessed`] takes them.
    fn limited_steps(tokens: &[u32]) -> [(&[u32], usize, Option<u32>); 2] {
        [(&tokens[..21], 21, None), (&tokens[21..24], 2, Some(5))]
    }
}

#[cfg(target_os = "macos")]
mod metal {
    use std::sync::Arc;

    use rheon_arch_glm5::mixers::{ByParts, Latent};
    use rheon_backend_metal::Backend;
    use rheon_core::Profile::{Native, Replay};

    use super::{
        Device,
        recordings::{by_parts_holds_what_the_whole_op_does, guesses, limited_logits, logits},
    };

    /// Metal, in both profiles.
    fn metal() -> Device<Backend> {
        Device {
            open: || Backend::new().unwrap(),
            profiles: &[Replay, Native],
            keep_freed: Backend::keep_freed,
            kept_bytes: Backend::kept_bytes,
        }
    }

    /// As recorded on Metal, on the kind of GPU it was recorded on.
    fn on_metal(name: &str, got: &[u8]) {
        rheon_testing::recorded!().check_gpu(
            &rheon_backend_metal::architecture().unwrap(),
            &format!("{name}_metal"),
            got,
        );
    }

    /// Compared with those recorded on Metal, never recorded: by parts, the whole op's bytes.
    fn compared_on_metal(name: &str, got: &[u8]) {
        let gpu = rheon_backend_metal::architecture().unwrap();
        rheon_testing::recorded!().compare_gpu(&gpu, &format!("{name}_metal"), got);
    }

    on_each_device!(metal());

    by_parts_on!(metal());

    rheon_testing::tests_on! {
        [] metal(), [super::listed]:
        a_replays_short_prompts_equal_decoding,
        every_way_to_run_experts_gives_the_same,
    }

    #[test]
    fn logits_are_those_recorded() {
        logits::<_, Latent>(|| metal().backend(), on_metal);
    }

    #[test]
    fn limited_logits_are_those_recorded() {
        limited_logits::<_, Latent>(|| metal().backend(), on_metal);
    }

    #[test]
    fn guesses_are_those_recorded() {
        guesses::<_, Latent>(|| metal().backend(), on_metal);
    }

    #[test]
    fn by_parts_logits_are_those_recorded() {
        logits::<_, ByParts>(|| metal().backend(), compared_on_metal);
    }

    #[test]
    fn by_parts_limited_logits_are_those_recorded() {
        limited_logits::<_, ByParts>(|| metal().backend(), compared_on_metal);
    }

    #[test]
    fn by_parts_guesses_are_those_recorded() {
        guesses::<_, ByParts>(|| metal().backend(), compared_on_metal);
    }

    #[test]
    fn by_parts_holds_what_the_whole_op_does_on_metal() {
        by_parts_holds_what_the_whole_op_does(|| Arc::new(Backend::new().unwrap()));
    }
}

/// The CPU, for the tests that ask nothing of its memory.
mod cpu {
    use rheon_backend_cpu::Backend;
    use rheon_core::Profile::{Native, Replay};

    use super::Device;

    fn cpu() -> Device<Backend> {
        Device {
            open: Backend::new,
            profiles: &[Replay, Native],
            keep_freed: |_, _| {},
            kept_bytes: |_| 0,
        }
    }

    by_parts_on!(cpu());
}

mod cuda {
    use std::sync::Arc;

    use rheon_arch_glm5::testing::steps::{self as made, Engine, Format, Made, config};
    use rheon_backend_cuda::Backend;
    use rheon_core::{DType, Profile::Native, ir::StepShape};

    use super::{Device, tokens};

    /// CUDA, in its one profile.
    fn cuda() -> Device<Backend> {
        Device {
            open: || Backend::new().unwrap(),
            profiles: &[Native],
            keep_freed: Backend::keep_freed,
            kept_bytes: Backend::kept_bytes,
        }
    }

    on_each_device!(cuda(), #[ignore = "needs a CUDA device"]);

    by_parts_on!(cuda(), #[ignore = "needs a CUDA device"]);

    /// Bytes copied on the device and transfers the host waits for, per decoded token, don't grow with a conversation: through growth
    /// past a memory, a fork, and a check that keeps part of its rows. What rows move is counted exactly in the backend's
    /// `tests/grown.rs`; this bounds everything a step copies, which also includes per-step work of a fixed size.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn traffic_per_token_does_not_grow_with_a_conversation() {
        let (dtype, format) = (DType::BF16, Format::FourBit);
        let made = Made::new(dtype, format);
        let backend = Arc::new(Backend::new().unwrap());
        let config = config(dtype).with_profile(Native);
        let model = Engine::on_demand(Arc::clone(&backend), config, &made, 12);
        let tokens = tokens(700);
        let mut sequence = model.start();
        model
            .run(made::shape(16), &mut sequence, &tokens[..16])
            .unwrap();
        let start = backend.traffic();
        // Per decoded token since the prompt, after `at` tokens.
        let mut averages = Vec::new();
        let mut at = 16;
        for until in [166, 616] {
            while at < until {
                if at == 300 {
                    // A fork that goes on a while, and a check that keeps two of its four rows.
                    let mut fork = model.start();
                    fork.restore(sequence.checkpoint()).unwrap();
                    model.decode(&mut fork, &tokens[at..at + 8]);
                    let shape = StepShape::Verify { draft: 3 };
                    model
                        .step(shape, &mut [&mut sequence], &[&tokens[at..at + 4]], &[2])
                        .unwrap();
                    at += 2;
                }
                model.decode(&mut sequence, &tokens[at..=at]);
                at += 1;
            }
            let now = backend.traffic();
            let decoded = (at - 16) as u64;
            averages.push(
                [now.copied - start.copied, now.transfers - start.transfers].map(|n| n / decoded),
            );
        }
        let [early, late] = [averages[0], averages[1]];
        // Both counters count: a step copies rows on the device and reads its logits back.
        assert!(early.iter().all(|&n| n > 0), "{early:?}");
        // Rows that grow move once in a while, by doubling: on average a token moves a bounded number of rows.
        assert!(
            late[0] <= 2 * early[0].max(1),
            "copied {early:?} then {late:?}"
        );
        assert!(
            late[1] <= 2 * early[1].max(1),
            "transfers {early:?} then {late:?}"
        );
    }
}
