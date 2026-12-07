//! A small GLM-5 with made-up weights, from tokens to logits, against the CPU backend; and steps that don't change it, on the device.
//! Native arithmetic only, as this backend has no other.

use std::{
    assert_matches,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

use made::{Engine, Format, LAYERS, Made, OnDemandStore, VOCAB, config};
use rheon_core::{
    Backend as _, Commit, Completion as _, DType, Error, ExpertKey, ExpertStore as _, Priority,
    Profile::Native,
    TensorView,
    ir::{Block, StepShape},
};
use rheon_experts::{Hosted, OnDemand, Reader, Resident};
use rheon_experts_ssd::{Disks, Safetensors};
use rheon_layers_moe::OnHost;
use values::floats;

mod made;
mod values;

type Cpu = rheon_backend_cpu::Backend;
type Cuda = rheon_backend_cuda::Backend;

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

type OnDevice = Engine<Cuda, OnDemandStore<Cuda>, OnHost>;

/// The model on the device, whose store has room for one layer's experts and a half.
fn on_device(dtype: DType, format: Format) -> OnDevice {
    let made = Made::new(dtype, format);
    Engine::on_demand(
        Arc::new(Cuda::new().unwrap()),
        config(dtype).with_profile(Native),
        &made,
        12,
    )
}

/// Each value within `part` of the row's largest, or the same bits.
#[track_caller]
fn near(name: &str, got: &[f32], want: &[f32], part: f32) {
    assert_eq!(got.len(), want.len(), "{name}");
    let most = part
        * want
            .iter()
            .filter(|v| v.is_finite())
            .fold(0.0_f32, |m, v| m.max(v.abs()));
    for (at, (got, want)) in got.iter().zip(want).enumerate() {
        let same = got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan());
        assert!(
            same || (got - want).abs() <= most,
            "{name}, {at}: {got} instead of {want}"
        );
    }
}

fn part(dtype: DType) -> f32 {
    if dtype == DType::F32 {
        1e-4
    } else {
        1.0 / 16.0
    }
}

#[test]
#[ignore = "needs a CUDA device"]
fn logits_agree_with_the_cpus() {
    for (dtype, format) in KINDS {
        let made = Made::new(dtype, format);
        let device = on_device(dtype, format);
        let cpu = Engine::on_demand(
            Arc::new(Cpu::new()),
            config(dtype).with_profile(Native),
            &made,
            12,
        );
        let tokens = tokens(40);
        let (mut got, mut want) = (device.start(), cpu.start());
        // A prompt, a long one, a draft, and decoded tokens.
        let pieces = [(0..9, false), (9..30, false), (30..34, true)];
        let decoded = (34..40).map(|at| (at..at + 1, false));
        for (range, draft) in pieces.into_iter().chain(decoded) {
            let piece = &tokens[range.clone()];
            let shape = if draft {
                StepShape::Verify {
                    draft: piece.len() - 1,
                }
            } else {
                made::shape(piece.len())
            };
            let got = device.run(shape, &mut got, piece).unwrap();
            let want = cpu.run(shape, &mut want, piece).unwrap();
            let name = format!("{dtype:?}, {format:?}, {range:?}");
            let (got, want) = (floats(dtype, &got), floats(dtype, &want));
            assert!(want.iter().all(|v| v.is_finite()), "{name}");
            assert_eq!([got.len(), want.len()], [range.len() * VOCAB; 2], "{name}");
            for (got, want) in got.chunks(VOCAB).zip(want.chunks(VOCAB)) {
                near(&name, got, want, part(dtype));
            }
        }
    }
}

/// The layer that guesses gives what it gives on the CPU: after a prompt in two chunks, a check that keeps part of its rows, and
/// decoded tokens.
#[test]
#[ignore = "needs a CUDA device"]
fn guesses_agree_with_the_cpus() {
    for (dtype, format) in KINDS {
        let made = Made::new(dtype, format);
        let config = || made::drafting(dtype).with_profile(Native);
        let device = Engine::on_demand(Arc::new(Cuda::new().unwrap()), config(), &made, 12)
            .with_drafts(&made);
        let cpu = Engine::on_demand(Arc::new(Cpu::new()), config(), &made, 12).with_drafts(&made);
        let tokens = tokens(24);
        let (mut got, mut want) = (device.start(), cpu.start());
        let steps = [
            (&tokens[..9], 9, None),
            (&tokens[9..20], 11, None),
            (&tokens[20..23], 2, Some(5)),
            (&[5][..], 1, Some(tokens[23])),
            (&tokens[23..], 1, Some(3)),
        ];
        for (at, (piece, kept, next)) in steps.into_iter().enumerate() {
            let name = format!("{dtype:?}, {format:?}, step {at}");
            let got = device.guess(&mut got, piece, kept, next).unwrap();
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

/// A check that the device decides keeps what the host would from the same picks: the same decision and guess, and the same next
/// step, to the byte.
#[test]
#[ignore = "needs a CUDA device"]
fn checks_decided_on_the_device_keep_what_the_host_would() {
    for (dtype, format) in KINDS {
        let made = Made::new(dtype, format);
        let device = Engine::on_demand(
            Arc::new(Cuda::new().unwrap()),
            made::drafting(dtype).with_profile(Native),
            &made,
            12,
        )
        .with_drafts(&made);
        let tokens = tokens(24);
        let (mut on_device, mut host) = (device.start(), device.start());
        for sequence in [&mut on_device, &mut host] {
            device.guess(sequence, &tokens[..9], 9, None).unwrap();
            device.guess(sequence, &tokens[9..20], 11, None).unwrap();
            device
                .guess(sequence, &tokens[20..21], 1, Some(tokens[21]))
                .unwrap();
        }
        let check = [tokens[21], tokens[22]];
        let (decision, guess) = device.check_on_device(&mut on_device, &check).unwrap();
        let ran = device
            .guess(&mut host, &check, decision.kept, Some(decision.next))
            .unwrap();
        let best = |bytes: &[u8]| -> Vec<u32> {
            floats(dtype, bytes)
                .chunks(VOCAB)
                .map(|row| rheon_core::best_token(row.iter().copied()))
                .collect()
        };
        let name = format!("{dtype:?}, {format:?}");
        assert_eq!(
            decision,
            rheon_core::decide(&best(&ran.logits), &check),
            "{name}"
        );
        assert_eq!(guess, best(&ran.guess.unwrap()), "{name}");
        let after = |sequence: &mut _| {
            device
                .guess(sequence, &[decision.next], 1, Some(3))
                .unwrap()
        };
        let (got, want) = (after(&mut on_device), after(&mut host));
        assert_eq!((got.logits, got.guess), (want.logits, want.guess), "{name}");
    }
}

/// Below and above the index's `topk`: the same bytes however a prompt is cut.
#[test]
#[ignore = "needs a CUDA device"]
fn how_a_prompt_is_cut_changes_nothing() {
    let tokens = tokens(40);
    for (dtype, format) in KINDS {
        let model = on_device(dtype, format);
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

#[test]
#[ignore = "needs a CUDA device"]
fn sequences_in_one_step_equal_their_solo_runs() {
    for (dtype, format) in KINDS {
        let model = on_device(dtype, format);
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

#[test]
#[ignore = "needs a CUDA device"]
fn drafts_forks_and_checkpoints_change_nothing() {
    for (dtype, format) in KINDS {
        let model = on_device(dtype, format);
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
            assert_eq!(
                (ran.commits, draft.position()),
                (vec![Commit::Truncated], 9 + kept)
            );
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
#[test]
#[ignore = "needs a CUDA device"]
fn a_conversation_that_outgrows_its_memory_goes_on_the_same() {
    for (dtype, format) in KINDS {
        let model = on_device(dtype, format);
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
#[test]
#[ignore = "needs a CUDA device"]
fn what_freed_memory_holds_changes_nothing() {
    for (dtype, format) in KINDS {
        let made = Made::new(dtype, format);
        let tokens = tokens(48);
        let run = |backend: &Arc<Cuda>| {
            let delta = config(dtype).delta;
            let model = Engine::on_demand(
                Arc::clone(backend),
                config(dtype).with_profile(Native),
                &made,
                12,
            );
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
        let fresh = run(&Arc::new(Cuda::new().unwrap()));
        let backend = Arc::new(Cuda::new().unwrap());
        backend.keep_freed(1 << 28);
        for _ in 0..2 {
            assert!(run(&backend) == fresh, "{dtype:?}, {format:?}");
            assert!(backend.kept_bytes() > 0);
        }
    }
}

/// Experts all loaded, and some of them kept below a layer, each asked for by the host: the same as those loaded on demand.
#[test]
#[ignore = "needs a CUDA device"]
fn every_store_of_experts_gives_the_same() {
    for (dtype, format) in KINDS {
        let made = Made::new(dtype, format);
        let backend = Arc::new(Cuda::new().unwrap());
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
        let want = run!(&on_device(dtype, format));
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

/// A reader that the test shares, to read what it counts.
struct Shared<R>(Arc<R>);

impl<R: Reader> Reader for Shared<R> {
    fn size(&self) -> usize {
        self.0.size()
    }

    fn parts(&self, key: ExpertKey) -> rheon_core::Result<Vec<std::ops::Range<usize>>> {
        self.0.parts(key)
    }

    fn read(&self, key: ExpertKey, part: usize) -> rheon_core::Result<std::borrow::Cow<'_, [u8]>> {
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
fn on_disk(
    made: &Made,
    config: &rheon_arch_glm5::Config,
) -> (tempfile::TempDir, Arc<Disks<made::Packed>>) {
    let dir = tempfile::tempdir().unwrap();
    made.write_to(dir.path());
    let disks = Disks::new(made.catalog(config))
        .with(Safetensors::open(dir.path()).unwrap())
        .unwrap();
    (dir, Arc::new(disks))
}

/// A device miss that host memory serves reads nothing from the disk; once host memory has given the expert up, it is read
/// from the disk again, once.
#[test]
#[ignore = "needs a CUDA device"]
fn disk_reads_are_counted_through_host_memory() {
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
    let store = OnDemand::new(Arc::new(Cuda::new().unwrap()), 1, hosted).unwrap();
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
#[test]
#[ignore = "needs a CUDA device"]
fn experts_from_disk_and_host_memory_equal_resident_ones() {
    for (dtype, format) in KINDS {
        let made = Made::new(dtype, format);
        let backend = Arc::new(Cuda::new().unwrap());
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

/// A failed load, an unknown token, and a step that isn't submitted: what comes after is as if they hadn't been.
#[test]
#[ignore = "needs a CUDA device"]
fn steps_that_fail_change_nothing() {
    let (dtype, format) = (DType::BF16, Format::FourBit);
    let made = Made::new(dtype, format);
    let config = config(dtype).with_profile(Native);
    let backend = Arc::new(Cuda::new().unwrap());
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
#[test]
#[ignore = "needs a CUDA device"]
fn the_model_has_every_block() {
    let model = on_device(DType::BF16, Format::FourBit);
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

/// Bytes copied on the device and transfers the host waits for, per decoded token, don't grow with a conversation: through growth
/// past a memory, a fork, and a check that keeps part of its rows. What rows move is counted exactly in `tests/grown.rs`; this
/// bounds everything a step copies, which also includes per-step work of a fixed size.
#[test]
#[ignore = "needs a CUDA device"]
fn traffic_per_token_does_not_grow_with_a_conversation() {
    let (dtype, format) = (DType::BF16, Format::FourBit);
    let made = Made::new(dtype, format);
    let backend = Arc::new(Cuda::new().unwrap());
    let model = Engine::on_demand(
        Arc::clone(&backend),
        config(dtype).with_profile(Native),
        &made,
        12,
    );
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
