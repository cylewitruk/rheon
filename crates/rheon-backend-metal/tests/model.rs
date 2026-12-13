//! A small GLM-5 with made-up weights, from tokens to logits.

#![cfg(target_os = "macos")]

use std::{
    assert_matches,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

use rheon_arch_glm5::testing::steps::{
    self as made, Engine, Format, LAYERS, Made, OnDemandStore, Ran, VOCAB, config,
};
use rheon_backend_cpu::Backend as Cpu;
use rheon_backend_metal::Backend;
use rheon_core::{
    Backend as _, Commit, Cut, DType, Error, ExpertKey,
    Profile::{self, Native, Replay},
    TensorView,
    ir::{Block, StepShape},
};
use rheon_experts::Resident;
use rheon_layers::moe::{Kept, Lists, OnHost};
use rheon_testing::values::{floats, near_largest as near};

mod recorded;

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

type Metal = Engine<Backend, OnDemandStore<Backend>, OnHost>;

/// The model on the GPU, whose store has room for one layer's experts and a half.
fn metal(dtype: DType, format: Format, profile: Profile) -> Metal {
    let made = Made::new(dtype, format);
    let config = config(dtype).with_profile(profile);
    Engine::on_demand(Arc::new(Backend::new().unwrap()), config, &made, 12)
}

#[test]
fn logits_agree_with_the_cpus() {
    for (dtype, format) in KINDS {
        for profile in [Replay, Native] {
            let made = Made::new(dtype, format);
            let config = || config(dtype).with_profile(profile);
            let metal = metal(dtype, format, profile);
            let cpu = Engine::on_demand(Arc::new(Cpu::new()), config(), &made, 12);
            let tokens = tokens(40);
            let mut got = metal.start();
            let mut want = cpu.start();
            let part = if dtype == DType::F32 {
                1e-4
            } else {
                1.0 / 16.0
            };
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
                let got = metal.run(shape, &mut got, piece).unwrap();
                let want = cpu.run(shape, &mut want, piece).unwrap();
                let name = format!("{dtype:?}, {format:?}, {profile:?}, {range:?}");
                let (got, want) = (floats(dtype, &got), floats(dtype, &want));
                assert!(want.iter().all(|v| v.is_finite()), "{name}");
                let values = range.len() * VOCAB;
                assert_eq!([got.len(), want.len()], [values; 2], "{name}");
                // Each row by its own largest.
                for (got, want) in got.chunks(VOCAB).zip(want.chunks(VOCAB)) {
                    near(&name, got, want, part);
                }
            }
        }
    }
}

/// Each kind's logits on Metal and the CPU in both profiles, over a prompt in pieces, a draft and decoded tokens, as recorded.
#[test]
fn logits_are_those_recorded() {
    let tokens = tokens(40);
    let pieces = [(0..9, false), (9..30, false), (30..34, true)];
    let decoded = (34..40).map(|at| (at..at + 1, false));
    let shape = |range: &std::ops::Range<usize>, draft| {
        if draft {
            StepShape::Verify {
                draft: range.len() - 1,
            }
        } else {
            made::shape(range.len())
        }
    };
    for (dtype, format) in KINDS {
        for profile in [Replay, Native] {
            let made = Made::new(dtype, format);
            let config = || config(dtype).with_profile(profile);
            let metal = metal(dtype, format, profile);
            let cpu = Engine::on_demand(Arc::new(Cpu::new()), config(), &made, 12);
            let (mut on_metal, mut on_cpu) = (metal.start(), cpu.start());
            let (mut got, mut want) = (Vec::new(), Vec::new());
            for (range, draft) in pieces.clone().into_iter().chain(decoded.clone()) {
                let (piece, shape) = (&tokens[range.clone()], shape(&range, draft));
                got.extend(metal.run(shape, &mut on_metal, piece).unwrap());
                want.extend(cpu.run(shape, &mut on_cpu, piece).unwrap());
            }
            let name = format!("glm5_{dtype:?}_{format:?}_{profile:?}");
            recorded::check_gpu(&format!("{name}_metal"), &got);
            recorded::check(&format!("{name}_cpu"), &want);
        }
    }
}

/// The layer that guesses gives what it gives on the CPU: after a prompt in two chunks, a check that keeps part of its rows, and
/// decoded tokens.
#[test]
fn guesses_agree_with_the_cpus() {
    for (dtype, format) in KINDS {
        for profile in [Replay, Native] {
            let made = Made::new(dtype, format);
            let config = || made::drafting(dtype).with_profile(profile);
            let gpu = Arc::new(Backend::new().unwrap());
            let metal = Engine::on_demand(gpu, config(), &made, 12).with_drafts(&made);
            let cpu = Engine::on_demand(Arc::new(Cpu::new()), config(), &made, 12);
            let cpu = cpu.with_drafts(&made);
            let tokens = tokens(24);
            let (mut got, mut want) = (metal.start(), cpu.start());
            let part = if dtype == DType::F32 {
                1e-4
            } else {
                1.0 / 16.0
            };
            let steps = [
                (&tokens[..9], 9, None),
                (&tokens[9..20], 11, None),
                (&tokens[20..23], 2, Some(5)),
                (&[5][..], 1, Some(tokens[23])),
                (&tokens[23..], 1, Some(3)),
            ];
            for (at, (piece, kept, next)) in steps.into_iter().enumerate() {
                let name = format!("{dtype:?}, {format:?}, {profile:?}, step {at}");
                let got = metal.guess(&mut got, piece, kept, next).unwrap();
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
                        near(&name, got, want, part);
                    }
                }
            }
        }
    }
}

/// A check that the GPU decides keeps what the host would from the same picks: the same decision and guess, and the same next step,
/// to the byte.
#[test]
fn checks_decided_on_the_gpu_keep_what_the_host_would() {
    for (dtype, format) in KINDS {
        let made = Made::new(dtype, format);
        let gpu = Arc::new(Backend::new().unwrap());
        let metal = Engine::on_demand(gpu, made::drafting(dtype), &made, 12).with_drafts(&made);
        let tokens = tokens(24);
        let (mut device, mut host) = (metal.start(), metal.start());
        for sequence in [&mut device, &mut host] {
            metal.guess(sequence, &tokens[..9], 9, None).unwrap();
            metal.guess(sequence, &tokens[9..20], 11, None).unwrap();
            metal
                .guess(sequence, &tokens[20..21], 1, Some(tokens[21]))
                .unwrap();
        }
        let check = [tokens[21], tokens[22]];
        let (decision, guess) = metal.check_on_device(&mut device, &check).unwrap();
        let ran = metal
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
        let after = |sequence: &mut _| metal.guess(sequence, &[decision.next], 1, Some(3)).unwrap();
        let (got, want) = (after(&mut device), after(&mut host));
        assert_eq!((got.logits, got.guess), (want.logits, want.guess), "{name}");
    }
}

/// Below and above the index's `topk`, and the 16 rows that replays tell apart.
#[test]
fn how_a_prompt_is_cut_changes_nothing() {
    let tokens = tokens(40);
    for (dtype, format) in KINDS {
        let model = metal(dtype, format, Native);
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

/// A replay rounds a prompt of up to 16 rows as it rounds decoded ones, and a longer one's rows that choose otherwise.
#[test]
fn a_replays_short_prompts_equal_decoding() {
    let model = metal(DType::BF16, Format::FourBit, Replay);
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

#[test]
fn sequences_in_one_step_equal_their_solo_runs() {
    for (dtype, format) in KINDS {
        let model = metal(dtype, format, Native);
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
fn drafts_forks_and_checkpoints_change_nothing() {
    for (dtype, format) in KINDS {
        let model = metal(dtype, format, Native);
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
#[test]
fn a_conversation_that_outgrows_its_memory_goes_on_the_same() {
    for (dtype, format) in KINDS {
        let model = metal(dtype, format, Native);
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
fn what_freed_memory_holds_changes_nothing() {
    for (dtype, format) in KINDS {
        let made = Made::new(dtype, format);
        let tokens = tokens(48);
        let run = |backend: &Arc<Backend>| {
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
        let fresh = run(&Arc::new(Backend::new().unwrap()));
        let backend = Arc::new(Backend::new().unwrap());
        backend.keep_freed(1 << 28);
        for _ in 0..2 {
            assert!(run(&backend) == fresh, "{dtype:?}, {format:?}");
            assert!(backend.kept_bytes() > 0);
        }
    }
}

/// Experts that are all loaded, which the GPU finds; some, with which a layer starts early; and those that the host asks for.
#[test]
fn every_way_to_run_experts_gives_the_same() {
    for (dtype, format) in KINDS {
        experts(dtype, format, Native);
        experts(dtype, format, Replay);
    }
}

fn experts(dtype: DType, format: Format, profile: Profile) {
    let made = Made::new(dtype, format);
    let backend = Arc::new(Backend::new().unwrap());
    let config = || config(dtype).with_profile(profile);
    let tokens = tokens(24);
    let host = metal(dtype, format, profile);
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
    // Quantized and unquantized experts alike are found by the GPU.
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

/// A failed load, an unknown token, and a step that isn't submitted: what comes after is as if they hadn't been.
#[test]
fn steps_that_fail_change_nothing() {
    let (dtype, format) = (DType::BF16, Format::FourBit);
    let made = Made::new(dtype, format);
    let config = config(dtype).with_profile(Native);
    let backend = Arc::new(Backend::new().unwrap());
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
fn the_model_has_every_block() {
    let model = metal(DType::BF16, Format::FourBit, Native);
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
