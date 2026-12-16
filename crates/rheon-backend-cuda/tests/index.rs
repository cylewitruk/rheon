//! An index of weighted heads and its picks against the CPU's bytes: scores, the best of masked places, the places of picked blocks,
//! block maxima and masks of blocks.

use std::iter;

use rheon_core::{
    Backend, CacheRows, Completion as _, DType, Profile, Queue as _, ReadBack, TensorDesc,
    TensorView,
};
use rheon_layers::{
    attn::{
        BlockOrder, DotOrder, ExpandBlocks as _, HeadSum, IndexScores, MaskBlocks as _, PickBest,
        PickParams, PooledIndex, ScoreParams, ScoredRows, Span, UNPICKED,
    },
    base::{RowBlockMax as _, load},
};
use rheon_testing::{device::shaped as upload, values::hashed as values};

type Cpu = rheon_backend_cpu::Backend;
type Device = rheon_backend_cuda::Backend;

/// The backend under test.
fn device() -> Device {
    Device::new().unwrap()
}

/// The bytes of `out` after `record`, from a buffer of `0xA5` in every byte.
fn run<B: Backend + ReadBack>(
    backend: &B,
    out: &TensorDesc,
    record: impl FnOnce(&mut B::Batch, &mut B::Buffer) -> rheon_core::Result<()>,
) -> Vec<u8> {
    let filled = vec![0xA5; out.byte_len()];
    let mut buffer = backend
        .upload(&TensorView::new(out.clone(), &filled).unwrap())
        .unwrap();
    let queue = backend.new_queue().unwrap();
    let mut batch = queue.batch();
    record(&mut batch, &mut buffer).unwrap();
    queue.commit(batch).wait_host().unwrap();
    backend.read_back(&buffer).unwrap()
}

fn floats(bytes: &[u8]) -> Vec<f32> {
    let words = bytes.as_chunks::<4>().0.iter();
    words.map(|w| f32::from_le_bytes(*w)).collect()
}

fn words(bytes: &[u8]) -> Vec<u32> {
    let words = bytes.as_chunks::<4>().0.iter();
    words.map(|w| u32::from_le_bytes(*w)).collect()
}

/// Whether two scores are the same: their bytes, or both NaN.
fn alike(a: f32, b: f32) -> bool {
    a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
}

#[track_caller]
fn same_scores(name: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{name}");
    let wrong: Vec<_> = (got.iter().zip(want).enumerate())
        .filter(|(_, (g, w))| !alike(**g, **w))
        .collect();
    assert!(
        wrong.is_empty(),
        "{name}: {} of {} differ, first {:?}",
        wrong.len(),
        got.len(),
        wrong[0]
    );
}

/// A sequence: its rows, and its keys in segments of `cuts` keys, a buffer each; or, if `joined`, all in one buffer, one after another.
struct Sequence {
    rows: usize,
    cuts: Vec<usize>,
    joined: bool,
}

impl Sequence {
    fn new(rows: usize, cuts: &[usize], joined: bool) -> Self {
        Self {
            rows,
            cuts: cuts.to_vec(),
            joined,
        }
    }
}

/// Scores of `sequences`' rows by `backend`, with `queries` and `weights`, each from its buffer's second row, and each sequence's
/// `keys`, each row of its first `counts` keys.
fn scored<B: IndexScores + ReadBack>(
    backend: &B,
    params: &ScoreParams,
    (queries, weights): (&[f32], &[f32]),
    (sequences, keys): (&[Sequence], &[Vec<f32>]),
    counts: &[usize],
) -> Vec<f32> {
    let rows: usize = sequences.iter().map(|s| s.rows).sum();
    let (t, width, dim) = (params.dtype, params.heads * params.dim, params.dim);
    let before = |values: &[f32], width| [&vec![0.5; width][..], values].concat();
    let q = upload(backend, t, &[rows + 1, width], &before(queries, width));
    let w = upload(
        backend,
        t,
        &[rows + 1, params.heads],
        &before(weights, params.heads),
    );
    let [q, w] = [&q, &w].map(|buffer| CacheRows {
        buffer,
        start: 1,
        rows,
    });
    // A buffer a segment, or one a sequence; a segment of no keys still has a buffer, of one key it doesn't hold.
    let buffers: Vec<Vec<B::Buffer>> = (sequences.iter().zip(keys))
        .map(|(s, keys)| {
            let segments = if s.joined {
                vec![keys.len() / dim]
            } else {
                s.cuts.clone()
            };
            let mut at = 0;
            (segments.iter())
                .map(|&n| {
                    let part = &keys[at * dim..(at + n) * dim];
                    at += n;
                    let padded = [part, &vec![0.0; dim]].concat();
                    upload(backend, t, &[n.max(1), dim], &padded[..n.max(1) * dim])
                })
                .collect()
        })
        .collect();
    let scored: Vec<ScoredRows<'_, B>> = (sequences.iter().zip(&buffers))
        .map(|(s, buffers)| {
            let mut at = 0;
            let keys = (s.cuts.iter().enumerate())
                .map(|(i, &rows)| {
                    let (buffer, start) = if s.joined {
                        (&buffers[0], at)
                    } else {
                        (&buffers[i], 0)
                    };
                    at += rows;
                    CacheRows {
                        buffer,
                        start,
                        rows,
                    }
                })
                .collect();
            ScoredRows { rows: s.rows, keys }
        })
        .collect();
    let out = TensorDesc::new(DType::F32, [rows, params.places]);
    floats(&run(backend, &out, |batch, out| {
        backend.index_scores(batch, params, &q, &w, &scored, counts, out)
    }))
}

/// Scores of rows and keys with NaN, `-0` and `±∞` among them, in both profiles, alone and in a batch, keys in segments of their own
/// buffers and adjacent ones of one, a sequence of no keys, a segment of none, unequal sequences and counts, weights other than one,
/// a scale and one inside: the CPU's bytes, NaN as NaN.
#[test]
#[ignore = "needs a CUDA device"]
fn scores_are_the_cpus() {
    let (device, cpu) = (device(), Cpu::new());
    for (dtype, heads, dim) in [
        (DType::BF16, 32, 128),
        (DType::BF16, 8, 24),
        (DType::F32, 4, 12),
    ] {
        let sequences = [
            Sequence::new(3, &[10, 27], false),
            Sequence::new(1, &[], false),
            Sequence::new(9, &[70], false),
            Sequence::new(2, &[33, 0, 5], false),
            Sequence::new(4, &[12, 8, 20], true),
        ];
        let rows: usize = sequences.iter().map(|s| s.rows).sum();
        // All of their keys, and fewer.
        let counts: Vec<usize> = (0..rows).map(|r| [usize::MAX, 3 * r, 0][r % 3]).collect();
        let width = heads * dim;
        let mut queries = values(rows * width, 1);
        let mut weights = values(rows * heads, 2);
        let mut keys: Vec<Vec<f32>> = (sequences.iter().enumerate())
            .map(|(i, s)| values(s.cuts.iter().sum::<usize>() * dim, 3 + i as u64))
            .collect();
        queries[5] = f32::NAN;
        queries[width + 7] = f32::INFINITY;
        weights[3] = f32::NEG_INFINITY;
        weights[heads + 1] = f32::NAN;
        keys[0][dim * 4 + 1] = f32::NEG_INFINITY;
        keys[2][dim * 9] = f32::NAN;
        for profile in [Profile::Replay, Profile::Native] {
            let params = ScoreParams {
                dtype,
                heads,
                dim,
                scale: 1.0 / f32::from(u16::try_from(width).unwrap()).sqrt(),
                inner: Some(0.625),
                head_sum: HeadSum::InOrder,
                dots: DotOrder::default(),
                profile,
                places: 80,
            };
            let inputs = (&queries[..], &weights[..]);
            let want = scored(&cpu, &params, inputs, (&sequences, &keys), &counts);
            assert!(want.iter().any(|v| v.is_finite() && *v != 0.0));
            let name = format!("{dtype:?} {heads}x{dim} {profile:?}");
            same_scores(
                &name,
                &scored(&device, &params, inputs, (&sequences, &keys), &counts),
                &want,
            );
            // Each sequence alone.
            let mut at = 0;
            for (s, keys) in sequences.iter().zip(&keys) {
                let alone = [Sequence::new(s.rows, &s.cuts, s.joined)];
                let part = (
                    &queries[at * width..(at + s.rows) * width],
                    &weights[at * heads..(at + s.rows) * heads],
                );
                let alone = (&alone[..], std::slice::from_ref(keys));
                let got = scored(&device, &params, part, alone, &counts[at..at + s.rows]);
                same_scores(
                    &format!("{name} alone"),
                    &got,
                    &want[at * params.places..(at + s.rows) * params.places],
                );
                at += s.rows;
            }
        }
    }
}

/// Rows of fewer places than their sequence's keys, held in segments of their own buffers and adjacent ones of one, scoring some, none
/// and as many keys as they have places: the CPU's bytes, and nothing written past a row's places.
#[test]
#[ignore = "needs a CUDA device"]
fn rows_of_fewer_places_than_keys_are_the_cpus() {
    let (device, cpu) = (device(), Cpu::new());
    let (dtype, heads, dim, places) = (DType::BF16, 8, 24, 3);
    let sequences = [
        Sequence::new(3, &[2, 3, 4], false),
        Sequence::new(2, &[5, 1], true),
    ];
    let counts = [3, 0, 1, 0, 2];
    let keys: Vec<Vec<f32>> = (sequences.iter().enumerate())
        .map(|(i, s)| values(s.cuts.iter().sum::<usize>() * dim, 3 + i as u64))
        .collect();
    let inputs = (&values(5 * heads * dim, 1)[..], &values(5 * heads, 2)[..]);
    for profile in [Profile::Replay, Profile::Native] {
        let params = ScoreParams {
            dtype,
            heads,
            dim,
            scale: 0.125,
            inner: None,
            head_sum: HeadSum::InOrder,
            dots: DotOrder::default(),
            profile,
            places,
        };
        let held = (&sequences[..], &keys[..]);
        let want = scored(&cpu, &params, inputs, held, &counts);
        let got = scored(&device, &params, inputs, held, &counts);
        same_scores(&format!("{profile:?}"), &got, &want);
    }
}

/// Each row's picks by `backend`.
fn picked<B: PickBest + ReadBack>(
    backend: &B,
    params: PickParams,
    scores: &[f32],
    counts: &[u32],
    mask: Option<&[u8]>,
) -> Vec<u32> {
    let rows = counts.len();
    let scores = upload(backend, DType::F32, &[rows, params.places], scores);
    let counts = load::u32s(backend, counts).unwrap();
    let mask = mask.map(|mask| {
        let desc = TensorDesc::new(DType::U8, [rows, params.places]);
        backend
            .upload(&TensorView::new(desc, mask).unwrap())
            .unwrap()
    });
    let out = TensorDesc::new(DType::U32, [rows, params.keep]);
    words(&run(backend, &out, |batch, out| {
        backend.pick_best(batch, &params, &scores, &counts, mask.as_ref(), out)
    }))
}

/// Picks with and without a mask, by place and by score, as the CPU picks: masks of none, some and all, bytes other than 1, ties masked
/// out and ties across the block's tiles at the cut, counts under and over, none and fewer eligible than kept, NaN, -∞ and subnormals
/// beside zeros.
#[test]
#[ignore = "needs a CUDA device"]
fn masked_picks_are_the_cpus() {
    let (device, cpu) = (device(), Cpu::new());
    let pattern = [
        3.0,
        1.0,
        0.0,
        -1.0,
        2.0,
        f32::NAN,
        3.0,
        -0.0,
        f32::NEG_INFINITY,
        f32::from_bits(1),
        -f32::from_bits(1),
    ];
    for (places, keep) in [
        (300, 16),
        (512, 512),
        (768, 512),
        (1024, 512),
        (2500, 700),
        (5000, 64),
        (100, 128),
    ] {
        let counts = [
            0,
            1,
            keep - 1,
            keep,
            keep + 1,
            places / 2,
            places,
            places + 7,
        ];
        let counts: Vec<u32> = counts.iter().map(|&c| u32::try_from(c).unwrap()).collect();
        let rows = counts.len();
        let scores: Vec<f32> = (0..rows * places)
            .map(|i| pattern[(i * 7 + i / 13) % pattern.len()])
            .collect();
        let masks: [(&str, Vec<u8>); 4] = [
            ("none", vec![0; rows * places]),
            ("all", vec![1; rows * places]),
            (
                "some",
                (0..rows * places)
                    .map(|i| [0, 1, 0, 2, 255, 0, 0][(i * 5 + i / 11) % 7])
                    .collect(),
            ),
            (
                "sparse",
                (0..rows * places).map(|i| u8::from(i % 97 < 3)).collect(),
            ),
        ];
        let masks =
            iter::once(("unmasked", None)).chain(masks.iter().map(|(n, m)| (*n, Some(&m[..]))));
        for (name, mask) in masks {
            for order in [BlockOrder::ByPlace, BlockOrder::ByScore] {
                let params = PickParams {
                    places,
                    keep,
                    order,
                };
                let want = picked(&cpu, params, &scores, &counts, mask);
                assert!(want.iter().any(|&p| p != 0));
                let got = picked(&device, params, &scores, &counts, mask);
                assert_eq!(got, want, "{params:?} {name}");
            }
        }
    }
}

/// The best 512 of 1,048,576 places, most of them tied at the cut, some NaN and -∞: the CPU's picks.
#[test]
#[ignore = "needs a CUDA device"]
fn the_best_of_a_million_places_are_the_cpus() {
    let (device, cpu) = (device(), Cpu::new());
    let places = 1 << 20;
    let params = PickParams {
        places,
        keep: 512,
        order: BlockOrder::ByPlace,
    };
    #[expect(clippy::cast_precision_loss, reason = "small values")]
    let scores: Vec<f32> = (0..places)
        .map(|i| match i % 4099 {
            0 => 5.0 + (i / 4099 % 7) as f32,
            1 => f32::NAN,
            2 => f32::NEG_INFINITY,
            _ => 1.0,
        })
        .collect();
    let counts = [u32::try_from(places).unwrap()];
    let mask: Vec<u8> = (0..places).map(|i| u8::from(i % 5 != 3)).collect();
    for mask in [None, Some(&mask[..])] {
        let want = picked(&cpu, params, &scores, &counts, mask);
        assert!(!want.contains(&UNPICKED));
        let got = picked(&device, params, &scores, &counts, mask);
        assert_eq!(got, want, "mask {}", mask.is_some());
    }
}

/// Block maxima: a partial last block, both orders of `±0`, all `-0`, NaN of another payload, infinities and subnormals beside zeros:
/// the CPU's bytes.
#[test]
#[ignore = "needs a CUDA device"]
fn block_maxima_are_the_cpus() {
    let (device, cpu) = (device(), Cpu::new());
    let odd = f32::from_bits(0x7fa0_0001);
    let (width, block) = (37, 8);
    let mut x = values(3 * width, 9);
    x[..8].copy_from_slice(&[-0.0, 0.0, -0.0, -0.0, -1.0, -0.0, -2.0, -0.0]);
    x[8..16].copy_from_slice(&[0.0, -0.0, -3.0, -0.0, -1.0, 0.0, -2.0, -0.0]);
    x[16..24].copy_from_slice(&[-0.0; 8]);
    x[24..32].copy_from_slice(&[1.0, odd, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]);
    x[width..width + 8].copy_from_slice(&[f32::NEG_INFINITY; 8]);
    x[width + 8] = f32::INFINITY;
    x[2 * width + 36] = -f32::NAN;
    let tiny = f32::from_bits(1);
    x[2 * width..2 * width + 8].copy_from_slice(&[0.0, tiny, -0.0, 0.0, -1.0, 0.0, -0.0, 0.0]);
    x[2 * width + 8..2 * width + 16]
        .copy_from_slice(&[-0.0, -tiny, -0.0, -0.0, -1.0, -0.0, -0.0, -0.0]);
    let out = TensorDesc::new(DType::F32, [3, width.div_ceil(block)]);
    let got = {
        let xs = upload(&device, DType::F32, &[3, width], &x);
        run(&device, &out, |batch, out| {
            device.row_block_max(batch, width, block, &xs, out)
        })
    };
    let want = {
        let xs = upload(&cpu, DType::F32, &[3, width], &x);
        run(&cpu, &out, |batch, out| {
            cpu.row_block_max(batch, width, block, &xs, out)
        })
    };
    assert_eq!(words(&got), words(&want));
    let blocks = width.div_ceil(block);
    let bits = |at: std::ops::Range<usize>| -> Vec<u32> {
        floats(&want)[at].iter().map(|v| v.to_bits()).collect()
    };
    assert_eq!(bits(0..4), [0, 0, (-0.0_f32).to_bits(), f32::NAN.to_bits()]);
    assert_eq!(bits(2 * blocks..2 * blocks + 2), [1, (-0.0_f32).to_bits()]);
    assert_eq!(bits(3 * blocks - 1..3 * blocks), [f32::NAN.to_bits()]);
}

/// Masks of picked blocks: `UNPICKED` before a valid pick, a pick twice, picks past the places, a partial last block: the CPU's bytes.
#[test]
#[ignore = "needs a CUDA device"]
fn masks_of_blocks_are_the_cpus() {
    let (device, cpu) = (device(), Cpu::new());
    for (places, block) in [(100_usize, 8_usize), (64, 8), (13, 4), (1000, 1)] {
        let keep = 6;
        let blocks = u32::try_from(places.div_ceil(block)).unwrap();
        let picks: Vec<u32> = [
            [0, UNPICKED, 2, 2, blocks - 1, blocks],
            [UNPICKED; 6],
            [blocks + 5, 1, 0, UNPICKED, 3, 1],
        ]
        .concat();
        let params = PickParams {
            places,
            keep,
            order: BlockOrder::ByPlace,
        };
        let out = TensorDesc::new(DType::U8, [3, places]);
        let got = {
            let p = load::u32s(&device, &picks).unwrap();
            run(&device, &out, |batch, out| {
                device.mask_blocks(batch, &params, block, &p, out)
            })
        };
        let want = {
            let p = load::u32s(&cpu, &picks).unwrap();
            run(&cpu, &out, |batch, out| {
                cpu.mask_blocks(batch, &params, block, &p, out)
            })
        };
        assert!(want.contains(&1) && want.contains(&0));
        assert_eq!(got, want, "{places} places, blocks of {block}");
    }
}

/// The places of picked blocks, of rows that rank among rows that don't, by place and by score: ids up to the first unpicked or unseen,
/// the first blocks of rows that don't rank, tails with and without, no unfinished block, and no ids at all: the CPU's bytes.
#[test]
#[ignore = "needs a CUDA device"]
fn blocks_expand_to_the_cpus_places() {
    let (device, cpu) = (device(), Cpu::new());
    let spans = [
        Span { start: 6, rows: 1 },
        Span { start: 9, rows: 1 },
        Span { start: 13, rows: 2 },
        Span { start: 23, rows: 1 },
    ];
    let cases = [
        (BlockOrder::ByPlace, vec![0, 2, UNPICKED, UNPICKED, 1, 6]),
        (BlockOrder::ByScore, vec![1, 0, 2, 0, UNPICKED, 1, 5, 2]),
    ];
    for tail in [true, false] {
        let index = PooledIndex {
            heads: 1,
            dim: 1,
            topk: 8,
            block: 4,
            tail,
        };
        let out = TensorDesc::new(DType::U32, [5, index.picks()]);
        for (order, ids) in &cases {
            let got = {
                let ids = load::u32s(&device, ids).unwrap();
                run(&device, &out, |batch, out| {
                    device.expand_blocks(batch, &index, *order, &spans, Some(&ids), out)
                })
            };
            let want = {
                let ids = load::u32s(&cpu, ids).unwrap();
                run(&cpu, &out, |batch, out| {
                    cpu.expand_blocks(batch, &index, *order, &spans, Some(&ids), out)
                })
            };
            assert_eq!(words(&got), words(&want), "{order:?}, tail {tail}");
        }
    }

    // Rows that don't rank, without ids.
    let index = PooledIndex {
        heads: 1,
        dim: 1,
        topk: 8,
        block: 4,
        tail: true,
    };
    let spans = [Span { start: 0, rows: 8 }];
    let out = TensorDesc::new(DType::U32, [8, index.picks()]);
    let got = run(&device, &out, |batch, out| {
        device.expand_blocks(batch, &index, BlockOrder::ByScore, &spans, None, out)
    });
    let want = run(&cpu, &out, |batch, out| {
        cpu.expand_blocks(batch, &index, BlockOrder::ByScore, &spans, None, out)
    });
    assert_eq!(words(&got), words(&want));
}
