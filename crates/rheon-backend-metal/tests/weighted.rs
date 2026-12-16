//! An index of weighted heads and its picks against the CPU's: scores, the best of masked places, block maxima and masks of blocks.

#![cfg(target_os = "macos")]

use std::iter;

use rheon_backend_cpu::Backend as Cpu;
use rheon_backend_metal::{Backend, PickForm, pick_best_in, tiles};
use rheon_core::{
    Backend as BackendTrait, CacheRows, Completion as _, DType, Profile, Queue as _, TensorDesc,
    TensorView,
};
use rheon_layers::{
    attn::{
        BlockOrder, DotOrder, HeadSum, IndexScores, MaskBlocks as _, PickBest as _, PickParams,
        ScoreParams, ScoredRows, UNPICKED,
    },
    base::{RowBlockMax as _, load},
};
use rheon_testing::{device::shaped as upload, values::hashed as values};

trait Readable {
    fn bytes(&self) -> Vec<u8>;
}

impl Readable for rheon_backend_metal::Buffer {
    fn bytes(&self) -> Vec<u8> {
        self.to_bytes()
    }
}

impl Readable for rheon_backend_cpu::Buffer {
    fn bytes(&self) -> Vec<u8> {
        self.to_bytes()
    }
}

/// The bytes of `out` after `record`, from a buffer of `0xA5` in every byte.
fn run<B: BackendTrait>(
    backend: &B,
    out: &TensorDesc,
    record: impl FnOnce(&mut B::Batch, &mut B::Buffer) -> rheon_core::Result<()>,
) -> Vec<u8>
where
    B::Buffer: Readable,
{
    let filled = vec![0xA5; out.byte_len()];
    let mut buffer = backend
        .upload(&TensorView::new(out.clone(), &filled).unwrap())
        .unwrap();
    let queue = backend.new_queue().unwrap();
    let mut batch = queue.batch();
    record(&mut batch, &mut buffer).unwrap();
    queue.commit(batch).wait_host().unwrap();
    buffer.bytes()
}

fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|w| f32::from_le_bytes(*w))
        .collect()
}

fn words(bytes: &[u8]) -> Vec<u32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|w| u32::from_le_bytes(*w))
        .collect()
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

/// A sequence: its rows, and its keys in segments of `cuts` keys, a buffer each.
struct Sequence {
    rows: usize,
    cuts: Vec<usize>,
}

/// [`IndexScores`] on `backend` of `sequences`' rows, with `queries`, `weights` (each from its buffer's second row) and each sequence's
/// `keys`, each row of its first `counts` keys, or of all if none are given.
fn counted_scores<B: IndexScores>(
    backend: &B,
    params: &ScoreParams,
    (queries, weights): (&[f32], &[f32]),
    (sequences, keys): (&[Sequence], &[Vec<f32>]),
    counts: Option<&[usize]>,
) -> Vec<f32>
where
    B::Buffer: Readable,
{
    let rows: usize = sequences.iter().map(|s| s.rows).sum();
    let (t, width) = (params.dtype, params.heads * params.dim);
    // A row of other values before each.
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
    let segments: Vec<Vec<B::Buffer>> = (sequences.iter().zip(keys))
        .map(|(s, keys)| {
            let mut at = 0;
            (s.cuts.iter())
                .map(|&n| {
                    let part = &keys[at * params.dim..(at + n) * params.dim];
                    at += n;
                    // A segment of no keys still has a buffer, of one key it doesn't hold.
                    let padded = [part, &vec![0.0; params.dim]].concat();
                    upload(
                        backend,
                        t,
                        &[n.max(1), params.dim],
                        &padded[..n.max(1) * params.dim],
                    )
                })
                .collect()
        })
        .collect();
    let scored: Vec<ScoredRows<'_, B>> = (sequences.iter().zip(&segments))
        .map(|(s, segments)| ScoredRows {
            rows: s.rows,
            keys: (s.cuts.iter().zip(segments))
                .map(|(&rows, buffer)| CacheRows {
                    buffer,
                    start: 0,
                    rows,
                })
                .collect(),
        })
        .collect();
    let all = vec![usize::MAX; rows];
    let counts = counts.unwrap_or(&all);
    let out = TensorDesc::new(DType::F32, [rows, params.places]);
    floats(&run(backend, &out, |batch, out| {
        backend.index_scores(batch, params, &q, &w, &scored, counts, out)
    }))
}

fn cpu_scores(
    params: &ScoreParams,
    inputs: (&[f32], &[f32]),
    sequences: &[Sequence],
    keys: &[Vec<f32>],
) -> Vec<f32> {
    counted_scores(&Cpu::new(), params, inputs, (sequences, keys), None)
}

fn metal_scores(
    params: &ScoreParams,
    inputs: (&[f32], &[f32]),
    sequences: &[Sequence],
    keys: &[Vec<f32>],
) -> Vec<f32> {
    counted_scores(
        &Backend::new().unwrap(),
        params,
        inputs,
        (sequences, keys),
        None,
    )
}

/// Scores of rows and keys in range, with NaN, `-0` and `±∞` among them, in both profiles, alone and in a batch, keys
/// in segments, a sequence of no keys, partial tiles and unequal counts: the CPU's bytes, NaN as NaN.
#[test]
fn scores_are_the_cpus() {
    for (dtype, heads, dim) in [
        (DType::BF16, 32, 128),
        (DType::BF16, 8, 24),
        (DType::F32, 4, 12),
    ] {
        let sequences = [
            Sequence {
                rows: 3,
                cuts: vec![10, 27],
            },
            Sequence {
                rows: 1,
                cuts: vec![],
            },
            Sequence {
                rows: 9,
                cuts: vec![70],
            },
            Sequence {
                rows: 2,
                cuts: vec![33, 0, 5],
            },
        ];
        let rows: usize = sequences.iter().map(|s| s.rows).sum();
        let width = heads * dim;
        let mut queries = values(rows * width, 1);
        let mut weights = values(rows * heads, 2);
        let mut keys: Vec<Vec<f32>> = (sequences.iter().enumerate())
            .map(|(i, s)| values(s.cuts.iter().sum::<usize>() * dim, 3 + i as u64))
            .collect();
        queries[5] = f32::NAN;
        queries[width + 7] = f32::INFINITY;
        weights[3] = f32::NEG_INFINITY;
        keys[0][dim * 4 + 1] = f32::NEG_INFINITY;
        keys[2][dim * 9] = f32::NAN;
        for profile in [Profile::Replay, Profile::Native] {
            let params = ScoreParams {
                dtype,
                heads,
                dim,
                scale: 1.0 / f32::from(u16::try_from(heads * dim).unwrap()).sqrt(),
                inner: None,
                head_sum: HeadSum::default(),
                dots: DotOrder::default(),
                profile,
                places: 80,
            };
            let inputs = (&queries[..], &weights[..]);
            let want = cpu_scores(&params, inputs, &sequences, &keys);
            let name = format!("{dtype:?} {heads}x{dim} {profile:?}");
            same_scores(
                &name,
                &metal_scores(&params, inputs, &sequences, &keys),
                &want,
            );
            // Each sequence alone.
            let mut at = 0;
            for (s, keys) in sequences.iter().zip(&keys) {
                let alone = [Sequence {
                    rows: s.rows,
                    cuts: s.cuts.clone(),
                }];
                let part = (
                    &queries[at * width..(at + s.rows) * width],
                    &weights[at * heads..(at + s.rows) * heads],
                );
                let got = metal_scores(&params, part, &alone, std::slice::from_ref(keys));
                let name = format!("{dtype:?} {heads}x{dim} {profile:?} alone");
                same_scores(
                    &name,
                    &got,
                    &want[at * params.places..(at + s.rows) * params.places],
                );
                at += s.rows;
            }
        }
    }
}

/// Heads about 8 and 32, added in lanes or in order, with a scale inside, rows of all, fewer and no keys, products in order and in
/// blocks (tiled where they can be): the CPU's bytes, NaN as NaN.
#[test]
fn heads_in_lanes_and_counted_rows_are_the_cpus() {
    let metal = Backend::new().unwrap();
    for (dtype, heads, dim) in [
        (DType::BF16, 8, 16),
        (DType::BF16, 9, 16),
        (DType::BF16, 31, 16),
        (DType::BF16, 32, 16),
        (DType::BF16, 33, 16),
        (DType::F32, 32, 12),
    ] {
        let sequences = [
            Sequence {
                rows: 4,
                cuts: vec![30, 11],
            },
            Sequence {
                rows: 3,
                cuts: vec![70],
            },
        ];
        let keys: Vec<Vec<f32>> = (sequences.iter().enumerate())
            .map(|(i, s)| values(s.cuts.iter().sum::<usize>() * dim, 3 + i as u64))
            .collect();
        let rows = 7;
        let inputs = (
            &values(rows * heads * dim, 1)[..],
            &values(rows * heads, 2)[..],
        );
        let counts = [usize::MAX, 35, 0, 7, 70, 64, 1];
        for (profile, dots, head_sum, inner) in [
            (
                Profile::Replay,
                DotOrder::Sequential,
                HeadSum::Interleaved,
                None,
            ),
            (
                Profile::Replay,
                DotOrder::Blocked,
                HeadSum::Interleaved,
                Some(0.375),
            ),
            (
                Profile::Native,
                DotOrder::Sequential,
                HeadSum::Interleaved,
                Some(0.375),
            ),
            (
                Profile::Native,
                DotOrder::Blocked,
                HeadSum::InOrder,
                Some(0.375),
            ),
        ] {
            let params = ScoreParams {
                dtype,
                heads,
                dim,
                scale: 0.125,
                inner,
                head_sum,
                dots,
                profile,
                places: 72,
            };
            let scored = (&sequences[..], &keys[..]);
            let want = counted_scores(&Cpu::new(), &params, inputs, scored, Some(&counts));
            let got = counted_scores(&metal, &params, inputs, scored, Some(&counts));
            same_scores(&format!("{params:?}"), &got, &want);
        }
    }
}

/// Rows of one call, of none, 5, 128 and 129 of 135 keys held in two segments, each keep the product of their own count of keys, which is
/// split for 128 and not for 129: each row's scores are those it has alone with as many keys, -∞ past them. Rows of a sequence of no
/// keys score -∞ everywhere.
#[test]
fn products_keep_each_rows_count() {
    let metal = Backend::new().unwrap();
    // More keys than any row scores, so that the join stops inside the second segment.
    let (heads, dim, held) = (32, 128, 135);
    let index = rheon_layers::attn::PooledIndex {
        heads,
        dim,
        topk: 16,
        block: 16,
        tail: true,
    };
    let params = index.score_params(DType::BF16, Profile::Replay, held);
    let counts = [0, 5, 128, 129];
    let rows = counts.len();
    let inputs = (
        &values(rows * heads * dim, 1)[..],
        &values(rows * heads, 2)[..],
    );
    let keys = [values(held * dim, 3)];
    let all = [Sequence {
        rows,
        cuts: vec![100, held - 100],
    }];
    let got = counted_scores(&metal, &params, inputs, (&all, &keys), Some(&counts));

    for (row, &count) in counts.iter().enumerate() {
        let scored = &got[row * held..(row + 1) * held];
        assert!(
            scored[count..].iter().all(|&v| v == f32::NEG_INFINITY),
            "row {row}"
        );
        if count == 0 {
            continue;
        }
        let alone = [Sequence {
            rows: 1,
            cuts: vec![count],
        }];
        let keys = [keys[0][..count * dim].to_vec()];
        let row_inputs = (
            &inputs.0[row * heads * dim..][..heads * dim],
            &inputs.1[row * heads..][..heads],
        );
        let params = ScoreParams {
            places: count,
            ..params
        };
        let want = counted_scores(&metal, &params, row_inputs, (&alone, &keys), None);
        same_scores(&format!("row {row}"), &scored[..count], &want);
    }

    // No keys.
    let none = [Sequence {
        rows: 2,
        cuts: vec![],
    }];
    let params = ScoreParams {
        places: 3,
        ..params
    };
    let two = (&inputs.0[..2 * heads * dim], &inputs.1[..2 * heads]);
    let got = counted_scores(&metal, &params, two, (&none, &[Vec::new()]), None);
    assert_eq!(got, [f32::NEG_INFINITY; 6]);
}

/// One head's scores of one key, `q` and `k` 8 wide (zeros past those given), weight `w`, scale 1, `Native`, in `dtype`.
fn one_score(dtype: DType, q: &[f32], k: &[f32], w: f32) -> [f32; 2] {
    let (heads, dim) = (8, 8);
    let mut queries = vec![0.0; heads * dim];
    queries[..q.len()].copy_from_slice(q);
    let mut key = vec![0.0; dim];
    key[..k.len()].copy_from_slice(k);
    let mut weights = vec![0.0; heads];
    weights[0] = w;
    let params = ScoreParams {
        dtype,
        heads,
        dim,
        scale: 1.0,
        inner: None,
        head_sum: HeadSum::default(),
        dots: DotOrder::default(),
        profile: Profile::Native,
        places: 1,
    };
    let sequences = [Sequence {
        rows: 1,
        cuts: vec![1],
    }];
    let inputs = (&queries[..], &weights[..]);
    let keys = [key];
    [
        metal_scores(&params, inputs, &sequences, &keys)[0],
        cpu_scores(&params, inputs, &sequences, &keys)[0],
    ]
}

/// A product past `f32`'s range rounds to ∞ on the CPU, and not in the tiles' fused adds; the lanes add as the CPU does. A subnormal term
/// is the CPU's or flushed to zero.
#[test]
fn sums_past_the_range_are_where_scores_differ() {
    let big = 2.0_f32.powi(127);
    let [got, want] = one_score(DType::BF16, &[-big, big], &[1.0, 2.0], 1.0);
    assert_eq!(want, f32::INFINITY);
    let tiled = tiles(&Backend::new().unwrap()).unwrap();
    assert_eq!(got, if tiled { big } else { f32::INFINITY });
    let [got, want] = one_score(DType::F32, &[-big, big], &[1.0, 2.0], 1.0);
    assert_eq!([got, want], [f32::INFINITY; 2], "lanes");
    let small = 2.0_f32.powi(-62);
    let [got, want] = one_score(DType::BF16, &[small], &[small], 2.0_f32.powi(-8));
    // 2^-132, subnormal: `powi` would overflow on its way there.
    assert_eq!(want, f32::from_bits(1 << 17));
    assert!([want.to_bits(), 0].contains(&got.to_bits()), "{got:e}");
}

/// Each row's picks by `backend`'s `record`.
fn picked<B: BackendTrait>(
    backend: &B,
    params: PickParams,
    scores: &[f32],
    counts: &[u32],
    mask: Option<&[u8]>,
    record: impl FnOnce(
        &mut B::Batch,
        [&B::Buffer; 2],
        Option<&B::Buffer>,
        &mut B::Buffer,
    ) -> rheon_core::Result<()>,
) -> Vec<u32>
where
    B::Buffer: Readable,
{
    let rows = counts.len();
    let scores = upload(backend, DType::F32, &[rows, params.places], scores);
    let counts = load::u32s(backend, counts).unwrap();
    let mask = mask.map(|mask| {
        backend
            .upload(
                &TensorView::new(TensorDesc::new(DType::U8, [rows, params.places]), mask).unwrap(),
            )
            .unwrap()
    });
    let out = TensorDesc::new(DType::U32, [rows, params.keep]);
    words(&run(backend, &out, |batch, out| {
        record(batch, [&scores, &counts], mask.as_ref(), out)
    }))
}

/// Picks with and without a mask, by place (by counting and by a threshold at the same places) and by score (ranked and merged), as the
/// CPU picks: masks of none, some and all, bytes other than 1, ties masked out, counts under and over, none and fewer eligible than
/// kept, NaN and -∞; rows of one ranked chunk and of several, merged once and more, keeping fewer than a chunk, more, and more than
/// they have.
#[test]
fn masked_picks_are_the_cpus() {
    let (metal, cpu) = (Backend::new().unwrap(), Cpu::new());
    // Subnormals of both signs beside zeros, too.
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
        (769, 512),
        (1024, 512),
        (5000, 64),
        (100, 128),
        (2500, 1500),
        (1500, 2048),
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
                let want = picked(
                    &cpu,
                    params,
                    &scores,
                    &counts,
                    mask,
                    |batch, [s, c], m, out| cpu.pick_best(batch, &params, s, c, m, out),
                );
                for form in [None, Some(PickForm::Counting), Some(PickForm::Threshold)] {
                    // By score, every form ranks.
                    let counted = form == Some(PickForm::Counting) && places > 1024;
                    if counted || (order == BlockOrder::ByScore && form.is_some()) {
                        continue;
                    }
                    let got = picked(
                        &metal,
                        params,
                        &scores,
                        &counts,
                        mask,
                        |batch, [s, c], m, out| {
                            pick_best_in(&metal, batch, form, &params, [s, c], m, out)
                        },
                    );
                    assert_eq!(got, want, "{params:?} {name} {form:?}");
                }
            }
        }
    }
}

/// Block maxima: a partial last block, both orders of `±0`, all `-0`, NaN of another payload, and infinities, the CPU's bytes.
#[test]
fn block_maxima_are_the_cpus() {
    let (metal, cpu) = (Backend::new().unwrap(), Cpu::new());
    let odd = f32::from_bits(0x7fa0_0001);
    let (width, block) = (37, 8);
    let mut x = values(3 * width, 9);
    x[..8].copy_from_slice(&[-0.0, 0.0, -0.0, -0.0, -1.0, -0.0, -2.0, -0.0]);
    x[8..16].copy_from_slice(&[0.0, -0.0, -3.0, -0.0, -1.0, 0.0, -2.0, -0.0]);
    x[16..24].copy_from_slice(&[-0.0; 8]);
    x[24..32].copy_from_slice(&[1.0, odd, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]);
    x[width..width + 8].copy_from_slice(&[f32::NEG_INFINITY; 8]);
    x[width + 8] = f32::INFINITY;
    x[2 * width + 36] = f32::NAN;
    // Subnormals of both signs beside zeros.
    x[2 * width..2 * width + 8].copy_from_slice(&[
        0.0,
        f32::from_bits(1),
        -0.0,
        0.0,
        -1.0,
        0.0,
        -0.0,
        0.0,
    ]);
    x[2 * width + 8..2 * width + 16].copy_from_slice(&[
        -0.0,
        -f32::from_bits(1),
        -0.0,
        -0.0,
        -1.0,
        -0.0,
        -0.0,
        -0.0,
    ]);
    let out = TensorDesc::new(DType::F32, [3, width.div_ceil(block)]);
    let got = {
        let xs = upload(&metal, DType::F32, &[3, width], &x);
        run(&metal, &out, |batch, out| {
            metal.row_block_max(batch, width, block, &xs, out)
        })
    };
    let want = {
        let xs = upload(&cpu, DType::F32, &[3, width], &x);
        run(&cpu, &out, |batch, out| {
            cpu.row_block_max(batch, width, block, &xs, out)
        })
    };
    assert_eq!(words(&got), words(&want));
    assert_eq!(
        floats(&want)[..3]
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        [0, 0, (-0.0_f32).to_bits()]
    );
    let blocks = width.div_ceil(block);
    let subnormals: Vec<u32> = floats(&want)[2 * blocks..2 * blocks + 2]
        .iter()
        .map(|v| v.to_bits())
        .collect();
    assert_eq!(subnormals, [1, (-0.0_f32).to_bits()]);
}

/// Masks of picked blocks: `UNPICKED` before a valid pick, a pick twice, picks past the places, a partial last block, the CPU's bytes.
#[test]
fn masks_of_blocks_are_the_cpus() {
    let (metal, cpu) = (Backend::new().unwrap(), Cpu::new());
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
            let p = load::u32s(&metal, &picks).unwrap();
            run(&metal, &out, |batch, out| {
                metal.mask_blocks(batch, &params, block, &p, out)
            })
        };
        let want = {
            let p = load::u32s(&cpu, &picks).unwrap();
            run(&cpu, &out, |batch, out| {
                cpu.mask_blocks(batch, &params, block, &p, out)
            })
        };
        assert_eq!(got, want, "{places} places, blocks of {block}");
    }
}
