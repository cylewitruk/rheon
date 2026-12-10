//! Which entries each row of the made-up DeepSeek-V4.1 reads (`fixtures/generate.py`): each index's scores and picks, and the
//! candidate blocks, from each layer's own inputs and the source's index keys; against the authors' code, run as they run it, and
//! within rheon whatever the cuts and the sequences beside.

mod common;

use std::{assert_matches, iter};

use common::{
    HIDDEN, KEY, RATIOS, T, authors_cuts, bf16_buffer, fixture, format, frequencies, inputs, ints,
};
use rheon_arch_deepseek4::{
    CandidateParams, IndexParams, IndexWeights, Picked, candidates, fp4_keys, picks,
};
use rheon_backend_cpu::{Backend, Buffer};
use rheon_core::{
    Backend as _, CacheRows, Completion as _, Error, Profile, Queue as _, TensorDesc,
    TensorSource as _, WeightArithmetic,
};
use rheon_layers_attn::{
    Channels, IndexScores as _, Pairs, Rotate as _, RotateParams, ScoreParams, ScoredRows, Span,
    UNPICKED,
};
use rheon_layers_base::{Loader, NormParams, Product, RmsNormOnce as _, RoundBlocks as _};
use rheon_quant_fp::BlockFloat;
use rheon_states::Place;

/// Heads of an index query.
const HEADS: usize = 8;
/// Width of the low-rank query.
const Q_LORA: usize = 64;
/// Entries a row picks.
const TOPK: usize = 3;
/// The candidate blocks: of two entries, two kept.
const CANDIDATES: CandidateParams = CandidateParams { block: 2, keep: 2 };
/// The candidate source.
const CANDIDATE_SOURCE: usize = 6;

/// The layers with an index, and the source of the keys each reads.
const INDICES: [(usize, usize); 4] = [(2, 2), (4, 4), (6, 6), (8, 6)];

/// What makes a layer's low-rank query, and its index's queries and weights.
struct Weights {
    wq_a: Product<rheon_backend_cpu::Matrix, Backend>,
    q_norm: Buffer,
    index: IndexWeights<rheon_backend_cpu::Matrix, Backend>,
}

fn weights(layer: usize) -> Weights {
    let (b, f) = (Backend::new(), fixture("model.safetensors"));
    let loader = Loader {
        backend: &b,
        format: &format(),
        source: &f,
    };
    let name = |part: &str| format!("layers.{layer}.attn.{part}");
    Weights {
        wq_a: loader
            .product(&name("wq_a"), [Q_LORA, HIDDEN], false)
            .unwrap(),
        q_norm: loader.tensor(&name("q_norm.weight"), &[Q_LORA]).unwrap(),
        index: IndexWeights {
            wq_b: loader
                .product(&name("indexer.wq_b"), [HEADS * KEY, Q_LORA], false)
                .unwrap(),
            weights_proj: loader
                .matrix(&name("indexer.weights_proj"), HEADS, HIDDEN)
                .unwrap(),
        },
    }
}

fn params(layer: usize, profile: Profile) -> IndexParams {
    IndexParams {
        dtype: T,
        heads: HEADS,
        dim: KEY,
        rope: common::ROPE,
        ratio: RATIOS[layer],
        topk: TOPK,
        profile,
    }
}

/// What an index gives of a sequence's step: each row's scores and picks, as places or -1, and, at the candidate source, its
/// candidates; each of the entries it sees.
#[derive(Clone, Debug, PartialEq)]
struct Step {
    scores: Vec<Vec<u32>>,
    /// Of each score, `Σ_h abs(w_h · relu(q_h · k))`, which its error is in proportion to.
    magnitudes: Vec<Vec<f32>>,
    picks: Vec<Vec<i64>>,
    candidates: Option<Vec<Vec<u8>>>,
}

/// A sequence of a step: its rows at `at` of inputs `x` (all its rows), and its index keys `keys` (`[entries, KEY]`), of which the
/// step reads the first `entries`; each row allowed the entries of `allowed`, if given.
struct Sequence<'a> {
    at: Place,
    x: &'a [f32],
    keys: &'a [f32],
    entries: usize,
    allowed: Option<&'a [Vec<u8>]>,
}

impl<'a> Sequence<'a> {
    /// The step at `at` of a sequence of inputs `x` and keys `keys`, reading the keys its rows see.
    fn of(
        layer: usize,
        at: Place,
        (x, keys): (&'a [f32], &'a [f32]),
        allowed: Option<&'a [Vec<u8>]>,
    ) -> Self {
        let entries = (at.start + at.rows) / RATIOS[layer];
        Self {
            at,
            x,
            keys,
            entries,
            allowed,
        }
    }
}

/// The low-rank queries of rows `x` of `layer`, `qr = RMSNorm(wq_a · x)`.
fn low_rank(
    b: Backend,
    batch: &mut <Backend as rheon_core::Backend>::Batch,
    w: &Weights,
    x: &Buffer,
    rows: usize,
) -> Buffer {
    let low = TensorDesc::new(T, [rows, Q_LORA]);
    let (mut projected, mut qr) = (b.alloc_unset(&low).unwrap(), b.alloc_unset(&low).unwrap());
    w.wq_a
        .encode::<BlockFloat>(&b, batch, T, WeightArithmetic::Stored, x, &mut projected)
        .unwrap();
    let norm = NormParams {
        dtype: T,
        width: Q_LORA,
        eps: 1e-20,
    };
    b.rms_norm_once(batch, &norm, Some(&w.q_norm), &projected, &mut qr)
        .unwrap();
    qr
}

/// The rows of the step's `sequences`, one after another, and how many.
fn rows_of(sequences: &[Sequence<'_>]) -> (Buffer, usize) {
    let rows: Vec<f32> = (sequences.iter())
        .flat_map(|s| {
            s.x[s.at.start * HIDDEN..(s.at.start + s.at.rows) * HIDDEN]
                .iter()
                .copied()
        })
        .collect();
    (bf16_buffer(&rows), rows.len() / HIDDEN)
}

/// Each row's candidates of `sequences`, `width` wide, none past those it sees, if each sequence has them.
fn allowed(sequences: &[Sequence<'_>], width: usize) -> Option<Buffer> {
    sequences.iter().all(|s| s.allowed.is_some()).then(|| {
        let rows = sequences
            .iter()
            .flat_map(|s| &s.allowed.unwrap()[..s.at.rows]);
        Buffer::from_bytes(
            rows.flat_map(|row| row.iter().copied().chain(iter::repeat(0)).take(width))
                .collect(),
        )
    })
}

/// A step of the index of `layer`, of `sequences` side by side, as `profile` scores them. At the candidate source, its candidates
/// too.
fn step(
    layer: usize,
    profile: Profile,
    sequences: &[Sequence<'_>],
) -> rheon_core::Result<Vec<Step>> {
    let b = Backend::new();
    let w = weights(layer);
    let p = params(layer, profile);
    let (x, count) = rows_of(sequences);
    let keys: Vec<Buffer> = sequences.iter().map(|s| bf16_buffer(s.keys)).collect();
    let held = (sequences.iter().zip(&keys))
        .map(|(s, keys)| {
            vec![CacheRows {
                buffer: keys,
                start: 0,
                rows: s.entries,
            }]
        })
        .collect();
    let places: Vec<Place> = sequences.iter().map(|s| s.at).collect();
    let width = (places.iter().map(|at| (at.start + at.rows) / p.ratio))
        .max()
        .unwrap_or(0)
        .max(1);
    let allowed = allowed(sequences, width);
    let queue = b.new_queue()?;
    let mut batch = queue.batch();
    let qr = low_rank(b, &mut batch, &w, &x, count);
    let frequencies = frequencies(p.ratio);
    let inputs = (&x, &qr);
    let picked = picks::<Backend, BlockFloat>(
        &b,
        &mut batch,
        &p,
        (&w.index, &frequencies),
        inputs,
        held,
        &places,
        allowed.as_ref(),
    )?;
    let magnitudes = magnitudes(
        b,
        &mut batch,
        (&p, &w, &frequencies),
        (&x, &qr),
        (&keys, sequences),
        (&places, width),
    )?;
    let mask = (layer == CANDIDATE_SOURCE)
        .then(|| {
            candidates::<Backend, BlockFloat>(
                &b,
                &mut batch,
                (&CANDIDATES, p.ratio),
                &picked,
                &places,
            )
        })
        .transpose()?;
    queue.commit(batch).wait_host()?;
    let (scores, words) = (picked.scores.to_f32s(), picked.picks.to_bytes());
    let magnitudes = magnitudes.to_f32s();
    let mask = mask.map(|mask| mask.to_bytes());
    let mut first = 0;
    Ok((places.iter())
        .map(|at| {
            let rows = first..first + at.rows;
            first += at.rows;
            // Of each row, at its place, the entries it sees.
            let seen = |row: usize| (at.start + row - rows.start + 1) / p.ratio;
            let picks = (rows.clone())
                .map(|row| {
                    (words[row * TOPK * 4..][..TOPK * 4]
                        .as_chunks::<4>()
                        .0
                        .iter())
                    .map(|&w| u32::from_le_bytes(w))
                    .map(|p| if p == UNPICKED { -1 } else { i64::from(p) })
                    .collect()
                })
                .collect();
            Step {
                scores: (rows.clone())
                    .map(|row| {
                        scores[row * width..][..seen(row)]
                            .iter()
                            .map(|s| s.to_bits())
                            .collect()
                    })
                    .collect(),
                magnitudes: (rows.clone())
                    .map(|row| magnitudes[row * width..][..seen(row)].to_vec())
                    .collect(),
                picks,
                candidates: mask.as_ref().map(|mask| {
                    rows.clone()
                        .map(|row| mask[row * width..][..seen(row)].to_vec())
                        .collect()
                }),
            }
        })
        .collect())
}

/// Of each score of a step, `Σ_h abs(w_h · relu(q_h · k))`: the index's queries and weights made as [`picks`] makes them, scored by
/// [`IndexScores`] with the weights' magnitudes, in `f32`.
fn magnitudes(
    b: Backend,
    batch: &mut <Backend as rheon_core::Backend>::Batch,
    (p, w, frequencies): (&IndexParams, &Weights, &Buffer),
    (x, qr): (&Buffer, &Buffer),
    (keys, sequences): (&[Buffer], &[Sequence<'_>]),
    (places, width): (&[Place], usize),
) -> rheon_core::Result<Buffer> {
    let rows: usize = places.iter().map(|at| at.rows).sum();
    let heads = TensorDesc::new(T, [rows, HEADS * KEY]);
    let (mut projected, mut turned, mut queries) = (
        b.alloc_unset(&heads)?,
        b.alloc_unset(&heads)?,
        b.alloc_unset(&heads)?,
    );
    w.index.wq_b.encode::<BlockFloat>(
        &b,
        batch,
        T,
        WeightArithmetic::Stored,
        qr,
        &mut projected,
    )?;
    let turn = RotateParams {
        dtype: T,
        heads: HEADS,
        dim: KEY,
        rotated: common::ROPE,
        stride: 1,
        channels: Channels::Last,
        pairs: Pairs::Adjacent,
    };
    let spans: Vec<Span> = places
        .iter()
        .map(|at| Span {
            start: at.start,
            rows: at.rows,
        })
        .collect();
    b.rotate(batch, &turn, frequencies, &spans, &projected, &mut turned)?;
    b.round_blocks(batch, T, &fp4_keys()?, &turned, &mut queries)?;
    let mut weights = b.alloc_unset(&TensorDesc::new(T, [rows, HEADS]))?;
    rheon_layers_base::Linear::<BlockFloat>::matmul(
        &b,
        batch,
        T,
        WeightArithmetic::Stored,
        &w.index.weights_proj,
        x,
        &mut weights,
    )?;
    // The weights are needed on the host before their magnitudes are.
    let queue = b.new_queue()?;
    let mut alone = queue.batch();
    std::mem::swap(batch, &mut alone);
    queue.commit(alone).wait_host()?;
    let absolute: Vec<f32> = common::bf16s(&weights.to_bytes())
        .into_iter()
        .map(f32::abs)
        .collect();
    let sequences: Vec<_> = (sequences.iter().zip(keys))
        .map(|(s, keys)| ScoredRows {
            rows: s.at.rows,
            keys: vec![CacheRows {
                buffer: keys,
                start: 0,
                rows: s.entries,
            }],
        })
        .collect();
    let score = ScoreParams {
        dtype: T,
        heads: HEADS,
        dim: KEY,
        scale: rheon_layers_attn::reciprocal_root(&[KEY, HEADS]),
        profile: Profile::Native,
        places: width,
    };
    let mut out = b.alloc_unset(&TensorDesc::new(rheon_core::DType::F32, [rows, width]))?;
    b.index_scores(
        batch,
        &score,
        &queries,
        &bf16_buffer(&absolute),
        &sequences,
        &mut out,
    )?;
    let _ = p;
    Ok(out)
}

/// The index keys of a source, as it wrote them over the authors' run.
fn keys(source: usize) -> Vec<f32> {
    let r = fixture("model_run.safetensors");
    common::bf16s(r.require(&format!("layers.{source}.keys")).unwrap().bytes())
}

/// Whose candidates the indices after the candidate source pick inside.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Candidates {
    /// The source's in rheon, of the same cuts.
    Own,
    /// The authors'.
    Authors,
}

/// The authors' candidates of each row, each of the entries it sees.
fn authors_candidates() -> Vec<Vec<u8>> {
    let r = fixture("model_run.safetensors");
    let view = r.require("layers.6.candidates").unwrap();
    let width = view.desc().shape[1];
    let ratio = RATIOS[CANDIDATE_SOURCE];
    (view.bytes().chunks(width).enumerate())
        .map(|(row, mask)| mask[..(row + 1) / ratio].to_vec())
        .collect()
}

/// Each step of `layer`'s index over the steps `cuts` make of the fixture's rows, of keys `keys`, as `profile` scores them, the
/// indices after the candidate source picking inside `candidates`.
fn run(
    layer: usize,
    cuts: &[usize],
    keys: &[f32],
    (profile, candidates): (Profile, Candidates),
) -> Vec<Step> {
    let allowed: Option<Vec<Vec<u8>>> = (layer > CANDIDATE_SOURCE).then(|| match candidates {
        Candidates::Authors => authors_candidates(),
        Candidates::Own => {
            let own = run(
                CANDIDATE_SOURCE,
                cuts,
                &self::keys(CANDIDATE_SOURCE),
                (profile, candidates),
            );
            rows(&own, |s| s.candidates.as_deref().unwrap())
        }
    });
    let x = inputs(layer);
    let mut start = 0;
    let mut steps = Vec::new();
    for &end in cuts {
        let at = Place {
            start,
            rows: end - start,
        };
        let allowed = allowed.as_ref().map(|rows| &rows[start..end]);
        steps.extend(
            step(
                layer,
                profile,
                &[Sequence::of(layer, at, (&x, keys), allowed)],
            )
            .unwrap(),
        );
        start = end;
    }
    steps
}

/// The rows of a run's steps, each row's.
fn rows<T: Clone>(steps: &[Step], of: impl Fn(&Step) -> &[Vec<T>]) -> Vec<Vec<T>> {
    steps.iter().flat_map(|step| of(step).to_vec()).collect()
}

/// The values of `f32` tensor `name`, `[rows, width]`, and its width.
fn floats(name: &str) -> (Vec<f32>, usize) {
    let r = fixture("model_run.safetensors");
    let view = r.require(name).unwrap();
    let width = view.desc().shape[1];
    (view.to_f32s().unwrap(), width)
}

/// Whether picks `got` are the authors' `want` of a row with scores `scores`, as the score-error rule has it: as many, none twice,
/// and each pick that only one of them has scores the cutoff, the least of the authors' picks' scores, within its allowance and the
/// cutoff's together.
fn picked_alike_by(
    got: &[i64],
    want: &[i64],
    scores: &[f32],
    allowance: &dyn Fn(usize) -> f32,
) -> bool {
    let picked = |picks: &[i64]| -> Vec<usize> {
        picks
            .iter()
            .filter_map(|&p| usize::try_from(p).ok())
            .collect()
    };
    let (got, want) = (picked(got), picked(want));
    let once = |picks: &[usize]| {
        picks
            .iter()
            .enumerate()
            .all(|(at, p)| !picks[..at].contains(p))
    };
    let Some(&cut) = want
        .iter()
        .min_by(|&&a, &&b| scores[a].total_cmp(&scores[b]))
    else {
        return got.is_empty();
    };
    let near = |p: &usize| (scores[*p] - scores[cut]).abs() <= allowance(*p) + allowance(cut);
    let only = |of: &[usize], other: &[usize]| -> Vec<usize> {
        of.iter().filter(|p| !other.contains(p)).copied().collect()
    };
    got.len() == want.len()
        && once(&got)
        && only(&got, &want).iter().chain(&only(&want, &got)).all(near)
}

/// The same, each score's allowance `allowance`, twice that between two.
fn picked_alike(got: &[i64], want: &[i64], scores: &[f32], allowance: f32) -> bool {
    picked_alike_by(got, want, scores, &|_| allowance / 2.0)
}

/// Values of `bf16` in `[-2, 2)`, of a draw `seed`, without a pattern.
fn draw(n: usize, seed: u64) -> Vec<f32> {
    let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..n)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            #[expect(clippy::cast_precision_loss, reason = "a draw")]
            let v = (state >> 40) as f32 / (1u64 << 24) as f32 * 4.0 - 2.0;
            half::bf16::from_f32(v).to_f32()
        })
        .collect()
}

/// What a `Native` score may be off its `Replay` (the authors') score by, as a share of its magnitude `Σ_h abs(w_h · relu(q_h ·
/// k))`: twice the largest share measured on draws of queries, weights and keys made apart from the fixture (0.0163), frozen. Its floor
/// is 0: a score of no magnitude has every term 0, in either profile.
const NATIVE_SHARE: f32 = 0.017;

/// Twice the largest share that a `Native` score is off its `Replay` score by, of its magnitude, on draws apart from the fixture.
fn native_allowance() -> f32 {
    let b = Backend::new();
    let (rows, keys) = (32, 48);
    let mut share = 0f32;
    for seed in 1..=8 {
        let (q, w, k) = (
            draw(rows * HEADS * KEY, seed),
            draw(rows * HEADS, seed + 100),
            draw(keys * KEY, seed + 200),
        );
        let scored = |profile, weights: &[f32]| {
            let keys = bf16_buffer(&k);
            let sequences = [ScoredRows {
                rows,
                keys: vec![CacheRows {
                    buffer: &keys,
                    start: 0,
                    rows: keys_count(&keys),
                }],
            }];
            let params = ScoreParams {
                dtype: T,
                heads: HEADS,
                dim: KEY,
                scale: rheon_layers_attn::reciprocal_root(&[KEY, HEADS]),
                profile,
                places: 48,
            };
            let mut out = b
                .alloc_unset(&TensorDesc::new(rheon_core::DType::F32, [rows, 48]))
                .unwrap();
            let queue = b.new_queue().unwrap();
            let mut batch = queue.batch();
            b.index_scores(
                &mut batch,
                &params,
                &bf16_buffer(&q),
                &bf16_buffer(weights),
                &sequences,
                &mut out,
            )
            .unwrap();
            queue.commit(batch).wait_host().unwrap();
            out.to_f32s()
        };
        let absolute: Vec<f32> = w.iter().map(|v| v.abs()).collect();
        let (replay, native, magnitude) = (
            scored(Profile::Replay, &w),
            scored(Profile::Native, &w),
            scored(Profile::Native, &absolute),
        );
        for ((r, n), m) in replay.iter().zip(&native).zip(&magnitude) {
            if *m > 0.0 {
                share = share.max((r - n).abs() / m);
            }
        }
    }
    2.0 * share
}

/// Rows of `KEY` values of `bf16` in `keys`.
fn keys_count(keys: &Buffer) -> usize {
    keys.to_bytes().len() / (2 * KEY)
}

#[test]
fn the_native_allowance_holds_on_its_draws_and_isnt_nothing() {
    let measured = native_allowance();
    assert!(measured > 0.0 && measured <= NATIVE_SHARE, "{measured}");
}

#[test]
fn natively_scored_candidates_and_picks_are_the_authors_by_the_score_error_rule() {
    let share = NATIVE_SHARE;
    let cuts = authors_cuts();
    let r = fixture("model_run.safetensors");
    let want_candidates = authors_candidates();
    for (layer, source) in INDICES {
        // On the authors' candidates, so that each index's picks are compared on their own.
        let steps = run(
            layer,
            &cuts,
            &keys(source),
            (Profile::Native, Candidates::Authors),
        );
        let (want, width) = floats(&format!("layers.{layer}.scores"));
        let picks = ints(&r, &format!("layers.{layer}.picks"));
        let (got, magnitudes) = (rows(&steps, |s| &s.picks), rows(&steps, |s| &s.magnitudes));
        let native = rows(&steps, |s| &s.scores);
        for (row, ((got, magnitude), native)) in
            got.iter().zip(&magnitudes).zip(&native).enumerate()
        {
            let scores = &want[row * width..][..magnitude.len()];
            // Each score the authors' within its allowance, where theirs is eligible.
            for (at, (&native, want)) in native
                .iter()
                .zip(scores)
                .enumerate()
                .filter(|(_, (_, w))| w.is_finite())
            {
                let native = f32::from_bits(native);
                assert!(
                    (native - want).abs() <= share * magnitude[at],
                    "layer {layer}, row {row}, entry {at}: {native} for {want}"
                );
            }
            let wanted: Vec<i64> = picks[row * TOPK..][..TOPK]
                .iter()
                .map(|&p| i64::from(p))
                .collect();
            let allowance = |p: usize| share * magnitude[p];
            assert!(
                picked_alike_by(got, &wanted, scores, &allowance),
                "layer {layer}, row {row}: {got:?} for {wanted:?}"
            );
        }
        if layer == CANDIDATE_SOURCE {
            // Its candidate blocks, each block's allowance its best entry's.
            let masks = rows(&steps, |s| s.candidates.as_deref().unwrap());
            for (row, (mask, magnitude)) in masks.iter().zip(&magnitudes).enumerate() {
                let scores = &want[row * width..][..magnitude.len()];
                let blocks = block_scores(scores);
                let allowance = |block: usize| {
                    let own = &magnitude[block * CANDIDATES.block
                        ..(block * CANDIDATES.block + CANDIDATES.block).min(magnitude.len())];
                    share * own.iter().copied().fold(0f32, f32::max)
                };
                let (got, kept) = (kept_blocks(mask), kept_blocks(&want_candidates[row]));
                assert!(
                    picked_alike_by(&got, &kept, &blocks, &allowance),
                    "row {row}: {got:?} for {kept:?}"
                );
            }
        }
    }
}

#[test]
fn the_score_error_rule_allows_only_swaps_at_the_cutoff() {
    let scores = [3.0, 1.0, 1.0, 0.5, 2.0];
    assert!(picked_alike(&[0, 1, 4], &[0, 2, 4], &scores, 0.0));
    assert!(!picked_alike(&[0, 3, 4], &[0, 2, 4], &scores, 0.0));
    assert!(picked_alike(&[0, 3, 4], &[0, 2, 4], &scores, 0.5));
    assert!(!picked_alike(&[0, 1, -1], &[0, 2, 4], &scores, 0.0));
    assert!(!picked_alike(
        &[0, 0, 4],
        &[0, 2, 4],
        &[3.0, 3.0, 3.0, 0.5, 2.0],
        0.0
    ));
}

#[test]
fn each_index_scores_as_the_authors_do_and_picks_alike_by_the_score_error_rule() {
    let cuts = authors_cuts();
    let r = fixture("model_run.safetensors");
    let mut tied = 0;
    for (layer, source) in INDICES {
        // The indices after the candidate source pick inside the authors' candidates, so that their picks are their own to compare.
        let steps = run(
            layer,
            &cuts,
            &keys(source),
            (Profile::Replay, Candidates::Authors),
        );
        let (want, width) = floats(&format!("layers.{layer}.scores"));
        let picks = ints(&r, &format!("layers.{layer}.picks"));
        let (scores, got) = (rows(&steps, |s| &s.scores), rows(&steps, |s| &s.picks));
        for (row, (scores, got)) in scores.iter().zip(&got).enumerate() {
            let want_scores = &want[row * width..][..scores.len()];
            // The authors' scores, where a candidate mask doesn't leave an entry out.
            let differ = (scores.iter().zip(want_scores))
                .filter(|&(&g, w)| w.is_finite() && g != w.to_bits())
                .count();
            assert_eq!(differ, 0, "layer {layer}, row {row}'s scores");
            let want: Vec<i64> = picks[row * TOPK..][..TOPK]
                .iter()
                .map(|&p| i64::from(p))
                .collect();
            // The scores are the authors' bits, so the allowance is none: only equal scores may go either way.
            assert!(
                picked_alike(got, &want, want_scores, 0.0),
                "layer {layer}, row {row}: {got:?} for {want:?}"
            );
            // A tie at the cutoff: an entry the row sees and the authors leave whose score equals that of the least they keep.
            let kept: Vec<usize> = want
                .iter()
                .filter_map(|&p| usize::try_from(p).ok())
                .collect();
            let cutoff = kept
                .iter()
                .map(|&p| want_scores[p])
                .fold(f32::INFINITY, f32::min);
            let left = (0..want_scores.len()).filter(|p| !kept.contains(p));
            tied += usize::from(
                left.into_iter()
                    .any(|p| want_scores[p].to_bits() == cutoff.to_bits()),
            );
        }
    }
    // No tie at a cutoff, which the authors' `topk` breaks its own way: the generator refuses one, so picks are the authors' exactly.
    assert_eq!(tied, 0);
}

/// The best score of each block of a row's `scores`, that of its newest +∞, as the authors pick blocks by.
fn block_scores(scores: &[f32]) -> Vec<f32> {
    let blocks = scores.len().div_ceil(CANDIDATES.block);
    (0..blocks)
        .map(|block| {
            if block + 1 == blocks {
                f32::INFINITY
            } else {
                let own = &scores[block * CANDIDATES.block..][..CANDIDATES.block];
                own.iter().copied().fold(f32::NEG_INFINITY, f32::max)
            }
        })
        .collect()
}

/// The blocks a row's candidates keep, as picks.
fn kept_blocks(mask: &[u8]) -> Vec<i64> {
    (mask.iter().step_by(CANDIDATES.block).enumerate())
        .filter(|&(_, &kept)| kept == 1)
        .map(|(block, _)| i64::try_from(block).unwrap())
        .collect()
}

#[test]
fn candidates_are_the_authors_by_the_score_error_rule_and_a_newest_block_is_kept_only_by_its_pin() {
    let steps = run(
        CANDIDATE_SOURCE,
        &authors_cuts(),
        &keys(CANDIDATE_SOURCE),
        (Profile::Replay, Candidates::Own),
    );
    let want = authors_candidates();
    let (masks, scores) = (
        rows(&steps, |s| s.candidates.as_deref().unwrap()),
        rows(&steps, |s| &s.scores),
    );
    let (mut pinned, mut tied) = (0, 0);
    for (row, (mask, scores)) in masks.iter().zip(&scores).enumerate() {
        let scores: Vec<f32> = scores.iter().map(|&s| f32::from_bits(s)).collect();
        let blocks = block_scores(&scores);
        let (got, kept) = (kept_blocks(mask), kept_blocks(&want[row]));
        assert!(
            picked_alike(&got, &kept, &blocks, 0.0),
            "row {row}: {got:?} for {kept:?}"
        );
        // A tie at the cutoff: a block the authors leave whose best equals that of the least they keep.
        let cutoff = kept
            .iter()
            .map(|&k| blocks[usize::try_from(k).unwrap()])
            .fold(f32::INFINITY, f32::min);
        let left =
            (0..blocks.len()).filter(|&block| !kept.contains(&i64::try_from(block).unwrap()));
        tied += usize::from(
            left.into_iter()
                .any(|block| blocks[block].to_bits() == cutoff.to_bits()),
        );
        // Whole blocks: a row's mask is its kept blocks' entries.
        let whole =
            (0..mask.len()).all(|entry| mask[entry] == mask[entry - entry % CANDIDATES.block]);
        assert!(whole, "row {row}");
        // A newest block that as many others as are kept beat.
        let newest = blocks.len() - 1;
        let unpinned = scores[newest * CANDIDATES.block..]
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);
        if blocks[..newest]
            .iter()
            .filter(|&&best| best > unpinned)
            .count()
            >= CANDIDATES.keep
        {
            assert!(got.contains(&i64::try_from(newest).unwrap()), "row {row}");
            pinned += 1;
        }
    }
    assert!(pinned > 0, "no newest block wins only by its pin");
    // As of entries, no tie of blocks at a cutoff.
    assert_eq!(tied, 0);
}

#[test]
fn a_newest_block_is_pinned_even_past_a_block_of_minus_infinity() {
    let b = Backend::new();
    // One row that sees two entries, each its own block: the newest scores -∞, the other 1; one block kept.
    let picked = Picked {
        scores: Buffer::from_f32s(&[1.0, f32::NEG_INFINITY]),
        places: 2,
        counts: Buffer::from_f32s(&[0.0]),
        picks: Buffer::from_f32s(&[0.0]),
    };
    let params = CandidateParams { block: 1, keep: 1 };
    let queue = b.new_queue().unwrap();
    let mut batch = queue.batch();
    let at = [Place { start: 1, rows: 1 }];
    let mask =
        candidates::<Backend, BlockFloat>(&b, &mut batch, (&params, 1), &picked, &at).unwrap();
    queue.commit(batch).wait_host().unwrap();
    assert_eq!(mask.to_bytes(), [0, 1]);
    // A row that sees more entries than were scored is refused.
    let short = Picked {
        scores: Buffer::from_f32s(&[1.0]),
        places: 1,
        ..picked
    };
    let mut batch = queue.batch();
    let refused = candidates::<Backend, BlockFloat>(&b, &mut batch, (&params, 1), &short, &at);
    assert_matches!(refused, Err(Error::Shape(_)));
}

#[test]
fn picks_are_the_same_whatever_the_cuts_even_inside_a_group_or_a_block() {
    let whole = authors_cuts();
    for profile in [Profile::Replay, Profile::Native] {
        for (layer, source) in INDICES {
            let keys = keys(source);
            let how = (profile, Candidates::Own);
            let want = run(layer, &whole, &keys, how);
            for cuts in [[1, 4, 9, 23].as_slice(), &[3, 7, 11, 22, 23], &[2, 5, 23]] {
                let mut all = cuts.to_vec();
                all.extend(&whole[1..]);
                let got = run(layer, &all, &keys, how);
                let at = format!("layer {layer}, {profile:?}, {cuts:?}");
                assert_eq!(
                    rows(&got, |s| &s.scores),
                    rows(&want, |s| &s.scores),
                    "{at}"
                );
                assert_eq!(rows(&got, |s| &s.picks), rows(&want, |s| &s.picks), "{at}");
                if layer == CANDIDATE_SOURCE {
                    let masks = |steps: &[Step]| rows(steps, |s| s.candidates.as_deref().unwrap());
                    assert_eq!(masks(&got), masks(&want), "{at}");
                }
            }
        }
    }
}

#[test]
fn sequences_of_other_histories_side_by_side_pick_as_each_alone() {
    for (layer, source) in INDICES {
        let (keys, other) = (keys(source), keys(CANDIDATE_SOURCE));
        let (x, y) = (inputs(layer), inputs(9));
        let allowed = authors_candidates();
        let allowed = (layer > CANDIDATE_SOURCE).then_some(&allowed[..]);
        // A prompt of 5 rows beside 3 rows of a sequence 11 rows in, and one row 20 rows in.
        let at = |start, rows| Place { start, rows };
        let sequences = [
            Sequence::of(layer, at(0, 5), (&x, &keys), allowed.map(|a| &a[0..])),
            Sequence::of(layer, at(11, 3), (&y, &other), allowed.map(|a| &a[11..])),
            Sequence::of(layer, at(20, 1), (&x, &keys), allowed.map(|a| &a[20..])),
        ];
        let together = step(layer, Profile::Replay, &sequences).unwrap();
        for (sequence, got) in sequences.iter().zip(&together) {
            let alone = step(layer, Profile::Replay, std::slice::from_ref(sequence)).unwrap();
            assert_eq!(*got, alone[0], "layer {layer}");
        }
        // A sequence given fewer keys than its rows see is refused.
        let mut short = Sequence::of(layer, at(11, 3), (&y, &other), allowed.map(|a| &a[11..]));
        short.entries -= 1;
        let refused = step(
            layer,
            Profile::Replay,
            &[Sequence::of(layer, at(0, 5), (&x, &keys), allowed), short],
        );
        assert_matches!(refused, Err(Error::Shape(_)));
    }
}

#[test]
fn a_change_to_a_later_entry_changes_no_earlier_rows_picks() {
    let cuts = authors_cuts();
    for (layer, source) in INDICES {
        let keys = keys(source);
        let how = (Profile::Replay, Candidates::Own);
        let want = run(layer, &cuts, &keys, how);
        let entry = 5;
        let mut changed = keys.clone();
        changed[entry * KEY..(entry + 1) * KEY]
            .iter_mut()
            .for_each(|v| *v = -*v * 4.0);
        let got = run(layer, &cuts, &changed, how);
        let (got, want) = (rows(&got, |s| &s.picks), rows(&want, |s| &s.picks));
        // The rows that don't see the entry.
        let blind = (entry + 1) * RATIOS[layer] - 1;
        assert_eq!(got[..blind], want[..blind], "layer {layer}");
        assert_ne!(
            got, want,
            "layer {layer}: the change changes some later pick"
        );
    }
}
