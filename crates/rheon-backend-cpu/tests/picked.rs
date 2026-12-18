//! Reads by picks, as the contract says; and a latent read's arithmetic, against its definition.

use std::iter;

use half::bf16;
use rheon_backend_cpu::Backend;
use rheon_core::{CacheRows, DType, Profile};
use rheon_layers::attn::{
    AttendParams, AttendPicked as _, Combining, KeyedRows, PickOrder, PickedReads, PickedSource,
    UNPICKED, Weighting,
};
use rheon_testing::{
    device::{noise, read_bytes, run, upload, upload_bytes},
    picked_contract,
    values::{bytes, hashed},
};

picked_contract!(Backend::new());

/// A latent read's sizes: two heads of one key head, as wide as its values, in `bf16`, at a scale that `bf16` doesn't hold.
const PARAMS: AttendParams = AttendParams {
    dtype: DType::BF16,
    heads: 2,
    key_heads: 1,
    key: 8,
    value: 8,
    scale: 0.3,
};

/// The row at place 9 reads blocks 1 and 0 of 4 places, then its unfinished block's places, padded to 12.
const PLACE: usize = 9;
const PICKS: [u32; 10] = [4, 5, 6, 7, 0, 1, 2, 3, 8, 9];
const WIDTH: usize = 12;

/// `v` rounded to `bf16`.
fn round(v: f32) -> f32 {
    bf16::from_f32(v).to_f32()
}

/// One head's read of `keys`, which are its values, in their order, by `query`, as `Once` says or, if `staged`, as `Staged` says.
fn defined(staged: bool, query: &[f32], keys: &[&[f32]]) -> Vec<f32> {
    let inner = |v: f32| if staged { round(v) } else { v };
    let scale = inner(PARAMS.scale);
    let query: Vec<f32> = query.iter().map(|&q| inner(scale * q)).collect();

    // Scores, then their softmax, each sum in the reads' order.
    let scores: Vec<f32> = (keys.iter())
        .map(|key| inner(query.iter().zip(*key).fold(0.0, |sum, (q, k)| sum + q * k)))
        .collect();
    let top = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let terms: Vec<f32> = scores.iter().map(|s| (s - top).exp()).collect();
    let total = terms.iter().fold(0.0, |sum, term| sum + term);
    let weights: Vec<f32> = terms.iter().map(|term| inner(term / total)).collect();

    // Each channel's weighted sum from `+0`, rounded once.
    (0..PARAMS.value)
        .map(|c| {
            let sum = (weights.iter().zip(keys)).fold(0.0, |sum, (w, key)| sum + w * key[c]);
            round(sum)
        })
        .collect()
}

/// A latent read of `bf16` values by picks of blocks out of order and then the unfinished block's, `Once` and `Staged`: every bit of
/// what the definition gives, and the two differ.
#[test]
fn latent_reads_by_picked_blocks_are_their_definition() {
    let backend = Backend::new();
    let (t, key) = (PARAMS.dtype, PARAMS.key);
    let queries = hashed(PARAMS.heads * key, 11);
    let held = hashed((PLACE + 1) * key, 12);

    // What each head reads, worked out on the host.
    let keys: Vec<&[f32]> = (PICKS.iter())
        .map(|&p| &held[p as usize * key..][..key])
        .collect();
    let want = |staged| -> Vec<u8> {
        let heads = queries.chunks(key).flat_map(|q| defined(staged, q, &keys));
        bytes(t, &heads.collect::<Vec<_>>())
    };

    // The backend's read of the same.
    let (q, held) = (upload(&backend, t, &queries), upload(&backend, t, &held));
    let padded = PICKS.into_iter().chain(iter::repeat(UNPICKED)).take(WIDTH);
    let picks = upload_bytes(
        &backend,
        &padded.flat_map(u32::to_le_bytes).collect::<Vec<_>>(),
    );
    let got = |weighting: Weighting| -> Vec<u8> {
        let cached = || {
            vec![CacheRows {
                buffer: &held,
                start: 0,
                rows: PLACE + 1,
            }]
        };
        let sequences = [KeyedRows {
            start: PLACE,
            rows: 1,
            first: 0,
            keys: cached(),
            values: cached(),
        }];
        let lengths = [PICKS.len()];
        let sources = [PickedSource {
            sequences: &sequences,
            reads: PickedReads::Listed {
                picks: (&picks, WIDTH),
                order: PickOrder::Blocks { block: 4 },
                lengths: (weighting == Weighting::Staged).then_some(&lengths[..]),
            },
        }];
        let combining = Combining {
            steps: Vec::new(),
            sink: None,
            weighting,
        };
        let queries = CacheRows {
            buffer: &q,
            start: 0,
            rows: 1,
        };
        let mut out = noise(&backend, PARAMS.heads * PARAMS.value * t.size_bytes());
        run(&backend, |batch| {
            backend.attend_picked(batch, &PARAMS, &combining, &queries, &sources, &mut out)
        })
        .unwrap();
        read_bytes(&backend, &out)
    };

    let once = got(Weighting::Once {
        profile: Profile::Native,
    });
    let staged = got(Weighting::Staged);
    assert_eq!(once, want(false), "once");
    assert_eq!(staged, want(true), "staged");
    assert_ne!(once, staged);
}
