//! The steps of n-gram embeddings that their fixture can't show.

mod common;

use common::{buffer, empty, read, run};
use rheon_backend_cpu::{Backend, Batch, Buffer};
use rheon_core::{DType, TensorDesc};
use rheon_layers_base::{KeptTensor, NormParams, RmsNormOnce as _};
use rheon_layers_embed::{GateParams, NGramHash, NGramIds as _, StreamGate as _};
use rheon_layers_ssm::{ShortConv as _, ShortConvParams};

#[test]
fn a_key_that_meets_no_stream_gates_by_half() {
    let t = DType::F32;
    let params = GateParams {
        dtype: t,
        streams: 2,
        hidden: 3,
    };
    // The first stream's key is all zeros; the second's is across its stream.
    let keys = buffer(t, &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
    let streams = buffer(t, &[1.0, 2.0, 3.0, 0.0, 5.0, 6.0]);
    let value = buffer(t, &[0.5, -1.0, 2.0]);
    let mut out = empty(&TensorDesc::new(t, [1, 6]));
    run(|b, batch| b.stream_gate(batch, &params, &keys, &streams, &value, &mut out));
    assert_eq!(read(t, &out), [0.25, -0.5, 1.0, 0.25, -0.5, 1.0]);
}

#[test]
fn groups_of_a_row_each_have_their_own_weight() {
    let t = DType::F32;
    let norm = NormParams {
        dtype: t,
        width: 2,
        eps: 1e-6,
    };
    let x = buffer(t, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
    let weights = [[0.5, 2.0], [3.0, -1.0]];
    let mut grouped = empty(&TensorDesc::new(t, [4, 2]));
    let both = Buffer::from_f32s(&weights.concat());
    run(|b, batch| b.rms_norm_once(batch, &norm, Some(&both), &x, &mut grouped));
    // Each group alone, with its weight.
    let rows = read(t, &x);
    let alone: Vec<f32> = rows
        .as_chunks::<2>()
        .0
        .iter()
        .enumerate()
        .flat_map(|(at, row)| {
            let mut out = empty(&TensorDesc::new(t, [1, 2]));
            let weight = Buffer::from_f32s(&weights[at % 2]);
            run(|b, batch| b.rms_norm_once(batch, &norm, Some(&weight), &buffer(t, row), &mut out));
            read(t, &out)
        })
        .collect();
    assert_eq!(read(t, &grouped), alone);
    // Rows that aren't a whole number of groups are refused.
    let mut odd = empty(&TensorDesc::new(t, [3, 2]));
    let three = buffer(t, &[1.0; 6]);
    let refused = rheon_backend_cpu::Backend::new().rms_norm_once(
        &mut rheon_core::Queue::batch(
            &rheon_core::Backend::new_queue(&rheon_backend_cpu::Backend::new()).unwrap(),
        ),
        &norm,
        Some(&both),
        &three,
        &mut odd,
    );
    assert!(refused.is_err());
}

/// Runs `encode` on one step of sequences, with kept tensors `kept`, in slot `slot` of each, of `bytes`, rows `rows`, firsts `starts`,
/// nothing written for every row; returns each sequence's next tensor.
fn with_kept(
    (kept, slot): (&[Vec<u8>], usize),
    rows: &[usize],
    starts: &[usize],
    bytes: usize,
    encode: impl FnOnce(&Backend, &mut Batch, &mut [KeptTensor<'_, Backend>]) -> rheon_core::Result<()>,
) -> Vec<Vec<u8>> {
    let kept: Vec<Buffer> = kept.iter().map(|k| Buffer::from_bytes(k.clone())).collect();
    let mut next: Vec<Buffer> = rows
        .iter()
        .map(|_| Buffer::from_bytes(vec![0; bytes]))
        .collect();
    let mut sequences: Vec<_> = (kept
        .iter()
        .zip(next.iter_mut())
        .zip(rows.iter().zip(starts)))
    .map(|((kept, next), (&rows, &start))| KeptTensor {
        start,
        rows,
        kept,
        slot,
        next,
        every_row: false,
    })
    .collect();
    run(|b, batch| encode(b, batch, &mut sequences));
    drop(sequences);
    next.iter().map(Buffer::to_bytes).collect()
}

#[test]
fn a_convolution_of_one_tap_or_of_sequences_without_rows() {
    let t = DType::F32;
    let silu = |v: f32| v / (1.0 + (-v).exp());
    // One tap: no window, and any slot of it.
    let one = ShortConvParams {
        dtype: t,
        channels: 2,
        taps: 1,
        dilation: 1,
    };
    let x = buffer(t, &[1.0, -2.0, 0.5, 3.0]);
    let weight = Buffer::from_f32s(&[2.0, -1.0]);
    let mut out = empty(&TensorDesc::new(t, [2, 2]));
    let next = with_kept(
        (&[vec![], vec![]], usize::MAX),
        &[2, 0],
        &[0, 4],
        0,
        |b, batch, s| b.short_conv(batch, &one, &weight, &x, s, &mut out),
    );
    assert_eq!(next, [Vec::<u8>::new(), vec![]]);
    let want = [silu(2.0), silu(2.0), silu(1.0), silu(-3.0)];
    common::close(&read(t, &out), &want, 1e-6);
    // Two taps; a sequence without rows between two keeps its window.
    let two = ShortConvParams { taps: 2, ..one };
    let window = |a: f32, b: f32| {
        [a, b]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<u8>>()
    };
    let weight = Buffer::from_f32s(&[1.0, 1.0, 1.0, 1.0]);
    let x = buffer(t, &[1.0, 1.0, 2.0, 2.0, 3.0, 3.0]);
    let mut out = empty(&TensorDesc::new(t, [3, 2]));
    let kept = [window(0.0, 0.0), window(7.0, 8.0), window(9.0, 9.0)];
    let next = with_kept((&kept, 0), &[2, 0, 1], &[0, 5, 3], 8, |b, batch, s| {
        b.short_conv(batch, &two, &weight, &x, s, &mut out)
    });
    assert_eq!(next, [window(2.0, 2.0), window(7.0, 8.0), window(3.0, 3.0)]);
    let want = [1.0, 1.0, 3.0, 3.0, 12.0, 12.0].map(silu);
    common::close(&read(t, &out), &want, 1e-6);
}

#[test]
fn ids_of_sequences_without_rows_beside_others() {
    let hash = NGramHash {
        n: 3,
        tables: 1,
        multipliers: vec![1, 10, 100],
        sizes: vec![1_000, 10_000],
        offsets: vec![0, 1_000],
        fill: 0,
        stop: Some(0),
    };
    let kept = |a: u32, b: u32| {
        [a, b]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<u8>>()
    };
    let tokens: Vec<u8> = [4_u32, 5, 6].iter().flat_map(|v| v.to_le_bytes()).collect();
    let tokens = Buffer::from_bytes(tokens);
    let mut ids = empty(&TensorDesc::new(DType::U32, [3, 2]));
    let next = with_kept(
        (&[kept(0, 0), kept(2, 3), kept(7, 8)], 0),
        &[2, 0, 1],
        &[0, 9, 9],
        8,
        |b, batch, s| b.ngram_ids(batch, &hash, &tokens, s, None, &mut ids),
    );
    assert_eq!(next, [kept(4, 5), kept(2, 3), kept(8, 6)]);
    let ids: Vec<u32> = ids
        .to_bytes()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&w| u32::from_le_bytes(w))
        .collect();
    // A row's own token, then the ones before it, or the end token where there are none: `xor` of each times its multiplier.
    let pair = |a: u64, b: u64| (a ^ (b * 10)) % 1_000;
    let triple = |a: u64, b: u64, c: u64| (a ^ (b * 10) ^ (c * 100)) % 10_000 + 1_000;
    let want = [
        pair(4, 0),
        triple(4, 0, 0),
        pair(5, 4),
        triple(5, 4, 0),
        pair(6, 8),
        triple(6, 8, 7),
    ];
    let want: Vec<u32> = want.iter().map(|&id| u32::try_from(id).unwrap()).collect();
    assert_eq!(ids, want);
}
