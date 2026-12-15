//! What each layer of the made-up DeepSeek-V4.1 writes of a step (`fixtures/generate.py`): its window's rows, and at each source the
//! entries and index keys of the groups its rows complete; against the authors' code, run as they run it, and within rheon whatever
//! the cuts, checks and forks.

mod common;

use std::{assert_matches, num::NonZeroUsize};

use rheon_testing::values;

use common::{
    HEAD, HIDDEN, KEY, RATIOS, ROPE, T, WINDOW, authors_cuts, fixtures, format, frequencies,
    inputs, rows_of,
};

use half::bf16;
use rheon_arch_deepseek4::{
    SourceWeights, WindowWeights, WriteParams, compress_pooled, compress_rows, window,
};
use rheon_backend_cpu::{Backend, Buffer, Matrix};
use rheon_core::{
    Backend as _, CacheRows, Completion as _, DType, Error, Queue as _, TensorSource as _,
};
use rheon_layers::base::Loader;
use rheon_quant_fp::BlockFloat;
use rheon_states::{
    Access, Held, KeptPooled, KeptRows, Place, Pooled, PooledParams, RowTensor, Rows, RowsParams,
    State,
};
use rheon_weights_safetensors::Safetensors;

fn params(ratio: usize) -> WriteParams {
    WriteParams {
        dtype: T,
        hidden: HIDDEN,
        head: HEAD,
        rope: ROPE,
        key: KEY,
        ratio,
        eps: 1e-20,
    }
}

struct Weights {
    window: WindowWeights<Matrix, Backend>,
    source: Option<SourceWeights<Matrix, Backend>>,
}

fn weights(f: &Safetensors<Vec<u8>>, layer: usize) -> Weights {
    let b = Backend::new();
    let loader = Loader {
        backend: &b,
        format: &format(),
        source: f,
    };
    let name = |part: &str| format!("layers.{layer}.attn.{part}");
    let window = WindowWeights {
        wkv: loader.product(&name("wkv"), [HEAD, HIDDEN], false).unwrap(),
        norm: loader.tensor(&name("kv_norm.weight"), &[HEAD]).unwrap(),
    };
    let ratio = RATIOS[layer];
    let source = f
        .tensor(&format!("{}.weight", name("compressor.wkv")))
        .map(|_| SourceWeights {
            wkv: loader
                .matrix(&name("compressor.wkv"), HEAD, HIDDEN)
                .unwrap(),
            wgate: (ratio > 1).then(|| {
                loader
                    .matrix(&name("compressor.wgate"), HEAD, HIDDEN)
                    .unwrap()
            }),
            norm: loader
                .tensor(&name("compressor.norm.weight"), &[HEAD])
                .unwrap(),
            wk: loader.matrix(&name("indexer.wk"), KEY, HEAD).unwrap(),
            k_norm: loader
                .tensor(&name("indexer.k_norm.weight"), &[KEY])
                .unwrap(),
        });
    Weights { window, source }
}

/// What a source keeps.
enum Kept {
    Pooled(KeptPooled<Backend>),
    Rows(KeptRows<Backend>),
}

fn source_state(ratio: usize) -> (Option<PooledParams>, Option<RowsParams>) {
    let entry = RowTensor {
        dtype: T,
        width: HEAD,
    };
    let key = RowTensor {
        dtype: T,
        width: KEY,
    };
    let raw = RowTensor {
        dtype: DType::F32,
        width: HEAD,
    };
    if ratio > 1 {
        let block = NonZeroUsize::new(ratio).unwrap();
        (
            Some(PooledParams::of(vec![raw, raw], vec![entry, key], block)),
            None,
        )
    } else {
        let rows = RowsParams {
            tensors: vec![entry, key],
            window: None,
        };
        (None, Some(rows))
    }
}

/// A layer's window rows of what it kept, by bits; then what it keeps, as bytes: its window, and its source's raw rows of the unfinished
/// group, entries and keys.
type Written = (Vec<u32>, Vec<Vec<u8>>);

/// A layer's state of a sequence, written step by step.
struct Writer {
    layer: usize,
    window: KeptRows<Backend>,
    kept: Option<Kept>,
    /// The window rows of the rows kept so far.
    rows: Vec<f32>,
}

impl Clone for Writer {
    fn clone(&self) -> Self {
        Self {
            layer: self.layer,
            window: self.window.clone(),
            kept: self.kept.as_ref().map(|kept| match kept {
                Kept::Pooled(p) => Kept::Pooled(p.clone()),
                Kept::Rows(r) => Kept::Rows(r.clone()),
            }),
            rows: self.rows.clone(),
        }
    }
}

fn window_params() -> RowsParams {
    RowsParams {
        tensors: vec![RowTensor {
            dtype: T,
            width: HEAD,
        }],
        window: NonZeroUsize::new(WINDOW),
    }
}

/// The step's part of state `S` of a sequence at `at`, as a check stages it if `checked`.
fn stage<S: State<Backend>>(
    params: &S::Params,
    kept: &S::Kept,
    at: Place,
    checked: bool,
) -> S::Step {
    let b = Backend::new();
    if checked {
        S::stage_checked(&b, params, kept, at).unwrap()
    } else {
        S::stage(&b, params, kept, at).unwrap()
    }
}

/// The bytes of `rows`, each `size` bytes.
fn bytes_of<'a>(rows: impl Iterator<Item = CacheRows<'a, Backend>>, size: usize) -> Vec<u8> {
    rows.flat_map(|r| r.buffer.to_bytes()[r.start * size..(r.start + r.rows) * size].to_vec())
        .collect()
}

impl Writer {
    fn new(layer: usize) -> Self {
        let b = Backend::new();
        let (pooled, plain) = source_state(RATIOS[layer]);
        let source = weights(&fixtures().file("model"), layer).source.is_some();
        let kept = match (pooled, plain) {
            (Some(p), _) if source => Some(Kept::Pooled(Pooled::empty(&b, &p).unwrap())),
            (_, Some(p)) if source => Some(Kept::Rows(Rows::empty(&b, &p).unwrap())),
            _ => None,
        };
        Self {
            layer,
            window: Rows::empty(&b, &window_params()).unwrap(),
            kept,
            rows: Vec::new(),
        }
    }

    /// Writes rows `x` of a step at the sequence's place, and keeps the first `accepted`, as a check does if it was checked.
    fn step(&mut self, x: &[f32], accepted: usize, checked: bool) {
        // A step of no rows writes nothing.
        if x.is_empty() {
            return;
        }
        step_all(&mut [self], &[x], &[accepted], checked);
    }

    /// What it has written and keeps.
    fn written(&self) -> Written {
        let (t, wide) = (T.size_bytes(), DType::F32.size_bytes());
        let mut state = vec![bytes_of(self.window.tensor(0), HEAD * t)];
        match &self.kept {
            Some(Kept::Pooled(p)) => {
                state.extend([0, 1].map(|at| bytes_of(p.raw_of(at), HEAD * wide)));
                state.extend(
                    [(0, HEAD), (1, KEY)].map(|(at, width)| bytes_of(p.pooled_of(at), width * t)),
                );
            }
            Some(Kept::Rows(r)) => {
                state.extend(
                    [(0, HEAD), (1, KEY)].map(|(at, width)| bytes_of(r.tensor(at), width * t)),
                );
            }
            None => {}
        }
        (self.rows.iter().map(|v| v.to_bits()).collect(), state)
    }
}

/// Writes a step of each of `writers`, all of one layer, packed in one: rows `xs[i]` of writer `i` at its place, of which it keeps
/// the first `accepted[i]`, as a check does if `checked`.
fn step_all(writers: &mut [&mut Writer], xs: &[&[f32]], accepted: &[usize], checked: bool) {
    let backend = Backend::new();
    let layer = writers[0].layer;
    let ratio = RATIOS[layer];
    let layer_weights = weights(&fixtures().file("model"), layer);
    let (written, freqs) = (params(ratio), frequencies(ratio));
    let places: Vec<Place> = (writers.iter().zip(xs))
        .map(|(writer, x)| Place {
            start: writer.rows.len() / HEAD,
            rows: x.len() / HIDDEN,
        })
        .collect();
    let bytes = xs
        .iter()
        .flat_map(|x| x.iter())
        .flat_map(|&v| bf16::from_f32(v).to_le_bytes());
    let x = Buffer::from_bytes(bytes.collect());
    let queue = backend.new_queue().unwrap();
    let mut batch = queue.batch();
    let window_weights = (&layer_weights.window, &freqs);
    let (steps, rows) = window_step(
        writers,
        &places,
        (&x, &mut batch),
        (&written, window_weights),
        checked,
    );
    let kept: Vec<_> = writers
        .iter_mut()
        .map(|writer| writer.kept.take())
        .collect();
    let (pooled, plain) = source_state(ratio);
    let source = layer_weights.source.as_ref().map(|source| (source, &freqs));
    let done = |batch| queue.commit(batch).wait_host().unwrap();
    let next: Vec<Option<Kept>> = match &kept[0] {
        Some(Kept::Pooled(_)) => {
            let kept = kept.into_iter().map(|k| match k {
                Some(Kept::Pooled(k)) => k,
                _ => unreachable!("one layer"),
            });
            let write = |held: &mut [Held<'_, Backend, Pooled>]| {
                compress_pooled::<Backend, BlockFloat>(
                    &backend,
                    &mut batch,
                    &written,
                    source.unwrap(),
                    &x,
                    held,
                )
                .unwrap();
                done(batch);
            };
            let next = source_step(
                pooled.as_ref().unwrap(),
                kept.collect(),
                &places,
                (accepted, checked),
                write,
            );
            next.into_iter().map(|k| Some(Kept::Pooled(k))).collect()
        }
        Some(Kept::Rows(_)) => {
            let kept = kept.into_iter().map(|k| match k {
                Some(Kept::Rows(k)) => k,
                _ => unreachable!("one layer"),
            });
            let write = |held: &mut [Held<'_, Backend, Rows>]| {
                compress_rows::<Backend, BlockFloat>(
                    &backend,
                    &mut batch,
                    &written,
                    source.unwrap(),
                    &x,
                    held,
                )
                .unwrap();
                done(batch);
            };
            let next = source_step(
                plain.as_ref().unwrap(),
                kept.collect(),
                &places,
                (accepted, checked),
                write,
            );
            next.into_iter().map(|k| Some(Kept::Rows(k))).collect()
        }
        None => {
            done(batch);
            places.iter().map(|_| None).collect()
        }
    };
    keep_all(writers, next, steps, (&rows, &places, accepted));
}

/// Keeps each of `writers`' window rows of `rows` and step, and its source's state `next`, of its first `accepted` rows.
fn keep_all(
    writers: &mut [&mut Writer],
    next: Vec<Option<Kept>>,
    steps: Vec<<Rows as State<Backend>>::Step>,
    (rows, places, accepted): (&Buffer, &[Place], &[usize]),
) {
    let (backend, wp) = (Backend::new(), window_params());
    let mut first = 0;
    let each = writers
        .iter_mut()
        .zip(next)
        .zip(steps)
        .zip(places.iter().zip(accepted));
    for (((writer, next), step), (&at, &accepted)) in each {
        writer.kept = next;
        writer.rows.extend(rows_of(rows, first, accepted, HEAD));
        let window = std::mem::replace(&mut writer.window, Rows::empty(&backend, &wp).unwrap());
        writer.window = Rows::kept(&backend, &wp, window, step, at, accepted);
        first += at.rows;
    }
}

/// The window's step of each of `writers` at `places`, staged as a check does if `checked`, written from rows `x`; and the rows of all.
fn window_step(
    writers: &[&mut Writer],
    places: &[Place],
    (x, batch): (&Buffer, &mut <Backend as rheon_core::Backend>::Batch),
    (written, weights): (&WriteParams, (&WindowWeights<Matrix, Backend>, &Buffer)),
    checked: bool,
) -> (Vec<<Rows as State<Backend>>::Step>, Buffer) {
    let wp = window_params();
    let mut steps: Vec<_> = (writers.iter().zip(places))
        .map(|(writer, &at)| stage::<Rows>(&wp, &writer.window, at, checked))
        .collect();
    let mut held: Vec<Held<'_, Backend, Rows>> = (writers.iter().zip(&mut steps).zip(places))
        .map(|((writer, step), &at)| Held {
            params: &wp,
            kept: &writer.window,
            step: Access::Write(step),
            at,
        })
        .collect();
    let rows =
        window::<Backend, BlockFloat>(&Backend::new(), batch, written, weights, x, &mut held)
            .unwrap();
    drop(held);
    (steps, rows)
}

/// A source's step of each sequence of state `S`, staged at `places` as a check does if `checked`, written by `write`, then each
/// sequence's first `accepted` kept.
fn source_step<S: State<Backend>>(
    params: &S::Params,
    kept: Vec<S::Kept>,
    places: &[Place],
    (accepted, checked): (&[usize], bool),
    write: impl FnOnce(&mut [Held<'_, Backend, S>]),
) -> Vec<S::Kept> {
    let mut own: Vec<_> = (kept.iter().zip(places))
        .map(|(kept, &at)| stage::<S>(params, kept, at, checked))
        .collect();
    let mut held: Vec<Held<'_, Backend, S>> = (kept.iter().zip(&mut own).zip(places))
        .map(|((kept, step), &at)| Held {
            params,
            kept,
            step: Access::Write(step),
            at,
        })
        .collect();
    write(&mut held);
    drop(held);
    let backend = Backend::new();
    (kept.into_iter().zip(own).zip(places).zip(accepted))
        .map(|(((kept, step), &at), &accepted)| S::kept(&backend, params, kept, step, at, accepted))
        .collect()
}

/// A layer's writes of the steps `cuts` make of its inputs, each kept whole.
fn run(layer: usize, cuts: &[usize]) -> Writer {
    let x = inputs(layer);
    let mut writer = Writer::new(layer);
    let mut start = 0;
    for &end in cuts {
        writer.step(&x[start * HIDDEN..end * HIDDEN], end - start, false);
        start = end;
    }
    writer
}

/// The entries and keys a source keeps, as `f32`.
fn kept_of(kept: &Kept) -> (Vec<f32>, Vec<f32>) {
    let read = |rows: Vec<CacheRows<'_, Backend>>, width: usize| -> Vec<f32> {
        rows.into_iter()
            .flat_map(|r| rows_of(r.buffer, r.start, r.rows, width))
            .collect()
    };
    match kept {
        Kept::Pooled(p) => (
            read(p.pooled_of(0).collect(), HEAD),
            read(p.pooled_of(1).collect(), KEY),
        ),
        Kept::Rows(r) => (
            read(r.tensor(0).collect(), HEAD),
            read(r.tensor(1).collect(), KEY),
        ),
    }
}

/// How many of `got` differ from `want`, and the largest difference relative to `want`'s largest.
fn differ(got: &[f32], want: &[f32]) -> (usize, f32) {
    assert_eq!(got.len(), want.len());
    let top = want
        .iter()
        .fold(0f32, |m, v| m.max(v.abs()))
        .max(f32::MIN_POSITIVE);
    let count = got
        .iter()
        .zip(want)
        .filter(|(g, w)| g.to_bits() != w.to_bits())
        .count();
    let largest = got
        .iter()
        .zip(want)
        .map(|(g, w)| (g - w).abs() / top)
        .fold(0f32, f32::max);
    (count, largest)
}

#[test]
fn each_layers_writes_are_the_authors_to_the_bit() {
    let r = fixtures().file("model_run");
    let cuts = authors_cuts();
    for layer in 0..RATIOS.len() {
        let writer = run(layer, &cuts);
        let (window, kept) = (&writer.rows, writer.kept.as_ref().map(kept_of));
        let want = values::floats(
            T,
            r.require(&format!("layers.{layer}.window"))
                .unwrap()
                .bytes(),
        );
        assert_eq!(differ(window, &want), (0, 0.0), "layer {layer}'s window");
        let want = |what: &str| {
            values::floats(
                T,
                r.require(&format!("layers.{layer}.{what}"))
                    .unwrap()
                    .bytes(),
            )
        };
        match kept {
            Some((entries, keys)) => {
                assert_eq!(
                    differ(&entries, &want("entries")),
                    (0, 0.0),
                    "layer {layer}'s entries"
                );
                assert_eq!(
                    differ(&keys, &want("keys")),
                    (0, 0.0),
                    "layer {layer}'s keys"
                );
            }
            None => assert!(
                r.require(&format!("layers.{layer}.entries")).is_err(),
                "{layer}"
            ),
        }
    }
}

/// The sources and a layer of the window only.
const SOURCES: [usize; 4] = [0, 2, 4, 6];

#[test]
fn a_prompt_cut_inside_groups_writes_the_bytes_of_the_whole() {
    let whole = authors_cuts();
    for layer in SOURCES {
        let want = run(layer, &whole).written();
        for cuts in [[1, 4, 9, 23].as_slice(), &[3, 7, 11, 22, 23], &[2, 5, 23]] {
            let mut all = cuts.to_vec();
            all.extend(&whole[1..]);
            assert_eq!(run(layer, &all).written(), want, "layer {layer}, {cuts:?}");
        }
    }
}

#[test]
fn a_check_kept_in_part_continues_as_a_replay_of_what_it_kept() {
    let tokens = authors_cuts().last().copied().unwrap();
    for layer in SOURCES {
        let x = inputs(layer);
        for kept in 0..=4 {
            // A check of 4 rows after a prompt of 9, its first `kept` kept, then the rest a row at a time.
            let mut checked = Writer::new(layer);
            checked.step(&x[..9 * HIDDEN], 9, false);
            checked.step(&x[9 * HIDDEN..13 * HIDDEN], kept, true);
            let mut replayed = Writer::new(layer);
            replayed.step(&x[..(9 + kept) * HIDDEN], 9 + kept, false);
            for row in 9 + kept..tokens {
                for writer in [&mut checked, &mut replayed] {
                    writer.step(&x[row * HIDDEN..(row + 1) * HIDDEN], 1, false);
                }
            }
            assert_eq!(
                checked.written(),
                replayed.written(),
                "layer {layer}, {kept} kept"
            );
        }
    }
}

#[test]
fn branches_from_inside_a_group_continue_as_replays_of_their_own_rows() {
    for layer in SOURCES {
        let (own, other) = (inputs(layer), inputs(9));
        // A trunk of 9 rows, inside a group of 2; then each branch its own rows.
        let mut trunk = Writer::new(layer);
        trunk.step(&own[..9 * HIDDEN], 9, false);
        for rows in [&own, &other] {
            let mut branch = trunk.clone();
            let mut replayed = Writer::new(layer);
            replayed.step(&own[..9 * HIDDEN], 9, false);
            for row in 9..16 {
                let x = &rows[row * HIDDEN..(row + 1) * HIDDEN];
                branch.step(x, 1, false);
                replayed.step(x, 1, false);
            }
            assert_eq!(branch.written(), replayed.written(), "layer {layer}");
        }
    }
}

#[test]
fn a_state_of_several_tensors_is_written_each_never_by_its_first() {
    let b = Backend::new();
    let params = source_state(2).0.unwrap();
    let kept = Pooled::empty(&b, &params).unwrap();
    let at = Place { start: 0, rows: 2 };
    let mut own = Pooled::stage(&b, &params, &kept, at).unwrap();
    let mut held: Held<'_, Backend, Pooled> = Held {
        params: &params,
        kept: &kept,
        step: Access::Write(&mut own),
        at,
    };
    let queue = b.new_queue().unwrap();
    let mut batch = queue.batch();
    assert_matches!(held.write(&b, &mut batch), Err(Error::InvalidConfig(_)));
    let (raw, pooled) = held.write_each(&b, &mut batch).unwrap();
    assert_eq!((raw.len(), pooled.map(|p| p.len())), (2, Some(2)));
}

#[test]
fn sequences_of_other_places_and_lengths_in_one_step_write_what_each_alone_does() {
    // Each sequence's rows before the step, then in it: one that completes no group beside ones that complete several, at odd
    // and even places.
    let cases = [(2, 1), (0, 6), (5, 4), (8, 0), (1, 2)];
    for layer in SOURCES {
        let rows: Vec<Vec<f32>> = [layer, 9, 1, 3, 5].iter().map(|&at| inputs(at)).collect();
        let mut packed: Vec<Writer> = cases.iter().map(|_| Writer::new(layer)).collect();
        let mut alone = packed.clone();
        for ((writer, single), (x, &(before, _))) in packed
            .iter_mut()
            .zip(&mut alone)
            .zip(rows.iter().zip(&cases))
        {
            let prefix = &x[..before * HIDDEN];
            writer.step(prefix, before, false);
            single.step(prefix, before, false);
        }
        let steps: Vec<&[f32]> = (rows.iter().zip(&cases))
            .map(|(x, &(before, n))| &x[before * HIDDEN..(before + n) * HIDDEN])
            .collect();
        let counts: Vec<usize> = cases.iter().map(|&(_, n)| n).collect();
        step_all(
            &mut packed.iter_mut().collect::<Vec<_>>(),
            &steps,
            &counts,
            false,
        );
        for ((writer, single), x) in packed.iter().zip(&mut alone).zip(&steps) {
            single.step(x, x.len() / HIDDEN, false);
            assert_eq!(writer.written(), single.written(), "layer {layer}");
        }
    }
}

#[test]
fn a_partial_keep_keeps_the_bytes_of_a_replay_of_what_it_kept() {
    for layer in SOURCES {
        let x = inputs(layer);
        for (before, kept) in [(9, 0), (9, 1), (9, 2), (8, 3), (7, 4)] {
            let mut checked = Writer::new(layer);
            checked.step(&x[..before * HIDDEN], before, false);
            checked.step(&x[before * HIDDEN..(before + 4) * HIDDEN], kept, true);
            let mut replayed = Writer::new(layer);
            replayed.step(&x[..(before + kept) * HIDDEN], before + kept, false);
            assert_eq!(
                checked.written(),
                replayed.written(),
                "layer {layer}, {before} then {kept}"
            );
        }
    }
}

/// What `write` gives of a step of two rows, the first of a sequence, of a state of `S` made by `params`, written from layer
/// `layer`'s inputs with its weights and `written`.
fn write_with<S: State<Backend>, R>(
    params: &S::Params,
    write: impl FnOnce(
        &Backend,
        &mut <Backend as rheon_core::Backend>::Batch,
        &Buffer,
        &mut [Held<'_, Backend, S>],
    ) -> rheon_core::Result<R>,
) -> rheon_core::Result<R> {
    let b = Backend::new();
    let kept = S::empty(&b, params)?;
    let at = Place { start: 0, rows: 2 };
    let mut own = stage::<S>(params, &kept, at, false);
    let mut held = [Held {
        params,
        kept: &kept,
        step: Access::Write(&mut own),
        at,
    }];
    let x: Vec<u8> = inputs(2)[..2 * HIDDEN]
        .iter()
        .flat_map(|&v| bf16::from_f32(v).to_le_bytes())
        .collect();
    let queue = b.new_queue()?;
    let mut batch = queue.batch();
    write(&b, &mut batch, &Buffer::from_bytes(x), &mut held)
}

#[test]
fn writes_into_states_of_other_tensors_or_groups_are_refused() {
    let f = fixtures().file("model");
    let (two, one) = (weights(&f, 2), weights(&f, 6));
    let freqs = frequencies(2);
    // A window of two tensors.
    let mut wide = window_params();
    wide.tensors.push(wide.tensors[0]);
    let windowed = write_with::<Rows, _>(&wide, |b, batch, x, held| {
        window::<Backend, BlockFloat>(b, batch, &params(2), (&two.window, &freqs), x, held)
    });
    assert_matches!(windowed, Err(Error::InvalidConfig(_)));
    // Groups of four rows for a ratio of two.
    let raw = RowTensor {
        dtype: DType::F32,
        width: HEAD,
    };
    let made = vec![
        RowTensor {
            dtype: T,
            width: HEAD,
        },
        RowTensor {
            dtype: T,
            width: KEY,
        },
    ];
    let fours = PooledParams::of(vec![raw, raw], made, NonZeroUsize::new(4).unwrap());
    let pooled = write_with::<Pooled, _>(&fours, |b, batch, x, held| {
        compress_pooled::<Backend, BlockFloat>(
            b,
            batch,
            &params(2),
            (two.source.as_ref().unwrap(), &freqs),
            x,
            held,
        )
    });
    assert_matches!(pooled, Err(Error::InvalidConfig(_)));
    // A row each, for groups of two.
    let rows = source_state(1).1.unwrap();
    let each = write_with::<Rows, _>(&rows, |b, batch, x, held| {
        compress_rows::<Backend, BlockFloat>(
            b,
            batch,
            &params(2),
            (one.source.as_ref().unwrap(), &freqs),
            x,
            held,
        )
    });
    assert_matches!(each, Err(Error::InvalidConfig(_)));
    // And each as it should be, written.
    let fit = write_with::<Rows, _>(&window_params(), |b, batch, x, held| {
        window::<Backend, BlockFloat>(b, batch, &params(2), (&two.window, &freqs), x, held)
    });
    assert!(fit.is_ok());
}
