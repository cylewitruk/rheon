//! Qwen4's attention layer, with its index, against its authors' public code: `fixtures/generate_attention.py` records that. And the
//! layer in pieces against the whole.

use std::{assert_matches, ops::Range, path::Path, slice, sync::Arc};

use rheon_backend_cpu::{Backend, Buffer, Matrix};
use rheon_core::{
    Backend as _, Completion as _, DType, Dense, Error, Queue as _, Result, TensorDesc,
    TensorSource as _, TensorView, WeightArithmetic, ir::StepShape,
};
use rheon_layers::{
    attn::{
        AttendParams, BlockOrder, CacheRows, Channels, Pairs, PoolKeys as _, PooledIndex,
        Rotate as _, RotateParams, Softmax, Span, UNPICKED,
    },
    base::{Loader, NoTerm, NormParams, Product, RmsNormOnce as _},
};
use rheon_mixers::{
    Attention, AttentionParams, AttentionTerms, AttentionWeights, GatedGrouped,
    GatedGroupedWeights, Grouped, GroupedWeights, Indexed, IndexedParams, IndexedRows,
    IndexedWeights, PartialRotary, Passed, RmsHeads, RmsHeadsWeights, TokenMixer, pick_places,
};
use rheon_states::{Access, Held, Place, State};
use rheon_testing::values::bits;
use rheon_weights_safetensors::Safetensors;

type Layer = Attention<GatedGrouped, Indexed, Softmax, RmsHeads, PartialRotary>;
type Params = <Layer as TokenMixer<Backend, Dense>>::Params;
type Weights = <Layer as TokenMixer<Backend, Dense>>::Weights;
type Kept = <<Layer as TokenMixer<Backend, Dense>>::State as State<Backend>>::Kept;
type StateParams = <<Layer as TokenMixer<Backend, Dense>>::State as State<Backend>>::Params;

const ROWS: usize = 27;
const HIDDEN: usize = 24;
const HEADS: usize = 4;
const HEAD: usize = 16;

/// A case of the fixture, in one type.
struct Case {
    file: Safetensors<Vec<u8>>,
    key: String,
    dtype: DType,
}

impl Case {
    fn new((name, dtype): (&str, DType)) -> Self {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/reference_attention.safetensors");
        Self {
            file: Safetensors::read(&path).unwrap(),
            key: format!("attention.{name}"),
            dtype,
        }
    }

    fn view(&self, name: &str) -> TensorView<'_> {
        self.file.require(&format!("{}.{name}", self.key)).unwrap()
    }

    fn floats(&self, name: &str) -> Vec<f32> {
        self.view(name).to_f32s().unwrap()
    }

    /// Rows `rows` of matrix `name`, `[rows, cols]`.
    fn matrix(
        &self,
        name: &str,
        shape: [usize; 2],
        rows: Range<usize>,
    ) -> Product<Matrix, Backend> {
        self.gathered(name, shape, slice::from_ref(&rows))
    }

    /// Rows `ranges` of matrix `name`, `[rows, cols]`, one after another, through the loader that models use.
    fn gathered(
        &self,
        name: &str,
        shape: [usize; 2],
        ranges: &[Range<usize>],
    ) -> Product<Matrix, Backend> {
        let loader = Loader {
            backend: &Backend::new(),
            format: &Dense,
            source: &self.file,
        };
        let name = format!("{}.{name}", self.key);
        let matrix = loader.rows(&name, shape, ranges).unwrap();
        Product { matrix, bias: None }
    }

    fn f32s(&self, name: &str) -> Buffer {
        Buffer::from_f32s(&self.floats(name))
    }

    /// Rows `rows` of `x`, in the case's type.
    fn rows(&self, rows: Range<usize>) -> Buffer {
        let row = HIDDEN * self.dtype.size_bytes();
        Buffer::from_bytes(self.view("x").bytes()[rows.start * row..rows.end * row].to_vec())
    }
}

const INDEX: IndexedParams = IndexedParams {
    index: PooledIndex {
        heads: 3,
        dim: 12,
        topk: 8,
        block: 4,
        tail: true,
    },
    rotated: 8,
    eps: 1e-6,
};

fn layer(case: &Case, topk: usize) -> (Params, Weights, StateParams) {
    let t = case.dtype;
    let attend = AttendParams {
        dtype: t,
        heads: HEADS,
        key_heads: 2,
        key: HEAD,
        value: HEAD,
        scale: 0.25,
    };
    let params = AttentionParams {
        hidden: HIDDEN,
        attend,
        reading: IndexedParams {
            index: PooledIndex {
                topk,
                ..INDEX.index
            },
            ..INDEX
        },
        combine: (),
        norms: 1e-6,
        rotation: 8,
        shift: 0,
    };
    // Each head's queries, then its gates.
    let halves = |half| -> Vec<Range<usize>> {
        let head = |h| (2 * h + half) * HEAD..(2 * h + half + 1) * HEAD;
        (0..HEADS).map(head).collect()
    };
    let q = [2 * HEADS * HEAD, HIDDEN];
    let i = &INDEX.index;
    let index = [(i.heads + 1) * i.dim, HIDDEN];
    let table = Arc::new(case.f32s("frequencies"));
    let weights = AttentionWeights {
        keys: GatedGroupedWeights {
            grouped: GroupedWeights {
                queries: case.gathered("q_proj", q, &halves(0)),
                keyed: Some(
                    ["k_proj", "v_proj"]
                        .map(|name| case.matrix(name, [2 * HEAD, HIDDEN], 0..2 * HEAD)),
                ),
                output: case.matrix("o_proj", [HIDDEN, HEADS * HEAD], 0..HIDDEN),
            },
            gates: case.gathered("q_proj", q, &halves(1)),
        },
        reading: IndexedWeights {
            queries: case.matrix("index_qk_proj", index, 0..i.heads * i.dim),
            key: case.matrix(
                "index_qk_proj",
                index,
                i.heads * i.dim..(i.heads + 1) * i.dim,
            ),
            q_norm: case.f32s("index_q_norm"),
            k_norm: case.f32s("index_k_norm"),
            frequencies: Arc::clone(&table),
        },
        combine: (),
        norms: RmsHeadsWeights {
            queries: case.f32s("q_norm"),
            keys: case.f32s("k_norm"),
        },
        rotation: table,
    };
    let state = (
        Grouped::state(&attend, None).unwrap(),
        Indexed::state(t, &INDEX).unwrap(),
    );
    (params, weights, state)
}

type LayerState = <Layer as TokenMixer<Backend, Dense>>::State;

/// The layer's output for every row, each reading `topk` rows of blocks at most, run in steps that begin at `cuts`.
fn run(case: &Case, topk: usize, cuts: &[usize]) -> Result<Vec<f32>> {
    run_with(case, topk, (cuts, ROWS), |_| {})
}

/// As [`run`], of the first `rows` rows, its weights changed by `change`.
fn run_with(
    case: &Case,
    topk: usize,
    (cuts, rows): (&[usize], usize),
    change: impl FnOnce(&mut Weights),
) -> Result<Vec<f32>> {
    let (params, mut weights, state) = layer(case, topk);
    change(&mut weights);
    let b = Backend::new();
    <Layer as TokenMixer<Backend, Dense>>::check(
        &params,
        &weights,
        &[(&state, rheon_core::ir::Effect::Writes)],
        rheon_core::ir::Passing::NONE,
    )?;
    let mut kept: Kept = LayerState::empty(&b, &state)?;
    let ends = cuts.iter().copied().chain([rows]);
    let mut all = Vec::new();
    for (start, end) in [0].into_iter().chain(cuts.iter().copied()).zip(ends) {
        let at = Place {
            start,
            rows: end - start,
        };
        let mut step = LayerState::stage(&b, &state, &kept, at)?;
        let mut out = b.alloc(&TensorDesc::new(case.dtype, [at.rows, HIDDEN]))?;
        let queue = b.new_queue()?;
        let mut batch = queue.batch();
        let held = vec![Held {
            params: &state,
            kept: &kept,
            step: Access::Write(&mut step),
            at,
        }];
        let shape = StepShape::Prefill { tokens: at.rows };
        <Layer as TokenMixer<Backend, Dense>>::encode::<NoTerm>(
            &b,
            &mut batch,
            &params,
            (&weights, &AttentionTerms::default(), None),
            shape,
            &case.rows(start..end),
            &mut [held],
            &mut Passed::none(),
            &mut out,
        )?;
        queue.commit(batch).wait_host()?;
        all.extend(read(case.dtype, &out));
        kept = LayerState::kept(&b, &state, kept, step, at, at.rows);
    }
    Ok(all)
}

fn read(t: DType, buffer: &Buffer) -> Vec<f32> {
    let bytes = buffer.to_bytes();
    let view = TensorView::new(TensorDesc::new(t, [bytes.len() / t.size_bytes()]), &bytes).unwrap();
    view.to_f32s().unwrap()
}

const TYPES: [(&str, DType); 2] = [("float32", DType::F32), ("bfloat16", DType::BF16)];

/// The step between `v`, which is normal, and the next value of type `t` above it.
fn step_of(t: DType, v: f32) -> f32 {
    let mantissa = if t == DType::BF16 { 7 } else { 23 };
    let exponent = (v.to_bits() >> 23) & 0xff;
    f32::from_bits(exponent.saturating_sub(mantissa) << 23)
}

#[test]
fn the_layer_is_the_authors() {
    for t in TYPES {
        let case = Case::new(t);
        let (ours, theirs) = (
            run(&case, INDEX.index.topk, &[]).unwrap(),
            case.floats("out"),
        );
        for values in [&ours, &theirs] {
            assert_eq!(values.len(), ROWS * HIDDEN, "{t:?}");
            assert!(values.iter().all(|v| v.is_finite()), "{t:?}");
        }
        // Steps of `T` at each row's largest value: their products sum in other orders, and their softmax's weights are rounded to `T`
        // before the values, which rheon's aren't.
        let steps = if t.1 == DType::BF16 { 2.0 } else { 8.0 };
        let rows = ours
            .as_chunks::<HIDDEN>()
            .0
            .iter()
            .zip(theirs.as_chunks::<HIDDEN>().0);
        for (place, (a, b)) in rows.enumerate() {
            let step = step_of(t.1, b.iter().fold(0.0_f32, |m, v| m.max(v.abs())));
            let far = a
                .iter()
                .zip(b)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f32::max);
            assert!(far <= steps * step, "{t:?} {place}: {a:?} {b:?}");
        }
        // Reading every block, rows that see more than they would read are no longer the authors'.
        let all = run(&case, 64, &[]).unwrap();
        let apart = (all.iter().zip(&theirs))
            .filter(|(a, b)| (*a - *b).abs() > 0.1)
            .count();
        assert!(apart > 0, "{t:?}");
    }
}

#[test]
fn the_layer_in_pieces_is_the_whole() {
    for t in TYPES {
        let case = Case::new(t);
        let whole = run(&case, INDEX.index.topk, &[]).unwrap();
        let each: Vec<usize> = (1..ROWS).collect();
        for cuts in [&[5, 13, 18][..], &[4, 8, 9], &each] {
            let pieces = run(&case, INDEX.index.topk, cuts).unwrap();
            assert_eq!(bits(&pieces), bits(&whole), "{t:?} {cuts:?}");
        }
    }
}

#[test]
fn a_step_whose_rows_see_no_more_blocks_than_they_keep_asks_nothing_of_the_index() {
    // Rows through place 10 see at most the two blocks they keep; the row at 11 sees three.
    let fits = 11;
    let i = &INDEX.index;
    assert!(!i.ranks(fits - 1, BlockOrder::ByPlace) && i.ranks(fits, BlockOrder::ByPlace));
    for t in TYPES {
        let case = Case::new(t);
        let whole = run(&case, i.topk, &[]).unwrap();
        // Index queries twice as wide as the index's, which any use of them refuses.
        let wrong = |weights: &mut Weights| {
            weights.reading.queries =
                case.matrix("q_proj", [2 * HEADS * HEAD, HIDDEN], 0..2 * i.heads * i.dim);
        };

        // A step of the rows that fit, with the wrong index queries, then the rest: the bytes of the whole, which picks.
        let fitted = run_with(&case, i.topk, (&[], fits), wrong).unwrap();
        assert_eq!(bits(&fitted), bits(&whole[..fits * HIDDEN]), "{t:?}");
        let pieces = run(&case, i.topk, &[fits]).unwrap();
        assert_eq!(bits(&pieces), bits(&whole), "{t:?}");

        // A step whose last row ranks uses them.
        let refused = run_with(&case, i.topk, (&[], fits + 1), wrong);
        assert_matches!(refused, Err(Error::Mismatch(_)), "{t:?}");
    }
}

#[test]
fn the_index_picks_what_the_authors_index_picks() {
    for t in TYPES {
        let case = Case::new(t);
        let (_, weights, _) = layer(&case, INDEX.index.topk);
        let (i, dt) = (&INDEX.index, t.1);
        let index = &weights.reading;
        let x = case.rows(0..ROWS);
        let rows = |heads| TensorDesc::new(dt, [ROWS, heads * i.dim]);
        let (mut asked, mut raw) = (empty(&rows(i.heads)), empty(&rows(1)));
        let (mut means, blocks) = (empty(&i.keys(dt, ROWS / i.block)), ROWS / i.block);
        let b = Backend::new();
        let queue = b.new_queue().unwrap();
        let mut batch = queue.batch();
        // As `Indexed` does: queries normed and turned at their places; means of blocks normed and turned at their first.
        let turned = |batch: &mut _, x: &Buffer, weight, (rows, heads), (start, stride)| {
            let norm = NormParams {
                dtype: dt,
                width: i.dim,
                eps: INDEX.eps,
            };
            let desc = TensorDesc::new(dt, [rows, heads * i.dim]);
            let (mut normed, mut out) = (empty(&desc), empty(&desc));
            b.rms_norm_once(batch, &norm, Some(weight), x, &mut normed)
                .unwrap();
            let sizes = RotateParams {
                dtype: dt,
                heads,
                dim: i.dim,
                rotated: INDEX.rotated,
                stride,
                channels: Channels::First,
                pairs: Pairs::Halves,
            };
            let spans = [Span { start, rows }];
            b.rotate(batch, &sizes, &index.frequencies, &spans, &normed, &mut out)
                .unwrap();
            out
        };
        let stored = WeightArithmetic::Stored;
        index
            .queries
            .encode::<Dense>(&b, &mut batch, dt, stored, &x, &mut asked)
            .unwrap();
        index
            .key
            .encode::<Dense>(&b, &mut batch, dt, stored, &x, &mut raw)
            .unwrap();
        let asked = turned(&mut batch, &asked, &index.q_norm, (ROWS, i.heads), (0, 1));
        let all = [CacheRows {
            buffer: &raw,
            start: 0,
            rows: ROWS,
        }];
        b.pool_keys(&mut batch, dt, i, &[&all], &mut means).unwrap();
        let pooled = turned(&mut batch, &means, &index.k_norm, (blocks, 1), (0, i.block));
        let sequences = [IndexedRows {
            span: Span {
                start: 0,
                rows: ROWS,
            },
            pooled: vec![vec![CacheRows {
                buffer: &pooled,
                start: 0,
                rows: blocks,
            }]],
        }];
        let picks = pick_places(&b, &mut batch, dt, i, &asked, &sequences).unwrap();
        queue.commit(batch).wait_host().unwrap();
        let words = |bytes: &[u8]| -> Vec<u32> {
            bytes
                .as_chunks()
                .0
                .iter()
                .map(|&w| u32::from_le_bytes(w))
                .collect()
        };
        let (picked, mask) = (words(&picks.to_bytes()), words(case.view("mask").bytes()));
        assert_eq!(case.view("mask").desc().shape, [ROWS, ROWS], "{t:?}");
        assert_eq!(picked.len(), ROWS * i.picks(), "{t:?}");
        for (place, (picked, row)) in picked
            .chunks_exact(i.picks())
            .zip(mask.as_chunks::<ROWS>().0)
            .enumerate()
        {
            let ours: Vec<u32> = picked.iter().copied().filter(|&p| p != UNPICKED).collect();
            let theirs: Vec<u32> = (0..ROWS)
                .filter(|&p| row[p] == 1)
                .map(|p| u32::try_from(p).unwrap())
                .collect();
            assert_eq!(ours, theirs, "{t:?} {place}");
        }
    }
}

fn empty(desc: &TensorDesc) -> Buffer {
    Backend::new().alloc(desc).unwrap()
}
