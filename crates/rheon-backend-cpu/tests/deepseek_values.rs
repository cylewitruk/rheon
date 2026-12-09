//! Arithmetic values of residuals, experts and the head that DeepSeek-V4.1 uses, against its public code
//! (`fixtures/generate_deepseek.py`): hyper-connections whose input reads the previous sublayer's `pre`, mixes projected from the raw
//! streams, norms and write-back rounded once and the head's rows by the last `pre`; experts that weigh their activations and are
//! added in `f32` with a shared expert; the head's logits in `f32`.

mod common;

use std::{path::Path, sync::Arc};

use common::{bf16_steps, buffer, empty, read, run};
use half::bf16;
use rheon_backend_cpu::{Backend, Buffer};
use rheon_core::{
    CombineOrder, DType, Dense, DenseLayout, DenseMatrix, PickId, Picks, Priority,
    RecordArithmetic, RecordLayout, RouteRow, Routing, TensorDesc, TensorSource as _, TensorView,
    WeightArithmetic, ir::Mix,
};
use rheon_experts::{MemoryReader, OnDemand};
use rheon_layers_base::{KeptTensor, Linear};
use rheon_layers_embed::{NGramHash, NGramIds as _, prime_sizes};
use rheon_layers_ffn::{PickWeight, SwigluArithmetic, SwigluParams, SwigluRounding};
use rheon_layers_moe::{
    MoeCombine as _, MoeExperts, PickRows, Sum, Swiglu, pick_order, request, swiglu_shapes,
};
use rheon_layers_residual::{
    HyperArithmetic, HyperConnections, HyperParams, HyperWeights, Merge, MixesFrom, NormRounding,
    PreFrom, Residual, WriteBack,
};
use rheon_weights_safetensors::Safetensors;

fn fixture() -> Safetensors<Vec<u8>> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    Safetensors::read(&dir.join("tests/fixtures/deepseek_pieces.safetensors")).unwrap()
}

fn floats(file: &Safetensors<Vec<u8>>, name: &str) -> Vec<f32> {
    file.require(name).unwrap().to_f32s().unwrap()
}

/// DeepSeek-V4.1's choices.
const DEEPSEEK: HyperArithmetic = HyperArithmetic {
    pre: PreFrom::Previous,
    mixes: MixesFrom::Raw,
    norm: NormRounding::Once,
    write_back: WriteBack::Once,
    merge: Merge::ByPre,
};

/// What a sublayer of `case`'s streams gives with `arithmetic`, after the fixture's previous one or `first`: its input, its own
/// `pre`, the streams after its output, and the head's rows by its `pre`.
fn hyper(
    file: &Safetensors<Vec<u8>>,
    case: &str,
    arithmetic: HyperArithmetic,
    first: bool,
) -> [Vec<f32>; 4] {
    let get = |name: &str| floats(file, &format!("{case}.hc.{name}"));
    let params = HyperParams {
        dtype: DType::BF16,
        hidden: 16,
        streams: 4,
        norm_eps: 1e-20,
        mix_eps: 1e-6,
        rounds: 20,
        arithmetic,
    };
    let weights = HyperWeights {
        norm: buffer(DType::F32, &get("norm")),
        mix: buffer(DType::F32, &get("fn")),
        base: buffer(DType::F32, &get("base")),
        scale: buffer(DType::F32, &get("scale")),
    };
    let rows = 5;
    let streams = buffer(DType::BF16, &get("streams"));
    let unused = || empty(&TensorDesc::new(DType::F32, [rows, 4]));
    let previous = Mix::Buffers(vec![
        unused(),
        unused(),
        buffer(DType::F32, &get("previous")),
    ]);
    let output = buffer(DType::BF16, &get("output"));
    let mut input = empty(&TensorDesc::new(DType::BF16, [rows, 16]));
    let mut next = empty(&TensorDesc::new(DType::BF16, [rows, 4, 16]));
    let mut merged = empty(&TensorDesc::new(DType::BF16, [rows, 16]));
    let mix = run(|b, batch| {
        let mix = Residual::<HyperConnections>::enter(
            b,
            batch,
            &params,
            &weights,
            &streams,
            (!first).then_some(&previous),
            &mut input,
        )?;
        Residual::<HyperConnections>::exit(b, batch, &params, &streams, &output, &mix, &mut next)?;
        let norm = &weights.norm;
        Residual::<HyperConnections>::merge(
            b,
            batch,
            &params,
            norm,
            &streams,
            Some(&mix),
            &mut merged,
        )?;
        Ok(mix)
    });
    let Mix::Buffers(mix) = mix else {
        unreachable!("a hyper-connection's")
    };
    let pre = mix.get(2).map_or_else(Vec::new, Buffer::to_f32s);
    [
        read(DType::BF16, &input),
        pre,
        read(DType::BF16, &next),
        read(DType::BF16, &merged),
    ]
}

/// The distance between `a` and `b` in `f32` steps.
fn f32_steps(a: f32, b: f32) -> u32 {
    a.to_bits().abs_diff(b.to_bits())
}

#[test]
fn hyper_connections_read_the_previous_pre_and_round_once_as_the_reference() {
    let file = fixture();
    // Measured on the accepted implementation and frozen: the rows of `T` are the reference's to the bit on both draws; `pre`, an
    // `f32` of sums added in another order, within 2.4 steps of `f32`.
    let names = ["input", "pre", "next", "merged"];
    for case in ["calibrate", "check"] {
        let got = hyper(&file, case, DEEPSEEK, false);
        for (name, got) in names.iter().zip(&got) {
            let want = floats(&file, &format!("{case}.hc.{name}"));
            if *name == "pre" {
                assert!(
                    got.iter().zip(&want).all(|(g, w)| f32_steps(*g, *w) <= 4),
                    "{case} pre"
                );
            } else {
                assert_eq!(got, &want, "{case} {name}");
            }
        }
        // The first sublayer, with no `pre` before it, takes the first stream.
        let first = &hyper(&file, case, DEEPSEEK, true)[0];
        assert_eq!(
            first,
            &floats(&file, &format!("{case}.hc.first")),
            "{case} first"
        );
        assert_ne!(first, &got[0], "{case} first");
    }
    // Each choice made the other way misses: the mixes from normed streams, the input by its own `pre`, the write-back and the norms
    // rounded twice; the head's rows by their mean.
    let want = |name: &str| floats(&file, &format!("check.hc.{name}"));
    let differs = |arithmetic: HyperArithmetic, at: usize, name: &str| {
        let got = &hyper(&file, "check", arithmetic, false)[at];
        got.iter()
            .zip(&want(name))
            .filter(|(g, w)| bf16_steps(**g, **w) > 0.0)
            .count()
    };
    let other = |change: &dyn Fn(&mut HyperArithmetic)| {
        let mut arithmetic = DEEPSEEK;
        change(&mut arithmetic);
        arithmetic
    };
    // `pre` from normed streams, by more than the bound above.
    let normed = &hyper(
        &file,
        "check",
        other(&|a| a.mixes = MixesFrom::Normed),
        false,
    )[1];
    assert!(
        normed
            .iter()
            .zip(&want("pre"))
            .any(|(g, w)| f32_steps(*g, *w) > 4)
    );
    assert!(differs(other(&|a| a.pre = PreFrom::Own), 0, "input") > 20);
    assert!(differs(other(&|a| a.write_back = WriteBack::Rounded), 2, "next") > 0);
    assert!(differs(other(&|a| a.merge = Merge::Mean), 3, "merged") > 20);
    // The head's last norm, rounded twice, misses on rows where once and twice differ.
    assert!(differs(other(&|a| a.norm = NormRounding::Twice), 3, "merged") > 0);
}

/// The fixture's experts of 32 wide and 16 inner, as `arithmetic` rounds and weighs them, limited at 10.
fn swiglu(arithmetic: SwigluArithmetic) -> SwigluParams {
    SwigluParams {
        dtype: DType::BF16,
        hidden: 32,
        intermediate: 16,
        clamp: Some(10.0),
        stacked: false,
        arithmetic,
    }
}

const WEIGHED: SwigluArithmetic = SwigluArithmetic {
    rounding: SwigluRounding::Once,
    weight: PickWeight::Activation,
};

/// The fixture's route of unequal weights.
fn route(file: &Safetensors<Vec<u8>>) -> Routing {
    let ids = file.require("moe.ids").unwrap();
    let ids: Vec<u16> = (ids.bytes().as_chunks::<4>().0.iter())
        .map(|&b| u16::try_from(i32::from_le_bytes(b)).unwrap())
        .collect();
    let weights = floats(file, "moe.weights");
    let rows = (ids
        .as_chunks::<3>()
        .0
        .iter()
        .zip(weights.as_chunks::<3>().0))
    .map(|(ids, weights)| RouteRow {
        ids: ids.to_vec(),
        weights: weights.to_vec(),
    })
    .collect();
    Routing {
        rows,
        order: CombineOrder::ExpertId,
    }
}

type Store = OnDemand<Backend, MemoryReader>;

/// The fixture's 8 routed experts, and its shared one as expert 8, in `bf16`.
fn store(file: &Safetensors<Vec<u8>>, params: &SwigluParams) -> Store {
    let layout = RecordLayout::new(
        swiglu_shapes(params).map(|[rows, cols]| (rows, cols, DenseLayout::Plain(DType::BF16))),
    )
    .unwrap();
    let record = |name: &str| -> Vec<u8> {
        let parts: Vec<Vec<u8>> = ["w1", "w3", "w2"]
            .iter()
            .map(|m| {
                file.require(&format!("{name}.{m}"))
                    .unwrap()
                    .bytes()
                    .to_vec()
            })
            .collect();
        layout.pack(parts.iter().map(Vec::as_slice)).unwrap()
    };
    let records = (0..9_u16).map(|e| {
        (
            e,
            record(&if e < 8 {
                format!("moe.experts.{e}")
            } else {
                "moe.shared".into()
            }),
        )
    });
    let mut reader = MemoryReader::new();
    reader.add(0, &layout, records).unwrap();
    OnDemand::new(Arc::new(Backend::new()), 9, reader).unwrap()
}

/// What a block of experts with `params` gives.
struct Made {
    /// The block's rows: weighted outputs summed, or outputs added with the shared expert's, as `added`.
    out: Vec<f32>,
    /// The shared expert's rows.
    shared: Vec<f32>,
    /// Each pick's output, in the order of `picks`.
    outputs: Vec<f32>,
    picks: Vec<PickId>,
}

/// The block with `params`, its outputs summed by their weights, or `added` with the shared expert's.
fn moe(file: &Safetensors<Vec<u8>>, params: &SwigluParams, added: bool) -> Made {
    let (route, store, backend) = (route(file), store(file, params), Backend::new());
    let layout = RecordLayout::new(
        swiglu_shapes(params).map(|[rows, cols]| (rows, cols, DenseLayout::Plain(DType::BF16))),
    )
    .unwrap();
    let x = buffer(DType::BF16, &floats(file, "moe.x"));
    let activations = params.activations();
    let rows = route.rows.len();
    // The shared expert, on every row, weighs each by 1.
    let shared_route = Routing {
        rows: (0..rows)
            .map(|_| RouteRow {
                ids: vec![8],
                weights: vec![1.0],
            })
            .collect(),
        order: CombineOrder::ExpertId,
    };
    let experts =
        |route: &Routing| request(&store, 0, &Picks::all(route), Priority::Demand).unwrap();
    let (routed, shared_experts) = (experts(&route), experts(&shared_route));
    let picks = pick_order(&routed);
    let mut outputs = empty(&activations.rows(picks.len()));
    let mut shared = empty(&activations.rows(rows));
    let mut out = empty(&activations.rows(rows));
    let arithmetic = RecordArithmetic::default();
    let queue = rheon_core::Backend::new_queue(&backend).unwrap();
    let mut batch = rheon_core::Queue::batch(&queue);
    MoeExperts::<Swiglu, Dense>::moe_experts(
        &backend,
        &mut batch,
        params,
        &layout,
        &arithmetic,
        &x,
        routed,
        &mut outputs,
    )
    .unwrap();
    MoeExperts::<Swiglu, Dense>::moe_experts(
        &backend,
        &mut batch,
        params,
        &layout,
        &arithmetic,
        &x,
        shared_experts,
        &mut shared,
    )
    .unwrap();
    let parts = [PickRows {
        picks: &picks,
        rows: &outputs,
    }];
    let sum = if added {
        Sum::Added {
            shared: Some(&shared),
        }
    } else {
        Sum::Weighted
    };
    backend
        .moe_combine(&mut batch, &activations, &route, &parts, sum, &mut out)
        .unwrap();
    rheon_core::Completion::wait_host(&rheon_core::Queue::commit(&queue, batch)).unwrap();
    Made {
        out: read(DType::BF16, &out),
        shared: read(DType::BF16, &shared),
        outputs: read(DType::BF16, &outputs),
        picks,
    }
}

#[test]
fn experts_weigh_their_activations_and_add_with_the_shared_one_in_f32_as_the_reference() {
    let file = fixture();
    let Made {
        out: got, shared, ..
    } = moe(&file, &swiglu(WEIGHED), true);
    // Measured on the accepted implementation and frozen: the shared expert's rows and the block's are the reference's to the bit.
    assert_eq!(shared, floats(&file, "moe.shared.y"));
    let want = floats(&file, "moe.y");
    assert_eq!(got, want);
    // Weighing outputs as they are combined, or rounding the activation twice, misses.
    let misses = |got: Vec<f32>| {
        got.iter()
            .zip(&want)
            .filter(|(g, w)| g.to_bits() != w.to_bits())
            .count()
    };
    // Outputs weighed as they are summed in `f32`, with the shared expert's, rounded once.
    let output = SwigluArithmetic {
        weight: PickWeight::Output,
        ..WEIGHED
    };
    let made = moe(&file, &swiglu(output), false);
    let route = route(&file);
    let mut sums = vec![0.0_f32; made.shared.len()];
    for (pick, row) in made.picks.iter().zip(made.outputs.chunks(32)) {
        let weight = route.rows[pick.row].weights[pick.position];
        let sum = &mut sums[pick.row * 32..][..32];
        sum.iter_mut().zip(row).for_each(|(s, o)| *s += weight * o);
    }
    let weighed: Vec<f32> = (sums.iter().zip(&made.shared))
        .map(|(s, shared)| bf16::from_f32(s + shared).to_f32())
        .collect();
    // Measured: 49 of 128 rows' values miss.
    assert!(misses(weighed) > want.len() / 4);
    let twice = SwigluArithmetic {
        rounding: SwigluRounding::Twice,
        ..WEIGHED
    };
    assert!(misses(moe(&file, &swiglu(twice), true).out) > 0);
}

#[test]
fn the_heads_logits_are_f32_sums_of_bf16_rows_and_keep_apart_what_ties_in_bf16() {
    let file = fixture();
    let (x, weight, want) = (
        floats(&file, "head.x"),
        floats(&file, "head.weight"),
        floats(&file, "head.logits"),
    );
    let bytes: Vec<u8> = weight
        .iter()
        .flat_map(|&v| bf16::from_f32(v).to_le_bytes())
        .collect();
    let view = TensorView::new(TensorDesc::new(DType::BF16, [12, 32]), &bytes).unwrap();
    let matrix =
        Linear::<Dense>::matrix(&Backend::new(), &DenseMatrix::new(view).unwrap().into()).unwrap();
    let rows = buffer(DType::BF16, &x);
    let mut out = empty(&TensorDesc::new(DType::F32, [3, 12]));
    let stored = WeightArithmetic::Stored;
    run(|b, batch| {
        Linear::<Dense>::matmul_wide(b, batch, DType::BF16, stored, &matrix, &rows, &mut out)
    });
    let got = read(DType::F32, &out);
    // `f32` sums of the same exact products, added in another order: within the error of adding 32 of them.
    for (at, (g, w)) in got.iter().zip(&want).enumerate() {
        let (row, token) = (at / 12, at % 12);
        let terms = x[row * 32..][..32].iter().zip(&weight[token * 32..][..32]);
        let size: f64 = terms.map(|(x, w)| f64::from((x * w).abs())).sum();
        let bound = 33.0 * 2_f64.powi(-24) * size;
        assert!(
            f64::from((g - w).abs()) <= bound,
            "logit {at}: {g}, not {w} ± {bound}"
        );
    }
    for r in 0..3 {
        let (a, b) = (got[r * 12 + 4], got[r * 12 + 5]);
        assert_eq!(bf16::from_f32(a), bf16::from_f32(b), "row {r} ties in bf16");
        let apart = want[r * 12 + 4] < want[r * 12 + 5];
        assert_eq!(a < b, apart, "row {r} keeps them apart");
    }
}

/// `I64` values, read as their bytes.
fn longs(file: &Safetensors<Vec<u8>>, name: &str) -> Vec<u64> {
    let bytes = file.require_any(name).unwrap().bytes();
    bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|&b| u64::from_le_bytes(b))
        .collect()
}

fn words(file: &Safetensors<Vec<u8>>, name: &str) -> Vec<u32> {
    let bytes = file.require(name).unwrap().bytes();
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&b| u32::from_le_bytes(b))
        .collect()
}

/// The fixture's n-gram ids with `stop`: of its prompt from place 0, then of its last token from the history the prompt kept.
fn ngram_ids(file: &Safetensors<Vec<u8>>, stop: Option<u32>) -> Vec<u32> {
    let hash = NGramHash {
        n: 3,
        tables: 2,
        multipliers: longs(file, "ngram.multipliers"),
        sizes: longs(file, "ngram.sizes"),
        offsets: longs(file, "ngram.offsets"),
        fill: words(file, "ngram.fill")[0],
        stop,
    };
    let tokens = words(file, "ngram.tokens");
    let map = Buffer::from_bytes(
        words(file, "ngram.map")
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect(),
    );
    let mut kept = Buffer::from_bytes(vec![0; 8]);
    let mut ids = Vec::new();
    for (start, rows) in [(0, 8), (8, 1)] {
        let given: Vec<u8> = tokens[start..start + rows]
            .iter()
            .flat_map(|t| t.to_le_bytes())
            .collect();
        let given = Buffer::from_bytes(given);
        let mut next = Buffer::from_bytes(vec![0; 8]);
        let mut out = empty(&TensorDesc::new(DType::U32, [rows, 4]));
        run(|b, batch| {
            let mut sequences = [KeptTensor {
                start,
                rows,
                kept: &kept,
                slot: 0,
                next: &mut next,
                every_row: false,
            }];
            b.ngram_ids(batch, &hash, &given, &mut sequences, Some(&map), &mut out)
        });
        ids.extend(
            out.to_bytes()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&b| u32::from_le_bytes(b)),
        );
        kept = next;
    }
    ids
}

#[test]
fn n_gram_ids_of_mapped_tokens_fill_with_the_pad_and_keep_real_pads_as_history() {
    let file = fixture();
    // Its tables' sizes: the 4 smallest primes from the vocabulary of 101 on.
    assert_eq!(prime_sizes(101, 0, 4).unwrap(), longs(&file, "ngram.sizes"));
    let want = words(&file, "ngram.ids");
    assert_eq!(ngram_ids(&file, None), want);
    // Stopping at the pad, as one token for both would, misses where the prompt holds real ones.
    let pad = words(&file, "ngram.fill")[0];
    let blocked = ngram_ids(&file, Some(pad));
    assert!(blocked.iter().zip(&want).filter(|(s, w)| s != w).count() > 2);
}
