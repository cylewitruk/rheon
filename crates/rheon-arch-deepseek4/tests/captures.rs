//! The made-up DeepSeek-V4.1's index and read on the CPU and on Metal, as recorded before GLM-5's sparse attention moves into the
//! shared ops they use: each layer's picks, candidates, read, heads' values and output, over the authors' steps and a row a step; and the
//! shared index's scores and picks, at its own sizes and at those that Metal scores in lanes rather than tiles. The CPU's hold
//! anywhere; Metal's on the kind of GPU they were recorded on.

mod common;

use std::collections::BTreeMap;

use common::{T, authors_cuts, layers, weighting, whole};
use rheon_arch_deepseek4::{CANDIDATES, Config, HOME, picks_name, records};
use rheon_backend_cpu::Backend as Cpu;
use rheon_core::{
    CacheRows, DType,
    Profile::{self, Native, Replay},
    ReadBack, TensorDesc, TensorView,
};
use rheon_layers::{
    attn::{
        BlockOrder, DotOrder, HeadSum, IndexScores, PickBest, PickParams, ScoreParams, ScoredRows,
    },
    base::load,
};
use rheon_testing::{device, values};
use rheon_weights_safetensors::write;

/// What runs the layers and the index, and reads their buffers back.
trait Runs: layers::Runs + IndexScores + PickBest + ReadBack {}

impl<B: layers::Runs + IndexScores + PickBest + ReadBack> Runs for B {}

/// Named tensors: a type, a shape and bytes each.
type Tensors = BTreeMap<String, (TensorDesc, Vec<u8>)>;

/// Adds `bytes` of `dtype` to `tensors` as `name`, as many values as they hold.
fn add(tensors: &mut Tensors, name: String, dtype: DType, bytes: Vec<u8>) {
    let desc = TensorDesc::new(dtype, [bytes.len() / dtype.size_bytes()]);
    tensors.insert(name, (desc, bytes));
}

/// The number of each value of `c`'s records' spec, by its number there, that these captures were recorded under: each index's picks
/// by its place among the indices, then the candidates.
fn recorded_numbers(c: &Config) -> Vec<usize> {
    let resolved = records(c, HOME).unwrap().resolve().unwrap();
    let indices: Vec<usize> = (0..c.layers.len()).filter(|&l| c.indexes(l)).collect();
    (resolved.values().iter())
        .map(|name| {
            let picks = indices.iter().position(|&l| picks_name(l) == *name);
            picks.unwrap_or_else(|| {
                assert_eq!(name, CANDIDATES);
                indices.len()
            })
        })
        .collect()
}

/// Each layer's attention from its own inputs, over the authors' steps and a row a step: the values it passes on (picks and
/// candidates), what its read gives, its heads' values once those are turned back, and its output.
fn each_layer<B: Runs>(b: &B, profile: Profile, tensors: &mut Tensors) {
    let c = whole::profiled(profile);
    let (rows, numbers) = (whole::tokens().0.len(), recorded_numbers(&c));
    for (name, cuts) in [("authors", authors_cuts()), ("rows", (1..=rows).collect())] {
        let ran = layers::run_layers(b, &c, ("model_run", &cuts), weighting(profile));
        for (value, bytes) in ran.passed {
            let value = numbers[usize::from(value)];
            add(
                tensors,
                format!("layers.{name}.passed.{value}"),
                DType::U8,
                bytes,
            );
        }
        for (layer, read) in ran.reads.iter().enumerate() {
            let read = values::bytes(T, read);
            add(tensors, format!("layers.{name}.{layer}.read"), T, read);
        }
        for (layer, (heads, out)) in ran.outputs.iter().enumerate() {
            let heads = values::bytes(T, heads);
            add(tensors, format!("layers.{name}.{layer}.heads"), T, heads);
            add(
                tensors,
                format!("layers.{name}.{layer}.out"),
                T,
                values::bytes(T, out),
            );
        }
    }
}

/// Sizes of the index's scores, a type, heads and their width: the model's, and those that Metal adds in lanes, as `f32`, heads that
/// aren't a multiple of 8, and widths that aren't one or are wider than its tiles hold.
const SIZES: [(&str, DType, usize, usize); 5] = [
    ("model", DType::BF16, 8, 32),
    ("f32", DType::F32, 8, 32),
    ("heads_9", DType::BF16, 9, 32),
    ("dim_12", DType::BF16, 8, 12),
    ("dim_264", DType::BF16, 8, 264),
];

/// The index's scores and each row's best 16, at each of [`SIZES`]: three sequences of 3, 2 and 1 rows, of 100, 37 (in two
/// segments) and 64 keys, scored over 100 places, each row seeing some of them.
fn the_index<B: Runs>(b: &B, profile: Profile, tensors: &mut Tensors) {
    let (rows, places, keep) = ([3, 2, 1], 100, 16);
    let keys: [&[usize]; 3] = [&[100], &[20, 17], &[64]];
    let visible: Vec<u32> = vec![100, 99, 51, 37, 30, 64];
    let all: usize = rows.iter().sum();
    for (name, dtype, heads, dim) in SIZES {
        let seed = |at: u64| at * 100 + dim as u64 + heads as u64;
        let params = ScoreParams {
            dtype,
            heads,
            dim,
            scale: 0.25,
            inner: None,
            head_sum: HeadSum::InOrder,
            dots: DotOrder::Blocked,
            profile,
            places,
        };
        let upload =
            |count: usize, at: u64| device::upload(b, dtype, &values::hashed(count, seed(at)));
        let q = upload(all * heads * dim, 1);
        let w = upload(all * heads, 2);
        let held: Vec<Vec<B::Buffer>> = (keys.iter().enumerate())
            .map(|(sequence, parts)| {
                let parts = parts.iter().enumerate();
                let at = |part: usize| 3 + 10 * sequence as u64 + part as u64;
                parts.map(|(part, &n)| upload(n * dim, at(part))).collect()
            })
            .collect();
        let sequences: Vec<ScoredRows<'_, B>> = (rows.iter().zip(&held).zip(keys))
            .map(|((&rows, buffers), parts)| ScoredRows {
                rows,
                keys: (buffers.iter().zip(parts))
                    .map(|(buffer, &rows)| CacheRows {
                        buffer,
                        start: 0,
                        rows,
                    })
                    .collect(),
            })
            .collect();
        let counts = load::u32s(b, &visible).unwrap();
        let mut scores = b
            .alloc(&TensorDesc::new(DType::F32, [all, places]))
            .unwrap();
        let mut picks = b.alloc(&TensorDesc::new(DType::U32, [all, keep])).unwrap();
        device::run(b, |batch| {
            let [q, w] = [&q, &w].map(|buffer| CacheRows {
                buffer,
                start: 0,
                rows: all,
            });
            b.index_scores(
                batch,
                &params,
                &q,
                &w,
                &sequences,
                &[usize::MAX; 6],
                &mut scores,
            )?;
            let pick = PickParams {
                places,
                keep,
                order: BlockOrder::ByPlace,
            };
            b.pick_best(batch, &pick, &scores, &counts, None, &mut picks)
        })
        .unwrap();
        let read = |buffer| b.read_back(buffer).unwrap();
        add(
            tensors,
            format!("index.{name}.scores"),
            DType::F32,
            read(&scores),
        );
        add(
            tensors,
            format!("index.{name}.picks"),
            DType::U32,
            read(&picks),
        );
    }
}

/// The bytes of everything captured in `profile` on `b`, as a safetensors file.
fn captures<B: Runs>(b: &B, profile: Profile) -> Vec<u8> {
    let mut tensors = Tensors::new();
    each_layer(b, profile, &mut tensors);
    the_index(b, profile, &mut tensors);
    let views = (tensors.iter()).map(|(name, (desc, bytes))| {
        (name.as_str(), TensorView::new(desc.clone(), bytes).unwrap())
    });
    write(views, &BTreeMap::new()).unwrap()
}

/// The CPU's captures of each profile, as recorded.
#[test]
fn the_cpus_captures_are_those_recorded() {
    for profile in [Native, Replay] {
        let got = captures(&Cpu::new(), profile);
        rheon_testing::recorded!()
            .check_tensors(&format!("deepseek4_captures_{profile:?}_cpu"), &got);
    }
}

#[cfg(target_os = "macos")]
mod metal {
    use rheon_backend_metal::Backend;
    use rheon_core::Profile::{Native, Replay};

    use super::captures;

    /// Metal's captures of each profile, as recorded.
    #[test]
    fn metals_captures_are_those_recorded() {
        for profile in [Native, Replay] {
            let got = captures(&Backend::new().unwrap(), profile);
            rheon_testing::recorded!().check_gpu_tensors(
                &rheon_backend_metal::architecture().unwrap(),
                &format!("deepseek4_captures_{profile:?}_metal"),
                &got,
            );
        }
    }
}
