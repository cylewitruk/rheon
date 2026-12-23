//! The kind's programs and rheon's engine on the CPU, at tiny sizes.

use std::{
    fs,
    path::{Path, PathBuf},
};

use bench_experts::{BenchProducts, Case, RheonExperts, Trace, check, generate};
use rheon_backend_cuda::{Backend as Cuda, WarpExperts};
use rheon_bench::{
    Engine as _, Options, Settings, Times, drive,
    protocol::{self, Output},
    report,
};
use rheon_core::{DType, RecordLayout, Set, TensorDesc, TensorView, WeightArithmetic};
use rheon_layers::{
    ffn::SwigluParams,
    moe::{Own, RunsExperts, Swiglu, swiglu_shapes},
};
use rheon_quant_mlx::{Affine, AffineLayout, AffineParams};
use rheon_weights_safetensors::{Safetensors, write};
use serde_json::{Value, from_value, json};
use tempfile::TempDir;

/// A case whose limit changes the result.
fn with() -> Value {
    json!({
        "sizes": { "hidden": 128, "inner": 64, "experts": 12, "top": 3, "rows": 2 },
        "formula": "swiglu-1",
        "clamp": 0.4,
        "activations": "f32",
        "weights": { "bits": 4, "group": 64, "scales": "bf16" },
        "weight_rounding": "stored",
        "combine": "by-id-1",
        "picks": "any",
        "seed": 1,
    })
}

fn case(with: &Value) -> Case {
    from_value(with.clone()).unwrap()
}

/// Everything that a run of `with` says: `engine`s by name and what they're called with.
fn run(folder: &TempDir, with: &Value, engines: &[&str], limit: &str) -> (String, Vec<Value>) {
    let experts = env!("CARGO_BIN_EXE_experts");
    let document = json!({
        "compare": engines.iter().map(|e| [engines[0], e]).collect::<Vec<_>>(),
        "engine": engines.iter().map(|e| {
            (e.to_string(), json!({ "command": [env!("CARGO_BIN_EXE_engine"), e] }))
        }).collect::<serde_json::Map<_, _>>(),
        "kind": { "routed-experts": {
            "generate": [experts, "generate"],
            "check": [experts, "check", limit],
        }},
        "run": { "blocks": 2, "inputs": folder.path().join("inputs") },
        "case": [{
            "name": "tiny",
            "kind": "routed-experts",
            "samples": { "warm_up": 1, "timed": 4, "gap_us": 0 },
            "with": with,
        }],
    });
    let file = folder.path().join("settings.json");
    fs::write(&file, document.to_string()).unwrap();
    let (settings, unread) = Settings::read(&[file], &[]).unwrap();
    assert_eq!(unread, [""; 0]);
    let to = folder.path().join("run");
    if to.exists() {
        fs::remove_dir_all(&to).unwrap();
    }
    let options = Options {
        to: to.clone(),
        busy: true,
    };
    drive(&settings, &[], &options).unwrap();
    let lines = fs::read_to_string(to.join("blocks.jsonl")).unwrap();
    let halves = lines.lines().map(|l| serde_json::from_str(l).unwrap());
    (report(&to).unwrap(), halves.collect())
}

fn distance(report: &str, engine: &str) -> f64 {
    let line = report
        .lines()
        .find(|l| l.starts_with(&format!("| {engine} |")));
    let line = line.unwrap();
    let (_, rest) = line
        .split_once("Right, ")
        .unwrap_or_else(|| panic!("{line}"));
    rest.split_whitespace().next().unwrap().parse().unwrap()
}

#[test]
fn both_ways_are_near_the_exact_answer_and_load_nothing_while_timed() {
    let folder = tempfile::tempdir().unwrap();
    for (type_, limit) in [("f32", 2e-5), ("bf16", 4e-2)] {
        for bits in [4, 8] {
            let mut with = with();
            with["activations"] = json!(type_);
            with["weights"]["bits"] = json!(bits);
            let engines = ["cpu", "cpu-steps", "cpu-times"];
            let (report, halves) = run(&folder, &with, &engines, "1");
            for engine in engines {
                assert!(distance(&report, engine) < limit, "{report}");
            }
            assert_eq!(halves.len(), 3 * 2 * 2);
            for half in halves {
                assert_eq!(half["ran"]["counters"]["loads"], 0.0, "{half}");
                // Pieces only where they were asked for.
                let parts = half["ran"]["samples"][0]["parts"].as_object().unwrap();
                let named: Vec<_> = parts.keys().map(String::as_str).collect();
                if half["pair"] == 2 && half["side"] == 1 {
                    assert_eq!(named, ["hand over", "lookup", "record", "route", "wait"]);
                } else {
                    assert_eq!(named, [""; 0]);
                }
                assert_eq!(half["prepared"]["what"]["trace"]["experts"], 12, "{half}");
            }
        }
    }
}

#[test]
fn what_an_engine_cant_do_isnt_run() {
    let folder = tempfile::tempdir().unwrap();
    for (setting, value) in [
        ("formula", "relu-1"),
        ("combine", "by-pick-1"),
        ("weight_rounding", "up"),
    ] {
        let mut with = with();
        with[setting] = json!(value);
        let (report, halves) = run(&folder, &with, &["cpu"], "1");
        assert!(report.contains(&format!("Not run: no {value}")), "{report}");
        assert!(halves.is_empty());
    }
    // Weights that can't be rounded: the rows aren't `bf16`.
    let mut with = with();
    with["weight_rounding"] = json!("rounded");
    let (report, _) = run(&folder, &with, &["cpu"], "1");
    assert!(report.contains("**Failed**: unsupported"), "{report}");
}

fn made(folder: &TempDir, with: &Value, samples: usize) -> PathBuf {
    let to = folder.path().join("made");
    fs::create_dir_all(&to).unwrap();
    generate(&case(with), samples, &to).unwrap();
    to
}

#[test]
fn inputs_come_from_the_seed_and_fit_the_case() {
    let folder = tempfile::tempdir().unwrap();
    let files = |with: &Value| {
        let to = made(&folder, with, 5);
        ["weights", "trace"].map(|f| fs::read(to.join(format!("{f}.safetensors"))).unwrap())
    };
    let first = files(&with());
    assert_eq!(first, files(&with()));
    let mut other = with();
    other["seed"] = json!(2);
    let second = files(&other);
    assert!(first[0] != second[0] && first[1] != second[1]);
    let mut bad = with();
    bad["clamp"] = json!(-1.0);
    assert!(generate(&case(&bad), 5, folder.path()).is_err());
    for (path, value) in [("group", 48), ("group", 0), ("bits", 3)] {
        let mut bad = with();
        bad["weights"][path] = json!(value);
        assert!(generate(&case(&bad), 5, folder.path()).is_err(), "{path}");
    }
    for (path, value) in [("top", 13), ("top", 0), ("rows", 0), ("inner", 65)] {
        let mut bad = with();
        bad["sizes"][path] = json!(value);
        assert!(generate(&case(&bad), 5, folder.path()).is_err(), "{path}");
    }
}

#[test]
fn picks_are_different_experts_and_a_few_come_often_if_asked() {
    let folder = tempfile::tempdir().unwrap();
    let often = |picks: &str| {
        let mut with = with();
        with["picks"] = json!(picks);
        with["sizes"]["experts"] = json!(40);
        let trace = Trace::read(&made(&folder, &with, 200)).unwrap();
        assert_eq!((trace.samples, trace.rows, trace.top), (200, 2, 3));
        let mut count = [0; 40];
        for id in 0..200 {
            for (picks, weights) in trace
                .picks(id)
                .unwrap()
                .chunks(3)
                .zip(trace.weights(id).unwrap().chunks(3))
            {
                let mut sorted = picks.to_vec();
                sorted.sort_unstable();
                sorted.dedup();
                assert_eq!(sorted.len(), 3);
                picks.iter().for_each(|&p| count[p as usize] += 1);
                assert!((weights.iter().sum::<f32>() - 1.0).abs() < 1e-5);
            }
        }
        count.sort_unstable();
        count[34..].iter().sum::<usize>() as f64 / 1200.0
    };
    assert!(often("any") < 0.3);
    assert!(often("few") > 0.8);
    assert!(
        Trace::read(&made(&folder, &with(), 5))
            .unwrap()
            .picks(5)
            .is_err()
    );
}

/// The exact rows of sample 3, as an engine would write them, after `change`.
fn verdict(
    folder: &TempDir,
    inputs: &Path,
    change: impl Fn(&mut Vec<f32>, &mut [usize; 2]),
) -> bool {
    let kept = folder.path().join("run/outputs/0-0/kept");
    let file = fs::read_dir(kept).unwrap().map(|f| f.unwrap().path());
    let file = file
        .into_iter()
        .find(|f| f.file_stem().unwrap() == "4")
        .unwrap();
    let right = Safetensors::read(&file).unwrap();
    let mut values = right.get("out").unwrap().to_f32s().unwrap();
    let mut shape = [2, 128];
    change(&mut values, &mut shape);
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let view = TensorView::new(TensorDesc::new(DType::F32, shape), &bytes).unwrap();
    let changed = folder.path().join("changed.safetensors");
    fs::write(
        &changed,
        write([("out", view)], &Default::default()).unwrap(),
    )
    .unwrap();
    let outputs = [Output {
        id: 4,
        file: changed,
    }];
    check(&case(&with()), inputs, &outputs, 0.01).unwrap().right
}

#[test]
fn what_a_trace_touches_is_counted() {
    let folder = tempfile::tempdir().unwrap();
    let mut with = with();
    // Every row picks every expert.
    with["sizes"]["experts"] = json!(3);
    let trace = Trace::read(&made(&folder, &with, 4)).unwrap();
    let touched = trace.touched(100).unwrap();
    assert_eq!(
        touched,
        json!({
            "experts": 3,
            "experts_per_sample": 3.0,
            "bytes_per_sample": 300.0,
            "also_in_the_sample_before": 0.75,
        })
    );
}

#[test]
fn a_wrong_answer_is_noticed() {
    let folder = tempfile::tempdir().unwrap();
    run(&folder, &with(), &["cpu"], "0.01");
    let inputs = fs::read_dir(folder.path().join("inputs")).unwrap();
    let inputs = inputs.map(|f| f.unwrap().path()).next().unwrap();
    let verdict =
        |change: &dyn Fn(&mut Vec<f32>, &mut [usize; 2])| verdict(&folder, &inputs, change);
    assert!(verdict(&|_, _| ()));
    // One value, a little.
    let largest = |v: &[f32]| v.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
    assert!(!verdict(&|v, _| v[70] += 0.05 * largest(&v[..128])));
    assert!(!verdict(&|v, _| v[255] = f32::NAN));
    assert!(!verdict(&|v, _| v.rotate_left(128)));
    assert!(!verdict(&|v, _| v.fill(0.0)));
    assert!(!verdict(&|_, shape| *shape = [1, 256]));
    assert!(!verdict(&|v, shape| {
        v.truncate(128);
        *shape = [1, 128];
    }));
    // Nothing is nothing.
    assert!(!check(&case(&with()), &inputs, &[], 0.01).unwrap().right);
}

#[test]
fn another_experts_answer_is_wrong() {
    let folder = tempfile::tempdir().unwrap();
    let (report, _) = run(&folder, &with(), &["cpu"], "0.01");
    assert!(report.contains("| cpu | CPU, rheon"), "{report}");
    let inputs = fs::read_dir(folder.path().join("inputs")).unwrap();
    let inputs = inputs.map(|f| f.unwrap().path()).next().unwrap();
    let kept = folder.path().join("run/outputs/0-0/kept");
    let files: Vec<PathBuf> = fs::read_dir(&kept)
        .unwrap()
        .map(|f| f.unwrap().path())
        .collect();
    let of = |id: usize| {
        files
            .iter()
            .find(|f| f.file_stem().unwrap() == id.to_string().as_str())
    };
    // Sample 0's output isn't sample 2's.
    for (id, file, right) in [(0, 0, true), (2, 2, true), (2, 0, false), (0, 2, false)] {
        let file = of(file).unwrap().clone();
        let got = check(&case(&with()), &inputs, &[Output { id, file }], 0.01).unwrap();
        assert_eq!(got.right, right, "{id}: {}", got.notes);
    }
}

/// An output is the last sample's, and only until the next is cleared away.
#[test]
fn an_output_is_the_last_samples() {
    type Kernels = Set<Swiglu, Affine, Own>;
    let folder = tempfile::tempdir().unwrap();
    let inputs = made(&folder, &with(), 5);
    let cpu = rheon_backend_cpu::Backend::new();
    let mut engine = RheonExperts::<_, Kernels>::new("rheon", "CPU", cpu);
    let case = protocol::Case {
        name: "tiny".into(),
        kind: bench_experts::KIND.into(),
        with: with(),
        inputs: Some(inputs),
    };
    let to = folder.path().join("out.safetensors");
    assert!(engine.sample(0, &mut Times::default()).is_err());
    engine.prepare(&case).unwrap();
    for id in [0, 3] {
        engine.clear();
        assert!(engine.output(id, &to).is_err());
        engine.sample(id, &mut Times::default()).unwrap();
        engine.output(id, &to).unwrap();
        assert!(engine.output(id + 1, &to).is_err());
        engine.clear();
        assert!(engine.output(id, &to).is_err());
    }
    assert!(engine.sample(5, &mut Times::default()).is_err());
}

/// Resolve the real CUDA sweep without starting any engine or allocating the layer.
#[test]
fn cuda_expert_sweep() {
    let (settings, unread) = Settings::read(&["cuda-experts.toml".into()], &[]).unwrap();
    assert!(unread.is_empty(), "{unread:?}");
    let mut rows = Vec::new();
    for item in settings.all_cases().unwrap() {
        type Warp = WarpExperts<true, true>;
        let case = case(&item.with);
        let sizes = case.sizes;
        let params = SwigluParams {
            dtype: case.activations.dtype(),
            hidden: sizes.hidden,
            intermediate: sizes.inner,
            stacked: false,
            clamp: case.clamp,
            arithmetic: Default::default(),
        };
        <Warp as RunsExperts<Cuda, Set<Swiglu, Affine, Warp>>>::check(&params).unwrap();
        let layout = AffineLayout::Quantized {
            params: AffineParams::new(case.weights.bits, case.weights.group).unwrap(),
            scales: case.weights.scales.dtype(),
        };
        let record =
            RecordLayout::new(swiglu_shapes(&params).map(|[r, c]| (r, c, layout))).unwrap();
        assert_eq!(case.weight_rounding, "stored");
        Warp::check_products(&params, &[WeightArithmetic::Fused; 3].into(), &record).unwrap();
        assert!(
            Warp::check_products(&params, &[WeightArithmetic::Rounded; 3].into(), &record).is_err()
        );
        rows.push(sizes.rows);
    }
    assert_eq!(rows, [1, 2, 8, 32]);
    for (arm, engine) in settings.engines {
        assert_eq!(engine.command[1], "cuda");
        assert_eq!(engine.command[2], arm);
    }
}
