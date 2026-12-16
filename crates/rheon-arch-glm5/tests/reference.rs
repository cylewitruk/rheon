//! Every stage of a made-up GLM-5, on the CPU backend, against the model authors' public code.
//!
//! Each stage gets the authors' inputs, so a difference is shown where it begins. `fixtures/generate.py` records their runs.

use std::{cell::RefCell, collections::HashMap, path::Path, sync::Arc};

use rheon_arch_glm5::{
    AttentionKind, Checkpoint, Config, Coverage, Glm5, Parts, Preset, State, catalog,
};
use rheon_backend_cpu::{Backend, Buffer};
use rheon_core::{
    Architecture as _, Backend as _, DType, Dense, Drive as _, ExpertCatalog, Profile, Result,
    RouteRow, Routing, Sequence, Step, TensorDesc, TensorSource, TensorView,
    ir::{Bindings, Block, Bound, Mix, PlanCtx, Stage, StateUse, StepPlan, StepShape, ValueId},
    lower::{Lower, LowerCx},
};
use rheon_experts::{OnDemand, SourceReader};
use rheon_weights_safetensors::Safetensors;

type File = Safetensors<Vec<u8>>;
type Routed = <Preset<Dense> as Parts>::Experts;
type Store = OnDemand<Backend, SourceReader<Routed, Recorded>>;
type Model = Glm5<Backend, Preset<Dense>, Store>;

/// The checkpoint in a recorded file.
#[derive(Clone)]
struct Recorded(Arc<File>);

impl TensorSource for Recorded {
    fn tensor(&self, name: &str) -> Option<TensorView<'_>> {
        self.0.get(&format!("w.{name}"))
    }
}

/// A recorded run.
struct Run {
    file: Arc<File>,
    config: Config,
}

impl Run {
    fn read(case: &str) -> Self {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join(format!("tests/fixtures/reference_{case}.safetensors"));
        let file = File::read(&path).unwrap();
        let dtype = file.get("w.lm_head.weight").unwrap().desc().dtype;
        let config = serde_json::from_str::<Config>(&file.metadata()["config"]).unwrap();
        Self {
            file: Arc::new(file),
            config: config.with_dtype(dtype).with_profile(Profile::Native),
        }
    }

    fn tensor(&self, step: usize, name: &str) -> TensorView<'_> {
        self.file
            .get(&format!("{step}.{name}"))
            .unwrap_or_else(|| panic!("no {name} in step {step}"))
    }

    fn values(&self, step: usize, name: &str) -> Vec<f32> {
        self.tensor(step, name).to_f32s().unwrap()
    }

    fn buffer(&self, step: usize, name: &str) -> Buffer {
        Buffer::from_bytes(self.tensor(step, name).bytes().to_vec())
    }

    /// The values of a buffer of activations.
    fn decode(&self, buffer: &Buffer) -> Vec<f32> {
        let bytes = buffer.to_bytes();
        let len = bytes.len() / self.config.dtype.size_bytes();
        let desc = TensorDesc::new(self.config.dtype, [len]);
        TensorView::new(desc, &bytes).unwrap().to_f32s().unwrap()
    }

    fn steps(&self) -> impl Iterator<Item = usize> {
        (0..).take_while(|step| self.file.get(&format!("{step}.tokens")).is_some())
    }

    /// The route of the sublayer that `own` begins the names of.
    fn route(&self, step: usize, own: &str) -> Routing {
        let top = self.config.router.top;
        let ids = self.tensor(step, &format!("{own}experts"));
        let ids: Vec<u16> = ids
            .bytes()
            .as_chunks()
            .0
            .iter()
            .map(|&id| u16::try_from(u32::from_le_bytes(id)).unwrap())
            .collect();
        let weights = self.values(step, &format!("{own}weights"));
        let rows = ids.chunks(top).zip(weights.chunks(top));
        Routing {
            rows: rows
                .map(|(ids, weights)| RouteRow {
                    ids: ids.to_vec(),
                    weights: weights.to_vec(),
                })
                .collect(),
            order: self.config.router.order,
        }
    }

    fn model(&self) -> Model {
        let checkpoint = Recorded(Arc::clone(&self.file));
        let catalog: Arc<ExpertCatalog<Routed>> =
            Arc::new(catalog(&self.config, &Dense, &checkpoint).unwrap());
        let reader = SourceReader::new(Arc::clone(&catalog), checkpoint.clone());
        let slots = u32::try_from(self.config.router.experts).unwrap();
        let store = OnDemand::new(Arc::new(Backend::new()), slots, reader).unwrap();
        let source = Checkpoint {
            format: &Dense,
            tensors: &checkpoint,
            coverage: &Coverage::default(),
        };
        rheon_arch_glm5::load(
            Arc::new(Backend::new()),
            self.config.clone(),
            source,
            (catalog, store),
        )
        .unwrap()
    }
}

/// The recorded names of a plan's values, by the stage that makes them.
fn names(plan: &StepPlan<Backend>) -> Vec<Vec<String>> {
    let stages = plan.stages();
    let mut sublayer = 0;
    (0..stages.len())
        .map(|at| {
            let block = &stages[at].block;
            if let Block::ResidualEnter { sublayer: s, .. } | Block::ResidualStep { next: s } =
                block
            {
                sublayer = *s;
            }
            let own = |part: &str| format!("{}.{}.{part}", sublayer / 2, sublayer % 2);
            match block {
                Block::Embed => vec!["0.0.streams".into()],
                Block::ResidualEnter { .. } => vec![own("input"), own("mix")],
                Block::ResidualStep { .. } => vec![own("streams"), own("input"), own("mix")],
                Block::ResidualExit { .. } => vec![format!("{}.streams", sublayer / 2)],
                Block::ResidualMerge { .. } => vec!["merge.row".into()],
                Block::Attention { .. } | Block::Add => vec![own("output")],
                Block::FeedForward { .. } => {
                    let shared = matches!(stages[at + 1].block, Block::Add);
                    vec![own(if shared { "shared" } else { "output" })]
                }
                Block::Router { .. } => vec![own("route")],
                Block::Moe { .. } => vec![own("routed")],
                Block::Head => vec!["head.logits".into()],
                other => panic!("no name for {other:?}"),
            }
        })
        .collect()
}

/// Lowers as the model does, and keeps what rheon made. If `force` is set, each stage gets the authors' inputs.
struct Forced<'a> {
    force: bool,
    model: &'a Model,
    run: &'a Run,
    step: usize,
    names: HashMap<ValueId, String>,
    made: RefCell<HashMap<String, Bound<Backend>>>,
}

impl Forced<'_> {
    fn recorded(&self, name: &str) -> Bound<Backend> {
        let (run, step) = (self.run, self.step);
        if let Some(own) = name.strip_suffix("mix") {
            let part = |part: &str| Buffer::from_f32s(&run.values(step, &format!("{own}{part}")));
            return Bound::Mix(Mix::Buffers(vec![part("post"), part("comb")]));
        }
        match name.strip_suffix("route") {
            Some(own) => Bound::Route(run.route(step, own)),
            None => Bound::Buffer(run.buffer(step, name)),
        }
    }
}

impl Lower<Backend, State<Backend>> for Forced<'_> {
    fn owns(&self, block: &Block) -> bool {
        self.model.owns(block)
    }

    fn states(&self, block: &Block) -> Vec<StateUse> {
        self.model.states(block)
    }

    fn lower(&self, stage: &Stage, cx: &mut LowerCx<'_, Backend, State<Backend>>) -> Result<()> {
        for input in stage.inputs.iter().filter(|_| self.force) {
            let Some(name) = self.names.get(input) else {
                continue;
            };
            let own = cx.values.take(*input)?;
            self.made.borrow_mut().entry(name.clone()).or_insert(own);
            cx.values.bind(*input, self.recorded(name))?;
        }
        self.model.lower(stage, cx)
    }
}

/// Runs every step, and returns what rheon made, by step and name: of every value if `force` is set, otherwise the logits.
fn steps(run: &Run, force: bool) -> Vec<HashMap<String, Bound<Backend>>> {
    let model = run.model();
    let backend = Backend::new();
    let queue = backend.new_queue().unwrap();
    let mut sequence = Sequence::new(model.state().unwrap());
    run.steps()
        .map(|step| {
            let rows = run.tensor(step, "tokens").desc().shape[0];
            let shape = match step {
                0 => StepShape::Prefill { tokens: rows },
                _ => StepShape::Decode { sequences: 1 },
            };
            let plan = Model::plan(model.config(), shape, &mut PlanCtx::new(&backend)).unwrap();
            let outputs = plan.stages().iter().map(|s| s.outputs.clone());
            let names = outputs
                .zip(names(&plan))
                .flat_map(|(ids, names)| ids.into_iter().zip(names))
                .collect();
            let forced = Forced {
                force,
                model: &model,
                run,
                step,
                names,
                made: RefCell::default(),
            };
            let mut values = Bindings::new(&plan);
            let tokens = Bound::Buffer(run.buffer(step, "tokens"));
            values.bind(plan.inputs()[0], tokens).unwrap();
            let (stages, landings) = model.cuts(&plan);
            let mut routes = landings.iter();
            let mut pass = Step::new(&queue);
            pass.stage(&mut sequence, rows).unwrap();
            pass.encode_segmented(
                &queue,
                &plan,
                &(&forced,),
                &mut values,
                &[&sequence],
                &stages,
                |done, values| model.land(done, routes.next().unwrap(), values),
            )
            .unwrap();
            let submitted = pass.submit(&queue).unwrap();
            submitted.finish(&mut [&mut sequence], &[rows]).unwrap();
            let mut made = forced.made.into_inner();
            let logits = plan.stages().last().unwrap().outputs[0];
            made.insert("head.logits".into(), values.take(logits).unwrap());
            made
        })
        .collect()
}

/// How far values of `f32` may be apart, relative to the largest of their row.
const F32: f32 = 1.0 / 32768.0;

/// The same for `bf16`: two of its last digits, for a row's largest value.
const BF16: f32 = 1.0 / 64.0;

fn limit(dtype: DType) -> f32 {
    match dtype {
        DType::F32 => F32,
        _ => BF16,
    }
}

fn largest(values: impl Iterator<Item = f32>) -> f32 {
    values.fold(0.0, |m: f32, v| {
        assert!(v.is_finite(), "{v}");
        m.max(v.abs())
    })
}

/// Checks that rows of `width` are within `limit` of the authors', and returns how many values are equal.
#[track_caller]
fn near(what: &str, got: &[f32], want: &[f32], width: usize, limit: f32) -> usize {
    assert_eq!(got.len(), want.len(), "{what}");
    assert!(
        !want.is_empty() && want.len().is_multiple_of(width),
        "{what}"
    );
    for (row, (got, want)) in got.chunks(width).zip(want.chunks(width)).enumerate() {
        let apart = largest(got.iter().zip(want).map(|(g, w)| g - w));
        let allowed = limit * largest(want.iter().copied());
        assert!(
            apart <= allowed,
            "{what}, row {row}: {apart:e} apart, {allowed:e} allowed"
        );
    }
    got.iter()
        .zip(want)
        .filter(|(g, w)| g.to_bits() == w.to_bits())
        .count()
}

/// The distance of a row to the exact one, relative to its length.
fn error(row: &[f32], exact: &[f32]) -> f32 {
    let length = |values: &mut dyn Iterator<Item = f32>| values.map(|v| v * v).sum::<f32>().sqrt();
    let apart = length(&mut row.iter().zip(exact).map(|(a, b)| a - b));
    apart / length(&mut exact.iter().copied())
}

/// A row's picks and weights, by expert.
fn sorted(row: &RouteRow) -> (Vec<u16>, Vec<f32>) {
    let mut pairs: Vec<_> = row
        .ids
        .iter()
        .copied()
        .zip(row.weights.iter().copied())
        .collect();
    pairs.sort_by_key(|pair| pair.0);
    pairs.into_iter().unzip()
}

/// Whether the best `k` of `scores` are further from the rest than `least`, relative to the largest score. `None` if there is no
/// rest. Scores that can't be chosen are the lowest `f32`.
fn clear(scores: &[f32], k: usize, least: f32) -> Option<bool> {
    assert!(scores.iter().all(|s| s.is_finite()), "{scores:?}");
    let mut valid: Vec<f32> = scores.iter().copied().filter(|&s| s > f32::MIN).collect();
    valid.sort_by(|a, b| b.total_cmp(a));
    let allowed = least * largest(valid.iter().copied());
    (valid.len() > k).then(|| valid[k - 1] - valid[k] > allowed)
}

#[test]
fn ties_are_never_clear() {
    for scores in [
        &[0.0, 0.0][..],
        &[-3.0, -3.0, f32::MIN],
        &[0.0, -1e-9, -5.0],
        &[2.0, 1.999_999_9],
    ] {
        assert_eq!(clear(scores, 1, F32), Some(false), "{scores:?}");
    }
    assert_eq!(clear(&[0.0, -0.01], 1, F32), Some(true));
    assert_eq!(clear(&[1.0, f32::MIN], 1, F32), None);
}

impl Run {
    /// For each row of attention layer `layer` that has more blocks than it reads, whether another last digit could change which.
    fn unclear(&self, step: usize, layer: usize, rows: usize) -> Vec<Option<bool>> {
        let name = format!("{step}.{layer}.0.scores");
        let Some(scores) = self.file.get(&name) else {
            return vec![None; rows];
        };
        let index = self.config.latent.index.unwrap();
        let scores = scores.to_f32s().unwrap();
        let k = index.topk / index.block;
        scores
            .chunks(scores.len() / rows)
            .map(|row| clear(row, k, limit(self.config.dtype)).map(|clear| !clear))
            .collect()
    }
}

#[test]
fn every_stage_is_close_to_the_authors_code() {
    for case in ["f32", "long", "one_pick", "bf16", "bf16_confirm"] {
        let run = Run::read(case);
        let streams = run.config.streams;
        let mut equal: HashMap<String, [usize; 2]> = HashMap::new();
        for (step, made) in steps(&run, true).into_iter().enumerate() {
            for (name, value) in &made {
                let what = format!("{case} step {step} {name}");
                match value {
                    Bound::Buffer(buffer) => {
                        let layer = name
                            .strip_suffix(".0.output")
                            .map(|l| l.parse::<usize>().unwrap());
                        let latent =
                            layer.is_some_and(|l| run.config.layers[l].0 == AttentionKind::Latent);
                        // It rounds less often than the authors' does.
                        if latent && run.config.dtype == DType::BF16 {
                            continue;
                        }
                        let want = run.values(step, name);
                        let width = *run.tensor(step, name).desc().shape.last().unwrap();
                        let dtype = run.config.dtype;
                        let same = near(&what, &run.decode(buffer), &want, width, limit(dtype));
                        let part = name.rsplit('.').next().unwrap();
                        let kind = if layer.is_some() { "delta" } else { part };
                        let counts = equal.entry(kind.to_owned()).or_default();
                        counts[0] += same;
                        counts[1] += want.len();
                    }
                    Bound::Mix(Mix::Buffers(parts)) => {
                        assert_eq!(parts.len(), 2);
                        for (part, buffer) in ["post", "comb"].iter().zip(parts) {
                            let want = run.values(step, &name.replace("mix", part));
                            near(&what, &buffer.to_f32s(), &want, streams, F32);
                        }
                    }
                    Bound::Route(got) => {
                        let want = run.route(step, name.strip_suffix("route").unwrap());
                        assert_eq!(got.rows.len(), want.rows.len(), "{what}");
                        for (got, want) in got.rows.iter().zip(&want.rows) {
                            let ((ids, got), (want_ids, want)) = (sorted(got), sorted(want));
                            assert_eq!(ids, want_ids, "{what}");
                            near(&what, &got, &want, want.len(), F32);
                        }
                    }
                    other => panic!("{what} is {other:?}"),
                }
            }
        }
        // A rounding in another place changes more than a few last digits.
        if run.config.dtype == DType::BF16 {
            assert_eq!(equal.len(), 8, "{equal:?}");
            for (kind, [same, all]) in equal {
                assert!(same * 100 >= all * 99, "{case} {kind}: {same} of {all}");
            }
        }
    }
}

/// In `bf16`, the authors' own attention is as far from the exact answer as rheon's is from theirs, so both are compared with
/// that: their code in `f32`, with the same inputs and keys.
#[test]
fn attention_is_as_close_to_the_exact_answer_as_the_authors_code() {
    for case in ["bf16", "bf16_confirm"] {
        let run = Run::read(case);
        let kinds = run.config.layers.clone();
        let mut sums: HashMap<(AttentionKind, bool), [f32; 2]> = HashMap::new();
        let (mut left_out, mut choosing) = (0, 0);
        for (step, made) in steps(&run, true).into_iter().enumerate() {
            for (layer, (kind, _)) in kinds.iter().enumerate() {
                let name = format!("{layer}.0.output");
                let Some(Bound::Buffer(buffer)) = made.get(&name) else {
                    panic!("no {name}");
                };
                let (got, want) = (run.decode(buffer), run.values(step, &name));
                let exact = run.values(step, &format!("{layer}.0.exact"));
                let rows = got.len() / run.config.hidden;
                let unclear = run.unclear(step, layer, rows);
                let rows = |values: &[f32]| -> Vec<Vec<f32>> {
                    let rows = values.chunks(run.config.hidden);
                    rows.map(<[f32]>::to_vec).collect()
                };
                let (got, want, exact) = (rows(&got), rows(&want), rows(&exact));
                assert_eq!((got.len(), want.len()), (exact.len(), exact.len()));
                for row in 0..exact.len() {
                    // Also where it isn't compared.
                    let values = [&got[row], &want[row], &exact[row]];
                    assert!(values.iter().all(|v| v.len() == run.config.hidden));
                    largest(values.into_iter().flatten().copied());
                    choosing += usize::from(unclear[row].is_some());
                    if unclear[row] == Some(true) {
                        left_out += 1;
                        continue;
                    }
                    let ours = error(&got[row], &exact[row]);
                    let theirs = error(&want[row], &exact[row]);
                    assert!(
                        ours <= 2.0 * theirs + BF16,
                        "{case} step {step} {name}, row {row}: {ours:e} against {theirs:e}"
                    );
                    let sums = sums.entry((*kind, step == 0)).or_default();
                    sums[0] += ours;
                    sums[1] += theirs;
                }
            }
        }
        assert_eq!(sums.len(), 4);
        for ((kind, prompt), [ours, theirs]) in sums {
            let what = format!("{case} {kind:?}, prompt {prompt}");
            assert!(ours <= 1.15 * theirs, "{what}: {ours} against {theirs}");
        }
        assert!(
            choosing > 40 && left_out * 10 <= choosing,
            "{case}: {left_out} of {choosing} rows left out"
        );
    }
}

/// Without the authors' inputs, errors may grow from stage to stage, and a route that is wrong has to show.
#[test]
fn a_whole_run_is_close_to_the_authors_code() {
    for case in ["f32", "long", "one_pick"] {
        let run = Run::read(case);
        for (step, made) in steps(&run, false).into_iter().enumerate() {
            let Bound::Buffer(logits) = &made["head.logits"] else {
                panic!("no logits");
            };
            let want = run.values(step, "head.logits");
            let what = format!("{case} step {step}");
            near(
                &what,
                &run.decode(logits),
                &want,
                run.config.vocab,
                1.0 / 4096.0,
            );
        }
    }
}
