//! Made-up Qwen4s against their authors' public code: `fixtures/generate.py` records the logits of each first part of their layers. One
//! with experts (`qwen4_moe`, read also as `qwen4_exp`) and n-grams before two layers, one dense (`qwen4`); each of three layers of gated
//! delta attention and one of indexed attention, past its budget.

use std::{
    collections::BTreeMap,
    fs,
    sync::{Arc, Mutex},
};

use rheon_arch_qwen4::{
    Config, Experts, FeedKind, Qwen4, catalog, hash, load_dense, load_with_rows, routers,
};
use rheon_backend_cpu::{Backend, Buffer};
use rheon_core::{
    Architecture as _, Backend as _, CacheRows, Commit, Completion as _, DType, Dense, Draft,
    Drive, ExpertArithmetic, ExpertCatalog, ExpertKey, Guesses as _, Queue as _, RecordArithmetic,
    Sequence, Step, TensorSource, TensorView, best_token,
    ir::{Bindings, Block, Bound, PlanCtx, Scored, StepShape},
    lower::Arch,
};
use rheon_experts::{Resident, SourceReader};
use rheon_layers::{
    base::{Embedding, Loader},
    moe::{Best, OnHost, Pick, Raw, Score, Softmax, Table},
};
use rheon_predict::{Far, Gate, Lookahead};
use rheon_states::{KeptPaired, Or};
use rheon_weights_safetensors::Safetensors;
use serde_json::Value;

use rheon_testing::host::HostRows;

/// The same, its tables' rows the host's if it was loaded so.
type WithRows =
    Qwen4<Backend, Dense, Resident<Backend>, OnHost, rheon_arch_qwen35::Route, HostRows>;

/// `config` cut to its first `layers` layers, and the n-grams before them.
fn cut(mut config: Config, layers: usize) -> Config {
    config.layers.truncate(layers);
    if let Some(n) = &mut config.ngrams {
        n.layers.retain(|&l| l < layers);
    }
    if config.ngrams.as_ref().is_some_and(|n| n.layers.is_empty()) {
        config.ngrams = None;
    }
    config
}

mod common;

use common::{
    Asked, Moe, Plain, Source, bits, config, document, every_expert, fixture, guessing,
    guessing_config, loaded, moe, off, run, source, tokens,
};

fn dense(source: &Source, config: &Config) -> Plain {
    load_dense(Arc::new(Backend::new()), config, &Dense, source).unwrap()
}

/// The scores of every row of `tokens`, read as one step.
fn step<A: Drive<Backend, Config = Config>>(
    model: (&A, &Config),
    sequence: &mut Sequence<A::State, Backend>,
    tokens: &[u32],
) -> Vec<f32> {
    let shape = if tokens.len() == 1 {
        StepShape::Decode { sequences: 1 }
    } else {
        StepShape::Prefill {
            tokens: tokens.len(),
        }
    };
    run(
        model,
        sequence,
        tokens,
        (shape, Scored::Every, tokens.len()),
    )
    .0
}

/// Each row's best token, as the engine picks it.
fn picks(scores: &[f32], vocab: usize) -> Vec<u32> {
    scores
        .chunks(vocab)
        .map(|row| best_token(row.iter().copied()))
        .collect()
}

/// Each first part of a made-up model's layers against the authors', as `scores` reads them.
fn each_first_part(kind: &str, scores: impl Fn(&Source, &Config, &[u32]) -> Vec<f32>) {
    let source = source(kind);
    let tokens = tokens(&source);
    let full = config(kind);
    for layers in 1..=full.layers.len() {
        let config = cut(full.clone(), layers);
        let ours = scores(&source, &config, &tokens);
        let want = source
            .require(&format!("logits.{layers}"))
            .unwrap()
            .to_f32s()
            .unwrap();
        assert!(
            ours.iter().chain(&want).all(|v| v.is_finite()),
            "{kind} {layers}"
        );
        if layers == 1 {
            // A layer of delta attention, its streams and what follows rounds as the authors' code does.
            assert_eq!(bits(&ours), bits(&want), "{kind}");
        }
        // Then about one of bf16's steps a layer, measured: with experts 0, 0.0059, 0.0078, 0.0072; dense 0, 0, 0, 0.0039.
        let layers_f32 = f32::from(u8::try_from(layers).unwrap());
        let far = off(&ours, &want);
        assert!(far <= layers_f32 / 256.0, "{kind} {layers}: {far}");
        assert_eq!(
            picks(&ours, config.vocab),
            picks(&want, config.vocab),
            "{kind} {layers}"
        );
    }
}

#[test]
fn each_first_part_of_the_layers_is_the_authors() {
    each_first_part("moe", |source, config, tokens| {
        let model = moe(source, config);
        step(
            (&model, model.config()),
            &mut Sequence::new(model.state().unwrap()),
            tokens,
        )
    });
    each_first_part("dense", |source, config, tokens| {
        let model = dense(source, config);
        step(
            (&model, model.config()),
            &mut Sequence::new(model.state().unwrap()),
            tokens,
        )
    });
}

#[test]
fn picks_not_divided_by_their_sum_are_the_authors() {
    let source = source("moe");
    let mut config = cut(config("moe"), 1);
    let FeedKind::Experts { normalize, .. } = &mut config.feed else {
        panic!("experts")
    };
    *normalize = false;
    let model = moe(&source, &config);
    let ours = step(
        (&model, model.config()),
        &mut Sequence::new(model.state().unwrap()),
        &tokens(&source),
    );
    let want = source.require("logits.kept.1").unwrap().to_f32s().unwrap();
    assert_eq!(bits(&ours), bits(&want));
    let divided = source.require("logits.1").unwrap().to_f32s().unwrap();
    assert_ne!(bits(&want), bits(&divided));
}

#[test]
fn a_model_with_experts_reads_also_as_qwen4_exp() {
    let mut exp = document("moe");
    exp["model_type"] = "qwen4_exp".into();
    exp["text_config"]["model_type"] = "qwen4_exp_text".into();
    let exp: Config = serde_json::from_value(exp).unwrap();
    assert_eq!(exp, config("moe"));
}

#[test]
fn a_prompt_in_pieces_then_decoding_is_the_whole() {
    let source = source("moe");
    let tokens = tokens(&source);
    let model = moe(&source, &config("moe"));
    let all = step(
        (&model, model.config()),
        &mut Sequence::new(model.state().unwrap()),
        &tokens,
    );
    let mut pieces = Sequence::new(model.state().unwrap());
    // Cuts inside blocks of the index, and on and beside end tokens (at 7, 8 and 15).
    let mut parts = step((&model, model.config()), &mut pieces, &tokens[..5]);
    parts.extend(step((&model, model.config()), &mut pieces, &tokens[5..8]));
    parts.extend(step((&model, model.config()), &mut pieces, &tokens[8..15]));
    for &token in &tokens[15..] {
        parts.extend(step((&model, model.config()), &mut pieces, &[token]));
    }
    assert_eq!(bits(&parts), bits(&all));
}

#[test]
fn a_check_kept_in_part_and_a_branch_go_on_as_never_guessed() {
    let source = source("moe");
    let tokens = tokens(&source);
    let model = moe(&source, &config("moe"));
    let vocab = model.config().vocab;
    let all = step(
        (&model, model.config()),
        &mut Sequence::new(model.state().unwrap()),
        &tokens,
    );
    for kept in 1..=5 {
        let mut sequence = Sequence::new(model.state().unwrap());
        step((&model, model.config()), &mut sequence, &tokens[..10]);
        // A check of five rows, the last two not the prompt's.
        let mut guesses = tokens[10..15].to_vec();
        guesses[3..].iter_mut().for_each(|t| *t = (*t + 1) % 64);
        let check = (StepShape::Verify { draft: 4 }, Scored::Every, kept);
        let commit = run((&model, model.config()), &mut sequence, &guesses, check).1;
        assert_eq!(commit, Commit::Truncated);
        // As a sequence that never guessed, of the same tokens.
        let next = tokens[16];
        let row = step((&model, model.config()), &mut sequence, &[next]);
        let mut serial = Sequence::new(model.state().unwrap());
        let prefix = [&tokens[..10], &guesses[..kept]].concat();
        step((&model, model.config()), &mut serial, &prefix);
        let want = step((&model, model.config()), &mut serial, &[next]);
        assert_eq!(bits(&row), bits(&want), "{kept}");
    }
    let mut trunk = Sequence::new(model.state().unwrap());
    step((&model, model.config()), &mut trunk, &tokens[..9]);
    let made = trunk.checkpoint();
    step((&model, model.config()), &mut trunk, &[1, 2, 3]);
    let mut branch = Sequence::new(model.state().unwrap());
    branch.restore(made).ok().unwrap();
    let rest = step((&model, model.config()), &mut branch, &tokens[9..]);
    assert_eq!(bits(&rest), bits(&all[9 * vocab..]));
}

#[test]
fn a_prompt_scores_its_last_row_alone_as_every_row() {
    for kind in ["moe", "dense"] {
        let source = source(kind);
        let tokens = tokens(&source);
        let config = config(kind);
        let vocab = config.vocab;
        let (all, last) = if kind == "moe" {
            let model = moe(&source, &config);
            let all = step(
                (&model, model.config()),
                &mut Sequence::new(model.state().unwrap()),
                &tokens,
            );
            let shape = (
                StepShape::Prefill {
                    tokens: tokens.len(),
                },
                Scored::Last,
                tokens.len(),
            );
            (
                all,
                run(
                    (&model, model.config()),
                    &mut Sequence::new(model.state().unwrap()),
                    &tokens,
                    shape,
                )
                .0,
            )
        } else {
            let model = dense(&source, &config);
            let all = step(
                (&model, model.config()),
                &mut Sequence::new(model.state().unwrap()),
                &tokens,
            );
            let shape = (
                StepShape::Prefill {
                    tokens: tokens.len(),
                },
                Scored::Last,
                tokens.len(),
            );
            (
                all,
                run(
                    (&model, model.config()),
                    &mut Sequence::new(model.state().unwrap()),
                    &tokens,
                    shape,
                )
                .0,
            )
        };
        assert_eq!(
            bits(&last),
            bits(&all[(tokens.len() - 1) * vocab..]),
            "{kind}"
        );
    }
}

/// Every row of `matrix`, `rows` of `width`, as `f32`.
fn every_row(
    backend: Backend,
    matrix: &rheon_backend_cpu::Matrix,
    rows: usize,
    width: usize,
) -> Vec<f32> {
    let ids: Vec<u8> = (0..u32::try_from(rows).unwrap())
        .flat_map(u32::to_le_bytes)
        .collect();
    let mut out = backend
        .alloc(&rheon_core::TensorDesc::new(DType::F32, [rows, width]))
        .unwrap();
    let queue = backend.new_queue().unwrap();
    let mut batch = queue.batch();
    Embedding::<Dense>::embed(
        &backend,
        &mut batch,
        DType::F32,
        matrix,
        &Buffer::from_bytes(ids),
        &mut out,
    )
    .unwrap();
    queue.commit(batch).wait_host().unwrap();
    out.to_f32s()
}

#[test]
fn tables_in_shards_are_the_whole() {
    let source = source("moe");
    let backend = Backend::new();
    let loader = Loader {
        backend: &backend,
        format: &Dense,
        source: &*source,
    };
    let table = "model.layers.1.ple.ple_embedding";
    let shard = |i: usize| format!("{table}.ngram_embedding.shard_{i}");
    let shards: Vec<String> = (0..11).map(shard).collect();
    let rows = |matrix| every_row(backend, &matrix, 1032, 2);
    let whole = rows(loader.matrix(&format!("{table}.whole"), 1032, 2).unwrap());
    assert_eq!(rows(loader.joined(&shards, [1032, 2]).unwrap()), whole);
    // As names sort, `shard_10` after `shard_1`: other rows. And too few aren't the matrix.
    let mut sorted = shards.clone();
    sorted.sort();
    assert_ne!(sorted, shards);
    assert_ne!(rows(loader.joined(&sorted, [1032, 2]).unwrap()), whole);
    assert!(loader.joined(&shards[..10], [1032, 2]).is_err());
}

/// The fixture's tensors, each n-gram table whole as one `.weight`, its shards hidden.
struct Whole<'a>(&'a Safetensors<Vec<u8>>);

impl TensorSource for Whole<'_> {
    fn tensor(&self, name: &str) -> Option<TensorView<'_>> {
        if name.contains(".ngram_embedding.shard_") {
            return None;
        }
        match name.strip_suffix(".ngram_embedding.weight") {
            Some(table) => TensorSource::tensor(self.0, &format!("{table}.whole.weight")),
            None => TensorSource::tensor(self.0, name),
        }
    }

    fn raw(&self, name: &str) -> Option<(&str, &[usize], &[u8])> {
        TensorSource::raw(self.0, name)
    }
}

/// The model with experts of `config`, of `tensors`, its tables' rows gathered by the host from a made-up table if `from_host`; and
/// the names its opener was asked for, in order.
fn with_rows(
    source: &Source,
    tensors: &impl TensorSource,
    config: &Config,
    from_host: bool,
) -> (WithRows, Vec<Vec<String>>) {
    let asked = Mutex::new(Vec::new());
    let open = |names: &[String]| {
        asked.lock().unwrap().push(names.to_vec());
        HostRows::of(tensors, names)
    };
    let (backend, catalog, store) = every_expert(source, config).unwrap();
    let routed = |_: &Backend, _: &ExpertCatalog<Experts<Dense>>, _: &Resident<Backend>| Ok(OnHost);
    let held = (catalog, store);
    let model = load_with_rows(
        backend,
        config,
        &Dense,
        tensors,
        held,
        routed,
        from_host.then_some(&open),
    );
    (model.unwrap(), asked.into_inner().unwrap())
}

/// Stages of a step of one row, planned with `config`, that make ids of rows for the host or bind the rows it gathered.
fn host_stages(config: &Config) -> usize {
    let shape = StepShape::Decode { sequences: 1 };
    let plan = WithRows::plan(config, shape, &mut PlanCtx::new(&Backend::new())).unwrap();
    (plan.stages().iter())
        .filter(|stage| {
            matches!(
                stage.block,
                Block::TokenIds { .. } | Block::TokenRows { .. }
            )
        })
        .count()
}

/// Loaded from `tensors` with an opener, the model asks it for `names`, one list a layer of n-grams, takes rows from the host and gives
/// `want`; without one, it asks nothing, takes none and gives the same.
fn opened_as(source: &Source, tensors: &impl TensorSource, names: &[Vec<String>], want: &[u32]) {
    let (config, tokens) = (config("moe"), tokens(source));
    let (model, asked) = with_rows(source, tensors, &config, true);
    assert_eq!(asked, names);
    assert_eq!(host_stages(model.config()), 2 * names.len());
    let mut sequence = Sequence::new(model.state().unwrap());
    assert_eq!(
        bits(&step((&model, model.config()), &mut sequence, &tokens)),
        want
    );
    let (model, asked) = with_rows(source, tensors, &config, false);
    assert_eq!(asked, Vec::<Vec<String>>::new());
    assert_eq!(host_stages(model.config()), 0);
    let mut sequence = Sequence::new(model.state().unwrap());
    assert_eq!(
        bits(&step((&model, model.config()), &mut sequence, &tokens)),
        want
    );
}

#[test]
fn an_opener_is_asked_for_each_layers_tables_in_order_and_only_then_are_rows_the_hosts() {
    let source = source("moe");
    let config = config("moe");
    let memory = moe(&source, &config);
    assert_eq!(host_stages(memory.config()), 0);
    let mut sequence = Sequence::new(memory.state().unwrap());
    let want = bits(&step(
        (&memory, memory.config()),
        &mut sequence,
        &tokens(&source),
    ));
    let prefix = rheon_arch_qwen4::names::<Dense>(&*source).unwrap().prefix;
    let layers = &config.ngrams.as_ref().unwrap().layers;
    assert_ne!(layers.len(), 0);
    let table = |layer: usize| format!("{prefix}layers.{layer}.ple.ple_embedding.ngram_embedding");
    // In shards, in their order, not as names sort.
    let shards: Vec<Vec<String>> = (layers.iter())
        .map(|&l| {
            (0..11)
                .map(|i| format!("{}.shard_{i}.weight", table(l)))
                .collect()
        })
        .collect();
    opened_as(&source, &*source, &shards, &want);
    // Whole.
    let whole: Vec<Vec<String>> = (layers.iter())
        .map(|&l| vec![format!("{}.weight", table(l))])
        .collect();
    opened_as(&source, &Whole(&source), &whole, &want);
}

#[test]
fn last_rows_picked_after_the_last_mix_are_the_same() {
    let source = source("moe");
    let tokens = tokens(&source);
    let model = moe(&source, &config("moe"));
    let config = model.config();
    let all = step(
        (&model, config),
        &mut Sequence::new(model.state().unwrap()),
        &tokens,
    );
    // Picked from the merged rows before the head, as a pass may place it.
    let backend = Backend::new();
    let shape = StepShape::Prefill {
        tokens: tokens.len(),
    };
    let mut plan = <Moe as rheon_core::Architecture<Backend>>::plan(
        config,
        shape,
        &mut PlanCtx::new(&backend),
    )
    .unwrap();
    let at = plan
        .stages()
        .iter()
        .position(|s| s.block == Block::Head)
        .unwrap();
    let picks = plan.value(Block::LastRows { mix: false }.signature().outputs[0]);
    let head = &mut plan.stages_mut()[at];
    let rows = std::mem::replace(&mut head.inputs[0], picks);
    let origin = plan.stages()[at].origin;
    let stage = rheon_core::ir::Stage::new(
        Block::LastRows { mix: false },
        rheon_core::ir::Lane::Gpu,
        vec![rows],
        vec![picks],
        Vec::new(),
        origin,
    );
    plan.stages_mut().insert(at, stage);
    let (cuts, lands) = model.cuts(&plan);
    let queue = backend.new_queue().unwrap();
    let mut sequence = Sequence::new(model.state().unwrap());
    let mut step = Step::new(&queue);
    step.stage(&mut sequence, tokens.len()).unwrap();
    let mut values = Bindings::new(&plan);
    let bytes = tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
    values
        .bind(plan.inputs()[0], Bound::Buffer(Buffer::from_bytes(bytes)))
        .unwrap();
    let mut lands = lands.iter();
    step.encode_segmented(
        &queue,
        &plan,
        &Arch(&model),
        &mut values,
        &[&sequence],
        &cuts,
        |at, values| model.land(at, lands.next().unwrap(), values),
    )
    .unwrap();
    let done = step.submit(&queue).unwrap();
    done.done().wait_host().unwrap();
    done.finish(&mut [&mut sequence], &[tokens.len()]).unwrap();
    let bytes = values
        .buffer(plan.stages().last().unwrap().outputs[0])
        .unwrap()
        .to_bytes();
    let (t, _) = model.scores();
    let view = TensorView::new(
        rheon_core::TensorDesc::new(t, [bytes.len() / t.size_bytes()]),
        &bytes,
    )
    .unwrap();
    let vocab = config.vocab;
    assert_eq!(
        bits(&view.to_f32s().unwrap()),
        bits(&all[(tokens.len() - 1) * vocab..])
    );
}

/// A prompt chunk of `tokens`, which scores nothing.
fn prompt(
    model: &Moe,
    sequence: &mut Sequence<<Moe as rheon_core::Architecture<Backend>>::State, Backend>,
    tokens: &[u32],
) {
    let shape = StepShape::Prefill {
        tokens: tokens.len(),
    };
    let ran = guessing(
        (model, model.config()),
        sequence,
        tokens,
        (shape, Scored::Nothing, tokens.len()),
        Asked::default(),
    );
    assert_eq!(ran.commit.unwrap(), Commit::Truncated);
}

/// Decodes `tokens` from `from` on, but the last, a token a step, each read after its step as the prompt has it: the trunk's scores and
/// the guess of each step.
fn decode(
    model: &Moe,
    sequence: &mut Sequence<<Moe as rheon_core::Architecture<Backend>>::State, Backend>,
    tokens: &[u32],
    from: usize,
) -> (Vec<f32>, Vec<f32>) {
    let (mut scores, mut guesses) = (Vec::new(), Vec::new());
    for at in from..tokens.len() - 1 {
        let ran = guessing(
            (model, model.config()),
            sequence,
            &[tokens[at]],
            (StepShape::Decode { sequences: 1 }, Scored::Every, 1),
            Asked {
                next: Some((1, tokens[at + 1])),
                ..Asked::default()
            },
        );
        assert_eq!(ran.commit.unwrap(), Commit::Truncated);
        scores.extend(ran.scores);
        guesses.extend(ran.guess);
    }
    (scores, guesses)
}

/// The keys of the complete blocks of the index of the layer that guesses, as it keeps them.
fn pooled(
    model: &Moe,
    sequence: &Sequence<<Moe as rheon_core::Architecture<Backend>>::State, Backend>,
) -> Vec<f32> {
    let c = model.config();
    let state = c.layers.len() + c.ngrams.as_ref().map_or(0, |n| n.layers.len());
    let Some(KeptPaired::Pairs {
        inner: Or::Second((_, kept)),
        ..
    }) = sequence.state().kept(state)
    else {
        panic!("the pairs' state")
    };
    let index = c.index.unwrap().index;
    let width = index.dim * DType::BF16.size_bytes();
    let bytes: Vec<u8> = kept
        .pooled()
        .flat_map(
            |CacheRows {
                 buffer,
                 start,
                 rows,
             }| buffer.to_bytes()[start * width..(start + rows) * width].to_vec(),
        )
        .collect();
    let desc = rheon_core::TensorDesc::new(DType::BF16, [bytes.len() / 2]);
    TensorView::new(desc, &bytes).unwrap().to_f32s().unwrap()
}

#[test]
fn the_layer_that_guesses_is_the_authors() {
    let source = source("moe");
    let tokens = tokens(&source);
    let model = moe(&source, &guessing_config());
    let vocab = model.config().vocab;
    let mut sequence = Sequence::new(model.state().unwrap());
    let (_, guesses) = decode(&model, &mut sequence, &tokens, 0);
    let want = source.require("mtp.logits").unwrap().to_f32s().unwrap();
    // A layer past the trunk's four, each within 1/256 of a logit.
    let bound = 5.0 / 256.0;
    let far = off(&guesses, &want);
    assert!(far <= bound, "{far}");
    // The same picks, where the authors' best two are further apart than both could be off.
    let clear: Vec<_> = (want.chunks(vocab).enumerate())
        .filter(|(_, row)| {
            let mut sorted = row.to_vec();
            sorted.sort_by(|a, b| b.total_cmp(a));
            sorted[0] - sorted[1] > 2.0 * bound * sorted[0].abs().max(1.0)
        })
        .map(|(pair, _)| pair)
        .collect();
    // Most are: this model's logits are small.
    assert!(2 * clear.len() > want.len() / vocab, "{clear:?}");
    let (ours, theirs) = (picks(&guesses, vocab), picks(&want, vocab));
    for pair in clear {
        assert_eq!(ours[pair], theirs[pair], "{pair}");
    }
    // The blocks' keys turned a place past their first pair's, those starting at places 1 and 5 among them.
    let keys = pooled(&model, &sequence);
    let want = source.require("mtp.pooled").unwrap().to_f32s().unwrap();
    let far = off(&keys, &want);
    assert!(far <= 5.0 / 256.0, "{far}");
}

#[test]
fn guesses_after_a_prompt_in_pieces_are_those_of_decoding() {
    let source = source("moe");
    let tokens = tokens(&source);
    let model = moe(&source, &guessing_config());
    let vocab = model.config().vocab;
    let mut whole = Sequence::new(model.state().unwrap());
    let (scores, guesses) = decode(&model, &mut whole, &tokens, 0);
    // Cuts across the index's blocks of pairs, 3 and 4 among them; and a prompt of one token.
    for cuts in [&[3, 5, 11][..], &[1]] {
        let mut pieces = Sequence::new(model.state().unwrap());
        let mut start = 0;
        for &end in cuts {
            prompt(&model, &mut pieces, &tokens[start..end]);
            start = end;
        }
        let (rest, after) = decode(&model, &mut pieces, &tokens, start);
        assert_eq!(bits(&rest), bits(&scores[start * vocab..]), "{cuts:?}");
        assert_eq!(bits(&after), bits(&guesses[start * vocab..]), "{cuts:?}");
        assert_eq!(
            bits(&pooled(&model, &pieces)),
            bits(&pooled(&model, &whole))
        );
    }
}

#[test]
fn a_check_kept_in_part_and_a_fork_guess_as_never_guessed() {
    let source = source("moe");
    let tokens = tokens(&source);
    let model = moe(&source, &guessing_config());
    let vocab = model.config().vocab;
    let mut whole = Sequence::new(model.state().unwrap());
    let (_, guesses) = decode(&model, &mut whole, &tokens, 0);
    for kept in 1..=4 {
        let mut sequence = Sequence::new(model.state().unwrap());
        prompt(&model, &mut sequence, &tokens[..10]);
        // A check of four rows, those after the kept ones not the prompt's.
        let mut checked = tokens[10..14].to_vec();
        checked[kept..].iter_mut().for_each(|t| *t = (*t + 1) % 64);
        let next = tokens[10 + kept];
        let ran = guessing(
            (&model, model.config()),
            &mut sequence,
            &checked,
            (StepShape::Verify { draft: 3 }, Scored::Every, kept),
            Asked {
                next: Some((kept, next)),
                ..Asked::default()
            },
        );
        assert_eq!(ran.commit.unwrap(), Commit::Truncated);
        let at = 10 + kept - 1;
        assert_eq!(
            bits(&ran.guess),
            bits(&guesses[at * vocab..(at + 1) * vocab]),
            "{kept}"
        );
        let (_, rest) = decode(&model, &mut sequence, &tokens, 10 + kept);
        assert_eq!(bits(&rest), bits(&guesses[(10 + kept) * vocab..]), "{kept}");
        assert_eq!(
            bits(&pooled(&model, &sequence)),
            bits(&pooled(&model, &whole))
        );
    }
    // A fork past the index's budget, back to before another branch.
    let mut trunk = Sequence::new(model.state().unwrap());
    prompt(&model, &mut trunk, &tokens[..9]);
    let made = trunk.checkpoint();
    prompt(&model, &mut trunk, &[1, 2, 3]);
    let mut branch = Sequence::new(model.state().unwrap());
    branch.restore(made).ok().unwrap();
    let (_, rest) = decode(&model, &mut branch, &tokens, 9);
    assert_eq!(bits(&rest), bits(&guesses[9 * vocab..]));
}

#[test]
fn a_check_kept_other_than_it_decided_keeps_nothing() {
    let source = source("moe");
    let tokens = tokens(&source);
    let model = moe(&source, &guessing_config());
    let mut sequence = Sequence::new(model.state().unwrap());
    prompt(&model, &mut sequence, &tokens[..10]);
    let before = pooled(&model, &sequence);
    let ran = guessing(
        (&model, model.config()),
        &mut sequence,
        &tokens[10..14],
        (StepShape::Verify { draft: 3 }, Scored::Every, 3),
        Asked {
            next: Some((2, tokens[12])),
            ..Asked::default()
        },
    );
    assert!(ran.commit.is_err());
    assert_eq!(sequence.position(), 10);
    assert_eq!(bits(&pooled(&model, &sequence)), bits(&before));
}

#[test]
fn the_trunk_scores_the_same_with_the_layer_that_guesses_on_and_off() {
    let source = source("moe");
    let tokens = tokens(&source);
    let off = moe(&source, &config("moe"));
    let on = moe(&source, &guessing_config());
    let mut plain = Sequence::new(off.state().unwrap());
    let mut want = step((&off, off.config()), &mut plain, &tokens[..10]);
    for &token in &tokens[10..tokens.len() - 1] {
        want.extend(step((&off, off.config()), &mut plain, &[token]));
    }
    let mut guessed = Sequence::new(on.state().unwrap());
    let shape = StepShape::Prefill { tokens: 10 };
    let first = guessing(
        (&on, on.config()),
        &mut guessed,
        &tokens[..10],
        (shape, Scored::Every, 10),
        Asked::default(),
    );
    let (rest, _) = decode(&on, &mut guessed, &tokens, 10);
    assert_eq!(bits(&[first.scores, rest].concat()), bits(&want));
}

#[test]
fn sequences_that_decode_together_guess_as_each_alone() {
    let source = source("moe");
    let tokens = tokens(&source);
    let model = moe(&source, &guessing_config());
    let config = model.config();
    let vocab = config.vocab;
    let mut whole = Sequence::new(model.state().unwrap());
    let (_, guesses) = decode(&model, &mut whole, &tokens, 0);
    // One after a prompt, its last row waiting; one decoded, none waiting.
    let mut waiting = Sequence::new(model.state().unwrap());
    prompt(&model, &mut waiting, &tokens[..6]);
    let mut decoded = Sequence::new(model.state().unwrap());
    prompt(&model, &mut decoded, &tokens[..2]);
    decode(&model, &mut decoded, &tokens[..4], 2);
    let backend = Backend::new();
    let shape = StepShape::Decode { sequences: 2 };
    let plan = <Moe as rheon_core::Architecture<Backend>>::plan(
        config,
        shape,
        &mut PlanCtx::new(&backend),
    )
    .unwrap();
    let Some(Draft::Decided { after, .. }) = model.draft(&plan, false) else {
        panic!("a guess")
    };
    let read = [(&waiting, 6), (&decoded, 3)].map(|(sequence, at)| {
        model
            .decided_after(sequence.state(), &[tokens[at]], 1, tokens[at + 1])
            .unwrap()
    });
    let queue = backend.new_queue().unwrap();
    let mut step = Step::new(&queue);
    step.stage(&mut waiting, 1).unwrap();
    step.stage(&mut decoded, 1).unwrap();
    let mut values = Bindings::new(&plan);
    let upload =
        |tokens: &[u32]| Buffer::from_bytes(tokens.iter().flat_map(|t| t.to_le_bytes()).collect());
    values
        .bind(
            plan.inputs()[0],
            Bound::Buffer(upload(&[tokens[6], tokens[3]])),
        )
        .unwrap();
    values
        .bind(after, Bound::Buffer(upload(&read.concat())))
        .unwrap();
    let (cuts, lands) = model.cuts(&plan);
    let mut lands = lands.iter();
    step.encode_segmented(
        &queue,
        &plan,
        &Arch(&model),
        &mut values,
        &[&waiting, &decoded],
        &cuts,
        |at, values| model.land(at, lands.next().unwrap(), values),
    )
    .unwrap();
    let done = step.submit(&queue).unwrap();
    done.done().wait_host().unwrap();
    done.finish(&mut [&mut waiting, &mut decoded], &[1, 1])
        .unwrap();
    let guess = plan
        .stages()
        .iter()
        .filter(|stage| stage.block == Block::Head)
        .nth(1)
        .unwrap();
    let bytes = values.buffer(guess.outputs[0]).unwrap().to_bytes();
    let (t, _) = model.scores();
    let desc = rheon_core::TensorDesc::new(t, [bytes.len() / t.size_bytes()]);
    let both = TensorView::new(desc, &bytes).unwrap().to_f32s().unwrap();
    assert_eq!(bits(&both[..vocab]), bits(&guesses[6 * vocab..7 * vocab]));
    assert_eq!(bits(&both[vocab..]), bits(&guesses[3 * vocab..4 * vocab]));
    // And each goes on as alone.
    let (_, rest) = decode(&model, &mut waiting, &tokens, 7);
    assert_eq!(bits(&rest), bits(&guesses[7 * vocab..]));
}

#[test]
fn a_prompt_chunk_kept_in_part_waits_with_its_last_kept_row() {
    let source = source("moe");
    let tokens = tokens(&source);
    let model = moe(&source, &guessing_config());
    let vocab = model.config().vocab;
    let mut whole = Sequence::new(model.state().unwrap());
    let (_, guesses) = decode(&model, &mut whole, &tokens, 0);
    // Four rows staged as a check's are, two kept, after which one pair is.
    let mut sequence = Sequence::new(model.state().unwrap());
    let ran = guessing(
        (&model, model.config()),
        &mut sequence,
        &tokens[..4],
        (StepShape::Prefill { tokens: 4 }, Scored::Nothing, 2),
        Asked {
            after: Some(&tokens[1..2]),
            checked: true,
            ..Asked::default()
        },
    );
    assert_eq!(ran.commit.unwrap(), Commit::Truncated);
    let (_, rest) = decode(&model, &mut sequence, &tokens, 2);
    assert_eq!(bits(&rest), bits(&guesses[2 * vocab..]));
}

/// The moe fixture with its first n-gram layer's hash buffers as checkpoints keep them, each of `dtype` (of 4 bytes if `I32`, else of
/// 8), with `part`'s first value raised by one if it's given, and with a leading 1 in its shape if `reshaped`.
fn with_hash(config: &Config, dtype: &str, part: Option<&str>, reshaped: bool) -> Source {
    let bytes = fs::read(fixture("moe.safetensors")).unwrap();
    let n = usize::try_from(u64::from_le_bytes(bytes[..8].try_into().unwrap())).unwrap();
    let mut header: serde_json::Map<String, Value> =
        serde_json::from_slice(&bytes[8..8 + n]).unwrap();
    let mut data = bytes[8 + n..].to_vec();
    let (hash, _) = hash(config.ngrams.as_ref().unwrap(), config.vocab, 0).unwrap();
    let parts = [
        ("layer_multipliers", hash.multipliers),
        ("ngram_heads_vocab_sizes", hash.sizes),
        ("ngram_heads_offsets", hash.offsets),
    ];
    for (name, mut values) in parts {
        if part == Some(name) {
            values[0] += 1;
        }
        let start = data.len();
        if dtype == "I32" {
            data.extend(values.iter().flat_map(|v| v.to_le_bytes()[..4].to_vec()));
        } else {
            data.extend(values.iter().flat_map(|v| v.to_le_bytes()));
        }
        let shape = if reshaped {
            vec![1, values.len()]
        } else {
            vec![values.len()]
        };
        header.insert(
            format!("model.layers.1.ple.ple_embedding.{name}"),
            serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [start, data.len()]}),
        );
    }
    let mut header = serde_json::to_vec(&header).unwrap();
    header.resize(header.len().next_multiple_of(8), b' ');
    let mut out = (header.len() as u64).to_le_bytes().to_vec();
    out.extend(header);
    out.extend(data);
    Arc::new(Safetensors::parse(out).unwrap())
}

#[test]
fn hash_buffers_kept_in_a_checkpoint_must_be_the_settings() {
    let config = config("moe");
    loaded(&with_hash(&config, "I64", None, false), &config).unwrap();
    for part in [
        "layer_multipliers",
        "ngram_heads_vocab_sizes",
        "ngram_heads_offsets",
    ] {
        let Err(error) = loaded(&with_hash(&config, "I64", Some(part), false), &config) else {
            panic!("{part} unlike the settings loads");
        };
        assert!(error.to_string().contains(part), "{error}");
    }
    // Of another type, raw or a tensor's, or of another shape.
    for (dtype, reshaped, why) in [
        ("U64", false, "not I64"),
        ("I32", false, "not I64"),
        ("I64", true, "not ["),
    ] {
        let Err(error) = loaded(&with_hash(&config, dtype, None, reshaped), &config) else {
            panic!("buffers of {dtype}, reshaped {reshaped}, load");
        };
        assert!(error.to_string().contains(why), "{error}");
    }
}

/// The catalog of the made-up model with experts, as `config` has it, and a store of it with every expert loaded.
fn held_store(config: &Config) -> (Arc<ExpertCatalog<Experts<Dense>>>, Resident<Backend>) {
    let source = source("moe");
    let catalog = Arc::new(catalog(config, &Dense, &source).unwrap());
    let reader = SourceReader::new(Arc::clone(&catalog), Arc::clone(&source));
    let keys = catalog.layers().flat_map(|(layer, experts)| {
        (0..experts.count()).map(move |e| ExpertKey {
            layer,
            expert: u16::try_from(e).unwrap(),
        })
    });
    let store = Resident::load(&Backend::new(), &reader, keys).unwrap();
    (catalog, store)
}

/// Each router of the made-up model on the host, ranking as its route does.
fn gates() -> BTreeMap<u16, Gate<Softmax, Best>> {
    let (config, source) = (config("moe"), source("moe"));
    let FeedKind::Experts { experts, .. } = config.feed else {
        panic!("a model without experts");
    };
    let (dtype, routers) = routers(&config, &Dense, &source).unwrap();
    let gate = |weight| Gate::new(weight, experts, dtype, Vec::new()).unwrap();
    routers
        .into_iter()
        .map(|(layer, weight)| (layer, gate(weight)))
        .collect()
}

/// What to guess: `counts` for the next layers, every expert of the next one from `many` rows, measuring rows that pick `measure`.
const fn far(counts: Vec<usize>, many: usize, measure: Option<usize>) -> Far {
    Far {
        counts,
        per_row: false,
        every_row: true,
        many,
        keep_late: true,
        measure,
    }
}

/// A guesser for `store` with `gates`, as `far` says, of the experts `owns` names.
fn lookahead<S: Score, P: Pick>(
    store: Arc<Resident<Backend>>,
    gates: BTreeMap<u16, Gate<S, P>>,
    far: Far,
    owns: impl Fn(ExpertKey) -> bool,
) -> Arc<Lookahead<Backend, Resident<Backend>>> {
    Arc::new(Lookahead::new(store, gates, far, owns).unwrap())
}

/// The made-up model's experts a layer, and how many a row picks.
fn experts_and_top() -> (usize, usize) {
    let FeedKind::Experts { experts, top, .. } = config("moe").feed else {
        panic!("a model without experts");
    };
    (experts, top)
}

/// A store of the made-up model with every expert loaded.
fn a_store() -> Arc<Resident<Backend>> {
    Arc::new(held_store(&config("moe")).1)
}

/// One row of the made-up model's width, as a router sees it.
fn a_row() -> Vec<u8> {
    let hidden = config("moe").hidden;
    let values = (0..u16::try_from(hidden).unwrap()).map(|i| (f32::from(i) * 0.37).sin());
    values.flat_map(f32::to_le_bytes).collect()
}

/// `rows` rows of the made-up model's width.
fn rows(rows: usize) -> Vec<u8> {
    a_row().repeat(rows)
}

#[test]
fn a_layer_that_cant_be_guessed_is_passed_over() {
    let (experts, top) = experts_and_top();
    let mut gates = gates();
    // Layer 2 can't be guessed: layer 3 still is, from layer 0.
    gates.remove(&2);
    let guesses = lookahead(
        a_store(),
        gates,
        far(vec![experts; 3], 4, Some(top)),
        |_| true,
    );
    guesses.saw(0, &a_row(), DType::F32, 1);
    // Once the guesser has dealt with everything before.
    guesses.accuracy();
    let held = |layer| guesses.holds(ExpertKey { layer, expert: 0 });
    assert_eq!([held(1), held(2), held(3)], [true, false, true]);
}

#[test]
fn a_prompt_reads_the_nearest_layer_with_a_router() {
    let mut gates = gates();
    gates.remove(&1);
    let guesses = lookahead(a_store(), gates, far(vec![1; 3], 4, None), |_| true);
    guesses.saw(0, &rows(4), DType::F32, 4);
    let (experts, _) = experts_and_top();
    let held = |expert| guesses.holds(ExpertKey { layer: 2, expert });
    assert!((0..u16::try_from(experts).unwrap()).all(held));
}

#[test]
fn routes_by_token_guess_nothing() {
    let (config, source) = (config("moe"), source("moe"));
    let (experts, top) = experts_and_top();
    let (dtype, routers) = routers(&config, &Dense, &source).unwrap();
    let table: Vec<u16> = (0..u16::try_from(experts).unwrap()).collect();
    let gates: BTreeMap<u16, Gate<Raw, Table>> = (routers.into_iter())
        .map(|(layer, weight)| {
            (
                layer,
                Gate::new(weight, experts, dtype, table.clone()).unwrap(),
            )
        })
        .collect();
    let guesses = lookahead(
        a_store(),
        gates,
        far(vec![experts; 2], 4, Some(top)),
        |_| true,
    );
    // A prompt and a decoded row.
    guesses.saw(0, &rows(4), DType::F32, 4);
    guesses.saw(0, &a_row(), DType::F32, 1);
    guesses.accuracy();
    assert_eq!(guesses.counts(), [0, 0]);
}

#[test]
fn a_nearer_guess_of_nothing_keeps_what_a_farther_one_holds() {
    let (experts, top) = experts_and_top();
    // Layer 1's row ranks this expert of layer 2 best; another rank runs it.
    let theirs = gates()[&2].best(&rows_of(&a_row()), 1)[0];
    let owns = move |key: ExpertKey| key.layer != 2 || key.expert != theirs;
    for counts in [vec![0, experts], vec![1, experts]] {
        let guesses = lookahead(a_store(), gates(), far(counts.clone(), 4, Some(top)), owns);
        // Layer 2's experts, guessed from layer 0; then, from layer 1, none of it, or only one this rank doesn't run.
        guesses.saw(0, &a_row(), DType::F32, 1);
        guesses.accuracy();
        guesses.asked(1);
        guesses.saw(1, &a_row(), DType::F32, 1);
        guesses.accuracy();
        let mine = u16::from(theirs == 0);
        assert!(
            guesses.holds(ExpertKey {
                layer: 2,
                expert: mine
            }),
            "{counts:?}"
        );
        assert!(
            guesses.holds(ExpertKey {
                layer: 3,
                expert: 0
            }),
            "{counts:?}"
        );
    }
}

/// The values of a row's bytes.
fn rows_of(x: &[u8]) -> Vec<f32> {
    let (values, _) = x.as_chunks::<4>();
    values.iter().map(|&b| f32::from_le_bytes(b)).collect()
}

/// Every layer's routed experts run as stored, whatever the step: as the decoder plans them.
#[test]
fn routed_experts_run_stored() {
    let config = config("moe");
    for layer in 0..4 {
        let all = ExpertArithmetic::<Experts<Dense>>::expert_arithmetic(&config, layer);
        assert_eq!(all, [RecordArithmetic::default()]);
    }
}
