//! The made-up DeepSeek-V4.1 whole (`fixtures/generate.py`): its logits against the authors' code, run as they run it, layer by layer;
//! and within rheon, the same whatever the cuts, checks and sequences beside.

mod common;
#[path = "../../rheon-decoder/tests/host/mod.rs"]
mod host;

use std::{assert_matches, fs, sync::Arc};

use common::{fixture, fixtures, ints};
use host::HostRows;
use rheon_arch_deepseek4::{Config, DeepSeek, Experts, attention, catalog, load, token_map};
use rheon_backend_cpu::{Backend, Buffer};
use rheon_core::{
    Architecture as _, Backend as _, Completion as _, DType, Drive as _, ExpertCatalog, ExpertKey,
    Profile, Sequence, Step, TensorSource as _, TensorView,
    ir::{Bindings, Block, Bound, PlanCtx, Scored, StepShape},
    lower::Arch,
};
use rheon_experts::{Resident, SourceReader};
use rheon_layers_attn::Weighting;
use rheon_layers_moe::OnHost;
use rheon_quant_fp::{BlockFloat, ScaledRows};
use rheon_states::{KeptPaired, Or};
use rheon_tokens::Tokens;

/// The made-up model, its n-gram tables' rows gathered by the host.
type Model =
    DeepSeek<Backend, BlockFloat, Resident<Backend>, OnHost, ScaledRows<HostRows, HostRows>>;

/// The fixture's settings, cut to their first `layers` layers.
fn config(layers: usize) -> Config {
    let text = fs::read_to_string(fixtures().join("model.json")).unwrap();
    let mut config: Config = serde_json::from_str(&text).unwrap();
    config.layers.truncate(layers);
    if let Some(n) = &mut config.ngrams {
        let kept: Vec<_> = (n.layers.iter().zip(&n.rows))
            .filter(|&(&l, _)| l < layers)
            .map(|(&l, &r)| (l, r))
            .collect();
        (n.layers, n.rows) = kept.into_iter().unzip();
    }
    if config.ngrams.as_ref().is_some_and(|n| n.layers.is_empty()) {
        config.ngrams = None;
    }
    config.candidates = config.candidates.filter(|&(at, _)| at < layers);
    config
}

/// The made-up model of `config`, every expert held.
fn model(config: &Config) -> Model {
    loaded(config, |map, count| (map, count), |rows| rows).unwrap()
}

/// The made-up model of `config`, its token map and count as `map` makes them of the tokenizer's, its tables' rows as `rows` makes
/// them of the checkpoint's.
fn loaded(
    config: &Config,
    map: impl FnOnce(Vec<u32>, u32) -> (Vec<u32>, u32),
    rows: impl Fn(Vec<u8>) -> Vec<u8>,
) -> rheon_core::Result<Model> {
    let source = Arc::new(fixture("model.safetensors"));
    let format = common::format();
    let catalog = Arc::new(catalog(config, &format, &*source)?);
    let reader = SourceReader::new(Arc::clone(&catalog), Arc::clone(&source));
    let keys = catalog.layers().flat_map(|(layer, experts)| {
        (0..experts.count()).map(move |e| ExpertKey {
            layer,
            expert: u16::try_from(e).unwrap(),
        })
    });
    let store = Resident::load(&Backend::new(), &reader, keys)?;
    let tokens = Tokens::from_tokenizer_json(fixtures().join("tokenizer.json"))
        .map_err(|e| rheon_core::Error::InvalidConfig(e.to_string()))?;
    let (ids, count) = token_map(&tokens)?;
    let (ids, count) = map(ids, count);
    let plane = |name: &String| -> rheon_core::Result<HostRows> {
        let view = source.require_any(name)?;
        let width = view.desc().shape[1];
        Ok(HostRows::new(DType::U8, width, rows(view.bytes().to_vec())))
    };
    let open = |names: &[String]| ScaledRows::new(plane(&names[0])?, plane(&names[1])?);
    let routed =
        |_: &Backend, _: &ExpertCatalog<Experts<BlockFloat>>, _: &Resident<Backend>| Ok(OnHost);
    let model = (catalog, store);
    load(
        Arc::new(Backend::new()),
        config,
        (&format, &*source),
        model,
        routed,
        ((&ids, count), &open),
    )
}

/// A sequence of the model.
type Seq = Sequence<<Model as rheon_core::Architecture<Backend>>::State, Backend>;

/// The scores of every row of a step of `shape` of `sequences`, each of its `tokens`, each keeping its first `accepted`; staged as a
/// check stages its rows if `checked`.
fn step_of(
    (model, config): (&Model, &Config),
    sequences: &mut [&mut Seq],
    tokens: &[&[u32]],
    (shape, accepted, checked): (StepShape, &[usize], bool),
) -> Vec<f32> {
    let backend = Backend::new();
    let plan = Model::plan(
        config,
        shape,
        &mut PlanCtx::new(&backend).scoring(Scored::Every),
    )
    .unwrap();
    let (cuts, lands) = model.cuts(&plan);
    let queue = backend.new_queue().unwrap();
    let mut step = Step::new(&queue);
    for (sequence, tokens) in sequences.iter_mut().zip(tokens) {
        if checked {
            step.stage_checked(sequence, tokens.len()).unwrap();
        } else {
            step.stage(sequence, tokens.len()).unwrap();
        }
    }
    let mut values = Bindings::new(&plan);
    let bytes = tokens
        .iter()
        .flat_map(|t| t.iter())
        .flat_map(|t| t.to_le_bytes())
        .collect();
    values
        .bind(plan.inputs()[0], Bound::Buffer(Buffer::from_bytes(bytes)))
        .unwrap();
    let mut lands = lands.iter();
    let staged: Vec<&Seq> = sequences.iter().map(|s| &**s).collect();
    step.encode_segmented(
        &queue,
        &plan,
        &Arch(model),
        &mut values,
        &staged,
        &cuts,
        |at, values| model.land(at, lands.next().unwrap(), values),
    )
    .unwrap();
    let done = step.submit(&queue).unwrap();
    done.done().wait_host().unwrap();
    done.finish(sequences, accepted).unwrap();
    let (t, _) = model.scores();
    let head = plan
        .stages()
        .iter()
        .find(|stage| stage.block == Block::Head)
        .unwrap();
    let bytes = values.buffer(head.outputs[0]).unwrap().to_bytes();
    let desc = rheon_core::TensorDesc::new(t, [bytes.len() / t.size_bytes()]);
    TensorView::new(desc, &bytes).unwrap().to_f32s().unwrap()
}

/// The scores of every row of `tokens`, a step of `sequence`, which keeps them all: a prompt chunk, or a token decoded.
fn step(model: (&Model, &Config), sequence: &mut Seq, tokens: &[u32]) -> Vec<f32> {
    let shape = if tokens.len() == 1 {
        StepShape::Decode { sequences: 1 }
    } else {
        StepShape::Prefill {
            tokens: tokens.len(),
        }
    };
    step_of(
        model,
        &mut [sequence],
        &[tokens],
        (shape, &[tokens.len()], false),
    )
}

/// The fixture's tokens and the rows of its prompt.
fn tokens() -> (Vec<u32>, usize) {
    let r = fixture("model_run.safetensors");
    let tokens = ints(&r, "tokens")
        .into_iter()
        .map(|t| u32::try_from(t).unwrap())
        .collect();
    (tokens, usize::try_from(ints(&r, "prompt")[0]).unwrap())
}

/// The logits of every row of `config`'s model over the fixture's tokens, a prompt then a token at a time.
fn logits(config: &Config) -> Vec<f32> {
    let model = model(config);
    let mut sequence = Sequence::new(model.state().unwrap());
    let (tokens, prompt) = tokens();
    let mut scores = step((&model, config), &mut sequence, &tokens[..prompt]);
    for &token in &tokens[prompt..] {
        scores.extend(step((&model, config), &mut sequence, &[token]));
    }
    scores
}

/// Each row's best token.
fn best(scores: &[f32], vocab: usize) -> Vec<u32> {
    scores
        .chunks(vocab)
        .map(|row| rheon_core::best_token(row.iter().copied()))
        .collect()
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

fn a_prompt_in_pieces_then_decoding_is_the_whole_as(profile: Profile) {
    let c = Config {
        profile,
        ..config(usize::MAX)
    };
    let model = model(&c);
    let (tokens, _) = tokens();
    let all = step(
        (&model, &c),
        &mut Sequence::new(model.state().unwrap()),
        &tokens,
    );
    // Cuts inside a group of two rows (at 5 and 9) and inside a candidate block (at 9, of entries 8 and 9).
    let mut pieces = Sequence::new(model.state().unwrap());
    let mut got = Vec::new();
    for (from, to) in [(0, 5), (5, 9), (9, 16)] {
        got.extend(step((&model, &c), &mut pieces, &tokens[from..to]));
    }
    for &token in &tokens[16..] {
        got.extend(step((&model, &c), &mut pieces, &[token]));
    }
    assert_eq!(bits(&got), bits(&all));
}

#[test]
fn a_prompt_in_pieces_then_decoding_is_the_whole() {
    for profile in [Profile::Replay, Profile::Native] {
        a_prompt_in_pieces_then_decoding_is_the_whole_as(profile);
    }
}

fn a_check_kept_in_none_part_or_whole_goes_on_as_a_replay_of_what_it_kept_as(profile: Profile) {
    let c = Config {
        profile,
        ..config(usize::MAX)
    };
    let model = model(&c);
    let (tokens, _) = tokens();
    for kept in [0, 1, 2, 4] {
        let mut checked = Sequence::new(model.state().unwrap());
        step((&model, &c), &mut checked, &tokens[..9]);
        // A check of four rows from inside a group, the last two not the prompt's.
        let mut guesses = tokens[9..13].to_vec();
        guesses[2..].iter_mut().for_each(|t| *t = (*t + 7) % 277);
        let check = (StepShape::Verify { draft: 3 }, &[kept][..], true);
        step_of((&model, &c), &mut [&mut checked], &[&guesses], check);
        let mut replayed = Sequence::new(model.state().unwrap());
        step(
            (&model, &c),
            &mut replayed,
            &[&tokens[..9], &guesses[..kept]].concat(),
        );
        // Each goes on the same, a token at a time.
        for &token in &tokens[20..26] {
            let (got, want) = (
                step((&model, &c), &mut checked, &[token]),
                step((&model, &c), &mut replayed, &[token]),
            );
            assert_eq!(bits(&got), bits(&want), "{kept} kept");
        }
    }
}

#[test]
fn a_check_kept_in_none_part_or_whole_goes_on_as_a_replay_of_what_it_kept() {
    for profile in [Profile::Replay, Profile::Native] {
        a_check_kept_in_none_part_or_whole_goes_on_as_a_replay_of_what_it_kept_as(profile);
    }
}

fn branches_from_inside_a_group_go_on_each_as_a_replay_of_its_own_as(profile: Profile) {
    let c = Config {
        profile,
        ..config(usize::MAX)
    };
    let model = model(&c);
    let (tokens, _) = tokens();
    let mut whole = Sequence::new(model.state().unwrap());
    let all = step((&model, &c), &mut whole, &tokens);
    let mut trunk = Sequence::new(model.state().unwrap());
    step((&model, &c), &mut trunk, &tokens[..9]);
    let made = trunk.checkpoint();
    // The trunk goes on with other tokens; a branch from its checkpoint with the fixture's.
    let other = [5, 17, 2, 40];
    let trunk_rows = step((&model, &c), &mut trunk, &other);
    let mut replay = Sequence::new(model.state().unwrap());
    let replayed = step(
        (&model, &c),
        &mut replay,
        &[&tokens[..9], &other[..]].concat(),
    );
    assert_eq!(bits(&trunk_rows), bits(&replayed[9 * c.vocab..]));
    assert_eq!(histories(&c, &trunk), histories(&c, &replay));
    let mut branch = Sequence::new(model.state().unwrap());
    branch.restore(made).ok().unwrap();
    let rest = step((&model, &c), &mut branch, &tokens[9..]);
    assert_eq!(bits(&rest), bits(&all[9 * c.vocab..]));
    assert_eq!(histories(&c, &branch), histories(&c, &whole));
}

#[test]
fn branches_from_inside_a_group_go_on_each_as_a_replay_of_its_own() {
    for profile in [Profile::Replay, Profile::Native] {
        branches_from_inside_a_group_go_on_each_as_a_replay_of_its_own_as(profile);
    }
}

fn a_later_token_changes_no_earlier_row_as(profile: Profile) {
    let c = Config {
        profile,
        ..config(usize::MAX)
    };
    let model = model(&c);
    let (mut tokens, _) = tokens();
    let all = step(
        (&model, &c),
        &mut Sequence::new(model.state().unwrap()),
        &tokens,
    );
    tokens[20] = (tokens[20] + 1) % 277;
    let changed = step(
        (&model, &c),
        &mut Sequence::new(model.state().unwrap()),
        &tokens,
    );
    assert_eq!(bits(&changed[..20 * c.vocab]), bits(&all[..20 * c.vocab]));
    assert_ne!(bits(&changed[20 * c.vocab..]), bits(&all[20 * c.vocab..]));
}

#[test]
fn a_later_token_changes_no_earlier_row() {
    for profile in [Profile::Replay, Profile::Native] {
        a_later_token_changes_no_earlier_row_as(profile);
    }
}

fn rows_beside_rows_of_other_lengths_decode_as_each_alone_as(profile: Profile) {
    let c = Config {
        profile,
        ..config(usize::MAX)
    };
    let model = model(&c);
    let (tokens, _) = tokens();
    // Sequences of 23, 11 and 4 rows, inside and at the ends of groups and blocks, then a token each.
    let lengths = [23, 11, 4];
    let made = |length: usize| {
        let mut sequence = Sequence::new(model.state().unwrap());
        step((&model, &c), &mut sequence, &tokens[..length]);
        sequence
    };
    let mut together: Vec<Seq> = lengths.iter().map(|&l| made(l)).collect();
    let next: Vec<[u32; 1]> = lengths.iter().map(|&l| [tokens[l]]).collect();
    let rows: Vec<&[u32]> = next.iter().map(|t| &t[..]).collect();
    let shape = (
        StepShape::Decode {
            sequences: lengths.len(),
        },
        &[1, 1, 1][..],
        false,
    );
    let mut refs: Vec<&mut Seq> = together.iter_mut().collect();
    let got = step_of((&model, &c), &mut refs, &rows, shape);
    for (at, &length) in lengths.iter().enumerate() {
        let alone = step((&model, &c), &mut made(length), &next[at]);
        assert_eq!(
            bits(&got[at * c.vocab..][..c.vocab]),
            bits(&alone),
            "{length} rows"
        );
    }
}

#[test]
fn rows_beside_rows_of_other_lengths_decode_as_each_alone() {
    for profile in [Profile::Replay, Profile::Native] {
        rows_beside_rows_of_other_lengths_decode_as_each_alone_as(profile);
    }
}

#[test]
fn the_fixtures_settings_read_as_its_pattern_of_layers() {
    let c = config(usize::MAX);
    let ratios: Vec<usize> = c.layers.iter().map(|l| l.ratio).collect();
    assert_eq!(ratios, [0, 0, 2, 2, 2, 2, 1, 1, 1, 1]);
    let entries: Vec<Option<usize>> = c.layers.iter().map(|l| l.entries).collect();
    assert_eq!(
        entries,
        [
            None,
            None,
            Some(2),
            Some(2),
            Some(4),
            Some(4),
            Some(6),
            Some(6),
            Some(6),
            Some(6)
        ]
    );
    let index: Vec<Option<usize>> = c.layers.iter().map(|l| l.index).collect();
    assert_eq!(
        index,
        [
            None,
            None,
            Some(2),
            Some(2),
            Some(4),
            Some(4),
            Some(6),
            Some(6),
            Some(8),
            Some(8)
        ]
    );
    assert_eq!(c.candidates.map(|(at, _)| at), Some(6));
    assert!(c.reads_candidates(8) && !c.reads_candidates(6));
    assert!(c.picks_read(2) && c.picks_read(8) && c.candidates_read(6));
    assert_eq!(
        c.ngrams.as_ref().map(|n| n.layers.clone()),
        Some(vec![1, 4])
    );
    assert_eq!(c.ends, [1]);
}

#[test]
#[ignore = "needs the checkpoint's config.json, named by DEEPSEEK_V41_CONFIG"]
fn the_checkpoints_settings_read() {
    let path = std::env::var("DEEPSEEK_V41_CONFIG").unwrap();
    let c: Config = serde_json::from_str(&fs::read_to_string(path).unwrap()).unwrap();
    assert_eq!(
        (c.layers.len(), c.hidden, c.heads, c.head, c.window),
        (40, 5120, 64, 512, 128)
    );
    let source = |at: usize| c.layers[at].entries;
    assert_eq!(
        [
            source(2),
            source(7),
            source(8),
            source(19),
            source(20),
            source(39)
        ],
        [2, 2, 8, 14, 20, 20].map(Some)
    );
    let index = |at: usize| c.layers[at].index;
    assert_eq!([index(21), index(24), index(39)], [20, 24, 36].map(Some));
    assert_eq!(
        c.candidates.map(|(at, kept)| (at, kept.block, kept.keep)),
        Some((20, 8, 2048))
    );
    assert_eq!(
        c.ngrams
            .as_ref()
            .map(|n| (n.layers.clone(), n.longest, n.compressed)),
        Some((vec![1, 14], 4, 99_092))
    );
}

#[test]
fn a_token_map_or_tables_other_than_the_settings_are_refused() {
    let c = config(usize::MAX);
    let refused = |made: rheon_core::Result<Model>| {
        assert_matches!(made.err(), Some(rheon_core::Error::InvalidConfig(_)));
    };
    refused(loaded(&c, |map, count| (map, count + 1), |rows| rows));
    // A row short.
    refused(loaded(
        &c,
        |map, count| (map, count),
        |rows| rows[..rows.len() - rows.len() / 240].to_vec(),
    ));
}

/// The n-grams' history each part keeps of `sequence`, by its state's number.
fn histories(c: &Config, sequence: &Seq) -> Vec<Vec<u8>> {
    let n = c.ngrams.as_ref().unwrap();
    let first = c.layers.len() + (0..c.layers.len()).filter(|&l| c.writes_entries(l)).count();
    let size = (n.longest - 1) * 4;
    (0..n.layers.len())
        .map(|at| match sequence.state().kept(first + at) {
            Some(KeptPaired::Plain(Or::First(kept))) => {
                kept.tensors[0].to_bytes()[kept.slot * size..][..size].to_vec()
            }
            _ => panic!("no history {at}"),
        })
        .collect()
}

fn a_check_kept_in_part_keeps_the_n_grams_history_of_a_replay_as(profile: Profile) {
    let c = Config {
        profile,
        ..config(usize::MAX)
    };
    let model = model(&c);
    let (tokens, _) = tokens();
    for kept in [0, 1, 2, 4] {
        let mut checked = Sequence::new(model.state().unwrap());
        step((&model, &c), &mut checked, &tokens[..9]);
        let check = (StepShape::Verify { draft: 3 }, &[kept][..], true);
        step_of((&model, &c), &mut [&mut checked], &[&tokens[9..13]], check);
        let mut replayed = Sequence::new(model.state().unwrap());
        step((&model, &c), &mut replayed, &tokens[..9 + kept]);
        assert_eq!(
            histories(&c, &checked),
            histories(&c, &replayed),
            "{kept} kept"
        );
    }
}

#[test]
fn a_check_kept_in_part_keeps_the_n_grams_history_of_a_replay() {
    for profile in [Profile::Replay, Profile::Native] {
        a_check_kept_in_part_keeps_the_n_grams_history_of_a_replay_as(profile);
    }
}

/// The rows whose logits are allowed more than a millionth of their largest, by layer, and how much more, as measured and explained.
/// Layer 8, row 6: every layer's attention, and its experts, are the authors' to the bit, but one value of its streams after layer 8 is
/// a step of `bf16` apart (-157 for -158), the write-back's mixes being sums in `f32` (the balancing's) in another order than the
/// authors'; 2.9·10^-5 of the row's largest logit measured.
const EXPLAINED: [(usize, usize, f32); 1] = [(8, 6, 6e-5)];

#[test]
fn each_layers_logits_are_the_authors() {
    let r = fixture("model_run.safetensors");
    let layers = config(usize::MAX).layers.len();
    for layer in 0..layers {
        let c = config(layer + 1);
        let got = logits(&c);
        let want = r
            .require(&format!("layers.{layer}.logits"))
            .unwrap()
            .to_f32s()
            .unwrap();
        assert_eq!(got.len(), want.len());
        for (row, (got, want)) in got.chunks(c.vocab).zip(want.chunks(c.vocab)).enumerate() {
            assert!(
                got.iter().chain(want).all(|v| v.is_finite()),
                "layer {layer}, row {row}"
            );
            let share = EXPLAINED
                .iter()
                .find(|&&(l, r, _)| (l, r) == (layer, row))
                .map_or(1e-6, |&(_, _, share)| share);
            let allowed = share * want.iter().fold(0f32, |m, v| m.max(v.abs()));
            let worst = got
                .iter()
                .zip(want)
                .map(|(g, w)| (g - w).abs())
                .fold(0f32, f32::max);
            assert!(
                worst <= allowed,
                "layer {layer}, row {row}: {worst} past {allowed}"
            );
            let mut sorted = want.to_vec();
            sorted.sort_by(|a, b| b.total_cmp(a));
            if sorted[0] - sorted[1] > 2.0 * allowed {
                assert_eq!(
                    best(got, c.vocab),
                    best(want, c.vocab),
                    "layer {layer}, row {row}"
                );
            }
        }
    }
}

#[test]
fn the_assembled_model_reads_and_scores_by_its_profile() {
    let (b, f) = (Backend::new(), fixture("model.safetensors"));
    let blocks = Weighting::Blocks {
        slots: 64,
        rounded: DType::BF16,
    };
    for (profile, weighting) in [
        (Profile::Replay, blocks),
        (Profile::Native, Weighting::Wide),
    ] {
        let c = Config {
            profile,
            ..config(usize::MAX)
        };
        for layer in 0..c.layers.len() {
            let (params, _) = attention(&b, &c, (&common::format(), &f), layer).unwrap();
            assert_eq!(params.weighting, weighting, "layer {layer}");
            assert!(
                params.index.is_none_or(|i| i.profile == profile),
                "layer {layer}"
            );
        }
    }
}
