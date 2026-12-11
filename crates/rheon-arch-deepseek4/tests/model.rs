//! The made-up DeepSeek-V4.1 whole (`fixtures/generate.py`): its logits against the authors' code, run as they run it, layer by layer;
//! and within rheon, the same whatever the cuts, checks and sequences beside.

mod common;

use std::{assert_matches, fs};

use common::{fixture, whole};
use rheon_arch_deepseek4::{Config, attention};
use rheon_backend_cpu::Backend;
use rheon_core::{DType, Profile, TensorSource as _};
use rheon_layers_attn::Weighting;
use whole::config;

/// Each row's best token.
fn best(scores: &[f32], vocab: usize) -> Vec<u32> {
    scores
        .chunks(vocab)
        .map(|row| rheon_core::best_token(row.iter().copied()))
        .collect()
}

const PROFILES: [Profile; 2] = [Profile::Replay, Profile::Native];

#[test]
fn a_prompt_in_pieces_then_decoding_is_the_whole() {
    for profile in PROFILES {
        whole::a_prompt_in_pieces_then_decoding_is_the_whole(&Backend::new(), profile);
    }
}

#[test]
fn a_check_kept_in_none_part_or_whole_goes_on_as_a_replay_of_what_it_kept() {
    for profile in PROFILES {
        whole::a_check_kept_in_none_part_or_whole_goes_on_as_a_replay_of_what_it_kept(
            &Backend::new(),
            profile,
        );
    }
}

#[test]
fn branches_from_inside_a_group_go_on_each_as_a_replay_of_its_own() {
    for profile in PROFILES {
        whole::branches_from_inside_a_group_go_on_each_as_a_replay_of_its_own(
            &Backend::new(),
            profile,
        );
    }
}

#[test]
fn a_later_token_changes_no_earlier_row() {
    for profile in PROFILES {
        whole::a_later_token_changes_no_earlier_row(&Backend::new(), profile);
    }
}

#[test]
fn rows_beside_rows_of_other_lengths_decode_as_each_alone() {
    for profile in PROFILES {
        whole::rows_beside_rows_of_other_lengths_decode_as_each_alone(&Backend::new(), profile);
    }
}

#[test]
fn a_check_kept_in_part_keeps_the_n_grams_history_of_a_replay() {
    for profile in PROFILES {
        whole::a_check_kept_in_part_keeps_the_n_grams_history_of_a_replay(&Backend::new(), profile);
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
    let refused = |made: rheon_core::Result<whole::Model<Backend>>| {
        assert_matches!(made.err(), Some(rheon_core::Error::InvalidConfig(_)));
    };
    let b = Backend::new();
    refused(whole::loaded(
        &b,
        &c,
        |map, count| (map, count + 1),
        |rows| rows,
    ));
    // A row short.
    refused(whole::loaded(
        &b,
        &c,
        |map, count| (map, count),
        |rows| rows[..rows.len() - rows.len() / 240].to_vec(),
    ));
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
        let got = whole::logits(&Backend::new(), &c);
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
