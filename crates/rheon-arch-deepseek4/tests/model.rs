//! The made-up DeepSeek-V4.1 whole (`fixtures/generate.py`): its logits against the authors' code, run as they run it, layer by layer;
//! and within rheon, the same whatever the cuts, checks and sequences beside.

mod common;

use std::{assert_matches, fs, sync::Arc};

use common::{compare::logits_within, fixtures, format, whole};
use rheon_arch_deepseek4::{
    Config, HOME, NGrams, NGramsSpec, Sparse, SparseSpec, SparseState, token_map,
};
use rheon_backend_cpu::Backend;
use rheon_core::{
    DType, Error, Profile, TensorDesc, TensorSource, TensorView,
    ir::{Effect, StateUse},
};
use rheon_decoder::spec::Named as _;
use rheon_decoder::spec::{InMemory, LoadCx, LoadMixer as _, LoadTokens, agree, tree};
use rheon_experts::{Resident, SourceReader};
use rheon_layers::{
    attn::{Frequencies, Weighting},
    base::Loader,
};
use rheon_quant_fp::{BlockFloat, ScaledRows};
use rheon_testing::host::HostRows;
use rheon_tokens::Tokens;
use whole::config;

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

#[test]
fn tables_left_to_memory_are_refused() {
    let (c, source) = (config(usize::MAX), fixtures().file("model"));
    let none = |b: &Backend, catalog: &Arc<_>| {
        Resident::load(b, &SourceReader::new(Arc::clone(catalog), &source), [])
    };
    let map = |map, count| (map, count);
    let made = whole::loaded_with(&Backend::new(), (&c, &source), map, none, &InMemory);
    assert_matches!(made.err(), Some(rheon_core::Error::InvalidConfig(m)) if m.contains("gathered by the host"));
}

/// The rows whose logits are allowed more than a millionth of their largest, by layer, and how much more, as measured and explained.
/// Layer 8, row 6: every layer's attention, and its experts, are the authors' to the bit, but one value of its streams after layer 8 is
/// a step of `bf16` apart (-157 for -158), the write-back's mixes being sums in `f32` (the balancing's) in another order than the
/// authors'; 2.9·10^-5 of the row's largest logit measured.
const EXPLAINED: [(usize, usize, f32); 1] = [(8, 6, 6e-5)];

#[test]
fn each_layers_logits_are_the_authors() {
    let r = fixtures().file("model_run");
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
            let share = EXPLAINED
                .iter()
                .find(|&&(l, r, _)| (l, r) == (layer, row))
                .map_or(1e-6, |&(_, _, share)| share);
            if let Err(e) = logits_within(got, want, share) {
                panic!("layer {layer}, row {row}: {e}");
            }
        }
    }
}

#[test]
fn the_assembled_model_reads_and_scores_by_its_profile() {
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
            let params = SparseSpec::of(&c, layer).params(c.dtype, c.hidden).unwrap();
            assert_eq!(params.weighting, weighting, "layer {layer}");
            assert!(
                params.index.is_none_or(|i| i.profile == profile),
                "layer {layer}"
            );
        }
    }
}

/// Its n-grams, of tables gathered by the host.
type HostNGrams = NGrams<ScaledRows<HostRows, HostRows>>;

/// The made-up model's token map, shared, and its count.
fn map() -> (Arc<[u32]>, u32) {
    let tokens = Tokens::from_tokenizer_json(fixtures().path("tokenizer.json")).unwrap();
    let (map, count) = token_map(&tokens).unwrap();
    (map.into(), count)
}

#[test]
fn what_layers_share_is_uploaded_once_and_a_run_of_other_uses_is_refused() {
    let (b, c, f, format) = (
        Backend::new(),
        config(usize::MAX),
        fixtures().file("model"),
        format(),
    );
    let loader = Loader {
        backend: &b,
        format: &format,
        source: &f,
    };
    let mut cx = LoadCx::new(loader, c.dtype, c.hidden);

    // One rotation table for the layers that read their window alone, one for those that read entries.
    let attention: Vec<_> = (0..c.layers.len())
        .map(|l| {
            SparseSpec::of(&c, l)
                .load(&mut cx, &format!("layers.{l}.attn"))
                .unwrap()
                .1
        })
        .collect();
    let shared =
        |a: usize, b: usize| Arc::ptr_eq(&attention[a].frequencies, &attention[b].frequencies);
    assert!(shared(0, 1) && shared(2, 6) && shared(2, 9));
    assert!(!shared(1, 2));

    // One token map for both n-gram parts.
    let (map, count) = map();
    let open = whole::planes(&f, |rows| rows);
    let parts = [1, 4].map(|l| {
        let ngrams = NGramsSpec::of(&c, (&map, count), l).unwrap().unwrap();
        let name = format!("layers.{l}.engram");
        let load = LoadTokens::<_, BlockFloat, SparseState, HostNGrams, HostRows>::load;
        let (_, weights) = load(&ngrams, &mut cx, &name, &open).unwrap();
        weights
    });
    assert!(Arc::ptr_eq(&parts[0].map, &parts[1].map));

    // Layer 7 reads the entries layer 6 writes: a run that would write them is refused.
    let used = |state, effect| StateUse { state, effect };
    let reads = [used(7, Effect::Writes), used(10, Effect::ReadsStep)];
    assert_eq!(SparseSpec::of(&c, 7).states(&cx, &reads).unwrap().len(), 1);
    let writes = [used(7, Effect::Writes), used(10, Effect::Writes)];
    assert_matches!(
        SparseSpec::of(&c, 7).states(&cx, &writes),
        Err(Error::InvalidConfig(_))
    );
}

#[test]
fn a_layer_reading_entries_picked_among_others_is_refused_by_its_spec() {
    let (c, (map, count)) = (config(usize::MAX), map());
    let spec = |c: &Config| rheon_arch_deepseek4::spec(c, (&map, count), HOME);

    // Layer 8 picks among layer 6's entries by its own index, and layer 9 reads them by layer 8's picks.
    spec(&c).unwrap().resolve().unwrap();

    // Layer 5 reading layer 2's entries by layer 4's picks, which are of layer 4's own.
    let mut mixed = c;
    mixed.layers[5].entries = Some(2);
    assert_matches!(spec(&mixed).err(), Some(Error::InvalidConfig(m)) if m.contains("layer 5"));
}

#[test]
fn ranks_compare_its_pieces_by_their_settings() {
    let c = config(usize::MAX);
    let native = Config {
        profile: Profile::Native,
        ..c.clone()
    };
    let sparse = |c: &Config, layer| tree::<Sparse>(&SparseSpec::of(c, layer));
    agree(&sparse(&c, 6), &sparse(&c, 6)).unwrap();
    let differ = |here, there| agree(&here, &there).unwrap_err().to_string();
    assert!(differ(sparse(&c, 6), sparse(&native, 6)).contains("at `settings.profile`"));
    assert!(differ(sparse(&c, 6), sparse(&c, 7)).contains("at `settings."));

    // A token map of another length, whatever else is alike.
    let (map, count) = map();
    let shorter: Arc<[u32]> = map[..map.len() - 1].into();
    let ngrams = |map| tree::<NGrams>(&NGramsSpec::of(&c, (map, count), 1).unwrap().unwrap());
    agree(&ngrams(&map), &ngrams(&map)).unwrap();
    assert!(differ(ngrams(&map), ngrams(&shorter)).contains("at `settings.map`"));
}

/// A source that no test may read.
struct Unreadable;

impl TensorSource for Unreadable {
    fn tensor(&self, name: &str) -> Option<TensorView<'_>> {
        panic!("{name} read")
    }

    fn raw(&self, name: &str) -> Option<(&str, &[usize], &[u8])> {
        panic!("{name} read")
    }
}

#[test]
fn widths_that_dont_fit_are_refused_before_anything_is_read() {
    let (b, c, format) = (Backend::new(), config(usize::MAX), format());
    let fits = SparseSpec::of(&c, 6);
    assert_eq!(fits.widths().unwrap().group, c.heads * c.head / c.groups);
    let turning = |rope| SparseSpec {
        rope,
        frequencies: Frequencies {
            dim: rope,
            ..fits.frequencies
        },
        ..fits.clone()
    };

    // No groups, groups that don't divide the heads, each product past a number alone; a rotation other than its frequencies', of
    // no channels or an odd number, or wider than the index's keys.
    let key = c.index[1];
    let unfit = [
        SparseSpec {
            groups: 0,
            ..fits.clone()
        },
        SparseSpec {
            groups: 3,
            ..fits.clone()
        },
        SparseSpec {
            heads: usize::MAX,
            ..fits.clone()
        },
        SparseSpec {
            o_lora: usize::MAX,
            ..fits.clone()
        },
        SparseSpec {
            index: [usize::MAX, key, 4],
            ..fits.clone()
        },
        SparseSpec {
            rope: c.rope / 2,
            ..fits.clone()
        },
        turning(0),
        turning(c.rope - 1),
        SparseSpec {
            index: [8, c.rope / 2, 4],
            ..fits.clone()
        },
    ];
    let loader = Loader {
        backend: &b,
        format: &format,
        source: &Unreadable,
    };
    let mut cx = LoadCx::new(loader, c.dtype, c.hidden);
    for spec in unfit {
        assert_matches!(
            spec.params(c.dtype, c.hidden),
            Err(Error::Shape(_)),
            "{spec:?}"
        );
        assert_matches!(
            spec.load(&mut cx, "layers.6.attn").err(),
            Some(Error::Shape(_)),
            "{spec:?}"
        );
    }

    // A layer that reads its window alone uses no index keys: their sizes don't matter to it.
    let window = SparseSpec {
        index: [usize::MAX, c.rope / 2, 4],
        ..SparseSpec::of(&c, 0)
    };
    assert_eq!(window.widths().unwrap().index, None);

    // N-grams whose products are past a number, refused before their tables are opened.
    let (map, count) = map();
    let ngrams = NGramsSpec::of(&c, (&map, count), 1).unwrap().unwrap();
    let unopened =
        |names: &[String]| -> rheon_core::Result<HostRows> { panic!("{names:?} opened") };
    let wide = [
        NGramsSpec {
            streams: usize::MAX,
            ..ngrams.clone()
        },
        NGramsSpec {
            width: usize::MAX,
            ..ngrams.clone()
        },
    ];
    for ngrams in wide {
        let load = LoadTokens::<_, BlockFloat, SparseState, HostNGrams, HostRows>::load;
        let refused = load(&ngrams, &mut cx, "layers.1.engram", &unopened);
        assert_matches!(refused.err(), Some(Error::Shape(_)), "{ngrams:?}");
    }
}

/// The made-up model's tensors, and beside them matrices of names that its pieces read as stored, which no piece reads.
struct Stray<'a>(&'a whole::Checkpoint, TensorDesc, Vec<u8>);

impl TensorSource for Stray<'_> {
    fn tensor(&self, name: &str) -> Option<TensorView<'_>> {
        let stray = ["attn_sink.weight", "q_weight.weight", "k_weight.weight"];
        if stray.iter().any(|part| name.ends_with(part)) {
            return Some(TensorView::new(self.1.clone(), &self.2).unwrap());
        }
        self.0.tensor(name)
    }

    fn raw(&self, name: &str) -> Option<(&str, &[usize], &[u8])> {
        TensorSource::raw(self.0, name)
    }
}

#[test]
fn tensors_read_as_stored_are_named_by_no_piece_and_a_matrix_of_their_name_is_left_alone() {
    let (c, f) = (config(usize::MAX), fixtures().file("model"));
    let (map, count) = map();
    let (sparse, ngrams) = (
        SparseSpec::of(&c, 1),
        NGramsSpec::of(&c, (&map, count), 1).unwrap().unwrap(),
    );
    let names = [
        sparse.names(Some("layers.1.attn")),
        ngrams.names(Some("layers.1.engram")),
    ]
    .concat();
    for read in [
        "layers.1.attn.attn_sink",
        "layers.1.engram.q_weight",
        "layers.1.engram.k_weight",
    ] {
        assert!(!names.iter().any(|name| name == read), "{read}");
    }

    // Matrices of their names beside them change nothing they load.
    let stray = Stray(&f, TensorDesc::new(DType::U32, [4, 1]), vec![0; 16]);
    assert_eq!(read_as_stored(&stray), read_as_stored(&f));
}

/// The sinks of layer 1's attention and the gate of the n-grams before it, loaded by their descriptions from `source`.
fn read_as_stored(source: &impl TensorSource) -> (Vec<u8>, Vec<u8>) {
    let (b, c, format) = (Backend::new(), config(usize::MAX), format());
    let (map, count) = map();
    let ngrams = NGramsSpec::of(&c, (&map, count), 1).unwrap().unwrap();
    let loader = Loader {
        backend: &b,
        format: &format,
        source,
    };
    let mut cx = LoadCx::new(loader, c.dtype, c.hidden);
    let (_, attention) = SparseSpec::of(&c, 1)
        .load(&mut cx, "layers.1.attn")
        .unwrap();
    let open = whole::planes(source, |rows| rows);
    let load = LoadTokens::<_, BlockFloat, SparseState, HostNGrams, HostRows>::load;
    let (_, tokens) = load(&ngrams, &mut cx, "layers.1.engram", &open).unwrap();
    (attention.sink.to_bytes(), tokens.gate.to_bytes())
}
