//! The made-up DeepSeek-V4.1 on each device backend: each layer, and the whole, near the CPU's, with the CPU's choices; the same
//! bytes whatever its steps' cuts, checks and sequences beside; and its candidate blocks and their picks, the CPU's. Each test is
//! written once, generic over the backend, and declared on each.

use std::collections::BTreeMap;

use crate::common::{self, HEAD, WINDOW, layers, weighting, whole};
use rheon_arch_deepseek4::{CandidateParams, IndexOps, Picked, candidates};
use rheon_backend_cpu::Backend as Cpu;
use rheon_core::{
    CacheRows, Completion as _, DType, Dense, Profile, Queue as _, ReadBack, TensorDesc,
};
use rheon_layers::{
    attn::{BlockOrder, DotOrder, HeadSum, PickParams, ScoreParams, ScoredRows},
    base::load,
};
use rheon_states::Place;
use rheon_testing::{
    device::shaped as upload,
    values::{floats, hashed as values, near_largest as near},
};

/// A device backend, and what of its layers' rows the CPU's bytes hold.
struct Device<B> {
    /// A backend of its own.
    open: fn() -> B,
    /// The profiles it runs.
    profiles: &'static [Profile],
    /// Whether the rows the layers keep (the window's and the index keys, turned and pooled) are the CPU's bytes, and their pooled
    /// states' raw rows near; or the raw rows, `f32` products of the same inputs summed in the CPU's order from its zero, are its
    /// bytes, and the kept rows near.
    kept_exactly: bool,
}

/// Each layer from the same inputs: its writes, its heads' values before the grouped output, and its output, near the CPU's; and
/// the candidates and picks it passes on the CPU's.
fn each_layers_attention_from_the_same_inputs_is_near_the_cpus<B: layers::Runs>(
    device: &Device<B>,
) {
    for &profile in device.profiles {
        let c = whole::profiled(profile);
        let run = "model_run";
        // The authors' steps, and a row a step: the window keeps a sequence's last `WINDOW - 1` rows, so with a row a step each is
        // compared right after it is written.
        let rows = whole::tokens().0.len();
        let one_by_one: Vec<usize> = (1..=rows).collect();
        let b = (device.open)();
        for cuts in [common::authors_cuts(), one_by_one] {
            let name = format!("{profile:?}, {} steps", cuts.len());
            let got = layers::run_layers(&b, &c, (run, &cuts), weighting(profile));
            let want = layers::run_layers(&Cpu::new(), &c, (run, &cuts), weighting(profile));
            if cuts.len() == rows {
                let (window, row) = (&want.kept[&0], HEAD * c.dtype.size_bytes());
                assert_eq!(window.len(), rows);
                for (at, kept) in window.iter().enumerate() {
                    let held = (at + 1).min(WINDOW - 1) * row;
                    assert_eq!(kept.len(), held, "the window after {at} steps");
                }
            }
            compare(&name, (c.dtype, device.kept_exactly), &got, &want);
        }
    }
}

/// What the layers made on the device, `got`, against the CPU's, `want`, their kept rows of `dtype`.
fn compare(
    name: &str,
    (dtype, kept_exactly): (DType, bool),
    got: &layers::Ran,
    want: &layers::Ran,
) {
    assert!(!want.passed.is_empty() && !want.kept.is_empty() && !want.raw.is_empty());
    assert_eq!(got.passed, want.passed, "{name}: passed values");
    if kept_exactly {
        assert_eq!(got.kept, want.kept, "{name}: kept rows");
        near_states(
            &format!("{name}: raw"),
            DType::F32,
            &got.raw,
            &want.raw,
            1e-5,
        );
    } else {
        near_states(
            &format!("{name}: kept"),
            dtype,
            &got.kept,
            &want.kept,
            1.0 / 64.0,
        );
        assert_eq!(got.raw, want.raw, "{name}: raw");
    }
    for (layer, ((heads, out), (want_heads, want_out))) in
        got.outputs.iter().zip(&want.outputs).enumerate()
    {
        let name = |part: &str| format!("{name}, layer {layer}'s {part}");
        near(&name("heads"), heads, want_heads, 1.0 / 64.0);
        near(&name("output"), out, want_out, 1.0 / 64.0);
    }
}

/// Each state's rows of `dtype`, a tensor's of a step at a time, within `part` of the CPU's largest.
fn near_states(
    name: &str,
    dtype: DType,
    got: &BTreeMap<u16, Vec<Vec<u8>>>,
    want: &BTreeMap<u16, Vec<Vec<u8>>>,
    part: f32,
) {
    let states = |rows: &BTreeMap<u16, Vec<Vec<u8>>>| rows.keys().copied().collect::<Vec<_>>();
    assert_eq!(states(got), states(want), "{name}: states");
    for ((state, got), want) in got.iter().zip(want.values()) {
        assert_eq!(got.len(), want.len(), "{name}: state {state}'s tensors");
        for (tensor, (got, want)) in got.iter().zip(want).enumerate() {
            let [got, want] = [got, want].map(|bytes| floats(dtype, bytes));
            near(
                &format!("{name}: state {state}'s {tensor}"),
                &got,
                &want,
                part,
            );
        }
    }
}

/// The whole model over the fixture's tokens: every route's experts, their weights near, and every value passed between layers the
/// CPU's, and every row's logits finite and within a sixteenth of the CPU row's largest, the best token the same where the CPU's
/// leads the next by more than twice that.
fn the_whole_model_chooses_as_the_cpu_and_its_logits_are_near<B: whole::Runs>(device: &Device<B>) {
    for &profile in device.profiles {
        let c = whole::profiled(profile);
        let (got, got_seen) = whole::logits_seen(&(device.open)(), &c);
        let (want, want_seen) = whole::logits_seen(&Cpu::new(), &c);
        assert_eq!(got_seen.len(), want_seen.len());
        for (step, (got, want)) in got_seen.iter().zip(&want_seen).enumerate() {
            // The fixture's ten routes and five values passed between layers.
            assert_eq!(want.planned, [10, 5], "{profile:?}, step {step}");
            got.chose_as(want, 1e-3, &format!("{profile:?}, step {step}"));
        }
        assert_eq!(got.len(), want.len());
        for (row, (got, want)) in got.chunks(c.vocab).zip(want.chunks(c.vocab)).enumerate() {
            let finite = got.iter().chain(want).all(|v| v.is_finite());
            assert!(finite, "{profile:?}, row {row}");
            let largest = want.iter().fold(0_f32, |m, v| m.max(v.abs()));
            let bound = largest / 16.0;
            let worst = (got.iter().zip(want))
                .map(|(g, w)| (g - w).abs())
                .fold(0_f32, f32::max);
            assert!(
                worst <= bound,
                "{profile:?}, row {row}: {worst} past {bound}"
            );
            let mut sorted = want.to_vec();
            sorted.sort_by(|a, b| b.total_cmp(a));
            if sorted[0] - sorted[1] > 2.0 * bound {
                let best = |row: &[f32]| rheon_core::best_token(row.iter().copied());
                assert_eq!(best(got), best(want), "{profile:?}, row {row}");
            }
        }
    }
}

/// Declares a test of each named function of `whole` that takes a backend and a profile, run in each of the device's profiles.
macro_rules! in_each_profile {
    ($($(#[$attr:meta])* $module:ident::$name:ident),* $(,)?) => {
        $(
            $(#[$attr])*
            fn $name<B: whole::Runs>(device: &Device<B>) {
                for &profile in device.profiles {
                    $module::$name(&(device.open)(), profile);
                }
            }
        )*
    };
}

in_each_profile! {
    whole::a_prompt_in_pieces_then_decoding_is_the_whole,
    whole::a_check_kept_in_none_part_or_whole_goes_on_as_a_replay_of_what_it_kept,
    whole::a_check_kept_in_part_keeps_the_n_grams_history_of_a_replay,
    whole::branches_from_inside_a_group_go_on_each_as_a_replay_of_its_own,
    whole::a_later_token_changes_no_earlier_row,
    whole::rows_beside_rows_of_other_lengths_decode_as_each_alone,
}

/// Experts and n-gram tables read from disk, as the checkpoint stores them: the bytes of those resident and in memory.
#[cfg(unix)]
fn experts_and_tables_from_disk_are_the_resident_ones<B: whole::Runs>(device: &Device<B>) {
    for &profile in device.profiles {
        common::disk::from_disk_is_resident(&(device.open)(), profile);
    }
}

/// The `u32`s in `bytes`.
fn words(bytes: &[u8]) -> Vec<u32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|w| u32::from_le_bytes(*w))
        .collect()
}

/// `backend`'s scores of rows at `at`, each sequence's `places` keys made up, 8 heads of 16, rounded as the reference rounds.
fn made_scores<B: IndexOps<Dense>>(
    backend: &B,
    batch: &mut B::Batch,
    at: &[Place],
    places: usize,
) -> B::Buffer {
    let rows: usize = at.iter().map(|at| at.rows).sum();
    let (heads, dim) = (8, 16);
    let params = ScoreParams {
        dtype: DType::BF16,
        heads,
        dim,
        scale: 0.25,
        inner: None,
        head_sum: HeadSum::InOrder,
        dots: DotOrder::Blocked,
        profile: Profile::Replay,
        places,
    };
    let q = upload(
        backend,
        DType::BF16,
        &[rows, heads * dim],
        &values(rows * heads * dim, 21),
    );
    let w = upload(
        backend,
        DType::BF16,
        &[rows, heads],
        &values(rows * heads, 22),
    );
    let keys: Vec<B::Buffer> = (0..at.len() as u64)
        .map(|s| {
            upload(
                backend,
                DType::BF16,
                &[places, dim],
                &values(places * dim, 23 + s),
            )
        })
        .collect();
    let sequences: Vec<ScoredRows<'_, B>> = (at.iter().zip(&keys))
        .map(|(at, buffer)| ScoredRows {
            rows: at.rows,
            keys: vec![CacheRows {
                buffer,
                start: 0,
                rows: places,
            }],
        })
        .collect();
    let mut out = backend
        .alloc(&TensorDesc::new(DType::F32, [rows, places]))
        .unwrap();
    let [q, w] = [&q, &w].map(|buffer| CacheRows {
        buffer,
        start: 0,
        rows,
    });
    backend
        .index_scores(
            batch,
            &params,
            &q,
            &w,
            &sequences,
            &vec![usize::MAX; rows],
            &mut out,
        )
        .unwrap();
    out
}

/// The model's candidates of rows of three sequences, and each row's best entries among them: from the same scores (ties, NaN and -∞
/// among them), or if `made` from the backend's own of made-up queries and keys. A sequence whose newest block is partly visible, and one
/// that sees fewer blocks than kept.
fn candidates_of<B: IndexOps<Dense> + ReadBack>(backend: &B, made: bool) -> (Vec<u8>, Vec<u32>) {
    let pattern = [
        3.0,
        1.0,
        0.0,
        -1.0,
        2.0,
        f32::NAN,
        3.0,
        -0.0,
        f32::NEG_INFINITY,
        0.5,
    ];
    let (places, keep) = (100, 16);
    let at = [
        Place { start: 0, rows: 3 },
        Place { start: 90, rows: 2 },
        Place { start: 40, rows: 1 },
    ];
    let rows: usize = at.iter().map(|at| at.rows).sum();
    let scores: Vec<f32> = (0..rows * places)
        .map(|i| pattern[(i * 7 + i / 13) % pattern.len()])
        .collect();
    let seen: Vec<u32> = (at.iter())
        .flat_map(|at| at.start..at.start + at.rows)
        .map(|p| u32::try_from(p + 1).unwrap())
        .collect();
    let queue = backend.new_queue().unwrap();
    let mut batch = queue.batch();
    // Or the backend's own.
    let scores = if made {
        made_scores(backend, &mut batch, &at, places)
    } else {
        upload(backend, DType::F32, &[rows, places], &scores)
    };
    let picked = Picked {
        scores,
        places,
        counts: load::u32s(backend, &seen).unwrap(),
        picks: backend
            .alloc(&TensorDesc::new(DType::U32, [rows, keep]))
            .unwrap(),
    };
    let params = CandidateParams { block: 8, keep: 4 };
    let mask = candidates::<B, Dense>(backend, &mut batch, (&params, 1), &picked, &at).unwrap();
    let mut picks = backend
        .alloc(&TensorDesc::new(DType::U32, [rows, keep]))
        .unwrap();
    let pick = PickParams {
        places,
        keep,
        order: BlockOrder::ByPlace,
    };
    (backend.pick_best(
        &mut batch,
        &pick,
        &picked.scores,
        &picked.counts,
        Some(&mask),
        &mut picks,
    ))
    .unwrap();
    queue.commit(batch).wait_host().unwrap();
    let read = |buffer| backend.read_back(buffer).unwrap();
    (read(&mask), words(&read(&picks)))
}

fn candidates_and_their_picks_are_the_cpus<B: IndexOps<Dense> + ReadBack>(device: &Device<B>) {
    let backend = &(device.open)();
    // From the same scores, and from each backend's own.
    for made in [false, true] {
        let (got, want) = (
            candidates_of(backend, made),
            candidates_of(&Cpu::new(), made),
        );
        assert_eq!(got.0, want.0, "masks, made: {made}");
        assert_eq!(got.1, want.1, "picks, made: {made}");
        assert!(
            want.0.contains(&0) && want.0.contains(&1),
            "a mask that keeps some and not all"
        );
    }
}

/// Declares the tests that every device backend runs, on the [`Device`] an expression gives, each with the attributes after it.
macro_rules! on_each_device {
    ($device:expr $(, #[$attr:meta])* $(,)?) => {
        rheon_testing::tests_on! {
            [$(#[$attr])*] $device, [super]:
            each_layers_attention_from_the_same_inputs_is_near_the_cpus,
            the_whole_model_chooses_as_the_cpu_and_its_logits_are_near,
            a_prompt_in_pieces_then_decoding_is_the_whole,
            a_check_kept_in_none_part_or_whole_goes_on_as_a_replay_of_what_it_kept,
            a_check_kept_in_part_keeps_the_n_grams_history_of_a_replay,
            branches_from_inside_a_group_go_on_each_as_a_replay_of_its_own,
            a_later_token_changes_no_earlier_row,
            rows_beside_rows_of_other_lengths_decode_as_each_alone,
            candidates_and_their_picks_are_the_cpus,
        }
        rheon_testing::tests_on! {
            [#[cfg(unix)] $(#[$attr])*] $device, [super]:
            experts_and_tables_from_disk_are_the_resident_ones,
        }
    };
}

#[cfg(target_os = "macos")]
mod metal {
    use rheon_backend_metal::Backend;
    use rheon_core::Profile::{Native, Replay};

    use super::Device;

    /// Metal, in both profiles; the rows its layers keep are the CPU's bytes.
    fn metal() -> Device<Backend> {
        Device {
            open: || Backend::new().unwrap(),
            profiles: &[Replay, Native],
            kept_exactly: true,
        }
    }

    on_each_device!(metal());
}

#[cfg(target_os = "linux")]
mod vulkan {
    use rheon_backend_vulkan::Backend;
    use rheon_core::Profile::Native;

    use super::Device;

    /// Vulkan in its Native profile.
    fn vulkan() -> Device<Backend> {
        Device {
            open: || Backend::inference(0).unwrap(),
            profiles: &[Native],
            kept_exactly: false,
        }
    }

    on_each_device!(vulkan(), #[ignore = "needs a Vulkan device"]);
}

mod cuda {
    use rheon_backend_cuda::Backend;
    use rheon_core::Profile::{Native, Replay};

    use super::Device;

    /// CUDA in both profiles; its pooled states' raw rows are the CPU's bytes.
    fn cuda() -> Device<Backend> {
        Device {
            open: || Backend::new().unwrap(),
            profiles: &[Replay, Native],
            kept_exactly: false,
        }
    }

    on_each_device!(cuda(), #[ignore = "needs a CUDA device"]);
}

mod reference {
    use super::{Cpu, Device, Profile};
    on_each_device!(Device {
        open: Cpu::new,
        profiles: &[Profile::Replay, Profile::Native],
        kept_exactly: true
    }, #[ignore = "CPU stand-in for the device fixtures"]);
}
