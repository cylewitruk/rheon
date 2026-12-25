//! What a backend with batches that copy promises of its buffers, queues and completions, as tests generic over the backend. A
//! backend's tests give its [`Device`] to each module's macro, which declares the module's tests there.

use rheon_core::{Backend, Result};

pub mod behind;
pub mod blocks;
pub mod completions;
pub mod feeds;
pub mod handed;
pub mod memory;
pub mod norms;
pub mod picked;

/// Encodes a copy of a buffer to another of its size.
pub type Copy<B> = fn(
    &mut <B as Backend>::Batch,
    &<B as Backend>::Buffer,
    &mut <B as Backend>::Buffer,
) -> Result<()>;

/// A backend, and what its own types do that the tests use.
pub struct Device<B: Backend> {
    /// The backend.
    pub backend: B,
    /// Its batches' copy.
    pub copy: Copy<B>,
    /// Overwrites a buffer's contents with bytes that fill it, once nothing uses them.
    pub overwrite: fn(&mut B::Buffer, &[u8]) -> Result<()>,
    /// The bytes a buffer behind another is a whole number of.
    pub word: usize,
}

/// Declares a test for each function named, of the module whose path is in brackets, on what an expression gives: `fn name()` calls
/// `module::name(&device)`. Each has the attributes in the brackets before.
///
/// ```ignore
/// rheon_testing::tests_on! { [#[ignore = "needs a CUDA device"]] cuda(), [super]: runs_alone, runs_beside_others }
/// ```
#[macro_export]
macro_rules! tests_on {
    (@one [$(#[$attr:meta])*] $device:expr, [$($module:tt)*], $name:ident) => {
        #[test]
        $(#[$attr])*
        fn $name() {
            $($module)*::$name(&$device);
        }
    };
    ($attrs:tt $device:expr, $module:tt: $($name:ident),* $(,)?) => {
        $($crate::tests_on! { @one $attrs $device, $module, $name })*
    };
}

/// Declares the tests of [`contract::behind`]($crate::contract::behind) on the [`Device`]($crate::contract::Device) an
/// expression gives, each with the attributes after it.
#[macro_export]
macro_rules! behind_contract {
    ($device:expr $(, #[$attr:meta])* $(,)?) => {
        $crate::tests_on! {
            [$(#[$attr])*] $device, [$crate::contract::behind]:
            buffers_are_put_behind_the_last_one,
            room_is_given_out_once,
            frozen_handles_read_all_and_forks_share_them,
            frozen_handles_read_all_whatever_goes_first,
            a_whole_fork_gives_its_room_back_once_gone,
            freezing_what_is_not_there_hands_it_back,
        }
    };
}

/// Declares the tests of [`contract::blocks`]($crate::contract::blocks) on the [`Device`]($crate::contract::Device) an
/// expression gives, each with the attributes after it.
#[macro_export]
macro_rules! blocks_contract {
    ($device:expr $(, #[$attr:meta])* $(,)?) => {
        $crate::tests_on! {
            [$(#[$attr])*] $device, [$crate::contract::blocks]:
            parts_hold_their_own_bytes,
            a_part_that_cannot_be_is_told_from_one_in_use,
            pieces_of_a_part_written_at_once_all_stay,
            loading_a_part_waits_for_no_use_of_another,
            bytes_are_given_again_once_nothing_uses_them,
            bytes_go_to_one_of_many,
            threads_that_divide_a_block_keep_their_bytes,
            parts_outlive_their_block,
            a_slot_is_given_only_a_buffer_that_nothing_uses,
        }
    };
}

/// Declares the tests of [`contract::completions`]($crate::contract::completions) on the [`Device`]($crate::contract::Device) an
/// expression gives, each with the attributes after it.
#[macro_export]
macro_rules! completions_contract {
    ($device:expr $(, #[$attr:meta])* $(,)?) => {
        $crate::tests_on! {
            [$(#[$attr])*] $device, [$crate::contract::completions]:
            reordered_completions_resolve_independently,
            a_dropped_signal_abandons_its_completion,
            failed_read_leaves_output_untouched_and_propagates,
            a_failure_midway_keeps_what_ran_and_skips_the_rest,
            waiting_before_the_producer_exists_does_not_block_the_submitter,
            queued_batches_resolve_after_their_queue_is_dropped,
            commands_run_in_order_within_and_across_batches,
            an_empty_batch_resolves_after_the_work_before_it,
            copies_of_any_size_are_exact,
            copies_need_buffers_of_one_size_and_may_be_empty,
        }
    };
}

/// Declares the tests of [`contract::handed`]($crate::contract::handed) on the [`Device`]($crate::contract::Device) an
/// expression gives, each with the attributes after it.
#[macro_export]
macro_rules! handed_contract {
    ($device:expr $(, #[$attr:meta])* $(,)?) => {
        $crate::tests_on! {
            [$(#[$attr])*] $device, [$crate::contract::handed]:
            a_batch_goes_on_beside_what_it_handed_over,
            a_batch_outlasts_what_it_handed_over,
            a_failure_is_told_to_all_that_is_not_handed_over_yet,
            a_batch_hands_over_twice,
            a_failed_hand_over_ends_other_waits,
            a_failed_batch_outlasts_what_it_handed_over,
            a_hand_over_given_up_fails_its_batch,
            a_hand_over_taken_back_never_happens,
            a_completion_tells_its_outcome_once,
        }
    };
}

/// Declares the tests of [`contract::memory`]($crate::contract::memory) on the [`Device`]($crate::contract::Device) an
/// expression gives, each with the attributes after it.
#[macro_export]
macro_rules! memory_contract {
    ($device:expr $(, #[$attr:meta])* $(,)?) => {
        $crate::tests_on! {
            [$(#[$attr])*] $device, [$crate::contract::memory]:
            buffers_start_zeroed_and_have_the_length_asked_for,
            writers_and_queued_commands_keep_a_buffer_in_use,
            a_kept_writer_never_tears_a_copy,
            a_write_waits_for_the_whole_batch,
            a_host_read_never_sees_half_a_copy,
            queues_that_share_buffers_neither_deadlock_nor_overlap,
            two_writers_do_not_tear,
            a_batch_keeps_values_until_it_resolves,
        }
    };
}

/// Declares the test of [`contract::memory`]($crate::contract::memory) of a backend's own overwrite, on the
/// [`Device`]($crate::contract::Device) an expression gives, with the attributes after it.
#[macro_export]
macro_rules! overwrite_contract {
    ($device:expr $(, #[$attr:meta])* $(,)?) => {
        $crate::tests_on! {
            [$(#[$attr])*] $device, [$crate::contract::memory]:
            an_overwrite_must_fill_its_buffer,
        }
    };
}

/// Declares the tests of [`contract::picked`]($crate::contract::picked) on the backend an expression gives, each with the attributes
/// after it.
#[macro_export]
macro_rules! picked_contract {
    ($backend:expr $(, #[$attr:meta])* $(,)?) => {
        $crate::tests_on! {
            [$(#[$attr])*] $backend, [$crate::contract::picked]:
            wrong_picks_fail_their_batch,
            wrong_staged_picks_fail_their_batch,
            a_call_reads_its_rows_of_buffers_of_all,
            a_staged_call_reads_its_rows_of_buffers_of_all,
            latent_rows_that_pick_nothing_read_zeros,
            staged_rows_that_pick_nothing_read_zeros,
            latent_reads_refuse_what_they_cant_read,
            staged_reads_refuse_what_they_cant_read,
            calls_past_their_buffers_are_refused,
            staged_rows_of_any_lengths_read_as_alone,
            wide_ranges_read_as_their_places_listed,
            latent_ranges_read_as_their_places_listed,
            staged_ranges_read_as_their_places_listed,
            mixed_sources_read_ranges_as_listed,
            mixed_sources_in_blocks_read_ranges_as_listed,
            wrong_ranges_are_refused,
            an_oversized_row_is_read_or_refused,
        }
    };
}

/// Declares the tests of [`contract::norms`]($crate::contract::norms) on the backend an expression gives, each with the attributes
/// after it.
#[macro_export]
macro_rules! norms_contract {
    ($backend:expr $(, #[$attr:meta])* $(,)?) => {
        $crate::tests_on! {
            [$(#[$attr])*] $backend, [$crate::contract::norms]:
            rms_norms_are_the_same_alone_and_among_others,
            rms_norms_once_are_the_same_alone_and_among_others,
            layer_norms_are_the_same_alone_and_among_others,
        }
    };
}

/// Declares the tests of [`contract::feeds`]($crate::contract::feeds) on the backend an expression gives, each with the attributes
/// after it.
#[macro_export]
macro_rules! feeds_contract {
    ($backend:expr $(, #[$attr:meta])* $(,)?) => {
        $crate::tests_on! {
            [$(#[$attr])*] $backend, [$crate::contract::feeds]:
            a_rows_feed_is_the_same_alone_and_among_others,
            a_rows_feed_with_terms_is_the_same_alone_and_among_others,
        }
    };
}

/// Declares the test of [`contract::norms`]($crate::contract::norms) for norms whose weights are a row for each group, on the backend
/// an expression gives, with the attributes after it: for a backend that takes such weights.
#[macro_export]
macro_rules! grouped_norms_contract {
    ($backend:expr $(, #[$attr:meta])* $(,)?) => {
        $crate::tests_on! {
            [$(#[$attr])*] $backend, [$crate::contract::norms]:
            grouped_rms_norms_once_are_the_same_alone_and_among_others,
        }
    };
}
