//! What a backend with batches that copy promises of its buffers, queues and completions, as tests generic over the backend. A
//! backend's tests give its [`Device`] to each module's macro, which declares the module's tests there.

use rheon_core::{Backend, Result};

pub mod behind;
pub mod completions;
pub mod memory;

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
}

/// Declares a test for each function named, of a module of [`contract`](crate::contract), on a device.
#[doc(hidden)]
#[macro_export]
macro_rules! contract_tests {
    (@one [$(#[$attr:meta])*] $device:expr, $module:ident, $name:ident) => {
        #[test]
        $(#[$attr])*
        fn $name() {
            $crate::contract::$module::$name(&$device);
        }
    };
    ($attrs:tt $device:expr, $module:ident: $($name:ident),* $(,)?) => {
        $($crate::contract_tests! { @one $attrs $device, $module, $name })*
    };
}

/// Declares the tests of [`contract::behind`]($crate::contract::behind) on the [`Device`]($crate::contract::Device) an
/// expression gives, each with the attributes after it.
#[macro_export]
macro_rules! behind_contract {
    ($device:expr $(, #[$attr:meta])* $(,)?) => {
        $crate::contract_tests! {
            [$(#[$attr])*] $device, behind:
            buffers_are_put_behind_the_last_one,
            room_is_given_out_once,
            frozen_handles_read_all_and_forks_share_them,
        }
    };
}

/// Declares the tests of [`contract::completions`]($crate::contract::completions) on the [`Device`]($crate::contract::Device) an
/// expression gives, each with the attributes after it.
#[macro_export]
macro_rules! completions_contract {
    ($device:expr $(, #[$attr:meta])* $(,)?) => {
        $crate::contract_tests! {
            [$(#[$attr])*] $device, completions:
            reordered_completions_resolve_independently,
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

/// Declares the tests of [`contract::memory`]($crate::contract::memory) on the [`Device`]($crate::contract::Device) an
/// expression gives, each with the attributes after it.
#[macro_export]
macro_rules! memory_contract {
    ($device:expr $(, #[$attr:meta])* $(,)?) => {
        $crate::contract_tests! {
            [$(#[$attr])*] $device, memory:
            buffers_start_zeroed_and_have_the_length_asked_for,
            an_overwrite_must_fill_its_buffer,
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
