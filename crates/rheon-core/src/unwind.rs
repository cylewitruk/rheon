//! Panics that must not go further.

use std::{
    mem,
    panic::{self, AssertUnwindSafe},
};

/// Runs `f`, and returns `None` if it panicked. What it panicked with is leaked: dropping that could panic again.
pub fn contain<T>(f: impl FnOnce() -> T) -> Option<T> {
    panic::catch_unwind(AssertUnwindSafe(f))
        .map_err(mem::forget)
        .ok()
}

#[cfg(test)]
mod tests {
    use std::panic;

    use super::contain;

    struct PanicsOnDrop;

    impl Drop for PanicsOnDrop {
        fn drop(&mut self) {
            panic!("test payload");
        }
    }

    #[test]
    fn a_payload_that_panics_when_dropped_is_contained() {
        assert_eq!(contain(|| 1), Some(1));
        assert_eq!(contain(|| -> u8 { panic::panic_any(PanicsOnDrop) }), None);
    }
}
