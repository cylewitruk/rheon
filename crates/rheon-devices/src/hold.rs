//! What an open device keeps, and how that ends.

use rheon_core::Result;

/// What a device's driver keeps while an engine runs there, such as what keeps a GPU awake: ended with the engine, saying how it went.
pub trait Hold {
    /// Ends it: fails if what it did while held did, as a hold that keeps a device awake fails if a launch did.
    fn finish(self) -> Result<()>;

    /// Ends it after a run that came to `outcome`: the run's failure first, then its own.
    fn after<R>(self, outcome: Result<R>) -> Result<R>
    where
        Self: Sized,
    {
        let held = self.finish();
        let outcome = outcome?;
        held.map(|()| outcome)
    }
}

/// Nothing kept.
impl Hold for () {
    fn finish(self) -> Result<()> {
        Ok(())
    }
}

/// Kept if asked for.
impl<H: Hold> Hold for Option<H> {
    fn finish(self) -> Result<()> {
        self.map_or(Ok(()), H::finish)
    }
}

#[cfg(test)]
mod tests {
    use std::{assert_matches, cell::Cell};

    use rheon_core::Error;

    use super::*;

    /// A hold that records when it finishes and may fail.
    struct Failing<'a>(bool, &'a Cell<bool>);

    impl Hold for Failing<'_> {
        fn finish(self) -> Result<()> {
            self.1.set(true);
            if self.0 {
                Err(Error::Abandoned)
            } else {
                Ok(())
            }
        }
    }

    #[test]
    fn a_hold_ends_after_the_run_and_the_runs_failure_comes_first() {
        let finished = Cell::new(false);

        // A hold that ends well leaves the run's outcome alone.
        assert_matches!(Failing(false, &finished).after(Ok(7)), Ok(7));
        assert_matches!(().after(Ok(7)), Ok(7));
        assert_matches!(None::<Failing<'_>>.after(Ok(7)), Ok(7));

        // One that fails fails a run that didn't, with its reason.
        let failed = Some(Failing(true, &finished)).after(Ok(7));
        assert_matches!(failed, Err(Error::Abandoned));

        // A run that failed says its own failure, and the hold is finished all the same.
        finished.set(false);
        let run = Err(Error::Busy);
        let failed: Result<()> = Failing(true, &finished).after(run);
        assert_matches!(failed, Err(Error::Busy));
        assert!(finished.get());
    }
}
