//! How a backend is prepared for an engine: the settings it reads, and what it keeps while the engine runs. Each backend implements
//! [`Prepare`] beside itself; the builder only calls it.

use std::{path::PathBuf, sync::Arc};

use rheon_settings::{self as settings, Section, Settings};
use serde::{Deserialize, Serialize};

use crate::{Backend, Error, Result};

/// An invalid memory budget.
#[derive(Debug, thiserror::Error)]
pub enum BudgetError {
    /// The requested allocation exceeds the address space.
    #[error("{count} of {unit} bytes")]
    Overflow {
        /// Number of entries.
        count: usize,
        /// Unit.
        unit: usize,
    },
}

/// A backend the builder prepares, once its settings are read: what it keeps while it runs, such as a hold that keeps it awake.
pub trait Prepare: Backend + Sized {
    /// What it keeps, finished where the engine ends. It has no handle of the backend that [`prepare`](Self::prepare) gives, as it may end
    /// only once nobody has one.
    type Hold: Hold + Send + 'static;
    /// Its settings.
    type Settings;

    /// Reads them, for a model with routed experts if `experts`.
    fn settings(settings: &mut Settings, experts: bool) -> settings::Result<Self::Settings>;

    /// Prepares it as `settings` say.
    fn prepare(self, settings: &Self::Settings) -> Result<(Arc<Self>, Self::Hold)>;
}

/// What a backend keeps while an engine runs on it, from its [preparation](Prepare): ended with the engine, saying how it went.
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

/// `count` units of `unit` bytes each, if that many fit.
pub fn bytes(count: usize, unit: usize) -> Result<usize> {
    count
        .checked_mul(unit)
        .ok_or_else(|| Error::request(BudgetError::Overflow { count, unit }))
}

/// The host.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(default)]
pub struct HostSettings {
    /// Whether the GPU is kept from sleeping between steps.
    pub awake: bool,
    /// Microseconds each launch that keeps the GPU awake is meant to take. A step may wait for the one that runs.
    pub awake_launch_us: u64,
    /// A file on this host to write every command buffer's times to, as it completes, for diagnostics; none writes nothing.
    pub gpu_times: Option<PathBuf>,
    /// Rows an expert from which a forward product decodes escaped weights first instead of reading them in place; none reads them in
    /// place. Measured per host class.
    pub escaped_decoded_from: Option<usize>,
}

impl Default for HostSettings {
    fn default() -> Self {
        Self {
            awake: false,
            awake_launch_us: 50,
            gpu_times: None,
            escaped_decoded_from: None,
        }
    }
}

impl Section for HostSettings {
    const NAME: &'static str = "host";
}

/// The freed memory that a backend keeps.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(default)]
pub struct FreedSettings {
    /// MiB of freed memory kept for reuse.
    pub keep_freed_mib: usize,
}

impl Default for FreedSettings {
    fn default() -> Self {
        Self {
            keep_freed_mib: 1024,
        }
    }
}

/// Beside the store's own.
impl Section for FreedSettings {
    const NAME: &'static str = "store";
}

/// What every backend here reads of the settings, so that one file of them serves each, whatever it makes use of.
#[derive(Clone, Debug)]
pub struct BackendSettings {
    /// The host.
    pub host: HostSettings,
    /// MiB of freed memory kept for reuse.
    pub keep_freed_mib: usize,
}

impl BackendSettings {
    /// Reads them: freed memory is kept beside a store alone, so for a model without `experts` none is, and the store's section stays
    /// unread.
    pub fn read(settings: &mut Settings, experts: bool) -> settings::Result<Self> {
        let host = settings.section()?;
        let keep_freed_mib = if experts {
            settings.section::<FreedSettings>()?.keep_freed_mib
        } else {
            0
        };
        Ok(Self {
            host,
            keep_freed_mib,
        })
    }

    /// Bytes of freed memory kept for reuse.
    pub fn keep_freed(&self) -> Result<usize> {
        bytes(self.keep_freed_mib, 1 << 20)
    }
}

#[cfg(test)]
mod tests {
    use std::{assert_matches, cell::Cell};

    use rheon_settings::Layers;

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

    fn host(layers: Layers) -> HostSettings {
        let mut settings = layers.settings().unwrap();
        BackendSettings::read(&mut settings, false).unwrap().host
    }

    /// The launches that keep the GPU awake take 50 µs unless a change says otherwise.
    #[test]
    fn awake_launches_are_a_setting() {
        assert_eq!(host(Layers::new()).awake_launch_us, 50);

        let changed = Layers::new().change("host.awake_launch_us=500").unwrap();
        assert_eq!(host(changed).awake_launch_us, 500);
    }
}
