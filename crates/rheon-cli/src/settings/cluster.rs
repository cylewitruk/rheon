//! `[cluster]`, which says how long hosts wait for each other as they start together.

use std::time::Duration;

use rheon::builder::joined::Waits;
use rheon_settings::Section;
use serde::{Deserialize, Serialize};

/// `[cluster]`, as the host that others join reads it.
#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(default)]
pub struct Leading {
    /// Seconds within which every host has to have joined.
    pub join_s: u64,
    /// Seconds within which this host's networks have to be connected, once every host has joined.
    pub connect_s: u64,
}

/// `[cluster]`, as a host reads it that joins another: it waits for that for as long as it takes.
#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(default)]
pub struct Joining {
    /// Seconds within which this host's networks have to be connected, once it knows them.
    pub connect_s: u64,
}

/// The builder's.
impl Default for Leading {
    fn default() -> Self {
        let Waits { join, connect } = Waits::default();
        Self {
            join_s: join.as_secs(),
            connect_s: connect.as_secs(),
        }
    }
}

/// The builder's.
impl Default for Joining {
    fn default() -> Self {
        Self {
            connect_s: Leading::default().connect_s,
        }
    }
}

impl Section for Leading {
    const NAME: &'static str = "cluster";
}

impl Section for Joining {
    const NAME: &'static str = Leading::NAME;
}

impl Leading {
    /// How long hosts are waited for.
    pub const fn waits(self) -> Waits {
        Waits {
            join: Duration::from_secs(self.join_s),
            connect: Duration::from_secs(self.connect_s),
        }
    }
}

impl Joining {
    /// How long networks are waited for.
    pub const fn connect(self) -> Duration {
        Duration::from_secs(self.connect_s)
    }
}

#[cfg(test)]
mod tests {
    use rheon_settings::{Layers, Settings};

    use super::*;
    use crate::settings::testing::read;

    #[test]
    fn hosts_wait_as_the_section_says() {
        let leading = |changes: &[&str]| read(changes, Settings::section::<Leading>).waits();
        assert_eq!(leading(&[]), Waits::default());
        let tuned = Waits {
            join: Duration::from_secs(7),
            connect: Duration::from_secs(9),
        };
        assert_eq!(leading(&["cluster.join_s=7", "cluster.connect_s=9"]), tuned);

        let joining = |changes: &[&str]| read(changes, Settings::section::<Joining>).connect();
        assert_eq!(joining(&[]), Waits::default().connect);
        assert_eq!(joining(&["cluster.connect_s=9"]), tuned.connect);
        // It joins nobody within a time.
        let layers = Layers::new().change("cluster.join_s=7").unwrap();
        let mut settings = layers.settings().unwrap();
        settings.section::<Joining>().unwrap();
        assert_eq!(settings.unread(), ["cluster.join_s"]);
    }
}
