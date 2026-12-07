//! Wire ids and timestamps: random and real, or counted and fixed for fixtures.

use std::{
    collections::hash_map::RandomState,
    hash::{BuildHasher as _, Hasher as _},
    sync::atomic::{AtomicU64, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

/// How ids and times are made.
#[derive(Debug, Default)]
pub enum Stamps {
    /// Random ids and the clock.
    #[default]
    Random,
    /// Ids numbered in order, and one time, so replies are exact bytes.
    Counted {
        /// The time every reply gives, in Unix seconds.
        created: u64,
        /// The next id's number.
        next: AtomicU64,
    },
}

impl Stamps {
    /// Counted ids from 0, and `created` as every time.
    pub const fn counted(created: u64) -> Self {
        Self::Counted {
            created,
            next: AtomicU64::new(0),
        }
    }

    /// A new id: `prefix`, then random hex or the next number.
    pub fn id(&self, prefix: &str) -> String {
        match self {
            Self::Random => {
                let word = || RandomState::new().build_hasher().finish();
                format!("{prefix}{:016x}{:016x}", word(), word())
            }
            Self::Counted { next, .. } => {
                format!("{prefix}{}", next.fetch_add(1, Ordering::Relaxed))
            }
        }
    }

    /// The time now, in Unix seconds.
    pub fn now(&self) -> u64 {
        match self {
            Self::Random => SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |since| since.as_secs()),
            Self::Counted { created, .. } => *created,
        }
    }
}
