//! Checking what a store read: each load it committed to, once it ended, against the checkpoint read another way.

use std::{
    collections::BTreeSet,
    panic,
    sync::{Mutex, PoisonError, mpsc::Receiver},
    thread,
};

use rheon_core::{Backend, Completion as _, Lease, ReadBack, Result};
use rheon_experts::{
    Reader,
    recording::{End, Event, Line},
};
use serde::Serialize;

/// What a check found.
#[derive(Clone, Debug, Default, Serialize)]
pub struct Checked {
    /// Loads checked and found whole.
    pub matched: BTreeSet<u64>,
    /// Loads whose bytes differ.
    pub mismatched: BTreeSet<u64>,
}

/// Whether `lease`'s expert, read back through `backend`, holds what `reader` reads of it, part by part.
pub fn holds<B: ReadBack>(backend: &B, lease: &Lease<B>, reader: &impl Reader) -> Result<bool> {
    let key = lease.key();
    let bytes = backend.read_back(lease.buffer())?;
    for (part, range) in reader.parts(key)?.into_iter().enumerate() {
        let mut want = vec![0; range.len()];
        reader.read_into(key, part, 0, &mut want)?;
        if bytes.get(range) != Some(&want[..]) {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Checks the loads `handed` brings, each once it has ended, with `holds`, until the channel ends: when the store stops checking and
/// what it handed is taken. A load that failed isn't checked.
pub fn check<B: Backend>(
    handed: Receiver<(u64, Lease<B>)>,
    holds: impl Fn(&Lease<B>) -> Result<bool> + Sync,
) -> Result<Checked> {
    // Enough threads that leases waiting to be checked don't fill the store.
    let handed = Mutex::new(handed);
    let checked = Mutex::new(Checked::default());
    thread::scope(|scope| {
        let threads: Vec<_> = (0..CHECKERS)
            .map(|_| {
                scope.spawn(|| -> Result<()> {
                    loop {
                        let next = handed.lock().unwrap_or_else(PoisonError::into_inner).recv();
                        let Ok((load, lease)) = next else {
                            return Ok(());
                        };
                        if lease.loaded().wait_host().is_ok() {
                            let held = holds(&lease)?;
                            drop(lease);
                            let mut checked =
                                checked.lock().unwrap_or_else(PoisonError::into_inner);
                            if held {
                                checked.matched.insert(load);
                            } else {
                                checked.mismatched.insert(load);
                            }
                        }
                    }
                })
            })
            .collect();
        threads.into_iter().try_for_each(|thread| {
            thread
                .join()
                .unwrap_or_else(|panic| panic::resume_unwind(panic))
        })
    })?;
    Ok(checked.into_inner().unwrap_or_else(PoisonError::into_inner))
}

/// Threads that check.
const CHECKERS: usize = 4;

/// A replay did not verify its successful loads.
#[derive(Debug, thiserror::Error)]
pub enum CheckError {
    /// Some loads returned different data.
    #[error("loads holding other bytes: {0:?}")]
    Mismatch(BTreeSet<u64>),
    /// No loads were observed.
    #[error("nothing was loaded, so nothing was checked")]
    Empty,
    /// The checked loads do not match the successful loads.
    #[error("{0} loads that succeeded weren't checked, and {1} checked didn't succeed")]
    Coverage(usize, usize),
}

/// Whether `checked` covers what `lines` say was loaded, exactly: every load that succeeded was checked and held what it should, and
/// at least one was. The reason if not.
pub fn verdict(checked: &Checked, lines: &[Line]) -> std::result::Result<usize, CheckError> {
    let loaded: BTreeSet<u64> = (lines.iter())
        .filter_map(|line| match line.event {
            Event::Ended {
                load,
                end: End::Loaded,
            } => Some(load),
            _ => None,
        })
        .collect();
    if !checked.mismatched.is_empty() {
        return Err(CheckError::Mismatch(checked.mismatched.clone()));
    }
    if loaded.is_empty() {
        return Err(CheckError::Empty);
    }
    if checked.matched != loaded {
        let missed = loaded.difference(&checked.matched).count();
        let extra = checked.matched.difference(&loaded).count();
        return Err(CheckError::Coverage(missed, extra));
    }
    Ok(loaded.len())
}
