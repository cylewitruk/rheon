//! Checking what a store read: each load it committed to, once it ended, against the checkpoint read another way.

use std::{
    collections::BTreeSet,
    sync::mpsc::Receiver,
    time::{Duration, Instant},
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

/// Checks the loads `handed` brings, each once it has ended, with `holds`, until `done` says so and nothing more comes. A load that
/// failed isn't checked.
pub fn check<B: Backend>(
    handed: Receiver<(u64, Lease<B>)>,
    holds: impl Fn(&Lease<B>) -> Result<bool>,
    done: impl Fn() -> bool,
) -> Result<Checked> {
    let mut checked = Checked::default();
    loop {
        match handed.recv_timeout(Duration::from_millis(10)) {
            Ok((load, lease)) => {
                if lease.loaded().wait_host().is_ok() {
                    if holds(&lease)? {
                        checked.matched.insert(load);
                    } else {
                        checked.mismatched.insert(load);
                    }
                }
            }
            Err(_) if done() => return Ok(checked),
            Err(_) => {}
        }
    }
}

/// Whether `checked` covers what `lines` say was loaded, exactly: every load that succeeded was checked and held what it should, and
/// at least one was. The reason if not.
pub fn verdict(checked: &Checked, lines: &[Line]) -> std::result::Result<usize, String> {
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
        return Err(format!(
            "{} loads hold other bytes: {:?}",
            checked.mismatched.len(),
            checked.mismatched
        ));
    }
    if loaded.is_empty() {
        return Err("nothing was loaded, so nothing was checked".into());
    }
    if checked.matched != loaded {
        let missed = loaded.difference(&checked.matched).count();
        let extra = checked.matched.difference(&loaded).count();
        return Err(format!(
            "{missed} loads that succeeded weren't checked, and {extra} checked didn't succeed"
        ));
    }
    Ok(loaded.len())
}

/// Waits until every load that `lines` say was committed to has ended, or `patience` runs out.
pub fn settled(lines: impl Fn() -> Vec<Line>, patience: Duration) -> bool {
    let until = Instant::now() + patience;
    loop {
        let lines = lines();
        let committed: BTreeSet<u64> = (lines.iter())
            .filter_map(|line| match line.event {
                Event::Committed { load } => Some(load),
                _ => None,
            })
            .collect();
        let ended: BTreeSet<u64> = (lines.iter())
            .filter_map(|line| match line.event {
                Event::Ended { load, .. } => Some(load),
                _ => None,
            })
            .collect();
        if committed.is_subset(&ended) {
            return true;
        }
        if Instant::now() > until {
            return false;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
}
