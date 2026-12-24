//! Which CPUs a thread runs on, on Linux: a routed set's router kept on a CPU of its own, apart from the rank's other threads. A
//! thread starts with its creator's CPUs, so a rank that takes the router's CPU out of its first thread's before it starts others keeps
//! every later thread off it; the router is then set onto it, which `jaccl-rs`'s `pin_current` refuses as it lies outside the thread's
//! CPUs.

use std::{io, mem};

use rheon_core::{Error, Result, error::Cause};

/// Linux router CPU selection and affinity failures.
#[derive(Debug, thiserror::Error)]
pub enum AffinityError {
    /// Reading the affinity mask failed.
    #[error("reading CPUs: {source}")]
    Read {
        /// Original failure.
        source: Cause,
    },
    /// Setting the affinity mask failed.
    #[error("setting CPUs {cpus:?}: {source}")]
    Set {
        /// Requested affinity mask.
        cpus: Vec<usize>,
        /// Original failure.
        source: io::Error,
    },
    /// The applied mask differs from the requested mask.
    #[error("CPUs {now:?} once set to {cpus:?}")]
    Changed {
        /// Observed CPU affinity.
        now: Vec<usize>,
        /// Requested affinity mask.
        cpus: Vec<usize>,
    },
    /// The selected CPU is outside the mask.
    #[error("the router's CPU {cpu} isn't one of this rank's, {original:?}")]
    Unavailable {
        /// Requested router CPU.
        cpu: usize,
        /// CPUs available before reservation.
        original: Vec<usize>,
    },
    /// The selected CPU is the only available one.
    #[error("the router's CPU {cpu} is this rank's only one")]
    Only {
        /// Requested router CPU.
        cpu: usize,
    },
}

/// Bits of a word of a mask of CPUs.
const BITS: usize = usize::BITS as usize;

/// The CPUs the calling thread may run on, in order, as `jaccl-rs` reads them (masks of any size).
pub fn allowed() -> Result<Vec<usize>> {
    jaccl_rs::affinity::allowed_cpus().map_err(|error| {
        Error::backend(AffinityError::Read {
            source: Cause::new(error),
        })
    })
}

/// Lets the calling thread run on `cpus` only, and checks that it then does.
pub fn set(cpus: &[usize]) -> Result<()> {
    let words = cpus.iter().max().map_or(1, |&last| last / BITS + 1);
    let mut mask = vec![0_usize; words];
    for &cpu in cpus {
        mask[cpu / BITS] |= 1 << (cpu % BITS);
    }
    // SAFETY: Linux takes a byte length and a readable array of native words that long; PID 0 is the calling thread.
    let done = unsafe {
        libc::sched_setaffinity(0, mem::size_of_val(mask.as_slice()), mask.as_ptr().cast())
    };
    if done != 0 {
        return Err(Error::backend(AffinityError::Set {
            source: io::Error::last_os_error(),
            cpus: cpus.to_vec(),
        }));
    }
    let now = allowed()?;
    if now != cpus {
        return Err(Error::backend(AffinityError::Changed {
            now,
            cpus: cpus.to_vec(),
        }));
    }
    Ok(())
}

/// Keeps `cpu` for a routed set's router: takes it out of the calling thread's CPUs, so that every thread it starts after runs on
/// the rest. Refuses a CPU the thread may not run on, and the last one it may. The thread's CPUs after.
pub fn keep_for_router(cpu: usize) -> Result<Vec<usize>> {
    let original = allowed()?;
    if !original.contains(&cpu) {
        return Err(Error::request(AffinityError::Unavailable { cpu, original }));
    }
    let rest: Vec<usize> = original.into_iter().filter(|&other| other != cpu).collect();
    if rest.is_empty() {
        return Err(Error::request(AffinityError::Only { cpu }));
    }
    set(&rest)?;
    Ok(rest)
}

#[cfg(test)]
mod tests {
    use std::thread;

    use super::*;

    /// A CPU kept for the router leaves the threads started after; the router's thread can be set onto it.
    #[test]
    fn a_cpu_kept_for_the_router_leaves_later_threads_and_takes_the_router() {
        let first = thread::spawn(|| {
            let original = allowed().unwrap();
            if original.len() < 2 {
                return;
            }
            let cpu = original[0];
            let rest = keep_for_router(cpu).unwrap();
            assert_eq!(rest, original[1..]);
            assert_eq!(thread::spawn(|| allowed().unwrap()).join().unwrap(), rest);
            let router = thread::spawn(move || {
                set(&[cpu]).unwrap();
                allowed().unwrap()
            });
            assert_eq!(router.join().unwrap(), [cpu]);
            assert!(keep_for_router(cpu).is_err());
        });
        first.join().unwrap();
    }
}
