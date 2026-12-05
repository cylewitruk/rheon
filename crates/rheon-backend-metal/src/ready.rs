//! Memory that Metal keeps where the GPU can use it at once.

use std::{
    fmt,
    sync::{
        Arc, Mutex, MutexGuard, PoisonError,
        atomic::{AtomicBool, Ordering},
    },
    thread,
    time::Duration,
};

use objc2::{available, rc::Retained, runtime::ProtocolObject};
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBuffer, MTLCommandQueue, MTLDevice, MTLResidencySet, MTLResidencySetDescriptor,
};

/// How often Metal is asked again. It lets buffers go that no queue has used for about a second.
const AGAIN: Duration = Duration::from_millis(500);

/// Buffers that Metal keeps ready for the queues they are [told](Ready::tell) to. The system may still put them off. Where there is no
/// such set, none are.
pub struct Ready(Option<Arc<Mutex<Set>>>);

struct Set {
    metal: Retained<ProtocolObject<dyn MTLResidencySet>>,
    /// Whether a thread asks again and again.
    asking: bool,
}

// SAFETY: a residency set belongs to no thread. Those that change it take turns by the mutex.
unsafe impl Send for Set {}

impl fmt::Debug for Ready {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("Ready").finish_non_exhaustive()
    }
}

impl Ready {
    /// None yet.
    pub fn new(device: &ProtocolObject<dyn MTLDevice>) -> Self {
        if !available!(macos = 15.0) {
            return Self(None);
        }
        let wanted = MTLResidencySetDescriptor::new();
        wanted.setLabel(Some(&NSString::from_str("rheon")));
        let set = device.newResidencySetWithDescriptor_error(&wanted).ok();
        Self(set.map(|metal| {
            let set = Set {
                metal,
                asking: false,
            };
            Arc::new(Mutex::new(set))
        }))
    }

    fn set(&self) -> Option<MutexGuard<'_, Set>> {
        let set = self.0.as_ref()?;
        Some(set.lock().unwrap_or_else(PoisonError::into_inner))
    }

    /// Keeps the buffers ready for `queue`, also those that come later.
    pub fn tell(&self, queue: &ProtocolObject<dyn MTLCommandQueue>) {
        if let Some(set) = self.set() {
            queue.addResidencySet(&set.metal);
        }
    }

    /// Keeps buffers ready from now on, or lets them go, one after another: each with whether it was, and whether it should be.
    pub fn change<'a>(
        &self,
        changes: impl Iterator<Item = (&'a ProtocolObject<dyn MTLBuffer>, &'a AtomicBool, bool)>,
    ) {
        let Some(mut set) = self.set() else {
            return;
        };
        let (mut any, mut added) = (false, false);
        for (buffer, is, wanted) in changes {
            // Only changed while the set is locked.
            if is.swap(wanted, Ordering::Relaxed) == wanted {
                continue;
            }
            let buffer = ProtocolObject::from_ref(buffer);
            if wanted {
                set.metal.addAllocation(buffer);
            } else {
                set.metal.removeAllocation(buffer);
            }
            any = true;
            added |= wanted;
        }
        if any {
            set.metal.commit();
        }
        if added {
            set.metal.requestResidency();
            if !set.asking {
                set.asking = self.ask_again();
            }
        }
    }

    /// Starts the thread that asks again while there are any, until this is dropped.
    fn ask_again(&self) -> bool {
        let Some(set) = &self.0 else {
            return false;
        };
        let set = Arc::downgrade(set);
        let thread = thread::Builder::new().name("rheon-ready".into());
        let thread = thread.spawn(move || {
            loop {
                thread::sleep(AGAIN);
                let Some(set) = set.upgrade() else {
                    return;
                };
                let set = set.lock().unwrap_or_else(PoisonError::into_inner);
                if set.metal.allocationCount() > 0 {
                    set.metal.requestResidency();
                }
            }
        });
        thread.is_ok()
    }

    /// How many buffers are kept ready, where any can be.
    #[cfg(test)]
    pub fn count(&self) -> Option<usize> {
        self.set().map(|set| set.metal.allocationCount())
    }
}
