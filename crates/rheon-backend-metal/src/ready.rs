//! Memory that Metal keeps where the GPU can use it at once.

use std::{
    fmt,
    sync::{
        Mutex, MutexGuard, PoisonError,
        atomic::{AtomicBool, Ordering},
    },
};

use objc2::{available, rc::Retained, runtime::ProtocolObject};
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBuffer, MTLCommandQueue, MTLDevice, MTLResidencySet, MTLResidencySetDescriptor,
};

/// Buffers that Metal keeps ready for the queues they are [told](Ready::tell) to. The system may still put them off. Where there is no
/// such set, none are.
pub struct Ready(Option<Mutex<Set>>);

struct Set(Retained<ProtocolObject<dyn MTLResidencySet>>);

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
        Self(set.map(|set| Mutex::new(Set(set))))
    }

    fn set(&self) -> Option<MutexGuard<'_, Set>> {
        let set = self.0.as_ref()?;
        Some(set.lock().unwrap_or_else(PoisonError::into_inner))
    }

    /// Keeps the buffers ready for `queue`, also those that come later.
    pub fn tell(&self, queue: &ProtocolObject<dyn MTLCommandQueue>) {
        if let Some(set) = self.set() {
            queue.addResidencySet(&set.0);
        }
    }

    /// Keeps buffers ready from now on, or lets them go, one after another: each with whether it was, and whether it should be.
    pub fn change<'a>(
        &self,
        changes: impl Iterator<Item = (&'a ProtocolObject<dyn MTLBuffer>, &'a AtomicBool, bool)>,
    ) {
        let Some(set) = self.set() else {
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
                set.0.addAllocation(buffer);
            } else {
                set.0.removeAllocation(buffer);
            }
            any = true;
            added |= wanted;
        }
        if any {
            set.0.commit();
        }
        if added {
            set.0.requestResidency();
        }
    }

    /// How many buffers are kept ready, where any can be.
    #[cfg(test)]
    pub fn count(&self) -> Option<usize> {
        self.set().map(|set| set.0.allocationCount())
    }
}
