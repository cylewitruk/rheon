//! Memory that Metal keeps where the GPU can use it at once.

use std::{
    fmt,
    sync::{Mutex, MutexGuard, PoisonError},
};

use objc2::{available, rc::Retained, runtime::ProtocolObject};
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBuffer, MTLCommandQueue, MTLDevice, MTLResidencySet, MTLResidencySetDescriptor,
};
use rheon_core::{Error, Result};

/// Buffers that Metal keeps ready for the queues they are [told](Ready::tell) to. The system may still put them off. Without macOS 15,
/// none are.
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
    pub fn new(device: &ProtocolObject<dyn MTLDevice>) -> Result<Self> {
        if !available!(macos = 15.0) {
            return Ok(Self(None));
        }
        let wanted = MTLResidencySetDescriptor::new();
        wanted.setLabel(Some(&NSString::from_str("rheon")));
        let set = device
            .newResidencySetWithDescriptor_error(&wanted)
            .map_err(|e| Error::Backend(e.localizedDescription().to_string()))?;
        Ok(Self(Some(Mutex::new(Set(set)))))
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

    /// Keeps `buffer` ready until it is [let go](Self::remove).
    pub fn add(&self, buffer: &ProtocolObject<dyn MTLBuffer>) {
        if let Some(set) = self.set() {
            set.0.addAllocation(ProtocolObject::from_ref(buffer));
            set.0.commit();
            set.0.requestResidency();
        }
    }

    /// Lets `buffer` go.
    pub fn remove(&self, buffer: &ProtocolObject<dyn MTLBuffer>) {
        if let Some(set) = self.set() {
            set.0.removeAllocation(ProtocolObject::from_ref(buffer));
            set.0.commit();
        }
    }

    /// How many buffers are kept ready.
    #[cfg(test)]
    pub fn count(&self) -> usize {
        self.set().map_or(0, |set| set.0.allocationCount())
    }
}
