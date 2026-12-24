//! Recorded kernel launches.

use std::{
    collections::BTreeMap,
    fmt,
    ptr::{self, NonNull},
    sync::Arc,
};

use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLBuffer, MTLComputeCommandEncoder, MTLComputePipelineState as _, MTLResource,
    MTLResourceUsage, MTLSize,
};
use rheon_core::{Error, Lease, Result};

use crate::{
    Backend,
    access::{Use, User},
    barrier::Span,
    kernels::Pipeline,
    memory::{Allocation, Grant, View},
};

/// The most bytes that Metal takes with a launch.
const INLINE: usize = 4096;

/// The size of a launch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Grid {
    /// Threadgroups.
    Groups([usize; 3]),
    /// Threads.
    Threads([usize; 3]),
}

/// The launch dimensions exceed a Metal limit.
#[derive(Debug, thiserror::Error)]
pub enum LaunchError {
    /// A grid axis or threadgroup is too large.
    #[error(
        "grid {grid:?} with group {group:?} exceeds the index range or limit of {most} threads"
    )]
    Size {
        /// Requested launch size.
        grid: Grid,
        /// Threads per group.
        group: [usize; 3],
        /// Maximum threads per group.
        most: usize,
    },
}

/// Checks that a launch fits a pipeline that takes `most` threads in a group: kernels count positions in 32 bits.
fn check(grid: Grid, group: [usize; 3], most: usize) -> Result<()> {
    let (Grid::Groups(size) | Grid::Threads(size)) = grid;
    let threads = group.iter().try_fold(1_usize, |all, &n| all.checked_mul(n));
    let counted = size.iter().all(|&n| u32::try_from(n).is_ok());
    if counted && threads.is_some_and(|threads| threads <= most) {
        Ok(())
    } else {
        Err(Error::capability(LaunchError::Size { grid, group, most }))
    }
}

/// Leased memory that launches find by themselves. While this is there, nobody writes it.
pub struct Found {
    held: Vec<Grant>,
    /// Their owners may have them back after that.
    _leases: Vec<Lease<Backend>>,
}

impl fmt::Debug for Found {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Found")
            .field("held", &self.held.len())
            .finish_non_exhaustive()
    }
}

impl Found {
    /// The buffers of `leases`, which are loaded.
    pub fn new(leases: Vec<Lease<Backend>>) -> Self {
        let held = leases.iter();
        let held = held.map(|lease| (Arc::clone(&lease.buffer().0), Use::Read));
        Self {
            held: Grant::all(User::Host, held.collect()),
            _leases: leases,
        }
    }

    /// Tells an encoder that its launches use the memory.
    fn tell(&self, encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>) {
        let held = self.held.iter();
        tell(encoder, held.map(|grant| grant.held().metal()));
    }
}

/// Tells an encoder that its launches read buffers that they find by address.
fn tell<'a>(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    buffers: impl Iterator<Item = &'a ProtocolObject<dyn MTLBuffer>>,
) {
    let mut resources: Vec<NonNull<ProtocolObject<dyn MTLResource>>> = buffers
        .map(|buffer| NonNull::from(ProtocolObject::from_ref(buffer)))
        .collect();
    // Parts of one memory are the same buffer, and leased ones come by their memories.
    resources.dedup();
    if resources.is_empty() {
        return;
    }
    // All of them, not only the first.
    let Some(first) = NonNull::new(resources.as_mut_ptr()) else {
        return;
    };
    // SAFETY: as many resources as are counted, which the caller keeps.
    unsafe { encoder.useResources_count_usage(first, resources.len(), MTLResourceUsage::Read) };
}

/// A validation word set by a Metal launch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ValidationError {
    /// Pick indices, order or length were invalid.
    #[error("invalid attention picks or read length")]
    AttentionPicks,
    /// A read cannot address a chosen key.
    #[error("unreadable attention pick")]
    AttentionKey,
    /// A full route selected an absent expert.
    #[error("unlisted expert")]
    UnlistedExpert,
    /// An expert id is outside the table.
    #[error("invalid expert pick")]
    ExpertIndex,
    /// The token is outside the embedding table.
    #[error("invalid token index")]
    Token,
    /// The token has no entry in the n-gram map.
    #[error("token outside n-gram map")]
    TokenMap,
}

/// A word that a launch sets if something is wrong.
#[derive(Clone, Debug)]
pub struct Flag {
    word: Arc<Allocation>,
    means: ValidationError,
}

impl Flag {
    /// Fails if it's set. Only once the launch has ended.
    pub fn check(&self) -> Result<()> {
        if self.word.read().iter().any(|byte| *byte != 0) {
            return Err(match self.means {
                ValidationError::UnlistedExpert | ValidationError::ExpertIndex => {
                    Error::contract(self.means)
                }
                ValidationError::AttentionPicks
                | ValidationError::AttentionKey
                | ValidationError::Token
                | ValidationError::TokenMap => Error::mismatch(self.means),
            });
        }
        Ok(())
    }
}

/// A launch's arguments, with their indices.
#[derive(Clone, Debug, Default)]
pub struct Arguments {
    buffers: Vec<(usize, View, Use)>,
    /// What kernels read by address.
    reached: Vec<View>,
    constants: Vec<(usize, Vec<u8>)>,
    found: Option<Arc<Found>>,
    flag: Option<Flag>,
}

impl Arguments {
    /// Buffers from index 0 on, then 32-bit constants.
    pub fn in_order<const B: usize, const C: usize>(
        buffers: [(View, Use); B],
        constants: [i32; C],
    ) -> Self {
        let mut arguments = Self::default();
        for (index, (view, mode)) in buffers.into_iter().enumerate() {
            arguments = arguments.buffer(index, view, mode);
        }
        for (index, constant) in constants.into_iter().enumerate() {
            arguments = arguments.constant(B + index, constant.to_ne_bytes());
        }
        arguments
    }

    /// Adds a buffer.
    pub fn buffer(mut self, index: usize, view: View, mode: Use) -> Self {
        self.buffers.push((index, view, mode));
        self
    }

    /// Adds what the kernel reads by an address that is in another argument.
    pub fn reached(mut self, view: View) -> Self {
        self.reached.push(view);
        self
    }

    /// Adds what the kernel finds by itself.
    pub fn found(mut self, found: Arc<Found>) -> Self {
        self.found = Some(found);
        self
    }

    /// Adds a word that the kernel sets if what it `means` has happened. Then its batch fails.
    pub fn flag(mut self, backend: &Backend, index: usize, means: ValidationError) -> Result<Self> {
        let word = Arc::new(Allocation::new(backend, size_of::<u32>())?);
        let view = View::from(Arc::clone(&word));
        self.flag = Some(Flag { word, means });
        Ok(self.buffer(index, view, Use::Write))
    }

    /// Adds a table that the kernel reads, as its bytes: with the launch if Metal takes it there, else as a buffer.
    pub fn table(self, backend: &Backend, index: usize, bytes: Vec<u8>) -> Result<Self> {
        if (1..=INLINE).contains(&bytes.len()) {
            return Ok(self.bytes(index, bytes));
        }
        let allocation = Allocation::new(backend, bytes.len())?;
        allocation.write(0, &bytes)?;
        Ok(self.buffer(index, View::from(Arc::new(allocation)), Use::Read))
    }

    /// Adds a constant, as its bytes.
    pub fn constant<const N: usize>(self, index: usize, bytes: [u8; N]) -> Self {
        self.bytes(index, bytes.into())
    }

    /// Adds a constant of any size, as its bytes.
    pub fn bytes(mut self, index: usize, bytes: Vec<u8>) -> Self {
        self.constants.push((index, bytes));
        self
    }
}

/// A kernel and what it runs on.
#[derive(Debug)]
pub struct Dispatch {
    pipeline: Pipeline,
    arguments: Arguments,
    grid: Grid,
    group: [usize; 3],
    label: &'static str,
}

impl Dispatch {
    /// A launch of `grid` in threadgroups of `group`. Fails if the GPU doesn't take it.
    ///
    /// # Safety
    ///
    /// The arguments must be what the kernel declares, and all that it reads by address must be among them, or [found](Arguments::found). It must only write
    /// the buffers given as [`Use::Write`], and stay within [what each view may use](View::bytes): its part, or its whole
    /// allocation.
    pub unsafe fn new(
        pipeline: Pipeline,
        arguments: Arguments,
        grid: Grid,
        group: [usize; 3],
    ) -> Result<Self> {
        check(grid, group, pipeline.maxTotalThreadsPerThreadgroup())?;
        Ok(Self {
            pipeline,
            arguments,
            grid,
            group,
            label: "",
        })
    }

    /// The same launch, named `label`.
    #[must_use]
    pub const fn labelled(mut self, label: &'static str) -> Self {
        self.label = label;
        self
    }

    /// Its name.
    pub const fn label(&self) -> &'static str {
        self.label
    }

    /// What the launch uses.
    fn views(&self) -> impl Iterator<Item = (&View, Use)> {
        let Arguments {
            buffers, reached, ..
        } = &self.arguments;
        let bound = buffers.iter().map(|(_, view, mode)| (view, *mode));
        bound.chain(reached.iter().map(|view| (view, Use::Read)))
    }

    /// The allocations that the launch uses.
    pub fn uses(&self) -> Vec<(&Arc<Allocation>, Use)> {
        let views = self.views();
        views
            .flat_map(|(view, mode)| view.allocations().map(move |of| (of, mode)))
            .collect()
    }

    /// What has to be kept until the launch has ended, and then looked at.
    pub fn after(&self) -> (Option<&Arc<Found>>, Option<&Flag>) {
        (self.arguments.found.as_ref(), self.arguments.flag.as_ref())
    }

    /// The bytes that the launch uses.
    pub fn spans(&self) -> Vec<Span> {
        self.views()
            .map(|(view, mode)| Span {
                memory: view.allocation().memory_id(),
                bytes: view.bytes(),
                mode,
            })
            .collect()
    }

    /// Whether a part of an allocation is all that some argument uses.
    pub fn has_parts(&self) -> bool {
        self.views().any(|(view, _)| view.is_part())
    }

    /// Encodes launches in a row, after `before` of each.
    pub fn encode_all(
        dispatches: &[&Self],
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        mut before: impl FnMut(&Self),
    ) {
        let reached = dispatches.iter().flat_map(|d| &d.arguments.reached);
        let reached: BTreeMap<_, _> = reached
            .map(|view| (view.allocation().memory_id(), view.allocation()))
            .collect();
        tell(
            encoder,
            reached.values().map(|allocation| allocation.metal()),
        );
        let found = dispatches
            .iter()
            .filter_map(|d| d.arguments.found.as_deref());
        let found: BTreeMap<_, _> = found.map(|found| (ptr::from_ref(found), found)).collect();
        for found in found.values() {
            found.tell(encoder);
        }
        for dispatch in dispatches {
            before(dispatch);
            dispatch.encode(encoder);
        }
    }

    /// Encodes the launch.
    fn encode(&self, encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>) {
        encoder.setComputePipelineState(&self.pipeline);
        for (index, view, _) in &self.arguments.buffers {
            // SAFETY: the view's binding is within its buffer, the part's grants keep other users out until the GPU has
            // finished, and the kernel stays within the buffer as `new` requires.
            unsafe {
                encoder.setBuffer_offset_atIndex(
                    Some(view.allocation().metal()),
                    view.binding(),
                    *index,
                );
            }
        }
        for (index, bytes) in &self.arguments.constants {
            let start = NonNull::from(bytes.as_slice()).cast();
            // SAFETY: the bytes are the constant's, and Metal copies them.
            unsafe { encoder.setBytes_length_atIndex(start, bytes.len(), *index) };
        }
        let size = |[width, height, depth]: [usize; 3]| MTLSize {
            width,
            height,
            depth,
        };
        match self.grid {
            Grid::Groups(grid) => {
                encoder.dispatchThreadgroups_threadsPerThreadgroup(size(grid), size(self.group));
            }
            Grid::Threads(grid) => {
                encoder.dispatchThreads_threadsPerThreadgroup(size(grid), size(self.group));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::assert_matches;

    use super::{
        Error,
        Grid::{Groups, Threads},
        check,
    };

    #[test]
    fn launches_must_fit_the_pipeline_and_32_bits() {
        let last = u32::MAX as usize;
        for grid in [
            Groups([last, 1, 1]),
            Threads([1, last, 1]),
            Groups([1, 1, last]),
        ] {
            check(grid, [32, 2, 2], 128).unwrap();
        }
        for (grid, group, most) in [
            (Groups([1, 1, 1]), [1024, 1, 1], 1023),
            (Threads([1, 1, 1]), [32, 2, 2], 127),
            (Threads([1, 1, 1]), [usize::MAX, 2, 1], usize::MAX),
            (Groups([last + 1, 1, 1]), [1, 1, 1], 1024),
            (Threads([1, last + 1, 1]), [1, 1, 1], 1024),
            (Threads([1, 1, last + 1]), [1, 1, 1], 1024),
        ] {
            let got = check(grid, group, most);
            assert_matches!(got, Err(Error::Capability(_)), "{grid:?}, {group:?}");
        }
    }
}
