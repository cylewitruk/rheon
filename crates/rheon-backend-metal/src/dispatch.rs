//! Recorded kernel launches.

use std::{ptr::NonNull, sync::Arc};

use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLComputeCommandEncoder, MTLComputePipelineState as _, MTLSize};
use rheon_core::{Error, Result};

use crate::{
    access::Use,
    kernels::Pipeline,
    memory::{Allocation, View},
};

/// The size of a launch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Grid {
    /// Threadgroups.
    Groups([usize; 3]),
    /// Threads.
    Threads([usize; 3]),
}

/// Checks that a launch fits a pipeline that takes `most` threads in a group: kernels count positions in 32 bits.
fn check(grid: Grid, group: [usize; 3], most: usize) -> Result<()> {
    let (Grid::Groups(size) | Grid::Threads(size)) = grid;
    let threads = group.iter().try_fold(1_usize, |all, &n| all.checked_mul(n));
    let counted = size.iter().all(|&n| u32::try_from(n).is_ok());
    if counted && threads.is_some_and(|threads| threads <= most) {
        Ok(())
    } else {
        Err(Error::Unsupported(
            "launches larger than the GPU takes, on Metal",
        ))
    }
}

/// A launch's arguments, with their indices.
#[derive(Debug, Default)]
pub struct Arguments {
    buffers: Vec<(usize, View, Use)>,
    constants: Vec<(usize, Vec<u8>)>,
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
}

impl Dispatch {
    /// A launch of `grid` in threadgroups of `group`. Fails if the GPU doesn't take it.
    ///
    /// # Safety
    ///
    /// The arguments must be what the kernel declares. It must only write the buffers given as [`Use::Write`], and stay
    /// within every buffer's allocation.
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
        })
    }

    /// The allocations that the launch uses.
    pub fn uses(&self) -> Vec<(&Arc<Allocation>, Use)> {
        self.arguments
            .buffers
            .iter()
            .map(|(_, view, mode)| (view.allocation(), *mode))
            .collect()
    }

    /// Encodes the launch.
    pub fn encode(&self, encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>) {
        encoder.setComputePipelineState(&self.pipeline);
        for (index, view, _) in &self.arguments.buffers {
            // SAFETY: the view's offset is within its buffer, the part's grants keep other users out until the GPU has
            // finished, and the kernel stays within the buffer as `new` requires.
            unsafe {
                encoder.setBuffer_offset_atIndex(
                    Some(view.allocation().metal()),
                    view.offset(),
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
            assert_matches!(got, Err(Error::Unsupported(_)), "{grid:?}, {group:?}");
        }
    }
}
