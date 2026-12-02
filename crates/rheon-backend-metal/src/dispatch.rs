//! Recorded kernel launches.

use std::{ptr::NonNull, sync::Arc};

use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLComputeCommandEncoder, MTLSize};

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

/// A kernel and what it runs on.
#[derive(Debug)]
pub struct Dispatch {
    pipeline: Pipeline,
    buffers: Vec<(View, Use)>,
    constants: Vec<i32>,
    grid: Grid,
    group: [usize; 3],
}

impl Dispatch {
    /// A launch of `grid` in threadgroups of `group`. Kernels take their buffers first, in order, then their constants.
    ///
    /// # Safety
    ///
    /// The kernel must only write the buffers given as [`Use::Write`], and stay within every buffer's allocation.
    pub unsafe fn new<const B: usize, const C: usize>(
        pipeline: Pipeline,
        buffers: [(View, Use); B],
        constants: [i32; C],
        grid: Grid,
        group: [usize; 3],
    ) -> Self {
        Self {
            pipeline,
            buffers: buffers.into(),
            constants: constants.into(),
            grid,
            group,
        }
    }

    /// The allocations that the launch uses.
    pub fn uses(&self) -> Vec<(&Arc<Allocation>, Use)> {
        self.buffers
            .iter()
            .map(|(view, mode)| (view.allocation(), *mode))
            .collect()
    }

    /// Encodes the launch.
    pub fn encode(&self, encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>) {
        encoder.setComputePipelineState(&self.pipeline);
        for (index, (view, _)) in self.buffers.iter().enumerate() {
            // SAFETY: the view's offset is within its buffer, the part's grants keep other users out until the GPU has
            // finished, and the kernel stays within the buffer as `new` requires.
            unsafe {
                encoder.setBuffer_offset_atIndex(
                    Some(view.allocation().metal()),
                    view.offset(),
                    index,
                );
            }
        }
        for (index, constant) in self.constants.iter().enumerate() {
            let index = self.buffers.len() + index;
            // SAFETY: the bytes are the constant's, and Metal copies them.
            unsafe {
                encoder.setBytes_length_atIndex(
                    NonNull::from(constant).cast(),
                    size_of::<i32>(),
                    index,
                );
            }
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
