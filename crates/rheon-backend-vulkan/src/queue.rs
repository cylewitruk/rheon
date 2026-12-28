//! Record a whole part on one worker. Only the device queue is shared between workers.

use std::{
    cell::Cell,
    mem,
    sync::{Arc, Mutex, PoisonError},
};

use ash::vk;
use rheon_core::{Error, Result};
use rheon_queue::{
    access::Use,
    device::{self, Health},
};

use crate::{
    Queue,
    device::{Device, VulkanError, failed},
    dispatch::Command,
    i915::Hint,
    memory::Allocation,
    moe::Call,
};

/// A worker's pending submission. No partial recording survives a failed part.
struct Stream {
    device: Arc<Device>,
    pending: Mutex<Pending>,
    spare: Arc<Mutex<Option<Ticket>>>,
}

#[derive(Debug, Default)]
enum Pending {
    #[default]
    Empty,
    Recording(Ticket),
    Discard,
}

/// Only parts made entirely of short calls using the same exported table get a hint.
#[derive(Debug, Default)]
enum Short {
    #[default]
    Empty,
    Ready(Arc<Hint>),
    Skip,
}

impl Short {
    /// One ineligible call rules out the entire part.
    fn select_hint(&mut self, call: &Call) {
        let Some(hint) = &call.hint else {
            *self = Self::Skip;
            return;
        };
        // The prep dispatch covers one input row per workgroup on its Y axis.
        if call.tiles.is_empty() || call.tiles.iter().any(|tile| tile.groups[0][1] > 2) {
            *self = Self::Skip;
        } else {
            match self {
                Self::Empty => *self = Self::Ready(Arc::clone(hint)),
                Self::Ready(first) if !Arc::ptr_eq(first, hint) => *self = Self::Skip,
                _ => {}
            }
        }
    }
}

/// One exclusive command pool, its primary command buffer and a fence.
#[derive(Debug)]
struct Ticket {
    short: Short,
    device: Arc<Device>,
    pool: vk::CommandPool,
    commands: vk::CommandBuffer,
    fence: vk::Fence,
    live: Cell<bool>,
}

impl Ticket {
    /// Allocate an exclusive pool in the compute queue's family.
    fn new(device: &Arc<Device>) -> Result<Self> {
        let pool = vk::CommandPoolCreateInfo::default()
            .queue_family_index(device.family)
            .flags(vk::CommandPoolCreateFlags::TRANSIENT);
        let raw = &device.raw;
        // SAFETY: this family was selected when opening the device.
        let pool = unsafe { raw.create_command_pool(&pool, None) }.map_err(failed)?;
        let mut ticket = Self {
            short: Short::Empty,
            device: Arc::clone(device),
            pool,
            commands: vk::CommandBuffer::null(),
            fence: vk::Fence::null(),
            live: Cell::new(false),
        };
        let alloc = vk::CommandBufferAllocateInfo::default()
            .command_pool(pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        // SAFETY: a new, unsignalled fence and an unused primary command buffer. The pool frees its commands.
        unsafe {
            ticket.fence = raw
                .create_fence(&vk::FenceCreateInfo::default(), None)
                .map_err(failed)?;
            ticket.commands = raw.allocate_command_buffers(&alloc).map_err(failed)?[0];
        }
        Ok(ticket)
    }

    /// Make earlier compute writes visible to the next dispatch or to host reads.
    fn barrier(&self, stage: vk::PipelineStageFlags, access: vk::AccessFlags) {
        let barrier = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(access);
        // SAFETY: the command buffer is recording outside a render pass, with compatible stages and accesses.
        unsafe {
            self.device.raw.cmd_pipeline_barrier(
                self.commands,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                stage,
                vk::DependencyFlags::empty(),
                &[barrier],
                &[],
                &[],
            );
        }
    }

    /// Each stage sees all earlier writes, including earlier tiles and other submissions.
    fn encode(&mut self, call: &Call) {
        self.short.select_hint(call);
        let device = &self.device;
        let compute = vk::PipelineBindPoint::COMPUTE;
        for tile in &call.tiles {
            // SAFETY: the four stages share a layout. The call owns every address and validated all dispatches.
            unsafe {
                device.raw.cmd_push_constants(
                    self.commands,
                    device.layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    &tile.constants,
                );
            }
            let pipelines = &device.pipelines[usize::from(tile.grouped)];
            for (stage, (&pipeline, [x, y, z])) in pipelines.iter().zip(tile.groups).enumerate() {
                if stage == 3 && !call.down {
                    break;
                }
                if stage == 2
                    && let Some([gate, up]) = call.saved
                {
                    // Activation and down do not read inputRows or pre.
                    let mut constants = tile.constants;
                    constants[8..16].copy_from_slice(&gate.to_le_bytes());
                    constants[24..32].copy_from_slice(&up.to_le_bytes());
                    constants[64] |= if call.down { 2 } else { 6 };
                    // SAFETY: the call grants both saved output allocations through completion.
                    unsafe {
                        device.raw.cmd_push_constants(
                            self.commands,
                            device.layout,
                            vk::ShaderStageFlags::COMPUTE,
                            0,
                            &constants,
                        );
                    }
                }
                self.barrier(
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
                );
                // SAFETY: the pipeline belongs to this device. All buffers remain granted until completion.
                unsafe {
                    device
                        .raw
                        .cmd_bind_pipeline(self.commands, compute, pipeline);
                    device.raw.cmd_dispatch(self.commands, x, y, z);
                }
            }
        }
    }
}

impl Drop for Ticket {
    fn drop(&mut self) {
        if self.live.get() {
            // Unknown completion. Keep the driver, device, pool and fence alive together.
            mem::forget(Arc::clone(&self.device));
            return;
        }
        // SAFETY: this submission never reached the queue, or has finished.
        unsafe {
            self.device.raw.destroy_fence(self.fence, None);
            self.device.raw.destroy_command_pool(self.pool, None);
        }
    }
}

/// A submitted ticket. Only confirmed completion may populate the worker's spare.
struct Event {
    ticket: Option<Ticket>,
    spare: Arc<Mutex<Option<Ticket>>>,
}

impl device::Event for Event {
    fn health(&self) -> &Health {
        &self.ticket.as_ref().expect("held until drop").device.health
    }

    fn synchronize(&self) -> Result<()> {
        let ticket = self.ticket.as_ref().expect("held until drop");
        ticket.wait(|fence| {
            // SAFETY: this submission owns its fence. Reset requires the completed ticket.
            unsafe { ticket.device.raw.wait_for_fences(&[fence], true, u64::MAX) }.map_err(failed)
        })
    }
}

impl Drop for Event {
    fn drop(&mut self) {
        if let Some(ticket) = self.ticket.take()
            && !ticket.live.get()
        {
            let old = self
                .spare
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .replace(ticket);
            drop(old);
        }
    }
}

impl Ticket {
    /// A failed wait leaves the resources quarantined even when the event drops.
    fn wait(&self, wait: impl FnOnce(vk::Fence) -> Result<()>) -> Result<()> {
        wait(self.fence)?;
        self.live.set(false);
        Ok(())
    }
}

impl Stream {
    /// Reuse a completed pool without waiting for any outstanding submission.
    fn begin(&self) -> Result<Ticket> {
        let reusable = self
            .spare
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        let raw = &self.device.raw;
        let ticket = if let Some(ticket) = reusable {
            // SAFETY: the previous fence signalled and no other thread can address this pool.
            unsafe {
                raw.reset_fences(&[ticket.fence]).map_err(failed)?;
                raw.reset_command_pool(ticket.pool, vk::CommandPoolResetFlags::empty())
                    .map_err(failed)?;
            }
            ticket
        } else {
            Ticket::new(&self.device)?
        };
        let start = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: a fresh or reset primary buffer with an unsignalled fence.
        unsafe { raw.begin_command_buffer(ticket.commands, &start) }.map_err(failed)?;
        Ok(ticket)
    }

    /// Mark the entire part for discard until this command has been encoded successfully.
    fn append(&self, encode: impl FnOnce(&mut Ticket) -> Result<()>) -> Result<()> {
        let mut pending = self.pending.lock().unwrap_or_else(PoisonError::into_inner);
        let mut ticket = match mem::replace(&mut *pending, Pending::Discard) {
            Pending::Empty => self.begin()?,
            Pending::Recording(ticket) => ticket,
            Pending::Discard => {
                return Err(Error::contract(VulkanError::Discarded));
            }
        };
        encode(&mut ticket)?;
        *pending = Pending::Recording(ticket);
        Ok(())
    }

    /// Retain the handles across a failed or unwinding submit. Only success transfers them to the event.
    fn submit(&self, send: impl FnOnce(&Ticket) -> Result<()>) -> Result<Ticket> {
        let mut pending = self.pending.lock().unwrap_or_else(PoisonError::into_inner);
        let Pending::Recording(ticket) = &*pending else {
            return Err(Error::backend(VulkanError::Incomplete));
        };
        ticket.barrier(vk::PipelineStageFlags::HOST, vk::AccessFlags::HOST_READ);
        // SAFETY: the recording was started once and all dispatches were encoded.
        unsafe { self.device.raw.end_command_buffer(ticket.commands) }.map_err(failed)?;
        ticket.live.set(true);
        send(ticket)?;
        // The queue lock is free. Keep the ticket visible to the fallback drain until the hint returns.
        if let Short::Ready(hint) = &ticket.short {
            hint.boost();
        }
        let Pending::Recording(ticket) = mem::take(&mut *pending) else {
            unreachable!()
        };
        Ok(ticket)
    }
}

impl device::Stream for Stream {
    type Event = Event;

    fn health(&self) -> &Health {
        &self.device.health
    }

    fn synchronize(&self) -> Result<()> {
        let mut pending = self.pending.lock().unwrap_or_else(PoisonError::into_inner);
        if let Pending::Recording(ticket) = mem::take(&mut *pending)
            && ticket.live.get()
        {
            let queue = self
                .device
                .queue
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            // SAFETY: queue access is serialized across every worker using this device.
            unsafe { self.device.raw.queue_wait_idle(*queue) }.map_err(failed)?;
            ticket.live.set(false);
        }
        Ok(())
    }

    fn record(&self) -> Result<Event> {
        let mut ticket = self.submit(|ticket| {
            let commands = [ticket.commands];
            let submit = vk::SubmitInfo::default().command_buffers(&commands);
            let queue = self
                .device
                .queue
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            // SAFETY: an executable primary command buffer, on its own family, under exclusive queue access.
            unsafe {
                self.device
                    .raw
                    .queue_submit(*queue, &[submit], ticket.fence)
            }
            .map_err(failed)
        })?;
        // Neither the event nor the spare ticket needs a DRM handle.
        ticket.short = Short::default();
        Ok(Event {
            ticket: Some(ticket),
            spare: Arc::clone(&self.spare),
        })
    }
}

impl device::Command<Stream> for Command {
    type Memory = Allocation;

    fn uses(&self) -> impl Iterator<Item = (u64, &Arc<Allocation>, Use)> {
        self.memory()
            .iter()
            .map(|(slot, mode)| (slot.id, slot, *mode))
    }

    fn is_for(&self, stream: &Stream) -> bool {
        self.memory()
            .iter()
            .all(|(slot, _)| Arc::ptr_eq(slot.device(), &stream.device))
    }

    fn encode(&self, stream: &Stream) -> Result<()> {
        stream.append(|ticket| {
            match self {
                Self::Experts(call) => ticket.encode(call),
                Self::Forward(op) => {
                    ticket.short = Short::Skip;
                    ticket.barrier(
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
                    );
                    let device = &ticket.device;
                    let pipeline = device.forward(op.kernel).expect("compiled when recorded");
                    // SAFETY: dispatch construction checks the enabled pipeline, layout, operands and grid.
                    unsafe {
                        device.raw.cmd_bind_pipeline(
                            ticket.commands,
                            vk::PipelineBindPoint::COMPUTE,
                            pipeline,
                        );
                        device.raw.cmd_push_constants(
                            ticket.commands,
                            device.layout,
                            vk::ShaderStageFlags::COMPUTE,
                            0,
                            &op.push,
                        );
                        device.raw.cmd_dispatch(ticket.commands, op.groups, 1, 1);
                    }
                }
            }
            Ok(())
        })
    }
}

/// Open an in-order worker over the device's compute queue.
pub fn spawn(device: &Arc<Device>) -> Result<Queue> {
    device.health.check()?;
    let stream = Arc::new(Stream {
        device: Arc::clone(device),
        pending: Mutex::default(),
        spare: Arc::default(),
    });
    Queue::spawn(stream, ["rheon-vulkan-queue", "rheon-vulkan-done"])
}

#[cfg(test)]
mod tests {
    use std::{
        assert_matches,
        panic::{self, AssertUnwindSafe},
        sync::{Arc, Mutex, PoisonError},
    };

    use rheon_core::Error;
    use rheon_queue::device::{Event as _, Stream as _};

    use crate::{Backend, device::PUSH_BYTES, moe::Tile};

    use super::{Call, Device, Event, Pending, Short, Stream};

    /// Selection covers the entire part, including later windows and other preparations.
    #[test]
    #[ignore = "needs an i915 Vulkan device with DMA-BUF export"]
    fn short_part() {
        let backend = Backend::new().unwrap();
        let table = || backend.pool.export_table(&backend.silu).unwrap().unwrap();
        let mut call = Call {
            saved: None,
            down: true,
            hint: Some(table()),
            tiles: vec![Tile {
                grouped: false,
                constants: [0; PUSH_BYTES as usize],
                groups: [[1, 2, 1]; 4],
            }],
            memory: Vec::new(),
        };
        let mut part = Short::Empty;
        part.select_hint(&call);
        part.select_hint(&call);
        assert_matches!(part, Short::Ready(_));
        call.hint = Some(table());
        part.select_hint(&call);
        assert_matches!(part, Short::Skip);

        part = Short::Empty;
        part.select_hint(&call);
        call.tiles[0].groups[0][1] = 3;
        part.select_hint(&call);
        call.tiles[0].groups[0][1] = 1;
        part.select_hint(&call);
        assert_matches!(part, Short::Skip);

        part = Short::Empty;
        part.select_hint(&call);
        call.tiles.clear();
        part.select_hint(&call);
        assert_matches!(part, Short::Skip);

        part = Short::Empty;
        call.hint = None;
        part.select_hint(&call);
        assert_matches!(part, Short::Skip);
    }

    /// A broken recording is never submitted, even if the worker calls record after an error.
    #[test]
    #[ignore = "needs a Vulkan device"]
    fn failed_parts_are_discarded() {
        let stream = Stream {
            device: Device::new(0).unwrap(),
            pending: Mutex::default(),
            spare: Arc::default(),
        };
        let check_next = || {
            stream.synchronize().unwrap();
            stream.append(|_| Ok(())).unwrap();
            stream.record().unwrap().synchronize().unwrap();
        };
        stream.append(|_| Ok(())).unwrap();
        assert!(stream.append(|_| Err(Error::Abandoned)).is_err());
        assert!(stream.record().is_err());
        check_next();

        stream.append(|_| Ok(())).unwrap();
        let panic = panic::catch_unwind(AssertUnwindSafe(|| stream.append(|_| panic!("encoding"))));
        assert!(panic.is_err());
        assert!(stream.record().is_err());
        check_next();

        stream.append(|_| Ok(())).unwrap();
        assert!(stream.submit(|_| Err(Error::Abandoned)).is_err());
        assert_matches!(&*stream.pending.lock().unwrap_or_else(PoisonError::into_inner),
            Pending::Recording(ticket) if ticket.live.get());
        check_next();

        stream.append(|_| Ok(())).unwrap();
        assert!(
            panic::catch_unwind(AssertUnwindSafe(|| stream.submit(|_| panic!("submit")))).is_err()
        );
        check_next();
    }

    /// Simulate a failed fence wait on an otherwise empty part. Its handles must keep the device alive.
    #[test]
    #[ignore = "needs a Vulkan device"]
    fn unknown_completion_keeps_the_device() {
        let stream = Stream {
            device: Device::new(0).unwrap(),
            pending: Mutex::default(),
            spare: Arc::default(),
        };
        let weak = Arc::downgrade(&stream.device);
        stream.append(|_| Ok(())).unwrap();
        let event = Event {
            ticket: Some(stream.submit(|_| Ok(())).unwrap()),
            spare: Arc::clone(&stream.spare),
        };
        let ticket = event.ticket.as_ref().unwrap();
        assert!(ticket.wait(|_| Err(Error::Abandoned)).is_err());
        drop(event);
        assert!(stream.spare.lock().unwrap().is_none());
        drop(stream);
        assert!(weak.upgrade().is_some());
    }
}
