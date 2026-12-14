//! Keeping a GPU from slowing down while it has little to do.

use std::{
    ptr::NonNull,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    thread::{self, JoinHandle},
};

use objc2::{
    rc::{Retained, autoreleasepool},
    runtime::ProtocolObject,
};
use objc2_metal::{
    MTLBuffer, MTLCommandBuffer, MTLCommandEncoder as _, MTLCommandQueue,
    MTLComputeCommandEncoder as _, MTLDevice as _, MTLResourceOptions, MTLSize,
};
use rheon_core::{Error, Result, host::Outcome};

use crate::{
    Backend,
    kernels::{Family, Kernel, Pipeline},
    queue::{outcome, ran},
};

/// Threads of the one threadgroup.
const THREADS: usize = 32;

/// How long a launch is meant to take.
const LONG: f64 = 500e-6;

/// The shortest and the longest that it is tried with.
const ROUNDS: [f64; 2] = [1e3, 4e8];

/// Keeps the GPU at work, with one threadgroup, until it's dropped. A GPU that stops often, as when a model's layers wait for the host,
/// lowers its clock, and what it's given then takes longer. This costs power, and the share of the GPU that one threadgroup has. If a
/// launch fails, it ends: [`finish`](Self::finish) says why.
#[derive(Debug)]
pub struct Awake {
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<Outcome>>,
}

/// What is said when Metal gives no queue, buffer or encoder, or the thread panicked.
fn failed() -> Error {
    Error::Backend("can't keep the GPU awake".into())
}

impl Backend {
    /// Keeps the GPU [awake](Awake).
    pub fn keep_awake(&self) -> Result<Awake> {
        let kernel = Kernel::new(Family::Awake, "spin", &["uint".into()]);
        let pipeline = self.kernels.get(kernel)?;
        let queue = self.device.newCommandQueue().ok_or_else(failed)?;
        let options = MTLResourceOptions::StorageModePrivate;
        let out = (self.device)
            .newBufferWithLength_options(THREADS * size_of::<u32>(), options)
            .ok_or_else(failed)?;
        let stop = Arc::new(AtomicBool::new(false));
        let stopped = Arc::clone(&stop);
        let mut spinning = Spinning {
            queue,
            pipeline,
            out,
            rounds: 2e4,
            last: None,
        };
        let thread = thread::Builder::new().name("rheon-awake".into());
        let thread = thread.spawn(move || {
            let mut went = Ok(());
            while went.is_ok() && !stopped.load(Ordering::Relaxed) {
                went = spinning.next();
            }
            went.and(spinning.end())
        })?;
        Ok(Awake {
            stop,
            thread: Some(thread),
        })
    }
}

impl Awake {
    /// Ends it, as dropping it does, and says why a launch failed, if one did.
    pub fn finish(mut self) -> Outcome {
        self.end()
    }

    /// Stops the thread and waits for it. Once it has, there is nothing more to say.
    fn end(&mut self) -> Outcome {
        self.stop.store(true, Ordering::Relaxed);
        self.thread.take().map_or(Ok(()), |thread| {
            thread.join().unwrap_or_else(|_| Err(Arc::new(failed())))
        })
    }
}

impl Drop for Awake {
    fn drop(&mut self) {
        // Nobody would hear of it.
        let _ = self.end();
    }
}

/// Launches, of which there are always two under way.
struct Spinning {
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    pipeline: Pipeline,
    out: Retained<ProtocolObject<dyn MTLBuffer>>,
    /// How far each thread counts, so that a launch takes as long as it's meant to.
    rounds: f64,
    last: Option<Launch>,
}

/// A launch, and how far its threads count.
type Launch = (Retained<ProtocolObject<dyn MTLCommandBuffer>>, f64);

// SAFETY: Metal's queues, pipelines, buffers and command buffers belong to no thread, and one thread at a time uses these.
unsafe impl Send for Spinning {}

impl Spinning {
    /// Submits a launch, and waits for the one before.
    fn next(&mut self) -> Outcome {
        autoreleasepool(|_| {
            let launch = self.submit().ok_or_else(failed)?;
            let Some((before, rounds)) = self.last.replace(launch) else {
                return Ok(());
            };
            before.waitUntilCompleted();
            if let Some([start, end]) = ran(&before).filter(|[start, end]| end > start) {
                let [least, most] = ROUNDS;
                self.rounds = (rounds * LONG / (end - start)).clamp(least, most);
            }
            outcome(&before)
        })
    }

    fn submit(&self) -> Option<Launch> {
        let commands = self.queue.commandBuffer()?;
        let encoder = commands.computeCommandEncoder()?;
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "it's between two numbers that fit"
        )]
        let rounds = self.rounds as u32;
        encoder.setComputePipelineState(&self.pipeline);
        let size = |width| MTLSize {
            width,
            height: 1,
            depth: 1,
        };
        // SAFETY: the kernel writes a word per thread, which the buffer holds, and reads one constant, which Metal copies.
        unsafe {
            encoder.setBuffer_offset_atIndex(Some(&self.out), 0, 0);
            let start = NonNull::from(&rounds).cast();
            encoder.setBytes_length_atIndex(start, size_of::<u32>(), 1);
        }
        encoder.dispatchThreadgroups_threadsPerThreadgroup(size(1), size(THREADS));
        encoder.endEncoding();
        commands.commit();
        Some((commands, self.rounds))
    }

    /// Waits for the launch under way.
    fn end(&mut self) -> Outcome {
        self.last.take().map_or(Ok(()), |(last, _)| {
            last.waitUntilCompleted();
            outcome(&last)
        })
    }
}

#[cfg(test)]
mod tests {
    use std::{thread, time::Duration};

    use rheon_core::{Backend as _, Completion as _, DType, Queue as _, TensorDesc, TensorView};
    use rheon_layers::base::Add as _;

    use super::Backend;

    /// Other work goes on, with the same answers, and it can be started and stopped again and again.
    #[test]
    fn a_gpu_that_is_kept_awake_computes_the_same() {
        let backend = Backend::new().unwrap();
        let bytes: Vec<u8> = (0..4096_u16)
            .flat_map(|v| f32::from(v).to_le_bytes())
            .collect();
        let desc = TensorDesc::new(DType::F32, [4096]);
        let x = backend
            .upload(&TensorView::new(desc.clone(), &bytes).unwrap())
            .unwrap();
        let sum = || {
            let queue = backend.new_queue().unwrap();
            let mut out = backend.alloc(&desc).unwrap();
            for _ in 0..20 {
                let mut batch = queue.batch();
                backend
                    .add(&mut batch, DType::F32, &x, &x, &mut out)
                    .unwrap();
                queue.commit(batch).wait_host().unwrap();
            }
            out.to_bytes()
        };
        let want = sum();
        for _ in 0..3 {
            let awake = backend.keep_awake().unwrap();
            assert_eq!(sum(), want);
            thread::sleep(Duration::from_millis(5));
            awake.finish().unwrap();
        }
        let two = [backend.keep_awake(), backend.keep_awake()];
        assert_eq!(sum(), want);
        drop(two);
        drop(backend.keep_awake().unwrap());
    }
}
