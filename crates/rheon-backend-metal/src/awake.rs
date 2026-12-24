//! Keeping a GPU from slowing down while it has little to do.

use std::{
    ptr::NonNull,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    thread::{self, JoinHandle},
    time::Duration,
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
    memory::AllocationError,
    queue::{CommandError, outcome, ran},
};

/// Threads of the one threadgroup.
const THREADS: usize = 32;

/// The shortest and the longest that it is tried with.
const ROUNDS: [f64; 2] = [1.0, 4e8];

/// Keeps the GPU at work, with one threadgroup, until it's dropped. A GPU that stops often, as when a model's layers wait for the host,
/// lowers its clock, and what it's given then takes longer. This costs power, and the share of the GPU that one threadgroup has. If a
/// launch fails, it ends: [`finish`](Self::finish) says why. Work on other queues may wait for the launch that runs: shorter launches
/// make it wait less.
#[derive(Debug)]
pub struct Awake {
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<Outcome>>,
}

impl Backend {
    /// Keeps the GPU [awake](Awake), each launch meant to take `launch`.
    pub fn keep_awake(&self, launch: Duration) -> Result<Awake> {
        let kernel = Kernel::new(Family::Awake, "spin", &["uint".into()]);
        let pipeline = self.kernels.get(kernel)?;
        let queue = self
            .device
            .newCommandQueue()
            .ok_or_else(|| Error::backend(CommandError::Queue))?;
        let options = MTLResourceOptions::StorageModePrivate;
        let out = (self.device)
            .newBufferWithLength_options(THREADS * size_of::<u32>(), options)
            .ok_or_else(|| {
                Error::backend(AllocationError::Reserve {
                    bytes: THREADS * size_of::<u32>(),
                })
            })?;
        let stop = Arc::new(AtomicBool::new(false));
        let stopped = Arc::clone(&stop);
        let mut spinning = Spinning {
            queue,
            pipeline,
            out,
            long: launch.as_secs_f64(),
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
    /// How long a launch is meant to take, unless another length is asked for.
    pub const LAUNCH: Duration = Duration::from_micros(50);

    /// Ends it, as dropping it does, and says why a launch failed, if one did.
    pub fn finish(mut self) -> Outcome {
        self.end()
    }

    /// Stops the thread and waits for it. Once it has, there is nothing more to say.
    fn end(&mut self) -> Outcome {
        self.stop.store(true, Ordering::Relaxed);
        self.thread.take().map_or(Ok(()), |thread| {
            thread
                .join()
                .unwrap_or_else(|_| Err(Arc::new(Error::backend(CommandError::Awake))))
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
    /// Seconds a launch is meant to take.
    long: f64,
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
            let launch = self.submit()?;
            let Some((before, rounds)) = self.last.replace(launch) else {
                return Ok(());
            };
            before.waitUntilCompleted();
            if let Some([start, end]) = ran(&before).filter(|[start, end]| end > start) {
                self.rounds = adjusted(rounds, self.long, end - start);
            }
            outcome(&before)
        })
    }

    fn submit(&self) -> Result<Launch> {
        let commands = self
            .queue
            .commandBuffer()
            .ok_or_else(|| Error::backend(CommandError::Buffer))?;
        let encoder = commands
            .computeCommandEncoder()
            .ok_or_else(|| Error::backend(CommandError::Compute))?;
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
        Ok((commands, self.rounds))
    }

    /// Waits for the launch under way.
    fn end(&mut self) -> Outcome {
        self.last.take().map_or(Ok(()), |(last, _)| {
            last.waitUntilCompleted();
            outcome(&last)
        })
    }
}

/// Rounds for a launch to take `long` seconds, if `rounds` took `took`.
fn adjusted(rounds: f64, long: f64, took: f64) -> f64 {
    let [least, most] = ROUNDS;
    (rounds * long / took).clamp(least, most)
}

#[cfg(test)]
mod tests {
    use std::{thread, time::Duration};

    use rheon_core::{Backend as _, Completion as _, DType, Queue as _, TensorDesc, TensorView};
    use rheon_layers::base::Add as _;

    use super::{Awake, Backend, ROUNDS, adjusted};

    /// Twenty sums of a vector with itself, on a queue of their own, as bytes.
    fn sums(backend: &Backend) -> Vec<u8> {
        let bytes: Vec<u8> = (0..4096_u16)
            .flat_map(|v| f32::from(v).to_le_bytes())
            .collect();
        let desc = TensorDesc::new(DType::F32, [4096]);
        let x = backend
            .upload(&TensorView::new(desc.clone(), &bytes).unwrap())
            .unwrap();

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
    }

    /// Rounds scale with the length asked for, and stay between their bounds.
    #[test]
    fn rounds_are_adjusted_to_the_length_asked_for() {
        // 1,000 rounds that took 66 µs, asked for 50 µs.
        assert_eq!(adjusted(1e3, 50e-6, 66e-6).round(), 758.0);

        let [least, most] = ROUNDS;
        assert_eq!(adjusted(1e3, 0.0, 66e-6), least);
        assert_eq!(adjusted(1e8, 1.0, 1e-6), most);
    }

    /// Other work goes on, with the same answers, and it can be started and stopped again and again.
    #[test]
    fn a_gpu_that_is_kept_awake_computes_the_same() {
        let backend = Backend::new().unwrap();
        let want = sums(&backend);

        for _ in 0..3 {
            let awake = backend.keep_awake(Awake::LAUNCH).unwrap();
            assert_eq!(sums(&backend), want);
            thread::sleep(Duration::from_millis(5));
            awake.finish().unwrap();
        }

        let two = [
            backend.keep_awake(Awake::LAUNCH),
            backend.keep_awake(Awake::LAUNCH),
        ];
        assert_eq!(sums(&backend), want);
        drop(two);
        drop(backend.keep_awake(Awake::LAUNCH).unwrap());
    }

    /// Launches of 500 µs leave the answers the same too.
    #[test]
    fn a_gpu_kept_awake_by_long_launches_computes_the_same() {
        let backend = Backend::new().unwrap();
        let want = sums(&backend);

        let awake = backend.keep_awake(Duration::from_micros(500)).unwrap();
        assert_eq!(sums(&backend), want);
        thread::sleep(Duration::from_millis(5));
        awake.finish().unwrap();
    }
}
