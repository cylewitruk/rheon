//! Work that a batch of one device has done on another, and what crosses for it.

use std::{
    marker::PhantomData,
    mem,
    panic::{self, AssertUnwindSafe},
    sync::{
        Arc, Mutex, PoisonError,
        atomic::{AtomicUsize, Ordering},
        mpsc::{self, Receiver, Sender},
    },
    thread::{self, JoinHandle},
};

use rheon_core::{
    Backend, Batch as _, BatchId, BufferWriter as _, CacheRows, Completion as _, DType,
    DeviceBuffer, Error, Queue as _, ReadBack, Result, Signal as _, TensorDesc, host::unique_id,
    unwind,
};
use rheon_devices::Works;
use rheon_layers::base::CopyRows;

/// Write access to a buffer of `B`.
type WriterOf<B> = <<B as Backend>::Buffer as DeviceBuffer>::Writer;

/// Something that can't cross.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum CrossingError {
    /// The device doesn't copy rows as wide.
    #[error("rows of {width} bytes, which this device doesn't copy")]
    Width {
        /// Bytes of a row.
        width: usize,
    },
    /// What is recorded there would cross by the same way, whose queue it would wait for itself in.
    #[error("a call of a crossing within another of its own")]
    Within,
    /// The rows are more than memory has.
    #[error("rows whose bytes can't be counted")]
    Size,
}

/// How bytes cross from a device of backend `F` to one of `T`. [`ThroughHost`] works for any two that the host can read.
///
/// ```compile_fail,E0277
/// use rheon_backend_cpu::Backend;
/// use rheon_elsewhere::Crossing;
///
/// struct ByPigeon;
///
/// fn crossing(cores: Backend) -> Crossing<Backend, Backend, ByPigeon> {
///     Crossing::new(cores.clone().into(), cores.into()).unwrap()
/// }
/// ```
#[diagnostic::on_unimplemented(
    message = "`{Self}` doesn't carry bytes from `{F}` to `{T}`",
    label = "this doesn't implement `Carry<{F}, {T}>`"
)]
pub trait Carry<F: Backend, T: Backend>: Default + Send + 'static {
    /// Fills what `to` writes with the bytes of `from`, a buffer of the backend beside it of the same size, once nothing writes that any
    /// more. It runs on the crossing's thread, one call after another.
    fn carry(&mut self, from: (&F, &F::Buffer), to: &WriterOf<T>) -> Result<()>;
}

/// Through memory of the host's: read from one device, then written to the other, never both at once, as either may hold a lock.
#[derive(Debug, Default)]
pub struct ThroughHost {
    bytes: Vec<u8>,
}

impl<F: ReadBack, T: Backend> Carry<F, T> for ThroughHost {
    fn carry(&mut self, (backend, from): (&F, &F::Buffer), to: &WriterOf<T>) -> Result<()> {
        self.bytes.clear();
        backend.read_with(from, |bytes| self.bytes.extend_from_slice(bytes))?;
        to.write(0, &self.bytes)
    }
}

/// Rows of a buffer that cross, each `width` bytes, one after another.
pub struct Sent<'a, B: Backend> {
    /// Bytes of a row.
    pub width: usize,
    /// The rows.
    pub rows: Vec<CacheRows<'a, B>>,
}

impl<'a, B: Backend> Sent<'a, B> {
    /// All of `buffer`.
    pub fn whole(buffer: &'a B::Buffer) -> Self {
        Self {
            width: buffer.byte_len(),
            rows: vec![CacheRows {
                buffer,
                start: 0,
                rows: 1,
            }],
        }
    }

    /// Bytes of them all.
    fn byte_len(&self) -> Result<usize> {
        let mut rows = self.rows.iter().map(|rows| rows.rows);
        let rows = rows.try_fold(0_usize, usize::checked_add);
        rows.and_then(|rows| rows.checked_mul(self.width))
            .ok_or_else(|| Error::mismatch(CrossingError::Size))
    }
}

/// The other device, as what is recorded there has it.
pub struct There<'a, C: Backend> {
    /// Its backend.
    pub backend: &'a C,
    /// A batch there. It is committed once what was sent has arrived.
    pub batch: &'a mut C::Batch,
    /// What was sent, in order.
    pub sent: &'a [C::Buffer],
    /// Room for what comes back into each buffer named for it, in order. It holds anything before, and all of it comes back.
    pub out: &'a mut [C::Buffer],
}

/// The way from a device of backend `B`, on which a model runs, to another of `C` and back, whose bytes `H` carries.
///
/// It has a queue of its own there, and a thread that carries and commits, and waits for nothing: so it is behind no other work's wait,
/// and [calls](Self::cross) run in the order in which their batches get to them, whichever was recorded first.
///
/// A call may be within one of another crossing, in one order for all of them: if calls of one crossing are ever recorded within those of
/// another, none of that other's may be within one of its own, or two may wait for each other. Loading gives a part within a part elsewhere
/// ways of its own (`LoadCx::way`), which keeps to that.
///
/// [`Devices`](rheon_devices::Devices) that are given it [end](Works::end) it before they end themselves. Dropped, its thread ends by
/// itself, after the last call that is out.
pub struct Crossing<B: Backend, C: Backend, H = ThroughHost> {
    here: Arc<B>,
    there: Arc<C>,
    queue: Arc<C::Queue>,
    jobs: Sender<Job<B, C>>,
    /// Calls that haven't ended.
    out: Arc<AtomicUsize>,
    /// Tells it from every other.
    number: u64,
    thread: JoinHandle<()>,
    carries: PhantomData<fn() -> H>,
}

/// What its thread is given.
enum Job<B: Backend, C: Backend> {
    /// The batch here has come to `call`, and what is before it ended so.
    Go(Call<B, C>, Result<()>, B::Signal),
    /// The batch there has ended so.
    Back(Call<B, C>, Result<()>, B::Signal),
}

/// One call, from when it is recorded until it ends.
struct Call<B: Backend, C: Backend> {
    /// The batch there, until it is committed.
    batch: Option<C::Batch>,
    /// What crosses to it: copies of this call's own, and where each goes.
    sent: Vec<(B::Buffer, WriterOf<C>)>,
    /// What crosses back.
    made: Vec<(C::Buffer, WriterOf<B>)>,
    /// For its next job.
    jobs: Sender<Job<B, C>>,
    out: Out,
}

/// Counts a call from when it is recorded until whoever waits for it has heard, or it was taken back.
struct Out(Arc<AtomicUsize>);

impl Out {
    fn new(count: &Arc<AtomicUsize>) -> Self {
        count.fetch_add(1, Ordering::Relaxed);
        Self(Arc::clone(count))
    }
}

impl Drop for Out {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Release);
    }
}

/// The batches that are being recorded for calls, each there, with the batch that its call is recorded in and its crossing's number.
static RECORDING: Mutex<Vec<(BatchId, BatchId, u64)>> = Mutex::new(Vec::new());

/// Has a batch there among those that are being recorded, until it is dropped.
struct Recording(BatchId);

impl Recording {
    /// Of batch `there` of crossing `number`, for a call that is recorded in `here`. Fails if that is, itself or through others, within a call
    /// of the same crossing.
    fn new(number: u64, here: BatchId, there: BatchId) -> Result<Self> {
        let mut all = RECORDING.lock().unwrap_or_else(PoisonError::into_inner);
        let mut within = Some(here);
        while let Some(batch) = within {
            let call = all.iter().find(|(own, ..)| *own == batch);
            if call.is_some_and(|&(.., crossing)| crossing == number) {
                return Err(Error::contract(CrossingError::Within));
            }
            within = call.map(|&(_, outer, _)| outer);
        }
        all.push((there, here, number));
        Ok(Self(there))
    }
}

impl Drop for Recording {
    fn drop(&mut self) {
        let mut all = RECORDING.lock().unwrap_or_else(PoisonError::into_inner);
        all.retain(|(own, ..)| *own != self.0);
    }
}

impl<B: Backend, C: Backend> Call<B, C> {
    /// Ends it as `outcome` says. What it holds goes before anybody hears.
    fn end(self, signal: B::Signal, outcome: Result<()>) {
        let out = {
            let Self { out, .. } = self;
            out
        };
        signal.complete(outcome);
        drop(out);
    }
}

impl<B, C, H> Crossing<B, C, H>
where
    B: Backend + ReadBack + CopyRows,
    C: Backend + ReadBack,
    H: Carry<B, C> + Carry<C, B>,
{
    /// From `here` to `there`, which may be one device.
    pub fn new(here: Arc<B>, there: Arc<C>) -> Result<Self> {
        let queue = Arc::new(there.new_queue()?);
        let (jobs, given) = mpsc::channel();
        let ends = Ends {
            here: Arc::clone(&here),
            there: Arc::clone(&there),
            queue: Arc::clone(&queue),
        };
        let thread = thread::Builder::new()
            .name("crossing".into())
            .spawn(move || ends.run::<H>(&given))?;
        Ok(Self {
            here,
            there,
            queue,
            jobs,
            out: Arc::default(),
            number: unique_id(),
            thread,
            carries: PhantomData,
        })
    }

    /// Records in `batch` that the rows of each of `sends` cross, that what `record` records there runs on them, and that what it made
    /// comes back: into each of `into`, and into a new buffer for each that `record` returns, which are given in that order. What
    /// `meanwhile` records goes on here beside it. What is recorded after this sees what came back. Nothing waits for it now.
    ///
    /// All of it is recorded, or nothing: if `record` or `meanwhile` fails or panics, or anything here fails, `batch` is as it was. What they
    /// changed beside the batches isn't, such as a state's step. `record` can't call this crossing again: another leads on from there.
    ///
    /// What crosses is copied first, and what comes back is copied to where it belongs after it has, so a call that ends late, behind a
    /// batch that has failed, writes nothing that anybody else has.
    ///
    /// `meanwhile` can't use what is still to come back:
    ///
    /// ```compile_fail,E0502
    /// use rheon_backend_cpu::{Backend, Batch, Buffer};
    /// use rheon_core::Result;
    /// use rheon_elsewhere::{Crossing, Sent};
    /// use rheon_layers::base::CopyRows;
    ///
    /// fn early(crossing: &Crossing<Backend, Backend>, batch: &mut Batch, x: &Buffer, [out, copy]: [&mut Buffer; 2]) {
    ///     let there = |_| Ok(Vec::new());
    ///     crossing.cross(batch, &[Sent::whole(x)], &mut [&mut *out], there, |batch| {
    ///         Backend::new().copy_rows(batch, 4, &Sent::<Backend>::whole(out).rows, copy)
    ///     });
    /// }
    /// ```
    pub fn cross<T>(
        &self,
        batch: &mut B::Batch,
        sends: &[Sent<'_, B>],
        into: &mut [&mut B::Buffer],
        record: impl FnOnce(There<'_, C>) -> Result<Vec<C::Buffer>>,
        meanwhile: impl FnOnce(&mut B::Batch) -> Result<T>,
    ) -> Result<(T, Vec<B::Buffer>)> {
        let mut panicked = None;
        let crossed = batch.atomically(|batch| {
            let cross = || self.recorded(batch, sends, into, record, meanwhile);
            panic::catch_unwind(AssertUnwindSafe(cross)).unwrap_or_else(|panic| {
                panicked = Some(panic);
                Err(Error::Abandoned)
            })
        });
        match panicked {
            None => crossed,
            // Once it is taken back.
            Some(panic) => panic::resume_unwind(panic),
        }
    }

    /// [`cross`](Self::cross), which takes back what this leaves of a call that fails.
    fn recorded<T>(
        &self,
        batch: &mut B::Batch,
        sends: &[Sent<'_, B>],
        into: &mut [&mut B::Buffer],
        record: impl FnOnce(There<'_, C>) -> Result<Vec<C::Buffer>>,
        meanwhile: impl FnOnce(&mut B::Batch) -> Result<T>,
    ) -> Result<(T, Vec<B::Buffer>)> {
        let (mut sent, mut arrives) = (Vec::new(), Vec::new());
        for rows in sends {
            let room = bytes(rows.byte_len()?);
            let mut copy = self.here.alloc_unset(&room)?;
            self.copy(batch, rows, &mut copy)?;
            let mut there = self.there.alloc_unset(&room)?;
            sent.push((copy, there.writer()));
            arrives.push(there);
        }

        let mut out = into
            .iter()
            .map(|own| self.there.alloc_unset(&bytes(own.byte_len())))
            .collect::<Result<Vec<_>>>()?;
        let mut there = self.queue.batch();
        let recording = Recording::new(self.number, batch.id(), there.id())?;
        let made = record(There {
            backend: &self.there,
            batch: &mut there,
            sent: &arrives,
            out: &mut out,
        })?;
        drop(recording);
        out.extend(made);

        // Where it lands here is this call's own.
        let (mut lands, mut made) = (Vec::new(), Vec::new());
        for out in out {
            let mut land = self.here.alloc_unset(&bytes(out.byte_len()))?;
            made.push((out, land.writer()));
            lands.push(land);
        }

        let jobs = self.jobs.clone();
        let call = Call {
            batch: Some(there),
            sent,
            made,
            jobs: jobs.clone(),
            out: Out::new(&self.out),
        };
        let done = batch.hand_over(move |before, signal| {
            // Without its thread, the signal goes, which says so.
            drop(jobs.send(Job::Go(call, before, signal)));
        });

        let value = meanwhile(batch)?;
        batch.wait(&done);

        let mut fresh = Vec::new();
        let mut into = into.iter_mut();
        for land in &lands {
            let landed = Sent::whole(land);
            if let Some(own) = into.next() {
                self.copy(batch, &landed, own)?;
            } else {
                let mut own = self.here.alloc_unset(&bytes(land.byte_len()))?;
                self.copy(batch, &landed, &mut own)?;
                fresh.push(own);
            }
        }
        Ok((value, fresh))
    }

    /// The backend that it leads to.
    pub const fn there(&self) -> &Arc<C> {
        &self.there
    }

    /// Encodes a copy of `rows` into `out`, which they fill.
    fn copy(&self, batch: &mut B::Batch, rows: &Sent<'_, B>, out: &mut B::Buffer) -> Result<()> {
        let width = rows.width;
        if !self.here.copies(width) {
            return Err(Error::capability(CrossingError::Width { width }));
        }
        self.here.copy_rows(batch, width, &rows.rows, out)
    }
}

/// `len` bytes.
fn bytes(len: usize) -> TensorDesc {
    TensorDesc::new(DType::U8, [len])
}

/// What a crossing's thread has: both backends, and the queue there.
struct Ends<B, C: Backend> {
    here: Arc<B>,
    there: Arc<C>,
    queue: Arc<C::Queue>,
}

impl<B: Backend, C: Backend> Ends<B, C> {
    /// Does each job of `jobs` until nobody can give one any more. One that panics drops its signal, which fails the call.
    fn run<H: Carry<B, C> + Carry<C, B>>(self, jobs: &Receiver<Job<B, C>>) {
        let mut carries = H::default();
        for job in jobs {
            unwind::contain(|| match job {
                Job::Go(call, before, signal) => self.go(&mut carries, call, before, signal),
                Job::Back(call, outcome, signal) => {
                    let outcome = outcome.and_then(|()| self.back(&mut carries, &call.made));
                    call.end(signal, outcome);
                }
            });
        }
    }

    /// Carries what `call` sends, and commits its batch, whose end is another job. If what came `before` failed, or this does, the batch
    /// is dropped.
    fn go(
        &self,
        carries: &mut impl Carry<B, C>,
        mut call: Call<B, C>,
        before: Result<()>,
        signal: B::Signal,
    ) {
        let sent = before.and_then(|()| {
            let mut sent = call.sent.drain(..);
            sent.try_for_each(|(from, to)| carries.carry((&self.here, &from), &to))
        });
        let batch = call.batch.take().ok_or(Error::WorkerLost);
        let batch = match sent.and(batch) {
            Ok(batch) => batch,
            Err(error) => return call.end(signal, Err(error)),
        };

        let jobs = call.jobs.clone();
        let done = self.queue.commit(batch);
        done.then(move |outcome| drop(jobs.send(Job::Back(call, outcome, signal))));
    }

    /// Carries back what a call `made`.
    fn back(
        &self,
        carries: &mut impl Carry<C, B>,
        made: &[(C::Buffer, WriterOf<B>)],
    ) -> Result<()> {
        let mut made = made.iter();
        made.try_for_each(|(from, to)| carries.carry((&self.there, from), to))
    }
}

impl<B: Backend, C: Backend, H: 'static> Works for Crossing<B, C, H> {
    fn is_idle(&self) -> bool {
        self.out.load(Ordering::Acquire) == 0
    }

    /// Waits for its thread, which lets go of both backends. No call may be out.
    fn end(self) -> Result<()> {
        let Self { jobs, thread, .. } = self;
        // It ends once nobody can give it a job.
        drop(jobs);
        thread.join().map_err(|panic| {
            mem::forget(panic);
            Error::WorkerLost
        })
    }
}
