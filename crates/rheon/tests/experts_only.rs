//! A rank that serves experts asks of its backend only what runs them: `ExpertsOnly`, the CPU backend narrowed to the ops of routed
//! experts, has no attention, feed, residual or table, and chooses no tokens, yet serves the made-up model's experts to a rank that
//! routes on the CPU, giving the tokens and log probabilities of the CPU alone.

#![cfg(unix)]

use std::{mem, path::Path, sync::Arc, thread};

use rheon::{
    Activations, Backend, BatchId, DType, Dense, DenseLayout, Engine, Lease, QueueId, ReadBack,
    RecordArithmetic, Records, Result, Routing, Slot, TensorDesc, TensorView,
    backend::{Batch, Completion as _, Queue},
    builder::{Prepare, sections::BackendSettings},
    cpu,
    family::Tensors,
    layers::{
        base::{Reads, Usage},
        ffn::SwigluParams,
        moe::{ExpertRows, MoeBlock, MoeCombine, MoeExperts, PickRows, Sum, Swiglu},
    },
    safetensors::Checkpoint,
    settings::{self, Layers, Settings},
    testing::{MadeUpRouted, ROUTED_PRESET, picks, serves_experts},
    transport::inproc,
};

/// The prompt every run reads.
const PROMPT: [u32; 10] = [1, 70, 33, 202, 8, 104, 6, 1, 33, 250];
/// Tokens decoded after it, at most.
const NEW: usize = 12;

// ---- a backend with only the experts' ops ----

/// The CPU backend, narrowed to what a rank that serves experts runs.
#[derive(Clone, Copy, Debug, Default)]
struct ExpertsOnly(cpu::Backend);

/// Its queue: the CPU's.
struct OnlyQueue(Arc<cpu::Queue>);

/// Its batch: the CPU's, and where a spare one comes from, for `atomically`.
struct OnlyBatch {
    inner: cpu::Batch,
    queue: Arc<cpu::Queue>,
}

impl Batch<ExpertsOnly> for OnlyBatch {
    fn id(&self) -> BatchId {
        self.inner.id()
    }

    fn wait(&mut self, completion: &cpu::Completion) {
        self.inner.wait(completion);
    }

    /// A lease of another backend can't be retained as the CPU's: kept instead, which holds it as long.
    fn retain(&mut self, lease: Lease<ExpertsOnly>) {
        self.inner.keep(lease);
    }

    fn keep(&mut self, value: impl Send + 'static) {
        self.inner.keep(value);
    }

    /// The CPU batch's, around the records made on this one: they are swapped in and out.
    fn atomically<T>(&mut self, record: impl FnOnce(&mut Self) -> Result<T>) -> Result<T> {
        let mut outer = mem::replace(&mut self.inner, self.queue.batch());
        let done = outer.atomically(|inner| {
            mem::swap(inner, &mut self.inner);
            let done = record(self);
            mem::swap(inner, &mut self.inner);
            done
        });
        self.inner = outer;
        done
    }
}

impl Queue<ExpertsOnly> for OnlyQueue {
    fn id(&self) -> QueueId {
        self.0.id()
    }

    fn batch(&self) -> OnlyBatch {
        OnlyBatch {
            inner: self.0.batch(),
            queue: Arc::clone(&self.0),
        }
    }

    fn commit(&self, batch: OnlyBatch) -> cpu::Completion {
        self.0.commit(batch.inner)
    }
}

impl Backend for ExpertsOnly {
    type Buffer = cpu::Buffer;
    type Queue = OnlyQueue;
    type Batch = OnlyBatch;
    type Completion = cpu::Completion;
    type Signal = cpu::Signal;

    fn alloc(&self, desc: &TensorDesc) -> Result<cpu::Buffer> {
        self.0.alloc(desc)
    }

    fn upload(&self, tensor: &TensorView<'_>) -> Result<cpu::Buffer> {
        self.0.upload(tensor)
    }

    fn new_queue(&self) -> Result<OnlyQueue> {
        Ok(OnlyQueue(Arc::new(self.0.new_queue()?)))
    }

    fn host_completion(&self) -> Result<(cpu::Signal, cpu::Completion)> {
        self.0.host_completion()
    }
}

impl Prepare for ExpertsOnly {
    type Hold = ();
    type Settings = BackendSettings;

    fn settings(settings: &mut Settings, experts: bool) -> settings::Result<BackendSettings> {
        BackendSettings::read(settings, experts)
    }

    fn prepare(self, _: &BackendSettings) -> Result<(Arc<Self>, ())> {
        Ok((Arc::new(self), ()))
    }
}

impl ReadBack for ExpertsOnly {
    fn read_back(&self, buffer: &cpu::Buffer) -> Result<Vec<u8>> {
        self.0.read_back(buffer)
    }
}

impl Reads<DenseLayout> for ExpertsOnly {
    fn reads(&self, usage: Usage, layout: &DenseLayout) -> Result<()> {
        Reads::<DenseLayout>::reads(&self.0, usage, layout)
    }

    fn key(&self) -> u32 {
        Reads::<DenseLayout>::key(&self.0)
    }
}

impl MoeCombine for ExpertsOnly {
    fn moe_combine(
        &self,
        batch: &mut OnlyBatch,
        activations: &Activations,
        route: &Routing,
        parts: &[PickRows<'_, Self>],
        sum: Sum<'_, Self>,
        out: &mut cpu::Buffer,
    ) -> Result<()> {
        let parts: Vec<_> = (parts.iter())
            .map(|part| PickRows {
                picks: part.picks,
                rows: part.rows,
            })
            .collect();
        let sum = match sum {
            Sum::Weighted => Sum::Weighted,
            Sum::Added { shared } => Sum::Added { shared },
        };
        (self.0).moe_combine(&mut batch.inner, activations, route, &parts, sum, out)
    }
}

impl MoeExperts<Swiglu, Dense> for ExpertsOnly {
    fn moe_experts(
        &self,
        batch: &mut OnlyBatch,
        params: &SwigluParams,
        records: &impl Records<DenseLayout>,
        arithmetic: &RecordArithmetic,
        x: &cpu::Buffer,
        experts: Vec<ExpertRows<Self>>,
        out: &mut cpu::Buffer,
    ) -> Result<()> {
        let experts = (experts.into_iter())
            .map(|rows| self.on_cpu(rows))
            .collect::<Result<_>>()?;
        MoeExperts::<Swiglu, Dense>::moe_experts(
            &self.0,
            &mut batch.inner,
            params,
            records,
            arithmetic,
            x,
            experts,
            out,
        )
    }
}

impl MoeBlock<Swiglu, Dense> for ExpertsOnly {}

impl ExpertsOnly {
    /// `rows`, its expert's weights copied into a slot of the CPU's own once they have loaded, as a lease is a backend's.
    fn on_cpu(self, rows: ExpertRows<Self>) -> Result<ExpertRows<cpu::Backend>> {
        let ExpertRows {
            lease,
            picks,
            weights,
        } = rows;
        lease.loaded().wait_host()?;
        let bytes = self.0.read_back(lease.buffer())?;

        let desc = TensorDesc::new(DType::U8, [bytes.len()]);
        let copy = self.0.upload(&TensorView::new(desc, &bytes)?)?;
        let mut slot = Slot::over(0, copy)?;
        Slot::assign(&mut slot, lease.key(), &self.0)?.finish(Ok(()));

        Ok(ExpertRows {
            lease: Slot::lease(&slot)?,
            picks,
            weights,
        })
    }
}

// ---- the runs ----

/// The made-up family's preset.
fn preset() -> Settings {
    Layers::new().toml(ROUTED_PRESET).settings().unwrap()
}

/// The picks of the made-up model in `dir` alone on the CPU.
fn alone(dir: &Path) -> Vec<u8> {
    let tensors = Checkpoint::read(dir).unwrap();
    let mut ready = Engine::for_model::<MadeUpRouted>()
        .with_tensors(Tensors::new(dir, &tensors).stored_as::<Dense>())
        .using_backend(cpu::Backend::new())
        .with_settings(preset())
        .build()
        .unwrap();
    let got = picks(ready.engine(), &PROMPT, NEW);
    ready.finish(Ok(())).unwrap();
    got
}

#[test]
fn a_rank_serves_experts_on_a_backend_of_their_ops_alone() {
    serves_experts::<ExpertsOnly, MadeUpRouted, Dense>();
    let made = MadeUpRouted::folder();
    let dir = &made.0;
    let want = alone(dir);

    // The rank that routes on the CPU, and the one that serves half of the experts on `ExpertsOnly`.
    let (asks, answers) = inproc::link();
    let tensors = Checkpoint::read(dir).unwrap();
    let (got, served) = thread::scope(|scope| {
        let serving = scope.spawn(|| {
            Engine::for_model::<MadeUpRouted>()
                .with_tensors(Tensors::new(dir, &tensors).stored_as::<Dense>())
                .using_backend(ExpertsOnly(cpu::Backend::new()))
                .serving_over(answers)
                .with_settings(preset())
                .serve_experts()
        });
        let routing = Engine::for_model::<MadeUpRouted>()
            .with_tensors(Tensors::new(dir, &tensors).stored_as::<Dense>())
            .using_backend(cpu::Backend::new())
            .routing_over(asks, |ranks| ranks)
            .with_settings(preset())
            .build()
            .and_then(|mut ready| {
                let got = picks(ready.engine(), &PROMPT, NEW);
                ready.finish(Ok(got))
            });
        (routing, serving.join().unwrap())
    });

    assert_eq!(got.unwrap(), want);
    let served = served.unwrap();
    assert!(served.answered > 0, "{served:?}");
}
