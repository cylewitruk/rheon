//! A rank that serves experts asks of its backend only what runs them: `ExpertsOnly`, the CPU backend narrowed to the ops of routed
//! experts, has no attention, feed, residual or table, and chooses no tokens, yet serves the made-up model's experts to a rank that
//! routes on the CPU, giving the tokens and log probabilities of the CPU alone. What its device keeps ends with the rank, and a hold that
//! fails fails it.

#![cfg(unix)]

use std::{
    assert_matches,
    collections::BTreeMap,
    fs, mem,
    net::TcpListener,
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    thread,
    time::Duration,
};

use jaccl_rs::fake::Fabric;
use rheon::{
    Activations, Backend, BatchId, DType, Dense, DenseLayout, Engine, Error, ExpertKey, Lease,
    QueueId, ReadBack, RecordArithmetic, Records, Result, Routing, Slot, TensorDesc, TensorView,
    backend::{Batch, Completion as _, Queue},
    builder::{
        BuildError, BuildResult, ExpertPool, Hold, LinkedExperts, LocalExperts, Opens, Purpose,
        Ready, Served, ServedExperts, Service, ServingLink, Worker,
        parts::{ExpertError, trusting},
        placement::{CannotRun, HelperShare},
        provider::{OwnDevice, ProviderError},
        store::Disks,
        worker::ServiceDevice,
    },
    cluster::{
        Driver, Host,
        join::{Join, Listen},
    },
    cpu::{self, Cpu},
    experts_ssd::contiguous::{self, Writing},
    experts_store::Ways,
    family::Tensors,
    layers::{
        base::{Reads, Usage},
        ffn::SwigluParams,
        moe::{ExpertRows, MoeBlock, MoeCombine, MoeExperts, PickRows, Sum, Swiglu},
    },
    parallel_expert,
    safetensors::{Checkpoint, write},
    testing::{
        self, Config, Given, MadeUpRouted, Telling, cores, device_keeping, device_of, picks,
        serves_experts, slots, weights, worker,
    },
    transport::inproc,
};
use rheon_testing::{cause, values};
use rheon_transport_jaccl::{JacclRouted, Over, Rdma, builder::OnFabric};

/// The prompt every run reads.
const PROMPT: [u32; 10] = [1, 70, 33, 202, 8, 104, 6, 1, 33, 250];
/// Tokens decoded after it, at most.
const NEW: usize = 12;

// ---- a backend with only the experts' ops ----

/// Failure injected at the end of a hold.
#[derive(Clone, Copy, Debug, thiserror::Error)]
#[error("a launch failed")]
struct LaunchFailed;

/// The CPU backend, narrowed to what a rank that serves experts runs; it reads no matrix of the type given, if one is.
#[derive(Clone, Copy, Debug, Default)]
pub struct ExpertsOnly(cpu::Backend, Option<DType>);

/// What [`ExpertsOnly`] says of a matrix that it doesn't read.
#[derive(Clone, Copy, Debug, thiserror::Error)]
#[error("no kernel for {0:?}")]
struct NoKernel(DType);

/// What the device of an `ExpertsOnly` keeps: a hold that fails with its reason when finished, if it has one.
pub struct Kept(Option<LaunchFailed>);

impl Hold for Kept {
    fn finish(self) -> Result<()> {
        self.0.map_or(Ok(()), |why| Err(Error::backend(why)))
    }
}

/// Its queue: the CPU's.
pub struct OnlyQueue(Arc<cpu::Queue>);

/// Its batch: the CPU's, and where a spare one comes from, for `atomically`.
pub struct OnlyBatch {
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

    fn hand_over(
        &mut self,
        work: impl FnOnce(Result<()>, cpu::Signal) + Send + 'static,
    ) -> cpu::Completion {
        self.inner.hand_over(work)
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

impl ReadBack for ExpertsOnly {
    fn read_back(&self, buffer: &cpu::Buffer) -> Result<Vec<u8>> {
        self.0.read_back(buffer)
    }
}

impl Reads<DenseLayout> for ExpertsOnly {
    fn reads(&self, usage: Usage, layout: &DenseLayout) -> Result<()> {
        if self.1 == Some(layout.dtype()) {
            return Err(Error::backend(NoKernel(layout.dtype())));
        }
        Reads::<DenseLayout>::reads(&self.0, usage, layout)
    }

    fn key(&self) -> u32 {
        // One for each type that it doesn't read.
        let refused = self.1.map_or(0, |dtype| 1 + dtype as u32);
        Reads::<DenseLayout>::key(&self.0) + (refused << 16)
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
    /// One that reads no matrix of `dtype`.
    pub fn refusing(dtype: DType) -> Self {
        Self(cpu::Backend::new(), Some(dtype))
    }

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

/// Slots for every expert.
const EVERY: u32 = 12;

/// The picks of the made-up model in `dir` alone on the CPU.
fn alone(dir: &Path) -> Vec<u8> {
    let tensors = Checkpoint::read(dir).unwrap();
    let mut ready = Engine::for_model::<MadeUpRouted>()
        .with_tensors(Tensors::new(dir, &tensors).stored_as::<Dense>())
        .on(&cores())
        .with_experts(|experts| experts.cached_in(slots(EVERY)))
        .build()
        .unwrap();
    let got = picks(ready.engine(), &PROMPT, NEW);
    ready.finish(Ok(())).unwrap();
    got
}

/// The picks of the made-up model in `dir` on a rank that routes on the CPU, and of how the one that serves half of the experts on
/// `backend`, whose device keeps `kept`, went.
fn served_on(
    dir: &Path,
    backend: ExpertsOnly,
    kept: Kept,
) -> (BuildResult<Vec<u8>>, BuildResult<Served>) {
    let (asks, answers) = inproc::link();
    let tensors = Checkpoint::read(dir).unwrap();
    thread::scope(|scope| {
        let serving = scope.spawn(|| {
            worker(
                &device_keeping(backend, kept),
                ServedExperts::of_model::<MadeUpRouted>(
                    Tensors::new(dir, &tensors).stored_as::<Dense>(),
                )
                .cached_in(slots(EVERY)),
            )
            .run_over(answers)
        });
        let routing = Engine::for_model::<MadeUpRouted>()
            .with_tensors(Tensors::new(dir, &tensors).stored_as::<Dense>())
            .on(&cores())
            .with_experts(|experts| {
                experts.provided_by(LinkedExperts::over(asks).placed_by(HelperShare::of(0.5)))
            })
            .with_experts(|experts| experts.cached_in(slots(EVERY)))
            .build()
            .and_then(|mut ready| {
                let got = picks(ready.engine(), &PROMPT, NEW);
                ready.finish(Ok(got)).map_err(Into::into)
            });
        (routing, serving.join().unwrap())
    })
}

#[test]
fn a_rank_serves_experts_on_a_backend_of_their_ops_alone() {
    serves_experts::<ExpertsOnly, MadeUpRouted, Dense>();
    let made = MadeUpRouted::folder();
    let dir = &made.0;
    let want = alone(dir);

    let (got, served) = served_on(dir, ExpertsOnly::default(), Kept(None));

    assert_eq!(got.unwrap(), want);
    let served = served.unwrap();
    assert!(served.answered > 0, "{served:?}");
}

/// What its backend has no kernel for, a rank that is asked for all that it offers says it can't run, each expert with why.
#[test]
fn a_rank_says_which_experts_its_backend_cannot_run() {
    let made = MadeUpRouted::folder();
    let tensors = Checkpoint::read(&made.0).unwrap();
    let tensors = Tensors::new(&made.0, &tensors).stored_as::<Dense>();
    let backend = ExpertsOnly::refusing(DType::F32);
    let (asks, answers) = inproc::link();
    let offer = thread::scope(|scope| {
        let experts = ServedExperts::of_model::<MadeUpRouted>(tensors)
            .cached_in(slots(EVERY))
            .without_model_agreement();
        let serving = scope.spawn(|| {
            let device = device_of(backend);
            worker(&device, experts).run_over(answers)
        });
        parallel_expert::agree(&asks, &trusting()).unwrap();
        let has = parallel_expert::offered(&asks).unwrap();
        // It is told nothing more, and ends as it would if the other had failed.
        drop(asks);
        assert!(serving.join().unwrap().is_err());
        has.offer()
    });
    assert!(!offer.holds.is_empty());
    assert_eq!(offer.refused.len(), offer.holds.len());
    for why in offer.refused.values() {
        assert!(why.contains("no kernel for F32"), "{why}");
    }
}

/// Beside the model's device, a device whose backend has the experts' ops alone runs some: their bytes are the CPU's, as its kernels are.
#[test]
fn a_device_beside_needs_only_the_experts_ops() {
    let made = MadeUpRouted::folder();
    let dir = &made.0;
    let want = alone(dir);
    let tensors = Checkpoint::read(dir).unwrap();

    for (share, fails) in [(1.0, None), (0.5, None), (0.5, Some(LaunchFailed))] {
        let desk = Host::local("desk");
        let gpu = desk.device(Cpu).named("gpu").host_memory();
        let driver = Given::new(ExpertsOnly::default(), Kept(fails));
        let only = desk.device(driver).named("only").own_memory();
        let mut ready = Engine::for_model::<MadeUpRouted>()
            .with_tensors(Tensors::new(dir, &tensors).stored_as::<Dense>())
            .on(&gpu)
            .with_experts(|experts| {
                let beside = LocalExperts::on(&only).cached_in(slots(EVERY));
                let pool = ExpertPool::over(OwnDevice).and(beside);
                (experts.cached_in(slots(EVERY)))
                    .provided_by(pool.placed_by(HelperShare::of(share)))
            })
            .build()
            .unwrap();
        assert_eq!(picks(ready.engine(), &PROMPT, NEW), want, "{share}");

        // What its backend kept ends with the engine, and says how that went.
        let ended = ready.finish(Ok(()));
        match fails {
            None => ended.unwrap(),
            Some(_) => drop(cause::<LaunchFailed>(&ended.unwrap_err()).to_string()),
        }
    }
}

/// Opens a backend of the experts' ops alone, as often as it is asked.
#[derive(Clone)]
struct Narrow;

impl Driver for Narrow {
    const NAME: &'static str = "narrow";
}

impl Opens for Narrow {
    type Backend = ExpertsOnly;
    type Hold = ();

    fn open(&self, _: Purpose) -> Result<(Arc<ExpertsOnly>, ())> {
        Ok((Arc::new(ExpertsOnly::default()), ()))
    }
}

/// Another host's cores, and a device of another backend type there, share its link, whichever is asked first: that one's backend has the link's
/// memory. Or each is reached through a port of its own, and has a link for its own backend.
#[test]
fn a_worker_serves_from_devices_of_unlike_backends() {
    let made = MadeUpRouted::folder();
    let dir = &made.0;
    let want = alone(dir);
    let tensors = Checkpoint::read(dir).unwrap();
    let tensors = Tensors::new(dir, &tensors).stored_as::<Dense>();

    let ways = [["cores", "only"], ["only", "cores"]];
    let ways = ways.map(|names| [false, true].map(|apart| (names, apart)));
    for (names, apart) in ways.concat() {
        let fabric = Arc::new(Fabric::default());
        let kinds = || Over::new(JacclRouted::new(), OnFabric(Arc::clone(&fabric)));
        let [desk, tower] = ["desk", "tower"].map(Host::local);
        for (host, other) in [(&desk, "tower"), (&tower, "desk")] {
            for cable in ["a", "b"] {
                let port = host.port(Rdma::device(format!("{}_{cable}", host.name())));
                port.leads_to(Host::remote(other).port(format!("{other}_{cable}")));
            }
        }
        let gpu = desk.device(Cpu).named("gpu").host_memory();
        let cores = tower.device(Cpu).named("cores").host_memory();
        let only = tower.device(Narrow).named("only").own_memory();

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let join = Join::to(listener.local_addr().unwrap().to_string());
        let experts =
            || ServedExperts::of_model::<MadeUpRouted>(tensors.clone()).cached_in(slots(EVERY));
        let ports = ["desk_a", "desk_b"].map(|name| desk.described_port(name).unwrap());
        let [first, second] = names.map(|name| Host::remote("tower").device(name));
        let there = if apart {
            [first.through(&ports[0]), second.through(&ports[1])]
        } else {
            [first, second]
        };
        let (got, did) = thread::scope(|scope| {
            let worker = Worker::on(&tower)
                .connecting(kinds())
                .serving(&cores, experts())
                .serving(&only, experts());
            let serving = scope.spawn(|| worker.run_once(join));

            let pool = ExpertPool::over(OwnDevice).and(&there[0]).and(&there[1]);
            let pool = pool.placed_by(HelperShare::of(1.0));
            let mut ready = Engine::for_model::<MadeUpRouted>()
                .with_tensors(tensors.clone())
                .on(&gpu)
                .with_experts(|experts| experts.cached_in(slots(EVERY)).provided_by(pool))
                .connecting(kinds())
                .joined_at(Listen::on(listener))
                .build()
                .unwrap();
            let got = picks(ready.engine(), &PROMPT, NEW);
            ready.finish(Ok(())).unwrap();
            (got, serving.join().unwrap())
        });
        assert_eq!(got, want);
        let did = did.unwrap().expect("they were asked");
        assert!(did.iter().map(|did| &did.name).eq(["cores", "only"]));
        for did in did {
            assert!(did.report["served"].as_u64() > Some(0), "{did:?}");
        }
    }
}

/// A device of a pool isn't given the experts that its backend can't run: the others run them. Where nobody can, the build is refused
/// with the expert and why; and without a pool, as the store is made.
#[test]
fn a_pools_device_is_given_only_what_its_backend_runs() {
    // Each layer's expert 1 and 4 are stored in `bf16`.
    let made = MadeUpRouted::folder();
    let dir = &made.0;
    let mut file = weights(&Config::routed());
    for (name, (desc, bytes)) in &mut file.tensors {
        if name.contains(".experts.1.") || name.contains(".experts.4.") {
            *bytes = values::bytes(DType::BF16, &values::floats(desc.dtype, bytes));
            desc.dtype = DType::BF16;
        }
    }
    let views = file.tensors.iter().map(|(name, (desc, bytes))| {
        let view = TensorView::new(desc.clone(), bytes).unwrap();
        (name.as_str(), view)
    });
    let bytes = write(views, &BTreeMap::new()).unwrap();
    fs::write(dir.join("model.safetensors"), bytes).unwrap();
    let want = alone(dir);
    let tensors = Checkpoint::read(dir).unwrap();

    let desk = Host::local("desk");
    let gpu = desk.device(Cpu).named("gpu").host_memory();
    let narrow = |name| {
        let driver = Given::new(ExpertsOnly::refusing(DType::BF16), Kept(None));
        desk.device(driver).named(name).own_memory()
    };
    let builder = || {
        Engine::for_model::<MadeUpRouted>()
            .with_tensors(Tensors::new(dir, &tensors).stored_as::<Dense>())
            .on(&gpu)
            .with_experts(|experts| experts.cached_in(slots(EVERY)))
    };

    let only = narrow("narrow");
    let mut ready = builder()
        .with_experts(|experts| {
            let beside = LocalExperts::on(&only).cached_in(slots(EVERY));
            let pool = ExpertPool::over(OwnDevice).and(beside);
            experts.provided_by(pool.placed_by(HelperShare::of(1.0)))
        })
        .build()
        .unwrap();
    assert_eq!(picks(ready.engine(), &PROMPT, NEW), want);
    let ((), report) = Ready::finish(ready, Ok(())).unwrap();
    assert!(report["exchanges"]["desk.narrow"]["answered"].as_u64() > Some(0));

    // Nobody else in the pool has them.
    let only = narrow("lone");
    let refused = builder()
        .with_experts(|experts| {
            let beside = LocalExperts::on(&only).cached_in(slots(EVERY));
            experts.provided_by(ExpertPool::over(beside))
        })
        .build()
        .map(drop)
        .unwrap_err();
    let ProviderError::CannotRun { target, source } = cause(&refused) else {
        panic!("{refused}");
    };
    let key = ExpertKey {
        layer: 0,
        expert: 1,
    };
    assert_eq!(target, "desk.lone");
    assert_matches!(
        source,
        CannotRun::Refused { key: of, target: 1, why }
            if *of == key && why.contains("no kernel for BF16")
    );

    // Without a pool, it is given what the model's device lacks, here all, by what it holds.
    let only = narrow("beside");
    let empty = dir.join("empty");
    let lacking = Writing {
        experts: Some(Vec::new()),
        ..Writing::default()
    };
    let catalog = Arc::new(testing::catalog(&Config::routed(), &Dense, &tensors).unwrap());
    contiguous::write(&catalog, dir, &Ways::default(), &empty, &lacking).unwrap();
    let refused = builder()
        .with_experts(|experts| {
            let beside = LocalExperts::on(&only).cached_in(slots(EVERY));
            (experts.cached_in(slots(EVERY).read_by(Disks::of([&empty])))).provided_by(beside)
        })
        .build()
        .map(drop)
        .unwrap_err();
    assert_matches!(&refused, BuildError::Expert(ExpertError::Matrix { .. }));
}

#[test]
fn a_hold_that_fails_fails_the_rank_that_serves_once_it_has_served() {
    let made = MadeUpRouted::folder();
    let dir = &made.0;
    let want = alone(dir);

    let kept = Kept(Some(LaunchFailed));
    let (got, served) = served_on(dir, ExpertsOnly::default(), kept);

    // The rank that routes is answered in full; the one that serves says why its hold failed.
    assert_eq!(got.unwrap(), want);
    let error = served.unwrap_err();
    let _ = cause::<LaunchFailed>(&error);
}

/// A service that leaves a thread with the backend behind, which lets go of it a little later.
struct Leaves(Arc<AtomicBool>);

impl Service<ExpertsOnly> for Leaves {
    const NAME: &'static str = "leaves";
    type Ready = Self;
    type Serving = ();
    type Did = ();

    fn prepare(self) -> BuildResult<Self> {
        Ok(self)
    }

    fn begin(ready: &Self, on: &ServiceDevice<'_, ExpertsOnly>) -> BuildResult<()> {
        let (left, backend) = (Arc::clone(&ready.0), Arc::clone(on.backend));
        thread::spawn(move || {
            thread::sleep(Duration::from_millis(200));
            left.store(true, Ordering::Release);
            drop(backend);
        });
        Ok(())
    }

    fn serve<L: ServingLink<ExpertsOnly>>(
        _: &Self,
        (): &mut (),
        _: &ServiceDevice<'_, ExpertsOnly>,
        _: &L,
    ) -> BuildResult<()> {
        Ok(())
    }

    fn finish((): ()) -> BuildResult<()> {
        Ok(())
    }
}

/// What a worker's device keeps ends only once nobody has its backend any more, and is still heard to fail.
#[test]
fn a_workers_device_outlasts_what_its_service_left_behind() {
    let left = Arc::new(AtomicBool::new(false));
    let device = device_keeping(ExpertsOnly::default(), Kept(Some(LaunchFailed)));
    let (_asks, answers) = inproc::link();
    let ran = worker(&device, Leaves(Arc::clone(&left))).run_over(answers);
    assert!(
        left.load(Ordering::Acquire),
        "it ended before the thread did"
    );
    cause::<LaunchFailed>(&ran.unwrap_err());
}

/// A worker opens its device for what its service does there.
#[test]
fn a_workers_device_is_opened_for_its_service() {
    let made = MadeUpRouted::folder();
    let tensors = Checkpoint::read(&made.0).unwrap();
    let driver = Telling::default();
    let desk = Host::local("desk");
    let device = desk.device(driver.clone()).named("cores").host_memory();

    let (asks, answers) = inproc::link();
    drop(asks);
    let tensors = Tensors::new(&made.0, &tensors).stored_as::<Dense>();
    let ran = worker(
        &device,
        ServedExperts::of_model::<MadeUpRouted>(tensors).cached_in(slots(EVERY)),
    )
    .run_over(answers);

    // Whoever would have asked went at once.
    assert!(ran.is_err());
    assert_eq!(driver.told(), [Purpose::Experts]);

    // One that says nothing of it runs no experts.
    let driver = Telling::default();
    let desk = Host::local("desk");
    let device = desk.device(driver.clone()).named("cores").host_memory();
    let (_asks, answers) = inproc::link();
    worker(&device, Idles).run_over(answers).unwrap();
    assert_eq!(driver.told(), [Purpose::Model]);
}

/// A service that does nothing.
struct Idles;

impl<B: Backend> Service<B> for Idles {
    const NAME: &'static str = "idles";
    type Ready = ();
    type Serving = ();
    type Did = ();

    fn prepare(self) -> BuildResult<()> {
        Ok(())
    }

    fn begin((): &(), _: &ServiceDevice<'_, B>) -> BuildResult<()> {
        Ok(())
    }

    fn serve<L: ServingLink<B>>(
        (): &(),
        (): &mut (),
        _: &ServiceDevice<'_, B>,
        _: &L,
    ) -> BuildResult<()> {
        Ok(())
    }

    fn finish((): ()) -> BuildResult<()> {
        Ok(())
    }
}
