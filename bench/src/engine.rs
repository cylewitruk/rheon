//! rheon's engine: what a step of it does with a layer's experts.

use std::{
    borrow::Cow,
    collections::BTreeMap,
    ops::Range,
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

use memmap2::Mmap;
use rheon_backend_cuda::WarpExperts;
#[cfg(target_os = "macos")]
use rheon_backend_metal::Ran;
use rheon_bench::{
    Engine, Error, Result, Times,
    protocol::{self, Device, Hello, NotRun, Prepared},
};
use rheon_core::{
    Backend, Batch as _, BatchId, CombineOrder, Completion as _, Error as ExecutionError,
    ExpertCatalog, ExpertKey, ExpertStore, Experts, Picks, Priority, Queue as _, ReadBack,
    RecordArithmetic, Records, TensorDesc, TensorView, WeightArithmetic,
};
use rheon_experts::{OnDemand, Reader, SourceReader};
use rheon_layers::{
    ffn::{SwigluArithmetic, SwigluParams},
    moe::{
        ByParts, MoeCombine, MoeRouter, Normalize, Own, RouterParams, RunsExperts, Swiglu, request,
        swiglu_record,
    },
};
use rheon_quant_mlx::{Affine, AffineLayout, AffineParams, fused::task::Matrices};
use rheon_weights_safetensors::{Safetensors, write};
use serde_json::json;

use crate::{
    Case, KIND, PARTS, Trace,
    files::{Stacked, told},
};

/// A backend that may say when its device ran a batch.
pub trait Timed: Backend {
    /// A queue that notes it.
    fn timed_queue(&self) -> rheon_core::Result<Self::Queue> {
        self.new_queue()
    }

    /// Device time when the queue can report it.
    fn ran(_: &Self::Queue, _: BatchId) -> Device {
        Device::Unknown
    }
}

impl Timed for rheon_backend_cpu::Backend {}
impl Timed for rheon_backend_cuda::Backend {}

#[cfg(target_os = "macos")]
impl Timed for rheon_backend_metal::Backend {
    fn timed_queue(&self) -> rheon_core::Result<Self::Queue> {
        self.new_timed_queue()
    }

    fn ran(queue: &Self::Queue, id: BatchId) -> Device {
        let times: Vec<_> = queue
            .take_times(id)
            .into_iter()
            .map(|ran| ran.gpu)
            .collect();
        device(&times)
    }
}

/// What the starts and ends of a batch's pieces of work, in seconds, come to.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub fn device(times: &[Option<[f64; 2]>]) -> Device {
    let known: Option<Vec<[f64; 2]>> = times.iter().copied().collect();
    let Some(known) = known else {
        return Device::Failed;
    };
    if known.is_empty() {
        return Device::Unknown;
    }
    let nanos = |seconds: f64| (seconds.max(0.0) * 1e9).round() as u64;
    let first = known
        .iter()
        .fold(f64::INFINITY, |t, [start, _]| t.min(*start));
    let last = known.iter().fold(0.0_f64, |t, [_, end]| t.max(*end));
    Device::Timed {
        sum_ns: known.iter().map(|[start, end]| nanos(end - start)).sum(),
        span_ns: nanos(last - first),
    }
}

#[cfg(target_os = "macos")]
/// Adds a step's phases, in nanoseconds of the host's clock, if the GPU told its times: `encode`, from the start until its first
/// command buffer is committed; `queued`, from then until the GPU starts, the queue's last work to submit it included;
/// `completion`, from the GPU's end until the host hears of it.
pub fn phases(times: &mut Times, started: f64, ran: &[Ran], done: f64) {
    let gpu: Option<Vec<[f64; 2]>> = ran.iter().map(|r| r.gpu).collect();
    let Some(gpu) = gpu.filter(|gpu| !gpu.is_empty()) else {
        return;
    };

    let committed = ran
        .iter()
        .map(|r| r.committed)
        .fold(f64::INFINITY, f64::min);
    let start = gpu
        .iter()
        .map(|[start, _]| *start)
        .fold(f64::INFINITY, f64::min);
    let end = gpu
        .iter()
        .map(|[_, end]| *end)
        .fold(f64::NEG_INFINITY, f64::max);

    let nanos = |seconds: f64| (seconds.max(0.0) * 1e9).round() as u64;
    times.add("encode", nanos(committed - started));
    times.add("queued", nanos(start - committed));
    times.add("completion", nanos(done - end));
}

/// Counts reads, so that a run can show that it had none.
struct Counted<R> {
    reader: R,
    reads: Arc<AtomicU64>,
}

impl<R: Reader> Reader for Counted<R> {
    fn size(&self) -> usize {
        self.reader.size()
    }

    fn parts(&self, key: ExpertKey) -> rheon_core::Result<Vec<Range<usize>>> {
        self.reader.parts(key)
    }

    fn read(&self, key: ExpertKey, part: usize) -> rheon_core::Result<Cow<'_, [u8]>> {
        self.reads.fetch_add(1, Ordering::Relaxed);
        self.reader.read(key, part)
    }
}

type Store<B, X> = OnDemand<B, Counted<SourceReader<X, Stacked<Mmap>>>>;

/// A layer that is ready.
struct Ready<B: Backend, X: Experts> {
    catalog: Arc<ExpertCatalog<X>>,
    store: Store<B, X>,
    queue: B::Queue,
    params: SwigluParams,
    router: RouterParams,
    arithmetic: RecordArithmetic,
    trace: Trace,
    /// The rows, and each sample's route.
    rows: Vec<B::Buffer>,
    routes: Vec<B::Buffer>,
    reads: Arc<AtomicU64>,
    /// How many reads came before any sample.
    before: u64,
    out: Option<(usize, B::Buffer)>,
}

/// Runner-specific checks on a case before the benchmark loads any record.
pub trait BenchProducts {
    /// Reject unsupported products during preparation, outside the sample loop.
    fn check_products(
        _params: &SwigluParams,
        _arithmetic: &RecordArithmetic,
        _records: &impl Records<AffineLayout>,
    ) -> rheon_core::Result<()> {
        Ok(())
    }
}

impl BenchProducts for Own {}
impl BenchProducts for ByParts {}

impl<const G: bool, const F: bool> BenchProducts for WarpExperts<G, F> {
    fn check_products(
        params: &SwigluParams,
        arithmetic: &RecordArithmetic,
        records: &impl Records<AffineLayout>,
    ) -> rheon_core::Result<()> {
        Self::check_arithmetic(arithmetic)?;
        for layout in records.layouts() {
            Matrices::new(swiglu_record(params, layout)?, layout.size())?;
        }
        Ok(())
    }
}

/// Experts of `X` on backend `B`, all loaded. Every sample reads its route, finds the experts, and runs the block, as a step of the
/// engine does.
pub struct RheonExperts<B: Backend, X: Experts> {
    name: &'static str,
    device: &'static str,
    backend: Arc<B>,
    timed: bool,
    fused: bool,
    ready: Option<Ready<B, X>>,
}

impl<B: Backend, X: Experts> RheonExperts<B, X> {
    /// The engine, under a name.
    pub fn new(name: &'static str, device: &'static str, backend: B) -> Self {
        Self {
            name,
            device,
            backend: Arc::new(backend),
            timed: false,
            fused: false,
            ready: None,
        }
    }

    /// The same, its products with stored weights summed in the order the backend chooses by the matrix alone
    /// ([`WeightArithmetic::Fused`]), as the engine's native profile runs them: what a row adds up is the same however many share the call.
    #[must_use]
    pub const fn fused(mut self) -> Self {
        self.fused = true;
        self
    }

    /// The same, also taking named pieces and the device's times, which cost some. It's marked `diagnostic` in the settings.
    #[must_use]
    pub const fn timed(mut self) -> Self {
        self.timed = true;
        self
    }
}

impl<B, X> RheonExperts<B, X>
where
    B: MoeRouter + MoeCombine + Timed + ReadBack,
    X: Experts<Kind = Swiglu, Quant = Affine>,
    X::By: RunsExperts<B, X> + BenchProducts,
{
    fn load(&self, case: &Case, folder: &Path) -> rheon_core::Result<Ready<B, X>> {
        let path = folder.join("weights.safetensors");
        // SAFETY: the inputs are put in place whole, and nobody changes them.
        let source = Stacked(unsafe { Safetensors::map(&path) }.map_err(ExecutionError::backend)?);
        let sizes = case.sizes;
        let params = SwigluParams {
            dtype: case.activations.dtype(),
            hidden: sizes.hidden,
            intermediate: sizes.inner,
            clamp: case.clamp,
            stacked: false,
            arithmetic: SwigluArithmetic::DEFAULT,
        };
        X::By::check(&params)?;
        let stored = AffineParams::new(case.weights.bits, case.weights.group)
            .map_err(ExecutionError::capability)?;
        let format = Affine {
            default: Some(stored),
            overrides: BTreeMap::new(),
        };
        let names: Vec<Vec<String>> = (0..sizes.experts)
            .map(|expert| PARTS.map(|part| format!("{expert}.{part}")).into())
            .collect();
        let mut catalog = ExpertCatalog::<X>::default();
        catalog.add(&format, &source, 0, params, &names)?;
        let choice = match (case.weight_rounding.as_str(), self.fused) {
            ("rounded", _) => WeightArithmetic::Rounded,
            (_, true) => WeightArithmetic::Fused,
            _ => WeightArithmetic::Stored,
        };
        let arithmetic = RecordArithmetic::from([choice; 3]);
        X::By::check_products(&params, &arithmetic, catalog.layer(0)?)?;
        let catalog = Arc::new(catalog);
        let reads = Arc::new(AtomicU64::new(0));
        let reader = Counted {
            reader: SourceReader::new(Arc::clone(&catalog), source),
            reads: Arc::clone(&reads),
        };
        let slots = u32::try_from(sizes.experts).unwrap_or(u32::MAX);
        let store = OnDemand::new(Arc::clone(&self.backend), slots, reader)?;
        for expert in 0..sizes.experts {
            let expert = u16::try_from(expert);
            let expert = expert.map_err(|e| ExecutionError::InvalidConfig(e.to_string()))?;
            for lease in store.request(0, &[expert], Priority::Demand)? {
                lease.loaded().wait_host()?;
            }
        }
        let bad = |error: Error| ExecutionError::InvalidConfig(error.to_string());
        let trace = Trace::read(folder).map_err(bad)?;
        let router = RouterParams {
            dtype: params.dtype,
            hidden: sizes.hidden,
            experts: sizes.experts,
            top: sizes.top,
            normalize: Normalize::Never,
            scale: 1.0,
            order: CombineOrder::ExpertId,
        };
        let batches = trace.batches().map_err(bad)?;
        let rows = batches.iter().map(|x| self.backend.upload(x));
        let rows = rows.collect::<rheon_core::Result<_>>()?;
        let routes = (0..trace.samples).map(|id| {
            let bytes = trace.route(id).map_err(bad)?;
            let view = TensorView::new(router.route(sizes.rows), &bytes)?;
            self.backend.upload(&view)
        });
        let routes = routes.collect::<rheon_core::Result<_>>()?;
        let before = reads.load(Ordering::Relaxed);
        Ok(Ready {
            catalog,
            store,
            queue: if self.timed {
                self.backend.timed_queue()?
            } else {
                self.backend.new_queue()?
            },
            params,
            router,
            arithmetic,
            trace,
            rows,
            routes,
            reads,
            before,
            out: None,
        })
    }

    fn run(
        &self,
        ready: &Ready<B, X>,
        id: usize,
        times: &mut Times,
    ) -> rheon_core::Result<B::Buffer> {
        let backend = &*self.backend;
        let missing = || ExecutionError::InvalidConfig(format!("no sample {id}"));
        let route = ready.routes.get(id).ok_or_else(missing)?;
        let x = &ready.rows[ready.trace.batch(id)];
        // Only where they were asked for: they cost time.
        let mut part = Parts(self.timed.then_some(times));
        let route = part.of("route", || backend.read_route(&ready.router, route))?;
        let experts = part.of("lookup", || {
            request(&ready.store, 0, &Picks::all(&route), Priority::Demand)
        })?;
        let (batch, id, out) = part.of("record", || {
            let records = ready.catalog.layer(0)?;
            let mut batch = ready.queue.batch();
            let mut out = backend.alloc(&ready.params.rows(route.rows.len()))?;
            X::By::block(
                backend,
                &mut batch,
                records.params(),
                records,
                &ready.arithmetic,
                x,
                &route,
                experts,
                &mut out,
            )?;
            let id = batch.id();
            Ok::<_, ExecutionError>((batch, id, out))
        })?;
        let done = part.of("hand over", || ready.queue.commit(batch));
        part.of("wait", || done.wait_host())?;
        if let Some(times) = part.0 {
            times.device(B::ran(&ready.queue, id));
        }
        if ready.reads.load(Ordering::Relaxed) != ready.before {
            return Err(ExecutionError::Unsupported("a load while timing"));
        }
        Ok(out)
    }
}

/// Named pieces, if they're wanted.
struct Parts<'a>(Option<&'a mut Times>);

impl Parts<'_> {
    fn of<T>(&mut self, name: &str, work: impl FnOnce() -> T) -> T {
        match &mut self.0 {
            Some(times) => times.part(name, work),
            None => work(),
        }
    }
}

/// What of `case` this engine can't do.
fn refused(case: &protocol::Case) -> Result<Case, NotRun> {
    let no = |why: String| Err(NotRun { why });
    if case.kind != KIND {
        return no(format!("no {}", case.kind));
    }
    let said: Case = match serde_json::from_value(case.with.clone()) {
        Ok(said) => said,
        Err(error) => return no(error.to_string()),
    };
    for (what, known) in [
        (&said.formula, &["swiglu-1"][..]),
        (&said.combine, &["by-id-1"]),
        (&said.weight_rounding, &["stored", "rounded"]),
    ] {
        if !known.contains(&what.as_str()) {
            return no(format!("no {what}"));
        }
    }
    Ok(said)
}

impl<B, X> Engine for RheonExperts<B, X>
where
    B: MoeRouter + MoeCombine + Timed + ReadBack,
    X: Experts<Kind = Swiglu, Quant = Affine>,
    X::By: RunsExperts<B, X> + BenchProducts,
{
    fn hello(&self) -> Hello {
        let version = env!("CARGO_PKG_VERSION").to_owned();
        Hello {
            name: self.name.into(),
            versions: BTreeMap::from([("rheon".into(), version)]),
            device: self.device.into(),
        }
    }

    fn prepare(&mut self, case: &protocol::Case) -> Result<Prepared, NotRun> {
        let said = refused(case)?;
        let folder = case.inputs.as_deref().ok_or_else(|| NotRun {
            why: "no inputs".into(),
        })?;
        let ready = self.load(&said, folder).map_err(|error| NotRun {
            why: error.to_string(),
        })?;
        let layout = ready.catalog.size();
        let what = json!({
            "product": format!("{:?}", ready.arithmetic.at(0)),
            "way": std::any::type_name::<X::By>().rsplit("::").next(),
            "record_bytes": layout,
            "experts_loaded": said.sizes.experts,
            "language": "Rust",
            "pieces_and_device_times": self.timed,
            "trace": ready.trace.touched(layout).unwrap_or_default(),
        });
        self.ready = Some(ready);
        Ok(Prepared { what })
    }

    fn clear(&mut self) {
        if let Some(ready) = &mut self.ready {
            ready.out = None;
        }
    }

    fn sample(&mut self, id: usize, times: &mut Times) -> Result<()> {
        let ready = self.ready.as_ref().ok_or_else(|| Error::new("not ready"))?;
        let out = self.run(ready, id, times).map_err(told)?;
        if let Some(ready) = &mut self.ready {
            ready.out = Some((id, out));
        }
        Ok(())
    }

    fn output(&mut self, id: usize, to: &Path) -> Result<()> {
        let ready = self.ready.as_ref().ok_or_else(|| Error::new("not ready"))?;
        let out = ready.out.as_ref().filter(|out| out.0 == id);
        let (_, out) = out.ok_or_else(|| Error::new(format!("sample {id} wasn't the last")))?;
        let desc = TensorDesc::new(ready.params.dtype, [ready.trace.rows, ready.params.hidden]);
        let bytes = self.backend.read_back(out).map_err(told)?;
        let view = TensorView::new(desc, &bytes).map_err(told)?;
        let file = write([("out", view)], &BTreeMap::new()).map_err(told)?;
        Ok(std::fs::write(to, file)?)
    }

    fn counters(&self) -> BTreeMap<String, f64> {
        let reads = self.ready.as_ref().map_or(0, |ready| {
            ready.reads.load(Ordering::Relaxed) - ready.before
        });
        BTreeMap::from([("loads".into(), reads as f64)])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_load_while_timing_is_an_error() {
        type Kernels = rheon_core::Set<Swiglu, Affine, rheon_layers::moe::Own>;
        let folder = tempfile::tempdir().unwrap();
        let with = json!({
            "sizes": { "hidden": 32, "inner": 32, "experts": 3, "top": 2, "rows": 1 },
            "formula": "swiglu-1", "clamp": null, "activations": "f32",
            "weights": { "bits": 4, "group": 32, "scales": "f32" },
            "weight_rounding": "stored", "combine": "by-id-1", "picks": "any", "seed": 1,
        });
        let case: Case = serde_json::from_value(with.clone()).unwrap();
        crate::generate(&case, 2, folder.path()).unwrap();
        let cpu = rheon_backend_cpu::Backend::new();
        let mut engine = RheonExperts::<_, Kernels>::new("rheon", "CPU", cpu);
        let case = protocol::Case {
            name: String::new(),
            kind: KIND.into(),
            with,
            inputs: Some(folder.path().into()),
        };
        engine.prepare(&case).unwrap();
        engine.sample(0, &mut Times::default()).unwrap();
        engine
            .ready
            .as_ref()
            .unwrap()
            .reads
            .fetch_add(1, Ordering::Relaxed);
        let error = engine.sample(1, &mut Times::default()).unwrap_err();
        assert!(error.to_string().contains("a load while timing"), "{error}");
        assert_eq!(engine.counters()["loads"].to_bits(), 1.0_f64.to_bits());
    }

    #[test]
    fn reads_are_counted() {
        struct Nothing;

        impl Reader for Nothing {
            fn size(&self) -> usize {
                7
            }

            fn parts(&self, _: ExpertKey) -> rheon_core::Result<Vec<Range<usize>>> {
                Ok(vec![0..3, 3..7])
            }

            fn read(&self, _: ExpertKey, _: usize) -> rheon_core::Result<Cow<'_, [u8]>> {
                Ok(Cow::Borrowed(&[0; 7]))
            }
        }

        let reads = Arc::new(AtomicU64::new(0));
        let counted = Counted {
            reader: Nothing,
            reads: Arc::clone(&reads),
        };
        let key = ExpertKey {
            layer: 0,
            expert: 0,
        };
        assert_eq!((counted.size(), counted.parts(key).unwrap().len()), (7, 2));
        assert_eq!(reads.load(Ordering::Relaxed), 0);
        for _ in 0..3 {
            counted.read(key, 0).unwrap();
        }
        assert_eq!(reads.load(Ordering::Relaxed), 3);
    }

    #[test]
    fn a_batchs_pieces_are_added_up_and_spanned() {
        let timed = |sum_ns, span_ns| Device::Timed { sum_ns, span_ns };
        assert_eq!(device(&[]), Device::Unknown);
        assert_eq!(device(&[Some([1.0, 1.5])]), timed(500_000_000, 500_000_000));
        // With a pause between them.
        let two = [Some([1.0, 1.25]), Some([2.0, 2.5])];
        assert_eq!(device(&two), timed(750_000_000, 1_500_000_000));
        assert_eq!(device(&[Some([1.0, 1.5]), None]), Device::Failed);
    }
}
