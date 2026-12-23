//! The kernel bodies on the host, and the public runner on a device, against a scalar oracle.

use std::{
    env,
    io::Write as _,
    process::{Command, Stdio},
    sync::Arc,
};

use half::bf16;
use rheon_backend_cpu::Backend as Cpu;
use rheon_core::{
    CombineOrder, Completion as _, DType, Picks, Priority, Queue as _, ReadBack, RecordArithmetic,
    RecordLayout, RouteRow, Routing, Set, WeightArithmetic,
};
use rheon_experts::{MemoryReader, OnDemand};
use rheon_layers::{
    ffn::{PickWeight, SwigluArithmetic, SwigluParams, SwigluRounding, scalar},
    moe::{
        MoeBlock, MoeCombine, MoeRouted, Normalize, Own, RouterParams, RunsExperts, Swiglu, request,
    },
};
use rheon_quant_mlx::{
    Affine, AffineLayout, AffineParams,
    fused::{
        self,
        task::{packing, word},
    },
    testing::experts::record,
};
use rheon_testing::{
    device::{upload, upload_bytes},
    values::{bytes, floats, pattern, rounded},
};

use super::{Backend, Schedule, WarpExperts, activation, silu_values};
use crate::Candidate;

/// Mixed groups and palette widths, including a constant palette and a cross-byte index.
const FORMATS: [(usize, bool, usize); 3] = [(32, true, 300), (64, false, 7), (128, true, 1)];

/// Two records with uneven pick counts and independently generated weights.
struct Case {
    params: SwigluParams,
    layout: RecordLayout<AffineLayout>,
    data: [Vec<u8>; 2],
    x: Vec<f32>,
    route: Routing,
}

impl Case {
    /// A short or multi-row call with unequal projection widths.
    fn new(
        rows: usize,
        [hidden, intermediate]: [usize; 2],
        arithmetic: SwigluArithmetic,
        clamp: Option<f32>,
    ) -> Self {
        let params = SwigluParams {
            dtype: DType::BF16,
            hidden,
            intermediate,
            stacked: false,
            arithmetic,
            clamp,
        };
        let (layout, first) = record(&params, 0, FORMATS);
        let (_, second) = record(&params, 1, FORMATS);
        let x = rounded(params.dtype, &pattern(rows * params.hidden, 17));
        let route = Routing {
            rows: (0..rows)
                .map(|i| {
                    if i % 2 == 0 {
                        RouteRow {
                            ids: vec![1, 0],
                            weights: vec![0.25, 0.75],
                        }
                    } else {
                        RouteRow {
                            ids: vec![0],
                            weights: vec![1.0],
                        }
                    }
                })
                .collect(),
            order: CombineOrder::ExpertId,
        };
        Self {
            params,
            layout,
            data: [first, second],
            x,
            route,
        }
    }

    /// Read plain scales and biases for an independent check of the palette path.
    fn reference(&self) -> Vec<u8> {
        let p = &self.params;
        let mut outputs = Vec::new();
        let (mut capped_gate, mut capped_up) = (false, false);
        for id in 0..2 {
            let plain = FORMATS.map(|(group, _, pairs)| (group, false, pairs));
            let (layout, data) = record(p, id, plain);
            let project = |at: usize, x: &[f32]| {
                let m = &layout.matrices()[at];
                let part = |i: usize| &data[m.parts[i].range.clone()];
                let scales = floats(p.dtype, part(1));
                let biases = floats(p.dtype, part(2));
                let pair = |i: usize| (scales[i], biases[i]);
                let shape = (m.cols, FORMATS[at].0, true);
                (0..m.rows)
                    .map(|o| p.dtype.round(fused::output(part(0), shape, pair, x, o)))
                    .collect::<Vec<_>>()
            };
            for (row, x) in self.route.rows.iter().zip(self.x.chunks_exact(p.hidden)) {
                let Some(at) = row.ids.iter().position(|&e| e == id) else {
                    continue;
                };
                let weight = if p.arithmetic.weighs() {
                    row.weights[at]
                } else {
                    1.0
                };
                let act = project(0, x)
                    .into_iter()
                    .zip(project(1, x))
                    .map(|(g, u)| {
                        if let Some(limit) = p.clamp.map(|v| p.dtype.round(v)) {
                            capped_gate |= g > limit;
                            capped_up |= u.abs() > limit;
                        }
                        scalar::swiglu(
                            |v| p.dtype.round(v),
                            g,
                            u,
                            p.clamp,
                            p.arithmetic.rounding,
                            weight,
                        )
                    })
                    .collect::<Vec<_>>();
                outputs.extend(project(2, &act));
            }
        }
        if p.clamp.is_some() {
            assert!(
                capped_gate && capped_up,
                "fixture must exercise both clamps"
            );
        }
        bytes(p.dtype, &outputs)
    }

    /// Load both records through the ordinary demand store.
    fn store<B: MoeCombine>(&self, backend: &Arc<B>) -> OnDemand<B, MemoryReader> {
        let mut reader = MemoryReader::new();
        reader
            .add(
                0,
                &self.layout,
                [(0, self.data[0].clone()), (1, self.data[1].clone())],
            )
            .unwrap();
        OnDemand::new(Arc::clone(backend), 2, reader).unwrap()
    }

    /// Call the same runner slot used by the engine.
    fn run<B: MoeCombine + ReadBack, R: RunsExperts<B, Set<Swiglu, Affine, R>>>(
        &self,
        backend: &Arc<B>,
    ) -> Vec<u8> {
        self.call::<B, R>(backend, &self.route, &self.x)
    }

    /// Execute one cut of the input.
    fn call<B: MoeCombine + ReadBack, R: RunsExperts<B, Set<Swiglu, Affine, R>>>(
        &self,
        backend: &Arc<B>,
        route: &Routing,
        x: &[f32],
    ) -> Vec<u8> {
        let store = self.store(backend);
        let picks = Picks::all(route);
        let experts = request(&store, 0, &picks, Priority::Demand).unwrap();
        let queue = backend.new_queue().unwrap();
        let mut batch = queue.batch();
        let x = upload(&**backend, self.params.dtype, x);
        let n = experts.iter().map(|e| e.picks.len()).sum();
        let mut out = backend.alloc_unset(&self.params.rows(n)).unwrap();
        R::experts(
            backend,
            &mut batch,
            &self.params,
            &self.layout,
            &RecordArithmetic::from([WeightArithmetic::Fused; 3]),
            &x,
            experts,
            &mut out,
        )
        .unwrap();
        queue.commit(batch).wait_host().unwrap();
        backend.read_back(&out).unwrap()
    }

    /// Reassemble single-row calls in expert-major order.
    fn split<B: MoeCombine + ReadBack, R: RunsExperts<B, Set<Swiglu, Affine, R>>>(
        &self,
        backend: &Arc<B>,
    ) -> Vec<u8> {
        let mut by_expert = [Vec::new(), Vec::new()];
        for (row, x) in self
            .route
            .rows
            .iter()
            .zip(self.x.chunks_exact(self.params.hidden))
        {
            let one = Routing {
                rows: vec![row.clone()],
                order: self.route.order,
            };
            let out = self.call::<B, R>(backend, &one, x);
            let mut parts = out.chunks_exact(self.params.hidden * 2);
            for (id, values) in by_expert.iter_mut().enumerate() {
                if row.ids.contains(&u16::try_from(id).unwrap()) {
                    values.extend_from_slice(parts.next().unwrap());
                }
            }
            assert!(parts.next().is_none());
        }
        by_expert.concat()
    }

    /// Drive the host build with the production task words, changing only addresses to record numbers.
    fn simulate<const GROUPED: bool>(&self) -> Vec<u8> {
        let store = self.store(&Arc::new(Cpu::new()));
        let experts = request(&store, 0, &Picks::all(&self.route), Priority::Demand).unwrap();
        let rows = self.route.rows.len();
        let p = &self.params;
        let plan = Schedule::<GROUPED>::new(p, &self.layout, &experts, rows, |e| {
            u64::from(e.lease.key().expert)
        })
        .unwrap();
        let mut parts = [Vec::new(), Vec::new()];
        // Force both row and pick boundaries through the production planner.
        for (first, n, window) in plan.windows(rows, [2, 3]).unwrap() {
            let result = self.simulate_window(first, n, window);
            let (gate, fused) = result.split_at(result.len() / 2);
            parts[0].extend_from_slice(gate);
            parts[1].extend_from_slice(fused);
        }
        parts.concat()
    }

    /// The harness emits each window once per activation schedule.
    fn simulate_window<const GROUPED: bool>(
        &self,
        first: usize,
        rows: usize,
        plan: Schedule<GROUPED>,
    ) -> Vec<u8> {
        let p = &self.params;
        let (flags, limit) = activation(p);
        let mut child =
            Command::new(env::var_os("RHEON_WARP_HOST").expect("run bash tools/check-warp.sh"))
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .spawn()
                .unwrap();
        let mut input = child.stdin.take().unwrap();
        let header =
            [rows, p.hidden, p.intermediate, plan.picks, plan.tiles].map(|n| word(n).unwrap());
        let rest = [
            flags,
            limit.to_bits(),
            word(self.layout.size()).unwrap(),
            2,
            u32::from(GROUPED),
        ];
        for value in header.into_iter().chain(rest) {
            input.write_all(&value.to_le_bytes()).unwrap();
        }
        input.write_all(&bytes(DType::F32, &silu_values())).unwrap();
        let window = &self.x[first * p.hidden..(first + rows) * p.hidden];
        input.write_all(&bytes(p.dtype, window)).unwrap();
        for record in &self.data {
            input.write_all(record).unwrap();
        }
        for value in plan.words {
            input.write_all(&value.to_le_bytes()).unwrap();
        }
        drop(input);
        let result = child.wait_with_output().unwrap();
        assert!(result.status.success());
        result.stdout
    }
}

/// The CPU uses its own product order. Exercise the identical store, routing and cut check there.
#[test]
fn cpu_stand_in() {
    let cpu = Arc::new(Cpu::new());
    for case in cases() {
        assert_eq!(case.run::<_, Own>(&cpu), case.split::<_, Own>(&cpu));
    }
}

/// Compare resident and landed records with tile-compatible weights and mixed palettes.
fn fused_routes<B: MoeBlock<Swiglu, Affine> + MoeRouted<Swiglu, Affine> + ReadBack>(
    backend: &Arc<B>,
) {
    let case = Case::new(1, [256, 512], SwigluArithmetic::DEFAULT, None);
    let p = &case.params;
    let router = RouterParams {
        dtype: p.dtype,
        hidden: p.hidden,
        experts: 2,
        top: 2,
        normalize: Normalize::Never,
        scale: 1.,
        order: case.route.order,
    };
    let store = case.store(backend);
    let load = || request(&store, 0, &Picks::all(&case.route), Priority::Demand).unwrap();
    let arithmetic = RecordArithmetic::from([WeightArithmetic::Fused; 3]);
    let x = upload(&**backend, p.dtype, &case.x);
    let picks = upload_bytes(&**backend, &router.encode(&case.route.rows).unwrap());
    let mut landed = backend.alloc(&p.rows(1)).unwrap();
    let mut resident = backend.alloc(&p.rows(1)).unwrap();

    let queue = backend.new_queue().unwrap();
    let mut batch = queue.batch();
    backend
        .moe_block(
            &mut batch,
            p,
            &case.layout,
            &arithmetic,
            &x,
            &case.route,
            load(),
            &mut landed,
        )
        .unwrap();
    queue.commit(batch).wait_host().unwrap();

    let leases = load().into_iter().map(|e| e.lease).collect();
    let list = Arc::new(
        backend
            .list(p, &case.layout, router.experts, leases, None)
            .unwrap(),
    );
    assert!(backend.takes(&list, &arithmetic));
    let mut batch = queue.batch();
    backend
        .moe_routed(
            &mut batch,
            p,
            &list,
            &arithmetic,
            &router,
            &picks,
            &x,
            &mut resident,
        )
        .unwrap();
    queue.commit(batch).wait_host().unwrap();

    assert_eq!(
        backend.read_back(&landed).unwrap(),
        backend.read_back(&resident).unwrap()
    );
}

/// Check the same routed fixture on a host.
#[test]
fn fused_routes_reference() {
    fused_routes(&Arc::new(Cpu::new()));
}

/// The projection candidate must not change the sum order of one expert path alone.
#[test]
#[ignore = "needs a CUDA device"]
fn fused_routes_with_projections() {
    fused_routes(&Arc::new(
        Backend::new()
            .unwrap()
            .with_candidate(Candidate::Projections),
    ));
}

/// Exercise both weight placements, rounding points and clamp modes.
fn cases() -> [Case; 4] {
    let weighted = SwigluArithmetic {
        rounding: SwigluRounding::Once,
        weight: PickWeight::Activation,
    };
    [
        Case::new(1, [4096, 2048], SwigluArithmetic::DEFAULT, None),
        Case::new(2, [256, 512], SwigluArithmetic::DEFAULT, Some(1.5)),
        Case::new(3, [512, 256], weighted, None),
        Case::new(5, [512, 256], weighted, Some(0.813)),
    ]
}

/// Compare all four compiled bodies with the Rust reference, including partial groups.
#[test]
#[ignore = "needs the C++20 host harness"]
fn host_kernel_bytes() {
    for case in cases() {
        let expected = case.reference().repeat(2);
        for (grouped, result) in [
            (false, case.simulate::<false>()),
            (true, case.simulate::<true>()),
        ] {
            assert_eq!(result.len(), expected.len());
            assert_eq!(
                result.iter().zip(&expected).position(|(a, b)| a != b),
                None,
                "grouped={grouped}"
            );
        }
    }
}

/// A CUDA candidate must match both the scalar reference and its own single-row calls.
#[test]
#[ignore = "needs a CUDA device"]
fn device_kernel_bytes() {
    let device = Backend::new().unwrap();
    for case in cases() {
        let budget = if case.route.rows.len() == 1 {
            1 << 20
        } else {
            9000
        };
        let backend = Arc::new(device.clone().with_packed_scratch(budget));
        let expected = case.reference();
        for run in [
            Case::run::<Backend, WarpExperts<false, false>>,
            Case::run::<Backend, WarpExperts<false, true>>,
            Case::run::<Backend, WarpExperts<true, false>>,
            Case::run::<Backend, WarpExperts<true, true>>,
        ] {
            assert_eq!(run(&case, &backend), expected);
        }
        if case.route.rows.len() > 1 {
            for split in [
                Case::split::<Backend, WarpExperts<false, false>>,
                Case::split::<Backend, WarpExperts<false, true>>,
                Case::split::<Backend, WarpExperts<true, false>>,
                Case::split::<Backend, WarpExperts<true, true>>,
            ] {
                assert_eq!(split(&case, &backend), expected);
            }
        }
    }
}

/// BF16 indexing is by bits even at signed zero, subnormal and infinity boundaries.
#[test]
fn gate_table_is_indexed_by_bf16_bits() {
    let table = silu_values();
    for bits in [0, 1, 0x8000, 0x807f, 0x7f80, 0xff80, 0x7fc1] {
        let v = bf16::from_bits(bits).to_f32();
        assert_eq!(
            table[usize::from(bits)].to_bits(),
            scalar::silu(v).to_bits()
        );
    }
}

/// Unsupported products cannot be silently timed as a different arm.
#[test]
fn unsupported_products() {
    type Warp = WarpExperts<true, true>;
    let check = <Warp as RunsExperts<Backend, Set<Swiglu, Affine, Warp>>>::check;
    let mut params = Case::new(1, [512, 256], SwigluArithmetic::DEFAULT, None).params;
    check(&params).unwrap();
    params.dtype = DType::F32;
    assert!(check(&params).is_err());
    params.dtype = DType::BF16;
    params.hidden = 384;
    assert!(check(&params).is_err());

    for other in [WeightArithmetic::Stored, WeightArithmetic::Rounded] {
        let mut choices = [WeightArithmetic::Fused; 3];
        choices[1] = other;
        assert!(Warp::check_arithmetic(&choices.into()).is_err());
    }
    for (bits, scales) in [(3, DType::BF16), (4, DType::F32)] {
        let layout = AffineLayout::Quantized {
            params: AffineParams::new(bits, 64).unwrap(),
            scales,
        };
        assert!(packing(&layout).is_err());
    }
    assert!(AffineParams::new(4, 256).is_err());
}

/// The minimum unfused tile fits exactly, including the two F32 sums per pick.
#[test]
fn scratch_budget() {
    let case = Case::new(3, [512, 256], SwigluArithmetic::DEFAULT, None);
    let empty =
        Schedule::<true>::new::<Cpu>(&case.params, &case.layout, &[], 3, |_| unreachable!())
            .unwrap();
    assert_eq!(empty.picks, 0);
    assert!(empty.windows(3, [0, 0]).unwrap().is_empty());

    let min = 9 * (512 + 256) / 2 + 8 * 256;
    let cap = |bytes| super::capacity(&case.params, false, Some(bytes), 3, 5);
    assert!(cap(min - 1).is_err());
    assert_eq!(cap(min).unwrap(), [1, 1]);
    for budget in min..32_000 {
        let [rows, picks] = cap(budget).unwrap();
        assert!((1..=3).contains(&rows) && (1..=5).contains(&picks));
        assert!(rows * 2304 + picks * 3200 <= budget);
    }
}
