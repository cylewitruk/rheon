//! Routed SwiGLU experts of 4-bit affine records, stored or paletted, against the fused scalar order: every rounding, clamp and pick
//! weight, several picks of one expert, in one call.

use std::{
    env,
    sync::Arc,
    thread,
    time::{Duration, Instant},
};

use crate::{
    Affine, AffineLayout, AffineParams, AffineTensors, fused,
    palette::{self, Palette},
};
use rheon_core::{
    Backend, CombineOrder, Completion as _, DType, Picks, Priority, Queue as _, ReadBack,
    RecordArithmetic, RecordLayout, RouteRow, Routing, TensorDesc, TensorView, WeightArithmetic,
};
use rheon_experts::{MemoryReader, OnDemand};
use rheon_layers::{
    ffn::{PickWeight, SwigluArithmetic, SwigluParams, SwigluRounding, scalar},
    moe::{MoeExperts, Swiglu, request, swiglu_shapes},
};
use rheon_testing::{
    device::upload,
    values::{bytes, floats, pattern, rounded},
};

/// What the test asks of a backend.
pub trait Experts: Backend + ReadBack + MoeExperts<Swiglu, Affine> {}

impl<B: Backend + ReadBack + MoeExperts<Swiglu, Affine>> Experts for B {}

/// A `[rows, cols]` 4-bit matrix in groups of `group`, of made-up values: its weight, `bf16` scales and biases of a few pairs, and
/// their palette.
struct Host {
    shape: [usize; 2],
    params: AffineParams,
    weight: Vec<u8>,
    scales: Vec<u8>,
    biases: Vec<u8>,
    palette: Palette,
}

impl Host {
    fn new([rows, cols]: [usize; 2], group: usize, pairs: usize, seed: u32) -> Self {
        let params = AffineParams::new(4, group).unwrap();
        let weight: Vec<u8> = (pattern(rows * cols / 8, seed).iter())
            .flat_map(|v| v.to_bits().to_le_bytes())
            .collect();
        let groups = rows * cols / group;
        // Of at most `pairs` pairs: 300 give a palette of 9 bits, as real experts' have 8 or 9.
        let values = pattern(pairs * 2, seed + 1);
        let pick = |at: usize, by: usize| values[(at * by + 1) % pairs * 2 + by % 2] * 0.05;
        let scales = bytes(
            DType::BF16,
            &(0..groups).map(|g| pick(g, 7)).collect::<Vec<_>>(),
        );
        let biases = bytes(
            DType::BF16,
            &(0..groups).map(|g| pick(g, 13)).collect::<Vec<_>>(),
        );
        let desc = TensorDesc::new(DType::BF16, [rows, cols / group]);
        let palette = Palette::new(
            &TensorView::new(desc.clone(), &scales).unwrap(),
            &TensorView::new(desc, &biases).unwrap(),
            weight.len(),
        )
        .unwrap();
        // Every pair is used, so the palette is as wide as `pairs` needs.
        assert_eq!(palette.width, palette::width_for(pairs).unwrap());
        Self {
            shape: [rows, cols],
            params,
            weight,
            scales,
            biases,
            palette,
        }
    }

    /// The matrix, quantized or with its palette.
    fn tensors(&self, paletted: bool) -> AffineTensors<'_> {
        let [rows, cols] = self.shape;
        let weight =
            TensorView::new(TensorDesc::new(DType::U32, [rows, cols / 8]), &self.weight).unwrap();
        if paletted {
            let palette = Palette::palette_desc(DType::BF16, self.palette.width);
            let indices = TensorDesc::new(DType::U8, [self.palette.indices.len()]);
            return AffineTensors::Paletted {
                shape: self.shape,
                weight,
                palette: TensorView::new(palette, &self.palette.palette).unwrap(),
                indices: TensorView::new(indices, &self.palette.indices).unwrap(),
                offset: 0,
                params: self.params,
            };
        }
        let groups = TensorDesc::new(DType::BF16, [rows, cols / self.params.group_size()]);
        AffineTensors::Quantized {
            shape: self.shape,
            weight,
            scales: TensorView::new(groups.clone(), &self.scales).unwrap(),
            biases: TensorView::new(groups, &self.biases).unwrap(),
            params: self.params,
        }
    }
}

/// Pack the three projections independently. The same record can mix stored pairs and different palettes.
///
/// # Panics
///
/// If the matrix dimensions or palette cannot represent the requested groups.
pub fn record(
    params: &SwigluParams,
    expert: u16,
    formats: [(usize, bool, usize); 3],
) -> (RecordLayout<AffineLayout>, Vec<u8>) {
    let (mut matrices, mut parts) = (Vec::new(), Vec::<Vec<u8>>::new());
    for ((shape, (group, paletted, pairs)), at) in
        swiglu_shapes(params).into_iter().zip(formats).zip(0..)
    {
        let host = Host::new(shape, group, pairs, u32::from(expert) * 3 + at);
        matrices.push((
            shape[0],
            shape[1],
            rheon_core::HostMatrix::layout(&host.tensors(paletted)),
        ));
        if paletted {
            parts.extend([host.weight, host.palette.palette, host.palette.indices]);
        } else {
            parts.extend([host.weight, host.scales, host.biases]);
        }
    }
    let held = RecordLayout::new(matrices).unwrap();
    let bytes = held.pack(parts.iter().map(Vec::as_slice)).unwrap();
    (held, bytes)
}

/// A set of experts of `params`' shapes in groups of `group`, quantized or paletted: a store of them, and their records' layout.
///
/// # Panics
///
/// If the records are invalid or the test store cannot be created.
pub fn store<B: Experts>(
    backend: &Arc<B>,
    params: &SwigluParams,
    count: u16,
    format: (usize, bool, usize),
) -> (OnDemand<B, MemoryReader>, RecordLayout<AffineLayout>) {
    let mut records = Vec::new();
    let mut layout = None;
    for expert in 0..count {
        let (held, bytes) = record(params, expert, [format; 3]);
        records.push((expert, bytes));
        layout = Some(held);
    }
    let layout = layout.unwrap();
    let mut reader = MemoryReader::new();
    reader.add(0, &layout, records).unwrap();
    (
        OnDemand::new(Arc::clone(backend), u32::from(count), reader).unwrap(),
        layout,
    )
}

/// Scalar fused projections in expert order, reading plain pairs even for paletted tests.
///
/// # Panics
///
/// If the fixture has invalid shapes, rows or picks, or a clamp goes untested.
pub fn reference(
    p: &SwigluParams,
    formats: [(usize, bool, usize); 3],
    x: &[f32],
    route: &Routing,
) -> Vec<u8> {
    let mut outputs = Vec::new();
    let (mut capped_gate, mut capped_up) = (false, false);
    for (id, picks) in Picks::all(route).by_expert_weighted() {
        let plain = formats.map(|(group, _, pairs)| (group, false, pairs));
        let (layout, data) = record(p, id, plain);
        let project = |at: usize, x: &[f32]| {
            let m = &layout.matrices()[at];
            let part = |i: usize| &data[m.parts[i].range.clone()];
            let scales = floats(p.dtype, part(1));
            let biases = floats(p.dtype, part(2));
            let pair = |i: usize| (scales[i], biases[i]);
            let shape = (m.cols, formats[at].0, fused::tiled(m.rows, m.cols));
            (0..m.rows)
                .map(|o| p.dtype.round(fused::output(part(0), shape, pair, x, o)))
                .collect::<Vec<_>>()
        };
        for (pick, weight) in picks {
            let start = pick.row * p.hidden;
            let x = &x[start..start + p.hidden];
            let weight = if p.arithmetic.weighs() { weight } else { 1.0 };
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

/// Three input rows, with two picks each for experts 1 and 3.
fn routing() -> Routing {
    let row = |ids: &[u16], weights: &[f32]| RouteRow {
        ids: ids.to_vec(),
        weights: weights.to_vec(),
    };
    Routing {
        rows: vec![
            row(&[1, 2], &[0.75, 0.25]),
            row(&[3], &[1.0]),
            row(&[0, 3, 1], &[0.5, 0.3125, 0.1875]),
        ],
        order: CombineOrder::ExpertId,
    }
}

/// Check each pick against the shared fused order, independent of the CPU backend's reduction.
fn check_experts<B: Experts>(
    backend: &Arc<B>,
    params: &SwigluParams,
    record: (usize, bool, usize),
) {
    let (store, records) = store(backend, params, 4, record);
    let route = routing();
    let inputs = rounded(params.dtype, &pattern(3 * params.hidden, 17));
    let want = reference(params, [record; 3], &inputs, &route);
    let picks = Picks::all(&route);
    let x = upload(&**backend, params.dtype, &inputs);
    let mut out = backend.alloc(&params.rows(6)).unwrap();
    let experts = request(&store, 0, &picks, Priority::Demand).unwrap();
    let queue = backend.new_queue().unwrap();
    let mut batch = queue.batch();
    let fused = RecordArithmetic::from([WeightArithmetic::Fused; 3]);
    MoeExperts::<Swiglu, Affine>::moe_experts(
        &**backend, &mut batch, params, &records, &fused, &x, experts, &mut out,
    )
    .unwrap();
    queue.commit(batch).wait_host().unwrap();
    let got = backend.read_back(&out).unwrap();
    assert_eq!(got, want, "{params:?}, {record:?}");
}

/// `backend`'s experts match the fused scalar reference in every arithmetic the kernels take.
///
/// # Panics
///
/// If a call fails or the per-pick bytes differ.
pub fn experts_on<B: Experts>(backend: &Arc<B>) {
    for clamp in [None, Some(0.5)] {
        for rounding in [SwigluRounding::Twice, SwigluRounding::Once] {
            for weight in [PickWeight::Output, PickWeight::Activation] {
                let params = SwigluParams {
                    dtype: DType::BF16,
                    hidden: 512,
                    intermediate: 256,
                    clamp,
                    stacked: false,
                    arithmetic: SwigluArithmetic { rounding, weight },
                };
                // Stored records in groups of 32, 64 and 128; paletted in groups of 32 and 64, of palettes of 5 bits (read in
                // general), 8 and 9 (as real experts'), and 12 (too many entries to keep in local memory).
                for record in [
                    (32, false, 300),
                    (64, true, 300),
                    (128, false, 300),
                    (64, false, 300),
                    (64, true, 20),
                    (64, true, 200),
                    (32, true, 3000),
                ] {
                    check_experts(backend, &params, record);
                }
            }
        }
    }
}

/// Check long reductions and many groups on a paletted record.
///
/// # Panics
///
/// If a call fails or the per-pick bytes differ.
pub fn real_shapes_on<B: Experts>(backend: &Arc<B>) {
    let params = SwigluParams {
        dtype: DType::BF16,
        hidden: 4096,
        intermediate: 2048,
        clamp: None,
        stacked: false,
        arithmetic: SwigluArithmetic::DEFAULT,
    };
    check_experts(backend, &params, (64, true, 300));
}

/// Time three changing experts per call, sequentially and back to back.
/// `GAP_US` adds idle time between sequential requests, outside the measured interval.
///
/// # Panics
///
/// If a call fails or the row counts or gap are invalid.
pub fn time_calls<B: Experts>(backend: &Arc<B>) {
    let params = SwigluParams {
        dtype: DType::BF16,
        hidden: 4096,
        intermediate: 2048,
        clamp: None,
        stacked: false,
        arithmetic: SwigluArithmetic::DEFAULT,
    };
    let paletted = env::var_os("STORED").is_none();
    let gap = env::var("GAP_US").map_or(0, |value| value.parse::<u64>().unwrap());
    let (store, records) = store(backend, &params, 12, (64, paletted, 300));
    let queue = backend.new_queue().unwrap();
    let fused = RecordArithmetic::from([WeightArithmetic::Fused; 3]);
    // Rows an expert: `ROWS=1,2,8` for others.
    let counts = env::var("ROWS").unwrap_or_else(|_| "1,2".into());
    for rows in counts
        .split(',')
        .map(|count| count.parse::<usize>().unwrap())
    {
        let x = upload(&**backend, params.dtype, &pattern(rows * params.hidden, 17));
        // Call `call`'s three experts, each picked by every row, recorded into a batch: its output, unset, and the batch.
        let record = |call: u16| {
            let row = RouteRow {
                ids: (0..3).map(|k| (3 * call + k) % 12).collect(),
                weights: vec![1.0; 3],
            };
            let route = Routing {
                rows: vec![row; rows],
                order: CombineOrder::ExpertId,
            };
            let mut out = backend.alloc_unset(&params.rows(3 * rows)).unwrap();
            let experts = request(&store, 0, &Picks::all(&route), Priority::Demand).unwrap();
            for expert in &experts {
                expert.lease.loaded().wait_host().unwrap();
            }
            let mut batch = queue.batch();
            MoeExperts::<Swiglu, Affine>::moe_experts(
                &**backend, &mut batch, &params, &records, &fused, &x, experts, &mut out,
            )
            .unwrap();
            (out, batch)
        };
        // Every record loaded first: twelve experts, three a call.
        for call in 0..4 {
            queue.commit(record(call).1).wait_host().unwrap();
        }

        // One call at a time, from recording to its output read back: what a request waits.
        let mut times = Vec::new();
        for call in 0..60 {
            if gap > 0 {
                thread::sleep(Duration::from_micros(gap));
            }
            let begun = Instant::now();
            let (out, batch) = record(call);
            let done = queue.commit(batch);
            done.wait_host().unwrap();
            // As a serving rank reads its replies: in place.
            backend.read_with(&out, |_| ()).unwrap();
            times.push(begun.elapsed().as_secs_f64() * 1e3);
        }
        times.sort_by(f64::total_cmp);
        println!(
            "three experts, {rows} row(s) each, one at a time with read-back, {gap} µs gap: p50 {:.3} ms, p90 {:.3} ms",
            times[30], times[54]
        );

        // The same calls back to back, the GPU kept busy, each one's completion checked: what a call costs it.
        let begun = Instant::now();
        // Each launch holds its output, so the outputs needn't be kept here.
        let done: Vec<_> = (0..60).map(|call| queue.commit(record(call).1)).collect();
        for completion in done {
            completion.wait_host().unwrap();
        }
        println!(
            "  back to back: {:.3} ms a call",
            begun.elapsed().as_secs_f64() * 1e3 / 60.0
        );
    }
}
