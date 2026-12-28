//! Score and select on device. The only exposed route bytes are the layer's packed rows.

use crate::{
    Backend, Batch, Buffer,
    dispatch::{Kernel, activation, dispatch, indirect, kind, owns, read, table, word, write},
};
use rheon_core::backend::Batch as _;
use rheon_core::{
    Activations, DType, DeviceBuffer as _, Result, Routing, TensorDesc, backend::Backend as _,
};
use rheon_layers::moe::{
    FusedRouteScores, MoeCombine, MoeRouter, OfScores, OfScoresParams, PackedRouteScores,
    PackedRoutes, PartedParams, PickRows, ROUTER_EPSILON, RouteSteps, RouterParams, RouterWeights,
    Softmax, Sum, check_combine, check_finish, check_logits, check_router,
};

impl RouteSteps for Backend {
    fn logits(
        &self,
        batch: &mut Batch,
        types: [DType; 2],
        hidden: usize,
        matrix: &Buffer,
        bias: Option<&Buffer>,
        x: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        let [rows, experts] = check_logits::<Self>(types, hidden, matrix, bias, x, out)?;
        dispatch(
            self,
            batch,
            Kernel::Route,
            rows * experts,
            0,
            &[write(out), read(x), read(matrix), bias.and_then(read)],
            &[
                activation(types[0])?,
                word(hidden)?,
                word(experts)?,
                activation(types[1])?,
            ],
        )
    }

    fn bytes(&self, buffer: &Buffer) -> Result<Vec<u8>> {
        owns(self, &buffer.0)?;
        buffer.to_bytes()
    }
}

impl MoeRouter for Backend {
    fn route(
        &self,
        batch: &mut Batch,
        p: &RouterParams,
        weights: &RouterWeights<Self>,
        x: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        let rows = check_router(p, weights, x, out)?;
        let mut scores = self.alloc_unset(&TensorDesc::new(DType::F32, [rows, p.experts]))?;
        let experts = word(p.experts)?;
        batch.atomically(|batch| {
            self.fused_scores(batch, p, &weights.matrix, x, &mut scores)?;
            dispatch(
                self,
                batch,
                Kernel::Route,
                rows,
                2,
                &[write(out), read(&scores), read(&weights.bias)],
                &[
                    0,
                    experts,
                    word(p.top)?,
                    u32::from(p.normalizes()),
                    ROUTER_EPSILON.to_bits(),
                    p.scale.to_bits(),
                    0,
                ],
            )
        })
    }
    fn read_route(&self, params: &RouterParams, route: &Buffer) -> Result<Routing> {
        params.decode(&self.bytes(route)?)
    }
}

impl FusedRouteScores for Backend {
    fn fused_scores(
        &self,
        batch: &mut Batch,
        p: &RouterParams,
        matrix: &Buffer,
        x: &Buffer,
        scores: &mut Buffer,
    ) -> Result<()> {
        let [rows, _] =
            check_logits::<Self>([p.dtype, DType::F32], p.hidden, matrix, None, x, scores)?;
        TensorDesc::new(DType::F32, [rows, p.experts]).check_bytes(scores.byte_len())?;
        dispatch(
            self,
            batch,
            Kernel::Route,
            rows * p.experts,
            1,
            &[write(scores), read(x), read(matrix)],
            &[activation(p.dtype)?, word(p.hidden)?, word(p.experts)?, 0],
        )
    }
}

impl PackedRouteScores for Backend {
    fn packed_scores(
        &self,
        batch: &mut Batch,
        p: &PartedParams<OfScoresParams>,
        logits: &Buffer,
        scores: &mut Buffer,
    ) -> Result<()> {
        let rows = TensorDesc::count_rows(p.logits, p.experts, logits.byte_len())?;
        TensorDesc::new(DType::F32, [rows, p.experts]).check_bytes(scores.byte_len())?;
        dispatch(
            self,
            batch,
            Kernel::Route,
            rows,
            7,
            &[write(scores), read(logits)],
            &[kind(p.logits)?, word(p.experts)?],
        )
    }
}

impl PackedRoutes<Softmax, OfScores> for Backend {
    fn finish(
        &self,
        batch: &mut Batch,
        p: &PartedParams<OfScoresParams>,
        logits: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        let rows = check_finish::<Self, _>(p, logits, out)?;
        let scores = self.alloc_unset(&TensorDesc::new(DType::F32, [rows, p.experts]))?;
        let w = p.weigh;
        dispatch(
            self,
            batch,
            Kernel::Route,
            rows,
            3,
            &[write(out), read(logits), None, write(&scores)],
            &[
                kind(p.logits)?,
                word(p.experts)?,
                word(p.top)?,
                u32::from(w.normalize.applies(p.top)),
                w.epsilon.to_bits(),
                w.scale.to_bits(),
                kind(w.to.unwrap_or(DType::F32))?,
            ],
        )
    }
}

impl MoeCombine for Backend {
    fn moe_combine(
        &self,
        batch: &mut Batch,
        a: &Activations,
        route: &Routing,
        parts: &[PickRows<'_, Self>],
        sum: Sum<'_, Self>,
        out: &mut Buffer,
    ) -> Result<()> {
        route.validate()?;
        let rows = route.rows.len();
        sum.check(a, rows)?;
        check_combine(a, route, parts, out)?;
        let sources = route.locate(parts.iter().flat_map(|p| p.picks.iter().copied()))?;
        // Reorder addresses, not the outputs themselves. Keep every part until completion.
        let stride = a.width * a.dtype.size_bytes();
        let mut held = Vec::new();
        let mut addresses = Vec::new();
        for part in parts {
            held.push(read(part.rows));
            addresses
                .extend((0..part.picks.len()).map(|i| part.rows.0.address() + (i * stride) as u64));
        }
        // Row offsets in words followed by (address, weight) for each pick.
        let mut picks = vec![0u64; rows + 1];
        for (row, (picked, source)) in route.rows.iter().zip(sources).enumerate() {
            picks[row] = picks.len() as u64;
            for position in route.combine_order(row) {
                picks.extend([
                    addresses[source[position]],
                    u64::from(picked.weights[position].to_bits()),
                ]);
            }
        }
        picks[rows] = picks.len() as u64;
        let picks = table(self, &picks)?;
        let (weighted, shared) = match sum {
            Sum::Weighted => (1, None),
            Sum::Added { shared } => (0, shared.and_then(read)),
        };
        indirect(
            self,
            batch,
            Kernel::Route,
            rows * a.width,
            5,
            &[write(out), read(&picks), None, shared],
            &[activation(a.dtype)?, word(a.width)?, weighted, 0],
            &held,
        )
    }
}
