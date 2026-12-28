//! A single projection path for ordinary leased experts and device-resident routes.

use crate::{
    Backend, Batch, Buffer, VulkanError,
    dispatch::{
        Binding, Check, Kernel, activation, dispatch, indirect, mismatch, owns, read, table, word,
        write,
    },
    matrix::{self, Descriptor, Stored, arithmetic_code},
};
use rheon_core::{
    Backend as _, Batch as _, CombineOrder, DType, Error, Lease, QuantFormat, RecordArithmetic,
    Records, Result, TensorDesc, WeightArithmetic,
};
use rheon_layers::{
    ffn::{SwigluParams, SwigluRounding},
    moe::{
        ExpertRows, MoeRouted, RouterParams, Swiglu, check_experts, check_list, check_routed,
        swiglu_record,
    },
};
use rheon_queue::access::Use;
use std::sync::Arc;

/// Leases protect the addresses and must accompany every use of the cached table.
pub struct List {
    table: Arc<Table>,
    leases: Vec<Lease<Backend>>,
}

/// Records and their allocation identities. An address can be recycled after its lease expires.
pub struct Table {
    params: SwigluParams,
    identities: Vec<Option<u64>>,
    words: Vec<Descriptor>,
    matrices: Buffer,
}

/// Check all present packed projections before selecting the resident runner.
fn supports(dtype: DType, descriptors: &[Descriptor], arithmetic: &RecordArithmetic) -> bool {
    descriptors.iter().enumerate().all(|(i, d)| {
        if d[3] >= 3 {
            return arithmetic.at(i % 3) != WeightArithmetic::Rounded;
        }
        if d[4] == 0 {
            return true;
        }
        let bf16 = dtype == DType::BF16 && d[3] == 1;
        match arithmetic.at(i % 3) {
            WeightArithmetic::Rounded => bf16,
            WeightArithmetic::Stored | WeightArithmetic::Fused => true,
        }
    })
}

/// Pairs of gate and up reads share one activation writer. The down pass reads its rounded output.
#[expect(
    clippy::too_many_arguments,
    reason = "expert projections with direct and leased operands"
)]
fn project(
    backend: &Backend,
    batch: &mut Batch,
    p: &SwigluParams,
    arithmetic: &RecordArithmetic,
    matrices: &Buffer,
    picks: &Buffer,
    total: usize,
    x: &Buffer,
    out: Option<&Buffer>,
    saved: Option<[&Buffer; 2]>,
    held: &[Binding<'_>],
) -> Result<()> {
    let act = out
        .map(|_| backend.alloc_unset(&p.inner(total)))
        .transpose()?;
    let [saved_gate, saved_up] = saved.map_or([None; 2], |[gate, up]| [write(gate), write(up)]);
    let capture = u32::from(saved.is_some()) | (u32::from(out.is_none()) << 1);
    let dtype = activation(p.dtype)?;
    let hidden = word(p.hidden)?;
    let inner = word(p.intermediate)?;
    let [gate, up, down] = [0, 1, 2].map(|at| arithmetic_code(arithmetic.at(at)));
    indirect(
        backend,
        batch,
        Kernel::Matrix,
        total * p.intermediate,
        2,
        &[
            act.as_ref().and_then(write),
            read(x),
            read(matrices),
            read(picks),
            Some((&backend.silu, Use::Read)),
            saved_gate,
            saved_up,
        ],
        &[
            dtype,
            hidden,
            inner,
            0,
            0,
            gate,
            up,
            u32::from(p.clamp.is_some()),
            p.clamp.unwrap_or_default().to_bits(),
            u32::from(p.arithmetic.rounding == SwigluRounding::Twice),
            u32::from(p.arithmetic.weighs()),
            capture,
        ],
        held,
    )?;
    let (Some(act), Some(out)) = (act, out) else {
        return Ok(());
    };
    indirect(
        backend,
        batch,
        Kernel::Matrix,
        total * p.hidden,
        3,
        &[write(out), read(&act), read(matrices), read(picks)],
        &[dtype, inner, hidden, 0, 0, down],
        held,
    )
}

/// General leased records including dense weights and projections outside expert tile shapes.
#[expect(clippy::too_many_arguments, reason = "MoeExperts operands")]
pub fn general<L: Stored>(
    backend: &Backend,
    batch: &mut Batch,
    p: &SwigluParams,
    records: &impl Records<L>,
    arithmetic: &RecordArithmetic,
    x: &Buffer,
    experts: Vec<ExpertRows<Backend>>,
    out: &Buffer,
) -> Result<()> {
    batch.atomically(|batch| {
        for expert in &experts {
            batch.wait(expert.lease.loaded());
        }
        general_forward(
            backend,
            batch,
            p,
            records,
            arithmetic,
            x,
            &experts,
            Some(out),
            None,
        )
    })?;
    for expert in experts {
        batch.retain(expert.lease);
    }
    Ok(())
}

/// The general projection path, with optional saved gate and up before their clamp.
#[expect(
    clippy::too_many_arguments,
    reason = "MoeExperts operands and optional intermediates"
)]
pub fn general_forward<L: Stored>(
    backend: &Backend,
    batch: &mut Batch,
    p: &SwigluParams,
    records: &impl Records<L>,
    arithmetic: &RecordArithmetic,
    x: &Buffer,
    experts: &[ExpertRows<Backend>],
    out: Option<&Buffer>,
    saved: Option<[&Buffer; 2]>,
) -> Result<()> {
    let rows = TensorDesc::count_rows(p.dtype, p.hidden, x.0.len)?;
    let total = check_experts(records, rows, experts)?;

    activation(p.dtype)?;
    owns(backend, &x.0)?;
    if let Some(out) = out {
        p.rows(total).check_bytes(out.0.len)?;
        owns(backend, &out.0)?;
    }
    if let Some(saved) = saved {
        for buffer in saved {
            p.inner(total).check_bytes(buffer.0.len)?;
            owns(backend, &buffer.0)?;
        }
    }
    for layout in records.layouts() {
        swiglu_record(p, layout)?;
    }
    let mut descriptors = Vec::new();
    let mut picks = Vec::new();
    let mut held = Vec::new();
    for (id, expert) in experts.iter().enumerate() {
        let buffer = expert.lease.buffer();
        owns(backend, &buffer.0)?;
        held.push(read(buffer));
        for m in swiglu_record(p, records.of(expert.lease.key())?)? {
            descriptors.push(matrix::record(buffer, m)?);
        }
        for (index, pick) in expert.picks.iter().enumerate() {
            let weight = expert.weights.get(index).copied().unwrap_or(1.0);
            picks.extend([id as u64, pick.row as u64, u64::from(weight.to_bits())]);
        }
    }
    if !supports(p.dtype, &descriptors, arithmetic) {
        return Err(Error::capability(VulkanError::Arithmetic));
    }
    if total == 0 {
        return backend.device.forward(Kernel::Matrix).map(|_| ());
    }
    let matrices = table(backend, descriptors.as_flattened())?;
    let picks = table(backend, &picks)?;

    project(
        backend, batch, p, arithmetic, &matrices, &picks, total, x, out, saved, &held,
    )
}

impl<Q: QuantFormat<Layout: Stored>> MoeRouted<Swiglu, Q> for Backend {
    type List = List;
    type Table = Table;
    fn list(
        &self,
        p: &SwigluParams,
        records: &impl Records<Q::Layout>,
        count: usize,
        experts: Vec<Lease<Self>>,
        known: Option<&Arc<Table>>,
    ) -> Result<List> {
        activation(p.dtype)?;
        let experts = check_list(records, count, experts)?;
        let mut identities = Vec::new();
        let mut words = Vec::new();
        for lease in &experts {
            identities.push(lease.as_ref().map(|l| l.buffer().0.id));
            if let Some(lease) = lease {
                owns(self, &lease.buffer().0)?;
                for m in swiglu_record(p, records.of(lease.key())?)? {
                    words.push(matrix::record(lease.buffer(), m)?);
                }
            } else {
                words.extend([[0; 8]; 3]);
            }
        }
        let old = known.filter(|v| {
            v.params == *p
                && v.identities == identities
                && v.words == words
                && owns(self, &v.matrices.0).is_ok()
        });
        let table = if let Some(old) = old {
            Arc::clone(old)
        } else {
            let matrices = table(self, words.as_flattened())?;
            Arc::new(Table {
                params: *p,
                identities,
                words,
                matrices,
            })
        };
        Ok(List {
            table,
            leases: experts.into_iter().flatten().collect(),
        })
    }

    fn table(list: &List) -> &Arc<Table> {
        &list.table
    }

    fn takes(&self, list: &List, arithmetic: &RecordArithmetic) -> bool {
        self.device.forward(Kernel::Matrix).is_ok()
            && self.device.forward(Kernel::Route).is_ok()
            && supports(list.table.params.dtype, &list.table.words, arithmetic)
    }

    fn moe_routed(
        &self,
        batch: &mut Batch,
        p: &SwigluParams,
        list: &Arc<List>,
        arithmetic: &RecordArithmetic,
        router: &RouterParams,
        picks: &Buffer,
        x: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        if list.table.params != *p || router.dtype != p.dtype || router.hidden != p.hidden {
            return Err(mismatch("resident route shape"));
        }
        if !<Self as MoeRouted<Swiglu, Q>>::takes(self, list, arithmetic) {
            return Err(Error::capability(VulkanError::Arithmetic));
        }
        let rows = check_routed::<Self>(router, list.table.identities.len(), picks, x, out)?;
        let total = rows
            .checked_mul(router.top)
            .ok_or_else(|| mismatch("pick count"))?;
        let ordered = self.alloc_unset(&TensorDesc::new(DType::U32, [total, 6]))?;
        let products = self.alloc_unset(&p.rows(total))?;
        let flag = self.alloc(&TensorDesc::new(DType::U32, [1]))?;
        let matrices = &list.table.matrices;
        let held: Vec<_> = list
            .leases
            .iter()
            .map(|lease| read(lease.buffer()))
            .collect();
        batch.atomically(|batch| {
            dispatch(
                self,
                batch,
                Kernel::Route,
                rows,
                4,
                &[write(&ordered), read(picks), read(matrices), write(&flag)],
                &[
                    0,
                    word(router.experts)?,
                    word(router.top)?,
                    u32::from(router.order == CombineOrder::ExpertId),
                ],
            )?;
            batch.check(Check::Index(flag.0, "invalid resident expert"));
            project(
                self,
                batch,
                p,
                arithmetic,
                matrices,
                &ordered,
                total,
                x,
                Some(&products),
                None,
                &held,
            )?;
            dispatch(
                self,
                batch,
                Kernel::Route,
                rows * p.hidden,
                6,
                &[write(out), read(&products), read(&ordered)],
                &[
                    activation(p.dtype)?,
                    word(p.hidden)?,
                    u32::from(!p.arithmetic.weighs()),
                    word(router.top)?,
                ],
            )?;
            batch.keep(Arc::clone(list));
            Ok(())
        })
    }
}
