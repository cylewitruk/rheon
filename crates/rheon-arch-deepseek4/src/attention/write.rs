//! What a layer writes of a step: its window's rows, and, at a source, the entries and index keys of the groups its rows complete.

use rheon_core::{
    Backend, BlockEncoding, CacheRows, DType, Error, Minifloat, QuantFormat, Result, ScaleRule,
    TensorDesc, WeightArithmetic,
};
use rheon_layers::{
    attn::{Channels, Pairs, PoolGated, PoolParams, Rotate, RotateParams, Span, SumFrom},
    base::{BiasedLinear, CopyRows, NormParams, Product, RmsNormOnce, RoundBlocks},
};
use rheon_mixers::KeysCx;
use rheon_states::{Held, Pooled, RowTensor, Rows, starts};

/// Updating the sliding window and compressed rows.
#[derive(Debug, thiserror::Error)]
pub enum WriteError {
    /// The retained state tensors differ from the writer's.
    #[error("a state of {got:?} for {want:?}")]
    Tensors {
        /// Observed value.
        got: Vec<RowTensor>,
        /// Required value.
        want: Vec<RowTensor>,
    },
    /// A compressed group source needs gates.
    #[error("a source of groups without gates")]
    Gate,
    /// The held group size differs from the writer's.
    #[error("groups of {block} rows for {ratio}")]
    Ratio {
        /// Block size.
        block: usize,
        /// Rows per compressed group.
        ratio: usize,
    },
    /// Each result requires its own destination.
    #[error("{destinations} tensors for {produced}")]
    TensorsCount {
        /// Destination tensors.
        destinations: usize,
        /// Produced tensors.
        produced: usize,
    },
    /// A row writer cannot compress multiple rows.
    #[error("groups of {ratio} rows, written a row each")]
    Rows {
        /// Rows per compressed group.
        ratio: usize,
    },
}

/// Inputs of FP8 products, and the window's rows: E4M3 in blocks of 32, a power of two above each block's largest.
pub fn fp8_rows() -> Result<BlockEncoding> {
    BlockEncoding::new(
        Minifloat::E4M3,
        32,
        Minifloat::E8M0,
        1e-4,
        ScaleRule::PowerUp,
    )
}

/// The index's queries and keys: E2M1 in blocks of 32, a power of two above each block's largest.
pub fn fp4_keys() -> Result<BlockEncoding> {
    BlockEncoding::new(
        Minifloat::E2M1,
        32,
        Minifloat::E8M0,
        6.0 * 2f32.powi(-126),
        ScaleRule::PowerUp,
    )
}

/// Compressed entries: E2M1 in blocks of 16, each block's largest over 6 rounded to E4M3.
pub fn fp4_entries() -> Result<BlockEncoding> {
    BlockEncoding::new(
        Minifloat::E2M1,
        16,
        Minifloat::E4M3,
        6.0 * 2f32.powi(-9),
        ScaleRule::Nearest,
    )
}

/// The sizes a layer's writes take.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WriteParams {
    /// Activation type, `T`.
    pub dtype: DType,
    /// Width of a row of the layer's input.
    pub hidden: usize,
    /// Width of the one key-value head.
    pub head: usize,
    /// Its last channels, which turn.
    pub rope: usize,
    /// Width of an index key.
    pub key: usize,
    /// Rows of each group that compresses into an entry: 1 or more.
    pub ratio: usize,
    /// Of the norms.
    pub eps: f32,
}

impl WriteParams {
    fn norm(&self, width: usize) -> NormParams {
        NormParams {
            dtype: self.dtype,
            width,
            eps: self.eps,
        }
    }

    /// Turning the last `rope` channels of rows `dim` wide, adjacent pairs, their places `stride` apart.
    fn turn(&self, dim: usize, stride: usize) -> RotateParams {
        RotateParams {
            dtype: self.dtype,
            heads: 1,
            dim,
            rotated: self.rope,
            stride,
            channels: Channels::Last,
            pairs: Pairs::Adjacent,
        }
    }
}

/// Refuses a state whose tensors aren't `want`, before anything is encoded.
fn check_tensors(got: &[RowTensor], want: &[RowTensor]) -> Result<()> {
    if got == want {
        Ok(())
    } else {
        Err(Error::contract(WriteError::Tensors {
            got: got.to_vec(),
            want: want.to_vec(),
        }))
    }
}

impl WriteParams {
    /// Rows of `width` values of `T`.
    const fn rows(&self, width: usize) -> RowTensor {
        RowTensor {
            dtype: self.dtype,
            width,
        }
    }

    /// The tensors of a source's entries and index keys.
    fn made(&self) -> [RowTensor; 2] {
        [self.rows(self.head), self.rows(self.key)]
    }
}

/// What makes a layer's window rows.
pub struct WindowWeights<M, B: Backend> {
    /// `[head, hidden]`.
    pub wkv: Product<M, B>,
    /// The norm's weight, `f32` `[head]`.
    pub norm: B::Buffer,
}

/// What makes a source's entries and index keys.
pub struct SourceWeights<M, B: Backend> {
    /// `[head, hidden]`, `bf16`; at a ratio above 1, its products are `f32`.
    pub wkv: M,
    /// `[head, hidden]`, `bf16`, products `f32`: the gates of each group's rows; none at a ratio of 1.
    pub wgate: Option<M>,
    /// The entries' norm, `f32` `[head]`.
    pub norm: B::Buffer,
    /// The index keys' matrix, `[key, head]`, `bf16`.
    pub wk: M,
    /// Their norm, `f32` `[key]`.
    pub k_norm: B::Buffer,
}

/// The backend's operations that the writes take.
pub trait WriteOps<Q: QuantFormat>:
    BiasedLinear<Q> + RmsNormOnce + Rotate + RoundBlocks + PoolGated + CopyRows
{
}

impl<B, Q: QuantFormat> WriteOps<Q> for B where
    B: BiasedLinear<Q> + RmsNormOnce + Rotate + RoundBlocks + PoolGated + CopyRows
{
}

/// Writes each sequence's window rows of its step, from the step's rows `x`: `RMSNorm(wkv · x)`, its last channels turned at each
/// row's place by `frequencies`, rounded to FP8 in blocks. Gives the rows of all sequences.
pub fn window<B: WriteOps<Q>, Q: QuantFormat>(
    b: &B,
    batch: &mut B::Batch,
    params: &WriteParams,
    (weights, frequencies): (&WindowWeights<B::Matrix, B>, &B::Buffer),
    x: &B::Buffer,
    held: &mut [Held<'_, B, Rows>],
) -> Result<B::Buffer> {
    for held in held.iter() {
        check_tensors(&held.params.tensors, &[params.rows(params.head)])?;
    }
    let t = params.dtype;
    let rows: usize = held.iter().map(|h| h.at.rows).sum();
    let desc = TensorDesc::new(t, [rows, params.head]);
    let mut kv = b.alloc_unset(&desc)?;
    weights
        .wkv
        .encode::<Q>(b, batch, t, WeightArithmetic::Stored, x, &mut kv)?;
    let mut normed = b.alloc_unset(&desc)?;
    b.rms_norm_once(
        batch,
        &params.norm(params.head),
        Some(&weights.norm),
        &kv,
        &mut normed,
    )?;
    let mut turned = b.alloc_unset(&desc)?;
    b.rotate(
        batch,
        &params.turn(params.head, 1),
        frequencies,
        &KeysCx::<B>::spans(held, 0),
        &normed,
        &mut turned,
    )?;
    let mut window = b.alloc_unset(&desc)?;
    b.round_blocks(batch, t, &fp8_rows()?, &turned, &mut window)?;
    let first = starts(held);
    for (held, start) in held.iter_mut().zip(first) {
        let rows = held.at.rows;
        let mut to = held.write(b, batch)?;
        keep(
            b,
            batch,
            &mut to,
            &[(&window, params.head, t)],
            (start, rows),
        )?;
    }
    Ok(window)
}

/// The entries and index keys of `latent`, the normed latents of `spans`' groups, each group at its first row's place (its place
/// times `stride`): the entries turned and rounded to FP4 in blocks of 16; the keys `RMSNorm(wk · latent)`, turned and rounded to
/// FP4 in blocks of 32.
fn entries_and_keys<B: WriteOps<Q>, Q: QuantFormat>(
    b: &B,
    batch: &mut B::Batch,
    params: &WriteParams,
    (weights, frequencies): (&SourceWeights<B::Matrix, B>, &B::Buffer),
    latent: &B::Buffer,
    (spans, stride): (&[Span], usize),
) -> Result<(B::Buffer, B::Buffer)> {
    let t = params.dtype;
    let count: usize = spans.iter().map(|s| s.rows).sum();
    let (rows, keyed) = (
        TensorDesc::new(t, [count, params.head]),
        TensorDesc::new(t, [count, params.key]),
    );
    let mut projected = b.alloc_unset(&keyed)?;
    b.matmul(
        batch,
        t,
        WeightArithmetic::Stored,
        &weights.wk,
        latent,
        &mut projected,
    )?;
    let mut normed = b.alloc_unset(&keyed)?;
    b.rms_norm_once(
        batch,
        &params.norm(params.key),
        Some(&weights.k_norm),
        &projected,
        &mut normed,
    )?;
    let mut turned = b.alloc_unset(&keyed)?;
    b.rotate(
        batch,
        &params.turn(params.key, stride),
        frequencies,
        spans,
        &normed,
        &mut turned,
    )?;
    let mut keys = b.alloc_unset(&keyed)?;
    b.round_blocks(batch, t, &fp4_keys()?, &turned, &mut keys)?;
    let mut turned = b.alloc_unset(&rows)?;
    b.rotate(
        batch,
        &params.turn(params.head, stride),
        frequencies,
        spans,
        latent,
        &mut turned,
    )?;
    let mut entries = b.alloc_unset(&rows)?;
    b.round_blocks(batch, t, &fp4_entries()?, &turned, &mut entries)?;
    Ok((entries, keys))
}

/// At a source of a ratio above 1: writes each sequence's step rows of `kv` and gate projections of `x` (`f32`), and the entries and
/// index keys of the groups that they complete with the kept rows of the unfinished group: the gated softmax of each group's rows,
/// rounded to `T`, normed, then as [`entries_and_keys`]. Gives the entries and keys of all sequences, none if no group completes.
pub fn compress_pooled<B: WriteOps<Q>, Q: QuantFormat>(
    b: &B,
    batch: &mut B::Batch,
    params: &WriteParams,
    (weights, frequencies): (&SourceWeights<B::Matrix, B>, &B::Buffer),
    x: &B::Buffer,
    held: &mut [Held<'_, B, Pooled>],
) -> Result<Option<(B::Buffer, B::Buffer)>> {
    let wgate = (weights.wgate.as_ref()).ok_or_else(|| Error::contract(WriteError::Gate))?;
    let raw = RowTensor {
        dtype: DType::F32,
        width: params.head,
    };
    for held in held.iter() {
        let p = held.params;
        if p.block() != params.ratio {
            return Err(Error::contract(WriteError::Ratio {
                block: p.block(),
                ratio: params.ratio,
            }));
        }
        check_tensors(p.raw(), &[raw, raw])?;
        check_tensors(p.pooled(), &params.made())?;
    }
    let rows: usize = held.iter().map(|h| h.at.rows).sum();
    let wide = TensorDesc::new(DType::F32, [rows, params.head]);
    let (mut kv, mut gates) = (b.alloc_unset(&wide)?, b.alloc_unset(&wide)?);
    let (t, stored) = (params.dtype, WeightArithmetic::Stored);
    b.matmul_wide(batch, t, stored, &weights.wkv, x, &mut kv)?;
    b.matmul_wide(batch, t, stored, wgate, x, &mut gates)?;
    let made = match pooled(b, batch, params, &weights.norm, held, (&kv, &gates))? {
        Some((latent, spans)) => {
            let latent = (&latent, (spans.as_slice(), params.ratio));
            Some(entries_and_keys::<B, Q>(
                b,
                batch,
                params,
                (weights, frequencies),
                latent.0,
                latent.1,
            )?)
        }
        None => None,
    };
    let first = starts(held);
    let mut done = 0;
    for (held, start) in held.iter_mut().zip(first) {
        let (rows, completed) = (held.at.rows, held.completed());
        let (mut raw, groups) = held.write_each(b, batch)?;
        keep(
            b,
            batch,
            &mut raw,
            &[
                (&kv, params.head, DType::F32),
                (&gates, params.head, DType::F32),
            ],
            (start, rows),
        )?;
        if let (Some((entries, keys)), Some(mut groups)) = (&made, groups) {
            let made = [(entries, params.head, t), (keys, params.key, t)];
            keep(b, batch, &mut groups, &made, (done, completed))?;
            done += completed;
        }
    }
    Ok(made)
}

/// The normed latents of the groups that `held`'s steps complete: each the gated softmax of its rows, the kept rows of the unfinished
/// group then the step's of `kv` and `gates` (`f32`), rounded to `T`; and their spans, a group's place its first row's. None if no
/// step completes one.
fn pooled<B: WriteOps<Q>, Q: QuantFormat>(
    b: &B,
    batch: &mut B::Batch,
    params: &WriteParams,
    norm: &B::Buffer,
    held: &[Held<'_, B, Pooled>],
    (kv, gates): (&B::Buffer, &B::Buffer),
) -> Result<Option<(B::Buffer, Vec<Span>)>> {
    let blocks: usize = held.iter().map(Held::completed).sum();
    if blocks == 0 {
        return Ok(None);
    }
    let (mut values, mut scores, mut spans) = (Vec::new(), Vec::new(), Vec::new());
    for (held, start) in held.iter().zip(starts(held)) {
        if held.completed() == 0 {
            continue;
        }
        let rows = held.completed() * params.ratio - held.at.start % params.ratio;
        values.extend(held.unfinished_of(0)?);
        values.push(CacheRows {
            buffer: kv,
            start,
            rows,
        });
        scores.extend(held.unfinished_of(1)?);
        scores.push(CacheRows {
            buffer: gates,
            start,
            rows,
        });
        spans.push(Span {
            start: held.first_completed(),
            rows: held.completed(),
        });
    }
    let width = params.head * DType::F32.size_bytes();
    let grouped = TensorDesc::new(DType::F32, [blocks * params.ratio, params.head]);
    let (mut grouped_values, mut grouped_gates) =
        (b.alloc_unset(&grouped)?, b.alloc_unset(&grouped)?);
    b.copy_rows(batch, width, &values, &mut grouped_values)?;
    b.copy_rows(batch, width, &scores, &mut grouped_gates)?;
    let pool = PoolParams {
        dtype: params.dtype,
        inputs: DType::F32,
        width: params.head,
        block: params.ratio,
        from: SumFrom::Positive,
    };
    let latent = TensorDesc::new(params.dtype, [blocks, params.head]);
    let mut made = b.alloc_unset(&latent)?;
    b.pool_gated(
        batch,
        &pool,
        &grouped_values,
        &grouped_gates,
        None,
        &mut made,
    )?;
    let mut normed = b.alloc_unset(&latent)?;
    b.rms_norm_once(
        batch,
        &params.norm(params.head),
        Some(norm),
        &made,
        &mut normed,
    )?;
    Ok(Some((normed, spans)))
}

/// Writes `rows` rows of each of `made` from `start` on, each `(buffer, width, dtype)`, into the tensors `to` of a state, in order.
fn keep<B: CopyRows>(
    b: &B,
    batch: &mut B::Batch,
    to: &mut [&mut B::Buffer],
    made: &[(&B::Buffer, usize, DType)],
    (start, rows): (usize, usize),
) -> Result<()> {
    if to.len() != made.len() {
        return Err(Error::contract(WriteError::TensorsCount {
            destinations: to.len(),
            produced: made.len(),
        }));
    }
    for (to, &(buffer, width, dtype)) in to.iter_mut().zip(made) {
        b.copy_rows(
            batch,
            width * dtype.size_bytes(),
            &[CacheRows {
                buffer,
                start,
                rows,
            }],
            to,
        )?;
    }
    Ok(())
}

/// At a source of a ratio of 1: writes each sequence's entries and index keys of its step's rows, each row a group: the latent
/// `RMSNorm(wkv · x)`, then as [`entries_and_keys`]. Gives the entries and keys of all sequences.
pub fn compress_rows<B: WriteOps<Q>, Q: QuantFormat>(
    b: &B,
    batch: &mut B::Batch,
    params: &WriteParams,
    (weights, frequencies): (&SourceWeights<B::Matrix, B>, &B::Buffer),
    x: &B::Buffer,
    held: &mut [Held<'_, B, Rows>],
) -> Result<(B::Buffer, B::Buffer)> {
    if params.ratio != 1 {
        return Err(Error::contract(WriteError::Rows {
            ratio: params.ratio,
        }));
    }
    for held in held.iter() {
        check_tensors(&held.params.tensors, &params.made())?;
    }
    let rows: usize = held.iter().map(|h| h.at.rows).sum();
    let desc = TensorDesc::new(params.dtype, [rows, params.head]);
    let mut projected = b.alloc_unset(&desc)?;
    b.matmul(
        batch,
        params.dtype,
        WeightArithmetic::Stored,
        &weights.wkv,
        x,
        &mut projected,
    )?;
    let mut latent = b.alloc_unset(&desc)?;
    b.rms_norm_once(
        batch,
        &params.norm(params.head),
        Some(&weights.norm),
        &projected,
        &mut latent,
    )?;
    let spans = KeysCx::<B>::spans(held, 0);
    let (entries, keys) = entries_and_keys::<B, Q>(
        b,
        batch,
        params,
        (weights, frequencies),
        &latent,
        (&spans, 1),
    )?;
    let t = params.dtype;
    let first = starts(held);
    for (held, start) in held.iter_mut().zip(first) {
        let rows = held.at.rows;
        let mut to = held.write(b, batch)?;
        let made = [(&entries, params.head, t), (&keys, params.key, t)];
        keep(b, batch, &mut to, &made, (start, rows))?;
    }
    Ok((entries, keys))
}
