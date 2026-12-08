//! Lowering of the layer that guesses.

use rheon_core::{
    Backend, CacheRows, DType, DeviceBuffer as _, Error, QuantFormat, Result, TensorDesc,
    ir::{Bound, Mix, Stage, StepShape},
    lower::LowerCx,
    sequence::StepSequence,
};
use rheon_layers_base::ExactTerm;
use rheon_layers_residual::{Residual, Streams as _};
use rheon_mixers::Mixer;
use rheon_states::{Decided, Held, KeptPaired, Paired, State, States};

use super::{Decoder, KeptOf, StateOf};
use crate::{DraftJoin, Ends, ExpertPart, Feed, Model, TokenPart};

type Cx<'a, 'b, M, B> = LowerCx<'a, B, States<B, KeptOf<M, B>>>;

/// Records each sequence's pairs, as the step decided them in the waiting row's state `waiting`, in the first part's state `pairs`.
pub fn pair<B: Backend, S: State<B>>(
    cx: &mut LowerCx<'_, B, States<B, Paired<S>>>,
    waiting: u16,
    pairs: u16,
) -> Result<()> {
    let decided = cx.sequences.held(waiting)?;
    let decided = (decided.iter())
        .map(|held| {
            held.decided()
                .ok_or_else(|| Error::InvalidConfig("pairs that no stage decided".into()))
        })
        .collect::<Result<Vec<_>>>()?;
    let mut held = cx.sequences.held(pairs)?;
    for (held, decided) in held.iter_mut().zip(decided) {
        held.decide(decided)?;
    }
    Ok(())
}

/// The input of the layer that guesses: for each sequence, the row that waited, if one did, and the step's rows, each joined with the
/// embedding of the token after it. Decides how many pairs there are, and keeps the row that waits after the step, if one does. The
/// room's pairs after them are joined with an embedding of zeros: what they give isn't kept.
pub fn input<M: Model, B, E: ExpertPart<B, M::Quant>, T: ExactTerm<B>>(
    d: &Decoder<M, B, E, T>,
    stage: &Stage,
    cx: &mut Cx<'_, '_, M, B>,
) -> Result<()>
where
    B: Residual<M::Shortcut>,
    M::Mixer: Mixer<B, M::Quant>,
    M::Feed: Feed<B, M::Quant>,
    M::Tokens: TokenPart<B, M::Quant, StateOf<M, B>>,
    M::Ends: Ends<B, M::Quant>,
    M::Join: DraftJoin<B, M::Quant>,
{
    let (b, shortcut) = (&*d.backend, &d.loaded.shortcut);
    let (Some(draft), Some((_, guessing))) = (&d.loaded.draft, &d.guessing) else {
        return Err(Error::Unsupported("a layer that guesses"));
    };
    let waits = matches!(cx.shape(), StepShape::Prefill { .. });
    let tokens: Vec<_> = cx.sequences.iter().map(StepSequence::tokens).collect();
    let after = cx.values.buffer(stage.inputs[1])?;
    // A first prompt chunk of one token has none.
    let count = match after.byte_len() {
        0 => 0,
        len => TensorDesc::count_rows(DType::U32, 1, len)?,
    };
    let width = shortcut.streams(1).byte_len();
    let (t, hidden) = (shortcut.dtype(), shortcut.hidden());
    let mut held = cx.sequences.held(guessing.waiting)?;
    let waited = held.iter().map(Held::waiting).collect::<Result<Vec<_>>>()?;
    let rooms: Vec<_> = (tokens.iter().zip(&waited))
        .map(|(&rows, waited)| rows + usize::from(waited.is_some()))
        .collect();
    // A check has one sequence, whose count the host chose. Several decode one token each.
    let pairs: Vec<_> = match &rooms[..] {
        [_] => vec![count],
        _ => rooms.iter().map(|room| room - usize::from(waits)).collect(),
    };
    if pairs.iter().sum::<usize>() != count {
        return Err(Error::Shape(format!(
            "{count} tokens after the rows of {pairs:?} pairs"
        )));
    }
    let rows = cx.values.buffer(stage.inputs[0])?;
    // In a prompt chunk, each sequence's last kept row waits: of `pairs` after a row that waited, if one did, the row after them.
    let mut start = 0;
    for (((held, &own), &pairs), waited) in held.iter_mut().zip(&tokens).zip(&pairs).zip(&waited) {
        let row = held.decide(Decided { pairs, waits })?;
        if let (true, Some(row)) = (waits, row) {
            let kept = (pairs + 1).checked_sub(usize::from(waited.is_some()));
            let last = kept
                .filter(|&k| (1..=own).contains(&k))
                .map(|k| start + k - 1);
            let last = last.ok_or_else(|| Error::Shape(format!("{pairs} pairs of {own} rows")))?;
            let from = CacheRows {
                buffer: rows,
                start: last,
                rows: 1,
            };
            M::Join::copy_rows(b, cx.batch, width, &[from], row)?;
        }
        start += own;
    }
    let room: usize = rooms.iter().sum();
    // The rows, after the row that waited, where one did.
    let mut copied;
    let paired = if waited.iter().all(Option::is_none) {
        rows
    } else {
        let mut from = Vec::with_capacity(2 * rooms.len());
        let mut start = 0;
        for (&row, &own) in waited.iter().zip(&tokens) {
            from.extend(row.map(|buffer| CacheRows {
                buffer,
                start: 0,
                rows: 1,
            }));
            from.push(CacheRows {
                buffer: rows,
                start,
                rows: own,
            });
            start += own;
        }
        copied = b.alloc_unset(&shortcut.streams(room))?;
        M::Join::copy_rows(b, cx.batch, width, &from, &mut copied)?;
        &copied
    };
    drop(held);
    // The embeddings of the tokens after, each sequence's at its pairs, zeros after them.
    let row = |n| TensorDesc::new(t, [n, hidden]);
    let mut embedded = b.alloc_unset(&row(count))?;
    if count > 0 {
        let (params, weights) = &d.loaded.ends;
        M::Ends::embed(b, cx.batch, params, weights, after, &mut embedded)?;
    }
    let spread;
    let embedded = if count == room {
        &embedded
    } else {
        spread = spread_out::<B, M::Quant, M::Join>(b, cx.batch, row, &embedded, (&rooms, &pairs))?;
        &spread
    };
    let mut joined = b.alloc_unset(&shortcut.streams(room))?;
    let ((params, weights), terms) = (&draft.join, d.join_terms());
    M::Join::encode::<T>(
        b,
        cx.batch,
        params,
        (weights, &terms),
        paired,
        embedded,
        &mut joined,
    )?;
    cx.values.bind(stage.outputs[0], Bound::Buffer(joined))
}

/// Each sequence's rows of `embedded`, `pairs` of them, at the start of its room of `rooms`, zeros after them. Rows are `row(1)`;
/// `J` copies them.
fn spread_out<B: Backend, Q: QuantFormat, J: DraftJoin<B, Q>>(
    b: &B,
    batch: &mut B::Batch,
    row: impl Fn(usize) -> TensorDesc,
    embedded: &B::Buffer,
    (rooms, pairs): (&[usize], &[usize]),
) -> Result<B::Buffer> {
    let gap = (rooms.iter().zip(pairs))
        .map(|(room, pairs)| room - pairs)
        .max();
    let zeros = b.alloc(&row(gap.unwrap_or(0)))?;
    let mut from = Vec::with_capacity(2 * rooms.len());
    let mut start = 0;
    for (&room, &pairs) in rooms.iter().zip(pairs) {
        if pairs > 0 {
            from.push(CacheRows {
                buffer: embedded,
                start,
                rows: pairs,
            });
        }
        if room > pairs {
            from.push(CacheRows {
                buffer: &zeros,
                start: 0,
                rows: room - pairs,
            });
        }
        start += pairs;
    }
    let all = row(rooms.iter().sum());
    let mut out = b.alloc_unset(&all)?;
    J::copy_rows(
        b,
        batch,
        all.byte_len() / all.shape[0].max(1),
        &from,
        &mut out,
    )?;
    Ok(out)
}

/// What goes on of the first part of the layer that guesses: its streams, output and mix.
type Picked<B> = (<B as Backend>::Buffer, <B as Backend>::Buffer, Mix<B>);

/// The streams, output and mix of the first part of the layer that guesses, of each sequence's last kept pair alone: copied, or none if
/// they are all the rows already.
pub fn picked<M: Model, B, E: ExpertPart<B, M::Quant>, T: ExactTerm<B>>(
    d: &Decoder<M, B, E, T>,
    stage: &Stage,
    cx: &mut Cx<'_, '_, M, B>,
) -> Result<Option<Picked<B>>>
where
    B: Residual<M::Shortcut>,
    M::Mixer: Mixer<B, M::Quant>,
    M::Feed: Feed<B, M::Quant>,
    M::Tokens: TokenPart<B, M::Quant, StateOf<M, B>>,
    M::Ends: Ends<B, M::Quant>,
    M::Join: DraftJoin<B, M::Quant>,
{
    let Some(last) = last_pairs(stage, cx)? else {
        return Ok(None);
    };
    let b = &*d.backend;
    let v = &*cx.values;
    let mut pick = |buffer| gather::<B, M::Quant, M::Join>(b, cx.batch, buffer, &last);
    let (streams, output) = (v.buffer(stage.inputs[0])?, v.buffer(stage.inputs[1])?);
    let mix = match v.mix(stage.inputs[2])? {
        Mix::Unit => Mix::Unit,
        Mix::Buffers(buffers) => {
            Mix::Buffers(buffers.iter().map(&mut pick).collect::<Result<_>>()?)
        }
    };
    Ok(Some((pick(streams)?, pick(output)?, mix)))
}

/// The streams that the layer that guesses' last mix reads, when its first part is its only one: each sequence's last kept pair's alone,
/// copied, or none if they are all the rows already.
pub fn picked_streams<M: Model, B, E: ExpertPart<B, M::Quant>, T: ExactTerm<B>>(
    d: &Decoder<M, B, E, T>,
    stage: &Stage,
    cx: &mut Cx<'_, '_, M, B>,
) -> Result<Option<B::Buffer>>
where
    B: Residual<M::Shortcut>,
    M::Mixer: Mixer<B, M::Quant>,
    M::Feed: Feed<B, M::Quant>,
    M::Tokens: TokenPart<B, M::Quant, StateOf<M, B>>,
    M::Ends: Ends<B, M::Quant>,
    M::Join: DraftJoin<B, M::Quant>,
{
    let Some(last) = last_pairs(stage, cx)? else {
        return Ok(None);
    };
    let streams = cx.values.buffer(stage.inputs[0])?;
    gather::<B, M::Quant, M::Join>(&d.backend, cx.batch, streams, &last).map(Some)
}

/// Where each sequence's last kept pair is among the step's pairs, as the state that `stage` reads has them, and how many pairs there
/// are; none if they are all of them.
fn last_pairs<B: Backend, S: State<B>>(
    stage: &Stage,
    cx: &mut LowerCx<'_, B, States<B, Paired<S>>>,
) -> Result<Option<(Vec<usize>, usize)>> {
    let pairs = (stage.states.first())
        .ok_or_else(|| Error::InvalidConfig("pairs picked without their state".into()))?;
    let held = cx.sequences.held(pairs.state)?;
    let mut last = Vec::with_capacity(held.len());
    let mut room = 0;
    for held in &held {
        let span = held.span()?;
        let pair = held.decided().and_then(|d| d.pairs.checked_sub(1));
        let pair = pair.ok_or_else(|| Error::Shape("a guess after no pair".into()))?;
        last.push(room + pair);
        room += span.rows;
    }
    Ok((!last.iter().copied().eq(0..room)).then_some((last, room)))
}

/// Rows `last` of `buffer`, one of `room` rows, copied by `J`.
fn gather<B: Backend, Q: QuantFormat, J: DraftJoin<B, Q>>(
    b: &B,
    batch: &mut B::Batch,
    buffer: &B::Buffer,
    (last, room): &(Vec<usize>, usize),
) -> Result<B::Buffer> {
    let bytes = buffer.byte_len();
    let width = (bytes.checked_div(*room))
        .filter(|&w| w > 0 && w * room == bytes)
        .ok_or_else(|| Error::Shape(format!("{bytes} bytes of {room} pairs")))?;
    let from: Vec<_> = (last.iter())
        .map(|&start| CacheRows {
            buffer,
            start,
            rows: 1,
        })
        .collect();
    let mut out = b.alloc_unset(&TensorDesc::new(DType::U8, [last.len(), width]))?;
    J::copy_rows(b, batch, width, &from, &mut out)?;
    Ok(out)
}

/// The tokens after the pairs' rows of a step of `tokens` that keeps its first `kept`, after which `next` is read; without `next`,
/// its last kept row waits.
pub fn successors<M: Model, B, E: ExpertPart<B, M::Quant>, T: ExactTerm<B>>(
    d: &Decoder<M, B, E, T>,
    state: &States<B, KeptOf<M, B>>,
    tokens: &[u32],
    kept: usize,
    next: Option<u32>,
) -> Result<Vec<u32>>
where
    B: Backend,
    M::Mixer: Mixer<B, M::Quant>,
    M::Feed: Feed<B, M::Quant>,
    M::Tokens: TokenPart<B, M::Quant, StateOf<M, B>>,
    M::Ends: Ends<B, M::Quant>,
    M::Join: DraftJoin<B, M::Quant>,
{
    let Some((_, guessing)) = &d.guessing else {
        return Ok(tokens
            .get(..kept)
            .unwrap_or(tokens)
            .iter()
            .copied()
            .chain(next)
            .collect());
    };
    let waited = match state.kept(usize::from(guessing.waiting)) {
        Some(KeptPaired::Waiting(row)) => row.is_some(),
        _ => return Err(Error::InvalidConfig("a sequence of another model".into())),
    };
    if kept == 0 || kept > tokens.len() {
        return Err(Error::Shape(format!(
            "{kept} of {} tokens kept",
            tokens.len()
        )));
    }
    // A row that waited takes the step's first token; the step's first row takes its second.
    let from = usize::from(!waited);
    Ok(tokens[from.min(kept)..kept]
        .iter()
        .copied()
        .chain(next)
        .collect())
}
