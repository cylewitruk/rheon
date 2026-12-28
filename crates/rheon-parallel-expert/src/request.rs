//! What a rank asks another for: some of a layer's experts, on some rows.
//!
//! A request is the layer, the rows, how each matrix's products are calculated, each pick's row, expert and weight in expert order,
//! then the rows' values, from a 16-byte boundary. Its reply is each pick's output row, in the request's order.

use std::{
    thread,
    time::{Duration, Instant},
};

use rheon_core::{
    Backend, Completion as _, Error, ExpertStore, Guesses, PickId, Picks, Priority,
    RecordArithmetic, RequestScope, Result, WeightArithmetic,
};
use rheon_layers::moe::{ExpertRows, request};

/// Bytes before the choices: the layer, the rows, the picks, and how many choices of arithmetic follow.
const HEAD: usize = 12;
/// Bytes of a pick: its row, its expert and its weight's bits.
const PICK: usize = 10;

/// A request, as [`pack`] wrote it.
#[derive(Debug)]
pub struct Asked<'a> {
    /// The layer.
    pub layer: u16,
    /// How each matrix's products are calculated.
    pub arithmetic: RecordArithmetic,
    /// The picks, in expert order, numbered in that order.
    pub picks: Picks,
    /// The rows' values.
    pub x: &'a [u8],
}

const fn code(choice: WeightArithmetic) -> u8 {
    match choice {
        WeightArithmetic::Stored => 0,
        WeightArithmetic::Rounded => 1,
        WeightArithmetic::Fused => 2,
    }
}

const fn choice(code: u8) -> Option<WeightArithmetic> {
    Some(match code {
        0 => WeightArithmetic::Stored,
        1 => WeightArithmetic::Rounded,
        2 => WeightArithmetic::Fused,
        _ => return None,
    })
}

/// Where a request's picks and its rows begin.
fn offsets(choices: usize, picks: usize) -> Option<(usize, usize)> {
    let listed = HEAD.checked_add(choices)?;
    let end = picks.checked_mul(PICK)?.checked_add(listed)?;
    Some((listed, end.checked_next_multiple_of(16)?))
}

/// A request for `picks` (each a pick of a route, its expert and its weight, in expert order) of `layer`'s experts, on the rows `x`.
pub fn pack(layer: u16, arithmetic: &RecordArithmetic, picks: &Picks, x: &[u8]) -> Option<Vec<u8>> {
    let mut bytes = vec![0; packed_len(arithmetic, picks.picks.len(), x.len())?];
    pack_into(&mut bytes, layer, arithmetic, picks, x)?;
    Some(bytes)
}

/// The bytes of a request of `picks` picks on `x` bytes of rows.
pub fn packed_len(arithmetic: &RecordArithmetic, picks: usize, x: usize) -> Option<usize> {
    let (_, at) = offsets(arithmetic.choices().len(), picks)?;
    at.checked_add(x)
}

/// As [`pack`], into `bytes`, which must be as long as [`packed_len`] says.
pub fn pack_into(
    bytes: &mut [u8],
    layer: u16,
    arithmetic: &RecordArithmetic,
    picks: &Picks,
    x: &[u8],
) -> Option<()> {
    pack_rows(bytes, layer, arithmetic, picks, x.len(), |into| {
        into.copy_from_slice(x);
    })
}

/// Writes the request's metadata and fills its rows directly.
pub fn pack_rows(
    bytes: &mut [u8],
    layer: u16,
    arithmetic: &RecordArithmetic,
    picks: &Picks,
    row_bytes: usize,
    fill: impl FnOnce(&mut [u8]),
) -> Option<()> {
    picks.check_weights().ok()?;
    let (rows, weights) = (picks.rows, &picks.weights);
    let picks = &picks.picks;
    let choices = arithmetic.choices();
    let (listed, at) = offsets(choices.len(), picks.len())?;
    if bytes.len() != at.checked_add(row_bytes)? {
        return None;
    }
    bytes[..at].fill(0);
    bytes[0..2].copy_from_slice(&layer.to_le_bytes());
    bytes[2..6].copy_from_slice(&u32::try_from(rows).ok()?.to_le_bytes());
    bytes[6..10].copy_from_slice(&u32::try_from(picks.len()).ok()?.to_le_bytes());
    bytes[10..12].copy_from_slice(&u16::try_from(choices.len()).ok()?.to_le_bytes());
    for (to, choice) in bytes[HEAD..listed].iter_mut().zip(choices) {
        *to = code(*choice);
    }
    let (chunks, _) = bytes[listed..].as_chunks_mut::<PICK>();
    for (at, (to, (pick, expert))) in chunks.iter_mut().zip(picks).enumerate() {
        let weight = weights.get(at).copied().unwrap_or(1.0);
        to[..4].copy_from_slice(&u32::try_from(pick.row).ok()?.to_le_bytes());
        to[4..6].copy_from_slice(&expert.to_le_bytes());
        to[6..].copy_from_slice(&weight.to_bits().to_le_bytes());
    }
    fill(&mut bytes[at..]);
    Some(())
}

/// The request in `bytes`, if it is one.
pub fn unpack(bytes: &[u8]) -> Option<Asked<'_>> {
    let word = |at: usize| Some(u32::from_le_bytes(bytes.get(at..at + 4)?.try_into().ok()?));
    let layer = u16::from_le_bytes(bytes.get(0..2)?.try_into().ok()?);
    let (rows, count) = (
        usize::try_from(word(2)?).ok()?,
        usize::try_from(word(6)?).ok()?,
    );
    let choices = usize::from(u16::from_le_bytes(bytes.get(10..12)?.try_into().ok()?));
    let (listed, at) = offsets(choices, count)?;
    let arithmetic = (bytes.get(HEAD..listed)?.iter())
        .map(|&code| choice(code))
        .collect::<Option<Vec<_>>>()?;
    let (chunks, _) = bytes
        .get(listed..listed + count * PICK)?
        .as_chunks::<PICK>();
    let picks = chunks.iter().enumerate().map(|(position, pick)| {
        let row = usize::try_from(u32::from_le_bytes(pick[..4].try_into().ok()?)).ok()?;
        let expert = u16::from_le_bytes(pick[4..6].try_into().ok()?);
        let weight = f32::from_bits(u32::from_le_bytes(pick[6..].try_into().ok()?));
        // A pick's place in its row means nothing here: they only have to differ.
        Some(((PickId { row, position }, expert), weight))
    });
    let (picks, weights) = picks.collect::<Option<(Vec<_>, Vec<_>)>>()?;
    Some(Asked {
        layer,
        arithmetic: RecordArithmetic::from(arithmetic),
        picks: Picks {
            rows,
            picks,
            weights,
        },
        x: bytes.get(at..)?,
    })
}

/// The experts of `picks` from `store`, as [`experts`]; if guesses pin the room they need, without the guesses.
pub fn needed<B: Backend>(
    store: &impl ExpertStore<B>,
    guesses: &impl Guesses,
    layer: u16,
    picks: &Picks,
) -> Result<Vec<ExpertRows<B>>> {
    // Its attempts are one request, to a store that records, retried if it guesses.
    let _scope = RequestScope::open(guesses.on());
    match experts(store, layer, picks) {
        Err(Error::Pinned(_)) if guesses.on() => {
            // The guesses go, and no new ones come until the next layer asks; a guess being read still holds its room until its
            // read ends, which is waited for.
            guesses.let_go();
            let until = Instant::now() + PINNED_PATIENCE;
            loop {
                match experts(store, layer, picks) {
                    Err(Error::Pinned(_)) if Instant::now() < until => thread::yield_now(),
                    asked => return asked,
                }
            }
        }
        asked => asked,
    }
}

/// How many `experts` there are, and of them, just after they were asked for, how many were loaded, and how many were loading
/// still, though `guesses` held a guess of them. A read that ends in between counts as loaded; a guess let go of to make room, as
/// not guessed.
pub fn counted<B: Backend>(
    experts: &[ExpertRows<B>],
    guesses: &impl Guesses,
) -> (usize, usize, usize) {
    let (ready, late) = experts.iter().fold((0, 0), |(ready, late), rows| {
        match rows.lease.loaded().poll() {
            Some(Ok(())) => (ready + 1, late),
            Some(Err(_)) => (ready, late),
            None => (ready, late + usize::from(guesses.holds(rows.lease.key()))),
        }
    });
    (experts.len(), ready, late)
}

/// How long a request that guesses pin waits for their reads to end.
const PINNED_PATIENCE: Duration = Duration::from_secs(5);

/// The experts of `picks` from `store`, by expert, so that their outputs are in the order both ranks number them.
pub fn experts<B: Backend>(
    store: &impl ExpertStore<B>,
    layer: u16,
    picks: &Picks,
) -> Result<Vec<ExpertRows<B>>> {
    let mut experts = request(store, layer, picks, Priority::Demand)?;
    experts.sort_unstable_by_key(|rows| rows.lease.key().expert);
    Ok(experts)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn requests_read_back_with_every_choice() {
        // A choice past the 255th, so the count takes two bytes.
        let mut choices = vec![WeightArithmetic::Stored; 300];
        choices[..4].copy_from_slice(&[
            WeightArithmetic::Rounded,
            WeightArithmetic::Stored,
            WeightArithmetic::Fused,
            WeightArithmetic::Rounded,
        ]);
        choices[299] = WeightArithmetic::Fused;
        let arithmetic = RecordArithmetic::from(choices);
        let pick = |row, position| PickId { row, position };
        let picks = Picks {
            rows: 2,
            picks: vec![(pick(0, 1), 2), (pick(1, 0), 2), (pick(1, 3), 7)],
            weights: vec![0.25, -1.5, f32::MIN_POSITIVE],
        };
        let x: Vec<u8> = (0..24).collect();
        let bytes = pack(5, &arithmetic, &picks, &x).unwrap();
        let asked = unpack(&bytes).unwrap();
        assert_eq!(
            (asked.layer, &asked.arithmetic, asked.x),
            (5, &arithmetic, &x[..])
        );
        assert_eq!(asked.picks.rows, 2);
        let read: Vec<_> = asked.picks.picks.iter().map(|(p, e)| (*e, p.row)).collect();
        assert_eq!(read, [(2, 0), (2, 1), (7, 1)]);
        let weights: Vec<u32> = asked.picks.weights.iter().map(|w| w.to_bits()).collect();
        assert_eq!(
            weights,
            picks
                .weights
                .iter()
                .map(|w| w.to_bits())
                .collect::<Vec<_>>()
        );
        assert!(unpack(&bytes[..12]).is_none());
    }
}
