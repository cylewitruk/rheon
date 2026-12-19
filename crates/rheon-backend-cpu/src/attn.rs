//! Rows of attention's caches, read on the host.

use std::ops::Range;

use rheon_layers::attn::CacheRows;

use crate::{Backend, Buffer, Uses, element::Element};

/// Rows of a cache buffer.
pub struct Segment {
    buffer: Buffer,
    start: usize,
    rows: usize,
}

/// The values of cached rows, in order.
pub fn read(t: Element, rows: &[Segment], width: usize) -> Vec<f32> {
    read_first(t, rows, width, usize::MAX)
}

/// The first `count` of `rows`, or all if there are fewer, each `width` values.
pub fn read_first(t: Element, rows: &[Segment], width: usize, count: usize) -> Vec<f32> {
    read_range(t, rows, width, 0..count)
}

/// Rows `range` of `rows`, indices among all of them, or those of them there are, each `width` values.
pub fn read_range(t: Element, rows: &[Segment], width: usize, range: Range<usize>) -> Vec<f32> {
    let size = t.dtype().size_bytes() * width;
    let mut out = Vec::new();
    let mut before = 0;
    for r in rows {
        if before >= range.end {
            break;
        }
        let end = before + r.rows;
        let (from, to) = (range.start.max(before), range.end.min(end));
        if from < to {
            let bytes = r.buffer.lock();
            let (from, to) = (r.start + from - before, r.start + to - before);
            t.extend(&bytes[from * size..to * size], &mut out);
        }
        before = end;
    }
    out
}

/// Rows `at` of `rows`, indices among all of them, in their order, each `width` values: ascending ones as [`read_rows`] reads them.
pub fn read_picked(t: Element, rows: &[Segment], width: usize, at: &[usize]) -> Vec<f32> {
    if at.is_sorted() {
        return read_rows(t, rows, width, at);
    }
    let mut order: Vec<usize> = (0..at.len()).collect();
    order.sort_unstable_by_key(|&i| at[i]);
    let sorted: Vec<usize> = order.iter().map(|&i| at[i]).collect();
    let read = read_rows(t, rows, width, &sorted);
    let mut out = vec![0.0; read.len()];
    for (row, &i) in read.chunks_exact(width).zip(&order) {
        out[i * width..(i + 1) * width].copy_from_slice(row);
    }
    out
}

/// Rows `at` of `rows`, ascending indices among all of them, each `width` values. Each segment is locked once, if it has one of them.
pub fn read_rows(t: Element, rows: &[Segment], width: usize, mut at: &[usize]) -> Vec<f32> {
    let size = t.dtype().size_bytes() * width;
    let mut out = Vec::with_capacity(at.len() * width);
    let mut before = 0;
    for segment in rows {
        let end = before + segment.rows;
        let (here, rest) = at.split_at(at.partition_point(|&a| a < end));
        if let Some(&first) = here.first() {
            let bytes = segment.buffer.lock();
            let mut decode = |run: Range<usize>| {
                let rows = segment.start + run.start - before..segment.start + run.end - before;
                t.extend(&bytes[rows.start * size..rows.end * size], &mut out);
            };
            // Runs of rows one after another, each decoded at once.
            let mut run = first..first;
            for &a in here {
                if a != run.end {
                    decode(run);
                    run = a..a;
                }
                run.end += 1;
            }
            decode(run);
        }
        if rest.is_empty() {
            break;
        }
        (at, before) = (rest, end);
    }
    out
}

/// The segments of `rows` that hold any, for a command that reads them: recorded in `uses`.
pub fn alias(rows: &[CacheRows<'_, Backend>], uses: &mut Uses) -> Vec<Segment> {
    rows.iter()
        .filter(|r| r.rows > 0)
        .map(|r| Segment {
            buffer: r.buffer.read_by(uses),
            start: r.start,
            rows: r.rows,
        })
        .collect()
}
