//! A sequence's part of a step and the tensor it keeps, as an op runs it.

use std::ops::Range;

use rheon_layers::base::KeptTensor;

use crate::{Backend, Buffer, Uses};

/// As [`KeptTensor`] says, but for its first row's place.
pub struct Carried {
    pub rows: usize,
    pub kept: Buffer,
    pub slot: usize,
    pub next: Buffer,
    pub every_row: bool,
}

impl Carried {
    /// `s`, for a command that reads its kept tensor and writes its next: recorded in `uses`.
    pub fn new(s: &mut KeptTensor<'_, Backend>, uses: &mut Uses) -> Self {
        Self {
            rows: s.rows,
            kept: s.kept.read_by(uses),
            slot: s.slot,
            next: s.next.written_by(uses),
            every_row: s.every_row,
        }
    }

    /// Of a tensor `len` values long, those of the kept slot.
    pub const fn slot(&self, len: usize) -> Range<usize> {
        let start = self.slot * len;
        start..start + len
    }

    /// The tensors that the step writes, of `after`, which gives the one after the step's first `k` rows: after each row if every row's
    /// is written, else after them all (the kept one, if there are none).
    pub fn written<T: Clone>(&self, after: impl Fn(usize) -> Vec<T>) -> Vec<T> {
        if self.every_row {
            (1..=self.rows).flat_map(after).collect()
        } else {
            after(self.rows)
        }
    }
}
