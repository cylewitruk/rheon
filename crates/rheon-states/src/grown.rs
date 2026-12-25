use std::{fmt, sync::Arc};

use rheon_core::{
    Backend, BufferId, CacheRows, DeviceBuffer as _, Error, Frozen, Result, TensorDesc,
};
use rheon_layers::base::CopyRows;

use crate::RowTensor;

/// Failures reserving or appending rows of a sequence.
#[derive(Debug, thiserror::Error)]
pub enum GrowthError {
    /// The rounded capacity overflows.
    #[error("room for {rows} rows")]
    Room {
        /// Number of rows.
        rows: usize,
    },
    /// The row width in bytes overflows.
    #[error("rows of {tensor:?}")]
    Width {
        /// Tensor index.
        tensor: RowTensor,
    },
    /// The combined allocation overflows.
    #[error("{kept} and {rows} rows")]
    Rows {
        /// Kept.
        kept: usize,
        /// Number of rows.
        rows: usize,
    },
    /// The backend could not use the reserved space.
    #[error("a new memory for {capacity} rows without room for {rows} after {kept}")]
    Reservation {
        /// Kept.
        kept: usize,
        /// Number of rows.
        rows: usize,
        /// Available capacity.
        capacity: usize,
    },
    /// The rows belong to a different tensor or set of buffers.
    #[error(
        "a step of other rows: {actual_tensor:?} {actual:?}, expected {expected_tensor:?} {expected:?}"
    )]
    Source {
        /// Tensor the step was staged against.
        expected_tensor: RowTensor,
        /// Tensor supplied for recording.
        actual_tensor: RowTensor,
        /// Required value.
        expected: Vec<(BufferId, usize, usize)>,
        /// Observed value.
        actual: Vec<(BufferId, usize, usize)>,
    },
}

/// Rows that a new memory has room for at least, and that its room is a multiple of.
const ROOM: usize = 256;

/// Rows of one tensor, which steps add to. Where the backend [puts buffers behind each other](Backend::alloc_after), they're all in one
/// memory, and only moved when it's full, or another has taken the room. Elsewhere each step's are in a buffer of their own.
pub struct Grown<B: Backend> {
    tensor: RowTensor,
    parts: Vec<Part<B>>,
    /// Rows that the memory of the last part has room for.
    room: usize,
}

/// Rows next to each other, which nobody writes any more.
struct Part<B: Backend> {
    buffer: Arc<Frozen<B::Buffer>>,
    /// The first one kept.
    start: usize,
    rows: usize,
}

impl<B: Backend> Clone for Part<B> {
    fn clone(&self) -> Self {
        Self {
            buffer: Arc::clone(&self.buffer),
            start: self.start,
            rows: self.rows,
        }
    }
}

impl<B: Backend> Clone for Grown<B> {
    fn clone(&self) -> Self {
        Self {
            tensor: self.tensor,
            parts: self.parts.clone(),
            room: self.room,
        }
    }
}

impl<B: Backend> fmt::Debug for Grown<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Grown")
            .field("tensor", &self.tensor)
            .field("rows", &self.rows())
            .field("parts", &self.parts.len())
            .finish_non_exhaustive()
    }
}

/// What a step adds to [`Grown`] rows.
pub struct GrownStep<B: Backend> {
    next: B::Buffer,
    /// Where the kept rows are copied to, if they are.
    moved: Option<B::Buffer>,
    /// Whether that has been recorded.
    recorded: bool,
    room: usize,
    /// What the step adds to.
    from: Source,
    /// How many rows it adds, and in which buffer.
    rows: usize,
    staged: BufferId,
}

/// Tells rows from others: what they're of, their buffers, and which of their rows.
#[derive(PartialEq, Eq)]
struct Source {
    tensor: RowTensor,
    parts: Vec<(BufferId, usize, usize)>,
}

impl<B: Backend> fmt::Debug for GrownStep<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GrownStep")
            .field("moves", &self.moved.is_some())
            .finish_non_exhaustive()
    }
}

/// How many rows a new memory for `rows` has room for.
fn room_for(rows: usize) -> Result<usize> {
    let room = rows.checked_add(rows / 4);
    let room = room.and_then(|room| room.max(1).checked_next_multiple_of(ROOM));
    room.ok_or_else(|| Error::mismatch(GrowthError::Room { rows }))
}

impl<B: Backend> Grown<B> {
    /// No rows.
    pub const fn new(tensor: RowTensor) -> Self {
        Self {
            tensor,
            parts: Vec::new(),
            room: 0,
        }
    }

    /// Number of rows.
    pub fn rows(&self) -> usize {
        self.parts.iter().map(|part| part.rows).sum()
    }

    /// Rows that the memory of the last rows has room for; 0 where each step's rows are in a buffer of their own.
    pub const fn room(&self) -> usize {
        self.room
    }

    /// The rows, oldest first.
    pub fn cached(&self) -> Vec<CacheRows<'_, B>> {
        let parts = self.parts.iter();
        let parts = parts.map(|part| CacheRows {
            buffer: &**part.buffer,
            start: part.start,
            rows: part.rows,
        });
        parts.collect()
    }

    /// Keeps the last `rows` rows. The others' bytes stay until the rows move.
    pub fn keep_last(&mut self, rows: usize) {
        let mut dropped = self.rows().saturating_sub(rows);
        self.parts.retain_mut(|part| {
            let some = dropped.min(part.rows);
            dropped -= some;
            part.start += some;
            part.rows -= some;
            part.rows > 0
        });
    }

    fn source(&self) -> Source {
        let parts = self.parts.iter();
        let parts = parts.map(|part| (part.buffer.id(), part.start, part.rows));
        Source {
            tensor: self.tensor,
            parts: parts.collect(),
        }
    }

    /// Bytes of a row. Fails if there are too many.
    fn row_bytes(&self) -> Result<usize> {
        let RowTensor { dtype, width } = self.tensor;
        let bytes = width.checked_mul(dtype.size_bytes());
        bytes.ok_or_else(|| {
            Error::mismatch(GrowthError::Width {
                tensor: self.tensor,
            })
        })
    }

    fn desc(&self, rows: usize) -> TensorDesc {
        TensorDesc::new(self.tensor.dtype, [rows, self.tensor.width])
    }

    /// Room for `rows` more rows.
    pub fn stage(&self, backend: &B, rows: usize) -> Result<GrownStep<B>> {
        let (next, row, kept) = (self.desc(rows), self.row_bytes()?, self.rows());
        let step = |next: B::Buffer, moved, room| GrownStep {
            staged: next.id(),
            next,
            moved,
            recorded: false,
            room,
            from: self.source(),
            rows,
        };
        let aligned = |align: usize| row > 0 && row.is_multiple_of(align);
        if rows == 0 || !backend.row_align().is_some_and(aligned) {
            return Ok(step(backend.alloc(&next)?, None, 0));
        }
        let too_many = || Error::mismatch(GrowthError::Rows { kept, rows });
        let wanted = room_for(kept.checked_add(rows).ok_or_else(too_many)?)?;
        // A memory much larger than that is given up. What isn't kept may be behind what is.
        if let ([all], true) = (&self.parts[..], self.room / 2 <= wanted)
            && (all.start + all.rows) * row == all.buffer.byte_len()
            && let Some(next) = backend.alloc_after(&all.buffer, &next)?
        {
            return Ok(step(next, None, self.room));
        }
        let behind = |rows| row.checked_mul(wanted - rows).ok_or_else(too_many);
        if kept == 0 {
            let next = backend.alloc_with_room(&next, behind(rows)?)?;
            return Ok(step(next, None, wanted));
        }
        let moved = backend.alloc_with_room(&self.desc(kept), behind(kept)?)?;
        let next = backend.alloc_after(&moved, &next)?;
        let next = next.ok_or_else(|| {
            Error::contract(GrowthError::Reservation {
                kept,
                rows,
                capacity: wanted,
            })
        })?;
        Ok(step(next, Some(moved), wanted))
    }

    /// Adds the first `accepted` rows of a step that was [staged](Self::stage) from these.
    ///
    /// # Panics
    ///
    /// If it wasn't, if it hasn't as many rows, or if any are added of one that isn't [settled](GrownStep::is_settled), or whose buffer was
    /// exchanged for another.
    pub fn publish(&mut self, backend: &B, step: GrownStep<B>, accepted: usize) {
        assert!(step.from == self.source(), "a step of other rows");
        assert!(accepted <= step.rows, "{accepted} rows of {}", step.rows);
        if accepted == 0 {
            return;
        }
        assert!(step.is_settled(), "a step that isn't settled");
        assert!(
            step.next.id() == step.staged,
            "a step whose buffer was exchanged"
        );
        let row = self.row_bytes().expect("checked when it was staged");
        if let Some(moved) = step.moved {
            let rows = self.rows();
            self.parts.clear();
            self.parts.push(Part {
                buffer: Arc::new(frozen(backend, moved, rows * row)),
                start: 0,
                rows,
            });
        }
        self.room = step.room;
        let before = match &self.parts[..] {
            [] => None,
            [.., last] => Some(&*last.buffer),
        };
        match backend.freeze(before, step.next, accepted * row) {
            Ok(all) => {
                let last = self.parts.pop();
                let (start, rows) = last.map_or((0, 0), |last| (last.start, last.rows));
                self.parts.push(Part {
                    buffer: Arc::new(all),
                    start,
                    rows: rows + accepted,
                });
            }
            // They're in a buffer of their own.
            Err(next) => self.parts.push(Part {
                buffer: Arc::new(Frozen::new(next).expect("it's settled")),
                start: 0,
                rows: accepted,
            }),
        }
    }
}

/// The whole buffer, frozen.
fn frozen<B: Backend>(backend: &B, buffer: B::Buffer, bytes: usize) -> Frozen<B::Buffer> {
    let all = backend.freeze(None, buffer, bytes);
    all.or_else(Frozen::new).expect("it's settled")
}

impl<B: Backend> GrownStep<B> {
    /// Records the move of `kept` rows, which the step was staged from, if they move: before the step's rows are read with them. Returns
    /// them, oldest first, and where the step's rows are written.
    pub fn record<'a>(
        &'a mut self,
        kept: &'a Grown<B>,
        backend: &B,
        batch: &mut B::Batch,
    ) -> Result<(Vec<CacheRows<'a, B>>, &'a mut B::Buffer)> {
        let actual = kept.source();
        if self.from != actual {
            return Err(Error::contract(GrowthError::Source {
                expected_tensor: self.from.tensor,
                actual_tensor: actual.tensor,
                expected: self.from.parts.clone(),
                actual: actual.parts,
            }));
        }
        if let Some(moved) = &mut self.moved {
            backend.move_rows(batch, kept.row_bytes()?, &kept.cached(), moved)?;
        }
        self.recorded = true;
        let rows = match &self.moved {
            Some(moved) => vec![CacheRows {
                buffer: moved,
                start: 0,
                rows: kept.rows(),
            }],
            None => kept.cached(),
        };
        Ok((rows, &mut self.next))
    }

    /// Where the step's rows are written.
    pub const fn next(&self) -> &B::Buffer {
        &self.next
    }

    /// The step's rows copied into a buffer of their own, encoded into `batch`, as a step that reads them as this one's readers do,
    /// from the rows it was staged from where they are: whatever publishing this step then does to its memory.
    pub fn freeze(&self, backend: &B, batch: &mut B::Batch) -> Result<Self>
    where
        B: CopyRows,
    {
        let mut next = backend.alloc_unset(&TensorDesc::new(
            self.from.tensor.dtype,
            [self.rows, self.from.tensor.width],
        ))?;
        if self.rows > 0 {
            let width = self.from.tensor.width * self.from.tensor.dtype.size_bytes();
            let from = [CacheRows {
                buffer: &self.next,
                start: 0,
                rows: self.rows,
            }];
            backend.copy_rows(batch, width, &from, &mut next)?;
        }
        Ok(Self {
            staged: next.id(),
            next,
            moved: None,
            recorded: true,
            room: 0,
            from: Source {
                tensor: self.from.tensor,
                parts: self.from.parts.clone(),
            },
            rows: self.rows,
        })
    }

    /// `kept`, which the step was staged from, as the step's readers see it: where it moved, once that is recorded; else where it is.
    pub fn kept<'a>(&'a self, kept: &'a Grown<B>) -> Vec<CacheRows<'a, B>> {
        match (&self.moved, self.recorded) {
            (Some(moved), true) => vec![CacheRows {
                buffer: moved,
                start: 0,
                rows: kept.rows(),
            }],
            _ => kept.cached(),
        }
    }

    /// Whether the kept rows move.
    pub const fn moves(&self) -> bool {
        self.moved.is_some()
    }

    /// Whether the move has been [recorded](Self::record), or there is none.
    pub const fn is_recorded(&self) -> bool {
        self.recorded || self.moved.is_none()
    }

    /// Whether that is so, and nothing uses the step's buffers any more. Otherwise none of its rows may be kept.
    pub fn is_settled(&self) -> bool {
        let mut buffers = self.buffers().into_iter().flatten();
        self.is_recorded() && !buffers.any(B::Buffer::in_use)
    }

    /// The buffers that the step writes.
    pub const fn buffers(&self) -> [Option<&B::Buffer>; 2] {
        [Some(&self.next), self.moved.as_ref()]
    }
}
