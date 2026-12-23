//! Records of another reader, kept in host memory.

use std::{
    borrow::Cow,
    collections::HashMap,
    ops::Range,
    sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError},
};

use rheon_core::{Error, ExpertKey, Result};

use crate::{AccessError, Reader};

/// Reads experts' records through `R`, and keeps them in host memory, at most `budget` bytes of them: the one read longest ago
/// goes first. A record is read whole on a miss, once for all who ask for it then, and its parts and their places come from memory
/// after. One larger than the budget isn't kept: what is asked of it is read from `R` as it is asked.
///
/// Between a store of device memory and a reader from disk, it serves the experts that the device has given up again without the
/// disk.
pub struct Hosted<R> {
    reader: R,
    budget: usize,
    held: Mutex<Held>,
    /// Told when a record that was being read is kept, or isn't.
    read: Condvar,
    /// Whether a record is given up as soon as it is kept, as if others had pushed it out.
    #[cfg(test)]
    forget: std::sync::atomic::AtomicBool,
}

/// The records kept, each with when it was read last; those being read, each with where its record goes for those who wait for
/// it, kept or not; and the bytes kept.
#[derive(Default)]
struct Held {
    records: HashMap<ExpertKey, (Record, u64)>,
    reading: HashMap<ExpertKey, Read>,
    bytes: usize,
    clock: u64,
    /// Times a reader has waited for another.
    #[cfg(test)]
    waits: usize,
}

/// What a read under way knows: where the record's parts are, once it does, and the record, once it has it.
type Read = Arc<Mutex<Known>>;

#[derive(Default)]
struct Known {
    places: Option<Vec<Range<usize>>>,
    record: Option<Record>,
}

/// A record: where its parts are, and their bytes.
struct Kept {
    places: Vec<Range<usize>>,
    parts: Vec<Box<[u8]>>,
}

type Record = Arc<Kept>;

impl Kept {
    fn bytes(&self) -> usize {
        self.parts.iter().map(|part| part.len()).sum()
    }
}

/// Ends a read of a record, kept or not: those who wait for it take its record, or ask again if it has none.
struct Reading<'a, R>(&'a Hosted<R>, ExpertKey, Read);

impl<R> Drop for Reading<'_, R> {
    fn drop(&mut self) {
        self.0.lock().reading.remove(&self.1);
        self.0.read.notify_all();
    }
}

impl<R> Hosted<R> {
    fn lock(&self) -> MutexGuard<'_, Held> {
        self.held.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Bytes of the records it keeps.
    pub fn held_bytes(&self) -> usize {
        self.lock().bytes
    }
}

impl<R: Reader> Hosted<R> {
    /// Keeps at most `budget` bytes of `reader`'s records.
    pub fn new(reader: R, budget: usize) -> Self {
        Self {
            reader,
            budget,
            held: Mutex::default(),
            read: Condvar::new(),
            #[cfg(test)]
            forget: std::sync::atomic::AtomicBool::new(false),
        }
    }

    /// `key`'s record if it is kept, or once another reader of it has read it, kept or not since; else the right to read it.
    fn kept(&self, key: ExpertKey) -> Result<Record, Reading<'_, R>> {
        let mut held = self.lock();
        let mut waited: Option<Read> = None;
        loop {
            if let Some(record) = waited.as_ref().and_then(|read| {
                read.lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .record
                    .clone()
            }) {
                return Ok(record);
            }
            held.clock += 1;
            let clock = held.clock;
            if let Some((record, used)) = held.records.get_mut(&key) {
                *used = clock;
                return Ok(Arc::clone(record));
            }
            let Some(read) = held.reading.get(&key) else {
                let read = Read::default();
                held.reading.insert(key, Arc::clone(&read));
                return Err(Reading(self, key, read));
            };
            waited = Some(Arc::clone(read));
            #[cfg(test)]
            {
                held.waits += 1;
            }
            held = self.read.wait(held).unwrap_or_else(PoisonError::into_inner);
        }
    }

    /// `key`'s record, kept, or read whole and kept; `None` if it is larger than the budget.
    fn record(&self, key: ExpertKey) -> Result<Option<Record>> {
        // A read under way is joined before the reader is asked anything: its record is the answer.
        let reading = match self.kept(key) {
            Ok(record) => return Ok(Some(record)),
            Err(reading) => reading,
        };
        let places = self.reader.parts(key)?;
        if places.iter().map(ExactSizeIterator::len).sum::<usize>() > self.budget {
            return Ok(None);
        }
        reading
            .2
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .places = Some(places.clone());
        let parts = places
            .iter()
            .enumerate()
            .map(|(part, range)| {
                let mut bytes = vec![0; range.len()].into_boxed_slice();
                self.reader.read_into(key, part, 0, &mut bytes)?;
                Ok(bytes)
            })
            .collect::<Result<_>>()?;
        let record = Arc::new(Kept { places, parts });
        let size = record.bytes();
        reading
            .2
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .record = Some(Arc::clone(&record));
        let mut held = self.lock();
        while held.bytes + size > self.budget {
            held.drop_oldest();
        }
        held.clock += 1;
        let clock = held.clock;
        held.records.insert(key, (Arc::clone(&record), clock));
        held.bytes += size;
        #[cfg(test)]
        if self.forget.load(std::sync::atomic::Ordering::SeqCst) {
            held.drop_oldest();
        }
        drop(held);
        drop(reading);
        Ok(Some(record))
    }
}

impl Held {
    /// Drops the record read longest ago.
    fn drop_oldest(&mut self) {
        let oldest = self.records.iter().min_by_key(|(_, (_, used))| *used);
        if let Some(key) = oldest.map(|(key, _)| *key)
            && let Some((record, _)) = self.records.remove(&key)
        {
            self.bytes -= record.bytes();
        }
    }
}

impl<R: Reader> Reader for Hosted<R> {
    fn size(&self) -> usize {
        self.reader.size()
    }

    fn has(&self, key: ExpertKey) -> bool {
        self.reader.has(key)
    }

    /// A kept record's places, or those of one being read, from memory; else the reader's.
    fn parts(&self, key: ExpertKey) -> Result<Vec<Range<usize>>> {
        let known = {
            let held = self.lock();
            match (held.records.get(&key), held.reading.get(&key)) {
                (Some((record, _)), _) => Some(record.places.clone()),
                (None, Some(read)) => read
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .places
                    .clone(),
                (None, None) => None,
            }
        };
        known.map_or_else(|| self.reader.parts(key), Ok)
    }

    fn read(&self, key: ExpertKey, part: usize) -> Result<Cow<'_, [u8]>> {
        let Some(record) = self.record(key)? else {
            return self.reader.read(key, part);
        };
        let bytes = record.parts.get(part).ok_or_else(|| no_part(key, part))?;
        Ok(Cow::Owned(bytes.to_vec()))
    }

    fn read_into(&self, key: ExpertKey, part: usize, at: usize, to: &mut [u8]) -> Result<()> {
        let Some(record) = self.record(key)? else {
            return self.reader.read_into(key, part, at, to);
        };
        let bytes = record.parts.get(part).ok_or_else(|| no_part(key, part))?;
        let piece = at.checked_add(to.len()).and_then(|end| bytes.get(at..end));
        let piece = piece.ok_or_else(|| {
            Error::mismatch(AccessError::Bounds {
                key,
                part,
                at,
                bytes: to.len(),
                held: bytes.len(),
                placed: record.places.get(part).map(ExactSizeIterator::len),
            })
        })?;
        to.copy_from_slice(piece);
        Ok(())
    }
}

fn no_part(key: ExpertKey, part: usize) -> Error {
    Error::request(AccessError::Part { key, part })
}

#[cfg(test)]
mod tests {
    use std::{
        borrow::Cow,
        ops::Range,
        sync::{
            Condvar, Mutex, PoisonError,
            atomic::{AtomicBool, AtomicUsize, Ordering},
        },
        thread,
        time::{Duration, Instant},
    };

    use rheon_core::{DType, DenseLayout, Error, ExpertKey, RecordLayout, Result};

    use super::Hosted;
    use crate::{AccessError, MemoryReader, Reader};

    /// Holds reads until it opens, and tells how many have come to it.
    #[derive(Default)]
    struct Gate {
        /// Reads that came, and whether it is open.
        state: Mutex<(usize, bool)>,
        changed: Condvar,
    }

    impl Gate {
        fn pass(&self) {
            let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            state.0 += 1;
            self.changed.notify_all();
            while !state.1 {
                state = self
                    .changed
                    .wait(state)
                    .unwrap_or_else(PoisonError::into_inner);
            }
        }

        fn set(&self, open: bool) {
            self.state.lock().unwrap_or_else(PoisonError::into_inner).1 = open;
            self.changed.notify_all();
        }

        fn wait_for(&self, reads: usize) {
            let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            while state.0 < reads {
                state = self
                    .changed
                    .wait(state)
                    .unwrap_or_else(PoisonError::into_inner);
            }
        }
    }

    /// A reader that counts the bytes read from it, in all and of each expert; whose places can fail; whose next read can panic;
    /// and whose reads pass a gate.
    struct Counted {
        reader: MemoryReader,
        bytes: AtomicUsize,
        of: [AtomicUsize; 3],
        no_places: AtomicBool,
        panics: AtomicBool,
        gate: Gate,
    }

    impl Reader for Counted {
        fn size(&self) -> usize {
            self.reader.size()
        }

        fn parts(&self, key: ExpertKey) -> Result<Vec<Range<usize>>> {
            if self.no_places.load(Ordering::SeqCst) {
                return Err(Error::request(AccessError::Missing { key }));
            }
            self.reader.parts(key)
        }

        fn read(&self, key: ExpertKey, part: usize) -> Result<Cow<'_, [u8]>> {
            self.gate.pass();
            assert!(
                !self.panics.swap(false, Ordering::SeqCst),
                "a read that panics"
            );
            let bytes = self.reader.read(key, part)?;
            self.bytes.fetch_add(bytes.len(), Ordering::SeqCst);
            self.of[usize::from(key.expert)].fetch_add(bytes.len(), Ordering::SeqCst);
            Ok(bytes)
        }

        /// From what [`read`](Self::read) gives, without asking for places again.
        fn read_into(&self, key: ExpertKey, part: usize, at: usize, to: &mut [u8]) -> Result<()> {
            let bytes = self.read(key, part)?;
            let piece = bytes.get(at..at + to.len()).ok_or_else(|| {
                Error::mismatch(AccessError::Bounds {
                    key,
                    part,
                    at,
                    bytes: to.len(),
                    held: bytes.len(),
                    placed: None,
                })
            })?;
            to.copy_from_slice(piece);
            Ok(())
        }
    }

    /// Three experts of a layer, each two parts of 8 and 4 bytes, holding their number throughout; reads pass at once.
    fn reader() -> Counted {
        let layout = RecordLayout::new([
            (2, 1, DenseLayout::Plain(DType::F32)),
            (1, 1, DenseLayout::Plain(DType::F32)),
        ])
        .unwrap();
        let mut reader = MemoryReader::new();
        let records = (0..3_u8).map(|e| (u16::from(e), vec![e; layout.size()]));
        reader.add(0, &layout, records).unwrap();
        let counted = Counted {
            reader,
            bytes: AtomicUsize::new(0),
            of: Default::default(),
            no_places: AtomicBool::new(false),
            panics: AtomicBool::new(false),
            gate: Gate::default(),
        };
        counted.gate.set(true);
        counted
    }

    const fn key(expert: u16) -> ExpertKey {
        ExpertKey { layer: 0, expert }
    }

    /// Reads part 0 of `expert`, checks it, and returns how many bytes the reader below read meanwhile, by anyone.
    fn read(hosted: &Hosted<Counted>, expert: u16) -> usize {
        let before = hosted.reader.bytes.load(Ordering::SeqCst);
        let mut to = [0; 8];
        hosted.read_into(key(expert), 0, 0, &mut to).unwrap();
        assert_eq!(to, [u8::try_from(expert).unwrap(); 8]);
        hosted.reader.bytes.load(Ordering::SeqCst) - before
    }

    /// Waits until readers have waited for others `waits` times in all. If they don't within seconds, opens the gate, so that
    /// those it holds finish, and fails.
    fn waited(hosted: &Hosted<Counted>, waits: usize) {
        let deadline = Instant::now() + Duration::from_secs(5);
        while hosted.lock().waits < waits {
            if Instant::now() > deadline {
                hosted.reader.gate.set(true);
                panic!("fewer than {waits} readers waited for another");
            }
            thread::yield_now();
        }
    }

    #[test]
    fn records_kept_are_read_again_from_memory() {
        let hosted = Hosted::new(reader(), 24);
        assert_eq!([read(&hosted, 0), read(&hosted, 1)], [12, 12]);
        assert_eq!([read(&hosted, 0), read(&hosted, 1)], [0, 0]);
        assert_eq!(hosted.held_bytes(), 24);
        // A third pushes out the one read longest ago.
        assert_eq!(read(&hosted, 2), 12);
        assert_eq!([read(&hosted, 1), read(&hosted, 0)], [0, 12]);
        assert_eq!(hosted.held_bytes(), 24);
    }

    #[test]
    fn parts_and_pieces_are_the_readers() {
        let (hosted, plain) = (Hosted::new(reader(), 100), reader());
        for expert in 0..3 {
            for part in 0..2 {
                assert_eq!(
                    hosted.read(key(expert), part).unwrap(),
                    plain.read(key(expert), part).unwrap()
                );
            }
            let mut to = [9; 3];
            hosted.read_into(key(expert), 0, 5, &mut to).unwrap();
            assert_eq!(to, [u8::try_from(expert).unwrap(); 3]);
            assert!(hosted.read_into(key(expert), 1, 2, &mut to).is_err());
        }
        assert!(hosted.read(key(0), 2).is_err());
        assert!(hosted.read(key(7), 0).is_err());
        assert_eq!(
            (hosted.size(), hosted.parts(key(1)).unwrap()),
            (plain.size(), plain.parts(key(1)).unwrap())
        );
    }

    /// What is asked of a record larger than the budget is read as it is asked: a whole fill, part by part, reads it once.
    #[test]
    fn a_record_larger_than_the_budget_is_read_as_it_is_asked() {
        let hosted = Hosted::new(reader(), 11);
        assert_eq!([read(&hosted, 0), read(&hosted, 0)], [8, 8]);
        let before = hosted.reader.bytes.load(Ordering::SeqCst);
        let (mut a, mut b) = ([0; 8], [0; 4]);
        hosted.read_into(key(1), 0, 0, &mut a).unwrap();
        hosted.read_into(key(1), 1, 0, &mut b).unwrap();
        assert_eq!(hosted.reader.bytes.load(Ordering::SeqCst) - before, 12);
        assert_eq!(hosted.held_bytes(), 0);
    }

    /// A kept record's places come from memory, also when the reader can't tell them any more.
    #[test]
    fn kept_records_need_nothing_of_the_reader() {
        let hosted = Hosted::new(reader(), 100);
        read(&hosted, 0);
        hosted.reader.no_places.store(true, Ordering::SeqCst);
        assert_eq!(
            hosted.parts(key(0)).unwrap(),
            reader().parts(key(0)).unwrap()
        );
        assert_eq!(read(&hosted, 0), 0);
        assert!(hosted.parts(key(1)).is_err());
    }

    /// Readers that miss one record while another reads it wait for that read, and read nothing themselves.
    #[test]
    fn misses_of_one_record_while_it_is_read_read_it_once() {
        let hosted = Hosted::new(reader(), 100);
        hosted.reader.gate.set(false);
        thread::scope(|scope| {
            let first = scope.spawn(|| read(&hosted, 2));
            hosted.reader.gate.wait_for(1);
            let others: Vec<_> = (0..3).map(|_| scope.spawn(|| read(&hosted, 2))).collect();
            waited(&hosted, 3);
            hosted.reader.gate.set(true);
            first.join().unwrap();
            for other in others {
                other.join().unwrap();
            }
        });
        assert_eq!(hosted.reader.of[2].load(Ordering::SeqCst), 12);
    }

    /// A read under way is joined before the reader is asked anything: one that can't tell the record's places any more still
    /// gets the record.
    #[test]
    fn a_read_under_way_is_joined_before_the_reader_is_asked() {
        let hosted = Hosted::new(reader(), 100);
        hosted.reader.gate.set(false);
        thread::scope(|scope| {
            let first = scope.spawn(|| read(&hosted, 1));
            hosted.reader.gate.wait_for(1);
            hosted.reader.no_places.store(true, Ordering::SeqCst);
            let second = scope.spawn(|| read(&hosted, 1));
            waited(&hosted, 1);
            hosted.reader.gate.set(true);
            first.join().unwrap();
            second.join().unwrap();
        });
        assert_eq!(hosted.reader.of[1].load(Ordering::SeqCst), 12);
    }

    /// A read that panics leaves nothing behind: one that waited for it reads the record then.
    #[test]
    fn a_reader_that_panics_lets_a_waiting_one_read() {
        let hosted = Hosted::new(reader(), 100);
        hosted.reader.gate.set(false);
        hosted.reader.panics.store(true, Ordering::SeqCst);
        thread::scope(|scope| {
            let first = scope.spawn(|| read(&hosted, 1));
            hosted.reader.gate.wait_for(1);
            let second = scope.spawn(|| read(&hosted, 1));
            waited(&hosted, 1);
            hosted.reader.gate.set(true);
            assert!(first.join().is_err());
            second.join().unwrap();
        });
        assert_eq!(hosted.reader.of[1].load(Ordering::SeqCst), 12);
        assert_eq!(read(&hosted, 1), 0);
    }

    /// One that waits for a record takes the record read for it, also when it isn't kept by the time it wakes.
    #[test]
    fn waiters_take_the_record_read_for_them() {
        let hosted = Hosted::new(reader(), 100);
        hosted.forget.store(true, Ordering::SeqCst);
        hosted.reader.gate.set(false);
        thread::scope(|scope| {
            let first = scope.spawn(|| read(&hosted, 0));
            hosted.reader.gate.wait_for(1);
            let second = scope.spawn(|| read(&hosted, 0));
            waited(&hosted, 1);
            hosted.reader.gate.set(true);
            first.join().unwrap();
            second.join().unwrap();
        });
        assert_eq!(hosted.held_bytes(), 0);
        assert_eq!(hosted.reader.of[0].load(Ordering::SeqCst), 12);
    }
}
