//! Reading a piece of a shard as whole blocks: straight into its
//! place when that place, offset and length are aligned, otherwise the enclosing blocks through a buffer of the reading thread's.
//! A shard whose alignments are unknown, or that refuses such reads, is read as asked.

use std::{
    alloc::{self, Layout},
    cell::RefCell,
    cmp,
    fs::File,
    io, iter,
    os::unix::fs::FileExt,
    path::Path,
    ptr::NonNull,
    slice,
    sync::atomic::{AtomicBool, AtomicU64, Ordering},
};

use serde::Serialize;

/// Whether `Disks` reads whole blocks: where the engine measured them faster,
/// on Apple silicon. Elsewhere, Linux's direct reads included, shards are read as asked until a host there measures them.
pub const ON: bool = cfg!(all(target_os = "macos", target_arch = "aarch64"));

/// The most bytes one read through the buffer asks for, before rounding to the offset alignment.
const WINDOW: u64 = 1 << 20;

/// Positioned reads.
pub trait At {
    /// Reads into `to` from `offset`; how many bytes it read, which may be fewer.
    fn read_at(&self, to: &mut [u8], offset: u64) -> io::Result<usize>;
}

impl At for File {
    fn read_at(&self, to: &mut [u8], offset: u64) -> io::Result<usize> {
        FileExt::read_at(self, to, offset)
    }
}

/// What reads of whole blocks need: the alignment of memory, and of file offsets and lengths.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Alignment {
    /// Of the address read into.
    pub memory: usize,
    /// Of the file offset and the length.
    pub offset: u64,
}

impl Alignment {
    /// Both alignments, if they are usable: powers of two.
    pub fn new(memory: usize, offset: u64) -> Option<Self> {
        (memory.is_power_of_two() && offset.is_power_of_two()).then_some(Self { memory, offset })
    }

    fn holds(self, to: &[u8], start: u64) -> bool {
        to.as_ptr().addr().is_multiple_of(self.memory)
            && start.is_multiple_of(self.offset)
            && (to.len() as u64).is_multiple_of(self.offset)
    }
}

/// One shard: the descriptor its header was read through, and the one, with its alignments, that whole blocks are read through.
pub struct Shard<F> {
    buffered: F,
    direct: Option<(F, Alignment)>,
    /// The file's length.
    len: u64,
    /// Whether a read refused whole blocks.
    refused: AtomicBool,
}

/// Reads made, by how, and bytes asked for and read.
#[derive(Debug, Default)]
pub struct Counts {
    straight: AtomicU64,
    buffer: AtomicU64,
    buffered: AtomicU64,
    asked: AtomicU64,
    read: AtomicU64,
    failed: AtomicU64,
}

/// Reads made, by how, and bytes asked for and read: what [`Disks::reads`](crate::Disks::reads) reports.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct Reads {
    /// Reads of whole blocks straight into the slot.
    pub straight: u64,
    /// Reads of whole blocks into the buffer.
    pub buffer: u64,
    /// Reads of exactly the bytes asked for: on a shard without whole-block reads, or the rest of a piece after a short read.
    pub buffered: u64,
    /// Bytes asked for.
    pub asked: u64,
    /// Bytes read, rounding included.
    pub read: u64,
    /// Pieces whose read failed here, each read again from another source where one holds it.
    pub failed: u64,
}

impl iter::Sum for Reads {
    fn sum<I: Iterator<Item = Self>>(reads: I) -> Self {
        reads.fold(Self::default(), |all, one| Self {
            straight: all.straight + one.straight,
            buffer: all.buffer + one.buffer,
            buffered: all.buffered + one.buffered,
            asked: all.asked + one.asked,
            read: all.read + one.read,
            failed: all.failed + one.failed,
        })
    }
}

impl Counts {
    /// What they are now.
    pub fn reads(&self) -> Reads {
        let load = |count: &AtomicU64| count.load(Ordering::Relaxed);
        Reads {
            straight: load(&self.straight),
            buffer: load(&self.buffer),
            buffered: load(&self.buffered),
            asked: load(&self.asked),
            read: load(&self.read),
            failed: load(&self.failed),
        }
    }

    /// Counts a piece whose read failed.
    pub fn failed(&self) {
        Self::add(&self.failed, 1);
    }

    fn add(count: &AtomicU64, n: u64) {
        count.fetch_add(n, Ordering::Relaxed);
    }
}

thread_local! {
    static BUFFER: RefCell<Buffer> = const { RefCell::new(Buffer::new()) };
}

impl<F: At> Shard<F> {
    /// A shard of `len` bytes, read through `buffered`, and through `direct` in whole blocks of its alignments if given.
    pub const fn new(buffered: F, direct: Option<(F, Alignment)>, len: u64) -> Self {
        Self {
            buffered,
            direct,
            len,
            refused: AtomicBool::new(false),
        }
    }

    /// Reads `to.len()` bytes from `start` into `to`, through this thread's buffer if it needs one.
    pub fn read(&self, start: u64, to: &mut [u8], counts: &Counts) -> io::Result<()> {
        BUFFER.with_borrow_mut(|buffer| self.read_with(start, to, counts, buffer))
    }

    /// The same, through `buffer`.
    pub fn read_with(
        &self,
        start: u64,
        to: &mut [u8],
        counts: &Counts,
        buffer: &mut Buffer,
    ) -> io::Result<()> {
        if to.is_empty() {
            return Ok(());
        }
        Counts::add(&counts.asked, to.len() as u64);
        let direct = (self.direct.as_ref()).filter(|_| !self.refused.load(Ordering::Relaxed));
        let covered = match direct {
            None => 0,
            Some((file, alignment)) if alignment.holds(to, start) => self
                .whole(file, to, start, &counts.straight, counts)?
                .unwrap_or(0),
            Some((file, alignment)) => self.through(file, *alignment, start, to, counts, buffer)?,
        };
        self.rest(start + covered as u64, &mut to[covered..], counts)
    }

    /// One read of whole blocks into `to` from `at`, counted under `path`: how many bytes it read, or none if the shard refused it,
    /// which it then never asks again.
    fn whole(
        &self,
        file: &F,
        to: &mut [u8],
        at: u64,
        path: &AtomicU64,
        counts: &Counts,
    ) -> io::Result<Option<usize>> {
        match once(file, to, at) {
            Err(error) if error.raw_os_error() == Some(libc::EINVAL) => {
                self.refused.store(true, Ordering::Relaxed);
                Ok(None)
            }
            Err(error) => Err(error),
            Ok(n) => {
                Counts::add(path, 1);
                Counts::add(&counts.read, n as u64);
                Ok(Some(n))
            }
        }
    }

    /// Reads the blocks enclosing the piece into `buffer`, a window at a time, and copies the piece's bytes into place, until a
    /// read comes back short or is refused: how many of the piece's bytes, from its start, it placed.
    fn through(
        &self,
        file: &F,
        alignment: Alignment,
        start: u64,
        to: &mut [u8],
        counts: &Counts,
        buffer: &mut Buffer,
    ) -> io::Result<usize> {
        let end = start + to.len() as u64;
        let first = start - start % alignment.offset;
        let last = end.div_ceil(alignment.offset) * alignment.offset;
        let window = WINDOW.div_ceil(alignment.offset) * alignment.offset;
        let blocks = buffer.get(
            usize::try_from(cmp::min(window, last - first)).map_err(io::Error::other)?,
            alignment.memory,
        );
        #[expect(
            clippy::cast_possible_truncation,
            reason = "offsets within the piece or window"
        )]
        let place = |offset: u64, base: u64| (offset - base) as usize;
        let mut at = first;
        while at < last {
            let until = cmp::min(at + window, last);
            let window = &mut blocks[..place(until, at)];
            let Some(n) = self.whole(file, window, at, &counts.buffer, counts)? else {
                return Ok(place(cmp::max(at, start), start));
            };
            let (from, upto) = (cmp::max(at, start), cmp::min(until, end));
            let got = cmp::min(at + n as u64, upto).max(from);
            to[place(from, start)..place(got, start)]
                .copy_from_slice(&blocks[place(from, at)..place(got, at)]);
            if got < upto {
                return Ok(place(got, start));
            }
            at = until;
        }
        Ok(to.len())
    }

    /// Reads what whole-block reads left of a piece, `to` from `start`, as asked; unless the file ended first.
    fn rest(&self, start: u64, to: &mut [u8], counts: &Counts) -> io::Result<()> {
        if to.is_empty() {
            return Ok(());
        }
        if start >= self.len {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        self.exact(start, to, counts)
    }

    /// Reads `to` from `start` as asked, through the buffered descriptor, counting each read.
    fn exact(&self, start: u64, to: &mut [u8], counts: &Counts) -> io::Result<()> {
        let mut done = 0;
        while done < to.len() {
            let n = once(&self.buffered, &mut to[done..], start + done as u64)?;
            Counts::add(&counts.buffered, 1);
            Counts::add(&counts.read, n as u64);
            if n == 0 {
                return Err(io::ErrorKind::UnexpectedEof.into());
            }
            done += n;
        }
        Ok(())
    }
}

/// One read, retried while it is interrupted.
fn once<F: At>(file: &F, to: &mut [u8], offset: u64) -> io::Result<usize> {
    loop {
        match file.read_at(to, offset) {
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
            read => return read,
        }
    }
}

/// Aligned memory that grows as asked, freed when it grows and when dropped.
pub struct Buffer {
    bytes: NonNull<u8>,
    layout: Layout,
}

impl Buffer {
    /// None yet.
    pub const fn new() -> Self {
        Self {
            bytes: NonNull::dangling(),
            layout: Layout::new::<()>(),
        }
    }

    /// `len` bytes at a multiple of `align`.
    fn get(&mut self, len: usize, align: usize) -> &mut [u8] {
        if self.layout.size() < len || self.layout.align() < align {
            let layout = Layout::from_size_align(len, cmp::max(align, self.layout.align()))
                .unwrap_or_else(|_| panic!("{len} bytes at {align}"));
            self.free();
            // SAFETY: `len` isn't zero: a piece is read through the buffer only if it isn't empty.
            let bytes = unsafe { alloc::alloc_zeroed(layout) };
            self.bytes = NonNull::new(bytes).unwrap_or_else(|| alloc::handle_alloc_error(layout));
            self.layout = layout;
        }
        // SAFETY: the allocation holds at least `len` initialized bytes, borrowed through `self`.
        unsafe { slice::from_raw_parts_mut(self.bytes.as_ptr(), len) }
    }

    fn free(&mut self) {
        if self.layout.size() > 0 {
            // SAFETY: allocated with this layout, and not freed since.
            unsafe { alloc::dealloc(self.bytes.as_ptr(), self.layout) };
        }
        self.bytes = NonNull::dangling();
        self.layout = Layout::new::<()>();
    }
}

impl Default for Buffer {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        self.free();
    }
}

/// A descriptor for whole-block reads of the shard at `path`, open as `file`, and its alignments: on Linux, a direct one, with the
/// alignments the system reports for it; on macOS, `file` itself, past the cache, at 4 KiB. None where they are unknown or refused.
#[cfg(target_os = "linux")]
pub fn direct(path: &Path, file: &File) -> Option<(File, Alignment)> {
    use std::{
        fs::OpenOptions,
        os::unix::fs::{MetadataExt as _, OpenOptionsExt as _},
    };
    #[cfg(any(target_env = "gnu", target_env = "musl"))]
    let alignment = alignment(file)?;
    // Without a `statx` binding, the alignments are unknown.
    #[cfg(not(any(target_env = "gnu", target_env = "musl")))]
    let alignment: Alignment = None?;
    let direct = (OpenOptions::new().read(true))
        .custom_flags(libc::O_DIRECT)
        .open(path)
        .ok()?;
    let (one, other) = (file.metadata().ok()?, direct.metadata().ok()?);
    ((one.dev(), one.ino()) == (other.dev(), other.ino())).then_some((direct, alignment))
}

/// The same, on macOS.
#[cfg(target_os = "macos")]
pub fn direct(_: &Path, file: &File) -> Option<(File, Alignment)> {
    Some((file.try_clone().ok()?, Alignment::new(4096, 4096)?))
}

/// The same, elsewhere: none.
#[cfg(not(any(target_os = "linux", target_os = "macos")))]
pub const fn direct(_: &Path, _: &File) -> Option<(File, Alignment)> {
    None
}

/// The alignments the system reports for direct reads of `file`, where it filled them: the read-specific offset alignment if
/// it isn't zero, otherwise the general one.
#[cfg(all(target_os = "linux", any(target_env = "gnu", target_env = "musl")))]
fn alignment(file: &File) -> Option<Alignment> {
    #[cfg(target_env = "gnu")]
    const READ_ALIGN: libc::c_uint = libc::STATX_DIO_READ_ALIGN;
    #[cfg(not(target_env = "gnu"))]
    const READ_ALIGN: libc::c_uint = 0;
    use std::{mem::MaybeUninit, os::fd::AsRawFd as _};
    let mut stat = MaybeUninit::<libc::statx>::zeroed();
    // SAFETY: the descriptor is open, the path is empty with `AT_EMPTY_PATH`, and `stat` is writable and the size the call takes.
    let done = unsafe {
        libc::statx(
            file.as_raw_fd(),
            c"".as_ptr(),
            libc::AT_EMPTY_PATH,
            libc::STATX_DIOALIGN | READ_ALIGN,
            stat.as_mut_ptr(),
        )
    };
    if done != 0 {
        return None;
    }
    // SAFETY: zeroed, then filled by the call.
    let stat = unsafe { stat.assume_init() };
    if stat.stx_mask & libc::STATX_DIOALIGN == 0 {
        return None;
    }
    // Only glibc's binding has the read-specific alignment.
    #[cfg(target_env = "gnu")]
    let read = (stat.stx_mask & libc::STATX_DIO_READ_ALIGN != 0)
        .then_some(stat.stx_dio_read_offset_align)
        .filter(|&align| align != 0);
    #[cfg(not(target_env = "gnu"))]
    let read = None;
    let offset = read.unwrap_or(stat.stx_dio_offset_align);
    Alignment::new(
        usize::try_from(stat.stx_dio_mem_align).ok()?,
        u64::from(offset),
    )
}

#[cfg(test)]
mod tests {
    use std::{
        io,
        sync::{
            Mutex,
            atomic::{AtomicUsize, Ordering},
        },
        thread,
    };

    use super::{Alignment, At, Buffer, Counts, Reads, Shard};

    /// Bytes in memory, each its offset's low byte, with faults to inject: what each whole-block read returns, in turn.
    struct Fake {
        len: u64,
        /// For each read, in turn: `Some(n)` returns at most `n` bytes, `None` fails with the error.
        faults: Mutex<Vec<Fault>>,
        /// Reads made, with their offsets and lengths.
        reads: Mutex<Vec<(u64, usize)>>,
        /// Alignment every read must have, as a direct descriptor's.
        strict: Option<u64>,
        calls: AtomicUsize,
        /// An offset whose reads fail.
        broken: Option<u64>,
    }

    #[derive(Clone, Copy, Debug)]
    enum Fault {
        Short(usize),
        Interrupted,
        Invalid,
        Broken,
    }

    impl Fake {
        fn new(len: u64, strict: Option<u64>, faults: &[Fault]) -> Self {
            Self {
                len,
                faults: Mutex::new(faults.iter().rev().copied().collect()),
                reads: Mutex::new(Vec::new()),
                strict,
                calls: AtomicUsize::new(0),
                broken: None,
            }
        }

        fn reads(&self) -> Vec<(u64, usize)> {
            self.reads.lock().unwrap().clone()
        }
    }

    #[expect(clippy::cast_possible_truncation, reason = "a byte's low bits")]
    fn byte(offset: u64) -> u8 {
        offset as u8
    }

    impl At for Fake {
        #[expect(clippy::unwrap_in_result, reason = "a fake")]
        fn read_at(&self, to: &mut [u8], offset: u64) -> io::Result<usize> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            if let Some(align) = self.strict {
                assert!(offset.is_multiple_of(align), "a direct read at {offset}");
                assert!(
                    (to.len() as u64).is_multiple_of(align),
                    "a direct read of {}",
                    to.len()
                );
            }
            if self
                .broken
                .is_some_and(|at| (offset..offset + to.len() as u64).contains(&at))
            {
                return Err(io::Error::from(io::ErrorKind::BrokenPipe));
            }
            let mut most = to.len();
            match self.faults.lock().unwrap().pop() {
                Some(Fault::Short(n)) => most = most.min(n),
                Some(Fault::Interrupted) => return Err(io::ErrorKind::Interrupted.into()),
                Some(Fault::Invalid) => return Err(io::Error::from_raw_os_error(libc::EINVAL)),
                Some(Fault::Broken) => return Err(io::Error::from(io::ErrorKind::BrokenPipe)),
                None => {}
            }
            self.reads.lock().unwrap().push((offset, to.len()));
            let n = most.min(usize::try_from(self.len.saturating_sub(offset)).unwrap());
            for (i, b) in to[..n].iter_mut().enumerate() {
                *b = byte(offset + i as u64);
            }
            Ok(n)
        }
    }

    const ALIGN: Alignment = Alignment {
        memory: 64,
        offset: 512,
    };

    fn faked(len: u64, faults: &[Fault]) -> Shard<Fake> {
        Shard::new(
            Fake::new(len, None, &[]),
            Some((Fake::new(len, Some(ALIGN.offset), faults), ALIGN)),
            len,
        )
    }

    /// Aligned memory of `len` bytes, plus guards, with the piece's place starting `skew` bytes past an aligned address.
    struct Place {
        bytes: Vec<u8>,
        skew: usize,
        len: usize,
    }

    const GUARD: u8 = 0xEE;

    impl Place {
        fn new(len: usize, skew: usize) -> Self {
            let bytes = vec![GUARD; len + 3 * 4096];
            Self { bytes, skew, len }
        }

        fn start(&self) -> usize {
            let base = self.bytes.as_ptr().addr();
            base.next_multiple_of(4096) - base + 4096 + self.skew
        }

        fn piece(&mut self) -> &mut [u8] {
            let start = self.start();
            &mut self.bytes[start..start + self.len]
        }

        fn guarded(&self) -> bool {
            let start = self.start();
            self.bytes[..start]
                .iter()
                .chain(&self.bytes[start + self.len..])
                .all(|&b| b == GUARD)
        }
    }

    fn read_piece(
        shard: &Shard<Fake>,
        start: u64,
        len: usize,
        skew: usize,
    ) -> (io::Result<()>, Vec<u8>, Reads) {
        let counts = Counts::default();
        let mut place = Place::new(len, skew);
        let read = shard.read_with(start, place.piece(), &counts, &mut Buffer::new());
        assert!(place.guarded(), "bytes past the piece were written");
        (read, place.piece().to_vec(), counts.reads())
    }

    fn expected(start: u64, len: usize) -> Vec<u8> {
        (0..len as u64).map(|i| byte(start + i)).collect()
    }

    #[test]
    fn an_aligned_piece_is_read_straight_into_its_place() {
        let shard = faked(1 << 16, &[]);
        let (read, bytes, reads) = read_piece(&shard, 1024, 2048, 0);
        read.unwrap();
        assert_eq!(bytes, expected(1024, 2048));
        assert_eq!((reads.straight, reads.buffer, reads.buffered), (1, 0, 0));
        assert_eq!((reads.asked, reads.read), (2048, 2048));
    }

    #[test]
    fn misaligned_pieces_read_their_enclosing_blocks_through_the_buffer() {
        // Each misalignment alone: the place, the offset, the length.
        for (start, len, skew) in [(1024, 2048, 8), (1000, 2048, 0), (1024, 2000, 0), (7, 3, 1)] {
            let shard = faked(1 << 16, &[]);
            let (read, bytes, reads) = read_piece(&shard, start, len, skew);
            read.unwrap();
            assert_eq!(bytes, expected(start, len), "{start} {len} {skew}");
            assert_eq!((reads.straight, reads.buffer, reads.buffered), (0, 1, 0));
            let first = start - start % 512;
            let last = (start + len as u64).div_ceil(512) * 512;
            assert_eq!(reads.read, last - first);
        }
    }

    #[test]
    fn a_large_piece_is_read_in_bounded_windows() {
        let len = (3 << 20) + 100;
        let shard = faked(4 << 20, &[]);
        let (read, bytes, reads) = read_piece(&shard, 300, len, 0);
        read.unwrap();
        assert_eq!(bytes, expected(300, len));
        assert_eq!(reads.buffer, 4);
        let direct = &shard.direct.as_ref().unwrap().0;
        assert!(direct.reads().iter().all(|&(_, n)| n <= 1 << 20));
    }

    #[test]
    fn an_empty_piece_reads_nothing() {
        let shard = faked(4096, &[]);
        let (read, _, reads) = read_piece(&shard, 100, 0, 3);
        read.unwrap();
        assert_eq!(reads, Reads::default());
    }

    #[test]
    fn a_file_that_ends_inside_the_last_block_covers_the_piece() {
        let shard = faked(1000, &[]);
        let (read, bytes, reads) = read_piece(&shard, 900, 100, 0);
        read.unwrap();
        assert_eq!(bytes, expected(900, 100));
        assert_eq!((reads.buffer, reads.buffered, reads.read), (1, 0, 488));
    }

    #[test]
    fn a_file_that_ends_before_the_piece_is_covered_fails() {
        let shard = faked(950, &[]);
        let (read, ..) = read_piece(&shard, 900, 100, 0);
        assert_eq!(read.unwrap_err().kind(), io::ErrorKind::UnexpectedEof);
        let shard = faked(1024 + 512, &[]);
        let (read, ..) = read_piece(&shard, 1024, 1024, 0);
        assert_eq!(read.unwrap_err().kind(), io::ErrorKind::UnexpectedEof);
    }

    #[test]
    fn a_short_whole_block_read_has_the_rest_read_as_asked() {
        // Through the buffer, and straight.
        for (start, len, short) in [(1000, 3000, 1024), (1024, 4096, 512), (1024, 4096, 0)] {
            let shard = faked(1 << 16, &[Fault::Short(short)]);
            let (read, bytes, reads) = read_piece(&shard, start, len, 0);
            read.unwrap();
            assert_eq!(bytes, expected(start, len), "{start} {len} {short}");
            assert_eq!(reads.buffered, 1);
            let rest = shard.buffered.reads();
            assert_eq!(rest.len(), 1);
            let covered = (start - start % 512 + short as u64).max(start);
            assert_eq!(
                rest[0],
                (covered, len - usize::try_from(covered - start).unwrap())
            );
        }
    }

    #[test]
    fn an_interrupted_read_is_retried() {
        let shard = faked(1 << 16, &[Fault::Interrupted, Fault::Interrupted]);
        let (read, bytes, _) = read_piece(&shard, 1000, 100, 0);
        read.unwrap();
        assert_eq!(bytes, expected(1000, 100));
    }

    #[test]
    fn a_shard_that_refuses_whole_block_reads_is_read_as_asked_from_then_on() {
        let shard = faked(1 << 16, &[Fault::Invalid]);
        let (read, bytes, reads) = read_piece(&shard, 1024, 2048, 0);
        read.unwrap();
        assert_eq!(bytes, expected(1024, 2048));
        assert_eq!((reads.straight, reads.buffered), (0, 1));
        let (read, _, reads) = read_piece(&shard, 1000, 100, 0);
        read.unwrap();
        assert_eq!((reads.buffer, reads.buffered), (0, 1));
        assert_eq!(
            shard
                .direct
                .as_ref()
                .unwrap()
                .0
                .calls
                .load(Ordering::SeqCst),
            1
        );
    }

    #[test]
    fn a_shard_without_whole_block_reads_is_read_as_asked() {
        let shard = Shard::new(Fake::new(4096, None, &[]), None, 4096);
        let (read, bytes, reads) = read_piece(&shard, 1000, 100, 1);
        read.unwrap();
        assert_eq!(bytes, expected(1000, 100));
        assert_eq!(shard.buffered.reads(), [(1000, 100)]);
        assert_eq!((reads.buffered, reads.read), (1, 100));
    }

    #[test]
    fn adjacent_pieces_keep_each_others_bytes_and_one_failing_leaves_its_siblings() {
        // Three adjacent pieces of one place, misaligned, the middle one's rest failing after a short whole-block read.
        let len = 1 << 16;
        let shard = Shard::new(
            Fake::new(len, None, &[Fault::Broken]),
            Some((
                Fake::new(
                    len,
                    Some(ALIGN.offset),
                    &[Fault::Short(usize::MAX), Fault::Short(512)],
                ),
                ALIGN,
            )),
            len,
        );
        let counts = Counts::default();
        let mut place = Place::new(3000, 5);
        let (first, rest) = place.piece().split_at_mut(1000);
        let (second, third) = rest.split_at_mut(1000);
        let mut buffer = Buffer::new();
        (shard.read_with(100, first, &counts, &mut buffer)).unwrap();
        let failed = shard.read_with(1100, second, &counts, &mut buffer);
        assert_eq!(failed.unwrap_err().kind(), io::ErrorKind::BrokenPipe);
        (shard.read_with(2100, third, &counts, &mut buffer)).unwrap();
        assert!(place.guarded());
        let bytes = place.piece();
        assert_eq!(bytes[..1000], expected(100, 1000));
        assert_eq!(bytes[2000..], expected(2100, 1000));
    }

    #[test]
    fn a_short_read_in_the_first_window_has_the_rest_of_the_piece_read_as_asked() {
        let len = (3 << 20) + 100;
        let shard = faked(4 << 20, &[Fault::Short(1024)]);
        let (read, bytes, reads) = read_piece(&shard, 300, len, 0);
        read.unwrap();
        assert_eq!(bytes, expected(300, len));
        assert_eq!(shard.buffered.reads(), [(1024, len - 724)]);
        assert_eq!((reads.buffer, reads.buffered), (1, 1));
    }

    #[test]
    fn a_refusal_in_a_later_window_has_the_rest_of_the_piece_read_as_asked() {
        let len = (3 << 20) + 100;
        let shard = faked(4 << 20, &[Fault::Short(usize::MAX), Fault::Invalid]);
        let (read, bytes, reads) = read_piece(&shard, 300, len, 0);
        read.unwrap();
        assert_eq!(bytes, expected(300, len));
        assert_eq!(shard.buffered.reads(), [(1 << 20, len + 300 - (1 << 20))]);
        assert_eq!((reads.buffer, reads.buffered), (1, 1));
        assert!(shard.refused.load(Ordering::Relaxed));
    }

    #[test]
    fn a_buffered_refusal_fails_the_read_and_leaves_whole_block_reads_on() {
        let len = 1 << 16;
        let shard = Shard::new(
            Fake::new(len, None, &[Fault::Invalid]),
            Some((
                Fake::new(len, Some(ALIGN.offset), &[Fault::Short(512)]),
                ALIGN,
            )),
            len,
        );
        let (read, ..) = read_piece(&shard, 1024, 2048, 0);
        assert_eq!(read.unwrap_err().raw_os_error(), Some(libc::EINVAL));
        assert!(!shard.refused.load(Ordering::Relaxed));
        let (read, bytes, reads) = read_piece(&shard, 1024, 2048, 0);
        read.unwrap();
        assert_eq!(bytes, expected(1024, 2048));
        assert_eq!((reads.straight, reads.buffered), (1, 0));
    }

    #[test]
    fn concurrent_siblings_keep_their_bytes_when_one_fails() {
        let len = 1 << 16;
        let mut direct = Fake::new(len, Some(ALIGN.offset), &[]);
        // In the middle piece's blocks only.
        direct.broken = Some(1600);
        let shard = Shard::new(Fake::new(len, None, &[]), Some((direct, ALIGN)), len);
        let counts = Counts::default();
        let mut place = Place::new(3000, 5);
        let (first, rest) = place.piece().split_at_mut(1000);
        let (second, third) = rest.split_at_mut(1000);
        let (shard, counts) = (&shard, &counts);
        let reads = thread::scope(|scope| {
            [(100, first), (1100, second), (2100, third)]
                .map(|(start, piece)| scope.spawn(move || shard.read(start, piece, counts).is_ok()))
                .map(|read| read.join().unwrap())
        });
        assert_eq!(reads, [true, false, true]);
        assert!(place.guarded());
        let bytes = place.piece();
        assert_eq!(bytes[..1000], expected(100, 1000));
        assert_eq!(bytes[2000..], expected(2100, 1000));
    }

    /// On Linux, a real file read through a direct descriptor: straight when aligned, through the buffer when not. CI's Linux job
    /// sets `RHEON_DIRECT_READS=1` on a file system that takes direct reads at 4 KiB or less; elsewhere one may refuse them.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_real_file_is_read_through_its_direct_descriptor() {
        use std::{env, fs, process};
        let dir = env::temp_dir().join(format!("rheon-direct-read-{}", process::id()));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("shard");
        let bytes: Vec<u8> = (0..1u64 << 16).map(byte).collect();
        fs::write(&path, &bytes).unwrap();
        let file = fs::File::open(&path).unwrap();
        let direct = super::direct(&path, &file);
        let strict = env::var_os("RHEON_DIRECT_READS").is_some_and(|v| v == "1");
        assert!(direct.is_some() || !strict, "no direct reads here");
        let aligned = direct
            .as_ref()
            .is_some_and(|(_, a)| a.memory <= 4096 && a.offset <= 4096);
        assert!(
            aligned || !strict,
            "CI's file system needs alignments of 4 KiB or less"
        );
        let shard = Shard::new(file, direct, 1 << 16);
        let counts = Counts::default();
        let mut buffer = Buffer::new();
        let mut place = Buffer::new();
        let slot = place.get(4096, 4096);
        shard.read_with(8192, slot, &counts, &mut buffer).unwrap();
        assert_eq!(slot, &bytes[8192..12288]);
        let mut other = vec![0; 100];
        shard
            .read_with(1000, &mut other, &counts, &mut buffer)
            .unwrap();
        assert_eq!(other, &bytes[1000..1100]);
        if strict {
            let reads = counts.reads();
            assert_eq!((reads.straight, reads.buffer, reads.buffered), (1, 1, 0));
        }
        fs::remove_dir_all(&dir).unwrap();
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_direct_descriptor_of_another_file_or_none_is_not_used() {
        use std::{env, fs, process};
        let dir = env::temp_dir().join(format!("rheon-direct-{}", process::id()));
        fs::create_dir_all(&dir).unwrap();
        let (one, other) = (dir.join("one"), dir.join("other"));
        fs::write(&one, [1; 4096]).unwrap();
        fs::write(&other, [2; 4096]).unwrap();
        let file = fs::File::open(&one).unwrap();
        assert!(super::direct(&other, &file).is_none());
        assert!(super::direct(&dir.join("missing"), &file).is_none());
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_genuine_error_fails_the_read() {
        let shard = faked(1 << 16, &[Fault::Broken]);
        let (read, ..) = read_piece(&shard, 1000, 100, 0);
        assert_eq!(read.unwrap_err().kind(), io::ErrorKind::BrokenPipe);
    }
}
