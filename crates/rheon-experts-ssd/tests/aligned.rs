//! Reading experts' pieces as whole blocks, from real files.

#![cfg(unix)]

use std::{
    collections::{BTreeMap, HashMap},
    fs,
    path::PathBuf,
    process,
    sync::Arc,
    thread,
};

use rheon_core::{
    Activations, DType, Dense, Expert, ExpertCatalog, ExpertKey, Set, TensorDesc, TensorSource,
    TensorView,
};
use rheon_experts::Reader as _;
use rheon_experts_ssd::{Disks, Safetensors};
use rheon_weights_safetensors::{Places, write};

/// Two matrices of bytes, larger than a block.
struct Big;

const SHAPES: [[usize; 2]; 2] = [[3, 4096], [1, 5000]];

impl Expert for Big {
    type Params = ();

    fn shapes((): &()) -> Vec<[usize; 2]> {
        SHAPES.to_vec()
    }

    fn activations((): &()) -> Activations {
        Activations {
            dtype: DType::U8,
            width: 4096,
        }
    }
}

type Experts = Set<Big, Dense, ()>;

/// Expert `expert`'s matrix `matrix`: its name, shape and bytes.
fn tensor(expert: u8, matrix: usize) -> (String, TensorDesc, Vec<u8>) {
    let shape = SHAPES[matrix];
    let bytes = (0..shape[0] * shape[1])
        .map(|i| u8::try_from((i * 7 + usize::from(expert) * 13 + matrix * 101) % 251).unwrap());
    (
        format!("e{expert}{}.weight", ["a", "b"][matrix]),
        TensorDesc::new(DType::U8, shape),
        bytes.collect(),
    )
}

struct Source(HashMap<String, (TensorDesc, Vec<u8>)>);

impl TensorSource for Source {
    fn tensor(&self, name: &str) -> Option<TensorView<'_>> {
        let (desc, bytes) = self.0.get(name)?;
        TensorView::new(desc.clone(), bytes).ok()
    }
}

struct TempDir(PathBuf);

impl TempDir {
    /// Two experts' tensors in one file.
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("rheon-aligned-{name}-{}", process::id()));
        drop(fs::remove_dir_all(&dir));
        fs::create_dir_all(&dir).unwrap();
        let tensors: Vec<_> = (0..2)
            .flat_map(|e| (0..2).map(move |m| tensor(e, m)))
            .collect();
        let views = (tensors.iter()).map(|(name, desc, bytes)| {
            (name.as_str(), TensorView::new(desc.clone(), bytes).unwrap())
        });
        fs::write(
            dir.join("a.safetensors"),
            write(views, &BTreeMap::new()).unwrap(),
        )
        .unwrap();
        Self(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        drop(fs::remove_dir_all(&self.0));
    }
}

fn disks(dir: &TempDir) -> Disks<Experts> {
    let source = Source(
        (0..2)
            .flat_map(|e| (0..2).map(move |m| tensor(e, m)))
            .map(|(name, desc, bytes)| (name, (desc, bytes)))
            .collect(),
    );
    let names: Vec<Vec<String>> = (0..2)
        .map(|e| vec![format!("e{e}a"), format!("e{e}b")])
        .collect();
    let mut catalog = ExpertCatalog::default();
    catalog.add(&Dense, &source, 0, (), &names).unwrap();
    Disks::new(Arc::new(catalog))
        .with(Safetensors::open(&dir.0).unwrap())
        .unwrap()
}

/// `len` bytes of `memory` whose first is at a multiple of 4 KiB plus `skew`.
fn place(memory: &mut [u8], skew: usize, len: usize) -> &mut [u8] {
    let start = memory.as_ptr().addr().next_multiple_of(4096) - memory.as_ptr().addr() + skew;
    &mut memory[start..start + len]
}

const KEY: ExpertKey = ExpertKey {
    layer: 0,
    expert: 1,
};

#[test]
fn pieces_read_at_any_place_offset_and_length_equal_their_bytes() {
    let dir = TempDir::new("pieces");
    let disks = disks(&dir);
    let bytes = tensor(1, 0).2;
    let mut memory = vec![0; bytes.len() + 3 * 4096];
    for (at, len, skew) in [
        (0, 12288, 0),
        (5, 4000, 3),
        (4096, 4096, 0),
        (100, 1, 7),
        (12287, 1, 0),
    ] {
        let place = place(&mut memory, skew, len);
        disks.read_into(KEY, 0, at, place).unwrap();
        assert_eq!(*place, bytes[at..at + len], "{at} {len} {skew}");
    }
}

#[test]
fn a_piece_aligned_in_file_and_memory_is_read_straight_into_its_place() {
    let dir = TempDir::new("straight");
    let disks = disks(&dir);
    let start = Places::read(&dir.0)
        .unwrap()
        .get("e1a.weight")
        .unwrap()
        .range
        .start;
    // The first 4 KiB boundary in the tensor, and 4 KiB from there.
    let at = usize::try_from(start.next_multiple_of(4096) - start).unwrap();
    let mut memory = vec![0; 3 * 4096];
    let place = place(&mut memory, 0, 4096);
    disks.read_into(KEY, 0, at, place).unwrap();
    assert_eq!(*place, tensor(1, 0).2[at..at + 4096]);
    let reads = disks.reads();
    // Where whole-block reads are on; elsewhere the piece is read as asked.
    if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        assert_eq!((reads.straight, reads.buffer, reads.buffered), (1, 0, 0));
    } else {
        assert_eq!((reads.straight, reads.buffer, reads.buffered), (0, 0, 1));
    }
    assert_eq!(reads.asked, 4096);
}

#[test]
fn adjacent_pieces_read_at_once_fill_the_slot_and_nothing_past_it() {
    let dir = TempDir::new("adjacent");
    let disks = disks(&dir);
    let layout_len = disks.size();
    let parts = disks.parts(KEY).unwrap();
    let mut memory = vec![0xEE; layout_len + 3 * 4096];
    let slot_at = memory.as_ptr().addr().next_multiple_of(4096) - memory.as_ptr().addr() + 4096 + 3;
    let slot = &mut memory[slot_at..slot_at + layout_len];
    thread::scope(|scope| {
        // The parts in order, each split into pieces of 1000 bytes, each read by a thread of its own.
        let (mut unread, mut done) = (&mut slot[..], 0);
        for (part, range) in parts.iter().enumerate() {
            let (_, after) = unread.split_at_mut(range.start - done);
            let (mut rest, after) = after.split_at_mut(range.len());
            (unread, done) = (after, range.end);
            let mut at = 0;
            while !rest.is_empty() {
                let (piece, after) = rest.split_at_mut(rest.len().min(1000));
                let disks = &disks;
                scope.spawn(move || disks.read_into(KEY, part, at, piece).unwrap());
                at += 1000;
                rest = after;
            }
        }
    });
    for (matrix, range) in parts.iter().enumerate() {
        assert_eq!(slot[range.clone()], tensor(1, matrix).2);
    }
    let end = slot_at + layout_len;
    assert!(memory[..slot_at].iter().all(|&b| b == 0xEE));
    // Only the gaps between parts and the bytes past the slot may be anything but read bytes; past the slot, nothing was written.
    assert!(memory[end..].iter().all(|&b| b == 0xEE));
}
