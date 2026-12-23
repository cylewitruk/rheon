//! Verify among encodings that the copy's names alone don't tell apart: by the layout its headers hold, then by its bytes.

use crate::contiguous::VerificationError;
use std::{
    assert_matches,
    collections::BTreeMap,
    fs, io,
    ops::Range,
    path::{Path, PathBuf},
    process,
    sync::{
        Arc, Mutex, PoisonError,
        atomic::{AtomicUsize, Ordering},
    },
};

use rheon_core::{
    Activations, DType, DenseMatrix, Encoded, Encoding, Error, Expert, ExpertCatalog, Files,
    FromFiles, HostMatrix, Layout, PLAIN, QuantFormat, Result, Set, TensorDesc, TensorSource,
    TensorView, part_of, unknown_encoding,
};
use rheon_experts::Ways;
use rheon_quant_fp::{BlockFloat, BlockLayout};
use rheon_quant_mlx::{Affine, AffineLayout, AffineParams, Paletting, palette};
use rheon_testing::cause;
use rheon_weights_safetensors::{Checkpoint, Laid, Places, header, write};

use super::{Writing, verify, verify_among, write_with};

/// A folder, removed when dropped.
struct TempDir(PathBuf);

impl TempDir {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("rheon-ambiguity-{name}-{}", process::id()));
        drop(fs::remove_dir_all(&dir));
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    /// A checkpoint folder in it, of `tensors`.
    fn checkpoint(&self, tensors: &[(String, TensorDesc, Vec<u8>)]) -> PathBuf {
        let dir = self.0.join("checkpoint");
        fs::create_dir(&dir).unwrap();
        let views =
            (tensors.iter()).map(|(n, d, b)| (n.as_str(), TensorView::new(d.clone(), b).unwrap()));
        fs::write(
            dir.join("a.safetensors"),
            write(views, &BTreeMap::new()).unwrap(),
        )
        .unwrap();
        dir
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        drop(fs::remove_dir_all(&self.0));
    }
}

/// One matrix of `ROWS` rows and 64 inputs.
struct Rows<const ROWS: usize>;

/// One matrix of two rows and 64 inputs.
type One = Rows<2>;

impl<const ROWS: usize> Expert for Rows<ROWS> {
    type Params = ();

    fn shapes((): &()) -> Vec<[usize; 2]> {
        vec![[ROWS, 64]]
    }

    fn activations((): &()) -> Activations {
        Activations {
            dtype: DType::BF16,
            width: 64,
        }
    }
}

/// The catalog of experts `e0` and `e1` in `source`, in format `format`.
fn catalog<E: Expert<Params = ()>, Q: QuantFormat>(
    format: &Q,
    source: &Path,
) -> Arc<ExpertCatalog<Set<E, Q, ()>>> {
    let mut catalog = ExpertCatalog::default();
    let names = vec![vec!["e0".to_owned()], vec!["e1".to_owned()]];
    catalog
        .add(format, &Checkpoint::read(source).unwrap(), 0, (), &names)
        .unwrap();
    Arc::new(catalog)
}

/// Expert `e`'s quantized matrix: 4 bits in groups of 32, its scales and biases taking 3 pairs.
fn quantized(e: u8) -> Vec<(String, TensorDesc, Vec<u8>)> {
    let words: Vec<u8> = (0..64)
        .map(|i| u8::try_from((i * 37 + usize::from(e) * 11) % 251).unwrap())
        .collect();
    let pairs = |base: u16| -> Vec<u8> {
        (0..4_u16)
            .flat_map(|g| (base + (g + u16::from(e)) % 3).to_le_bytes())
            .collect()
    };
    let groups = TensorDesc::new(DType::BF16, [2, 2]);
    vec![
        (
            format!("e{e}.weight"),
            TensorDesc::new(DType::U32, [2, 8]),
            words,
        ),
        (format!("e{e}.scales"), groups.clone(), pairs(0x3F80)),
        (format!("e{e}.biases"), groups, pairs(0xBF00)),
    ]
}

/// [`Paletting`], or the same palette with its entries in reverse and the indices remapped: tensors of the same names and
/// descriptors, other bytes.
#[derive(Clone, Copy, Debug)]
enum Palettes {
    Sorted,
    Reversed,
}

impl Encoding<Affine> for Palettes {
    fn encode(
        &self,
        layout: &AffineLayout,
        shape: [usize; 2],
        parts: &[TensorView<'_>],
    ) -> Result<Option<Encoded<AffineLayout>>> {
        let encoded = Paletting.encode(layout, shape, parts)?;
        let (
            Self::Reversed,
            Some((
                AffineLayout::Paletted {
                    params,
                    scales,
                    width,
                },
                tensors,
            )),
        ) = (self, &encoded)
        else {
            return Ok(encoded);
        };
        let [weight, table, indices] = &tensors[..] else {
            return Err(Error::contract(io::Error::from(io::ErrorKind::InvalidData)));
        };
        let entry = 2 * scales.size_bytes();
        let reversed: Vec<u8> = table.chunks(entry).rev().flatten().copied().collect();
        let (last, groups) = (
            (1_usize << width) - 1,
            shape[0] * shape[1] / params.group_size(),
        );
        let remapped =
            (0..groups).map(|g| last - palette::index(indices, g * usize::from(*width), *width));
        let mut repacked = palette::pack(remapped, groups, *width)?;
        repacked.resize(indices.len(), 0);
        let layout = AffineLayout::Paletted {
            params: *params,
            scales: *scales,
            width: *width,
        };
        Ok(Some((layout, vec![weight.clone(), reversed, repacked])))
    }
}

/// Copies in either palette, of the same headers, verify among both in either order by their bytes, and not among the other alone.
#[test]
fn encodings_of_the_same_headers_are_told_apart_by_their_bytes() {
    let dir = TempDir::new("bytes");
    let source = dir.checkpoint(&[quantized(0), quantized(1)].concat());
    let format = Affine {
        default: Some(AffineParams::new(4, 32).unwrap()),
        overrides: BTreeMap::new(),
    };
    let (theirs, ways) = (catalog::<One, _>(&format, &source), Ways::default());
    for (name, palettes, other) in [
        ("sorted", Palettes::Sorted, Palettes::Reversed),
        ("reversed", Palettes::Reversed, Palettes::Sorted),
    ] {
        let dest = dir.0.join(name);
        write_with(
            &theirs,
            &source,
            &ways,
            &dest,
            &Writing::default(),
            &palettes,
        )
        .unwrap();
        for order in [
            [Palettes::Sorted, Palettes::Reversed],
            [Palettes::Reversed, Palettes::Sorted],
        ] {
            let got = verify_among(&dest, &theirs, &source, &ways, &order);
            got.unwrap_or_else(|e| panic!("{name}, {order:?}: {e}"));
        }
        let got = verify_among(&dest, &theirs, &source, &ways, &[other]);
        assert_matches!(
            cause::<VerificationError>(&got.unwrap_err()),
            VerificationError::Changed { .. },
            "{name}"
        );
    }
}

/// Two parts of a matrix, in either order; or in order, with a third after them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Order {
    Ab,
    Ba,
    Abc,
}

impl Layout for Order {
    fn parts(&self, rows: usize, cols: usize) -> Result<Vec<TensorDesc>> {
        let half = TensorDesc::new(DType::U8, [rows, cols]);
        Ok(match self {
            Self::Ab | Self::Ba => vec![half.clone(), half],
            Self::Abc => vec![half.clone(), half, TensorDesc::new(DType::U8, [rows])],
        })
    }

    fn quantized(&self) -> bool {
        false
    }

    fn encoding(&self) -> Option<&'static str> {
        match self {
            Self::Ab => None,
            Self::Ba => Some(SWAPPED),
            Self::Abc => Some(APPENDED),
        }
    }
}

const SWAPPED: &str = "swapped";
const APPENDED: &str = "appended";

/// A made-up format of matrices of two parts, `.a` and `.b`, with encodings by name: `swapped` and `appended`.
#[derive(Clone, Copy, Debug)]
struct Halves;

/// A matrix's two parts.
#[derive(Clone, Debug)]
struct Pair<'a>([TensorView<'a>; 2]);

impl HostMatrix for Pair<'_> {
    type Layout = Order;

    fn layout(&self) -> Order {
        Order::Ab
    }

    fn shape(&self) -> [usize; 2] {
        let shape = &self.0[0].desc().shape;
        [shape[0], shape[1]]
    }

    fn rows(&self, range: Range<usize>) -> Result<Self> {
        let [a, b] = &self.0;
        Ok(Self([a.slice(range.clone())?, b.slice(range)?]))
    }

    fn values(&self) -> Result<Vec<f32>> {
        self.0[0].to_f32s()
    }
}

impl QuantFormat for Halves {
    const NAME: &'static str = "halves";
    type Layout = Order;
    type Tensors<'a> = Pair<'a>;
    type Encoding = Halving;

    fn unquantized(matrix: DenseMatrix<'_>) -> Pair<'_> {
        Pair([matrix.view().clone(), matrix.view().clone()])
    }

    fn part_names(layout: &Order, name: &str) -> Vec<String> {
        let parts: &[&str] = match layout {
            Order::Ab => &["a", "b"],
            Order::Ba => &["b", "a"],
            Order::Abc => &["a", "b", "c"],
        };
        parts.iter().map(|part| format!("{name}.{part}")).collect()
    }

    fn matrix_of(tensor: &str) -> Option<&str> {
        part_of(tensor, &["a", "b", "c"])
    }

    fn held(source: &impl TensorSource, name: &str) -> Option<bool> {
        source.tensor(&format!("{name}.a")).map(|_| false)
    }

    fn row_type(_: &Order) -> DType {
        DType::F32
    }

    fn matrix<'a>(
        &self,
        source: &'a impl TensorSource,
        name: &str,
        _: Option<usize>,
    ) -> Result<Pair<'a>> {
        Ok(Pair([
            source.require(&format!("{name}.a"))?,
            source.require(&format!("{name}.b"))?,
        ]))
    }

    fn encoding(name: &str) -> Result<Halving> {
        match name {
            PLAIN => Ok(Halving::Kept),
            SWAPPED => Ok(Halving::Swapped),
            APPENDED => Ok(Halving::Appended),
            _ => Err(unknown_encoding::<Self>(name)),
        }
    }
}

impl FromFiles for Halves {
    fn from_files(_: &Files<'_>, _: Option<&Self>) -> Result<Self> {
        Ok(Self)
    }

    fn agrees(&self, _: &impl TensorSource, _: &str, _: Option<usize>) -> Result<()> {
        Ok(())
    }
}

/// Times a [`Halving`] encoded a matrix. Tests that count hold [`SERIAL`].
static ENCODED: AtomicUsize = AtomicUsize::new(0);

/// Held by the tests of [`Halves`], one at a time, as they count its encodings.
static SERIAL: Mutex<()> = Mutex::new(());

/// Kept as they are; or each matrix's parts in the other order, each tensor of the same descriptor and bytes; or the parts as they
/// are, with a third after them.
#[derive(Clone, Copy, Debug)]
enum Halving {
    Kept,
    Swapped,
    Appended,
}

impl Encoding<Halves> for Halving {
    fn keeps(&self) -> bool {
        matches!(self, Self::Kept)
    }

    fn encode(
        &self,
        layout: &Order,
        [rows, _]: [usize; 2],
        parts: &[TensorView<'_>],
    ) -> Result<Option<Encoded<Order>>> {
        ENCODED.fetch_add(1, Ordering::Relaxed);
        let ([a, b], Order::Ab) = (parts, layout) else {
            return Ok(None);
        };
        let (a, b) = (a.bytes().to_vec(), b.bytes().to_vec());
        Ok(match self {
            Self::Kept => None,
            Self::Swapped => Some((Order::Ba, vec![b, a])),
            Self::Appended => Some((Order::Abc, vec![a, b, vec![7; rows]])),
        })
    }
}

/// A source of experts 0 and 1 in [`Halves`], of `rows` rows, in `dir`.
fn halves(dir: &TempDir, rows: usize) -> PathBuf {
    let tensors: Vec<_> = (0..2_u8)
        .flat_map(|e| {
            let half = TensorDesc::new(DType::U8, [rows, 64]);
            ["a", "b"].map(|part| {
                (
                    format!("e{e}.{part}"),
                    half.clone(),
                    vec![e + part.as_bytes()[0]; rows * 64],
                )
            })
        })
        .collect();
    dir.checkpoint(&tensors)
}

/// A copy of `source`, which `theirs` catalogs, at `dir/name`, in `encoding`.
fn halved<E: Expert<Params = ()>>(
    dir: &TempDir,
    theirs: &Arc<ExpertCatalog<Set<E, Halves, ()>>>,
    source: &Path,
    name: &str,
    encoding: Halving,
) -> PathBuf {
    let dest = dir.0.join(name);
    write_with(
        theirs,
        source,
        &Ways::default(),
        &dest,
        &Writing::default(),
        &encoding,
    )
    .unwrap();
    dest
}

/// A copy whose parts are the source's but in another order is told from a kept one by where they lie, both ways.
#[test]
fn encodings_that_reorder_parts_are_told_apart_by_their_layout() {
    let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    let dir = TempDir::new("order");
    let source = halves(&dir, 2);
    let (theirs, ways) = (catalog::<One, _>(&Halves, &source), Ways::default());
    let kept = halved(&dir, &theirs, &source, "kept", Halving::Kept);
    let swapped = halved(&dir, &theirs, &source, "swapped", Halving::Swapped);
    let both = [Halving::Kept, Halving::Swapped];
    verify_among(&kept, &theirs, &source, &ways, &both).unwrap();
    verify_among(&swapped, &theirs, &source, &ways, &both).unwrap();
    // Kept alone, the swapped copy's parts aren't where a kept matrix's are.
    let got = verify_among(&swapped, &theirs, &source, &ways, &[Halving::Kept]);
    assert_matches!(
        cause::<VerificationError>(&got.unwrap_err()),
        VerificationError::MatrixChanged { .. }
    );
    // By the encodings its manifest lists.
    verify(&swapped, &theirs, &source, &ways).unwrap();
}

/// A copy whose matrices are the source's parts with a third after them: keeping them matches their first two, but leaves the third
/// unaccounted for, so the encoding that accounts for all three is chosen, whichever is tried first. One expert's third, zeroed, is
/// no matrix's part, not padding.
#[test]
fn the_way_that_accounts_for_every_tensor_is_chosen() {
    let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    let dir = TempDir::new("appended");
    let source = halves(&dir, 2);
    let (theirs, ways) = (catalog::<One, _>(&Halves, &source), Ways::default());
    let appended = halved(&dir, &theirs, &source, "appended", Halving::Appended);
    for order in [
        [Halving::Kept, Halving::Appended],
        [Halving::Appended, Halving::Kept],
    ] {
        verify_among(&appended, &theirs, &source, &ways, &order)
            .unwrap_or_else(|e| panic!("{order:?}: {e}"));
    }
    verify(&appended, &theirs, &source, &ways).unwrap();
    let places = Places::read(&appended).unwrap();
    let third = places.get("e0.c").unwrap();
    let path = appended.join(&places.files()[third.file]);
    let mut bytes = fs::read(&path).unwrap();
    bytes[usize::try_from(third.range.start).unwrap()..usize::try_from(third.range.end).unwrap()]
        .fill(0);
    fs::write(&path, bytes).unwrap();
    let got = verify(&appended, &theirs, &source, &ways);
    assert_matches!(cause::<VerificationError>(&got.unwrap_err()), VerificationError::Unclaimed { name,.. } if name=="e0.c");
}

/// A copy of matrices of no rows, whose parts are all empty and at one place: the empty third appended after them is told from
/// keeping by its name, so the copy verifies as written.
#[test]
fn an_empty_part_appended_after_empty_ones_is_accounted_for() {
    let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    let dir = TempDir::new("empty");
    let source = halves(&dir, 0);
    let (theirs, ways) = (catalog::<Rows<0>, _>(&Halves, &source), Ways::default());
    let appended = halved(&dir, &theirs, &source, "appended", Halving::Appended);
    verify(&appended, &theirs, &source, &ways).unwrap();
}

/// A copy whose manifest lists no encodings is checked as kept: no encoding is tried, and its records aren't read to find out.
#[test]
fn a_copy_that_lists_no_encodings_is_checked_as_kept_without_encoding() {
    let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    let dir = TempDir::new("kept");
    let source = halves(&dir, 2);
    let (theirs, ways) = (catalog::<One, _>(&Halves, &source), Ways::default());
    let kept = halved(&dir, &theirs, &source, "kept", Halving::Kept);
    ENCODED.store(0, Ordering::Relaxed);
    let manifest = verify(&kept, &theirs, &source, &ways).unwrap();
    assert_eq!(manifest.encodings, Vec::<String>::new());
    assert_eq!(ENCODED.load(Ordering::Relaxed), 0);
}

/// Each part's bytes inverted, in the layout it had.
#[derive(Clone, Copy, Debug)]
struct Inverted;

impl Encoding<BlockFloat> for Inverted {
    fn encode(
        &self,
        layout: &BlockLayout,
        _: [usize; 2],
        parts: &[TensorView<'_>],
    ) -> Result<Option<Encoded<BlockLayout>>> {
        let inverted = |part: &TensorView<'_>| part.bytes().iter().map(|byte| !byte).collect();
        Ok(Some((*layout, parts.iter().map(inverted).collect())))
    }
}

/// An encoding that changes bytes alone leaves tensors of types without a [`DType`] theirs, and is told from keeping by the bytes.
#[test]
fn an_encoding_in_the_same_layout_keeps_its_tensors_raw_types() {
    let dir = TempDir::new("inverted");
    let source = dir.0.join("checkpoint");
    fs::create_dir(&source).unwrap();
    let (mut laid, mut data) = (Vec::new(), Vec::new());
    for e in 0..2_u8 {
        for (part, dtype, shape) in [("weight", "I8", [2, 32]), ("scale", "F8_E8M0", [2, 2])] {
            let start = data.len() as u64;
            data.resize(data.len() + shape[0] * shape[1], e + 100);
            laid.push(Laid {
                name: format!("e{e}.{part}"),
                dtype: dtype.into(),
                shape: shape.into(),
                range: start..data.len() as u64,
            });
        }
    }
    let mut file = header(laid, &BTreeMap::new(), 8).unwrap();
    file.extend(data);
    fs::write(source.join("a.safetensors"), file).unwrap();
    let format = BlockFloat {
        block: [32, 32],
        inputs: None,
        experts: None,
    };
    let (theirs, ways) = (catalog::<One, _>(&format, &source), Ways::default());
    let (copy, writing) = (dir.0.join("copy"), Writing::default());
    write_with(&theirs, &source, &ways, &copy, &writing, &Inverted).unwrap();
    let places = Places::read(&copy).unwrap();
    assert_eq!(places.raw("e0.weight").unwrap().dtype, "I8");
    assert_eq!(places.raw("e0.scale").unwrap().dtype, "F8_E8M0");
    assert!(verify(&copy, &theirs, &source, &ways).is_err());
    verify_among(&copy, &theirs, &source, &ways, &[Inverted]).unwrap();
}
