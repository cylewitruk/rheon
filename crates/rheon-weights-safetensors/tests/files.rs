//! Reading, mapping, validating and writing safetensors files.

use std::{
    assert_matches,
    collections::BTreeMap,
    fs,
    io::{self, Write},
    path::{Path, PathBuf},
    thread,
};

use rheon_core::{
    DType, Error as CoreError, TensorDesc, TensorFile, TensorSource as _, TensorView,
};
use rheon_weights_safetensors::{
    Checkpoint, Error, HeaderError, IndexError, Laid, Places, Safetensors, Streaming, TensorError,
    header, save, write,
};

/// A file with `header` (JSON) and `data`, framed as safetensors.
fn raw(header: &str, data: &[u8]) -> Vec<u8> {
    let mut out = (header.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(header.as_bytes());
    out.extend_from_slice(data);
    out
}

fn view(dtype: DType, shape: &[usize], bytes: &'static [u8]) -> TensorView<'static> {
    TensorView::new(TensorDesc::new(dtype, shape), bytes).unwrap()
}

/// A file holding the one-byte tensor `name`.
fn one_byte(name: &str, byte: u8) -> Vec<u8> {
    let bytes = [byte];
    let tensor = TensorView::new(TensorDesc::new(DType::U8, [1]), &bytes).unwrap();
    write([(name, tensor)], &BTreeMap::new()).unwrap()
}

/// The error from parsing a file with `header` and `data`.
fn rejected(header: &str, data: &[u8]) -> Error {
    match Safetensors::parse(raw(header, data)) {
        Err(error) => error,
        other => panic!("expected a rejection, got {other:?}"),
    }
}

/// [`rejected`] for a file with a single tensor `t`.
fn rejected_tensor(dtype: &str, shape: &str, offsets: &str, data: &[u8]) -> Error {
    rejected(
        &format!(r#"{{"t":{{"dtype":"{dtype}","shape":{shape},"data_offsets":{offsets}}}}}"#),
        data,
    )
}

#[test]
fn written_tensors_read_back() {
    let metadata = BTreeMap::from([("format".to_owned(), "test".to_owned())]);
    let bytes = write(
        [
            ("small", view(DType::U8, &[3], &[7, 8, 9])),
            ("wide", view(DType::U32, &[1], &[1, 0, 0, 0])),
            ("scalar", view(DType::BF16, &[], &[0x80, 0x3F])),
            ("empty", view(DType::F32, &[0, 4], &[])),
        ],
        &metadata,
    )
    .unwrap();
    let file = Safetensors::parse(bytes).unwrap();
    assert_eq!(
        file.names().collect::<Vec<_>>(),
        ["empty", "scalar", "small", "wide"]
    );
    assert_eq!(file.get("small").unwrap().bytes(), [7, 8, 9]);
    assert_eq!(file.get("wide").unwrap().bytes(), [1, 0, 0, 0]);
    assert_eq!(file.get("scalar").unwrap().desc().shape, [0usize; 0]);
    assert_eq!(file.get("empty").unwrap().desc().shape, [0, 4]);
    assert!(file.get("missing").is_none());
    assert_eq!(file.metadata(), &metadata);
}

#[test]
fn written_data_starts_aligned_with_wide_elements_first() {
    let bytes = write(
        [
            ("a", view(DType::U8, &[1], &[9])),
            ("b", view(DType::U32, &[1], &[1, 2, 3, 4])),
        ],
        &BTreeMap::new(),
    )
    .unwrap();
    let header = usize::try_from(u64::from_le_bytes(bytes[..8].try_into().unwrap())).unwrap();
    assert!(header.is_multiple_of(8));
    assert_eq!(bytes[8 + header..], [1, 2, 3, 4, 9]);
}

#[test]
fn writer_refuses_repeated_and_reserved_names() {
    let tensor = || view(DType::U8, &[1], &[1]);
    for names in [["x", "x"], ["x", "__metadata__"]] {
        let written = write(names.map(|name| (name, tensor())), &BTreeMap::new());
        assert_matches!(written, Err(Error::Header(HeaderError::Name(_))));
    }
}

#[test]
fn writer_refuses_a_header_its_reader_would_refuse() {
    let metadata = BTreeMap::from([("notes".to_owned(), "x".repeat(100_000_000))]);
    assert_matches!(
        write([], &metadata),
        Err(Error::Header(HeaderError::TooLarge(_)))
    );
}

#[test]
fn dimensions_preserve_the_tensor_and_byte_count() {
    let header = r#"{"x":{"dtype":"F32","shape":[2],"data_offsets":[0,4]}}"#;
    assert_matches!(Safetensors::parse(raw(header, &[0;4])),
        Err(Error::Tensor(TensorError::Dimensions {name, dtype, shape, bytes:Some(4),expected:Some(8)}))
            if name == "x" && dtype == "F32" && shape == [2]);
}

#[test]
fn malformed_headers_are_rejected() {
    assert_matches!(
        Safetensors::parse(vec![1, 2, 3]),
        Err(Error::Header(HeaderError::Short))
    );
    let mut past_end = raw("{}", &[]);
    past_end[0] = 200;
    assert_matches!(
        Safetensors::parse(past_end),
        Err(Error::Header(HeaderError::PastEnd))
    );
    let mut huge = raw("{}", &[]);
    huge[..8].fill(0xFF);
    assert_matches!(
        Safetensors::parse(huge),
        Err(Error::Header(HeaderError::TooLarge(_)))
    );

    assert_matches!(rejected(" {}", &[]), Error::Header(HeaderError::Start));
    assert_matches!(rejected("[1]", &[]), Error::Header(HeaderError::Start));
    assert_matches!(rejected("{oops", &[]), Error::Header(HeaderError::Json(_)));
    // Entries are objects, not arrays of the same fields.
    assert_matches!(
        rejected(r#"{"t":["U8",[1],[0,1]]}"#, &[0]),
        Error::Header(HeaderError::Json(_))
    );
}

/// As MLX writes it.
#[test]
fn metadata_may_be_null() {
    let file = raw(
        r#"{"__metadata__":null,"t":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#,
        &[7],
    );
    let file = Safetensors::parse(file).unwrap();
    assert_eq!(file.metadata(), &BTreeMap::new());
    assert_eq!(file.get("t").unwrap().bytes(), [7]);
    let m = r#""__metadata__":null"#;
    assert_matches!(
        rejected(&format!("{{{m},{m}}}"), &[]),
        Error::Header(HeaderError::Json(_))
    );
}

#[test]
fn repeated_keys_are_rejected() {
    let t = r#""t":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}"#;
    assert_matches!(
        rejected(&format!("{{{t},{t}}}"), &[0]),
        Error::Header(HeaderError::Json(_))
    );
    let m = r#""__metadata__":{}"#;
    assert_matches!(
        rejected(&format!("{{{m},{m}}}"), &[]),
        Error::Header(HeaderError::Json(_))
    );
    assert_matches!(
        rejected(r#"{"__metadata__":{"a":"1","a":"2"}}"#, &[]),
        Error::Header(HeaderError::Json(_))
    );
}

#[test]
fn bad_tensor_entries_are_rejected() {
    assert_matches!(
        rejected_tensor("C64", "[1]", "[0,8]", &[0; 8]),
        Error::Tensor(TensorError::Dtype { .. })
    );
    assert_matches!(
        rejected_tensor("I64", "[2]", "[0,8]", &[0; 8]),
        Error::Tensor(TensorError::Dimensions { .. })
    );
    assert_matches!(
        rejected_tensor("F32", "[2]", "[0,4]", &[0; 4]),
        Error::Tensor(TensorError::Dimensions { .. })
    );
    assert_matches!(
        rejected_tensor("F32", "[1]", "[0,4]", &[0; 2]),
        Error::Tensor(TensorError::Range { .. })
    );
    assert_matches!(
        rejected_tensor("F32", "[1]", "[4,0]", &[0; 4]),
        Error::Tensor(TensorError::Range { .. })
    );
    assert_matches!(
        rejected_tensor("F32", "[-1]", "[0,4]", &[0; 4]),
        Error::Header(HeaderError::Json(_))
    );
    // Sizes and offsets that would overflow if they were multiplied or added unchecked.
    let max = usize::MAX;
    assert_matches!(
        rejected_tensor("F32", &format!("[{max},2]"), "[0,4]", &[0; 4]),
        Error::Tensor(TensorError::Dimensions { .. })
    );
    assert_matches!(
        rejected_tensor("U8", "[1]", &format!("[{},{max}]", max - 1), &[0]),
        Error::Tensor(TensorError::Range { .. })
    );
}

#[test]
fn tensors_must_cover_the_data_exactly() {
    let two = |a: &str, b: &str, data: &[u8]| {
        rejected(
            &format!(
                r#"{{"a":{{"dtype":"U8","shape":[2],"data_offsets":{a}}},
                    "b":{{"dtype":"U8","shape":[2],"data_offsets":{b}}}}}"#
            ),
            data,
        )
    };
    assert_matches!(
        two("[0,2]", "[1,3]", &[0; 3]),
        Error::Tensor(TensorError::Overlap(_))
    );
    assert_matches!(
        two("[0,2]", "[3,5]", &[0; 5]),
        Error::Tensor(TensorError::Gap(_))
    );
    assert_matches!(
        two("[1,3]", "[3,5]", &[0; 5]),
        Error::Tensor(TensorError::Gap(_))
    );
    assert_matches!(
        two("[0,2]", "[2,4]", &[0; 5]),
        Error::Header(HeaderError::TrailingData)
    );
    // An empty tensor inside another one.
    let inside = r#"{"a":{"dtype":"U8","shape":[2],"data_offsets":[0,2]},
                    "e":{"dtype":"U8","shape":[0],"data_offsets":[1,1]}}"#;
    assert_matches!(
        rejected(inside, &[0; 2]),
        Error::Tensor(TensorError::Overlap(_))
    );
}

/// A fresh directory for one test, removed when dropped.
struct TempDir(PathBuf);

impl TempDir {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("rheon-{name}-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn put(&self, name: &str, bytes: &[u8]) -> PathBuf {
        let path = self.0.join(name);
        fs::write(&path, bytes).unwrap();
        path
    }

    /// Writes the index, sending each tensor to a shard.
    fn index(&self, weight_map: &[(&str, &str)]) {
        let map: Vec<String> = weight_map
            .iter()
            .map(|(name, file)| format!(r#""{name}":"{file}""#))
            .collect();
        self.put(
            "model.safetensors.index.json",
            format!(r#"{{"weight_map":{{{}}}}}"#, map.join(",")).as_bytes(),
        );
    }

    fn path(&self) -> &Path {
        &self.0
    }

    /// The error from reading this directory as a checkpoint.
    fn rejected(&self) -> Error {
        match Checkpoint::read(self.path()) {
            Err(error) => error,
            other => panic!("expected a rejection, got {other:?}"),
        }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn reading_and_mapping_agree() {
    let dir = TempDir::new("agree");
    let path = dir.put("one.safetensors", &one_byte("x", 5));
    let read = Safetensors::read(&path).unwrap();
    // SAFETY: the file belongs to this test, which doesn't change it.
    let mapped = unsafe { Safetensors::map(&path) }.unwrap();
    assert_eq!(read.get("x"), mapped.get("x"));
    // SAFETY: as above.
    let checkpoint = unsafe { Checkpoint::map(dir.path()) }.unwrap();
    assert_eq!(checkpoint.get("x"), read.get("x"));
}

#[test]
fn errors_name_the_file() {
    let dir = TempDir::new("named");
    let missing = dir.path().join("absent.safetensors");
    let Err(Error::File { path, source }) = Safetensors::read(&missing) else {
        panic!("expected the file path")
    };
    assert_eq!(path, missing);
    assert_matches!(*source, Error::Io(error) if error.kind() == io::ErrorKind::NotFound);

    let path = dir.put("broken.safetensors", &raw("{oops", &[]));
    assert_matches!(
        Safetensors::read(&path),
        Err(Error::File { path, .. }) if path.ends_with("broken.safetensors")
    );
}

#[test]
fn checkpoint_follows_the_index() {
    let dir = TempDir::new("index");
    dir.put("one.safetensors", &one_byte("x", 1));
    dir.put("two.safetensors", &one_byte("y", 2));
    dir.put("unlisted.safetensors", &one_byte("z", 3));
    dir.index(&[("x", "one.safetensors"), ("y", "two.safetensors")]);
    let checkpoint = Checkpoint::read(dir.path()).unwrap();
    assert_eq!(checkpoint.len(), 2);
    assert_eq!(checkpoint.get("x").unwrap().bytes(), [1]);
    assert_eq!(checkpoint.get("y").unwrap().bytes(), [2]);
    assert!(checkpoint.get("z").is_none());
}

#[test]
fn checkpoint_without_an_index_reads_every_shard() {
    let dir = TempDir::new("no-index");
    dir.put("a.safetensors", &one_byte("x", 1));
    dir.put("b.safetensors", &one_byte("y", 2));
    dir.put("notes.txt", b"ignored");
    let checkpoint = Checkpoint::read(dir.path()).unwrap();
    let mut names: Vec<_> = checkpoint.names().collect();
    names.sort_unstable();
    assert_eq!(names, ["x", "y"]);
}

#[test]
fn inconsistent_checkpoints_are_rejected() {
    let dir = TempDir::new("twice");
    dir.put("a.safetensors", &one_byte("x", 1));
    dir.put("b.safetensors", &one_byte("x", 2));
    assert_matches!(dir.rejected(), Error::Index(IndexError::Duplicate { .. }));

    let dir = TempDir::new("absent");
    dir.put("a.safetensors", &one_byte("x", 1));
    dir.index(&[("x", "a.safetensors"), ("missing", "a.safetensors")]);
    assert_matches!(Checkpoint::read(dir.path()), Err(Error::Index(IndexError::Missing { name, file })) if name == "missing" && file == "a.safetensors");
}

#[test]
fn an_index_cannot_reach_outside_its_directory() {
    let outside = TempDir::new("outside");
    let target = outside.put("secret.safetensors", &one_byte("x", 1));
    let dir = TempDir::new("inside");
    for shard in [
        target.to_str().unwrap(),
        "../secret.safetensors",
        "sub/secret.safetensors",
        "secret.safetensors/",
        "..",
        "",
    ] {
        dir.index(&[("x", shard)]);
        assert_matches!(
            dir.rejected(),
            Error::File { source, .. }
                if matches!(*source, Error::Index(IndexError::Shard(_)))
        );
    }
}

#[cfg(unix)]
#[test]
fn a_shard_may_be_a_symlink() {
    let store = TempDir::new("store");
    let target = store.put("blob", &one_byte("x", 4));
    let dir = TempDir::new("links");
    std::os::unix::fs::symlink(target, dir.path().join("model.safetensors")).unwrap();
    let checkpoint = Checkpoint::read(dir.path()).unwrap();
    assert_eq!(checkpoint.get("x").unwrap().bytes(), [4]);
}

#[test]
fn places_find_what_a_checkpoint_reads() {
    let dir = TempDir::new("places");
    let wide = write(
        [
            ("w", view(DType::U32, &[2], &[1, 0, 0, 0, 2, 0, 0, 0])),
            ("b", view(DType::U8, &[3], &[7, 8, 9])),
        ],
        &BTreeMap::new(),
    )
    .unwrap();
    dir.put("a.safetensors", &wide);
    dir.put("b.safetensors", &one_byte("x", 5));
    let places = Places::read(dir.path()).unwrap();
    let checkpoint = Checkpoint::read(dir.path()).unwrap();
    assert_eq!(places.files(), ["a.safetensors", "b.safetensors"]);
    for name in ["w", "b", "x"] {
        let place = places.get(name).unwrap();
        let file = fs::read(dir.path().join(&places.files()[place.file])).unwrap();
        let at = |n: u64| usize::try_from(n).unwrap();
        let bytes = &file[at(place.range.start)..at(place.range.end)];
        let read = checkpoint.get(name).unwrap();
        assert_eq!((place.desc, bytes), (read.desc(), read.bytes()), "{name}");
    }
    assert!(places.get("missing").is_none());
    // The same files elsewhere have the same places; others don't.
    let copy = TempDir::new("places-copy");
    copy.put("a.safetensors", &wide);
    copy.put("b.safetensors", &one_byte("x", 5));
    assert_eq!(Places::read(copy.path()).unwrap(), places);
    copy.put("b.safetensors", &one_byte("y", 5));
    assert_ne!(Places::read(copy.path()).unwrap(), places);
}

#[test]
fn places_check_headers_as_reading_does() {
    let dir = TempDir::new("places-bad");
    let header = r#"{"t":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#;
    // Data past the last tensor, and too little data.
    for (file, data) in [("gap.safetensors", &[1, 2][..]), ("short.safetensors", &[])] {
        let path = dir.put(file, &raw(header, data));
        assert!(Safetensors::read(&path).is_err(), "{file}");
        assert_matches!(Places::read(dir.path()), Err(Error::File { path, .. }) if path.ends_with(file));
        fs::remove_file(path).unwrap();
    }
    // A header longer than its file is refused before it is read.
    let mut past = 1000_u64.to_le_bytes().to_vec();
    past.extend_from_slice(b"{}");
    let path = dir.put("past.safetensors", &past);
    assert_matches!(Places::read(dir.path()), Err(Error::File { path, .. }) if path.ends_with("past.safetensors"));
    fs::remove_file(path).unwrap();
    dir.put("long.safetensors", &u64::MAX.to_le_bytes());
    assert_matches!(Places::read(dir.path()), Err(Error::File { path, .. }) if path.ends_with("long.safetensors"));
}

#[test]
fn tensors_of_other_types_are_kept_as_their_bytes() {
    let header = r#"{"a":{"dtype":"I64","shape":[2],"data_offsets":[0,16]},"b":{"dtype":"U8","shape":[1],"data_offsets":[16,17]}}"#;
    let data: Vec<u8> = [7_i64.to_le_bytes(), (-3_i64).to_le_bytes()]
        .concat()
        .into_iter()
        .chain([5])
        .collect();
    let file = Safetensors::parse(raw(header, &data)).unwrap();
    assert!(file.get("a").is_none());
    assert_eq!(
        (file.len(), file.names().collect::<Vec<_>>()),
        (2, vec!["b", "a"])
    );
    let a = file.raw("a").unwrap();
    assert_eq!((a.dtype, a.shape, a.bytes), ("I64", &[2][..], &data[..16]));
    assert!(file.raw("b").is_none());
    assert_eq!(file.get("b").unwrap().bytes(), [5]);
    // Places find them too, and checkpoints read them.
    let dir = TempDir::new("raw");
    dir.put("model.safetensors", &raw(header, &data));
    let places = rheon_weights_safetensors::Places::read(&dir.0).unwrap();
    let place = places.raw("a").unwrap();
    assert_eq!(
        (
            place.dtype,
            place.shape,
            place.range.end - place.range.start
        ),
        ("I64", &[2][..], 16)
    );
    let checkpoint = rheon_weights_safetensors::Checkpoint::read(&dir.0).unwrap();
    assert_eq!(checkpoint.raw("a").unwrap().bytes, &data[..16]);
}

#[test]
fn small_floats_and_their_scales_are_kept_as_their_bytes() {
    let header = concat!(
        r#"{"v":{"dtype":"F8_E4M3","shape":[2,3],"data_offsets":[0,6]},"#,
        r#""s":{"dtype":"F8_E8M0","shape":[2,1],"data_offsets":[6,8]},"#,
        r#""p":{"dtype":"I8","shape":[2,2],"data_offsets":[8,12]},"#,
        r#""w":{"dtype":"I64","shape":[2],"data_offsets":[12,28]}}"#
    );
    let data: Vec<u8> = (0..28).collect();
    let file = Safetensors::parse(raw(header, &data)).unwrap();
    for (name, dtype, shape, bytes) in [
        ("v", "F8_E4M3", [2, 3], 0..6),
        ("s", "F8_E8M0", [2, 1], 6..8),
        ("p", "I8", [2, 2], 8..12),
    ] {
        let found = file.raw(name).unwrap();
        assert_eq!((found.dtype, found.shape), (dtype, &shape[..]));
        // As bytes, each is as wide as it has values.
        let any = file.any(name).unwrap();
        assert_eq!(any.desc(), &TensorDesc::new(DType::U8, shape));
        assert_eq!(any.bytes(), &data[bytes]);
    }
    assert_eq!(
        file.any("w").unwrap().desc(),
        &TensorDesc::new(DType::U8, [16])
    );
}

fn laid(name: &str, range: std::ops::Range<u64>) -> Laid {
    let len = usize::try_from(range.end - range.start).unwrap();
    Laid::new(name, &TensorDesc::new(DType::U8, [len]), range)
}

#[test]
fn a_streamed_file_is_read_back_with_its_data_aligned() {
    let tensors = [laid("a", 0..3), laid("b", 3..8)];
    let mut file = Streaming::new(Vec::new(), &tensors, &BTreeMap::new(), 4096).unwrap();
    file.write(&[1, 2, 3]).unwrap();
    file.write(&[4, 5, 6, 7, 8]).unwrap();
    let bytes = file.finish().unwrap();
    assert_eq!(bytes.len(), 4096 + 8);
    let read = Safetensors::parse(bytes).unwrap();
    assert_eq!(read.get("b").unwrap().bytes(), [4, 5, 6, 7, 8]);
}

#[test]
fn laid_out_tensors_with_gaps_or_out_of_order_are_refused() {
    let none = BTreeMap::new();
    assert_matches!(
        header([laid("a", 1..3)], &none, 8),
        Err(Error::Tensor(TensorError::Start { .. }))
    );
    assert_matches!(
        header([laid("a", 0..3), laid("b", 4..5)], &none, 8),
        Err(Error::Tensor(TensorError::Start { .. }))
    );
    assert_matches!(
        header([laid("a", 0..3), laid("a", 3..5)], &none, 8),
        Err(Error::Header(HeaderError::Name(_)))
    );
    assert_matches!(
        header([laid("a", 0..3)], &none, 12),
        Err(Error::Header(HeaderError::Alignment(12)))
    );
}

#[test]
fn a_header_padded_past_the_formats_limit_is_refused_before_it_is_made() {
    let got = header([laid("a", 0..3)], &BTreeMap::new(), 1 << 40);
    assert_matches!(got, Err(Error::Header(HeaderError::TooLarge(_))));
}

/// A writer that fails once it has taken `room` bytes, after taking part of the write that doesn't fit.
struct Full {
    room: usize,
    taken: Vec<u8>,
}

impl Write for Full {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        let fits = bytes.len().min(self.room - self.taken.len());
        if fits == 0 {
            return Err(io::ErrorKind::StorageFull.into());
        }
        self.taken.extend_from_slice(&bytes[..fits]);
        Ok(fits)
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[test]
fn a_stream_whose_write_failed_takes_no_more_and_never_finishes() {
    let tensors = [laid("a", 0..8)];
    // Room for the header and half the data.
    let room = header(tensors.iter().cloned(), &BTreeMap::new(), 8)
        .unwrap()
        .len()
        + 4;
    let full = Full {
        room,
        taken: Vec::new(),
    };
    let mut file = Streaming::new(full, &tensors, &BTreeMap::new(), 8).unwrap();
    assert!(file.write(&[1; 8]).is_err());
    assert!(file.write(&[1; 4]).is_err());
    assert!(file.finish().is_err());
}

#[test]
fn a_tensor_of_a_type_rheon_has_no_dtype_for_is_written_as_the_format_names_it() {
    let tensors = [Laid {
        name: "steps".into(),
        dtype: "I64".into(),
        shape: vec![2],
        range: 0..16,
    }];
    let metadata = BTreeMap::from([("format".to_owned(), "mlx".to_owned())]);
    let mut file = Streaming::new(Vec::new(), &tensors, &metadata, 8).unwrap();
    let payload: Vec<u8> = (0..16).collect();
    file.write(&payload).unwrap();
    let dir = TempDir::new("raw-laid");
    dir.put("a.safetensors", &file.finish().unwrap());
    let places = Places::read(&dir.0).unwrap();
    let raw = places.raw("steps").unwrap();
    assert_eq!((raw.dtype, raw.shape), ("I64", &[2][..]));
    assert_eq!(places.metadata(0), Some(&metadata));
    let read = Safetensors::parse(fs::read(dir.0.join("a.safetensors")).unwrap()).unwrap();
    assert_eq!(read.raw("steps").unwrap().bytes, &payload[..]);
    // Bytes that don't match the type and shape, or a type the format doesn't size, are refused.
    let wrong = Laid {
        range: 0..12,
        ..tensors[0].clone()
    };
    assert_matches!(
        header([wrong], &BTreeMap::new(), 8),
        Err(Error::Tensor(TensorError::Dimensions { .. }))
    );
    let unknown = Laid {
        dtype: "Q4".into(),
        ..tensors[0].clone()
    };
    assert_matches!(
        header([unknown], &BTreeMap::new(), 8),
        Err(Error::Tensor(TensorError::Dtype { .. }))
    );
    // A dimension of none is no bytes, however large the others, of a raw type or a known one.
    for dtype in ["I64", "U8"] {
        let empty = Laid {
            name: "none".into(),
            dtype: dtype.into(),
            shape: vec![usize::MAX, 0],
            range: 0..0,
        };
        header([empty], &BTreeMap::new(), 8).unwrap();
    }
}

/// A file saved over another replaces it whole, leaves nothing beside it, and reads back as the same tensors and metadata.
#[test]
fn a_saved_file_replaces_the_one_there_and_reads_back_the_same() {
    let dir = TempDir::new("saved");
    let path = dir.0.join("terms.safetensors");
    let mut file = TensorFile::default();
    let floats: Vec<u8> = [1.5_f32, -2.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    file.insert("a.b".into(), TensorDesc::new(DType::F32, [2]), floats)
        .unwrap();
    file.metadata.insert("kind".into(), "low_rank".into());
    fs::write(&path, b"what was there").unwrap();
    save(&path, &file).unwrap();
    assert_eq!(fs::read_dir(&dir.0).unwrap().count(), 1);
    let read = Safetensors::read(&path).unwrap();
    assert_eq!(read.to_file().unwrap(), file);
    // Two tensors of one name can't be.
    let again = file.insert("a.b".into(), TensorDesc::new(DType::F32, [0]), Vec::new());
    assert_matches!(again, Err(CoreError::Request(_)));
}

/// Saves of one path at once, of files of other lengths, each leave a whole file there, and nothing beside it.
#[test]
fn saves_at_once_each_leave_a_whole_file() {
    let dir = TempDir::new("at-once");
    let path = dir.0.join("terms.safetensors");
    let files: Vec<TensorFile> = [1000_usize, 10]
        .into_iter()
        .map(|n| {
            let mut file = TensorFile::default();
            let floats: Vec<u8> = (0..n)
                .flat_map(|v| f32::from(u16::try_from(v).unwrap()).to_le_bytes())
                .collect();
            file.insert("w".into(), TensorDesc::new(DType::F32, [n]), floats)
                .unwrap();
            file
        })
        .collect();
    thread::scope(|scope| {
        for file in &files {
            let path = &path;
            scope.spawn(move || {
                for _ in 0..20 {
                    save(path, file).unwrap();
                }
            });
        }
    });
    let read = Safetensors::read(&path).unwrap().to_file().unwrap();
    assert!(files.contains(&read));
    assert_eq!(fs::read_dir(&dir.0).unwrap().count(), 1);
}
