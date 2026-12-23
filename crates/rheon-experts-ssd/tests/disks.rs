//! Reading experts from a checkpoint's files, and from copies of them.

#![cfg(unix)]

use std::{assert_matches, collections::BTreeMap, fs, io, path::Path, sync::Arc};

use rheon_backend_cpu::Backend;
use rheon_core::{
    Activations, Backend as _, Batch as _, Completion as _, DType, Dense, Error, Expert,
    ExpertCatalog, ExpertStore as _, Priority, Queue as _, Resource, Set, Signal as _, TensorDesc,
    TensorView,
};
use rheon_experts::{AccessError, Home, OnDemand, Reader as _, Stacked, Stacks, Ways};
use rheon_experts_ssd::{
    Contiguous, Disks, ReadFailure, Safetensors, SourceError,
    contiguous::{self, VerificationError, Writing},
};
use rheon_quant_mlx::{Affine, AffineLayout, AffineParams, AffineTensors};
use rheon_testing::cause;
use rheon_weights_safetensors::write;

mod common;

use common::{SHAPES, Source, TempDir, catalog, key, record, tensor};

#[test]
fn disks_read_what_the_checkpoint_holds() {
    let dir = TempDir::checkpoint("holds");
    let catalog = catalog();
    let disks = Disks::new(Arc::clone(&catalog))
        .with(Safetensors::open(dir.path()).unwrap())
        .unwrap();
    assert_eq!([0, 1, 2].map(|e| disks.has(key(e))), [true, true, false]);
    let missing = disks.parts(key(2)).unwrap_err();
    assert_matches!(cause::<AccessError>(&missing), AccessError::Missing { key: absent } if *absent == key(2));
    assert_eq!(*disks.read(key(1), 1).unwrap(), tensor(1, 1).2);
    // A piece, and one past its part.
    let mut piece = [0; 2];
    disks.read_into(key(0), 0, 3, &mut piece).unwrap();
    assert_eq!(piece, tensor(0, 0).2[3..5]);
    assert_matches!(
        disks.read_into(key(0), 0, 5, &mut piece),
        Err(Error::Mismatch(_))
    );
    assert_matches!(
        disks.read_into(key(0), 2, 0, &mut piece),
        Err(Error::Request(_))
    );

    for (threads, piece) in [(0, 0), (2, 2)] {
        let store = OnDemand::new(
            Arc::new(Backend::new()),
            2,
            Disks::new(Arc::clone(&catalog))
                .with(Safetensors::open(dir.path()).unwrap())
                .unwrap(),
        )
        .unwrap()
        .with_pieces(piece)
        .with_workers(threads)
        .unwrap();
        let leases = store.request(0, &[0, 1], Priority::Demand).unwrap();
        for (lease, expert) in leases.iter().zip([0, 1]) {
            lease.loaded().wait_host().unwrap();
            assert_eq!(
                lease.buffer().to_bytes(),
                record(&catalog, expert),
                "{threads} {expert}"
            );
        }
    }
}

#[test]
fn copies_are_read_alike_and_must_match() {
    let (dir, copy) = (TempDir::checkpoint("first"), TempDir::checkpoint("copy"));
    let catalog = catalog();
    let model = Safetensors::open(dir.path()).unwrap();
    let mirror = Safetensors::open(copy.path()).unwrap().of(&model).unwrap();
    let disks = Disks::new(Arc::clone(&catalog))
        .with(model)
        .unwrap()
        .with(mirror)
        .unwrap();
    // One read at a time goes to the first.
    let read: usize = [(0, 0), (0, 1), (1, 0), (1, 1)]
        .iter()
        .map(|&(e, m)| disks.read(key(e), m).unwrap().len())
        .sum();
    assert_eq!(disks.bytes(), [read as u64, 0]);

    let other = TempDir::new("other");
    other.put("a.safetensors", &[(0, 0, None), (0, 1, None), (1, 0, None)]);
    other.put("b.safetensors", &[(2, 1, None)]);
    let model = Safetensors::open(dir.path()).unwrap();
    let got = Safetensors::open(other.path()).unwrap().of(&model);
    assert_matches!(
        cause::<VerificationError>(&got.unwrap_err()),
        VerificationError::OriginFile { .. }
    );
}

#[test]
fn tensors_unlike_the_catalog_are_refused() {
    let catalog = catalog();
    // As many bytes, on their side.
    let turned = TempDir::new("turned");
    turned.put(
        "a.safetensors",
        &[
            (0, 0, Some(TensorDesc::new(DType::U8, [3, 2]))),
            (0, 1, None),
        ],
    );
    assert_matches!(
        Safetensors::open(turned.path())
            .and_then(|source| Disks::new(Arc::clone(&catalog)).with(source)),
        Err(Error::Mismatch(_))
    );

    let half = TempDir::new("half");
    half.put("a.safetensors", &[(0, 0, None)]);
    let got = Safetensors::open(half.path()).and_then(|source| Disks::new(catalog).with(source));
    assert_matches!(
        cause::<SourceError>(&got.unwrap_err()),
        SourceError::Incomplete { .. }
    );
}

#[test]
fn stacked_experts_are_read_from_their_slices() {
    let stacks = Stacks::new("experts", "switch");
    let stacked = |m: usize| {
        let bytes: Vec<u8> = (0..3).flat_map(|e| tensor(e, m).2).collect();
        let [rows, cols] = SHAPES[m];
        let name = format!("switch.{}.weight", ["a", "b"][m]);
        (name, TensorDesc::new(DType::U8, [3, rows, cols]), bytes)
    };
    let tensors = [stacked(0), stacked(1)];
    let source = Stacked {
        source: Source(
            (tensors.iter())
                .map(|(name, desc, bytes)| (name.clone(), (desc.clone(), bytes.clone())))
                .collect(),
        ),
        stacks: stacks.clone(),
    };
    let names: Vec<Vec<String>> = (0..3)
        .map(|e| vec![format!("experts.{e}.a"), format!("experts.{e}.b")])
        .collect();
    let mut catalog = ExpertCatalog::default();
    catalog.add(&Dense, &source, 0, (), &names).unwrap();
    let catalog = Arc::new(catalog);

    let dir = TempDir::new("stacked");
    let views = (tensors.iter())
        .map(|(name, desc, bytes)| (name.as_str(), TensorView::new(desc.clone(), bytes).unwrap()));
    let file = write(views, &BTreeMap::new()).unwrap();
    fs::write(dir.path().join("s.safetensors"), file).unwrap();
    let disks = Disks::new(Arc::clone(&catalog))
        .kept(&Ways::from(stacks.clone()))
        .with(Safetensors::open(dir.path()).unwrap())
        .unwrap();
    for e in [0, 2] {
        for m in 0..2 {
            assert_eq!(*disks.read(key(e.into()), m).unwrap(), tensor(e, m).2);
        }
    }
    // A piece inside the last expert's slice, and one past its end.
    let mut piece = [0; 2];
    disks.read_into(key(2), 0, 3, &mut piece).unwrap();
    assert_eq!(piece, tensor(2, 0).2[3..5]);
    assert_matches!(
        disks.read_into(key(2), 0, 5, &mut piece),
        Err(Error::Mismatch(_))
    );
    // Without the stacks, no expert is there.
    let plain = Disks::new(Arc::clone(&catalog))
        .with(Safetensors::open(dir.path()).unwrap())
        .unwrap();
    assert!(!plain.has(key(0)));

    let store = OnDemand::new(Arc::new(Backend::new()), 2, disks)
        .unwrap()
        .with_pieces(2);
    let leases = store.request(0, &[0, 2], Priority::Demand).unwrap();
    for (lease, expert) in leases.iter().zip([0, 2]) {
        lease.loaded().wait_host().unwrap();
        assert_eq!(lease.buffer().to_bytes(), record(&catalog, expert));
    }
}

/// One matrix of `[2, 32]`.
struct One;

impl Expert for One {
    type Params = ();

    fn shapes((): &()) -> Vec<[usize; 2]> {
        vec![[2, 32]]
    }

    fn activations((): &()) -> Activations {
        Activations {
            dtype: DType::BF16,
            width: 32,
        }
    }
}

#[test]
fn a_stack_quantized_unlike_the_default_keeps_its_own_bits() {
    // Three experts' matrices in 8 bits, in groups of 32, where others have 4; and expert 0's own, which comes first, in 4 by its own
    // override, which comes before its stack's.
    let (four, eight) = (
        AffineParams::new(4, 32).unwrap(),
        AffineParams::new(8, 32).unwrap(),
    );
    let format = Affine {
        default: Some(four),
        overrides: [
            ("l.switch.up".to_owned(), Some(eight)),
            ("l.experts.0.up".to_owned(), Some(four)),
        ]
        .into(),
    };
    let parts = [
        ("weight", TensorDesc::new(DType::U32, [3, 2, 8])),
        ("scales", TensorDesc::new(DType::BF16, [3, 2, 1])),
        ("biases", TensorDesc::new(DType::BF16, [3, 2, 1])),
    ];
    let own = [
        ("weight", TensorDesc::new(DType::U32, [2, 4])),
        ("scales", TensorDesc::new(DType::BF16, [2, 1])),
        ("biases", TensorDesc::new(DType::BF16, [2, 1])),
    ];
    let made = |name: String, at: usize, desc: &TensorDesc| {
        let bytes = (0..desc.byte_len()).map(|i| u8::try_from((i * 7 + at * 31) % 251).unwrap());
        (name, desc.clone(), bytes.collect::<Vec<u8>>())
    };
    let stacked = (parts.iter().enumerate())
        .map(|(at, (part, desc))| made(format!("l.switch.up.{part}"), at, desc));
    let own = (own.iter().enumerate())
        .map(|(at, (part, desc))| made(format!("l.experts.0.up.{part}"), at + 3, desc));
    let tensors: Vec<(String, TensorDesc, Vec<u8>)> = stacked.chain(own).collect();
    let stacks = Stacks::new("experts", "switch");
    let source = Stacked {
        source: Source(
            (tensors.iter())
                .map(|(name, desc, bytes)| (name.clone(), (desc.clone(), bytes.clone())))
                .collect(),
        ),
        stacks: stacks.clone(),
    };
    let slice = |part: usize, e: usize| {
        let len = tensors[part].2.len() / 3;
        tensors[part].2[e * len..(e + 1) * len].to_vec()
    };
    // In memory.
    let Ok(AffineTensors::Quantized {
        params,
        weight,
        scales,
        biases,
        ..
    }) = rheon_core::QuantFormat::matrix(&format, &source, "l.experts.2.up", None)
    else {
        panic!("a quantized matrix");
    };
    assert_eq!(params, eight);
    for (part, view) in [weight, scales, biases].iter().enumerate() {
        assert_eq!(view.bytes(), slice(part, 2), "{part}");
    }
    // From the catalog, and from disk.
    let names: Vec<Vec<String>> = (0..3).map(|e| vec![format!("l.experts.{e}.up")]).collect();
    let mut catalog = ExpertCatalog::<Set<One, Affine, ()>>::default();
    catalog.add(&format, &source, 0, (), &names).unwrap();
    let layout = catalog.layout(key(2)).unwrap().matrices()[0].layout;
    assert_matches!(layout, AffineLayout::Quantized { params, .. } if params == eight);
    let layout = catalog.layout(key(0)).unwrap().matrices()[0].layout;
    assert_matches!(layout, AffineLayout::Quantized { params, .. } if params.bits() == 4);
    let dir = TempDir::new("quantized");
    let views = (tensors.iter())
        .map(|(name, desc, bytes)| (name.as_str(), TensorView::new(desc.clone(), bytes).unwrap()));
    fs::write(
        dir.path().join("s.safetensors"),
        write(views, &BTreeMap::new()).unwrap(),
    )
    .unwrap();
    let disks = Disks::new(Arc::new(catalog))
        .kept(&Ways::from(stacks.clone()))
        .with(Safetensors::open(dir.path()).unwrap())
        .unwrap();
    for part in 0..3 {
        assert_eq!(*disks.read(key(2), part).unwrap(), slice(part, 2), "{part}");
        assert_eq!(
            *disks.read(key(0), part).unwrap(),
            tensors[3 + part].2,
            "{part}"
        );
    }
}

#[test]
fn a_store_reads_whole_records_from_a_contiguous_copy_in_pieces_cut_from_runs() {
    let source = TempDir::checkpoint("store-whole");
    let catalog = catalog();
    let beside = TempDir::new("store-whole-copy");
    let copy = beside.path().join("copy");
    contiguous::write(
        &catalog,
        source.path(),
        &Ways::default(),
        &copy,
        &Writing::default(),
    )
    .unwrap();
    for (copy_alone, whole) in [(false, true), (true, true), (false, false)] {
        let model = Safetensors::open(source.path()).unwrap();
        let contiguous = Contiguous::open(&copy).unwrap().of(&model).unwrap();
        let mut disks = Disks::new(Arc::clone(&catalog));
        if !copy_alone {
            disks = disks.with(model).unwrap();
        }
        let disks = disks.with(contiguous).unwrap().whole_records(whole);
        let parts: Vec<_> = [0, 1].map(|e| disks.parts(key(e)).unwrap()).into();
        let store = OnDemand::new(Arc::new(Backend::new()), 2, disks)
            .unwrap()
            .with_pieces(3)
            .with_workers(2)
            .unwrap();
        let leases = store.request(0, &[0, 1], Priority::Demand).unwrap();
        for ((lease, expert), parts) in leases.iter().zip([0, 1]).zip(&parts) {
            lease.loaded().wait_host().unwrap();
            let (bytes, record) = (lease.buffer().to_bytes(), record(&catalog, expert));
            for range in parts {
                assert_eq!(
                    bytes[range.clone()],
                    record[range.clone()],
                    "{copy_alone} {whole}"
                );
            }
        }
        let bytes = store.reader().bytes();
        // Only the copy, if the checkpoint isn't added.
        assert_eq!(bytes.len(), if copy_alone { 1 } else { 2 }, "{bytes:?}");
        assert!(bytes.iter().sum::<u64>() > 0);
    }
}

#[test]
fn a_load_whose_read_fails_fails_alone() {
    let dir = TempDir::checkpoint("store-failed");
    let catalog = catalog();
    let disks = Disks::new(Arc::clone(&catalog))
        .with(Safetensors::open(dir.path()).unwrap())
        .unwrap();
    // Cut the second shard after opening it. Only expert 1 needs its bytes.
    let path = dir.path().join("b.safetensors");
    let original = fs::read(&path).unwrap();
    fs::OpenOptions::new()
        .write(true)
        .open(&path)
        .unwrap()
        .set_len(0)
        .unwrap();
    let backend = Arc::new(Backend::new());
    let queue = backend.new_queue().unwrap();
    let (gate, opened) = backend.host_completion().unwrap();
    let store = OnDemand::new(backend, 2, disks)
        .unwrap()
        .with_pieces(3)
        .with_workers(2)
        .unwrap();
    let leases = store.request(0, &[0, 1], Priority::Demand).unwrap();
    leases[0].loaded().wait_host().unwrap();
    assert_eq!(leases[0].buffer().to_bytes(), record(&catalog, 0));
    let error = leases[1].loaded().wait_host().unwrap_err();
    let failure = cause::<ReadFailure>(&error);
    assert_eq!(failure.key, key(1));
    assert_eq!(failure.first.path, path);
    assert_eq!(
        cause::<io::Error>(&error).kind(),
        io::ErrorKind::UnexpectedEof
    );
    assert!(error.fault().is_none());

    // The submitted reader now owns both leases. The failed slot cannot be served or reused.
    let failed_load = leases[1].loaded().clone();
    let mut batch = queue.batch();
    batch.wait(&opened);
    for lease in leases {
        batch.retain(lease);
    }
    let done = queue.commit(batch);
    assert_matches!(
        store.request(0, &[1], Priority::Demand),
        Err(Error::Pinned(Resource::ExpertStore))
    );

    gate.complete(Ok(()));
    done.wait_host().unwrap();

    // A failed wait can short-circuit other waits, so observe it in a separate batch.
    let mut reader = queue.batch();
    reader.wait(&failed_load);
    let failed = queue.commit(reader).wait_host().unwrap_err();
    assert_eq!(
        cause::<io::Error>(&failed).kind(),
        io::ErrorKind::UnexpectedEof
    );

    fs::write(path, original).unwrap();
    let retry = store.request(0, &[1], Priority::Demand).unwrap();
    retry[0].loaded().wait_host().unwrap();
    assert_eq!(retry[0].buffer().to_bytes(), record(&catalog, 1));
}

/// Cuts each file of the folder `dir` to its first byte.
fn cut(dir: &Path) {
    for entry in fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_some_and(|ext| ext == "safetensors") {
            fs::OpenOptions::new()
                .write(true)
                .open(path)
                .unwrap()
                .set_len(1)
                .unwrap();
        }
    }
}

#[test]
fn a_store_whose_first_copy_fails_loads_from_the_second_and_one_whose_copies_all_fail_names_each() {
    let catalog = catalog();
    let store = |dirs: &[&Path]| {
        // Added first, the mirror is chosen first on a tie.
        let disks = (dirs.iter()).fold(Disks::new(Arc::clone(&catalog)), |disks, dir| {
            disks.with(Safetensors::open(dir).unwrap()).unwrap()
        });
        OnDemand::new(Arc::new(Backend::new()), 2, disks)
            .unwrap()
            .with_pieces(3)
            .with_workers(2)
            .unwrap()
    };

    // The mirror's files are cut after they are added: each piece is read again from the checkpoint.
    let (mirror, model) = (
        TempDir::checkpoint("store-retry-mirror"),
        TempDir::checkpoint("store-retry-model"),
    );
    let both = store(&[mirror.path(), model.path()]);
    cut(mirror.path());
    let leases = both.request(0, &[0, 1], Priority::Demand).unwrap();
    for (lease, expert) in leases.iter().zip([0, 1]) {
        lease.loaded().wait_host().unwrap();
        assert_eq!(lease.buffer().to_bytes(), record(&catalog, expert));
    }
    let failed: Vec<u64> = (both.reader().reads_by_source().iter())
        .map(|r| r.failed)
        .collect();
    assert!(failed[0] > 0 && failed[1] == 0, "{failed:?}");

    // Both cut: each load fails, naming both folders.
    let (mirror, model) = (
        TempDir::checkpoint("store-every-mirror"),
        TempDir::checkpoint("store-every-model"),
    );
    let both = store(&[mirror.path(), model.path()]);
    cut(mirror.path());
    cut(model.path());
    let leases = both.request(0, &[0, 1], Priority::Demand).unwrap();
    for lease in &leases {
        let error = lease.loaded().wait_host().unwrap_err();
        let failure = cause::<ReadFailure>(&error);
        assert_eq!(failure.others.len(), 1);
        let attempts = [&failure.first, &failure.others[0]];
        for dir in [&mirror, &model] {
            assert!(attempts.iter().any(|a| a.path.starts_with(dir.path())));
        }
    }
}

#[test]
fn a_store_sizes_its_slots_by_the_records_it_holds_not_its_catalogs_largest() {
    // The catalog describes expert 2 wider, as a rank's catalog may describe a peer's experts; the checkpoint doesn't hold it.
    let all = (0..3).flat_map(|e| (0..2).map(move |m| tensor(e, m)));
    let wide = |e: u8, (name, desc, bytes): (String, TensorDesc, Vec<u8>)| {
        if e == 2 {
            let desc = TensorDesc::new(DType::I32, desc.shape.clone());
            (name, desc, bytes.repeat(4))
        } else {
            (name, desc, bytes)
        }
    };
    let source = Source(
        all.enumerate()
            .map(|(i, t)| wide(u8::try_from(i / 2).unwrap(), t))
            .map(|(name, desc, bytes)| (name, (desc, bytes)))
            .collect(),
    );
    let names: Vec<Vec<String>> = (0..3)
        .map(|e| vec![format!("e{e}a"), format!("e{e}b")])
        .collect();
    let mut catalog = ExpertCatalog::<common::Experts>::default();
    catalog.add(&Dense, &source, 0, (), &names).unwrap();
    let catalog = Arc::new(catalog);
    let dir = TempDir::checkpoint("held");
    let disks = Disks::new(Arc::clone(&catalog))
        .with(Safetensors::open(dir.path()).unwrap())
        .unwrap();
    let held = catalog.layout(key(0)).unwrap().size();
    assert!(catalog.size() > held);
    assert_eq!(disks.size(), held);
    let store = OnDemand::new(Arc::new(Backend::new()), 2, disks).unwrap();
    assert_eq!((store.slots(), store.slot_bytes()), (2, held));
}

/// A source that has some tensors of experts, and none whole, isn't one without any: it is refused, naming the first expert and what it
/// lacks, however they are stacked and wherever they are.
#[test]
fn a_source_of_parts_of_experts_alone_is_refused() {
    let names = |home: &str| -> Vec<Vec<String>> {
        let expert = |e| ["a", "b"].map(|m| format!("{home}experts.{e}.{m}")).into();
        (0..3).map(expert).collect()
    };
    let all = (0..3u8).flat_map(|e| (0..2).map(move |m| (e, m)));
    let tensors = all.map(|(e, m)| {
        let (_, desc, bytes) = tensor(e, m);
        (
            format!("{}.weight", names("one.")[usize::from(e)][m]),
            (desc, bytes),
        )
    });
    let mut catalog = ExpertCatalog::<common::Experts>::default();
    (catalog.add(&Dense, &Source(tensors.collect()), 0, (), &names("one."))).unwrap();
    let catalog = Arc::new(catalog);
    let homes = ["one.", "two."].map(|prefix| Home::new(prefix, "head"));
    let ways = Ways::new(homes[0], &homes, vec![Stacks::new("experts", "switch")]);
    let [rows, cols] = SHAPES[0];
    let of = |tag: &str, name: &str, slices: &[usize]| {
        let dir = TempDir::new(tag);
        let desc = TensorDesc::new(DType::U8, [slices, &[rows, cols]].concat());
        let bytes = vec![0; desc.byte_len()];
        let view = TensorView::new(desc, &bytes).unwrap();
        let file = write([(name, view)], &BTreeMap::new()).unwrap();
        fs::write(dir.path().join("s.safetensors"), file).unwrap();
        let disks = Disks::new(Arc::clone(&catalog)).kept(&ways);
        disks.with(Safetensors::open(dir.path()).unwrap())
    };
    for (tag, name, slices) in [
        ("part-stacked", "one.switch.a.weight", &[3][..]),
        ("part-stacked-there", "two.switch.a.weight", &[3]),
        ("part-each", "one.experts.0.a.weight", &[]),
        ("part-each-there", "two.experts.0.a.weight", &[]),
    ] {
        let error = of(tag, name, slices).map(drop).unwrap_err();
        assert_matches!(cause::<SourceError>(&error),SourceError::Incomplete{key,name,..} if key.expert==0 && name.ends_with("experts.0.b.weight"),"{tag}: {error}");
    }
    let none = of("part-none", "one.norm.weight", &[]).unwrap();
    assert!((0..3).all(|e| !none.has(key(e))));
}
