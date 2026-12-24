//! Paletted scales and biases: packing, reading back, and products bitwise equal to the same matrix as `Quantized`.

use std::{assert_matches, collections::BTreeMap};

use half::bf16;
use rheon_core::{
    DType, Dense, DenseEncoding, DenseLayout, Encoding, Error, HostMatrix as _, Layout as _,
    QuantFormat as _, RecordLayout, TensorDesc, TensorSource, TensorView, escaped,
    records::COPY_BLOCK,
};
use rheon_quant_mlx::{
    Affine, AffineEncoding, AffineLayout, AffineParams, AffineTensors, AffineWeight,
    palette::{self, MAX_WIDTH, PADDING, Palette},
};

/// Tensors in memory.
#[derive(Default)]
struct Source(BTreeMap<String, (TensorDesc, Vec<u8>)>);

impl TensorSource for Source {
    fn tensor(&self, name: &str) -> Option<TensorView<'_>> {
        let (desc, bytes) = self.0.get(name)?;
        TensorView::new(desc.clone(), bytes).ok()
    }
}

impl Source {
    fn put(&mut self, name: &str, desc: TensorDesc, bytes: Vec<u8>) {
        self.0.insert(name.into(), (desc, bytes));
    }

    fn view(&self, name: &str) -> TensorView<'_> {
        self.require(name).unwrap()
    }

    /// A 4-bit matrix `name`, `rows × cols` in groups of `group`, whose groups take `distinct` pairs of type `t` in turn.
    fn quantized(
        &mut self,
        name: &str,
        [rows, cols]: [usize; 2],
        group: usize,
        t: DType,
        distinct: usize,
    ) {
        let words: Vec<u8> = (0..rows * cols / 8)
            .flat_map(|i| (u32::try_from(i).unwrap().wrapping_mul(0x9E37_79B9)).to_le_bytes())
            .collect();
        self.put(
            &format!("{name}.weight"),
            TensorDesc::new(DType::U32, [rows, cols / 8]),
            words,
        );
        let groups = rows * cols / group;
        // Every one of `distinct` pairs occurs (none of the counts below is a multiple of 7), scrambled: finite values a bit pattern apart, near 1 for scales and
        // -0.5 for biases.
        let pair = |g: usize| g % distinct * 7 % distinct;
        for (part, base) in [("scales", 1.0_f32), ("biases", -0.5)] {
            let bytes: Vec<u8> = (0..groups)
                .flat_map(|g| {
                    let i = u32::try_from(pair(g)).unwrap();
                    match t {
                        DType::BF16 => (bf16::from_f32(base).to_bits() + u16::try_from(i).unwrap())
                            .to_le_bytes()
                            .to_vec(),
                        _ => (base.to_bits() + i).to_le_bytes().to_vec(),
                    }
                })
                .collect();
            let v = bytes;
            self.put(
                &format!("{name}.{part}"),
                TensorDesc::new(t, [rows, cols / group]),
                v,
            );
        }
    }

    /// The same matrix with its scales and biases as a palette, under `to`.
    fn paletted(&mut self, from: &str, to: &str) -> u8 {
        let weight = self.view(&format!("{from}.weight")).bytes().len();
        let p = Palette::new(
            &self.view(&format!("{from}.scales")),
            &self.view(&format!("{from}.biases")),
            weight,
        )
        .unwrap();
        let t = self.view(&format!("{from}.scales")).desc().dtype;
        let (desc, words) = self.0[&format!("{from}.weight")].clone();
        self.put(&format!("{to}.weight"), desc, words);
        self.put(
            &format!("{to}.palette"),
            Palette::palette_desc(t, p.width),
            p.palette,
        );
        self.put(
            &format!("{to}.indices"),
            TensorDesc::new(DType::U8, [p.indices.len()]),
            p.indices,
        );
        p.width
    }
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

fn affine(group: usize) -> Affine {
    Affine {
        default: Some(AffineParams::new(4, group).unwrap()),
        overrides: BTreeMap::new(),
    }
}

#[test]
fn widths_index_every_entry_up_to_twenty_five_bits() {
    for (entries, width) in [
        (1, 0),
        (2, 1),
        (3, 2),
        (4, 2),
        (5, 3),
        (256, 8),
        (257, 9),
        (512, 9),
        (513, 10),
    ] {
        assert_eq!(palette::width_for(entries).unwrap(), width, "{entries}");
    }
    assert_eq!(palette::width_for(1 << MAX_WIDTH).unwrap(), MAX_WIDTH);
    assert_matches!(
        palette::width_for((1 << MAX_WIDTH) + 1),
        Err(Error::Capability(_))
    );
    assert_matches!(palette::width_for(0), Err(Error::Mismatch(_)));
    for width in 0..=MAX_WIDTH {
        assert_eq!(palette::width_of(1 << width).unwrap(), width);
    }
    assert_matches!(palette::width_of(3), Err(Error::Mismatch(_)));
    assert_matches!(
        palette::width_of(1 << (MAX_WIDTH + 1)),
        Err(Error::Mismatch(_))
    );
}

#[test]
fn indices_read_back_at_every_width_and_offset() {
    for width in 0..=MAX_WIDTH {
        let top = (1_usize << width) - 1;
        // Indices that straddle bytes, the top one last, against the padding.
        let values: Vec<usize> = (0..37).map(|i| (i * 0x5_A5A5) & top).chain([top]).collect();
        let packed = palette::pack(values.iter().copied(), values.len(), width).unwrap();
        assert_eq!(
            packed.len(),
            (values.len() * usize::from(width)).div_ceil(8) + PADDING
        );
        for (at, &value) in values.iter().enumerate() {
            assert_eq!(
                palette::index(&packed, at * usize::from(width), width),
                value,
                "width {width}, index {at}"
            );
        }
    }
    assert_matches!(palette::pack([4], 1, 2), Err(Error::Mismatch(_)));
    assert_matches!(palette::pack([1, 1], 1, 2), Err(Error::Mismatch(_)));
    assert_matches!(palette::pack([1], 2, 2), Err(Error::Mismatch(_)));
}

#[test]
fn a_palette_rebuilds_every_pair() {
    for t in [DType::F32, DType::BF16] {
        for distinct in [1, 2, 3, 5, 9, 17, 129, 257, 2049] {
            let mut source = Source::default();
            let groups = distinct.max(16);
            source.quantized("m", [groups, 64], 64, t, distinct);
            let width = source.paletted("m", "p");
            assert_eq!(width, palette::width_for(distinct).unwrap(), "{distinct}");
            let palette = source.view("p.palette");
            assert_eq!(palette.desc().shape, [1 << width, 2]);
            let [scales, biases] =
                palette::decode(&palette, source.view("p.indices").bytes(), 0, groups).unwrap();
            assert_eq!(scales, source.view("m.scales").bytes(), "{t:?} {distinct}");
            assert_eq!(biases, source.view("m.biases").bytes(), "{t:?} {distinct}");
        }
    }
}

/// Each group decodes to its entry's bits, at every width, from any bit of a byte, the last group against the padding, NaN payloads
/// and all.
#[test]
fn decoding_gives_each_group_its_entrys_bits_at_every_width() {
    for width in 0..=MAX_WIDTH {
        let entries = 1_usize << width;
        let bits = |at: usize| u16::try_from(at * 0x9E37 % 0xFFFF).unwrap() | 0x7F80;
        let table: Vec<u8> = (0..entries)
            .flat_map(|at| [bits(at), !bits(at)])
            .flat_map(u16::to_le_bytes)
            .collect();
        let palette = TensorView::new(Palette::palette_desc(DType::BF16, width), &table).unwrap();
        let picked = [
            entries - 1,
            0,
            entries / 2,
            entries - 1,
            entries / 3,
            1 % entries,
        ];
        // Three indices before the first, so that it starts mid-byte at most widths.
        let all: Vec<usize> = [entries / 5, 0, entries - 1]
            .into_iter()
            .chain(picked)
            .collect();
        let indices = palette::pack(all.iter().copied(), all.len(), width).unwrap();
        let offset = 3 * usize::from(width);
        let [scales, biases] = palette::decode(&palette, &indices, offset, picked.len()).unwrap();
        let want = |of: fn(u16) -> u16| -> Vec<u8> {
            picked
                .iter()
                .flat_map(|&at| of(bits(at)).to_le_bytes())
                .collect()
        };
        assert_eq!(scales, want(|b| b), "{width}");
        assert_eq!(biases, want(|b| !b), "{width}");
        // More groups than the indices hold, at widths that read any.
        let got = palette::decode(&palette, &indices, offset, picked.len() + 1 + PADDING * 8);
        if width > 0 {
            assert_matches!(got, Err(Error::Mismatch(_)), "{width}");
        }
    }
}

/// A paletted matrix's rows decode to the quantized matrix's rows, from any bit; a quantized matrix has nothing to decode.
#[test]
fn a_paletted_matrix_decodes_to_the_quantized_one() {
    let mut source = Source::default();
    source.quantized("m", [7, 64], 32, DType::BF16, 5);
    source.paletted("m", "p");
    let format = affine(32);
    let (plain, paletted) = (
        format.matrix(&source, "m", None).unwrap(),
        format.matrix(&source, "p", None).unwrap(),
    );
    assert!(plain.decoded().unwrap().is_none());
    assert_eq!(plain.layout().decoded(), None);
    assert_eq!(paletted.layout().decoded(), Some(plain.layout()));
    for range in [0..7, 1..3, 3..4, 6..7] {
        let decoded = paletted
            .rows(range.clone())
            .unwrap()
            .decoded()
            .unwrap()
            .unwrap();
        let parts = |tensors: AffineTensors<'_>| match tensors {
            AffineTensors::Quantized {
                shape,
                weight,
                scales,
                biases,
                params,
            } => (
                (shape, params),
                [weight, scales, biases].map(|view| (view.desc().clone(), view.bytes().to_vec())),
            ),
            other => panic!("{other:?}"),
        };
        let got = parts(decoded.tensors().unwrap());
        let want = parts(plain.rows(range.clone()).unwrap());
        assert_eq!(got, want, "{range:?}");
    }
}

#[test]
fn a_palette_of_one_has_no_index_bits() {
    let mut source = Source::default();
    source.quantized("m", [4, 64], 32, DType::BF16, 1);
    assert_eq!(source.paletted("m", "p"), 0);
    assert_eq!(source.view("p.palette").desc().shape, [1, 2]);
    assert_eq!(source.view("p.indices").desc().shape, [PADDING]);
}

#[test]
fn a_corrupt_index_reads_a_repeated_entry_never_outside() {
    let mut source = Source::default();
    source.quantized("m", [3, 32], 32, DType::F32, 3);
    assert_eq!(source.paletted("m", "p"), 2);
    let palette = source.view("p.palette");
    let mut indices = source.view("p.indices").bytes().to_vec();
    indices[0] |= 0b11; // group 0 → entry 3, which repeats entry 2
    let [scales, biases] = palette::decode(&palette, &indices, 0, 3).unwrap();
    let entries = palette.to_f32s().unwrap();
    assert_eq!(
        (&scales[..4], &biases[..4]),
        (&entries[4].to_le_bytes()[..], &entries[5].to_le_bytes()[..])
    );
    assert_eq!(
        (entries[6].to_bits(), entries[7].to_bits()),
        (entries[4].to_bits(), entries[5].to_bits())
    );
}

#[test]
fn the_format_reads_a_paletted_matrix_by_its_tensors_and_checks_them() {
    let mut source = Source::default();
    source.quantized("m", [8, 64], 32, DType::BF16, 5);
    let width = source.paletted("m", "p");
    let tensors = affine(32).matrix(&source, "p", None).unwrap();
    let layout = tensors.layout();
    assert_eq!(
        layout,
        AffineLayout::Paletted {
            params: AffineParams::new(4, 32).unwrap(),
            scales: DType::BF16,
            width
        }
    );
    assert!(layout.quantized() && !layout.row_wise());
    let parts: Vec<TensorDesc> = ["weight", "palette", "indices"]
        .map(|p| source.view(&format!("p.{p}")).desc().clone())
        .into();
    assert_eq!(layout.parts(8, 64).unwrap(), parts);
    assert_eq!(
        Affine::part_names(&layout, "p"),
        ["p.weight", "p.palette", "p.indices"]
    );

    // Indices of another length, a palette of no power of two, or of another type, are refused.
    let (desc, bytes) = source.0["p.indices"].clone();
    source.put(
        "p.indices",
        TensorDesc::new(DType::U8, [desc.shape[0] + 1]),
        [bytes, vec![0]].concat(),
    );
    assert_matches!(
        affine(32).matrix(&source, "p", None),
        Err(Error::Mismatch(_))
    );
    source.put(
        "p.indices",
        desc,
        source.0["p.indices"].1[..source.0["p.indices"].1.len() - 1].to_vec(),
    );
    let (desc, bytes) = source.0["p.palette"].clone();
    source.put(
        "p.palette",
        TensorDesc::new(desc.dtype, [3, 2]),
        bytes[..3 * 4].to_vec(),
    );
    assert_matches!(
        affine(32).matrix(&source, "p", None),
        Err(Error::Mismatch(_))
    );
    source.put(
        "p.palette",
        TensorDesc::new(DType::U8, desc.shape.clone()),
        bytes[..desc.shape[0] * 2].to_vec(),
    );
    assert_matches!(
        affine(32).matrix(&source, "p", None),
        Err(Error::Mismatch(_))
    );
}

#[test]
fn rows_of_a_paletted_matrix_start_mid_byte() {
    let mut source = Source::default();
    // Two groups a row at 3 bits: each row's indices are 6 bits, so rows start mid-byte.
    source.quantized("m", [7, 64], 32, DType::BF16, 5);
    assert_eq!(source.paletted("m", "p"), 3);
    let format = affine(32);
    let (plain, paletted) = (
        format.matrix(&source, "m", None).unwrap(),
        format.matrix(&source, "p", None).unwrap(),
    );
    for range in [0..7, 1..3, 3..4, 5..7] {
        let (a, b) = (
            plain.rows(range.clone()).unwrap(),
            paletted.rows(range.clone()).unwrap(),
        );
        assert_eq!(b.shape(), a.shape());
        assert_eq!(
            bits(&b.values().unwrap()),
            bits(&a.values().unwrap()),
            "{range:?}"
        );
    }
    assert_matches!(
        paletted.rows(0..2).unwrap(),
        AffineTensors::Paletted { offset: 0, .. }
    );
    assert_matches!(
        paletted.rows(3..5).unwrap(),
        AffineTensors::Paletted { offset: 18, .. }
    );
}

#[test]
fn every_product_of_a_paletted_matrix_equals_the_quantized_ones() {
    for t in [DType::F32, DType::BF16] {
        for (rows, group, distinct) in [(16, 32, 3), (24, 64, 40), (40, 32, 300)] {
            let mut source = Source::default();
            source.quantized("m", [rows, 128], group, t, distinct);
            source.paletted("m", "p");
            let params = AffineParams::new(4, group).unwrap();
            let plain = AffineWeight::new(
                &source.view("m.weight"),
                &source.view("m.scales"),
                &source.view("m.biases"),
                params,
            )
            .unwrap();
            let paletted = AffineWeight::paletted(
                &source.view("p.weight"),
                &source.view("p.palette"),
                &source.view("p.indices"),
                0,
                params,
            )
            .unwrap();
            let x: Vec<f32> = (0..128)
                .map(|i| (f32::from(u8::try_from(i % 23).unwrap()) - 11.0) / 9.0)
                .collect();
            let y: Vec<f32> = (0..rows)
                .map(|i| (f32::from(u8::try_from(i % 13).unwrap()) - 6.0) / 5.0)
                .collect();
            assert_eq!(
                bits(&paletted.matvec(&x).unwrap()),
                bits(&plain.matvec(&x).unwrap())
            );
            assert_eq!(
                bits(&paletted.vecmat(&y).unwrap()),
                bits(&plain.vecmat(&y).unwrap())
            );
            assert_eq!(bits(&paletted.dequantize()), bits(&plain.dequantize()));
            assert_eq!(
                bits(&paletted.embedding(rows - 1)),
                bits(&plain.embedding(rows - 1))
            );
            assert_eq!(paletted.rounds(), plain.rounds());
            if t == DType::BF16 {
                let (xb, yb): (Vec<bf16>, Vec<bf16>) = (
                    x.iter().map(|&v| bf16::from_f32(v)).collect(),
                    y.iter().map(|&v| bf16::from_f32(v)).collect(),
                );
                assert_eq!(
                    bits(&paletted.matvec_rounded(&xb).unwrap()),
                    bits(&plain.matvec_rounded(&xb).unwrap())
                );
                assert_eq!(
                    bits(&paletted.vecmat_rounded(&yb).unwrap()),
                    bits(&plain.vecmat_rounded(&yb).unwrap())
                );
            } else {
                assert_matches!(paletted.matvec_rounded(&[]), Err(_));
            }
        }
    }
}

#[test]
fn a_matrix_whose_weight_is_whole_blocks_ends_on_a_block_and_the_next_starts_on_one() {
    // 512 rows of 64 4-bit values: one block of weight. A small matrix after it, and one before, aren't padded.
    let mut source = Source::default();
    source.quantized("big", [512, 64], 32, DType::BF16, 300);
    source.quantized("small", [4, 64], 32, DType::BF16, 3);
    source.paletted("big", "p");
    source.paletted("small", "q");
    let format = affine(32);
    let layout = |name: &str| format.matrix(&source, name, None).unwrap().layout();
    let record = RecordLayout::new([
        (4, 64, layout("q")),
        (512, 64, layout("p")),
        (512, 64, layout("p")),
        (4, 64, layout("q")),
    ])
    .unwrap();
    let starts: Vec<usize> = record
        .matrices()
        .iter()
        .map(|m| m.parts[0].range.start)
        .collect();
    let ends: Vec<usize> = record
        .matrices()
        .iter()
        .map(|m| m.parts[2].range.end)
        .collect();
    // The small matrix isn't padded: its indices end with the least padding.
    assert_eq!(
        source.view("q.indices").desc().shape,
        [palette::packed_len(8, 2).unwrap()]
    );
    // The large ones end on a block relative to their weight's start, so the next starts on one.
    assert_eq!((ends[1] - starts[1]) % COPY_BLOCK, 0);
    assert_eq!((starts[2] - starts[1]) % COPY_BLOCK, 0);
    let indices = source.view("p.indices").desc().shape[0];
    assert!(indices >= palette::packed_len(512 * 2, 9).unwrap());
    assert!(indices < palette::packed_len(512 * 2, 9).unwrap() + COPY_BLOCK);
    // The padding changes no pair.
    let [scales, _] = palette::decode(
        &source.view("p.palette"),
        source.view("p.indices").bytes(),
        0,
        1024,
    )
    .unwrap();
    assert_eq!(scales, source.view("big.scales").bytes());
}

/// Each format names its encodings: "plain" keeps every matrix, affine's "paletted" is a palette's; others aren't any.
#[test]
fn formats_resolve_encodings_by_name() {
    assert_eq!(Affine::encoding("plain").unwrap(), AffineEncoding::Plain);
    assert_eq!(
        Affine::encoding(palette::ENCODING).unwrap(),
        AffineEncoding::Paletted
    );
    assert!(Affine::encoding("plain").unwrap().keeps());
    assert!(!Affine::encoding("paletted").unwrap().keeps());
    assert!(Encoding::<Dense>::keeps(&Dense::encoding("plain").unwrap()));
    for name in ["zstd", "Paletted", ""] {
        assert_matches!(Affine::encoding(name), Err(Error::Request(_)), "{name}");
    }
    assert_matches!(Dense::encoding("paletted"), Err(Error::Request(_)));
    // Both formats escape their unquantized `bf16` matrices.
    assert_eq!(
        Affine::encoding(escaped::ENCODING).unwrap(),
        AffineEncoding::Escaped
    );
    assert_eq!(
        Dense::encoding(escaped::ENCODING).unwrap(),
        DenseEncoding::Escaped
    );
    assert!(!Encoding::<Dense>::keeps(&DenseEncoding::Escaped));
}

/// The affine format escapes its unquantized `bf16` matrices, leaves quantized ones and other types as they are, and its layouts say
/// so as the dense layout does.
#[test]
fn the_affine_format_escapes_its_dense_bf16_matrices() {
    let (rows, cols) = (2, 128);
    let bytes: Vec<u8> = (0..u16::try_from(rows * cols).unwrap())
        .flat_map(|i| half::bf16::from_f32(f32::from(i) / 7.0).to_le_bytes())
        .collect();
    let view = TensorView::new(TensorDesc::new(DType::BF16, [rows, cols]), &bytes).unwrap();
    let plain = AffineLayout::Dense(DenseLayout::Plain(DType::BF16));
    let (layout, parts) = AffineEncoding::Escaped
        .encode(&plain, [rows, cols], &[view])
        .unwrap()
        .unwrap();
    assert_matches!(layout, AffineLayout::Dense(DenseLayout::Escaped { .. }));
    assert_eq!(parts.len(), 6);
    assert_eq!(layout.encoding(), Some(escaped::ENCODING));
    assert_eq!(layout.decoded(), Some(plain));
    assert!(!layout.row_wise() && plain.row_wise());
    let floats = AffineLayout::Dense(DenseLayout::Plain(DType::F32));
    let f32s = vec![0; rows * cols * 4];
    let view = TensorView::new(TensorDesc::new(DType::F32, [rows, cols]), &f32s).unwrap();
    assert_eq!(
        AffineEncoding::Escaped
            .encode(&floats, [rows, cols], &[view])
            .unwrap(),
        None
    );
}
