//! Escaped `bf16` matrices on the CPU: their products are the plain matrix's, bit for bit, through host matrices and expert records,
//! of the dense format and of the affine format's unquantized matrices.

mod common;

use std::{collections::HashMap, sync::Arc};

use common::{TYPES, bits, buffer, empty, read, run, values};
use half::bf16;
use rheon_backend_cpu::{Backend, Stored as _};
use rheon_core::{
    DType, Dense, DenseLayout, ExpertCatalog, HostMatrix as _, Layout as _, Picks, Priority,
    QuantFormat, RecordArithmetic, RouteRow, Routing, Set, TensorDesc, TensorSource, TensorView,
    WeightArithmetic, escape, escaped,
};
use rheon_experts::{OnDemand, SourceReader};
use rheon_layers_base::Linear;
use rheon_layers_ffn::{SwigluArithmetic, SwigluParams};
use rheon_layers_moe::{MoeBlock, Own, Swiglu, request};
use rheon_quant_mlx::Affine;

const COLS: usize = 2 * escaped::BLOCK;

/// Tensors in memory.
#[derive(Default)]
struct Source(HashMap<String, (TensorDesc, Vec<u8>)>);

impl TensorSource for Source {
    fn tensor(&self, name: &str) -> Option<TensorView<'_>> {
        let (desc, bytes) = self.0.get(name)?;
        TensorView::new(desc.clone(), bytes).ok()
    }
}

impl Source {
    /// A `bf16` matrix of `rows × COLS`, some of whose values are far smaller than the rest, so that some exponents escape.
    fn plain(&mut self, name: &str, rows: usize, seed: u16) {
        let bytes = (values(DType::F32, rows * COLS, seed).iter().enumerate())
            .flat_map(|(at, &v)| {
                bf16::from_f32(if at % 13 == 5 {
                    v * 2.0_f32.powi(-20 - i32::try_from(at % 7).unwrap())
                } else {
                    v
                })
                .to_le_bytes()
            })
            .collect();
        self.0.insert(
            format!("{name}.weight"),
            (TensorDesc::new(DType::BF16, [rows, COLS]), bytes),
        );
    }

    /// Matrix `from` again as `to`, escaped; how many escapes it has.
    fn escaped(&mut self, from: &str, to: &str) -> usize {
        let weight = self.require(&format!("{from}.weight")).unwrap();
        let shape = [weight.desc().shape[0], weight.desc().shape[1]];
        let (layout, parts) = escape(&DenseLayout::Plain(DType::BF16), shape, &[weight])
            .unwrap()
            .unwrap();
        let descs = layout.parts(shape[0], shape[1]).unwrap();
        let names = Dense::part_names(&layout, to);
        for ((name, desc), bytes) in names.into_iter().zip(descs).zip(parts) {
            self.0.insert(name, (desc, bytes));
        }
        match layout {
            DenseLayout::Escaped { escapes } => escapes,
            DenseLayout::Plain(_) => unreachable!(),
        }
    }
}

/// Every matrix unquantized.
fn affine() -> Affine {
    Affine {
        default: None,
        overrides: HashMap::new().into_iter().collect(),
    }
}

/// Both products of matrix `m` of `source`, as format `Q` reads it, for `rows` rows of type `t`.
fn products<Q: QuantFormat>(
    format: &Q,
    source: &Source,
    m: &str,
    t: DType,
    rows: usize,
) -> [Vec<f32>; 2]
where
    Backend: Linear<Q>,
{
    let tensors = format.matrix(source, m).unwrap();
    let outputs = tensors.shape()[0];
    let matrix = Linear::<Q>::matrix(&Backend::new(), &tensors).unwrap();
    let (x, y) = (values(t, rows * COLS, 2), values(t, rows * outputs, 3));
    let mut out = empty(&TensorDesc::new(t, [rows, outputs]));
    let mut back = empty(&TensorDesc::new(t, [rows, COLS]));
    let stored = WeightArithmetic::Stored;
    run(|b, batch| {
        Linear::<Q>::matmul(b, batch, t, stored, &matrix, &buffer(t, &x), &mut out)?;
        Linear::<Q>::matmul_transposed(b, batch, t, stored, &matrix, &buffer(t, &y), &mut back)
    });
    [read(t, &out), read(t, &back)]
}

#[test]
fn host_matrices_escaped_give_the_plain_ones_products() {
    let mut source = Source::default();
    source.plain("m", 5, 1);
    assert!(source.escaped("m", "e") > 0);
    for t in TYPES {
        for rows in [1, 3] {
            let want = products(&Dense, &source, "m", t, rows);
            assert_eq!(
                products(&Dense, &source, "e", t, rows).map(|v| bits(&v)),
                want.clone().map(|v| bits(&v)),
                "dense, {t:?}"
            );
            assert_eq!(
                products(&affine(), &source, "e", t, rows).map(|v| bits(&v)),
                want.map(|v| bits(&v)),
                "affine, {t:?}"
            );
        }
    }
}

#[test]
fn rows_of_an_escaped_matrix_are_the_plain_ones_rows() {
    let mut source = Source::default();
    source.plain("m", 6, 4);
    source.escaped("m", "e");
    let (plain, escaped) = (
        Dense.matrix(&source, "m").unwrap(),
        Dense.matrix(&source, "e").unwrap(),
    );
    assert_eq!(escaped.layout().encoding(), Some(escaped::ENCODING));
    assert_eq!(escaped.values().unwrap(), plain.values().unwrap());
    for range in [0..0, 1..4, 5..6, 0..6] {
        let want = plain.rows(range.clone()).unwrap().values().unwrap();
        assert_eq!(
            escaped.rows(range.clone()).unwrap().values().unwrap(),
            want,
            "{range:?}"
        );
    }
    // Rows of rows.
    let nested = escaped.rows(1..5).unwrap().rows(1..3).unwrap();
    assert_eq!(
        nested.values().unwrap(),
        plain.rows(2..4).unwrap().values().unwrap()
    );
}

#[test]
fn experts_run_from_escaped_records_as_from_plain_ones() {
    let t = DType::BF16;
    let params = SwigluParams {
        dtype: t,
        hidden: COLS,
        intermediate: COLS,
        clamp: None,
        stacked: false,
        arithmetic: SwigluArithmetic::DEFAULT,
    };
    let names = |prefix: &str| -> Vec<Vec<String>> {
        (0..2)
            .map(|e| {
                ["gate", "up", "down"]
                    .map(|p| format!("{prefix}{e}.{p}"))
                    .into()
            })
            .collect()
    };
    let mut source = Source::default();
    for (seed, name) in (30..).step_by(3).zip(names("").iter().flatten()) {
        source.plain(name, COLS, seed);
        source.escaped(name, &format!("e{name}"));
    }
    let route = Routing {
        // Expert 1 serves both rows.
        rows: vec![
            RouteRow {
                ids: vec![1, 0],
                weights: vec![0.75, 0.25],
            },
            RouteRow {
                ids: vec![1],
                weights: vec![1.0],
            },
        ],
        ..Routing::default()
    };
    let x = values(t, 2 * COLS, 22);
    let through_records = |prefix: &str| {
        let mut catalog = ExpertCatalog::<Set<Swiglu, Affine, Own>>::default();
        catalog
            .add(&affine(), &source, 0, params, &names(prefix))
            .unwrap();
        let catalog = Arc::new(catalog);
        let reader = SourceReader::new(Arc::clone(&catalog), Source(source.0.clone()));
        let store = OnDemand::new(Arc::new(Backend::new()), 2, reader).unwrap();
        let mut out = empty(&params.rows(2));
        run(|b, batch| {
            let experts = request(&store, 0, &Picks::all(&route), Priority::Demand)?;
            MoeBlock::<Swiglu, Affine>::moe_block(
                b,
                batch,
                &params,
                catalog.layer(0)?,
                &RecordArithmetic::default(),
                &buffer(t, &x),
                &route,
                experts,
                &mut out,
            )
        });
        (catalog.size(), read(t, &out))
    };
    let ((plain, want), (escaped, got)) = (through_records(""), through_records("e"));
    assert_eq!(bits(&got), bits(&want));
    assert!(
        escaped < plain,
        "records of {escaped} against {plain} bytes"
    );
}

/// A record's escaped matrix is checked as its layout says: its parts' descriptors exactly, and its escape count.
#[test]
fn records_whose_parts_arent_their_layouts_are_refused() {
    let mut source = Source::default();
    source.plain("m", 2, 9);
    let escapes = source.escaped("m", "e");
    let layout = DenseLayout::Escaped { escapes };
    let names = Dense::part_names(&layout, "e");
    let parts: Vec<_> = names
        .iter()
        .map(|name| source.require(name).unwrap())
        .collect();
    assert!(layout.matrix([2, COLS], &parts).is_ok());
    // Codes of another type, the same bytes.
    let mut wrong = parts.clone();
    let codes = &parts[1];
    let words = TensorDesc::new(DType::U32, [2, codes.desc().shape[1] / 4]);
    wrong[1] = TensorView::new(words, codes.bytes()).unwrap();
    assert!(layout.matrix([2, COLS], &wrong).is_err());
    // Another escape count than the layout's.
    let other = DenseLayout::Escaped {
        escapes: escapes + 1,
    };
    assert!(other.matrix([2, COLS], &parts).is_err());
}
