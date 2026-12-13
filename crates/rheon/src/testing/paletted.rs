//! Experts of a catalog, some paletted, for tests of what a rank runs.

use std::collections::BTreeMap;

use rheon_core::{
    Activations, DType, Expert, ExpertArithmetic, ExpertCatalog, ExpertKey, Experts,
    RecordArithmetic, Set, TensorDesc, TensorSource, TensorView, WeightArithmetic,
};
use rheon_layers::{
    ffn::{SwigluArithmetic, SwigluParams},
    moe::{Own, Swiglu},
};
use rheon_quant_mlx::{Affine, AffineParams, palette::Palette};

/// The catalog's experts.
pub const KEYS: [ExpertKey; 2] = [
    ExpertKey {
        layer: 3,
        expert: 0,
    },
    ExpertKey {
        layer: 3,
        expert: 1,
    },
];

/// Tensors in memory.
struct Matrices(BTreeMap<String, (TensorDesc, Vec<u8>)>);

impl TensorSource for Matrices {
    fn tensor(&self, name: &str) -> Option<TensorView<'_>> {
        let (desc, bytes) = self.0.get(name)?;
        TensorView::new(desc.clone(), bytes).ok()
    }
}

/// The same choices for every layer's records.
pub struct Every(pub Vec<RecordArithmetic>);

impl<X: Experts> ExpertArithmetic<X> for Every {
    fn expert_arithmetic(&self, _: u16) -> Vec<RecordArithmetic> {
        self.0.clone()
    }
}

/// Records each of whose matrices has one of `choices`.
pub fn flat(choices: &[WeightArithmetic]) -> Every {
    Every(
        choices
            .iter()
            .map(|&c| RecordArithmetic::from([c; 5]))
            .collect(),
    )
}

/// An expert of five square matrices, 32 wide, whose activations are `bf16`.
pub struct Five;

impl Expert for Five {
    type Params = ();

    fn shapes((): &()) -> Vec<[usize; 2]> {
        vec![[32, 32]; 5]
    }

    fn activations((): &()) -> Activations {
        Activations {
            dtype: DType::BF16,
            width: 32,
        }
    }
}

/// Experts 0 and 1 of layer 3, of kind `K` with matrices `matrices`, quantized with scales of type `scales`: those `paletted`
/// names with palettes.
pub fn catalog_of<K: Expert>(
    params: K::Params,
    matrices: &[&str],
    scales: DType,
    paletted: &dyn Fn(&str) -> bool,
) -> ExpertCatalog<Set<K, Affine, Own>> {
    let mut tensors = BTreeMap::new();
    let names: Vec<Vec<String>> = (0..2)
        .map(|e| matrices.iter().map(|m| format!("e{e}.{m}")).collect())
        .collect();
    for (at, name) in names.iter().flatten().enumerate() {
        let weight = (TensorDesc::new(DType::U32, [32, 4]), vec![0x5a; 512]);
        let groups = TensorDesc::new(scales, [32, 1]);
        let values = |seed: usize| -> Vec<u8> {
            let value = |i: usize| u8::try_from((i * 7 + seed) % 9).unwrap();
            let values = (0..32).map(|i| [value(i), 0x3c].repeat(scales.size_bytes() / 2));
            values.flatten().collect()
        };
        let (scales_, biases) = (values(at), values(at + 1));
        if paletted(name) {
            let view = |bytes| TensorView::new(groups.clone(), bytes).unwrap();
            let p = Palette::new(&view(&scales_), &view(&biases), weight.1.len()).unwrap();
            let palette = (Palette::palette_desc(scales, p.width), p.palette);
            let indices = (TensorDesc::new(DType::U8, [p.indices.len()]), p.indices);
            tensors.insert(format!("{name}.palette"), palette);
            tensors.insert(format!("{name}.indices"), indices);
        } else {
            tensors.insert(format!("{name}.scales"), (groups.clone(), scales_));
            tensors.insert(format!("{name}.biases"), (groups, biases));
        }
        tensors.insert(format!("{name}.weight"), weight);
    }
    let format = Affine {
        default: Some(AffineParams::new(4, 32).unwrap()),
        overrides: BTreeMap::new(),
    };
    let mut catalog = ExpertCatalog::default();
    let source = Matrices(tensors);
    catalog
        .add(&format, &source, KEYS[0].layer, params, &names)
        .unwrap();
    catalog
}

/// Experts 0 and 1 of layer 3, whose activations are `bf16` and whose scales are of type `scales`: expert 1's paletted.
pub fn experts(scales: DType) -> ExpertCatalog<Set<Swiglu, Affine, Own>> {
    let swiglu = SwigluParams {
        dtype: DType::BF16,
        hidden: 32,
        intermediate: 32,
        clamp: None,
        stacked: false,
        arithmetic: SwigluArithmetic::DEFAULT,
    };
    let names = ["gate", "up", "down"];
    catalog_of::<Swiglu>(swiglu, &names, scales, &|name| name.starts_with("e1"))
}
