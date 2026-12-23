//! Made-up expert records shared by backend tests.

use crate::{
    AffineLayout, AffineParams, AffineTensors,
    palette::{self, Palette},
};
use rheon_core::{DType, RecordLayout, TensorDesc, TensorView};
use rheon_layers::{ffn::SwigluParams, moe::swiglu_shapes};
use rheon_testing::values::{bytes, pattern};

/// A `[rows, cols]` 4-bit matrix in groups of `group`, of made-up values: its weight, `bf16` scales and biases of a few pairs, and
/// their palette.
struct Host {
    shape: [usize; 2],
    params: AffineParams,
    weight: Vec<u8>,
    scales: Vec<u8>,
    biases: Vec<u8>,
    palette: Palette,
}

impl Host {
    fn new([rows, cols]: [usize; 2], group: usize, pairs: usize, seed: u32) -> Self {
        let params = AffineParams::new(4, group).unwrap();
        let weight: Vec<u8> = (pattern(rows * cols / 8, seed).iter())
            .flat_map(|v| v.to_bits().to_le_bytes())
            .collect();
        let groups = rows * cols / group;
        // Of at most `pairs` pairs: 300 give a palette of 9 bits, as real experts' have 8 or 9.
        let values = pattern(pairs * 2, seed + 1);
        let pick = |at: usize, by: usize| values[(at * by + 1) % pairs * 2 + by % 2] * 0.05;
        let scales = bytes(
            DType::BF16,
            &(0..groups).map(|g| pick(g, 7)).collect::<Vec<_>>(),
        );
        let biases = bytes(
            DType::BF16,
            &(0..groups).map(|g| pick(g, 13)).collect::<Vec<_>>(),
        );
        let desc = TensorDesc::new(DType::BF16, [rows, cols / group]);
        let palette = Palette::new(
            &TensorView::new(desc.clone(), &scales).unwrap(),
            &TensorView::new(desc, &biases).unwrap(),
            weight.len(),
        )
        .unwrap();
        // Every pair is used, so the palette is as wide as `pairs` needs.
        assert_eq!(palette.width, palette::width_for(pairs).unwrap());
        Self {
            shape: [rows, cols],
            params,
            weight,
            scales,
            biases,
            palette,
        }
    }

    /// The matrix, quantized or with its palette.
    fn tensors(&self, paletted: bool) -> AffineTensors<'_> {
        let [rows, cols] = self.shape;
        let weight =
            TensorView::new(TensorDesc::new(DType::U32, [rows, cols / 8]), &self.weight).unwrap();
        if paletted {
            let palette = Palette::palette_desc(DType::BF16, self.palette.width);
            let indices = TensorDesc::new(DType::U8, [self.palette.indices.len()]);
            return AffineTensors::Paletted {
                shape: self.shape,
                weight,
                palette: TensorView::new(palette, &self.palette.palette).unwrap(),
                indices: TensorView::new(indices, &self.palette.indices).unwrap(),
                offset: 0,
                params: self.params,
            };
        }
        let groups = TensorDesc::new(DType::BF16, [rows, cols / self.params.group_size()]);
        AffineTensors::Quantized {
            shape: self.shape,
            weight,
            scales: TensorView::new(groups.clone(), &self.scales).unwrap(),
            biases: TensorView::new(groups, &self.biases).unwrap(),
            params: self.params,
        }
    }
}

/// Pack the three projections independently. The same record can mix stored pairs and different palettes.
///
/// # Panics
///
/// If the matrix dimensions or palette cannot represent the requested groups.
pub fn record(
    params: &SwigluParams,
    expert: u16,
    formats: [(usize, bool, usize); 3],
) -> (RecordLayout<AffineLayout>, Vec<u8>) {
    let (mut matrices, mut parts) = (Vec::new(), Vec::<Vec<u8>>::new());
    for ((shape, (group, paletted, pairs)), at) in
        swiglu_shapes(params).into_iter().zip(formats).zip(0..)
    {
        let host = Host::new(shape, group, pairs, u32::from(expert) * 3 + at);
        matrices.push((
            shape[0],
            shape[1],
            rheon_core::HostMatrix::layout(&host.tensors(paletted)),
        ));
        if paletted {
            parts.extend([host.weight, host.palette.palette, host.palette.indices]);
        } else {
            parts.extend([host.weight, host.scales, host.biases]);
        }
    }
    let held = RecordLayout::new(matrices).unwrap();
    let bytes = held.pack(parts.iter().map(Vec::as_slice)).unwrap();
    (held, bytes)
}
