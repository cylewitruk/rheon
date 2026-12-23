//! Affine fixtures shared by palette and projection tests.
use rheon_core::{DType, TensorDesc, TensorView};
use rheon_quant_mlx::{AffineParams, AffineTensors, palette::Palette};
use rheon_testing::values::{bytes, pattern};

/// A `[rows, cols]` matrix at `bits` in groups of `group`, with scales of type `scales` of at most `pairs` pairs: its weight, scales and
/// biases, and its palette and indices.
pub struct Host {
    shape: [usize; 2],
    params: AffineParams,
    scales_type: DType,
    /// Packed values.
    pub weight: Vec<u8>,
    /// Scales in group order.
    pub scales: Vec<u8>,
    /// Biases in group order.
    pub biases: Vec<u8>,
    /// Packed palette and indices.
    pub palette: Palette,
}

impl Host {
    /// Build both representations from the same groups.
    pub fn new(
        [rows, cols]: [usize; 2],
        (bits, group): (u8, usize),
        scales: DType,
        (pairs, seed): (usize, u32),
    ) -> Self {
        let params = AffineParams::new(bits, group).unwrap();
        let weight: Vec<u8> = pattern(rows * cols * usize::from(bits) / 32, seed)
            .iter()
            .flat_map(|v| v.to_bits().to_le_bytes())
            .collect();
        let groups = rows * cols / group;
        let values = pattern(pairs * 2, seed + 1);
        let pick = |at: usize, by: usize| values[(at * by + 1) % pairs * 2 + by % 2] * 0.05;
        let scales_bytes = bytes(scales, &(0..groups).map(|g| pick(g, 7)).collect::<Vec<_>>());
        let biases = bytes(
            scales,
            &(0..groups).map(|g| pick(g, 13)).collect::<Vec<_>>(),
        );
        let desc = TensorDesc::new(scales, [rows, cols / group]);
        let palette = Palette::new(
            &TensorView::new(desc.clone(), &scales_bytes).unwrap(),
            &TensorView::new(desc, &biases).unwrap(),
            weight.len(),
        )
        .unwrap();
        Self {
            shape: [rows, cols],
            params,
            scales_type: scales,
            weight,
            scales: scales_bytes,
            biases,
            palette,
        }
    }

    /// Packed values in storage order.
    fn weight(&self) -> TensorView<'_> {
        let [rows, cols] = self.shape;
        let words = cols * usize::from(self.params.bits()) / 32;
        TensorView::new(TensorDesc::new(DType::U32, [rows, words]), &self.weight).unwrap()
    }

    /// The matrix, quantized, or with its palette.
    pub fn tensors(&self, paletted: bool) -> AffineTensors<'_> {
        let [rows, cols] = self.shape;
        if paletted {
            let palette = Palette::palette_desc(self.scales_type, self.palette.width);
            let indices = TensorDesc::new(DType::U8, [self.palette.indices.len()]);
            return AffineTensors::Paletted {
                shape: self.shape,
                weight: self.weight(),
                palette: TensorView::new(palette, &self.palette.palette).unwrap(),
                indices: TensorView::new(indices, &self.palette.indices).unwrap(),
                offset: 0,
                params: self.params,
            };
        }
        let groups = TensorDesc::new(self.scales_type, [rows, cols / self.params.group_size()]);
        AffineTensors::Quantized {
            shape: self.shape,
            weight: self.weight(),
            scales: TensorView::new(groups.clone(), &self.scales).unwrap(),
            biases: TensorView::new(groups, &self.biases).unwrap(),
            params: self.params,
        }
    }
}
