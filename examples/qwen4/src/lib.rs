//! Quantizing a Qwen4 checkpoint's routed experts, as `qwen4-quantize` writes them.

use std::{collections::BTreeMap, thread};

use rheon::{
    DType, Dense, Error, Result, TensorDesc, TensorSource, TensorView,
    experts_store::Stacked,
    quant_mlx::{AffineParams, Quantized},
};
use rheon_arch_qwen4::{Config, FeedKind, names, stacks};

/// An expert feed cannot be quantized.
#[derive(Debug, thiserror::Error)]
pub enum FeedError {
    /// Expected a routed layer.
    #[error("a Qwen4 without experts")]
    Dense,
    /// The leading dimension must span every expert.
    #[error("{name} is {desc:?}, not of {experts} experts")]
    Experts {
        /// Name in the input.
        name: String,
        /// Experts.
        experts: usize,
        /// Tensor descriptor.
        desc: TensorDesc,
    },
    /// An expert matrix must have two dimensions.
    #[error("{name} is {desc:?}")]
    Matrix {
        /// Name in the input.
        name: String,
        /// Tensor descriptor.
        desc: TensorDesc,
    },
    /// The quantization thread unwound.
    #[error("a thread quantizing experts panicked")]
    Panic,
}

/// Where the authors keep the layer that guesses' feed.
pub const GUESSES: &str = "mtp.layers.0.mlp";

/// A tensor to write: its name, type and shape, and bytes.
pub type Written = (String, TensorDesc, Vec<u8>);

/// The feeds whose experts `config` has in `source`, as the authors name them: every layer's, then the layer that guesses' if the
/// settings declare one.
pub fn feeds(config: &Config, source: &impl TensorSource) -> Result<Vec<String>> {
    let prefix = names::<Dense>(source)?.prefix;
    let layers = (0..config.layers.len()).map(|l| format!("{prefix}layers.{l}.mlp"));
    let guess = (!config.guesses.is_empty()).then(|| GUESSES.to_owned());
    Ok(layers.chain(guess).collect())
}

/// The experts of feed `feed` of `source`, a checkpoint as the authors store it (`gate_up_proj` and `down_proj` stacked), quantized
/// as `params` say: MLX's stacked tensors, `{feed}.switch_mlp.{gate,up,down}_proj.{weight,scales,biases}`. Fails if an expert of the
/// `config`'s count is missing.
pub fn quantized_feed(
    source: &(impl TensorSource + Sync),
    config: &Config,
    feed: &str,
    params: AffineParams,
) -> Result<Vec<Written>> {
    let FeedKind::Experts { experts, .. } = config.feed else {
        return Err(Error::request(FeedError::Dense));
    };
    let source = Stacked {
        source,
        stacks: stacks(),
    };
    // Every expert's slice is there, and no other: the stacked tensors hold exactly `experts`.
    for stored in ["gate_up_proj", "down_proj"] {
        let name = format!("{feed}.experts.{stored}");
        let view = source.require(&name)?;
        if view.desc().shape.first() != Some(&experts) {
            return Err(Error::mismatch(FeedError::Experts {
                name,
                experts,
                desc: view.desc().clone(),
            }));
        }
    }
    let mut tensors = Vec::new();
    for matrix in ["gate_proj", "up_proj", "down_proj"] {
        let done = each_expert(experts, |e| {
            let name = format!("{feed}.experts.{e}.{matrix}.weight");
            let view = source.require(&name)?;
            let &[rows, cols] = view.desc().shape.as_slice() else {
                return Err(Error::mismatch(FeedError::Matrix {
                    name,
                    desc: view.desc().clone(),
                }));
            };
            Ok((params.quantize(&view.to_f32s()?, cols)?, [rows, cols]))
        })?;
        // Slices of one stacked tensor, so of one shape.
        let [rows, cols] = done.first().map_or([0, 0], |(_, shape)| *shape);
        let groups = [experts, rows, cols / params.group_size()];
        let words = cols * usize::from(params.bits()) / 32;
        let bytes = |part: fn(&Quantized) -> Vec<u8>| {
            done.iter().flat_map(|(q, _)| part(q)).collect::<Vec<u8>>()
        };
        let stacked = format!("{feed}.switch_mlp.{matrix}");
        tensors.push((
            format!("{stacked}.weight"),
            TensorDesc::new(DType::U32, [experts, rows, words]),
            bytes(|q| q.weight.iter().flat_map(|w| w.to_le_bytes()).collect()),
        ));
        tensors.push((
            format!("{stacked}.scales"),
            TensorDesc::new(DType::BF16, groups),
            bytes(|q| q.scales.iter().flat_map(|v| v.to_le_bytes()).collect()),
        ));
        tensors.push((
            format!("{stacked}.biases"),
            TensorDesc::new(DType::BF16, groups),
            bytes(|q| q.biases.iter().flat_map(|v| v.to_le_bytes()).collect()),
        ));
    }
    Ok(tensors)
}

/// `quantize` of each of `experts`, in order, on every core.
fn each_expert<T: Send>(
    experts: usize,
    quantize: impl Fn(usize) -> Result<T> + Sync,
) -> Result<Vec<T>> {
    let threads = thread::available_parallelism().map_or(8, usize::from);
    thread::scope(|scope| {
        let quantize = &quantize;
        let shares: Vec<_> = (0..threads)
            .map(|t| {
                scope.spawn(move || {
                    (t..experts)
                        .step_by(threads)
                        .map(|e| Ok((e, quantize(e)?)))
                        .collect::<Result<Vec<_>>>()
                })
            })
            .collect();
        let mut all = Vec::with_capacity(experts);
        for share in shares {
            let done = share.join().map_err(|_| Error::backend(FeedError::Panic))?;
            all.extend(done?);
        }
        all.sort_by_key(|(e, _)| *e);
        Ok(all.into_iter().map(|(_, q)| q).collect())
    })
}

/// The safetensors metadata of files of experts quantized as `params` say.
pub fn metadata(params: AffineParams) -> BTreeMap<String, String> {
    BTreeMap::from([
        ("format".to_owned(), "mlx".to_owned()),
        ("bits".to_owned(), params.bits().to_string()),
        ("group_size".to_owned(), params.group_size().to_string()),
    ])
}

/// Views of `tensors`.
pub fn views(tensors: &[Written]) -> Result<Vec<(&str, TensorView<'_>)>> {
    (tensors.iter())
        .map(|(name, desc, bytes)| Ok((name.as_str(), TensorView::new(desc.clone(), bytes)?)))
        .collect()
}

#[cfg(test)]
mod tests {
    use rheon::{
        quant_mlx::AffineWeight,
        safetensors::{Safetensors, write},
    };
    use serde_json::Value;

    use super::*;

    /// The made-up Qwen4's settings: 4 layers and one that guesses, of 8 experts.
    fn config() -> Config {
        let document = include_str!("../../../crates/rheon-arch-qwen4/tests/fixtures/moe.json");
        serde_json::from_value(serde_json::from_str::<Value>(document).unwrap()).unwrap()
    }

    /// Made-up `bf16` values of `n`, exact in `bf16`.
    fn values(n: usize, seed: usize) -> Vec<f32> {
        #[expect(clippy::cast_precision_loss, reason = "small made-up values")]
        let value = |i: usize| ((i * 37 + seed * 11) % 61) as f32 / 64.0 - 0.5;
        (0..n).map(value).collect()
    }

    fn bf16_bytes(values: &[f32]) -> Vec<u8> {
        values
            .iter()
            .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
            .collect()
    }

    /// A checkpoint of `config`'s feeds as the authors store them, `experts` a feed: gate and up `[32, 64]`, down `[64, 32]`; without
    /// `missing`.
    fn checkpoint(
        config: &Config,
        experts: usize,
        missing: Option<&str>,
    ) -> (Safetensors<Vec<u8>>, BTreeMap<String, Vec<f32>>) {
        let mut tensors: Vec<(String, TensorDesc, Vec<f32>)> = vec![(
            "model.embed_tokens.weight".into(),
            TensorDesc::new(DType::BF16, [1, 64]),
            vec![0.0; 64],
        )];
        let feeds = (0..config.layers.len())
            .map(|l| format!("model.layers.{l}.mlp"))
            .chain([GUESSES.to_owned()]);
        for (at, feed) in feeds.enumerate() {
            tensors.push((
                format!("{feed}.experts.gate_up_proj"),
                TensorDesc::new(DType::BF16, [experts, 64, 64]),
                values(experts * 64 * 64, at),
            ));
            tensors.push((
                format!("{feed}.experts.down_proj"),
                TensorDesc::new(DType::BF16, [experts, 64, 32]),
                values(experts * 64 * 32, at + 7),
            ));
        }
        tensors.retain(|(name, ..)| Some(name.as_str()) != missing);
        let bytes: Vec<Vec<u8>> = tensors.iter().map(|(_, _, v)| bf16_bytes(v)).collect();
        let views = (tensors.iter().zip(&bytes)).map(|((name, desc, _), bytes)| {
            (name.as_str(), TensorView::new(desc.clone(), bytes).unwrap())
        });
        let file = Safetensors::parse(write(views, &BTreeMap::new()).unwrap()).unwrap();
        (
            file,
            tensors
                .into_iter()
                .map(|(name, _, values)| (name, values))
                .collect(),
        )
    }

    #[test]
    fn each_experts_halves_are_quantized_from_the_fused_tensors() {
        let config = config();
        let params = AffineParams::new(4, 32).unwrap();
        let (source, stored) = checkpoint(&config, 8, None);
        let feeds = feeds(&config, &source).unwrap();
        assert_eq!(feeds.len(), config.layers.len() + 1);
        for feed in &feeds {
            let written = quantized_feed(&source, &config, feed, params).unwrap();
            let file =
                Safetensors::parse(write(views(&written).unwrap(), &metadata(params)).unwrap())
                    .unwrap();
            let fused = &stored[&format!("{feed}.experts.gate_up_proj")];
            let down = &stored[&format!("{feed}.experts.down_proj")];
            // Each matrix: its name, and expert `e`'s values of it.
            let want = |matrix: &str, e: usize| -> Vec<f32> {
                match matrix {
                    "gate_proj" => fused[e * 4096..e * 4096 + 2048].to_vec(),
                    "up_proj" => fused[e * 4096 + 2048..(e + 1) * 4096].to_vec(),
                    _ => down[e * 2048..(e + 1) * 2048].to_vec(),
                }
            };
            for matrix in ["gate_proj", "up_proj", "down_proj"] {
                let part = |p: &str| {
                    file.get(&format!("{feed}.switch_mlp.{matrix}.{p}"))
                        .unwrap()
                };
                for e in 0..8 {
                    let read = AffineWeight::expert(
                        &part("weight"),
                        &part("scales"),
                        &part("biases"),
                        params,
                        e,
                    )
                    .unwrap()
                    .dequantize();
                    for (at, (got, want)) in read.iter().zip(want(matrix, e)).enumerate() {
                        // The values span 61/64, so a level of 4 bits is about 1/16; half of it, and a bias's rounding.
                        assert!(
                            (got - want).abs() <= 1.0 / 30.0,
                            "{feed} {matrix} {e} {at}: {got} for {want}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn a_missing_tensor_or_a_stack_of_other_experts_fails() {
        let config = config();
        let params = AffineParams::new(4, 32).unwrap();
        let (source, _) = checkpoint(&config, 8, Some("model.layers.2.mlp.experts.down_proj"));
        assert!(quantized_feed(&source, &config, "model.layers.2.mlp", params).is_err());
        assert!(quantized_feed(&source, &config, "model.layers.1.mlp", params).is_ok());
        let (source, _) = checkpoint(&config, 7, None);
        assert!(quantized_feed(&source, &config, "model.layers.0.mlp", params).is_err());
    }
}
