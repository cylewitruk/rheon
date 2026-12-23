//! One made-up model in other forms and under other names, for tests of what reads a model in any: its matrices quantized, and the same
//! values plain; escaped; its experts stacked; its tensors renamed. And how far apart what two engines say is.

use std::{collections::BTreeMap, fs, path::Path};

use rheon_core::{
    DType, Dense, DenseLayout, Encoding as _, HostMatrix as _, QuantFormat as _, Result,
    TensorDesc, TensorFile, TensorSource as _, TensorView, escape, named,
};
use rheon_quant_mlx::{Affine, AffineParams, AffineWeight, Paletting};
use rheon_sample::{Chooser, Limit, TokenEngine};
use rheon_testing::{folder::Folder, values};
use rheon_weights_safetensors::write;

/// A matrix, or a stack of them, in two forms: its tensors' names after its own, with their descriptors and bytes.
type Parts = Vec<(&'static str, TensorDesc, Vec<u8>)>;

/// The matrix of `shape`, or the stack of such matrices, that holds `floats`: quantized as `params` say, with scales and biases of type
/// `scales`; and the values it then has, plain, in `f32`. Each scale is a power of two, and each bias half the levels below zero, so
/// that every value is a `bf16`: products that round their weights first read the same of both.
fn quantized(floats: &[f32], shape: &[usize], params: AffineParams, scales: DType) -> [Parts; 2] {
    let (&cols, outer) = shape.split_last().unwrap();
    let half = f32::from(1_u8 << (params.bits() - 1));
    let (mut words, mut steps, mut biases) = (Vec::new(), Vec::new(), Vec::new());
    for group in floats.chunks_exact(params.group_size()) {
        let most = group
            .iter()
            .fold(f32::MIN_POSITIVE, |most, v| v.abs().max(most));
        let step = (most / (half - 1.0)).log2().ceil().exp2();
        steps.push(step);
        biases.push(-half * step);
        let levels: Vec<u8> = (group.iter())
            .map(|v| {
                #[expect(
                    clippy::cast_possible_truncation,
                    clippy::cast_sign_loss,
                    reason = "a level, from 0"
                )]
                let level = ((v / step).round() + half) as u8;
                level
            })
            .collect();
        let packed = params.pack(&levels).unwrap();
        words.extend(packed.iter().flat_map(|word| word.to_le_bytes()));
    }
    let of = |last: usize, dtype| TensorDesc::new(dtype, [outer, &[last]].concat());
    let groups = of(cols / params.group_size(), scales);
    let parts = vec![
        (
            "weight",
            of(cols * usize::from(params.bits()) / 32, DType::U32),
            words,
        ),
        ("scales", groups.clone(), values::bytes(scales, &steps)),
        ("biases", groups, values::bytes(scales, &biases)),
    ];
    // As one matrix of every row.
    let rows = floats.len() / cols;
    let flat: Vec<TensorView<'_>> = (parts.iter())
        .map(|(_, desc, bytes)| {
            let last = *desc.shape.last().unwrap();
            TensorView::new(TensorDesc::new(desc.dtype, [rows, last]), bytes).unwrap()
        })
        .collect();
    let read = AffineWeight::new(&flat[0], &flat[1], &flat[2], params).unwrap();
    let plain = values::bytes(DType::F32, &read.dequantize());
    let plain = vec![("weight", TensorDesc::new(DType::F32, shape), plain)];
    [parts, plain]
}

/// Two copies of `file`: one whose matrices that `picks` names (without their `.weight`) are quantized as `params` say, with scales and
/// biases of type `scales`; and one that holds the values they then have, plain, in `f32`.
pub fn copies(
    file: &TensorFile,
    params: AffineParams,
    scales: DType,
    picks: impl Fn(&str) -> bool,
) -> [TensorFile; 2] {
    let mut copies = [TensorFile::default(), TensorFile::default()];
    for (name, (desc, bytes)) in &file.tensors {
        let matrix = name.strip_suffix(".weight").filter(|matrix| picks(matrix));
        let Some(matrix) = matrix else {
            for copy in &mut copies {
                copy.insert(name.clone(), desc.clone(), bytes.clone())
                    .unwrap();
            }
            continue;
        };
        let floats = file.require(name).unwrap().to_f32s().unwrap();
        let forms = quantized(&floats, &desc.shape, params, scales);
        for (copy, parts) in copies.iter_mut().zip(forms) {
            for (part, desc, bytes) in parts {
                copy.insert(format!("{matrix}.{part}"), desc, bytes)
                    .unwrap();
            }
        }
    }
    copies
}

/// `file` with its plain `bf16` matrices that `picks` names escaped.
pub fn escaped(file: &TensorFile, picks: impl Fn(&str) -> bool) -> TensorFile {
    let mut copy = file.clone();
    for (name, (desc, bytes)) in &file.tensors {
        let matrix = name.strip_suffix(".weight").filter(|matrix| picks(matrix));
        let (Some(matrix), &[rows, cols]) = (matrix, &desc.shape[..]) else {
            continue;
        };
        let (plain, shape) = (DenseLayout::Plain(desc.dtype), [rows, cols]);
        let view = TensorView::new(desc.clone(), bytes).unwrap();
        let (layout, parts) = escape(&plain, shape, &[view]).unwrap().expect("escaped");
        copy.tensors.remove(name);
        for (name, desc, bytes) in named::<Dense>(matrix, &layout, shape, parts).unwrap() {
            copy.insert(name, desc, bytes).unwrap();
        }
    }
    copy
}

/// `file` with its quantized matrices that `picks` names, each of `params`, paletted.
pub fn paletted(
    file: &TensorFile,
    params: AffineParams,
    picks: impl Fn(&str) -> bool,
) -> TensorFile {
    let mut copy = file.clone();
    let matrices = (file.tensors.keys())
        .filter_map(|name| name.strip_suffix(".scales"))
        .filter(|matrix| picks(matrix));
    for matrix in matrices {
        let held = Affine::from(params).matrix(file, matrix, None).unwrap();
        let names = Affine::part_names(&held.layout(), matrix);
        let parts: Vec<TensorView<'_>> = (names.iter())
            .map(|name| file.require(name).unwrap())
            .collect();
        let (layout, parts) = (Paletting.encode(&held.layout(), held.shape(), &parts))
            .unwrap()
            .expect("paletted");
        copy.tensors.retain(|name, _| !names.contains(name));
        for (name, desc, bytes) in named::<Affine>(matrix, &layout, held.shape(), parts).unwrap() {
            copy.insert(name, desc, bytes).unwrap();
        }
    }
    copy
}

/// `file` with each tensor under the name that `rename` gives it.
pub fn renamed(file: &TensorFile, rename: impl Fn(&str) -> String) -> TensorFile {
    let mut copy = TensorFile {
        metadata: file.metadata.clone(),
        ..TensorFile::default()
    };
    for (name, (desc, bytes)) in &file.tensors {
        copy.insert(rename(name), desc.clone(), bytes.clone())
            .unwrap();
    }
    copy
}

/// `file` with the tensors of its experts, `….experts.{e}.{tail}`, stacked in order as MLX stacks them: `….switch_mlp.{tail}`.
pub fn stacked(file: &TensorFile) -> TensorFile {
    let mut copy = file.clone();
    let mut stacks: BTreeMap<String, BTreeMap<usize, (TensorDesc, Vec<u8>)>> = BTreeMap::new();
    for (name, held) in &file.tensors {
        let found = name.split_once(".experts.").and_then(|(layer, rest)| {
            let (expert, tail) = rest.split_once('.')?;
            Some((format!("{layer}.switch_mlp.{tail}"), expert.parse().ok()?))
        });
        if let Some((stack, expert)) = found {
            copy.tensors.remove(name);
            stacks
                .entry(stack)
                .or_default()
                .insert(expert, held.clone());
        }
    }
    for (stack, experts) in stacks {
        let one = &experts[&0].0;
        let desc = TensorDesc::new(one.dtype, [&[experts.len()], &one.shape[..]].concat());
        let bytes = experts.into_values().flat_map(|(_, bytes)| bytes).collect();
        copy.insert(stack, desc, bytes).unwrap();
    }
    copy
}

/// Whether `file` has a matrix `name` whose rows are whole groups of 32.
pub fn in_groups(file: &TensorFile, name: &str) -> bool {
    let weight = file.tensors.get(&format!("{name}.weight"));
    weight.is_some_and(|(desc, _)| matches!(desc.shape[..], [_, cols] if cols.is_multiple_of(32)))
}

/// `file` written to `dir` as `model.safetensors`.
pub fn save(dir: &Path, file: &TensorFile) {
    let views = (file.tensors.iter()).map(|(name, (desc, bytes))| {
        let view = TensorView::new(desc.clone(), bytes).unwrap();
        (name.as_str(), view)
    });
    let bytes = write(views, &file.metadata).unwrap();
    fs::write(dir.join("model.safetensors"), bytes).unwrap();
}

/// A folder, tagged `tag` in its name, of `config`, its `config.json`, and `file`'s tensors.
pub fn folder(tag: &str, config: &str, file: &TensorFile) -> Folder {
    let folder = Folder::new(tag);
    fs::write(folder.0.join("config.json"), config).unwrap();
    save(&folder.0, file);
    folder
}

/// What an engine says after a token: the next one it picks, and the log probability of each of the likeliest.
pub type Row = (u32, BTreeMap<u32, f32>);

/// What it says after each token of a run.
pub type Said = Vec<Row>;

/// What `engine` says over a greedy run that reads `prompt` and decodes `new` tokens, or fewer if it ends: of the 255 likeliest tokens.
///
/// # Panics
///
/// If the run fails.
pub fn said(engine: &mut impl TokenEngine, prompt: &[u32], new: usize) -> Said {
    try_said(engine, prompt, new).unwrap()
}

/// [`said`], or the run's failure.
///
/// # Panics
///
/// If a pick has no log probabilities.
pub fn try_said(engine: &mut impl TokenEngine, prompt: &[u32], new: usize) -> Result<Said> {
    engine.read(prompt, &likeliest(), &Limit::None)?;
    decoded(engine, new)
}

/// What `engine` says as it decodes `new` tokens on from where it is, or fewer if it ends, as [`said`] tells of them; or the failure.
///
/// # Panics
///
/// If a pick has no log probabilities.
pub fn decoded(engine: &mut impl TokenEngine, new: usize) -> Result<Said> {
    let chooser = likeliest();
    let mut said = Vec::new();
    for _ in 0..new {
        let pick = engine.decode(&chooser, &Limit::None)?;
        let top = pick.logprobs.expect("log probabilities").top;
        let row = top.iter().map(|likely| (likely.token, likely.logprob));
        said.push((pick.token, row.collect()));
        if engine.ends().contains(&pick.token) {
            break;
        }
    }
    Ok(said)
}

/// Greedy choosing, telling of the 255 likeliest tokens.
fn likeliest() -> Chooser {
    Chooser {
        logprobs: Some(u8::MAX),
        ..Chooser::greedy()
    }
}

/// The most that a log probability of `got` is from `want`'s, of the tokens both tell of.
///
/// # Panics
///
/// If they pick other tokens, or tell of none.
pub fn apart(got: &[Row], want: &[Row]) -> f32 {
    let picked = |said: &[Row]| said.iter().map(|(token, _)| *token).collect::<Vec<_>>();
    assert_eq!(picked(got), picked(want));
    let both = (got.iter().zip(want)).flat_map(|((_, got), (_, want))| {
        (got.iter()).filter_map(|(token, value)| Some((value - want.get(token)?).abs()))
    });
    both.reduce(f32::max).expect("log probabilities")
}
