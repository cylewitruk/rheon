//! Experts whose tensors are slices of stacked ones.

use std::{borrow::Cow, ops::Range};

use rheon_core::{TensorDesc, TensorSource, TensorView};

/// Names of experts' tensors that are slices of stacked ones: `{head}.{each}.{e}.{tail}` is slice `e` of `{head}.{stack}.{tail}`,
/// a tensor of `[experts, …]`. A tail may also be a [part](Part) of a slice of another tensor, as fused matrices are stored. By default,
/// no name is.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Stacks {
    each: String,
    stack: String,
    parts: Vec<Part>,
}

/// A tail whose tensor is share `at` of `of` equal shares of the rows of each expert's slice of the tensor whose tail is `stored`: as
/// a gate's and an up's matrices are stored one after the other in one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Part {
    /// The tail of the expert's tensor, e.g. `gate_proj.weight`.
    pub tail: String,
    /// The tail of the stacked tensor that holds it, e.g. `gate_up_proj`.
    pub stored: String,
    /// Which share of the slice's rows it is.
    pub at: usize,
    /// Of how many.
    pub of: usize,
}

/// Where a slice of a stacked tensor is.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Slice {
    /// The stacked tensor.
    pub tensor: String,
    /// The slice's type and shape.
    pub desc: TensorDesc,
    /// Its bytes, within the stacked tensor's.
    pub range: Range<usize>,
}

impl Stacks {
    /// Experts called `{each}.{e}`, whose tensors are stacked in `{stack}`, e.g. `experts` and `switch_mlp`.
    pub fn new(each: &str, stack: &str) -> Self {
        Self::with_parts(each, stack, Vec::new())
    }

    /// The same, where tails that `parts` names are parts of other stacked tensors.
    pub fn with_parts(each: &str, stack: &str, parts: Vec<Part>) -> Self {
        Self {
            each: each.into(),
            stack: stack.into(),
            parts,
        }
    }

    /// The slice that `name` is, of the stacked tensor that `stacked` describes. `None` if `name` isn't an expert's, or its stacked
    /// tensor isn't there or has no slice for that expert.
    pub fn resolve(
        &self,
        name: &str,
        stacked: impl FnOnce(&str) -> Option<TensorDesc>,
    ) -> Option<Slice> {
        let (tensor, expert, part) = self.stacked(name)?;
        let stacked = stacked(&tensor)?;
        let (&experts, shape) = stacked.shape.split_first()?;
        let desc = TensorDesc::new(stacked.dtype, shape);
        let len = desc.checked_byte_len()?;
        let start = len.checked_mul(expert)?;
        if expert >= experts || stacked.checked_byte_len()? != len.checked_mul(experts)? {
            return None;
        }
        let Some(part) = part else {
            return Some(Slice {
                tensor,
                desc,
                range: start..start + len,
            });
        };
        // Share `at` of the slice's rows.
        let (&rows, rest) = shape.split_first()?;
        if part.of == 0 || part.at >= part.of || !rows.is_multiple_of(part.of) {
            return None;
        }
        let rows_of_share: Vec<usize> = [rows / part.of]
            .into_iter()
            .chain(rest.iter().copied())
            .collect();
        let desc = TensorDesc::new(stacked.dtype, rows_of_share);
        let part_len = desc.checked_byte_len()?;
        let start = start.checked_add(part_len.checked_mul(part.at)?)?;
        Some(Slice {
            tensor,
            desc,
            range: start..start + part_len,
        })
    }

    /// The stacked tensor of `name`, which of its slices it is, and which part of that, if any.
    fn stacked(&self, name: &str) -> Option<(String, usize, Option<&Part>)> {
        if self.each.is_empty() {
            return None;
        }
        let words: Vec<&str> = name.split('.').collect();
        let at = words.windows(3).position(|w| {
            w[0] == self.each && w[1].parse::<usize>().is_ok_and(|e| e.to_string() == w[1])
        })?;
        let expert = words[at + 1].parse().ok()?;
        let tail = words[at + 2..].join(".");
        let part = self.parts.iter().find(|part| part.tail == tail);
        let mut stacked = words[..at].to_vec();
        stacked.push(&self.stack);
        let stored = part.map_or(tail.as_str(), |part| part.stored.as_str());
        Some((format!("{}.{stored}", stacked.join(".")), expert, part))
    }
}

/// `source`, in which each slice of a stacked tensor is also a tensor of its own.
#[derive(Debug)]
pub struct Stacked<S> {
    /// The tensors as they are stored.
    pub source: S,
    /// Which are stacked.
    pub stacks: Stacks,
}

impl<S: TensorSource> TensorSource for Stacked<S> {
    fn tensor(&self, name: &str) -> Option<TensorView<'_>> {
        if let Some(own) = self.source.tensor(name) {
            return Some(own);
        }
        let mut view = None;
        let slice = self.stacks.resolve(name, |stacked| {
            view = self.source.tensor(stacked);
            view.as_ref().map(|view| view.desc().clone())
        })?;
        let bytes = view?.bytes().get(slice.range)?;
        TensorView::new(slice.desc, bytes).ok()
    }

    fn raw(&self, name: &str) -> Option<(&str, &[usize], &[u8])> {
        self.source.raw(name)
    }

    /// The stacked name of an expert's tensor or matrix, unless it is stored as its own: a tensor `name`, or a matrix whose `name.weight`
    /// is.
    fn stored<'n>(&self, name: &'n str) -> Cow<'n, str> {
        let own = |name: &str| self.source.tensor(name).is_some();
        if own(name) || own(&format!("{name}.weight")) {
            return self.source.stored(name);
        }
        // A matrix whose weight is a part of another's is stored as that.
        let weight = format!("{name}.weight");
        if let Some((stacked, _, Some(_))) = self.stacks.stacked(&weight) {
            return Cow::Owned(self.source.stored(&stacked).into_owned());
        }
        match self.stacks.stacked(name) {
            Some((stacked, _, _)) => Cow::Owned(self.source.stored(&stacked).into_owned()),
            None => self.source.stored(name),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use rheon_core::DType;

    use super::*;

    struct Source(HashMap<String, (TensorDesc, Vec<u8>)>);

    impl TensorSource for Source {
        fn tensor(&self, name: &str) -> Option<TensorView<'_>> {
            let (desc, bytes) = self.0.get(name)?;
            TensorView::new(desc.clone(), bytes).ok()
        }
    }

    /// Three experts' `[2, 2]` matrices of `u32`, stacked, and a tensor of its own.
    fn source() -> Stacked<Source> {
        let stacked = TensorDesc::new(DType::U32, [3, 2, 2]);
        let bytes: Vec<u8> = (0..48).collect();
        let own = (TensorDesc::new(DType::U8, [1]), vec![7]);
        let tensors = [
            ("l.1.mlp.switch_mlp.up.weight".into(), (stacked, bytes)),
            ("l.1.mlp.experts.0.up.weight".into(), own),
        ];
        Stacked {
            source: Source(tensors.into_iter().collect()),
            stacks: Stacks::new("experts", "switch_mlp"),
        }
    }

    #[test]
    fn each_expert_is_its_slice() {
        let source = source();
        let view = source.tensor("l.1.mlp.experts.2.up.weight").unwrap();
        assert_eq!(view.desc(), &TensorDesc::new(DType::U32, [2, 2]));
        assert_eq!(view.bytes(), &(32..48).collect::<Vec<u8>>()[..]);
        let view = source.tensor("l.1.mlp.experts.1.up.weight").unwrap();
        assert_eq!(view.bytes(), &(16..32).collect::<Vec<u8>>()[..]);
    }

    #[test]
    fn a_stored_tensor_comes_first_and_others_are_none() {
        let source = source();
        assert_eq!(
            source
                .tensor("l.1.mlp.experts.0.up.weight")
                .unwrap()
                .bytes(),
            [7]
        );
        for name in [
            "l.1.mlp.experts.3.up.weight",
            "l.1.mlp.experts.01.up.weight",
            "l.1.mlp.experts.1.down.weight",
            "l.1.mlp.experts.1",
            "l.1.mlp.switch_mlp.1.up.weight",
        ] {
            assert!(source.tensor(name).is_none(), "{name}");
        }
        assert_eq!(Stacks::default().resolve("experts.0.w", |_| None), None);
    }

    #[test]
    fn parts_of_fused_slices_are_their_shares_of_rows() {
        // Two experts' gate and up, `[2, 2]` each, fused as `[2, 4, 2]` of `u8`, and their down, unfused.
        let fused = (
            TensorDesc::new(DType::U8, [2, 4, 2]),
            (0..16).collect::<Vec<u8>>(),
        );
        let down = (
            TensorDesc::new(DType::U8, [2, 2, 2]),
            (100..108).collect::<Vec<u8>>(),
        );
        let part = |tail: &str, stored: &str, at, of| Part {
            tail: tail.into(),
            stored: stored.into(),
            at,
            of,
        };
        let source = Stacked {
            source: Source(
                [
                    ("l.mlp.experts.gate_up_proj".to_string(), fused),
                    ("l.mlp.experts.down_proj".to_string(), down),
                ]
                .into_iter()
                .collect(),
            ),
            stacks: Stacks::with_parts(
                "experts",
                "experts",
                vec![
                    part("gate_proj.weight", "gate_up_proj", 0, 2),
                    part("up_proj.weight", "gate_up_proj", 1, 2),
                    part("down_proj.weight", "down_proj", 0, 1),
                ],
            ),
        };
        let bytes = |name: &str| {
            source
                .tensor(name)
                .map(|v| (v.desc().shape.clone(), v.bytes().to_vec()))
        };
        assert_eq!(
            bytes("l.mlp.experts.1.gate_proj.weight"),
            Some((vec![2, 2], (8..12).collect()))
        );
        assert_eq!(
            bytes("l.mlp.experts.1.up_proj.weight"),
            Some((vec![2, 2], (12..16).collect()))
        );
        assert_eq!(
            bytes("l.mlp.experts.0.down_proj.weight"),
            Some((vec![2, 2], (100..104).collect()))
        );
        assert_eq!(bytes("l.mlp.experts.2.gate_proj.weight"), None);
        assert_eq!(
            source.stored("l.mlp.experts.0.up_proj"),
            "l.mlp.experts.gate_up_proj"
        );
        assert_eq!(
            source.stored("l.mlp.experts.1.down_proj"),
            "l.mlp.experts.down_proj"
        );
    }
}
