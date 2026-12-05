//! Experts whose tensors are slices of stacked ones.

use std::{borrow::Cow, ops::Range};

use rheon_core::{TensorDesc, TensorSource, TensorView};

/// Names of experts' tensors that are slices of stacked ones: `{head}.{each}.{e}.{tail}` is slice `e` of `{head}.{stack}.{tail}`,
/// a tensor of `[experts, …]`. By default, no name is.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Stacks {
    each: String,
    stack: String,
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
        Self {
            each: each.into(),
            stack: stack.into(),
        }
    }

    /// The slice that `name` is, of the stacked tensor that `stacked` describes. `None` if `name` isn't an expert's, or its stacked
    /// tensor isn't there or has no slice for that expert.
    pub fn resolve(
        &self,
        name: &str,
        stacked: impl FnOnce(&str) -> Option<TensorDesc>,
    ) -> Option<Slice> {
        let (tensor, expert) = self.stacked(name)?;
        let stacked = stacked(&tensor)?;
        let (&experts, shape) = stacked.shape.split_first()?;
        let desc = TensorDesc::new(stacked.dtype, shape);
        let len = desc.checked_byte_len()?;
        let start = len.checked_mul(expert)?;
        (expert < experts && stacked.checked_byte_len()? == len.checked_mul(experts)?).then(|| {
            Slice {
                tensor,
                desc,
                range: start..start + len,
            }
        })
    }

    /// The stacked tensor of `name`, and which of its slices it is.
    fn stacked(&self, name: &str) -> Option<(String, usize)> {
        if self.each.is_empty() {
            return None;
        }
        let parts: Vec<&str> = name.split('.').collect();
        let at = parts.windows(3).position(|w| {
            w[0] == self.each && w[1].parse::<usize>().is_ok_and(|e| e.to_string() == w[1])
        })?;
        let expert = parts[at + 1].parse().ok()?;
        let mut stacked = parts[..at].to_vec();
        stacked.push(&self.stack);
        stacked.extend(&parts[at + 2..]);
        Some((stacked.join("."), expert))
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

    /// The stacked name of an expert's tensor or matrix, unless it is stored as its own: a tensor `name`, or a matrix whose `name.weight`
    /// is.
    fn stored<'n>(&self, name: &'n str) -> Cow<'n, str> {
        let own = |name: &str| self.source.tensor(name).is_some();
        match self.stacks.stacked(name) {
            Some((stacked, _)) if !own(name) && !own(&format!("{name}.weight")) => {
                Cow::Owned(self.source.stored(&stacked).into_owned())
            }
            _ => self.source.stored(name),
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
}
