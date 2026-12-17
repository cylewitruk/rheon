//! Experts whose tensors are slices of stacked ones, and a checkpoint's names for a text model's tensors.

use std::{borrow::Cow, collections::HashSet, iter, ops::Range};

use rheon_core::{Numbers, TensorDesc, TensorSource, TensorView};

/// Where a checkpoint keeps a text model's tensors, and its head.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Home {
    /// What its tensors' names begin with.
    pub prefix: &'static str,
    /// Its head's matrix.
    pub head: &'static str,
}

impl Home {
    /// Where checkpoints keep a text model: as MLX's converter of models with vision names it, as their authors' do, or as a model of text
    /// alone does.
    pub const USUAL: [Self; 3] = [
        Self::new("language_model.model.", "language_model.lm_head"),
        Self::new("model.language_model.", "lm_head"),
        Self::new("model.", "lm_head"),
    ];

    /// Tensors named after `prefix`, and the head `head`.
    pub const fn new(prefix: &'static str, head: &'static str) -> Self {
        Self { prefix, head }
    }
}

/// Names of experts' tensors that are slices of stacked ones: `{head}.{each}.{e}.{tail}` is slice `e` of `{head}.{stack}.{tail}`,
/// a tensor of `[experts, …]`. A tail may also be a [part](Part) of a slice of another tensor, as fused matrices are stored. And every
/// tensor may be stored in another [`Home`] than the names'. By default, no name is either.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Stacks {
    each: String,
    stack: String,
    parts: Vec<Part>,
    /// The names' home, and where they are stored instead.
    moved: Option<[Home; 2]>,
    /// The stacks whose names its folder's settings may call experts by too.
    aliases: Vec<Self>,
}

/// Every way in which a folder may keep the experts of a model: the stacks, or none, and the places. Which a folder has is worked out
/// once, from its tensors ([`find`](Self::find)). By default, each expert is on its own, where it is named.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Ways {
    stacks: Vec<Stacks>,
    /// The names' home, and each where a folder may keep them.
    homes: Vec<[Home; 2]>,
}

/// Each expert on its own, or stacked so, where it is named.
impl From<Stacks> for Ways {
    fn from(stacks: Stacks) -> Self {
        Self {
            stacks: vec![stacks],
            homes: Vec::new(),
        }
    }
}

impl Ways {
    /// Experts named as in the home `own`, kept in one of `homes`, each on its own or stacked as one of `stacks`, in the order that counts
    /// where a folder could be read in several.
    pub fn new(own: Home, homes: &[Home], stacks: Vec<Stacks>) -> Self {
        Self {
            stacks,
            homes: homes.iter().map(|&home| [own, home]).collect(),
        }
    }

    /// Each expert on its own where it is named: what its folder's settings call it may go by any of the stacks.
    pub fn each(&self) -> Stacks {
        Stacks {
            aliases: self.stacks.clone(),
            ..Stacks::default()
        }
    }

    /// The same, in the home `stored`.
    pub fn each_in(&self, stored: Home) -> Stacks {
        let own = self.homes.first().map_or(stored, |[own, _]| *own);
        self.each().moved(own, stored)
    }

    /// Each way, in the order that counts.
    pub fn every(&self) -> impl Iterator<Item = Stacks> {
        let homes = self.homes.iter().copied().map(Some);
        let nowhere_else = self.homes.is_empty().then_some(None);
        homes.chain(nowhere_else).flat_map(move |home| {
            let each = Stacks::default();
            iter::once(each)
                .chain(self.stacks.iter().cloned())
                .map(move |stacks| {
                    let way = Stacks {
                        aliases: self.stacks.clone(),
                        ..stacks
                    };
                    match home {
                        Some([own, stored]) => way.moved(own, stored),
                        None => way,
                    }
                })
        })
    }

    /// How a folder has experts: in the way in which the most of `all` are whole there, as `whole` counts them, the first of as many.
    /// `None` if none is.
    pub fn find(&self, all: usize, whole: impl Fn(&Stacks) -> usize) -> Option<Stacks> {
        let mut best: Option<(usize, Stacks)> = None;
        for way in self.every() {
            let whole = whole(&way);
            if whole > best.as_ref().map_or(0, |(most, _)| *most) {
                best = Some((whole, way));
            }
            if whole == all {
                break;
            }
        }
        best.map(|(_, way)| way)
    }

    /// The same, of `experts`, each the names of its matrices, of which a folder of `tensors` has any part: `matrix_of` says which matrix a
    /// tensor is a part of, in any encoding.
    pub fn find_parts<'t>(
        &self,
        experts: &[&[String]],
        tensors: impl IntoIterator<Item = &'t str>,
        matrix_of: impl Fn(&'t str) -> Option<&'t str>,
    ) -> Option<Stacks> {
        // A stack may be a tensor of no part's name.
        let held: HashSet<&str> = (tensors.into_iter())
            .flat_map(|tensor| [Some(tensor), matrix_of(tensor)])
            .flatten()
            .collect();
        self.find(experts.len(), |way| {
            let part = |name: &String| {
                held.contains(&*way.housed(name)) || held.contains(&*way.stored(name))
            };
            (experts.iter())
                .filter(|expert| expert.iter().any(part))
                .count()
        })
    }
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
            moved: None,
            aliases: Vec::new(),
        }
    }

    /// The same, for tensors named as in the home `own` and stored in the home `stored`.
    fn moved(mut self, own: Home, stored: Home) -> Self {
        self.moved = (own != stored).then_some([own, stored]);
        self
    }

    /// Where the names' home is stored, if that isn't itself.
    pub fn home(&self) -> Option<Home> {
        self.moved.map(|[_, stored]| stored)
    }

    /// The name that tensor or matrix `name` has where it is stored, apart from its stack.
    pub fn housed<'n>(&self, name: &'n str) -> Cow<'n, str> {
        let Some([own, stored]) = &self.moved else {
            return Cow::Borrowed(name);
        };
        let of = |from: &str, to: &str| {
            let rest = name.strip_prefix(from)?;
            Some(Cow::Owned(format!("{to}{rest}")))
        };
        of(own.prefix, stored.prefix)
            .or_else(|| of(own.head, stored.head))
            .unwrap_or(Cow::Borrowed(name))
    }

    /// The name that tensor or matrix `name` is stored under: its stack's, if it is an expert's, else its own in its home.
    pub fn stored<'n>(&self, name: &'n str) -> Cow<'n, str> {
        (self.slice(name)).map_or_else(|| self.housed(name), |(stack, _)| Cow::Owned(stack))
    }

    /// The stack that tensor or matrix `name` is a slice of, if it is an expert's, and which slice.
    fn slice(&self, name: &str) -> Option<(String, usize)> {
        // A matrix whose weight is a part of another's is stored as that.
        let (stack, expert, _) = (self.stacked(&format!("{name}.weight")))
            .filter(|(_, _, part)| part.is_some())
            .or_else(|| self.stacked(name))?;
        Some((stack, expert))
    }

    /// The names that a folder's settings may call the matrix `name` by, the one that counts first: its own, then that apart from its
    /// stack where it is stored, then its stack's, then those of other stacks its folder could have.
    pub fn called<'n>(&self, name: &'n str) -> Vec<Cow<'n, str>> {
        let mut called = vec![Cow::Borrowed(name), self.housed(name), self.stored(name)];
        let aliases = self.aliases.iter().map(|stacks| Self {
            moved: self.moved,
            ..stacks.clone()
        });
        called.extend(aliases.map(|stacks| Cow::Owned(stacks.stored(name).into_owned())));
        called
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
        let name = self.housed(name);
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
#[derive(Clone, Debug)]
pub struct Stacked<S> {
    /// The tensors as they are stored.
    pub source: S,
    /// Which are stacked.
    pub stacks: Stacks,
}

impl<S: TensorSource> TensorSource for Stacked<S> {
    fn tensor(&self, name: &str) -> Option<TensorView<'_>> {
        if let Some(own) = self.source.tensor(&self.stacks.housed(name)) {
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
        self.source.raw(&self.stacks.housed(name))
    }

    fn numbers(&self, name: &str) -> Option<&Numbers> {
        self.source.numbers(&self.stacks.housed(name))
    }

    /// The stacked name of an expert's tensor or matrix, whether or not it is also stored as its own, as a copy of each expert stores
    /// it: the name its quantization is given under, after its own.
    fn stored<'n>(&self, name: &'n str) -> Cow<'n, str> {
        match self.stacks.stored(name) {
            Cow::Borrowed(name) => self.source.stored(name),
            Cow::Owned(name) => Cow::Owned(self.source.stored(&name).into_owned()),
        }
    }

    /// As its stacks may, then as the source may.
    fn called<'n>(&self, name: &'n str) -> Vec<Cow<'n, str>> {
        let mut called = self.stacks.called(name);
        called.extend(self.source.called(name));
        called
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
    fn names_of_one_home_are_found_in_another() {
        let mut source = source();
        let head = (TensorDesc::new(DType::U8, [1]), vec![9]);
        source.source.0.insert("top".into(), head);
        let [own, stored] = [Home::new("model.", "lm_head"), Home::new("l.", "top")];
        source.stacks = source.stacks.moved(own, stored);
        let bytes = |name: &str| source.tensor(name).map(|view| view.bytes().to_vec());
        assert_eq!(
            bytes("model.1.mlp.experts.2.up.weight"),
            Some((32..48).collect())
        );
        assert_eq!(bytes("model.1.mlp.experts.0.up.weight"), Some(vec![7]));
        assert_eq!(bytes("lm_head"), Some(vec![9]));
        assert_eq!(
            source.stored("model.1.mlp.experts.2.up"),
            "l.1.mlp.switch_mlp.up"
        );
        assert_eq!(source.stored("model.1.norm"), "l.1.norm");
        // In its own home nothing is renamed.
        assert_eq!(Stacks::default().moved(own, own), Stacks::default());
    }

    /// The names of the matrices of three experts of a layer after `model.`.
    fn three() -> Vec<Vec<String>> {
        let expert = |e: usize| ["gate", "up"].map(|m| format!("model.1.experts.{e}.{m}_proj"));
        (0..3).map(|e| expert(e).into()).collect()
    }

    /// The authors' stacks, gate and up in one, and MLX's, in two homes.
    fn ways() -> Ways {
        let part = |tail: &str, at| Part {
            tail: tail.into(),
            stored: "gate_up_proj".into(),
            at,
            of: 2,
        };
        let parts = vec![part("gate_proj.weight", 0), part("up_proj.weight", 1)];
        let fused = Stacks::with_parts("experts", "experts", parts);
        let homes = [Home::new("model.", "lm_head"), Home::new("l.", "top")];
        Ways::new(
            homes[0],
            &homes,
            vec![fused, Stacks::new("experts", "switch_mlp")],
        )
    }

    /// Where `ways` finds the first expert's gate in a folder of `tensors`, each of so many rows or slices: whole, and any part.
    fn found(ways: &Ways, tensors: &[(&str, usize)]) -> [Option<String>; 2] {
        let experts = three();
        let experts: Vec<&[String]> = experts.iter().map(Vec::as_slice).collect();
        let of = |&(name, slices): &(&str, usize)| {
            let desc = TensorDesc::new(DType::U8, [slices, 2, 2]);
            let bytes = vec![0; desc.byte_len()];
            (name.to_owned(), (desc, bytes))
        };
        let source = Source(tensors.iter().map(of).collect());
        let whole = ways.find(experts.len(), |way| {
            let there = Stacked {
                source: &source,
                stacks: way.clone(),
            };
            let matrix = |name: &String| there.tensor(&format!("{name}.weight")).is_some();
            let whole = experts.iter().filter(|expert| expert.iter().all(matrix));
            whole.count()
        });
        let names = tensors.iter().map(|(name, _)| *name);
        let parts = ways.find_parts(&experts, names, |name| name.strip_suffix(".weight"));
        [whole, parts].map(|way| Some(way?.stored(&experts[0][0]).into_owned()))
    }

    #[test]
    fn a_folder_is_found_in_the_way_that_holds_the_most_whole() {
        let ways = ways();
        let each = |home: &str, e: usize| {
            ["gate", "up"].map(|m| format!("{home}1.experts.{e}.{m}_proj.weight"))
        };
        let [own, other] = [each("model.", 0), each("l.", 0)];
        let mlx = [
            "l.1.switch_mlp.gate_proj.weight",
            "l.1.switch_mlp.up_proj.weight",
        ];
        let want = |name: &str| Some(name.to_owned());
        for (tensors, stored) in [
            (
                &[(&*own[0], 4), (&own[1], 4)][..],
                want("model.1.experts.0.gate_proj"),
            ),
            (
                &[(&other[0], 4), (&other[1], 4)],
                want("l.1.experts.0.gate_proj"),
            ),
            (
                &[("model.1.experts.gate_up_proj", 3)],
                want("model.1.experts.gate_up_proj"),
            ),
            (
                &[("l.1.experts.gate_up_proj", 3)],
                want("l.1.experts.gate_up_proj"),
            ),
            (
                &[(mlx[0], 3), (mlx[1], 3)],
                want("l.1.switch_mlp.gate_proj"),
            ),
            // A stack of one slice, in the first home, holds fewer than one of three in the other.
            (
                &[
                    ("model.1.experts.gate_up_proj", 1),
                    (mlx[0], 3),
                    (mlx[1], 3),
                ],
                want("l.1.switch_mlp.gate_proj"),
            ),
            // As many: the first way.
            (
                &[
                    ("model.1.experts.gate_up_proj", 2),
                    (mlx[0], 2),
                    (mlx[1], 3),
                ],
                want("model.1.experts.gate_up_proj"),
            ),
            // No expert has all its matrices; a stack without slices has none.
            (&[(&own[0], 4), (mlx[0], 3)], None),
            (&[("model.1.experts.gate_up_proj", 0)], None),
            (&[], None),
        ] {
            assert_eq!(found(&ways, tensors)[0], stored, "{tensors:?}");
        }
        // Where parts of the most are, if none is whole; nowhere for other tensors.
        for (tensors, parts) in [
            (
                &[(&*own[0], 4), (mlx[0], 3)][..],
                want("l.1.switch_mlp.gate_proj"),
            ),
            (&[(&*other[1], 4)], want("l.1.experts.0.gate_proj")),
            (&[("l.1.norm.weight", 3)], None),
        ] {
            assert_eq!(found(&ways, tensors), [None, parts], "{tensors:?}");
        }
        // One way alone is sought in, and where it is named: each on its own, or stacked so.
        let alone = Ways::from(Stacks::new("experts", "switch_mlp"));
        assert_eq!(found(&alone, &[(mlx[0], 3), (mlx[1], 3)]), [None, None]);
        let here = mlx.map(|name| name.replace("l.1", "model.1"));
        let here = [(&*here[0], 3), (&*here[1], 3)];
        assert_eq!(
            found(&alone, &here)[0],
            want("model.1.switch_mlp.gate_proj")
        );
        assert_eq!(found(&Ways::default(), &here), [None, None]);
    }

    #[test]
    fn a_folders_settings_may_call_an_expert_as_any_stack_does() {
        let ways = ways();
        let name = "model.1.experts.2.up_proj";
        let [fused, mlx] = ["experts.gate_up_proj", "switch_mlp.up_proj"];
        let in_home = ways.each_in(Home::new("l.", "top"));
        let each = "l.1.experts.2.up_proj".to_owned();
        let stacks = [fused, mlx].map(|stack| format!("l.1.{stack}"));
        let want = [name, &each, &each, &stacks[0], &stacks[1]];
        assert_eq!(in_home.called(name), want);
        // It is stored in no stack.
        assert_eq!(in_home.stored(name), each);
        assert_eq!(in_home.home(), Some(Home::new("l.", "top")));
        assert_eq!(
            (ways.each().home(), ways.each().stored(name)),
            (None, name.into())
        );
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
