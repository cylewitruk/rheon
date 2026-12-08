//! The hello over a link in one process: what both must share, the tensors of the experts the rank that routes lacks, and the
//! placement; and catalogs built from those descriptions, which are those of the whole folder.

use std::{collections::BTreeMap, thread};

use rheon_core::{
    Activations, DType, Dense, Error, Expert, ExpertCatalog, ExpertKey, LayerNames, Layered,
    QuantFormat, Result, Set, TensorDesc, TensorSource, TensorView,
};
use rheon_experts::{Stacked, Stacks};
use rheon_parallel_expert::{FromCatalog, Placement, agree, described, hear, tell};
use rheon_quant_mlx::{Affine, AffineLayout, AffineParams, palette::Palette};
use rheon_transport::Requests as _;

/// Experts of three matrices: two of `[16, 32]`, then one of `[32, 32]`.
struct Kind;

impl Expert for Kind {
    type Params = ();

    fn shapes((): &()) -> Vec<[usize; 2]> {
        vec![[16, 32], [16, 32], [32, 32]]
    }

    fn activations((): &()) -> Activations {
        Activations {
            dtype: DType::BF16,
            width: 32,
        }
    }
}

type Experts<Q> = Set<Kind, Q, ()>;

/// Tensors by name, of zeros.
#[derive(Default)]
struct Source(BTreeMap<String, (TensorDesc, Vec<u8>)>);

impl Source {
    fn put(&mut self, name: String, desc: TensorDesc) {
        let bytes = vec![0; desc.byte_len()];
        self.0.insert(name, (desc, bytes));
    }

    /// The same without the tensors whose names `drop` picks.
    fn without(&self, drop: impl Fn(&str) -> bool) -> Self {
        let kept = self.0.iter().filter(|(name, _)| !drop(name));
        Self(
            kept.map(|(name, value)| (name.clone(), value.clone()))
                .collect(),
        )
    }
}

impl TensorSource for Source {
    fn tensor(&self, name: &str) -> Option<TensorView<'_>> {
        let (desc, bytes) = self.0.get(name)?;
        TensorView::new(desc.clone(), bytes).ok()
    }
}

/// The names of `layers` layers of `experts` experts, long ones, so that an answer takes several pieces; the last layer optional.
fn names(layers: u16, experts: u16, optional: bool) -> Vec<LayerNames> {
    let long = "a.long.prefix.that.makes.each.name.long.".repeat(4);
    (0..layers)
        .map(|layer| LayerNames {
            layer,
            experts: (0..experts)
                .map(|e| {
                    ["gate", "up", "down"]
                        .map(|m| format!("{long}l{layer}.experts.{e}.{m}"))
                        .into()
                })
                .collect(),
            optional: optional && layer == layers - 1,
        })
        .collect()
}

/// A folder of every expert of `names`' layers but those `skip` names, stored densely in `bf16`.
fn dense(names: &[LayerNames], skip: &[u16]) -> Source {
    let mut source = Source::default();
    for layer in names.iter().filter(|layer| !skip.contains(&layer.layer)) {
        for expert in &layer.experts {
            for (name, [rows, cols]) in expert.iter().zip(Kind::shapes(&())) {
                source.put(
                    format!("{name}.weight"),
                    TensorDesc::new(DType::BF16, [rows, cols]),
                );
            }
        }
    }
    source
}

/// The catalog of `names`' layers that `source` has, in `format`.
fn catalog<Q: QuantFormat>(
    format: &Q,
    source: &impl TensorSource,
    names: &[LayerNames],
) -> ExpertCatalog<Experts<Q>> {
    let mut catalog = ExpertCatalog::default();
    for layer in names {
        if layer.experts[0]
            .iter()
            .all(|name| format.matrix(source, name).is_ok())
        {
            catalog
                .add(format, source, layer.layer, (), &layer.experts)
                .unwrap();
        }
    }
    catalog
}

/// Whether two catalogs have the same layers, layouts and tensors' names.
fn same<Q: QuantFormat>(got: &ExpertCatalog<Experts<Q>>, want: &ExpertCatalog<Experts<Q>>) -> bool {
    let layers = |c: &ExpertCatalog<Experts<Q>>| {
        c.layers()
            .map(|(layer, experts)| (layer, experts.count()))
            .collect::<Vec<_>>()
    };
    layers(got) == layers(want)
        && want.layers().all(|(layer, experts)| {
            (0..u16::try_from(experts.count()).unwrap()).all(|expert| {
                let key = ExpertKey { layer, expert };
                got.layout(key).unwrap() == want.layout(key).unwrap()
                    && got.tensors(key).unwrap() == want.tensors(key).unwrap()
            })
        })
}

/// A placement of `layers` layers of `experts` that gives the serving rank odd experts.
fn placement(layers: u16, experts: usize) -> Placement {
    Placement::by_rule(
        0,
        (0..layers)
            .map(|layer| (layer, experts))
            .collect::<Vec<_>>(),
        |key| key.expert % 2,
    )
}

/// What a serving rank's hello came to, on a thread of its own: answered from `catalog` and `tensors`, agreeing to `b"same"`, ready
/// unless `ready` says not.
fn serving<Q: QuantFormat>(
    server: rheon_transport_inproc::Server,
    (catalog, tensors, names): (ExpertCatalog<Experts<Q>>, Source, Vec<LayerNames>),
    ready: Result<()>,
) -> thread::JoinHandle<Result<Option<Placement>>>
where
    Source: Send,
{
    thread::spawn(move || {
        let mut ready = Some(ready);
        let mut answers = FromCatalog {
            catalog: &catalog,
            names: &names,
            tensors: &tensors,
            agree: |theirs: &[u8]| match theirs {
                b"same" => Ok(()),
                _ => Err(Error::InvalidConfig("the model's settings differ".into())),
            },
            ready: |_: &Placement| ready.take().unwrap_or(Ok(())),
        };
        hear(&server, &mut answers)
    })
}

#[test]
fn catalogs_from_descriptions_are_the_whole_folders() {
    // Three layers of 64, the last one that a folder may lack, which the serving rank lacks too.
    let names = names(3, 64, true);
    let whole = dense(&names, &[2]);
    let want = catalog(&Dense, &whole, &names);
    // The rank that routes lacks some of layer 0's experts, and all of layer 1's.
    let partial = whole.without(|name| {
        name.contains("l1.") || name.contains("l0.experts.1.") || name.contains("l0.experts.33.")
    });
    let (requester, server) = rheon_transport_inproc::link();
    let serving = serving(
        server,
        (
            catalog(&Dense, &whole, &names),
            dense(&names, &[2]),
            names.clone(),
        ),
        Ok(()),
    );
    agree(&requester, b"same").unwrap();
    let described = described(&requester, &Dense, &partial, &names).unwrap();
    let got = catalog(&Dense, &Layered(&partial, described), &names);
    assert!(same(&got, &want));
    tell(&requester, &placement(2, 64)).unwrap();
    assert_eq!(serving.join().unwrap().unwrap(), Some(placement(2, 64)));
}

/// Every tensor that `Kind`'s experts may name, of zeros, without holding one per name.
struct Everything(Vec<u8>);

impl TensorSource for Everything {
    fn tensor(&self, name: &str) -> Option<TensorView<'_>> {
        let rows = if name.ends_with("down.weight") {
            32
        } else {
            16
        };
        let desc = TensorDesc::new(DType::BF16, [rows, 32]);
        TensorView::new(desc.clone(), &self.0[..desc.byte_len()]).ok()
    }
}

#[test]
fn a_layer_of_every_expert_id_is_described_to_its_last() {
    // 65,536 experts, all held here: nothing to ask, and the last id is still one.
    let names = vec![LayerNames {
        layer: 0,
        experts: (0..=u16::MAX)
            .map(|e| ["gate", "up", "down"].map(|m| format!("{e}.{m}")).into())
            .collect(),
        optional: false,
    }];
    let (requester, _server) = rheon_transport_inproc::link();
    let all = Everything(vec![0; 32 * 32 * 2]);
    assert!(
        described(&requester, &Dense, &all, &names)
            .unwrap()
            .is_empty()
    );
}

#[test]
fn hosts_that_disagree_or_lack_what_is_needed_both_fail() {
    let names = names(2, 4, false);
    let whole = dense(&names, &[]);
    let start = |ready| {
        let (requester, server) = rheon_transport_inproc::link();
        let serving = serving(
            server,
            (
                catalog(&Dense, &whole, &names),
                dense(&names, &[]),
                names.clone(),
            ),
            ready,
        );
        (requester, serving)
    };
    // Other settings: the rank that routes fails with the serving rank's reason.
    let (requester, serving) = start(Ok(()));
    let error = agree(&requester, b"other").unwrap_err();
    assert!(error.to_string().contains("settings differ"), "{error}");
    assert!(serving.join().unwrap().is_err());
    // An expert that neither has: one more than the serving rank's catalog.
    let (requester, serving) = start(Ok(()));
    agree(&requester, b"same").unwrap();
    let mut more = names.clone();
    more[1].experts.push(
        ["gate", "up", "down"]
            .map(|m| format!("l1.experts.4.{m}"))
            .into(),
    );
    assert!(described(&requester, &Dense, &whole, &more).is_err());
    assert!(serving.join().unwrap().is_err());
    // The last expert of the last layer, which the serving rank has.
    let (requester, serving) = start(Ok(()));
    agree(&requester, b"same").unwrap();
    let partial = whole.without(|name| name.contains("l1.experts.3."));
    let got = described(&requester, &Dense, &partial, &names).unwrap();
    assert_eq!(got.len(), 3);
    requester.stop().unwrap();
    assert_eq!(serving.join().unwrap().unwrap(), None);
    // A layer that neither has: fine if optional, else a failure; the serving rank returns once the rank that routes stops.
    let (requester, serving) = start(Ok(()));
    agree(&requester, b"same").unwrap();
    let mut extra = names.clone();
    extra.push(LayerNames {
        layer: 7,
        experts: vec![
            ["gate", "up", "down"]
                .map(|m| format!("l7.experts.0.{m}"))
                .into(),
        ],
        optional: true,
    });
    assert_eq!(
        described(&requester, &Dense, &whole, &extra).unwrap().len(),
        0
    );
    extra[2].optional = false;
    let error = described(&requester, &Dense, &whole, &extra).unwrap_err();
    assert!(error.to_string().contains("neither host"), "{error}");
    requester.stop().unwrap();
    assert_eq!(serving.join().unwrap().unwrap(), None);
    // A placement that the serving rank can't serve.
    let (requester, serving) = start(Err(Error::InvalidConfig("not on its disks".into())));
    agree(&requester, b"same").unwrap();
    let error = tell(&requester, &placement(2, 4)).unwrap_err();
    assert!(error.to_string().contains("not on its disks"), "{error}");
    assert!(serving.join().unwrap().is_err());
    // A placement before agreeing is out of order.
    let (requester, serving) = start(Ok(()));
    assert!(tell(&requester, &placement(2, 4)).is_err());
    assert!(serving.join().unwrap().is_err());
}

#[test]
fn stacked_experts_keep_their_own_quantization_when_described() {
    // Experts stacked as MLX stacks them, 4 bits in groups of 32, but the down matrices of 8.
    let names: Vec<LayerNames> = (0..2)
        .map(|layer| LayerNames {
            layer,
            experts: (0..4)
                .map(|e| {
                    ["gate", "up", "down"]
                        .map(|m| format!("l{layer}.mlp.experts.{e}.{m}_proj"))
                        .into()
                })
                .collect(),
            optional: false,
        })
        .collect();
    let (four, eight) = (
        AffineParams::new(4, 32).unwrap(),
        AffineParams::new(8, 32).unwrap(),
    );
    let mut stacked = Source::default();
    let mut overrides = BTreeMap::new();
    for layer in 0..2 {
        for (matrix, [rows, cols]) in ["gate_proj", "up_proj", "down_proj"]
            .into_iter()
            .zip(Kind::shapes(&()))
        {
            let name = format!("l{layer}.mlp.switch_mlp.{matrix}");
            let bits = if matrix == "down_proj" { 8 } else { 4 };
            stacked.put(
                format!("{name}.weight"),
                TensorDesc::new(DType::U32, [4, rows, cols * bits / 32]),
            );
            for part in ["scales", "biases"] {
                stacked.put(
                    format!("{name}.{part}"),
                    TensorDesc::new(DType::BF16, [4, rows, cols / 32]),
                );
            }
            if matrix == "down_proj" {
                overrides.insert(name, Some(eight));
            }
        }
    }
    let format = Affine {
        default: Some(four),
        overrides,
    };
    let stacks = || Stacks::new("experts", "switch_mlp");
    let whole = Stacked {
        source: stacked,
        stacks: stacks(),
    };
    let want = catalog(&format, &whole, &names);
    let (requester, server) = rheon_transport_inproc::link();
    let serving = thread::spawn(move || {
        let catalog = catalog(&format, &whole, &names);
        let mut answers = FromCatalog {
            catalog: &catalog,
            names: &names,
            tensors: &whole,
            agree: |_: &[u8]| Ok(()),
            ready: |_: &Placement| Ok(()),
        };
        hear(&server, &mut answers)
    });
    // The rank that routes has none of them.
    let (format, names) = (
        Affine {
            default: Some(four),
            overrides: [0, 1]
                .map(|l| (format!("l{l}.mlp.switch_mlp.down_proj"), Some(eight)))
                .into(),
        },
        (0..2)
            .map(|layer| LayerNames {
                layer,
                experts: (0..4)
                    .map(|e| {
                        ["gate", "up", "down"]
                            .map(|m| format!("l{layer}.mlp.experts.{e}.{m}_proj"))
                            .into()
                    })
                    .collect(),
                optional: false,
            })
            .collect::<Vec<_>>(),
    );
    let empty = Stacked {
        source: Source::default(),
        stacks: stacks(),
    };
    agree(&requester, b"").unwrap();
    let described = described(&requester, &format, &empty, &names).unwrap();
    let got = catalog(&format, &Layered(&empty, described), &names);
    assert!(same(&got, &want));
    requester.stop().unwrap();
    assert_eq!(serving.join().unwrap().unwrap(), None);
}

/// A checkpoint that stacks its experts, migrated to a copy of each expert's own tensors, some paletted: each matrix takes the override
/// of its own name, an explicit dense one included, else that of its stack, else the default; locally, and as the serving rank
/// describes them to a rank that has none. The draft's layer resolves alike.
#[test]
fn migrated_experts_take_their_own_overrides_then_their_stacks() {
    let (four, eight) = (
        AffineParams::new(4, 32).unwrap(),
        AffineParams::new(8, 32).unwrap(),
    );
    let feeds = ["l0.mlp", "l1.mlp", "draft.mlp"];
    let names: Vec<LayerNames> = (0..3_u16)
        .map(|layer| LayerNames {
            layer,
            experts: (0..4)
                .map(|e| {
                    ["gate", "up", "down"]
                        .map(|m| format!("{}.experts.{e}.{m}_proj", feeds[usize::from(layer)]))
                        .into()
                })
                .collect(),
            optional: false,
        })
        .collect();
    // Every down matrix 8 bits by its stack; one expert's gate dense by its own name, another's down 4 bits by its own.
    let mut overrides: BTreeMap<String, Option<AffineParams>> = feeds
        .map(|feed| (format!("{feed}.switch_mlp.down_proj"), Some(eight)))
        .into();
    let dense = "l0.mlp.experts.1.gate_proj";
    let own = "l1.mlp.experts.2.down_proj";
    overrides.insert(dense.into(), None);
    overrides.insert(own.into(), Some(four));
    let format = Affine {
        default: Some(four),
        overrides,
    };
    let params = |name: &str| match name {
        _ if name == dense => None,
        _ if name == own => Some(four),
        _ if name.ends_with("down_proj") => Some(eight),
        _ => Some(four),
    };
    let copy = migrated(&names, params);
    let whole = Stacked {
        source: copy,
        stacks: whole_stacks(),
    };
    let want = catalog(&format, &whole, &names);
    for layer in &names {
        for (expert, matrices) in (0..).zip(&layer.experts) {
            let key = ExpertKey {
                layer: layer.layer,
                expert,
            };
            let layout = want.layout(key).unwrap();
            for (name, matrix) in matrices.iter().zip(layout.matrices()) {
                let paletted = expert % 2 == 1;
                match (params(name), matrix.layout) {
                    (None, AffineLayout::Dense(_)) => {}
                    (Some(p), AffineLayout::Quantized { params, .. }) if !paletted => {
                        assert_eq!(params, p, "{name}");
                    }
                    (Some(p), AffineLayout::Paletted { params, .. }) if paletted => {
                        assert_eq!(params, p, "{name}");
                    }
                    (_, layout) => panic!("{name}: {layout:?}"),
                }
            }
        }
    }
    let got = described_by_a_peer(&format, whole, &names);
    assert!(same(&got, &want));
}

/// The catalog of `names` that a rank with none of their tensors builds from what a serving rank with `whole` describes, both reading
/// `format`.
fn described_by_a_peer(
    format: &Affine,
    whole: Stacked<Source>,
    names: &[LayerNames],
) -> ExpertCatalog<Experts<Affine>> {
    let (requester, server) = rheon_transport_inproc::link();
    let (theirs, held) = (format.clone(), names.to_vec());
    let serving = thread::spawn(move || {
        let catalog = catalog(&theirs, &whole, &held);
        let mut answers = FromCatalog {
            catalog: &catalog,
            names: &held,
            tensors: &whole,
            agree: |_: &[u8]| Ok(()),
            ready: |_: &Placement| Ok(()),
        };
        hear(&server, &mut answers)
    });
    let empty = Stacked {
        source: Source::default(),
        stacks: whole_stacks(),
    };
    agree(&requester, b"").unwrap();
    let described = described(&requester, format, &empty, names).unwrap();
    let got = catalog(format, &Layered(&empty, described), names);
    requester.stop().unwrap();
    assert_eq!(serving.join().unwrap().unwrap(), None);
    got
}

/// Experts stacked as MLX stacks them.
fn whole_stacks() -> Stacks {
    Stacks::new("experts", "switch_mlp")
}

/// A copy of each expert of `names`' own tensors with the parameters `params` gives, or dense where it gives none: odd experts paletted,
/// of one bit.
fn migrated(names: &[LayerNames], params: impl Fn(&str) -> Option<AffineParams>) -> Source {
    let mut copy = Source::default();
    for matrices in names.iter().flat_map(|layer| &layer.experts) {
        for (name, [rows, cols]) in matrices.iter().zip(Kind::shapes(&())) {
            let Some(p) = params(name) else {
                copy.put(
                    format!("{name}.weight"),
                    TensorDesc::new(DType::BF16, [rows, cols]),
                );
                continue;
            };
            let words = TensorDesc::new(DType::U32, [rows, cols * usize::from(p.bits()) / 32]);
            let groups = TensorDesc::new(DType::BF16, [rows, cols / p.group_size()]);
            copy.put(format!("{name}.weight"), words.clone());
            if name.contains(".experts.1.") || name.contains(".experts.3.") {
                let palette = Palette::palette_desc(DType::BF16, 1);
                let indices =
                    Palette::indices_desc(groups.numel(), 1, words.byte_len(), palette.byte_len());
                copy.put(format!("{name}.palette"), palette);
                copy.put(format!("{name}.indices"), indices.unwrap());
            } else {
                copy.put(format!("{name}.scales"), groups.clone());
                copy.put(format!("{name}.biases"), groups);
            }
        }
    }
    copy
}
