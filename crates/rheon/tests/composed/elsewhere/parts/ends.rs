//! The embedding, the head and the join of a layer that guesses on another device: together or apart, tied or not, a model says what it
//! says on one device; and a model with a part of each kind elsewhere at once.

use rheon::{
    CacheRows,
    decoder::{
        Apart, ConcatJoin, Copied, DraftJoin, Embeds, ExactModel, Fed, JoinKind, Scores,
        StreamJoinParams, StreamJoinTerms, StreamJoinWeights, TableParams, Whole,
        spec::{
            ConcatJoinSpec, Described, DescribesEnds, JoinChoice, LoadEmbeds, LoadJoin,
            LoadJoinShortcut, LoadScores, LoadShortcut, NamedJoin, NamedShortcut, WhichEnds,
        },
    },
    layers::residual::ResidualKind,
};

use super::*;

/// Ends on the cores.
type EndsThere = Elsewhere<Cpu, Table>;

/// [`spec`]'s model, of the ends that `ends` describes.
fn ended<E: Describe>(ends: Desc<E>) -> Spec<Composed<Attention, Gated, Plain, E>> {
    bare_with(ends, &[]).layers(LAYERS, |layer| {
        layer
            .token_mixer(attention(true), "self_attn")
            .after("input_layernorm");
        layer.feed(gated(), "mlp").after("post_attention_layernorm");
    })
}

/// A model of `ends`, of layers that `layer` declares, told whether they are of the trunk, and of one that guesses, joined by `join`.
fn guessing_with<C: Choices<Shortcut = Plain>>(
    ends: Desc<C::Ends>,
    join: Desc<C::Join>,
    layer: impl Fn(&mut Layer<'_, C>, bool),
) -> Spec<C> {
    bare_with(ends, &[])
        .layers(LAYERS, |own| layer(own, true))
        .draft(join, Name::root("mtp"), |draft| {
            draft.layer("layers.0", |own| layer(own, false));
            draft.last("norm");
        })
}

/// [`guessing`]'s model, joined by `join`, its ends `ends`.
fn joined<E: Describe, J: JoinChoice>(
    ends: Desc<E>,
    join: Desc<J>,
) -> Spec<Composed<Attention, Gated, Plain, E, NoTokens, J>> {
    guessing_with(ends, join, |layer, _| {
        layer
            .token_mixer(attention(true), "self_attn")
            .after("input_layernorm");
        layer.feed(gated(), "mlp").after("post_attention_layernorm");
    })
}

/// Both ends there, or either, whether the rows to score are picked or all scored.
#[test]
fn ends_on_another_device_give_one_devices_bytes() {
    let [gpu, cores, arc] = of(&Host::local("desk"), ["gpu", "cores", "arc"]);
    let file = weights();
    let want = said!(on!(&gpu, ended::<Table>(table()), &file));

    // Both, as one piece, on the other device and on the model's own.
    for device in [&cores, &gpu] {
        let both = ended::<EndsThere>(table().on(device));
        assert_eq!(said!(on!(&gpu, both, &file)), want);
    }

    // Two halves: here, the first there, the second there, and each on a device of its own.
    let here = ended::<Apart<Table, Table>>(table().with_head(table()));
    assert_eq!(said!(on!(&gpu, here, &file)), want);
    let first = table().on(&cores).with_head(table());
    let first = ended::<Apart<EndsThere, Table>>(first);
    assert_eq!(said!(on!(&gpu, first, &file)), want);
    let second = table().with_head(table().on(&cores));
    let second = ended::<Apart<Table, EndsThere>>(second);
    assert_eq!(said!(on!(&gpu, second, &file)), want);
    let each = table().on(&cores).with_head(table().on(&arc));
    let each = ended::<Apart<EndsThere, EndsThere>>(each);
    assert_eq!(said!(on!(&gpu, each, &file)), want);

    // A head that scores the rows it is asked for alone.
    let picking = ended::<Table<Copied>>(table());
    let want = said!(on!(&gpu, picking, &file));
    let both = ended::<Elsewhere<Cpu, Table<Copied>>>(table().on(&cores));
    assert_eq!(said!(on!(&gpu, both, &file)), want);
    let second = table().with_head(table().on(&cores));
    let second = ended::<Apart<Table<Whole>, Elsewhere<Cpu, Table<Copied>>>>(second);
    assert_eq!(said!(on!(&gpu, second, &file)), want);
}

/// Tied ends are one matrix under either name, unless two are there that differ, wherever each half is.
#[test]
fn tied_ends_are_tied_wherever_they_are() {
    let [gpu, cores] = desk();
    let (embedding, head) = ("model.embed_tokens.weight", "lm_head.weight");
    let tied = || TableSpec {
        tied: true,
        ..table()
    };
    let differ = weights();
    let only = |kept: &str, gone: &str| {
        let mut file = weights();
        file.tensors.remove(gone).unwrap();
        assert!(file.tensors.contains_key(kept));
        file
    };
    let mut alike = weights();
    let one = alike.tensors[embedding].clone();
    alike.tensors.insert(head.into(), one);

    let mut all = Vec::new();
    for file in [only(embedding, head), only(head, embedding), alike, differ] {
        let want = said!(on!(&gpu, ended::<Table>(tied()), &file));
        let both = ended::<EndsThere>(tied().on(&cores));
        assert_eq!(said!(on!(&gpu, both, &file)), want);
        let first = tied().on(&cores).with_head(tied());
        let first = ended::<Apart<EndsThere, Table>>(first);
        assert_eq!(said!(on!(&gpu, first, &file)), want);
        let second = tied().with_head(tied().on(&cores));
        let second = ended::<Apart<Table, EndsThere>>(second);
        assert_eq!(said!(on!(&gpu, second, &file)), want);
        all.push(want);
    }

    // The embedding's name for both is what an equal head beside it is; two that differ aren't tied.
    assert_eq!(all[0], all[2]);
    assert_ne!(all[0], all[3]);
}

/// Each half reads its own table alone; two of different vocabularies are refused.
#[test]
fn a_half_loads_its_own_table_alone() {
    let on = LoadOn::from(Arc::new(Backend::new()));
    let without = |gone: &str| {
        let mut file = weights();
        file.tensors.remove(gone).unwrap();
        file
    };
    let (no_head, no_embedding) = (
        without("lm_head.weight"),
        without("model.embed_tokens.weight"),
    );

    let mut cx = reads(&on, &no_head);
    let model = Some("model");
    LoadEmbeds::<Backend, Dense, Table>::load(&table(), &mut cx, model).unwrap();
    LoadScores::<Backend, Dense, Table>::load(&table(), &mut cx, model).unwrap_err();
    let mut cx = reads(&on, &no_embedding);
    LoadScores::<Backend, Dense, Table>::load(&table(), &mut cx, model).unwrap();
    LoadEmbeds::<Backend, Dense, Table>::load(&table(), &mut cx, model).unwrap_err();

    let [gpu, cores] = desk();
    let wider = TableSpec {
        vocab: VOCAB + 1,
        ..table()
    };
    let ends = table().on(&cores).with_head(wider);
    let refused = on!(&gpu, ended::<Apart<EndsThere, Table>>(ends), &weights());
    let refused = refused.map(drop).unwrap_err();
    assert_matches!(
        cause(&refused),
        LayerLoadError::Vocab {
            embedding: VOCAB,
            head
        } if *head == VOCAB + 1
    );
}

/// A table that a half's description names and the half doesn't read is held against nothing; one that it reads is.
#[test]
fn a_table_that_neither_half_reads_is_left_alone() {
    let [gpu, cores] = desk();
    let unread = Name::root("unread");
    let plain = weights();
    let want = said!(on!(&gpu, ended::<Table>(table()), &plain));
    let file = with_words(&plain, "unread.weight");

    // The embedding's description names it as the head, and types it by scores that no head has; the head's as the embedding.
    let embedding = TableSpec {
        head: unread.clone(),
        logits: Some(DType::U32),
        ..table()
    };
    let head = TableSpec {
        embedding: unread.clone(),
        ..table()
    };
    let ends = embedding.on(&cores).with_head(head.clone());
    let ends = ended::<Apart<EndsThere, Table>>(ends);
    assert_eq!(said!(on!(&gpu, ends, &file)), want);

    let embedding = TableSpec {
        embedding: unread,
        ..table()
    };
    let ends = ended::<Apart<EndsThere, Table>>(embedding.on(&cores).with_head(head));
    let refused = on!(&gpu, ends, &file).map(drop).unwrap_err();
    assert_matches!(cause(&refused), FormatError::Matrix { name, .. } if name == "unread");
}

/// Where a rank holds no embedding, the head says the rows' type, not a table that no half reads.
#[test]
fn a_table_that_neither_half_reads_types_no_rows() {
    let [_, cores] = desk();
    let mut file = weights();
    file.tensors.remove("model.embed_tokens.weight").unwrap();
    let desc = TensorDesc::new(DType::F16, [VOCAB, HIDDEN]);
    let bytes = vec![0; desc.byte_len()];
    file.insert("unread.weight".into(), desc, bytes).unwrap();

    let unread = Name::root("unread");
    let embedding = TableSpec {
        head: unread.clone(),
        ..table()
    };
    let head = TableSpec {
        embedding: unread,
        ..table()
    };
    let ends = embedding.on(&cores).with_head(head);
    let resolved = ended::<Apart<EndsThere, Table>>(ends).resolve().unwrap();
    assert_eq!(resolved.row_type(&Dense, &file).unwrap(), DType::F32);
}

/// A token that has no row fails the step as it does on one device, and the next goes on.
#[test]
fn a_token_without_a_row_fails_there_as_here() {
    let [gpu, cores] = desk();
    let file = weights();
    let (_, want) = said!(on!(&gpu, ended::<Table>(table()), &file));
    let beyond = [1, u32::try_from(VOCAB).unwrap(), 3];

    let mut here = on!(&gpu, ended::<Table>(table()), &file).unwrap();
    let why = here.engine().read(&beyond).map(drop).unwrap_err();
    here.finish(Ok(())).unwrap();

    let ends = table().on(&cores).with_head(table());
    let mut there = on!(&gpu, ended::<Apart<EndsThere, Table>>(ends), &file).unwrap();
    let failed = there.engine().read(&beyond).map(drop).unwrap_err();
    assert_eq!(failed.primary().to_string(), why.primary().to_string());
    assert_eq!(picks(there.engine(), &PROMPT, NEW), want);
    there.finish(Ok(())).unwrap();
}

/// The name of a join's tensor and its shape.
type JoinTensor = (&'static str, &'static [usize]);

/// [`ConcatJoin`]'s.
const CONCAT: [JoinTensor; 3] = [
    ("enorm", &[HIDDEN]),
    ("hnorm", &[HIDDEN]),
    ("eh_proj", &[HIDDEN, 2 * HIDDEN]),
];

/// A join there, whose layer that guesses has the trunk's residual or one of its own here; also with its embedding on a third device.
#[test]
fn a_join_on_another_device_gives_one_devices_bytes() {
    let [gpu, cores, arc] = of(&Host::local("desk"), ["gpu", "cores", "arc"]);
    let mut file = guessing_weights();
    for (part, shape) in CONCAT {
        add(&mut file, &format!("mtp.{part}"), shape);
    }

    let stream = || StreamJoinSpec::new(1, 1e-5);
    let want = said!(
        on!(&gpu, joined::<Table, StreamJoin>(table(), stream()), &file),
        true
    );
    for device in [&cores, &gpu] {
        let there = joined::<Table, Elsewhere<Cpu, StreamJoin>>(table(), stream().on(device));
        assert_eq!(said!(on!(&gpu, there, &file), true), want);
    }

    // Its own residual's settings aren't the trunk's, which shows in what it says.
    let as_trunk = joined::<Table, ConcatJoin>(table(), ConcatJoinSpec::new(1e-5));
    let as_trunk = said!(on!(&gpu, as_trunk, &file), true);
    let concat = || ConcatJoinSpec {
        residual: PlainSpec {
            eps: 0.5,
            rounding: NormRounding::Twice,
        },
        ..ConcatJoinSpec::new(1e-5)
    };
    let want = said!(
        on!(&gpu, joined::<Table, ConcatJoin>(table(), concat()), &file),
        true
    );
    assert_ne!(want.0, as_trunk.0);
    let there = joined::<Table, Elsewhere<Cpu, ConcatJoin>>(table(), concat().on(&cores));
    assert_eq!(said!(on!(&gpu, there, &file), true), want);
    let ends = table().on(&arc).with_head(table());
    let there =
        joined::<Apart<EndsThere, Table>, Elsewhere<Cpu, ConcatJoin>>(ends, concat().on(&cores));
    assert_eq!(said!(on!(&gpu, there, &file), true), want);
}

/// A mixer, a feed, n-grams, both ends and a join, each on one of two devices beside the model's.
type Everything = Composed<
    Elsewhere<Cpu, Attention>,
    FeedThere,
    Plain,
    Apart<EndsThere, EndsThere>,
    TokensThere,
    Elsewhere<Cpu, StreamJoin>,
>;

#[test]
fn a_part_of_every_kind_runs_on_two_other_devices_at_once() {
    type Here = Composed<Attention, Gated, Plain, Table, NGrams, StreamJoin>;
    let [gpu, cores, arc] = of(&Host::local("desk"), ["gpu", "cores", "arc"]);
    let mut folder = InFolder::new("elsewhere-every");
    add_guessing(&mut folder.file);
    save(&folder.made.0, &folder.file);
    folder.checkpoint = Arc::new(Checkpoint::read(&folder.made.0).unwrap());

    let stream = || StreamJoinSpec::new(1, 1e-5);
    let here = guessing_with::<Here>(table(), stream(), |layer, trunk| {
        if trunk {
            layer.tokens(ngrams(), "ple");
        }
        layer
            .token_mixer(attention(true), "self_attn")
            .after("input_layernorm");
        layer.feed(gated(), "mlp").after("post_attention_layernorm");
    });
    let want = said!(on!(&gpu, here, &folder.file), true);

    let ends = || table().on(&cores).with_head(table().on(&arc));
    let there = || {
        guessing_with::<Everything>(ends(), stream().on(&arc), |layer, trunk| {
            if trunk {
                layer.tokens(ngrams().on(&arc), "ple");
            }
            layer
                .token_mixer(attention(true).on(&cores), "self_attn")
                .after("input_layernorm");
            layer
                .feed(gated().on(&arc), "mlp")
                .after("post_attention_layernorm");
        })
    };
    assert_eq!(said!(on!(&gpu, there(), &folder.file), true), want);
    assert_eq!(said!(gathering!(&gpu, there(), folder), true), want);
}

/// Each piece claims exactness on the device that runs it, and how rows are picked on the model's.
const _: () = {
    const fn exact<M: ExactModel<Backend>>() {}

    exact::<Described<Everything, Dense>>();
    exact::<Described<Composed<Attention, Gated, Plain, Elsewhere<Cpu, Table<Copied>>>, Dense>>();
};

/// Ranks compare ends and joins as what they are: neither where they run, nor whether alike halves are one piece.
#[test]
fn ranks_agree_wherever_ends_and_joins_run() {
    let [_, cores] = desk();
    let stream = || StreamJoinSpec::new(1, 1e-5);
    let plain = joined::<Table, StreamJoin>(table(), stream());
    let plain = Composed::compared(&plain.resolve().unwrap());

    let ends = table().on(&cores).with_head(table());
    let there =
        joined::<Apart<EndsThere, Table>, Elsewhere<Cpu, StreamJoin>>(ends, stream().on(&cores));
    spec::agree(&plain, &Composed::compared(&there.resolve().unwrap())).unwrap();

    // Halves that differ aren't one table.
    let wide = TableSpec {
        logits: Some(DType::F32),
        ..table()
    };
    let ends = table().on(&cores).with_head(wide);
    let other = joined::<Apart<EndsThere, Table>, StreamJoin>(ends, stream());
    spec::agree(&plain, &Composed::compared(&other.resolve().unwrap())).unwrap_err();
}

impl DescribesEnds for FaultyPartSpec<TableSpec> {
    fn vocab(&self) -> usize {
        self.piece.vocab()
    }

    fn check(&self, which: WhichEnds, dtype: DType) -> Result<()> {
        self.piece.check(which, dtype)
    }

    fn names_of(&self, which: WhichEnds, under: Option<&str>) -> Vec<String> {
        self.piece.names_of(which, under)
    }

    fn stored_rows<Q: rheon::QuantFormat>(
        &self,
        which: WhichEnds,
        format: &Q,
        source: &impl TensorSource,
        prefix: Option<&str>,
        hidden: usize,
    ) -> Result<Option<DType>> {
        self.piece
            .stored_rows(which, format, source, prefix, hidden)
    }
}

/// A half of a table's settings and weights, and what goes wrong with it.
type Half = ((TableParams, Due), Arc<rheon::cpu::Matrix>);

/// An embedding goes wrong when its ids are due to.
impl Embeds<Backend, Dense> for FaultyPart<Table> {
    type Params = (TableParams, Due);
    type Weights = Arc<rheon::cpu::Matrix>;

    fn embed(
        backend: &Backend,
        batch: &mut Batch,
        (params, due): &Self::Params,
        weights: &Self::Weights,
        tokens: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        <Table as Embeds<Backend, Dense>>::embed(backend, batch, params, weights, tokens, out)?;
        due.go_wrong(*backend, batch)
    }
}

impl LoadEmbeds<Backend, Dense, FaultyPart<Table>> for FaultyPartSpec<TableSpec> {
    fn load<T: TensorSource>(
        &self,
        cx: &mut LoadCx<'_, Backend, Dense, T>,
        prefix: Option<&str>,
    ) -> Result<Half> {
        let (params, weights) = LoadEmbeds::<Backend, Dense, Table>::load(&self.piece, cx, prefix)?;
        Ok(((params, self.ids.clone()), weights))
    }
}

impl Scores<Backend, Dense> for FaultyPart<Table> {
    type Params = (TableParams, Due);
    type Weights = Arc<rheon::cpu::Matrix>;
    type Terms<R: Send + Sync> = ();
    type Picking = Whole;

    fn borrow<R: Send + Sync>((): &()) {}

    fn check_terms<T: Term<Backend>>(
        _: &Backend,
        _: &Self::Params,
        _: &Self::Weights,
        (): &(),
    ) -> Result<()> {
        Ok(())
    }

    fn scores((params, _): &Self::Params, rows: usize) -> TensorDesc {
        <Table as Scores<Backend, Dense>>::scores(params, rows)
    }

    fn scratch<T: Term<Backend>>(_: &Self::Params, (): &(), _: [usize; 2]) -> Result<usize> {
        Ok(0)
    }

    fn score<T: Term<Backend>>(
        backend: &Backend,
        batch: &mut Batch,
        (params, due): &Self::Params,
        (weights, ()): (&Self::Weights, &()),
        x: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        let head = (weights, &None);
        <Table as Scores<Backend, Dense>>::score::<NoTerm>(backend, batch, params, head, x, out)?;
        due.go_wrong(*backend, batch)
    }
}

impl LoadScores<Backend, Dense, FaultyPart<Table>> for FaultyPartSpec<TableSpec> {
    fn load<T: TensorSource>(
        &self,
        cx: &mut LoadCx<'_, Backend, Dense, T>,
        prefix: Option<&str>,
    ) -> Result<Half> {
        let (params, weights) = LoadScores::<Backend, Dense, Table>::load(&self.piece, cx, prefix)?;
        Ok(((params, self.run.clone()), weights))
    }
}

impl JoinKind for FaultyPart<StreamJoin> {
    type Shortcut<Trunk: ResidualKind> = Trunk;
    const FED: Fed = StreamJoin::FED;
}

impl JoinChoice for FaultyPart<StreamJoin> {
    fn arithmetic(desc: &Self::Description) -> RecordArithmetic {
        StreamJoin::arithmetic(&desc.piece)
    }
}

impl NamedJoin for FaultyPartSpec<StreamJoinSpec> {
    fn entry_names<S: NamedShortcut>(&self, trunk: &S, under: Option<&str>) -> Vec<String> {
        self.piece.entry_names(trunk, under)
    }

    fn last_names<S: NamedShortcut>(&self, trunk: &S, under: Option<&str>) -> Vec<String> {
        self.piece.last_names(trunk, under)
    }
}

type JoinWeights = StreamJoinWeights<rheon::cpu::Matrix, Backend>;

impl DraftJoin<Backend, Dense> for FaultyPart<StreamJoin> {
    type Params = (StreamJoinParams, Due);
    type Weights = JoinWeights;
    type Terms<R: Send + Sync> = ();

    fn borrow<R: Send + Sync>((): &()) {}

    fn check_terms<T: Term<Backend>>(
        _: &Backend,
        _: &Self::Params,
        _: &JoinWeights,
        (): &(),
    ) -> Result<()> {
        Ok(())
    }

    fn check(
        backend: &Backend,
        (params, _): &Self::Params,
        weights: &JoinWeights,
        trunk: &impl Streams,
        own: &impl Streams,
    ) -> Result<()> {
        <StreamJoin as DraftJoin<Backend, Dense>>::check(backend, params, weights, trunk, own)
    }

    /// Of a step's rows, which are the model's device's.
    fn copy_rows(
        _: &Backend,
        _: &mut Batch,
        _: usize,
        _: &[CacheRows<'_, Backend>],
        _: &mut Buffer,
    ) -> Result<()> {
        unreachable!("rows are copied where the model runs");
    }

    fn encode<T: Term<Backend>>(
        backend: &Backend,
        batch: &mut Batch,
        (params, due): &Self::Params,
        (weights, ()): (&JoinWeights, &()),
        arithmetic: &RecordArithmetic,
        rows: &Buffer,
        embedded: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        let join = (weights, &StreamJoinTerms::default());
        <StreamJoin as DraftJoin<Backend, Dense>>::encode::<NoTerm>(
            backend, batch, params, join, arithmetic, rows, embedded, out,
        )?;
        due.go_wrong(*backend, batch)
    }
}

impl LoadJoin<Backend, Dense, FaultyPart<StreamJoin>> for FaultyPartSpec<StreamJoinSpec> {
    fn load<T: TensorSource>(
        &self,
        cx: &mut LoadCx<'_, Backend, Dense, T>,
        name: &str,
    ) -> Result<((StreamJoinParams, Due), JoinWeights)> {
        let (params, weights) =
            LoadJoin::<Backend, Dense, StreamJoin>::load(&self.piece, cx, name)?;
        Ok(((params, self.run.clone()), weights))
    }
}

/// The trunk's.
impl<K: ResidualKind> LoadJoinShortcut<Backend, Dense, FaultyPart<StreamJoin>, K>
    for FaultyPartSpec<StreamJoinSpec>
{
    fn params<S: LoadShortcut<Backend, Dense, K>>(
        &self,
        trunk: &S,
        dtype: DType,
        hidden: usize,
    ) -> K::Params {
        trunk.params(dtype, hidden)
    }

    fn entry<S: LoadShortcut<Backend, Dense, K>, T: TensorSource>(
        &self,
        trunk: &S,
        cx: &mut LoadCx<'_, Backend, Dense, T>,
        name: &str,
    ) -> Result<K::Weights<Backend>> {
        trunk.entry(cx, name)
    }

    fn last<S: LoadShortcut<Backend, Dense, K>, T: TensorSource>(
        &self,
        trunk: &S,
        cx: &mut LoadCx<'_, Backend, Dense, T>,
        name: &str,
    ) -> Result<K::Last<Backend>> {
        trunk.last(cx, name)
    }
}

/// A step whose embedding, head or join goes wrong there publishes nothing.
#[test]
fn a_step_whose_ends_or_join_fail_elsewhere_publishes_nothing() {
    type Faulted = Elsewhere<Cpu, FaultyPart<Table>>;
    let [gpu, cores] = desk();
    let file = guessing_weights();
    let (run, ids) = (Due::default(), Due::default());

    let (_, want) = said!(on!(&gpu, ended::<Table>(table()), &file));
    let ends = || {
        let half = || faulty(table(), LAYERS - 1, [&run, &ids]).on(&cores);
        ended::<Apart<Faulted, Faulted>>(half().with_head(half()))
    };
    publishes_nothing!(on!(&gpu, ends(), &file).unwrap(), ids, want);
    publishes_nothing!(on!(&gpu, ends(), &file).unwrap(), run, want);

    let stream = || StreamJoinSpec::new(1, 1e-5);
    let plain = joined::<Table, StreamJoin>(table(), stream());
    let (_, want) = said!(on!(&gpu, plain, &file), true);
    let join = || {
        let join = faulty(stream(), LAYERS - 1, [&run, &ids]).on(&cores);
        joined::<Table, Elsewhere<Cpu, FaultyPart<StreamJoin>>>(table(), join)
    };
    publishes_nothing!(on!(&gpu, join(), &file).unwrap(), run, want);
}

#[cfg(all(feature = "backend-metal", target_os = "macos"))]
mod gpu {
    use std::sync::PoisonError;

    use rheon::{cluster::Metal, decoder::Picking, metal};

    use super::*;

    /// The bits of the rows that `E`, which `ends` describes, makes on `on` of the prompt, and of the scores that `S` gives made-up rows.
    fn both<B, E, S>(
        on: &LoadOn<'_, B>,
        ends: &(Desc<E>, Desc<S>),
        file: &TensorFile,
    ) -> [Vec<u32>; 2]
    where
        B: ReadBack,
        E: Embeds<B, Dense> + Describe,
        S: Scores<B, Dense> + Describe,
        Desc<E>: LoadEmbeds<B, Dense, E>,
        Desc<S>: LoadScores<B, Dense, S>,
    {
        let backend = &*on.backend;
        let (embeds, embedding) = ends.0.load(&mut reads(on, file), Some("model")).unwrap();
        let (scores, head) = ends.1.load(&mut reads(on, file), Some("model")).unwrap();

        let rows = PROMPT.len();
        let tokens = u32s(backend, &PROMPT).unwrap();
        let x = values::around(rows * HIDDEN, 23, 0.5);
        let x = device::upload(backend, DType::F32, &x);
        let mut made = device::f32s(backend, rows * HIDDEN);
        let mut out = device::f32s(backend, rows * VOCAB);
        device::run(backend, |batch| {
            E::embed(backend, batch, &embeds, &embedding, &tokens, &mut made)?;
            let head = (&head, &Default::default());
            S::score::<NoTerm>(backend, batch, &scores, head, &x, &mut out)
        })
        .unwrap();
        [made, out].map(|made| {
            let made = device::read(backend, DType::F32, &made);
            made.into_iter().map(f32::to_bits).collect()
        })
    }

    /// The bits of the streams that join `J`, which `join` describes, makes on `on` of made-up rows and embeddings.
    fn join<B, J>(on: &LoadOn<'_, B>, join: &Desc<J>, file: &TensorFile) -> Vec<u32>
    where
        B: ReadBack,
        J: DraftJoin<B, Dense> + JoinChoice,
        Desc<J>: LoadJoin<B, Dense, J>,
    {
        let backend = &*on.backend;
        let (params, weights) = join.load(&mut reads(on, file), "mtp").unwrap();
        let [rows, embedded] = [29, 31].map(|seed| {
            let rows = values::around(5 * HIDDEN, seed, 0.5);
            device::upload(backend, DType::F32, &rows)
        });
        let mut out = device::f32s(backend, 5 * HIDDEN);
        device::run(backend, |batch| {
            J::encode::<NoTerm>(
                backend,
                batch,
                &params,
                (&weights, &Default::default()),
                &J::arithmetic(join),
                &rows,
                &embedded,
                &mut out,
            )
        })
        .unwrap();
        let made = device::read(backend, DType::F32, &out);
        made.into_iter().map(f32::to_bits).collect()
    }

    /// Copies the rows it picks, on a GPU alone, and keeps in [`PICKED`] which they were.
    struct OnGpu;

    /// The rows of each pick of [`OnGpu`], which one test uses.
    static PICKED: Mutex<Vec<Vec<usize>>> = Mutex::new(Vec::new());

    impl Picking<metal::Backend> for OnGpu {
        fn picks(backend: &metal::Backend, width: usize) -> bool {
            backend.copies(width)
        }

        fn pick(
            backend: &metal::Backend,
            batch: &mut metal::Batch,
            x: &metal::Buffer,
            rows: (usize, &[usize]),
            out: &mut metal::Buffer,
        ) -> Result<()> {
            let mut picked = PICKED.lock().unwrap_or_else(PoisonError::into_inner);
            picked.push(rows.1.to_vec());
            drop(picked);
            Copied::pick(backend, batch, x, rows, out)
        }
    }

    /// Either way round, ends and joins give what their device alone does; rows are picked where the model runs, by what may run only
    /// there.
    #[test]
    fn a_gpu_and_its_hosts_cores_run_ends_and_joins_for_each_other() {
        type OnMetal<P> = Elsewhere<Metal, P>;
        let desk = Host::local("desk");
        let gpu = desk.device("gpu").driven_by(Metal).host_memory();
        let [cores] = of(&desk, ["cores"]);
        let file = guessing_weights();
        let mut devices = Devices::new();
        let settings = || <metal::Backend as Prepare>::settings(&mut Settings::default(), false);
        let on_gpu = devices
            .open(&gpu.reference(), &settings().unwrap())
            .unwrap();
        let on_cores = devices
            .open(&cores.reference(), &settings().unwrap())
            .unwrap();
        let on_gpu = LoadOn::from(on_gpu).beside(&devices);
        let on_cores = LoadOn::from(on_cores).beside(&devices);
        let stream = || StreamJoinSpec::new(1, 1e-5);

        let plain = (table(), table());
        let alone = both::<_, Table, Table>(&on_cores, &plain, &file);
        let there = (table().on(&cores), table().on(&cores));
        let there = both::<_, EndsThere, EndsThere>(&on_gpu, &there, &file);
        assert_eq!(there, alone);
        let alone = both::<_, Table, Table>(&on_gpu, &plain, &file);
        let there = (table().on(&gpu), table().on(&gpu));
        let there = both::<_, OnMetal<Table>, OnMetal<Table>>(&on_cores, &there, &file);
        assert_eq!(there, alone);

        let alone = join::<_, StreamJoin>(&on_cores, &stream(), &file);
        let there = stream().on(&cores);
        let there = join::<_, Elsewhere<Cpu, StreamJoin>>(&on_gpu, &there, &file);
        assert_eq!(there, alone);
        let alone = join::<_, StreamJoin>(&on_gpu, &stream(), &file);
        let there = join::<_, OnMetal<StreamJoin>>(&on_cores, &stream().on(&gpu), &file);
        assert_eq!(there, alone);
        drop((on_gpu, on_cores));
        devices.finish().unwrap();

        // A head on the cores, its rows picked on the GPU by either picker.
        let head = || table().with_head(table().on(&cores));
        let copied = ended::<Apart<Table, Elsewhere<Cpu, Table<Copied>>>>(head());
        let mut ready = on!(&gpu, copied, &file).unwrap();
        let want = picks(ready.engine(), &PROMPT, NEW);
        ready.finish(Ok(())).unwrap();
        let own = ended::<Apart<Table, Elsewhere<Cpu, Table<OnGpu>>>>(head());
        let mut ready = on!(&gpu, own, &file).unwrap();
        assert_eq!(picks(ready.engine(), &PROMPT, NEW), want);
        ready.finish(Ok(())).unwrap();

        // Of the prompt, its last row alone was scored.
        assert_eq!(PICKED.lock().unwrap()[0], [PROMPT.len() - 1]);
    }
}

/// The same with an NVIDIA GPU as either device. It compiles; nothing here runs on one.
#[cfg(feature = "backend-cuda")]
const _: () = {
    use rheon::{cluster::Cuda, cuda};

    const fn embeds<B: rheon::Backend, E: Embeds<B, Dense>>() {}
    const fn scores<B: rheon::Backend, S: Scores<B, Dense>>() {}

    embeds::<cuda::Backend, EndsThere>();
    scores::<cuda::Backend, EndsThere>();
    embeds::<Backend, Elsewhere<Cuda, Table>>();
    scores::<Backend, Elsewhere<Cuda, Table>>();
};
