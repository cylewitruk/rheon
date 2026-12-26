//! Feeds and token parts on another device of the host: whichever layers they are of, beside experts, and with tables that the host
//! gathers, a model says what it says on one device.

use std::marker::PhantomData;

use rheon::{
    RecordArithmetic,
    decoder::{
        Feed, NGramsParams, NGramsTerms, NGramsWeights, Scaled, TokenPart,
        spec::{LoadFeed, LoadTokens, OpenTables, ScaledSpec},
    },
    experts_ssd::DiskRows,
    layers::{
        base::Keep,
        ffn::{PickWeight, SwigluRounding, SwigluWeights},
        residual::Streams,
    },
    states::{Recurrent, RecurrentParams},
};

use super::*;

/// A feed on the cores, and n-grams.
type FeedThere = Elsewhere<Cpu, Gated>;
type TokensThere = Elsewhere<Cpu, NGrams>;

fn gated() -> GatedSpec {
    GatedSpec::new(INNER, SwigluArithmetic::DEFAULT)
}

/// [`parted`]'s model, over tensors that are in a folder too, so that the host may gather the rows of its tables.
struct InFolder {
    file: TensorFile,
    made: Made,
    checkpoint: Arc<Checkpoint<Vec<u8>>>,
}

impl InFolder {
    fn new(name: &str) -> Self {
        let (file, made) = (parted_weights(), Made::new(name));
        save(&made.0, &file);
        let checkpoint = Arc::new(Checkpoint::read(&made.0).unwrap());
        Self {
            file,
            made,
            checkpoint,
        }
    }
}

/// The model of `$spec` on `$device` over `$folder`, whose host gathers the rows of its tables.
macro_rules! gathering {
    ($device:expr, $spec:expr, $folder:expr) => {
        Engine::composed($spec)
            .with_tensors(Tensors::new(&$folder.made.0, &$folder.checkpoint).stored_as::<Dense>())
            .on($device)
            .build()
    };
}

mod ends;

#[test]
fn feeds_on_another_device_give_one_devices_bytes() {
    let [gpu, cores] = desk();
    let file = parted_weights();
    let want = said!(on!(
        &gpu,
        parted::<Gated, NGrams>(|_| gated(), |_| ngrams()),
        &file
    ));

    // In every layer, on the other device and on the model's own.
    for device in [&cores, &gpu] {
        let all = parted::<FeedThere, NGrams>(|_| gated().on(device), |_| ngrams());
        assert_eq!(said!(on!(&gpu, all, &file)), want);
    }

    // In the first or the last.
    for there in 0..LAYERS {
        let feed = |layer| {
            if layer == there {
                Or::Second(gated().on(&cores))
            } else {
                Or::First(gated())
            }
        };
        let some = parted::<Either<Gated, FeedThere>, NGrams>(feed, |_| ngrams());
        assert_eq!(said!(on!(&gpu, some, &file)), want);
    }
}

/// A feed that is scaled per row, there with its gate, or its gate here and the rest there.
#[test]
fn a_scaled_feed_runs_there_whole_or_in_part() {
    fn scaled<D>(feed: D) -> ScaledSpec<D> {
        ScaledSpec {
            feed,
            under: "expert".into(),
            gate: "scale".into(),
        }
    }
    let [gpu, cores] = desk();
    let mut file = parted_weights();
    for layer in 0..LAYERS {
        let name = |part: &str| format!("model.layers.{layer}.mlp.{part}");
        add(&mut file, &name("scale"), &[1, HIDDEN]);
        for part in ["gate_proj", "up_proj", "down_proj"] {
            let tensor = file.tensors.remove(&format!("{}.weight", name(part)));
            let under = name(&format!("expert.{part}.weight"));
            file.tensors.insert(under, tensor.unwrap());
        }
    }

    let plain = parted::<Scaled<Gated>, NGrams>(|_| scaled(gated()), |_| ngrams());
    let want = said!(on!(&gpu, plain, &file));
    let whole = |_| scaled(gated()).on(&cores);
    let whole = parted::<Elsewhere<Cpu, Scaled<Gated>>, NGrams>(whole, |_| ngrams());
    assert_eq!(said!(on!(&gpu, whole, &file)), want);
    let inner = |_| scaled(gated().on(&cores));
    let inner = parted::<Scaled<FeedThere>, NGrams>(inner, |_| ngrams());
    assert_eq!(said!(on!(&gpu, inner, &file)), want);
}

/// Routed experts, and the feed `F` beside them.
type BesideExperts<F> = Composed<
    Attention,
    F,
    Plain,
    Table,
    NoTokens,
    NoDraft,
    RoutedExperts<Swiglu, Parted<Softmax, Best, OfScores>>,
>;

/// [`routed`]'s model with the feed that `feed` describes beside its experts, which weigh their own picks if `weigh`.
fn beside_experts<F: FeedChoice>(
    weigh: bool,
    feed: impl Fn(usize) -> Desc<F>,
) -> Spec<BesideExperts<F>> {
    let weight = if weigh {
        PickWeight::Activation
    } else {
        PickWeight::Output
    };
    let arithmetic = SwigluArithmetic {
        rounding: SwigluRounding::Once,
        weight,
    };
    let experts = ExpertsSpec::new(GatedSpec::new(INNER, arithmetic));
    let mut layers = 0..;
    bare(&[]).routes(two_a_row()).layers(LAYERS, |layer| {
        layer
            .token_mixer(attention(true), "self_attn")
            .after("input_layernorm");
        layer
            .experts(experts.clone(), "mlp")
            .beside(feed(layers.next().unwrap()), "shared")
            .after("post_attention_layernorm");
    })
}

/// A feed beside routed experts, a term of their sum where they weigh their own picks, else added after them.
#[test]
fn a_feed_beside_experts_runs_there() {
    let [gpu, cores] = desk();
    let mut file = routed_weights();
    for layer in 0..LAYERS {
        for (part, shape) in [
            ("gate_proj", [INNER, HIDDEN]),
            ("up_proj", [INNER, HIDDEN]),
            ("down_proj", [HIDDEN, INNER]),
        ] {
            let name = format!("model.layers.{layer}.shared.{part}");
            add(&mut file, &name, &shape);
        }
    }

    for weigh in [true, false] {
        let plain = beside_experts::<Gated>(weigh, |_| gated());
        let want = said!(on!(&gpu, plain, file.clone(), room()));

        let all = beside_experts::<FeedThere>(weigh, |_| gated().on(&cores));
        assert_eq!(said!(on!(&gpu, all, file.clone(), room())), want, "{weigh}");
        let some = beside_experts::<Either<Gated, FeedThere>>(weigh, |layer| match layer {
            0 => Or::Second(gated().on(&cores)),
            _ => Or::First(gated()),
        });
        assert_eq!(
            said!(on!(&gpu, some, file.clone(), room())),
            want,
            "{weigh}"
        );
    }
}

/// N-grams there, their state there too: of tables in the device's memory, and of rows that the host gathers by ids made there.
#[test]
fn ngrams_on_another_device_give_one_devices_bytes() {
    let [gpu, cores] = desk();
    let folder = InFolder::new("elsewhere-ngrams");
    let want = said!(on!(
        &gpu,
        parted::<Gated, NGrams>(|_| gated(), |_| ngrams()),
        &folder.file
    ));

    // In every layer, on the other device and on the model's own.
    for device in [&cores, &gpu] {
        let all = || parted::<Gated, TokensThere>(|_| gated(), |_| ngrams().on(device));
        assert_eq!(said!(on!(&gpu, all(), &folder.file)), want);
        assert_eq!(said!(gathering!(&gpu, all(), folder)), want);
    }

    // In the first or the last.
    for there in 0..LAYERS {
        let some = || {
            parted::<Gated, Either<NGrams, TokensThere>>(
                |_| gated(),
                |layer| {
                    if layer == there {
                        Or::Second(ngrams().on(&cores))
                    } else {
                        Or::First(ngrams())
                    }
                },
            )
        };
        assert_eq!(said!(on!(&gpu, some(), &folder.file)), want);
        assert_eq!(said!(gathering!(&gpu, some(), folder)), want);
    }

    // The host did gather them.
    let all = parted::<Gated, TokensThere>(|_| gated(), |_| ngrams().on(&cores));
    let mut ready = gathering!(&gpu, all, folder).unwrap();
    assert_eq!(picks(ready.engine(), &PROMPT, NEW), want.1);
    assert!(ready.table_reads().gathers > 0);
    ready.finish(Ok(())).unwrap();
}

/// A part of each kind elsewhere at once, on two devices beside the model's.
#[test]
fn parts_of_each_kind_run_on_two_other_devices() {
    type All = Composed<Elsewhere<Cpu, Attention>, FeedThere, Plain, Table, TokensThere>;
    let [gpu, cores, arc] = of(&Host::local("desk"), ["gpu", "cores", "arc"]);
    let folder = InFolder::new("elsewhere-each");
    let plain = parted::<Gated, NGrams>(|_| gated(), |_| ngrams());
    let want = said!(on!(&gpu, plain, &folder.file));

    let all = || {
        bare::<All>(&[]).layers(LAYERS, |layer| {
            layer.tokens(ngrams().on(&arc), "ple");
            layer
                .token_mixer(attention(true).on(&cores), "self_attn")
                .after("input_layernorm");
            layer
                .feed(gated().on(&arc), "mlp")
                .after("post_attention_layernorm");
        })
    };
    assert_eq!(said!(on!(&gpu, all(), &folder.file)), want);
    assert_eq!(said!(gathering!(&gpu, all(), folder)), want);
}

/// Ranks compare what a part is: neither where it runs, nor which of two kinds a layer has it as.
#[test]
fn ranks_agree_wherever_a_part_runs() {
    let [_, cores] = desk();
    let plain = parted::<Gated, NGrams>(|_| gated(), |_| ngrams());
    let plain = Composed::compared(&plain.resolve().unwrap());
    let there = parted::<FeedThere, TokensThere>(|_| gated().on(&cores), |_| ngrams().on(&cores));
    spec::agree(&plain, &Composed::compared(&there.resolve().unwrap())).unwrap();
    let some = parted::<Either<Gated, FeedThere>, Either<TokensThere, NGrams>>(
        |_| Or::Second(gated().on(&cores)),
        |_| Or::Second(ngrams()),
    );
    spec::agree(&plain, &Composed::compared(&some.resolve().unwrap())).unwrap();

    // Two that differ still do.
    let wider = |_| GatedSpec::new(INNER + 1, SwigluArithmetic::DEFAULT).on(&cores);
    let wider = parted::<FeedThere, NGrams>(wider, |_| ngrams());
    spec::agree(&plain, &Composed::compared(&wider.resolve().unwrap())).unwrap_err();
}

/// A gated feed, or n-grams, that go wrong when they are due.
struct FaultyPart<P>(PhantomData<fn() -> P>);

/// Its piece, and what goes wrong as it runs, and as it makes the ids of its tables' rows.
#[derive(Clone, Debug, PartialEq)]
struct FaultyPartSpec<S> {
    piece: S,
    run: Due,
    ids: Due,
}

impl<P: Describe> Describe for FaultyPart<P> {
    type Description = FaultyPartSpec<Desc<P>>;
}

impl<S: Named> Named for FaultyPartSpec<S> {
    fn names(&self, under: Option<&str>) -> Vec<String> {
        self.piece.names(under)
    }

    fn tables(&self, under: Option<&str>) -> Vec<String> {
        self.piece.tables(under)
    }
}

impl FeedChoice for FaultyPart<Gated> {
    fn arithmetic(desc: &Self::Description) -> RecordArithmetic {
        Gated::arithmetic(&desc.piece)
    }
}

/// What a gated feed is, on the CPU over `Dense`.
type GatedParams = <Gated as Feed<Backend, Dense>>::Params;
type GatedWeights = <Gated as Feed<Backend, Dense>>::Weights;

impl Feed<Backend, Dense> for FaultyPart<Gated> {
    type Params = (GatedParams, Due);
    type Weights = GatedWeights;
    type Terms<R: Send + Sync> = ();

    fn borrow<R: Send + Sync>((): &()) {}

    fn check_terms<T: Term<Backend>>(
        _: &Backend,
        _: &Self::Params,
        _: &GatedWeights,
        (): &(),
    ) -> Result<()> {
        Ok(())
    }

    fn encode<T: Term<Backend>>(
        backend: &Backend,
        batch: &mut Batch,
        (params, due): &Self::Params,
        weights: &GatedWeights,
        (): &(),
        arithmetic: &RecordArithmetic,
        x: &Buffer,
        (out, _): (&mut Buffer, Option<&mut Keep<Backend>>),
    ) -> Result<()> {
        let (terms, out) = (SwigluWeights::default(), (out, None));
        <Gated as Feed<Backend, Dense>>::encode::<NoTerm>(
            backend, batch, params, weights, &terms, arithmetic, x, out,
        )?;
        due.go_wrong(*backend, batch)
    }
}

impl LoadFeed<Backend, Dense, FaultyPart<Gated>> for FaultyPartSpec<GatedSpec> {
    fn load<T: TensorSource>(
        &self,
        cx: &mut LoadCx<'_, Backend, Dense, T>,
        name: &str,
    ) -> Result<((GatedParams, Due), GatedWeights)> {
        let (params, weights) = LoadFeed::<Backend, Dense, Gated>::load(&self.piece, cx, name)?;
        Ok(((params, self.run.clone()), weights))
    }
}

/// Its tables' rows are the host's or in memory, as the builder opens them.
type Rows = NGrams<DiskRows>;

impl TokensChoice for FaultyPart<Rows> {
    const TABLES: bool = true;
    type Part<H: rheon::TableRows> = Self;
}

impl TokenPart<Backend, Dense> for FaultyPart<Rows> {
    type Params = (NGramsParams, [Due; 2]);
    type State = Recurrent;
    type Beside<S: State<Backend>> = Either<S, Recurrent>;
    type Weights = NGramsWeights<rheon::cpu::Matrix, Backend, DiskRows>;
    type Terms<R: Send + Sync> = ();
    type Pending = <Rows as TokenPart<Backend, Dense>>::Pending;

    fn borrow<R: Send + Sync>((): &()) {}

    fn check_terms<T: Term<Backend>>(
        _: &Backend,
        _: &Self::Params,
        _: &Self::Weights,
        (): &(),
    ) -> Result<()> {
        Ok(())
    }

    fn check(
        (params, _): &Self::Params,
        weights: &Self::Weights,
        streams: &impl Streams,
        state: &RecurrentParams,
        effect: Effect,
    ) -> Result<()> {
        <Rows as TokenPart<Backend, Dense>>::check(params, weights, streams, state, effect)
    }

    fn encode<T: Term<Backend>>(
        backend: &Backend,
        batch: &mut Batch,
        (params, [due, _]): &Self::Params,
        (weights, ()): (&Self::Weights, &()),
        tokens: (&Buffer, Option<&Buffer>),
        streams: &Buffer,
        states: &mut [states::Held<'_, Backend, Recurrent>],
        out: &mut Buffer,
    ) -> Result<()> {
        let part = (weights, &NGramsTerms::default());
        <Rows as TokenPart<Backend, Dense>>::encode::<NoTerm>(
            backend, batch, params, part, tokens, streams, states, out,
        )?;
        due.go_wrong(*backend, batch)
    }

    fn ids(
        backend: &Backend,
        batch: &mut Batch,
        (params, [_, due]): &Self::Params,
        weights: &Self::Weights,
        tokens: &Buffer,
        states: &mut [states::Held<'_, Backend, Recurrent>],
    ) -> Result<Buffer> {
        let ids = <Rows as TokenPart<Backend, Dense>>::ids(
            backend, batch, params, weights, tokens, states,
        )?;
        due.go_wrong(*backend, batch)?;
        Ok(ids)
    }

    fn start(
        (params, _): &Self::Params,
        weights: &Self::Weights,
        ids: &[u8],
    ) -> Result<Self::Pending> {
        <Rows as TokenPart<Backend, Dense>>::start(params, weights, ids)
    }

    fn finish<U: rheon::Backend>(
        backend: &U,
        (params, _): &Self::Params,
        pending: Self::Pending,
    ) -> Result<U::Buffer> {
        <Rows as TokenPart<Backend, Dense>>::finish(backend, params, pending)
    }
}

impl LoadTokens<Backend, Dense, FaultyPart<Rows>, DiskRows> for FaultyPartSpec<NGramsSpec> {
    fn state<T: TensorSource>(
        &self,
        cx: &LoadCx<'_, Backend, Dense, T>,
    ) -> Result<RecurrentParams> {
        LoadTokens::<Backend, Dense, Rows, DiskRows>::state(&self.piece, cx)
    }

    fn load<T: TensorSource>(
        &self,
        cx: &mut LoadCx<'_, Backend, Dense, T>,
        name: &str,
        open: &impl OpenTables<Rows = DiskRows>,
    ) -> Result<(
        (NGramsParams, [Due; 2]),
        NGramsWeights<rheon::cpu::Matrix, Backend, DiskRows>,
    )> {
        let (params, weights) =
            LoadTokens::<Backend, Dense, Rows, DiskRows>::load(&self.piece, cx, name, open)?;
        let due = [&self.run, &self.ids].map(Due::clone);
        Ok(((params, due), weights))
    }
}

/// `piece` of layer `layer`, which goes wrong as it runs and as it makes ids when these are due, if that is the last.
fn faulty<S>(piece: S, layer: usize, [run, ids]: [&Due; 2]) -> FaultyPartSpec<S> {
    let last = |due: &Due| {
        if layer + 1 == LAYERS {
            due.clone()
        } else {
            Due::default()
        }
    };
    FaultyPartSpec {
        piece,
        run: last(run),
        ids: last(ids),
    }
}

/// A step whose feed, n-grams or n-grams' ids go wrong there, in the last layer, publishes nothing: also n-grams that go wrong once the
/// host has gathered their rows.
#[test]
fn a_step_whose_part_fails_elsewhere_publishes_nothing() {
    let [gpu, cores] = desk();
    let folder = InFolder::new("elsewhere-faulty");
    let plain = parted::<Gated, NGrams>(|_| gated(), |_| ngrams());
    let (_, want) = said!(on!(&gpu, plain, &folder.file));
    let (run, ids) = (Due::default(), Due::default());

    let feeds = || {
        let feed = |layer| faulty(gated(), layer, [&run, &ids]).on(&cores);
        parted::<Elsewhere<Cpu, FaultyPart<Gated>>, NGrams>(feed, |_| ngrams())
    };
    publishes_nothing!(on!(&gpu, feeds(), &folder.file).unwrap(), run, want);

    let tokens = || {
        let tokens = |layer| faulty(ngrams(), layer, [&run, &ids]).on(&cores);
        parted::<Gated, Elsewhere<Cpu, FaultyPart<Rows>>>(|_| gated(), tokens)
    };
    publishes_nothing!(on!(&gpu, tokens(), &folder.file).unwrap(), run, want);
    publishes_nothing!(gathering!(&gpu, tokens(), folder).unwrap(), ids, want);
    publishes_nothing!(gathering!(&gpu, tokens(), folder).unwrap(), run, want);
}

/// What reads `file` onto `on`'s backend.
fn reads<'a, B: rheon::Backend>(
    on: &'a LoadOn<'_, B>,
    file: &'a TensorFile,
) -> LoadCx<'a, B, Dense, TensorFile> {
    let loader = Loader {
        backend: &*on.backend,
        format: &Dense,
        source: file,
    };
    LoadCx::new(loader, DType::F32, HIDDEN).beside(on)
}

#[cfg(all(feature = "backend-metal", target_os = "macos"))]
mod gpu {
    use std::convert::Infallible;

    use rheon::{cluster::Metal, metal};

    use super::*;

    /// The bits of the rows that the first layer's feed `F`, which `spec` describes, makes on `on` of made-up rows.
    fn fed<B, F>(on: &LoadOn<'_, B>, spec: &Desc<F>, file: &TensorFile) -> Vec<u32>
    where
        B: ReadBack,
        F: Feed<B, Dense> + FeedChoice,
        Desc<F>: LoadFeed<B, Dense, F>,
    {
        let backend = &*on.backend;
        let (params, weights) = spec
            .load(&mut reads(on, file), "model.layers.0.mlp")
            .unwrap();
        let x = device::upload(backend, DType::F32, &values::around(9 * HIDDEN, 17, 0.5));
        let mut out = device::f32s(backend, 9 * HIDDEN);
        let (terms, arithmetic) = (Default::default(), F::arithmetic(spec));
        device::run(backend, |batch| {
            let out = (&mut out, None);
            F::encode::<NoTerm>(
                backend,
                batch,
                &params,
                &weights,
                &terms,
                &arithmetic,
                &x,
                out,
            )
        })
        .unwrap();
        let made = device::read(backend, DType::F32, &out);
        made.into_iter().map(f32::to_bits).collect()
    }

    /// The ids that the first layer's token part `P`, which `spec` describes, makes on `on` of tokens read in pieces of a sequence, and
    /// the bits of the streams that it makes of made-up ones.
    fn read<B, P>(on: &LoadOn<'_, B>, spec: &Desc<P>, file: &TensorFile) -> (Vec<u8>, Vec<u32>)
    where
        B: ReadBack,
        P: TokenPart<B, Dense> + TokensChoice<Part<Infallible> = P>,
        Desc<P>: LoadTokens<B, Dense, P, Infallible>,
    {
        let backend = &*on.backend;
        let mut cx = reads(on, file);
        let state = spec.state(&cx).unwrap();
        let (params, weights) = spec.load(&mut cx, "model.layers.0.ple", &InMemory).unwrap();

        let mut kept = P::State::empty(backend, &state).unwrap();
        let (mut ids, mut rows, mut start) = (Vec::new(), Vec::new(), 0);
        for tokens in [&PROMPT[..5], &PROMPT[5..6], &PROMPT[6..]] {
            let count = tokens.len();
            let at = Place { start, rows: count };
            let mut step = P::State::stage(backend, &state, &kept, at).unwrap();
            let mut held = [states::Held {
                params: &state,
                kept: &kept,
                step: Access::Write(&mut step),
                at,
            }];
            let tokens = u32s(backend, tokens).unwrap();
            let x = values::around(count * HIDDEN, 17 + start, 0.5);
            let x = device::upload(backend, DType::F32, &x);
            let mut out = device::f32s(backend, count * HIDDEN);

            let mut made = None;
            device::run(backend, |batch| {
                made = Some(P::ids(
                    backend, batch, &params, &weights, &tokens, &mut held,
                )?);
                let part = (&weights, &Default::default());
                let tokens = (&tokens, None);
                P::encode::<NoTerm>(
                    backend, batch, &params, part, tokens, &x, &mut held, &mut out,
                )
            })
            .unwrap();

            ids.extend(backend.read_back(&made.unwrap()).unwrap());
            let out = device::read(backend, DType::F32, &out);
            rows.extend(out.into_iter().map(f32::to_bits));
            kept = P::State::kept(backend, &state, kept, step, at, count);
            start += count;
        }
        (ids, rows)
    }

    /// Either way round, a part's rows are those that its device alone gives, and a model of both runs, also where the host gathers rows
    /// for a part on the cores.
    #[test]
    fn a_gpu_and_its_hosts_cores_run_feeds_and_ngrams_for_each_other() {
        let desk = Host::local("desk");
        let gpu = desk.device("gpu").driven_by(Metal).host_memory();
        let [cores] = of(&desk, ["cores"]);
        let folder = InFolder::new("elsewhere-gpu");
        let file = &folder.file;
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

        let alone = fed::<_, Gated>(&on_cores, &gated(), file);
        let there = gated().on(&cores);
        assert_eq!(fed::<_, FeedThere>(&on_gpu, &there, file), alone);
        let alone = read::<_, NGrams>(&on_cores, &ngrams(), file);
        let there = ngrams().on(&cores);
        assert_eq!(read::<_, TokensThere>(&on_gpu, &there, file), alone);

        let alone = fed::<_, Gated>(&on_gpu, &gated(), file);
        let there = gated().on(&gpu);
        assert_eq!(
            fed::<_, Elsewhere<Metal, Gated>>(&on_cores, &there, file),
            alone
        );
        let alone = read::<_, NGrams>(&on_gpu, &ngrams(), file);
        let there = ngrams().on(&gpu);
        assert_eq!(
            read::<_, Elsewhere<Metal, NGrams>>(&on_cores, &there, file),
            alone
        );
        drop((on_gpu, on_cores));
        devices.finish().unwrap();

        // The host's rows go to the GPU, and on to the cores. Tables in memory give the same.
        let model =
            || parted::<FeedThere, TokensThere>(|_| gated().on(&cores), |_| ngrams().on(&cores));
        let mut gathering = gathering!(&gpu, model(), folder).unwrap();
        let first = picks(gathering.engine(), &PROMPT, NEW);
        assert!(gathering.table_reads().gathers > 0);
        gathering.finish(Ok(())).unwrap();
        let mut in_memory = on!(&gpu, model(), file).unwrap();
        assert_eq!(picks(in_memory.engine(), &PROMPT, NEW), first);
        in_memory.finish(Ok(())).unwrap();
    }
}

/// The same with an NVIDIA GPU as either device. It compiles; nothing here runs on one.
#[cfg(feature = "backend-cuda")]
const _: () = {
    use rheon::{cluster::Cuda, cuda};

    const fn feeds<B: rheon::Backend, F: Feed<B, Dense>>() {}

    feeds::<cuda::Backend, FeedThere>();
    feeds::<Backend, Elsewhere<Cuda, Gated>>();
};
