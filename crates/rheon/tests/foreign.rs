//! What another crate brings is heard as the builder's own is: a family that reads its config in a way of its own and leaves some of a
//! folder's tensors unread, and a format that names the parts of its matrices in a way of its own.

#![cfg(unix)]

use std::{
    assert_matches, collections::BTreeMap, error::Error as _, fs, path::Path, sync::Arc, thread,
};

use rheon::testing::rejection;
use rheon::{
    Backend, DType, Dense, DenseLayout, DenseMatrix, DenseTensors, Engine, Error, ExpertArithmetic,
    ExpertCatalog, ExpertKey, ExpertStore, Files, FromFiles, LayerNames, Listed, QuantFormat,
    Result, TensorDesc, TensorFile, TensorSource, Unchanged,
    builder::{
        LinkedExperts, ServedExperts,
        guesser::Routers,
        parts::AgreementError,
        tensors::{FormatError, VisitForm, find_form},
    },
    error::Cause,
    experts_ssd::contiguous::{Manifest, Progress},
    experts_store::Home,
    family::{
        self, ExpertParts, ExpertSource, Family, Form, FromFolder, LoadRouted, Loaded, Loading,
        Migrate, Opened, Reads, Release, Routed, Size, Sizes, Tensors, Told, tagged_as,
    },
    migrate::MigrateSettings,
    predict::Gate,
    quant_mlx::{Affine, AffineParams},
    safetensors::Checkpoint,
    settings::{self, Layers, Settings},
    testing::{
        self, Config, MadeUpFamily, MadeUpRouted, Options, ROUTED, ROUTED_PRESET, cores,
        forms::{Said, copies, folder, said},
        weights, worker,
    },
    transport::inproc,
};
use rheon_testing::{cause, folder::Folder};
use serde_json::{Value, json};

/// Failure produced by this test fixture.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
enum FixtureError {
    /// The foreign model requires another pick count.
    #[error("odd of top {actual}")]
    Top {
        /// Observed value.
        actual: usize,
    },
    /// The fixture refuses expert loading.
    #[error("odd's experts")]
    Experts,
    /// The fixture refuses migration.
    #[error("odd's migration")]
    Migrate,
    /// The fixture refuses verification.
    #[error("odd's check")]
    Check,
}

/// The prompt every run reads.
const PROMPT: [u32; 10] = [1, 70, 33, 202, 8, 104, 6, 1, 33, 250];
/// Tokens decoded after it, at most.
const NEW: usize = 8;

/// The made-up family, its config in the `text_config` of a document that says nothing else of it, its folders with a tower of images.
struct Nested;

impl Family for Nested {
    const NAME: &'static str = "nested";
    type Config = Config;
    type Options = Options;

    fn config(document: &Value) -> Result<Config, Cause> {
        MadeUpFamily::config(&document["text_config"])
    }

    fn running(config: Config, options: &Options) -> Config {
        MadeUpFamily::running(config, options)
    }

    fn validate(config: &Config) -> Result<()> {
        MadeUpFamily::validate(config)
    }

    fn experts(config: &Config, options: &Options, home: Home) -> Result<Vec<LayerNames>> {
        MadeUpFamily::experts(config, options, home)
    }

    fn reads(config: &Config, options: &Options) -> impl Fn(&str) -> Reads {
        let text = MadeUpFamily::reads(config, options);
        move |name| {
            if name.starts_with("tower.") {
                Reads::Nothing
            } else {
                text(name)
            }
        }
    }
}

/// Its model, [`MadeUpRouted`]'s in all else.
struct NestedRouted;

impl family::Model for NestedRouted {
    type Family = Nested;
    type Kind = Routed;

    fn tagged(document: &Value) -> bool {
        tagged_as(document, &["nested"], &[ROUTED])
    }
}

impl<Q: FromFiles> ExpertSource<Q> for NestedRouted
where
    MadeUpRouted: ExpertSource<Q>,
{
    type Experts = <MadeUpRouted as ExpertSource<Q>>::Experts;
    type Prepared<'a, T: TensorSource + 'a> = <MadeUpRouted as ExpertSource<Q>>::Prepared<'a, T>;

    fn opened<'p, 'a, T: TensorSource + 'a>(
        prepared: &'p Self::Prepared<'a, T>,
    ) -> &'p Opened<'a, T, Q> {
        <MadeUpRouted as ExpertSource<Q>>::opened(prepared)
    }

    fn catalog<'a, T: TensorSource + 'a>(
        prepared: &Self::Prepared<'a, T>,
        source: &impl TensorSource,
    ) -> Result<ExpertCatalog<Self::Experts>> {
        <MadeUpRouted as ExpertSource<Q>>::catalog(prepared, source)
    }

    fn runs<'a, T: TensorSource + 'a>(prepared: &Self::Prepared<'a, T>, key: ExpertKey) -> bool {
        <MadeUpRouted as ExpertSource<Q>>::runs(prepared, key)
    }

    fn arithmetic<'p, 'a: 'p, T: TensorSource + 'a>(
        prepared: &'p Self::Prepared<'a, T>,
    ) -> &'p impl ExpertArithmetic<Self::Experts> {
        <MadeUpRouted as ExpertSource<Q>>::arithmetic(prepared)
    }

    fn top<'a, T: TensorSource + 'a>(prepared: &Self::Prepared<'a, T>) -> usize {
        <MadeUpRouted as ExpertSource<Q>>::top(prepared)
    }
}

impl<Q: FromFiles> FromFolder<Q> for NestedRouted
where
    MadeUpRouted: FromFolder<Q>,
{
    fn prepare<'a, T: TensorSource + 'a>(
        tensors: Opened<'a, T, Q>,
        config: (Config, &Value),
        options: &Options,
    ) -> Result<Self::Prepared<'a, T>> {
        <MadeUpRouted as FromFolder<Q>>::prepare(tensors, config, options)
    }

    /// What the made-up model shares, by a name that a format's might have too.
    fn shared<'a, T: TensorSource + 'a>(prepared: &Self::Prepared<'a, T>) -> Value {
        json!({"arithmetic": <MadeUpRouted as FromFolder<Q>>::shared(prepared)})
    }
}

impl<Q: FromFiles> Told<Q> for NestedRouted where MadeUpRouted: FromFolder<Q> {}

impl<Q: FromFiles> Routers<Q> for NestedRouted
where
    MadeUpRouted: Routers<Q>,
{
    type Score = <MadeUpRouted as Routers<Q>>::Score;
    type Pick = <MadeUpRouted as Routers<Q>>::Pick;

    fn routers<'a, T: TensorSource + 'a>(
        prepared: &Self::Prepared<'a, T>,
    ) -> Result<BTreeMap<u16, Gate<Self::Score, Self::Pick>>> {
        <MadeUpRouted as Routers<Q>>::routers(prepared)
    }
}

impl<B: Backend, Q: FromFiles> LoadRouted<B, Q> for NestedRouted
where
    MadeUpRouted: LoadRouted<B, Q>,
{
    type Model<S: ExpertStore<B> + 'static> = <MadeUpRouted as LoadRouted<B, Q>>::Model<S>;

    fn load<'a, T: TensorSource + 'a, S: ExpertStore<B> + 'static>(
        backend: Arc<B>,
        prepared: &Self::Prepared<'a, T>,
        parts: ExpertParts<Self::Experts, S>,
        with: &mut Loading<'_>,
    ) -> Result<Loaded<B, Self::Model<S>>> {
        <MadeUpRouted as LoadRouted<B, Q>>::load(backend, prepared, parts, with)
    }
}

/// A folder of the nested model, of `file`'s tensors.
fn nested(file: &TensorFile) -> Folder {
    let mut text = serde_json::to_value(Config::routed()).unwrap();
    text["model_type"] = ROUTED.into();
    let document = json!({"model_type": "nested", "text_config": text});
    folder("nested", &document.to_string(), file)
}

fn settings() -> Settings {
    Layers::new().toml(ROUTED_PRESET).settings().unwrap()
}

/// What the nested model in `dir` says alone.
fn alone(dir: &Path) -> Said {
    let tensors = Checkpoint::read(dir).unwrap();
    let mut ready = Engine::for_model::<NestedRouted>()
        .with_tensors(Tensors::new(dir, &tensors).stored_as::<Dense>())
        .on(&cores())
        .with_settings(settings())
        .build()
        .unwrap();
    let got = said(ready.engine(), &PROMPT, NEW);
    ready.finish(Ok(got)).unwrap()
}

#[test]
fn ranks_read_each_others_config_as_their_family_reads_its_own() {
    let made = nested(&weights(&Config::routed()));
    let want = alone(&made.0);
    let tensors = Checkpoint::read(&made.0).unwrap();
    let tensors = Tensors::new(&made.0, &tensors).stored_as::<Dense>();
    let (asks, answers) = inproc::link();
    let (got, served) = thread::scope(|scope| {
        let serving = scope.spawn(|| {
            worker(&cores(), ServedExperts::of_model::<NestedRouted>(tensors))
                .with_settings(settings())
                .run_over(answers)
        });
        let built = Engine::for_model::<NestedRouted>()
            .with_tensors(tensors)
            .on(&cores())
            .with_settings(settings())
            .with_experts(|experts| experts.provided_by(LinkedExperts::over(asks)))
            .build();
        let got = built.and_then(|mut ready| {
            let got = said(ready.engine(), &PROMPT, NEW);
            ready.finish(Ok(got)).map_err(Into::into)
        });
        (got, serving.join().unwrap())
    });
    assert_eq!(got.unwrap(), want);
    assert!(served.unwrap().answered > 0);
}

/// What a family shares is its own, whatever it calls it: a format's arithmetic is told beside it.
#[test]
fn ranks_agree_on_what_a_family_calls_its_arithmetic() {
    let made = nested(&weights(&Config::routed()));
    let tensors = Checkpoint::read(&made.0).unwrap();
    let tensors = Tensors::new(&made.0, &tensors).stored_as::<Dense>();
    let settings = |clamp: &str| {
        let layers = Layers::new().toml(ROUTED_PRESET).change(clamp).unwrap();
        layers.settings().unwrap()
    };
    let (asks, answers) = inproc::link();
    let (routed, served) = thread::scope(|scope| {
        let serving = scope.spawn(|| {
            worker(&cores(), ServedExperts::of_model::<NestedRouted>(tensors))
                .with_settings(settings("model.clamp=2.5"))
                .run_over(answers)
                .map(drop)
        });
        let built = Engine::for_model::<NestedRouted>()
            .with_tensors(tensors)
            .on(&cores())
            .with_settings(settings("model.clamp=1.5"))
            .with_experts(|experts| experts.provided_by(LinkedExperts::over(asks)));
        let routed = built
            .build()
            .and_then(|ready| ready.finish(Ok(())).map_err(Into::into));
        (routed, serving.join().unwrap())
    });
    let local = rejection((routed, served));
    let AgreementError::Setting { key, here, there } = cause(&local) else {
        panic!("unexpected agreement error: {local:?}");
    };
    assert_eq!(key, "arithmetic");
    assert_eq!(here["model"]["clamp"], 2.5);
    assert_eq!(there["model"]["clamp"], 1.5);
}

/// The name of the format it visits.
struct Name;

impl<Q: FromFiles> VisitForm<Q> for Name {
    type Output = &'static str;

    fn visit(self) -> &'static str {
        Q::NAME
    }
}

/// Adds tensor `name` of `shape`, of zeros.
fn put(file: &mut TensorFile, name: &str, dtype: DType, shape: &[usize]) {
    let desc = TensorDesc::new(dtype, shape);
    let bytes = vec![0; desc.byte_len()];
    file.insert(name.into(), desc, bytes).unwrap();
}

#[test]
fn tensors_that_a_family_leaves_unread_tell_nothing_and_are_not_refused() {
    let plain = weights(&Config::routed());
    let want = alone(&nested(&plain).0);
    let mut tower = TensorFile::default();
    put(&mut tower, "tower.blocks.0.weight", DType::F32, &[2, 32]);
    let four = AffineParams::new(4, 32).unwrap();
    let [mut tower, _] = copies(&tower, four, DType::F32, |_| true);
    // One in no form at all too.
    put(&mut tower, "tower.odd.weight", DType::U8, &[2, 32]);
    let mut file = plain;
    file.tensors.extend(tower.tensors);
    let made = nested(&file);
    assert_eq!(alone(&made.0), want);
    let tensors = Tensors::new(&made.0, &file);
    let (config, _) = tensors.config::<NestedRouted>().unwrap();
    let found = find_form::<NestedRouted, (Dense, Affine), _, _>(
        &tensors,
        (&config, &Options::default()),
        None,
        Name,
    );
    assert_eq!(found.unwrap(), "dense");
}

/// Matrices of `f32` whose one tensor is called `qweight`; others as [`Dense`] has them.
#[derive(Clone, Debug)]
struct Renamed;

impl QuantFormat for Renamed {
    const NAME: &'static str = "renamed";
    type Layout = DenseLayout;
    type Tensors<'a> = DenseTensors<'a>;
    type Encoding = Unchanged;

    fn unquantized(matrix: DenseMatrix<'_>) -> DenseTensors<'_> {
        Dense::unquantized(matrix)
    }

    fn part_names(_: &DenseLayout, name: &str) -> Vec<String> {
        vec![format!("{name}.qweight")]
    }

    fn matrix_of(tensor: &str) -> Option<&str> {
        (tensor.strip_suffix(".qweight")).or_else(|| Dense::matrix_of(tensor))
    }

    fn matrix<'a>(
        &self,
        source: &'a impl TensorSource,
        name: &str,
        cols: Option<usize>,
    ) -> Result<DenseTensors<'a>> {
        match source.tensor(&format!("{name}.qweight")) {
            Some(weight) => Ok(DenseTensors::Plain(DenseMatrix::new(weight)?)),
            None => Dense.matrix(source, name, cols),
        }
    }

    fn held(source: &impl TensorSource, name: &str) -> Option<bool> {
        match source.tensor(&format!("{name}.qweight")) {
            Some(weight) => (weight.desc().dtype == DType::F32).then_some(true),
            None => Dense::held(source, name),
        }
    }

    fn row_type(layout: &DenseLayout) -> DType {
        Dense::row_type(layout)
    }

    fn encoding(_: &str) -> Result<Unchanged> {
        Ok(Unchanged)
    }
}

impl FromFiles for Renamed {
    fn from_files(_: &Files<'_>, _: Option<&Self>) -> Result<Self> {
        Ok(Self)
    }

    fn agrees(&self, _: &impl TensorSource, _: &str, _: Option<usize>) -> Result<()> {
        Ok(())
    }
}

#[test]
fn a_format_says_which_tensors_are_parts_of_its_matrices() {
    let config = Config::routed();
    let mut file = weights(&config);
    let dir = Path::new("nowhere");
    let find = |file: &TensorFile| {
        let tensors = Tensors::new(dir, file);
        find_form::<MadeUpRouted, (Dense, Renamed), _, _>(
            &tensors,
            (&config, &Options::default()),
            None,
            Name,
        )
    };
    assert_eq!(find(&file).unwrap(), "dense");
    let weight = file.tensors.remove("head.weight").unwrap();
    file.insert("head.qweight".into(), weight.0, weight.1.clone())
        .unwrap();
    assert_eq!(find(&file).unwrap(), "renamed");
    // One of another type than its is named, as it is stored.
    let (mut desc, bytes) = file.tensors.remove("head.qweight").unwrap();
    desc.dtype = DType::I32;
    file.insert("head.qweight".into(), desc, bytes).unwrap();
    let failure = find(&file).unwrap_err();
    assert_matches!(&failure,Error::Request(cause) if matches!(cause.source().and_then(|e|e.downcast_ref()),Some(FormatError::Incompatible{..})));
    let why = failure.to_string();
    assert!(why.contains("head is stored as qweight of I32"), "{why}");
}

/// A model that answers everything that a trait has a default for in a way of its own.
struct Odd;

impl family::Model for Odd {
    type Family = MadeUpFamily;
    type Kind = Routed;
    const NAME: &'static str = "odd";
    const OWN_EXPERTS: bool = true;

    fn tagged(document: &Value) -> bool {
        document["odd"] == Value::Bool(true)
    }

    fn fits(config: &Config) -> bool {
        config.experts == 6
    }

    fn check(config: &Config) -> Result<()> {
        if config.top == 2 {
            return Ok(());
        }
        Err(Error::request(FixtureError::Top { actual: config.top }))
    }

    fn options(_: &mut Settings) -> settings::Result<Options> {
        Ok(Options { clamp: Some(1.5) })
    }

    fn migrating(config: &Config, options: &Options) -> Options {
        let more = f32::from(u8::try_from(config.layers).unwrap());
        Options {
            clamp: options.clamp.map(|clamp| clamp + more),
        }
    }
}

impl Migrate<Dense> for Odd {
    type Experts = testing::Experts;

    fn every_expert<T: TensorSource>(
        _: &Opened<'_, T, Dense>,
        _: Config,
        _: &Options,
    ) -> Result<ExpertCatalog<testing::Experts>> {
        Err(Error::capability(FixtureError::Experts))
    }

    fn migrate<T: Listed>(
        _: &Tensors<'_, T, impl Form<Quant = Dense>>,
        _: &Options,
        _: &MigrateSettings,
        _: &Path,
        _: Option<fn(Progress)>,
    ) -> Result<Manifest> {
        Err(Error::capability(FixtureError::Migrate))
    }

    fn verify<T: Listed>(
        _: &Tensors<'_, T, impl Form<Quant = Dense>>,
        _: &Options,
        _: &MigrateSettings,
        _: &Path,
    ) -> Result<Manifest> {
        Err(Error::capability(FixtureError::Check))
    }
}

/// The sizes of a release of [`Odd`].
struct OddSizes;

impl Sizes for OddSizes {
    type Model = Odd;
    const NAME: &'static str = "Odd-2";

    fn sizes(config: &Config) -> Vec<Size> {
        vec![Size::new("layers", config.layers, Config::routed().layers)]
    }
}

/// What model `M` answers where a trait has a default, of `config` in the folder `dir`.
fn answers<M: Migrate<Dense> + family::Model<Family = MadeUpFamily>>(
    config: &Config,
    dir: &Path,
    release: bool,
) {
    let file = TensorFile::default();
    let tensors = Tensors::new(dir, &file).stored_as::<Dense>();
    let options = M::options(&mut Settings::default()).unwrap();
    let settings = MigrateSettings::default();
    let invalid = (config.top != 2).then_some(FixtureError::Top { actual: config.top });

    assert_eq!(M::OWN_EXPERTS, <Odd as family::Model>::OWN_EXPERTS);
    assert_eq!(M::fits(config), !release || invalid.is_none());
    assert_eq!(
        M::check(config)
            .err()
            .map(|error| *cause::<FixtureError>(&error)),
        invalid
    );
    assert_eq!(M::migrating(config, &options).clamp, Some(3.5));
    assert_eq!(options.clamp, Some(1.5));

    // A release checks its config before delegating migration or verification.
    let check = |result: Result<Manifest>, operation| {
        let error = result.expect_err("the fixture refuses migration");
        let expected = invalid.filter(|_| release).unwrap_or(operation);
        assert_eq!(cause::<FixtureError>(&error), &expected);
    };
    check(
        M::migrate(&tensors, &options, &settings, dir, None),
        FixtureError::Migrate,
    );
    check(
        M::verify(&tensors, &options, &settings, dir),
        FixtureError::Check,
    );
}

#[test]
fn a_release_answers_as_its_model_wherever_a_trait_has_a_default() {
    let dir = Folder::new("odd");
    for top in [2, 3] {
        let config = Config {
            top,
            ..Config::routed()
        };
        let document = serde_json::to_string(&config).unwrap();
        fs::write(dir.0.join("config.json"), document).unwrap();
        answers::<Odd>(&config, &dir.0, false);
        answers::<Release<OddSizes>>(&config, &dir.0, true);
    }
}
