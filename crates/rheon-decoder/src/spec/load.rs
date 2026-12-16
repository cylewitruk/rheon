//! Loading a resolved spec onto a backend: each declaration's weights once, each state's settings, the ends and the last merge.
//!
//! Each slot has a trait that a piece's description implements for the running piece it makes.

use std::sync::Arc;

use rheon_core::{
    Backend, DType, Error, HostMatrix as _, QuantFormat, Result, TensorSource,
    ir::{Effect, StateUse},
};
use rheon_layers::{
    attn::{AttendParams, Frequencies, Softmax, sources::All},
    base::{
        Embedding, Linear,
        load::{Loader, check_matrix, row_type},
    },
    ffn::{SwigluParams, SwigluWeights},
    residual::{Plain, PlainParams, PlainWeights, ResidualKind},
};
use rheon_mixers::{
    Attention, AttentionParams, AttentionWeights, Grouped, GroupedWeights, Mixer, NoNorms,
    NoRotation, Rotary, Rotation,
};
use rheon_states::State;

use super::{
    AttentionSpec, Choices, Declaration, Desc, Describe, GatedSpec, GroupedSpec, Name, Named,
    PlainSpec, Resolved, TableSpec,
};
use crate::{
    Ends, Feed, Gated, GatedWeights, Never, NoFeed, Picking, Table, TableParams, TableWeights,
    ends::check_logits,
};

/// What loading has at hand: what reads tensors onto the backend, the model's row type and width, and the rotation tables made so
/// far, each once.
pub struct LoadCx<'a, B: Backend, Q, T> {
    /// What reads tensors.
    pub loader: Loader<'a, B, Q, T>,
    /// The rows' type.
    pub dtype: DType,
    /// The rows' width.
    pub hidden: usize,
    tables: Vec<(Frequencies, Arc<B::Buffer>)>,
}

impl<B: Linear<Q>, Q: QuantFormat, T: TensorSource> LoadCx<'_, B, Q, T> {
    /// The rotation table of `frequencies`: made on the first ask in a load, shared after.
    pub fn table(&mut self, frequencies: &Frequencies) -> Result<Arc<B::Buffer>> {
        if let Some((_, table)) = self.tables.iter().find(|(own, _)| own == frequencies) {
            return Ok(Arc::clone(table));
        }
        let table = Arc::new(self.loader.f32s(&frequencies.table())?);
        self.tables.push((*frequencies, Arc::clone(&table)));
        Ok(table)
    }
}

/// The settings of a state that mixer `M` keeps.
pub type StateParamsOf<M, B, Q> = <<M as Mixer<B, Q>>::State as State<B>>::Params;

/// How a mixer's description loads mixer `M`.
#[diagnostic::on_unimplemented(
    message = "`{Self}` can't load `{M}` on `{B}` with weights in format `{Q}`",
    label = "this doesn't implement `LoadMixer<{B}, {Q}, {M}>`"
)]
pub trait LoadMixer<B: Backend, Q: QuantFormat, M: Mixer<B, Q>>: Named {
    /// The settings of each state that a run of it writes, in the order of `uses`, its states: none, one or several. Fails unless it
    /// writes as many as it keeps.
    fn states<T: TensorSource>(
        &self,
        cx: &LoadCx<'_, B, Q, T>,
        uses: &[StateUse],
    ) -> Result<Vec<StateParamsOf<M, B, Q>>>;

    /// Its settings and weights, its tensors named under `name`.
    fn load<T: TensorSource>(
        &self,
        cx: &mut LoadCx<'_, B, Q, T>,
        name: &str,
    ) -> Result<(M::Params, M::Weights)>;
}

/// How a feed's description loads feed `F`.
#[diagnostic::on_unimplemented(
    message = "`{Self}` can't load `{F}` on `{B}` with weights in format `{Q}`",
    label = "this doesn't implement `LoadFeed<{B}, {Q}, {F}>`"
)]
pub trait LoadFeed<B: Backend, Q: QuantFormat, F: Feed<B, Q>>: Named {
    /// Its settings and weights, its tensors named under `name`.
    fn load<T: TensorSource>(
        &self,
        cx: &mut LoadCx<'_, B, Q, T>,
        name: &str,
    ) -> Result<(F::Params, F::Weights)>;
}

/// How a shortcut's description loads residuals of kind `K`.
#[diagnostic::on_unimplemented(
    message = "`{Self}` can't load residuals of kind `{K}` on `{B}`",
    label = "this doesn't implement `LoadShortcut<{B}, {Q}, {K}>`"
)]
pub trait LoadShortcut<B: Backend, Q: QuantFormat, K: ResidualKind>: Named {
    /// Its settings, for rows of `dtype` and `hidden`.
    fn params(&self, dtype: DType, hidden: usize) -> K::Params;

    /// The weights by which a part enters the streams, named `name`.
    fn entry<T: TensorSource>(
        &self,
        cx: &mut LoadCx<'_, B, Q, T>,
        name: &str,
    ) -> Result<K::Weights<B>>;

    /// The weights of the last merge, named `name`.
    fn last<T: TensorSource>(&self, cx: &mut LoadCx<'_, B, Q, T>, name: &str)
    -> Result<K::Last<B>>;
}

/// How an ends' description loads ends `E`.
#[diagnostic::on_unimplemented(
    message = "`{Self}` can't load `{E}` on `{B}` with weights in format `{Q}`",
    label = "this doesn't implement `LoadEnds<{B}, {Q}, {E}>`"
)]
pub trait LoadEnds<B: Backend, Q: QuantFormat, E: Ends<B, Q>>: Named {
    /// Fails unless its settings fit rows of `dtype`: asked before anything is loaded.
    fn check(&self, dtype: DType) -> Result<()>;

    /// The type of rows where the spec doesn't say: the one `format` reads its embedding in from `source`, `hidden` wide, under
    /// `prefix`.
    fn row_type(
        &self,
        format: &Q,
        source: &impl TensorSource,
        prefix: Option<&str>,
        hidden: usize,
    ) -> Result<DType>;

    /// Its settings and weights, its names under `prefix`.
    fn load<T: TensorSource>(
        &self,
        cx: &mut LoadCx<'_, B, Q, T>,
        prefix: Option<&str>,
    ) -> Result<(E::Params, E::Weights)>;
}

/// A rotation's description, which makes rotation `R` for heads of keys `key` wide.
#[diagnostic::on_unimplemented(
    message = "`{Self}` can't load rotation `{R}` on `{B}` with weights in format `{Q}`",
    label = "this doesn't implement `LoadRotation<{B}, {Q}, {R}>`"
)]
pub trait LoadRotation<B: Backend, Q: QuantFormat, R: Rotation<B>>: Named {
    /// Fails unless it turns keys `key` wide.
    fn check(&self, key: usize) -> Result<()>;

    /// Its settings and weights, its tensors named under `name`, its attention's.
    fn load<T: TensorSource>(
        &self,
        cx: &mut LoadCx<'_, B, Q, T>,
        name: &str,
    ) -> Result<(R::Params, R::Weights)>;
}

/// The settings and weights of ends `E`.
pub type EndsOf<E, B, Q> = (<E as Ends<B, Q>>::Params, <E as Ends<B, Q>>::Weights);

/// The settings and weights of a declaration, and the weights by which its part enters the streams.
pub enum LoadedDeclaration<C: Choices, B: Backend, Q: QuantFormat>
where
    C::Mixer: Mixer<B, Q>,
    C::Feed: Feed<B, Q>,
    C::Shortcut: ResidualKind,
{
    /// A mixer's.
    Mixer(
        <C::Mixer as Mixer<B, Q>>::Params,
        <C::Mixer as Mixer<B, Q>>::Weights,
        <C::Shortcut as ResidualKind>::Weights<B>,
    ),
    /// A feed's.
    Feed(
        <C::Feed as Feed<B, Q>>::Params,
        <C::Feed as Feed<B, Q>>::Weights,
        <C::Shortcut as ResidualKind>::Weights<B>,
    ),
}

/// A spec loaded: each declaration's weights once, each state's settings, the residual's, the ends and the last merge.
pub struct LoadedSpec<C: Choices, B: Backend, Q: QuantFormat>
where
    C::Mixer: Mixer<B, Q>,
    C::Feed: Feed<B, Q>,
    C::Shortcut: ResidualKind,
    C::Ends: Ends<B, Q>,
{
    /// The rows' type.
    pub dtype: DType,
    /// Each state's settings, by number.
    pub states: Vec<StateParamsOf<C::Mixer, B, Q>>,
    /// Each declaration's, by number.
    pub declarations: Vec<LoadedDeclaration<C, B, Q>>,
    /// How parts join the streams.
    pub shortcut: <C::Shortcut as ResidualKind>::Params,
    /// The last merge's weights.
    pub last: <C::Shortcut as ResidualKind>::Last<B>,
    /// The ends.
    pub ends: EndsOf<C::Ends, B, Q>,
}

/// Loads `resolved` from `source`, whose matrices `format` stores, onto `backend`: each declaration once, however many parts run it.
pub fn load<C, B, Q, T>(
    resolved: &Resolved<C>,
    backend: &B,
    format: &Q,
    source: &T,
) -> Result<LoadedSpec<C, B, Q>>
where
    C: Choices,
    B: Linear<Q>,
    Q: QuantFormat,
    T: TensorSource,
    C::Mixer: Mixer<B, Q>,
    C::Feed: Feed<B, Q>,
    C::Shortcut: ResidualKind,
    C::Ends: Ends<B, Q>,
    Desc<C::Mixer>: LoadMixer<B, Q, C::Mixer>,
    Desc<C::Feed>: LoadFeed<B, Q, C::Feed>,
    Desc<C::Shortcut>: LoadShortcut<B, Q, C::Shortcut>,
    Desc<C::Ends>: LoadEnds<B, Q, C::Ends>,
{
    let (hidden, prefix) = (resolved.hidden(), resolved.within());
    let dtype = match resolved.rows() {
        Some(dtype) => dtype,
        None => resolved.ends().row_type(format, source, prefix, hidden)?,
    };
    if hidden == 0 || !dtype.is_float() {
        return Err(Error::InvalidConfig(format!(
            "rows of {hidden} values of {dtype:?}"
        )));
    }
    resolved.ends().check(dtype)?;
    let mut cx = LoadCx {
        loader: Loader {
            backend,
            format,
            source,
        },
        dtype,
        hidden,
        tables: Vec::new(),
    };

    // Each state's settings, as the part that writes it says.
    let mut states: Vec<Option<StateParamsOf<C::Mixer, B, Q>>> = Vec::new();
    states.resize_with(resolved.writers().len(), || None);
    for (work, &at) in resolved.layout().iter().zip(resolved.declared()) {
        let (crate::Work::Mixer(uses), Declaration::Mixer(declared)) =
            (work, &resolved.declarations()[at as usize])
        else {
            continue;
        };
        let written = uses
            .states
            .iter()
            .filter(|used| used.effect == Effect::Writes);
        let made = declared.piece.states(&cx, &uses.states)?;
        let writes = written.clone().count();
        if made.len() != writes {
            return Err(Error::InvalidConfig(format!(
                "a run that writes {writes} states, of a mixer that keeps {}",
                made.len()
            )));
        }
        for (used, params) in written.zip(made) {
            states[usize::from(used.state)] = Some(params);
        }
    }
    let states = states
        .into_iter()
        .enumerate()
        .map(|(state, params)| {
            params.ok_or_else(|| Error::InvalidConfig(format!("no settings of state {state}")))
        })
        .collect::<Result<_>>()?;

    // Each declaration once.
    let shortcut = resolved.shortcut();
    let mut declarations = Vec::with_capacity(resolved.declarations().len());
    for declaration in resolved.declarations() {
        let loaded = match declaration {
            Declaration::Mixer(declared) => {
                let (params, weights) = declared
                    .piece
                    .load(&mut cx, &resolved.under(&declared.name))?;
                LoadedDeclaration::Mixer(
                    params,
                    weights,
                    entry(shortcut, &mut cx, resolved, declared.entry.as_deref())?,
                )
            }
            Declaration::Feed(declared) => {
                let (params, weights) = declared
                    .piece
                    .load(&mut cx, &resolved.under(&declared.name))?;
                LoadedDeclaration::Feed(
                    params,
                    weights,
                    entry(shortcut, &mut cx, resolved, declared.entry.as_deref())?,
                )
            }
        };
        declarations.push(loaded);
    }
    let last = shortcut.last(&mut cx, &resolved.last())?;
    let ends = resolved.ends().load(&mut cx, prefix)?;
    Ok(LoadedSpec {
        dtype,
        states,
        declarations,
        shortcut: shortcut.params(dtype, hidden),
        last,
        ends,
    })
}

/// The weights of an entry into the streams, named `name` under the spec's prefix.
fn entry<C: Choices, B: Linear<Q>, Q: QuantFormat, T: TensorSource>(
    shortcut: &Desc<C::Shortcut>,
    cx: &mut LoadCx<'_, B, Q, T>,
    resolved: &Resolved<C>,
    name: Option<&str>,
) -> Result<<C::Shortcut as ResidualKind>::Weights<B>>
where
    C::Shortcut: ResidualKind,
    Desc<C::Shortcut>: LoadShortcut<B, Q, C::Shortcut>,
{
    let name =
        name.ok_or_else(|| Error::InvalidConfig("a part without its entry's name".into()))?;
    shortcut.entry(cx, &resolved.under(name))
}

// ---- the pieces there are ----

impl<B, Q, R> LoadMixer<B, Q, Attention<Grouped, All, Softmax, NoNorms, R>>
    for AttentionSpec<GroupedSpec, (), (), (), Desc<R>>
where
    B: Linear<Q>,
    Q: QuantFormat,
    R: Rotation<B> + Describe,
    Attention<Grouped, All, Softmax, NoNorms, R>: Mixer<
            B,
            Q,
            Params = AttentionParams<(), (), (), R::Params>,
            Weights = AttentionWeights<GroupedWeights<B::Matrix, B>, (), (), R::Weights>,
            State = rheon_states::Rows,
        >,
    Desc<R>: LoadRotation<B, Q, R>,
{
    /// Keys and values of its own, if it is keyed; none if it reads another layer's.
    fn states<T: TensorSource>(
        &self,
        cx: &LoadCx<'_, B, Q, T>,
        uses: &[StateUse],
    ) -> Result<Vec<rheon_states::RowsParams>> {
        let writes = uses
            .iter()
            .filter(|used| used.effect == Effect::Writes)
            .count();
        // A keyed layer writes its keys, or reads them where another run of it wrote them; one without keys only reads.
        if writes > usize::from(self.keys.keyed) {
            return Err(Error::InvalidConfig(format!(
                "attention that {} keys of its own, run writing {writes} states",
                if self.keys.keyed { "makes" } else { "makes no" }
            )));
        }
        let attend = attend(self, cx.dtype);
        let state = Grouped::state(&attend, None)?;
        Ok(vec![state; writes])
    }

    fn load<T: TensorSource>(
        &self,
        cx: &mut LoadCx<'_, B, Q, T>,
        name: &str,
    ) -> Result<(
        AttentionParams<(), (), (), R::Params>,
        AttentionWeights<GroupedWeights<B::Matrix, B>, (), (), R::Weights>,
    )> {
        let (heads, hidden) = (&self.heads, cx.hidden);
        let attend = attend(self, cx.dtype);
        let widths = attend.widths()?;
        self.rotation.check(heads.key)?;

        let product = |name: &str, shape| cx.loader.product(name, shape, self.keys.biased);
        let named = self.keys.named(Some(name));
        let keyed = match &named.keyed {
            Some([k, v]) => Some([
                product(k, [widths.keys, hidden])?,
                product(v, [widths.values, hidden])?,
            ]),
            None => None,
        };
        let weights = GroupedWeights {
            queries: product(&named.queries, [widths.queries, hidden])?,
            keyed,
            output: product(&named.output, [hidden, widths.read])?,
        };
        let (rotation, turned) = self.rotation.load(cx, name)?;
        let params = AttentionParams {
            hidden,
            attend,
            reading: (),
            combine: (),
            norms: (),
            rotation,
            shift: self.shift,
        };
        let weights = AttentionWeights {
            keys: weights,
            reading: (),
            combine: (),
            norms: (),
            rotation: turned,
        };
        Ok((params, weights))
    }
}

/// Its pieces'.
impl<K: Named, A: Named, C: Named, N: Named, R: Named> Named for AttentionSpec<K, A, C, N, R> {
    fn names(&self, under: Option<&str>) -> Vec<String> {
        let mut names = self.keys.names(under);
        names.extend(self.reading.names(under));
        names.extend(self.combine.names(under));
        names.extend(self.norms.names(under));
        names.extend(self.rotation.names(under));
        names
    }
}

/// [`GroupedSpec`]'s products, named in full.
struct GroupedNames {
    queries: String,
    /// The keys' and the values', if the layer makes its own.
    keyed: Option<[String; 2]>,
    output: String,
}

impl GroupedSpec {
    /// Its products' names, under `under`.
    fn named(&self, under: Option<&str>) -> GroupedNames {
        let [q, k, v, o] = &self.names;
        GroupedNames {
            queries: joined(under, q),
            keyed: self.keyed.then(|| [joined(under, k), joined(under, v)]),
            output: joined(under, o),
        }
    }
}

/// Its queries' and output's, and its keys' and values' if it makes its own.
impl Named for GroupedSpec {
    fn names(&self, under: Option<&str>) -> Vec<String> {
        let GroupedNames {
            queries,
            keyed,
            output,
        } = self.named(under);
        [queries, output]
            .into_iter()
            .chain(keyed.into_iter().flatten())
            .collect()
    }
}

/// None: a piece of no weights.
impl Named for () {
    fn names(&self, _: Option<&str>) -> Vec<String> {
        Vec::new()
    }
}

/// None: its table is made, not read.
impl Named for Frequencies {
    fn names(&self, _: Option<&str>) -> Vec<String> {
        Vec::new()
    }
}

/// `part`, under `under` if it is given.
fn joined(under: Option<&str>, part: &str) -> String {
    match under {
        Some(under) => format!("{under}.{part}"),
        None => part.into(),
    }
}

/// Attention's sizes of heads, of rows of `dtype`.
fn attend<K, A, C, N, R>(spec: &AttentionSpec<K, A, C, N, R>, dtype: DType) -> AttendParams {
    let heads = &spec.heads;
    AttendParams {
        dtype,
        heads: heads.heads,
        key_heads: heads.key_heads,
        key: heads.key,
        value: heads.value,
        scale: heads.scale,
    }
}

/// A full rotation of keys as wide as its frequencies, which must be even.
impl<B: Linear<Q>, Q: QuantFormat> LoadRotation<B, Q, Rotary> for Frequencies
where
    Rotary: Rotation<B, Params = (), Weights = Arc<B::Buffer>>,
{
    fn check(&self, key: usize) -> Result<()> {
        if key.is_multiple_of(2) && self.dim == key {
            Ok(())
        } else {
            Err(Error::InvalidConfig(format!(
                "heads of width {key} that rotate {}",
                self.dim
            )))
        }
    }

    fn load<T: TensorSource>(
        &self,
        cx: &mut LoadCx<'_, B, Q, T>,
        _: &str,
    ) -> Result<((), Arc<B::Buffer>)> {
        Ok(((), cx.table(self)?))
    }
}

/// None.
impl<B: Backend, Q: QuantFormat> LoadRotation<B, Q, NoRotation> for () {
    fn check(&self, _: usize) -> Result<()> {
        Ok(())
    }

    fn load<T: TensorSource>(&self, _: &mut LoadCx<'_, B, Q, T>, _: &str) -> Result<((), ())> {
        Ok(((), ()))
    }
}

impl<B, Q> LoadFeed<B, Q, Gated> for GatedSpec
where
    B: Linear<Q>,
    Q: QuantFormat,
    Gated: Feed<B, Q, Params = SwigluParams, Weights = GatedWeights<B::Matrix, B>>,
{
    fn load<T: TensorSource>(
        &self,
        cx: &mut LoadCx<'_, B, Q, T>,
        name: &str,
    ) -> Result<(SwigluParams, GatedWeights<B::Matrix, B>)> {
        let (hidden, inner) = (cx.hidden, self.intermediate);
        if inner == 0 {
            return Err(Error::InvalidConfig(
                "a feed of no width between its products".into(),
            ));
        }
        let [gate, up, down] = self.named(Some(name));
        let product = |name: &str, shape| cx.loader.product(name, shape, self.biased);
        let weights = SwigluWeights {
            gate: product(&gate, [inner, hidden])?,
            up: product(&up, [inner, hidden])?,
            down: product(&down, [hidden, inner])?,
        };
        let params = SwigluParams {
            dtype: cx.dtype,
            hidden,
            intermediate: inner,
            clamp: self.clamp,
            stacked: self.stacked,
            arithmetic: self.arithmetic,
        };
        let weights = if self.biased {
            GatedWeights::Biased(weights)
        } else {
            GatedWeights::Plain(SwigluWeights {
                gate: weights.gate.matrix,
                up: weights.up.matrix,
                down: weights.down.matrix,
            })
        };
        Ok((params, weights))
    }
}

impl GatedSpec {
    /// Gate's, up's and down's names, under `under`.
    fn named(&self, under: Option<&str>) -> [String; 3] {
        self.names.each_ref().map(|part| joined(under, part))
    }
}

impl Named for GatedSpec {
    fn names(&self, under: Option<&str>) -> Vec<String> {
        self.named(under).into()
    }
}

/// None: no piece is described so.
impl Named for Never {
    fn names(&self, _: Option<&str>) -> Vec<String> {
        match *self {}
    }
}

/// None to load: a model without a feed declares none.
impl<B: Backend, Q: QuantFormat> LoadFeed<B, Q, NoFeed> for Never
where
    NoFeed: Feed<B, Q>,
{
    fn load<T: TensorSource>(
        &self,
        _: &mut LoadCx<'_, B, Q, T>,
        _: &str,
    ) -> Result<(
        <NoFeed as Feed<B, Q>>::Params,
        <NoFeed as Feed<B, Q>>::Weights,
    )> {
        match *self {}
    }
}

/// An entry's or the last merge's norm, the matrix that its name names.
impl Named for PlainSpec {
    fn names(&self, under: Option<&str>) -> Vec<String> {
        under.map(String::from).into_iter().collect()
    }
}

/// Each norm's weight is a tensor of the width of rows, `{name}.weight`.
impl<B: Linear<Q>, Q: QuantFormat> LoadShortcut<B, Q, Plain> for PlainSpec {
    fn params(&self, dtype: DType, hidden: usize) -> PlainParams {
        PlainParams {
            dtype,
            hidden,
            norm_eps: self.eps,
            rounding: self.rounding,
        }
    }

    fn entry<T: TensorSource>(
        &self,
        cx: &mut LoadCx<'_, B, Q, T>,
        name: &str,
    ) -> Result<PlainWeights<B>> {
        let norm = cx.loader.tensor(&format!("{name}.weight"), &[cx.hidden])?;
        Ok(PlainWeights { norm })
    }

    fn last<T: TensorSource>(&self, cx: &mut LoadCx<'_, B, Q, T>, name: &str) -> Result<B::Buffer> {
        cx.loader.tensor(&format!("{name}.weight"), &[cx.hidden])
    }
}

impl Name {
    /// The name in full: under `prefix`, unless it is from the root.
    pub fn full(&self, prefix: Option<&str>) -> String {
        match prefix.filter(|_| !self.from_root) {
            Some(prefix) => format!("{prefix}.{}", self.path),
            None => self.path.clone(),
        }
    }
}

/// Its embedding's and its head's, the same name or two.
impl Named for TableSpec {
    fn names(&self, under: Option<&str>) -> Vec<String> {
        let mut names = vec![self.embedding.full(under), self.head.full(under)];
        names.dedup();
        names
    }
}

/// Tied ends are one matrix, under either name; if both names are there and their matrices differ in layout or in any stored part,
/// they aren't tied, whatever the description says. Matrices of other shapes are refused.
impl<B, Q, P, S> LoadEnds<B, Q, Table<P, S>> for TableSpec
where
    B: Embedding<Q>,
    Q: QuantFormat,
    P: Picking<B>,
    S: 'static,
{
    fn check(&self, dtype: DType) -> Result<()> {
        if self.vocab == 0 {
            return Err(Error::InvalidConfig("ends of no tokens".into()));
        }
        let params = TableParams {
            dtype,
            vocab: self.vocab,
            logits: self.logits,
        };
        check_logits(&params, false)
    }

    fn row_type(
        &self,
        format: &Q,
        source: &impl TensorSource,
        prefix: Option<&str>,
        hidden: usize,
    ) -> Result<DType> {
        let (embedding, head) = (self.embedding.full(prefix), self.head.full(prefix));
        let first = [&embedding, &head]
            .into_iter()
            .find(|name| Q::held(source, name).is_some());
        row_type(format, source, first.unwrap_or(&embedding), hidden)
    }

    fn load<T: TensorSource>(
        &self,
        cx: &mut LoadCx<'_, B, Q, T>,
        prefix: Option<&str>,
    ) -> Result<(TableParams, TableWeights<B::Matrix>)> {
        let (vocab, hidden) = (self.vocab, cx.hidden);
        let params = TableParams {
            dtype: cx.dtype,
            vocab,
            logits: self.logits,
        };
        let (embedding, head) = (self.embedding.full(prefix), self.head.full(prefix));
        let loader = &cx.loader;
        let matrix = |name: &str| loader.matrix(name, vocab, hidden).map(Arc::new);
        let there = |name: &str| Q::held(loader.source, name).is_some();
        let only = match [&embedding, &head].map(|name| there(name)) {
            _ if !self.tied => None,
            [false, true] => Some(&head),
            [true, true] if !equal(loader, hidden, &embedding, &head)? => None,
            _ => Some(&embedding),
        };
        let weights = match only {
            Some(name) => {
                let embedding = matrix(name)?;
                TableWeights {
                    head: Arc::clone(&embedding),
                    embedding,
                }
            }
            None => TableWeights {
                embedding: matrix(&embedding)?,
                head: matrix(&head)?,
            },
        };
        Ok((params, weights))
    }
}

/// Whether two matrices of `cols` columns are stored alike, byte by byte. Fails if their shapes differ.
fn equal<B, Q: QuantFormat, T: TensorSource>(
    loader: &Loader<'_, B, Q, T>,
    cols: usize,
    a: &str,
    b: &str,
) -> Result<bool> {
    let stored = |name: &str| {
        let matrix = loader.format.matrix(loader.source, name, Some(cols))?;
        Ok::<_, Error>((matrix.layout(), matrix.shape()))
    };
    let ((first, shape), (second, other)) = (stored(a)?, stored(b)?);
    check_matrix(b, other, shape)?;
    if first != second {
        return Ok(false);
    }
    let parts = Q::part_names(&first, a)
        .into_iter()
        .zip(Q::part_names(&second, b));
    for (a, b) in parts {
        if loader.source.require_any(&a)?.bytes() != loader.source.require_any(&b)?.bytes() {
            return Ok(false);
        }
    }
    Ok(true)
}
