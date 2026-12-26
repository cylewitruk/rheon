//! Work on another device of the host, by a crate outside rheon: its own mixer, run there whole; and a mixer that has its keys and values
//! alone there, and sends each step's queries, keys and values over the same crossing. Either says what the model says on one device.

use std::{fmt, marker::PhantomData, sync::Arc};

use composed::{Shift, ShiftSpec};
use rheon::{
    Backend, CacheRows, DeviceBuffer as _, QuantFormat, ReadBack, Result, TensorSource,
    WeightArithmetic,
    builder::{Opens, VisitDevices},
    cluster::{Device, DeviceRef, Host, InMemory},
    cpu::{self, Cpu},
    decoder::spec::{
        AttentionSpec, Composed, Desc, Describe, GatedSpec, GroupedSpec, HeadSizes, LoadCx,
        LoadTokenMixer, Named, Spec,
    },
    elsewhere::{Beside as _, Crossing, Elsewhere, Sent, StateElsewhere, StateParams, There},
    ir::{Effect, Passing, StateUse, StepShape},
    layers::{
        attn::{Attend, AttendParams, Combining, Softmax, Weighting, sources::All},
        base::{BiasedLinear, CopyRows, Linear, Term},
        ffn::SwigluArithmetic,
    },
    mixers::{
        self, Attention, Grouped, Keys, NoNorms, NoRotation, Passed, TokenMixer, TokenMixerLayer,
        UsedStates,
    },
    states::{Rows, RowsParams},
};
use rheon_testing::{
    steps::{after_a_check, read},
    values::bits,
};

#[macro_use]
mod made;

use made::{FEED, HIDDEN, INNER, LAYERS, VOCAB};

/// A prompt, then tokens decoded after it.
const TOKENS: [u32; 9] = [1, 7, 3, 20, 8, 34, 6, 11, 2];

/// Two devices of one host.
fn desk() -> [Device<Cpu, InMemory>; 2] {
    let desk = Host::local("desk");
    ["gpu", "cores"].map(|name| desk.device(name).driven_by(Cpu).host_memory())
}

/// The bits of every row's scores of the model that `$spec` describes, on `$gpu` over `$file`, read in pieces and after a check that keeps one row.
macro_rules! said {
    ($gpu:expr, $spec:expr, $file:expr) => {{
        let mut ready = rheon::Engine::composed($spec)
            .with_tensors(rheon::family::Tensors::of($file).stored_as::<rheon::Dense>())
            .on($gpu)
            .build()
            .unwrap();
        let model = ready.engine().model();
        let on = (model, model.config());
        let backend = cpu::Backend::new();
        let start = |model: &_| made::Model::state(model).unwrap();
        after_a_check(start, &backend, on, &TOKENS, (5, 3));
        let said = bits(&read(start, &backend, on, (&TOKENS, &[4, 3, 1, 1])));
        assert_eq!(said.len(), TOKENS.len() * VOCAB);
        ready.finish(Ok(())).unwrap();
        said
    }};
}

/// Layers of the mixer that `mixer` describes, under `mixer`, each with a feed.
fn spec<M: Describe>(mixer: impl Fn() -> Desc<M>) -> Spec<Composed<M>> {
    let feed = GatedSpec::new(INNER, SwigluArithmetic::DEFAULT);
    made::bare().layers(LAYERS, |layer| {
        layer.token_mixer(mixer(), "mixer").after("input_layernorm");
        layer
            .feed(feed.clone(), "mlp")
            .after("post_attention_layernorm");
    })
}

#[test]
fn the_crates_mixer_runs_on_another_device() {
    let [gpu, cores] = desk();
    let mut parts = vec![("mixer.mix", [HIDDEN, 2 * HIDDEN])];
    parts.extend(FEED);
    let file = made::weights(&parts);

    let want = said!(&gpu, spec::<Shift>(ShiftSpec::default), &file);
    let there = spec::<Elsewhere<Cpu, Shift>>(|| ShiftSpec::default().on(&cores));
    assert_eq!(said!(&gpu, there, &file), want);
}

/// Attention over all rows, its heads as they are.
type Plain = Attention<Grouped, All, Softmax, NoNorms, NoRotation>;

const HEADS: HeadSizes = HeadSizes {
    heads: 4,
    key_heads: 2,
    key: 4,
    value: 4,
    scale: 0.5,
};

/// [`Plain`], its keys and values on the device that `D` drives: each step's queries, keys and values are made here and sent there, where
/// they are kept and read; what each query read comes back, and the output is made here of it.
struct KeysThere<D>(PhantomData<fn() -> D>);

/// Its device, and its heads. Its products are named as [`GroupedSpec`]'s.
#[derive(Clone)]
struct KeysThereSpec<D> {
    device: DeviceRef<D>,
    heads: HeadSizes,
}

impl<D> PartialEq for KeysThereSpec<D> {
    fn eq(&self, other: &Self) -> bool {
        self.device == other.device && self.heads == other.heads
    }
}

impl<D> fmt::Debug for KeysThereSpec<D> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?} on {:?}", self.heads, self.device)
    }
}

/// Its settings.
struct KeysThereParams<B: Backend, C: Backend> {
    attend: AttendParams,
    crossing: Arc<Crossing<B, C>>,
}

impl<B: Backend, C: Backend> Clone for KeysThereParams<B, C> {
    fn clone(&self) -> Self {
        Self {
            attend: self.attend,
            crossing: Arc::clone(&self.crossing),
        }
    }
}

impl<B: Backend, C: Backend> PartialEq for KeysThereParams<B, C> {
    fn eq(&self, other: &Self) -> bool {
        self.attend == other.attend && Arc::ptr_eq(&self.crossing, &other.crossing)
    }
}

impl<B: Backend, C: Backend> fmt::Debug for KeysThereParams<B, C> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.attend.fmt(f)
    }
}

/// Its products.
struct KeysThereWeights<M> {
    /// Of the queries, the keys and the values.
    made: [M; 3],
    output: M,
}

impl<D: Opens> Describe for KeysThere<D> {
    type Description = KeysThereSpec<D>;
}

impl<D: Opens> Named for KeysThereSpec<D> {
    fn names(&self, under: Option<&str>) -> Vec<String> {
        GroupedSpec::default().names(under)
    }

    fn devices(&self, visit: &mut impl VisitDevices) -> Result<()> {
        visit.device(&self.device)
    }
}

impl<B, Q, D> TokenMixer<B, Q> for KeysThere<D>
where
    B: ReadBack + Linear<Q> + CopyRows,
    Q: QuantFormat,
    D: Opens<Backend: ReadBack + CopyRows + Attend<All> + BiasedLinear<Q>>,
{
    type Params = KeysThereParams<B, D::Backend>;
    type State = StateElsewhere<D::Backend, Rows>;
    type Weights = KeysThereWeights<B::Matrix>;
    type Terms<R: Send + Sync> = ();

    fn borrow<R: Send + Sync>((): &()) {}

    fn check_terms<T: Term<B>>(
        _: &B,
        _: (&Self::Params, &Self::Weights),
        (): &(),
        _: &[Effect],
    ) -> Result<()> {
        Ok(())
    }

    fn check(
        _: &Self::Params,
        _: &Self::Weights,
        states: &[(&StateParams<D::Backend, RowsParams>, Effect)],
        passing: Passing,
    ) -> Result<()> {
        mixers::passes_nothing(passing)?;
        mixers::one_use(states).map(|_| ())
    }

    fn encode<T: Term<B>>(
        backend: &B,
        batch: &mut B::Batch,
        params: &Self::Params,
        (weights, (), _): TokenMixerLayer<'_, '_, '_, B, Q, Self, T>,
        _: StepShape,
        x: &B::Buffer,
        states: UsedStates<'_, '_, B, Self::State>,
        _: &mut Passed<'_, B>,
        out: &mut B::Buffer,
    ) -> Result<()> {
        let (p, stored) = (&params.attend, WeightArithmetic::Stored);
        let states = mixers::one_use_mut(states)?;
        let rows: usize = states.iter().map(|held| held.at.rows).sum();
        let widths = p.widths()?;
        let room = |width| {
            let desc = rheon::TensorDesc::new(p.dtype, [rows, width]);
            backend.alloc_unset(&desc)
        };

        let mut made = Vec::new();
        for (matrix, width) in
            (weights.made.iter()).zip([widths.queries, widths.keys, widths.values])
        {
            let mut rows = room(width)?;
            backend.matmul(batch, p.dtype, stored, matrix, x, &mut rows)?;
            made.push(rows);
        }
        let sends: Vec<_> = made.iter().map(Sent::whole).collect();
        let mut read = room(widths.read)?;

        let there = |there: There<'_, D::Backend>| {
            let [queries, step @ ..] = there.sent else {
                unreachable!("queries, keys and values were sent");
            };
            let mut held: Vec<_> = states.iter_mut().map(StateElsewhere::there).collect();
            let mut start = 0;
            for held in &mut held {
                let rows = held.at.rows;
                let kept = held.write(there.backend, there.batch)?;
                for (kept, step) in kept.into_iter().zip(step) {
                    let from = CacheRows {
                        buffer: step,
                        start,
                        rows,
                    };
                    let width = kept.byte_len() / rows;
                    there.backend.copy_rows(there.batch, width, &[from], kept)?;
                }
                start += rows;
            }
            let keyed = <Grouped as Keys<D::Backend, Q>>::keyed(&held)?;
            let plain = Combining {
                steps: Vec::new(),
                sink: None,
                weighting: Weighting::Wide,
            };
            let read = &mut there.out[0];
            Attend::<All>::attend(
                there.backend,
                there.batch,
                p,
                &(),
                &plain,
                queries,
                &keyed,
                read,
            )?;
            Ok(Vec::new())
        };
        (params.crossing).cross(batch, &sends, &mut [&mut read], there, |_| Ok(()))?;
        backend.matmul(batch, p.dtype, stored, &weights.output, &read, out)
    }
}

impl<B, Q, D> LoadTokenMixer<B, Q, KeysThere<D>> for KeysThereSpec<D>
where
    B: ReadBack + Linear<Q> + CopyRows,
    Q: QuantFormat,
    D: Opens<Backend: ReadBack + CopyRows + Attend<All> + BiasedLinear<Q>>,
{
    fn states<T: TensorSource>(
        &self,
        cx: &LoadCx<'_, B, Q, T>,
        _: &[StateUse],
    ) -> Result<Vec<StateParams<D::Backend, RowsParams>>> {
        let there = cx.backend(&self.device)?;
        let kept = Grouped::state(&attend(self.heads, cx), None)?;
        Ok(vec![StateParams::new(&self.device, &there, kept)])
    }

    fn load<T: TensorSource>(
        &self,
        cx: &mut LoadCx<'_, B, Q, T>,
        name: &str,
    ) -> Result<(KeysThereParams<B, D::Backend>, KeysThereWeights<B::Matrix>)> {
        let attend = attend(self.heads, cx);
        let widths = attend.widths()?;
        let matrix =
            |part: &str, rows, cols| cx.loader.matrix(&format!("{name}.{part}"), rows, cols);
        let weights = KeysThereWeights {
            made: [
                matrix("q_proj", widths.queries, cx.hidden)?,
                matrix("k_proj", widths.keys, cx.hidden)?,
                matrix("v_proj", widths.values, cx.hidden)?,
            ],
            output: matrix("o_proj", cx.hidden, widths.read)?,
        };
        let crossing = cx.way(&self.device, |here, there| {
            Crossing::new(Arc::clone(here), there)
        })?;
        Ok((KeysThereParams { attend, crossing }, weights))
    }
}

/// The sizes of `heads`, of the rows that `cx` loads for.
fn attend<B: Backend, Q, T>(heads: HeadSizes, cx: &LoadCx<'_, B, Q, T>) -> AttendParams {
    AttendParams {
        dtype: cx.dtype,
        heads: heads.heads,
        key_heads: heads.key_heads,
        key: heads.key,
        value: heads.value,
        scale: heads.scale,
    }
}

#[test]
fn a_mixer_may_keep_its_keys_and_values_alone_on_another_device() {
    let [gpu, cores] = desk();
    let mut parts = vec![
        ("mixer.q_proj", [16, HIDDEN]),
        ("mixer.k_proj", [8, HIDDEN]),
        ("mixer.v_proj", [8, HIDDEN]),
        ("mixer.o_proj", [HIDDEN, 16]),
    ];
    parts.extend(FEED);
    let file = made::weights(&parts);

    let plain = || AttentionSpec {
        heads: HEADS,
        shift: 0,
        keys: GroupedSpec::default(),
        reading: (),
        combine: (),
        norms: (),
        rotation: (),
    };
    let want = said!(&gpu, spec::<Plain>(plain), &file);
    let there = spec::<KeysThere<Cpu>>(|| KeysThereSpec {
        device: cores.reference(),
        heads: HEADS,
    });
    assert_eq!(said!(&gpu, there, &file), want);
}
