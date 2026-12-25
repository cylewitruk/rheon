//! Each expert shared by two devices: [`Halves`] provides a model's experts, half of each one's inner width on the model's own device and
//! half on another, whose outputs add up to the expert's.

use std::{
    collections::{BTreeMap, HashMap},
    error, fmt,
    sync::{Arc, Mutex, PoisonError, mpsc},
    thread,
    time::Instant,
};

use rheon::{
    builder::{
        BuildResult, ExpertProvider,
        placement::{Offer, Owners},
        provider::{Names, OwnExperts, Reports, Start},
    },
    cluster::DeviceId,
    experts_store::{OnDemand, SourceReader},
    parallel_expert::{
        Acknowledged, Linked, Never, Placement, Provides, Share, SplitError, Underway, needed,
        serve,
    },
    settings::{self, Settings},
    transport::inproc::{self, Requester},
};
use rheon_core::{
    Backend, DType, Dense, Error, Expert as _, ExpertCatalog, ExpertKey, Experts, LayerNames,
    ReadBack, Result, TensorDesc, TensorSource, TensorView,
};
use rheon_layers::{
    base::Add,
    ffn::SwigluParams,
    moe::{MoeCombine, RunsExperts, Swiglu},
};

/// A half that is needed before it is made.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OutOfOrder;

impl fmt::Display for OutOfOrder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("half of an expert is needed before it is made")
    }
}

impl error::Error for OutOfOrder {}

/// The one target: both devices.
const BOTH: u16 = 1;

/// Shares each expert between the model's device and another ([`beside`](Self::beside)), over a link within the process: every one, or those
/// that [`taking`](Self::taking) says.
pub struct Halves<B> {
    beside: B,
    takes: fn(ExpertKey) -> bool,
}

impl<B> Halves<B> {
    /// The other half of each expert runs on `backend`.
    pub const fn beside(backend: B) -> Self {
        Self {
            beside: backend,
            takes: |_| true,
        }
    }

    /// Shares the experts that `takes` says; the model's device runs the others whole.
    #[must_use]
    pub fn taking(self, takes: fn(ExpertKey) -> bool) -> Self {
        Self { takes, ..self }
    }
}

/// The matrices of some of a model's experts, each cut to a part of its inner width.
#[derive(Default)]
struct Cut(HashMap<String, (TensorDesc, Vec<u8>)>);

impl TensorSource for Cut {
    fn tensor(&self, name: &str) -> Option<TensorView<'_>> {
        let (desc, bytes) = self.0.get(name)?;
        TensorView::new(desc.clone(), bytes).ok()
    }
}

/// Half of every expert: what is read of it, and from where.
struct Half<X: Experts> {
    catalog: Arc<ExpertCatalog<X>>,
    cut: Arc<Cut>,
}

/// A half's store.
type Store<B, X> = OnDemand<B, SourceReader<X, Arc<Cut>>>;

impl<X: Experts<Kind = Swiglu, Quant = Dense>> Half<X> {
    /// The first or the `second` half of the experts of `whole`, whose tensors `source` has. Each keeps its number: gaps stay gaps.
    fn of(whole: &ExpertCatalog<X>, source: &impl TensorSource, second: bool) -> Result<Self> {
        let (mut cut, mut catalog) = (Cut::default(), ExpertCatalog::default());
        for (layer, experts) in whole.layers() {
            let params = *experts.params();
            let middle = params.intermediate / 2;
            let inner = if second {
                middle..params.intermediate
            } else {
                0..middle
            };

            // One of no name is a gap.
            let mut names = vec![Vec::new(); experts.count()];
            for expert in experts.ids() {
                let matrices = whole.matrices(ExpertKey { layer, expert })?;
                for (at, name) in matrices.iter().enumerate() {
                    let name = format!("{name}.weight");
                    let matrix = source.require(&name)?;
                    let size = matrix.desc().dtype.size_bytes();
                    let row = matrix.desc().shape[1] * size;
                    let rows = matrix.bytes().chunks_exact(row);

                    // Gate and up make the inner width, down reads it.
                    let (shape, bytes): (_, Vec<u8>) = if at < 2 {
                        let rows = rows.skip(inner.start).take(inner.len());
                        (
                            [inner.len(), params.hidden],
                            rows.flatten().copied().collect(),
                        )
                    } else {
                        let within = inner.start * size..inner.end * size;
                        let rows = rows.flat_map(|row| &row[within.clone()]);
                        ([params.hidden, inner.len()], rows.copied().collect())
                    };
                    let desc = TensorDesc::new(matrix.desc().dtype, shape);
                    cut.0.insert(name, (desc, bytes));
                }
                names[usize::from(expert)] = matrices.to_vec();
            }
            let params = SwigluParams {
                intermediate: inner.len(),
                ..params
            };
            let names = LayerNames {
                layer,
                experts: names,
                shapes: Swiglu::shapes(&params),
                optional: false,
            };
            catalog.add_held(&Dense, &cut, params, &names)?;
        }
        Ok(Self {
            catalog: Arc::new(catalog),
            cut: Arc::new(cut),
        })
    }

    /// A store of it on `backend`, with room for every expert.
    fn store<B: Backend>(&self, backend: &Arc<B>) -> Result<Store<B, X>> {
        let slots = u32::try_from(self.catalog.keys().count()).unwrap_or(u32::MAX);
        let reader = SourceReader::new(Arc::clone(&self.catalog), Arc::clone(&self.cut));
        OnDemand::new(Arc::clone(backend), slots, reader)
    }
}

/// [`Halves`], at work: the model's device's half here, the other's on a thread that serves it.
pub struct Sharing<B: Backend, X: Experts> {
    here: (Half<X>, Store<B, X>),
    there: Linked<B, Requester>,
    /// How the thread that serves ended.
    served: Mutex<mpsc::Receiver<Result<()>>>,
}

impl<B, E> ExpertProvider<B, E> for Halves<B>
where
    B: MoeCombine + ReadBack + Add,
    E: OwnExperts,
    E::Experts: Experts<Kind = Swiglu, Quant = Dense>,
    <E::Experts as Experts>::By: RunsExperts<B, E::Experts>,
{
    type Settings = ();
    type Started = Self;
    type Running = Sharing<B, E::Experts>;

    fn names(&self, _: &DeviceId, _: usize) -> Names {
        Names {
            own: false,
            others: vec!["halves".into()],
        }
    }

    fn settings(&self, _: &mut Settings, _: &DeviceId) -> settings::Result<()> {
        Ok(())
    }

    fn start(self, _: &mut Start<'_, B>, (): &()) -> BuildResult<Self> {
        Ok(self)
    }

    /// Those that this rank's files have, which are cut of them.
    fn offers(
        _: &mut Self,
        own: &E,
        _: &Arc<ExpertCatalog<E::Experts>>,
        (): &(),
    ) -> BuildResult<Vec<Offer>> {
        Ok(vec![Offer::holding(own.catalog()?.keys())])
    }

    fn assign(
        started: &mut Self,
        catalog: &ExpertCatalog<E::Experts>,
        _: &[Offer],
        (): &(),
    ) -> Result<Owners> {
        let takes = started.takes;
        let layers = catalog.layers().map(|(layer, experts)| {
            let targets = experts.ids().map(|expert| {
                if takes(ExpertKey { layer, expert }) {
                    BOTH
                } else {
                    0
                }
            });
            (layer, targets.collect())
        });
        Ok(layers.collect())
    }

    /// Cuts the experts, and has the other device ready to serve its half before it returns.
    fn run(
        started: Self,
        own: &E,
        backend: &Arc<B>,
        _: &Arc<ExpertCatalog<E::Experts>>,
        _: &Placement,
        (): &(),
    ) -> BuildResult<Self::Running> {
        let catalog = &own.catalog()?;
        let [ours, theirs] = [false, true].map(|second| Half::of(catalog, own.tensors(), second));
        let (ours, theirs) = (ours?, theirs?);
        let store = ours.store(backend)?;

        let beside = Arc::new(started.beside);
        let (their_store, queue) = (theirs.store(&beside)?, beside.new_queue()?);
        let (link, server) = inproc::link();
        let (ended, served) = mpsc::channel();
        thread::spawn(move || {
            let answered = serve(&server, &*beside, &queue, &theirs.catalog, &their_store);
            drop(ended.send(answered.map(drop)));
        });
        Ok(Sharing {
            here: (ours, store),
            there: Linked::new(BTreeMap::from([(BOTH, link)])),
            served: Mutex::new(served),
        })
    }

    fn give_up(_: Self, _: &str) {}
}

/// A share of a layer, of which the other device has its half.
pub struct Halved<'a, B: Backend + ReadBack, X: Experts> {
    of: &'a Sharing<B, X>,
    dtype: DType,
    asked: <Linked<B, Requester> as Provides<B>>::Underway<'a>,
    theirs: B::Buffer,
    /// This device's half, once it is recorded.
    ours: Option<B::Buffer>,
}

impl<B, X> Provides<B> for Sharing<B, X>
where
    B: MoeCombine + ReadBack + Add,
    X: Experts<Kind = Swiglu, Quant = Dense>,
    X::By: RunsExperts<B, X>,
{
    type Underway<'a> = Halved<'a, B, X>;
    type Landed = Never;

    fn placed(&self, _: &Placement) -> Result<BTreeMap<u16, Acknowledged>> {
        Ok(BTreeMap::new())
    }

    fn send(&self, share: &Share<'_, B>, _: &mut B::Buffer) -> Result<Halved<'_, B, X>> {
        let rows = share.activations.rows(share.picks.picks.len());
        let mut theirs = share.backend.alloc_unset(&rows)?;
        let asked = self.there.send(share, &mut theirs)?;
        Ok(Halved {
            of: self,
            dtype: share.activations.dtype,
            asked,
            theirs,
            ours: None,
        })
    }

    fn stop(&self, until: Option<Instant>) -> Result<()> {
        Provides::<B>::stop(&self.there, until)
    }

    fn abort(&self, why: &str) {
        Provides::<B>::abort(&self.there, why);
    }

    /// Ends the link, then waits for the thread that serves it, both by `until`; the link's failure first.
    fn finish(self, until: Option<Instant>) -> Result<()> {
        let closed = self.there.finish(until);
        let served = self.served.into_inner();
        let served = served.unwrap_or_else(PoisonError::into_inner);
        let ended = match until {
            Some(until) => served.recv_timeout(until.saturating_duration_since(Instant::now())),
            None => served.recv().map_err(Into::into),
        };
        closed?;
        ended.unwrap_or(Err(Error::WorkerLost))
    }
}

impl<B, X> Reports<B> for Sharing<B, X>
where
    Self: Provides<B>,
    B: Backend,
    X: Experts,
{
    type Counts = ();

    fn counts(&self) {}
}

impl<B, X> Underway<B> for Halved<'_, B, X>
where
    B: MoeCombine + ReadBack + Add,
    X: Experts<Kind = Swiglu, Quant = Dense>,
    X::By: RunsExperts<B, X>,
{
    fn run_here(
        &mut self,
        share: &Share<'_, B>,
        batch: &mut B::Batch,
        _: &mut B::Buffer,
    ) -> Result<()> {
        // As it was sent, also in a pool, where another target may have this number.
        if share.target != BOTH {
            let target = share.target;
            return Err(Error::contract(SplitError::Target { target }));
        }
        let (half, store) = &self.of.here;
        let records = half.catalog.layer(share.layer)?;
        let experts = needed(store, &(), share.layer, share.picks)?;
        let rows = share.activations.rows(share.picks.picks.len());
        let ours = self.ours.insert(share.backend.alloc_unset(&rows)?);
        X::By::experts(
            share.backend,
            batch,
            records.params(),
            records,
            share.arithmetic,
            share.x,
            experts,
            ours,
        )
    }

    fn receive(self, backend: &B, batch: &mut B::Batch, rows: &mut B::Buffer) -> Result<()> {
        let mut theirs = self.theirs;
        self.asked.receive(backend, batch, &mut theirs)?;
        let ours = self.ours.ok_or(OutOfOrder).map_err(Error::contract)?;
        backend.add(batch, self.dtype, &ours, &theirs, rows)
    }
}

#[cfg(test)]
mod tests {
    use rheon_core::Set;
    use rheon_layers::{ffn::SwigluArithmetic, moe::ByParts};

    use super::*;

    /// The halves of experts of which files lack one in the middle have the numbers of those that they are cut of.
    #[test]
    fn halves_keep_their_experts_numbers() {
        const HIDDEN: usize = 2;
        const INNER: usize = 4;
        let names = LayerNames {
            layer: 5,
            experts: (0..4)
                .map(|n| {
                    ["gate", "up", "down"]
                        .map(|part| format!("{n}.{part}"))
                        .into()
                })
                .collect(),
            shapes: vec![[INNER, HIDDEN], [INNER, HIDDEN], [HIDDEN, INNER]],
            optional: false,
        };
        let mut files = Cut::default();
        for expert in [0_u8, 2, 3] {
            for (name, &shape) in names.experts[usize::from(expert)].iter().zip(&names.shapes) {
                let desc = TensorDesc::new(DType::F32, shape);
                let values = [f32::from(expert); HIDDEN * INNER];
                let bytes = values.iter().flat_map(|value| value.to_le_bytes());
                let tensor = (desc, bytes.collect());
                files.0.insert(format!("{name}.weight"), tensor);
            }
        }
        let params = SwigluParams {
            dtype: DType::F32,
            hidden: HIDDEN,
            intermediate: INNER,
            clamp: None,
            stacked: false,
            arithmetic: SwigluArithmetic::DEFAULT,
        };
        let mut whole = ExpertCatalog::<Set<Swiglu, Dense, ByParts>>::default();
        whole.add_held(&Dense, &files, params, &names).unwrap();

        for second in [false, true] {
            let half = Half::of(&whole, &files, second).unwrap();
            assert!(half.catalog.keys().eq(whole.keys()));
            for key in whole.keys() {
                let matrices = half.catalog.matrices(key).unwrap();
                assert_eq!(matrices, whole.matrices(key).unwrap());
                let gate = half
                    .cut
                    .require(&format!("{}.weight", matrices[0]))
                    .unwrap();
                let value = f32::from(key.expert).to_le_bytes();
                assert!(
                    gate.bytes()
                        .as_chunks()
                        .0
                        .iter()
                        .all(|bytes| *bytes == value)
                );
            }
        }
    }
}
