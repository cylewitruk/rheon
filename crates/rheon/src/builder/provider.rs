//! What provides a model's experts, for the builder's [`provided_by`](super::ExpertChoices::provided_by): an [`ExpertProvider`]. Unless
//! told otherwise the model's own device runs them all ([`OwnDevice`]); with [`LinkedExperts`] other ranks run some.
//!
//! The model's device keeps a part of its own whatever provides the rest: its experts come from the store that
//! [`cached_in`](super::ExpertChoices::cached_in) chose, guessed by what [`guessed_by`](super::ExpertChoices::guessed_by) did.

use std::{
    collections::BTreeMap,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

use rheon_core::{Backend, Error, ExpertCatalog, Experts, ReadBack, Result, TensorSource};
use rheon_parallel_expert::{self as parallel, Exchange, Linked, Placement, Provides};
use rheon_settings::Sections;
use rheon_transport::Requests;
use serde_json::{Map, Value};

use super::{
    BuildError, BuildResult, Merged,
    link::{MakeLink, MakeLinks, MakeRequesting, Requesting},
    placement::{AssignExperts, Held, HelperShare, Owners},
};
use crate::ranks::{RankError, SHUTDOWN};

/// A model's experts, as the files of the rank that runs the model have them.
pub trait OwnExperts {
    /// The experts.
    type Experts: Experts;

    /// The catalog of those that the files describe, with gaps for the others.
    fn catalog(&self) -> Result<ExpertCatalog<Self::Experts>>;

    /// Their tensors, by the names that the catalog has.
    fn tensors(&self) -> &impl TensorSource;
}

/// Experts whose model ranks can compare, so that several may run one model.
#[diagnostic::on_unimplemented(
    message = "ranks of this model can't tell each other which model they run",
    note = "a family's model implements `rheon::family::Told`; a model composed in code is of choices that are each compared (`ComparedChoices`)"
)]
pub trait SharedExperts: OwnExperts {
    /// The catalog of every expert, those that these files lack described by the ranks that `links` lead to, by number, and what each of
    /// them has. Each has to run the same model: what differs is named.
    fn agreed<L: Requests>(&self, links: &BTreeMap<u16, L>) -> BuildResult<Merged<Self::Experts>>;
}

/// What makes the provider of a model's experts, `E`, to backend `B`.
///
/// It is made in steps, as the builder comes to know what each needs. Its *targets* are what experts can be given to, numbered from 1:
/// target 0 is the model's own device, which is always there. If the builder fails between two steps, it gives the provider up; a step that fails
/// ends what the ones before it started.
#[diagnostic::on_unimplemented(
    message = "`{Self}` doesn't provide this model's experts on the backend `{B}`",
    label = "chosen with `provided_by`",
    note = "what provides experts implements `rheon::builder::provider::ExpertProvider`, as `LinkedExperts` does for a model that ranks can compare"
)]
pub trait ExpertProvider<B: Backend, E: OwnExperts>: Sized {
    /// What it reads of the settings.
    type Settings: Sections;
    /// It, started, before it is known who runs which expert.
    type Started;
    /// It, at work.
    type Running: Reports<B>;

    /// Fails if it can't work whatever the model and the settings are: asked before anything is read or made. By default it can.
    fn check(&self) -> BuildResult<()> {
        Ok(())
    }

    /// Starts it, once `backend`, which the model runs on, is prepared, and before the model's files are read: so that files that can't be
    /// read let whoever waits elsewhere go.
    fn start(self, backend: &Arc<B>, settings: &Self::Settings) -> BuildResult<Self::Started>;

    /// Says what each of its targets holds of the model's experts, and gives the catalog of every expert, `own` being what this rank's
    /// files say of them. An expert that only another target's files describe is described by those.
    fn targets(started: &mut Self::Started, own: &E) -> BuildResult<Targets<E::Experts>>;

    /// Assigns every expert of `catalog` to one of the targets that `held` lists, each with what it holds, the model's own device first.
    fn assign(
        started: &mut Self::Started,
        catalog: &ExpertCatalog<E::Experts>,
        held: &[Held],
        settings: &Self::Settings,
    ) -> Result<Owners>;

    /// Sets it to work for `backend`, each expert of `catalog` run where `placement` says, `own` being what this rank's files say of them. It
    /// is told once more when the model's engine is made ([`Provides::placed`]).
    fn run(
        started: Self::Started,
        own: &E,
        backend: &Arc<B>,
        catalog: &Arc<ExpertCatalog<E::Experts>>,
        placement: &Placement,
    ) -> BuildResult<Self::Running>;

    /// Ends it for `why`, before it ran: whoever waits for it elsewhere is let go of at once.
    fn give_up(started: Self::Started, why: &str);
}

/// The model's own device runs every expert: it has no other target.
#[derive(Clone, Copy, Debug, Default)]
pub struct OwnDevice;

impl<B: Backend, E: OwnExperts> ExpertProvider<B, E> for OwnDevice {
    type Settings = ();
    type Started = ();
    type Running = ();

    fn start(self, _: &Arc<B>, (): &()) -> BuildResult<()> {
        Ok(())
    }

    fn targets((): &mut (), own: &E) -> BuildResult<Targets<E::Experts>> {
        Ok(Targets {
            catalog: own.catalog()?,
            held: Vec::new(),
        })
    }

    fn assign(
        (): &mut (),
        catalog: &ExpertCatalog<E::Experts>,
        _: &[Held],
        (): &(),
    ) -> Result<Owners> {
        let layers = catalog.layers();
        Ok(layers
            .map(|(layer, experts)| (layer, vec![0; experts.count()]))
            .collect())
    }

    fn run(
        (): (),
        _: &E,
        _: &Arc<B>,
        _: &Arc<ExpertCatalog<E::Experts>>,
        _: &Placement,
    ) -> BuildResult<()> {
        Ok(())
    }

    fn give_up((): (), _: &str) {}
}

/// A provider at work, and what a report says of it.
pub trait Reports<B: Backend>: Provides<B> {
    /// What it counts, which outlives it.
    type Counts;

    /// Its counts, which go on as it does.
    fn counts(&self) -> Self::Counts;

    /// `counts`, for a report, once it has ended.
    fn report(counts: &Self::Counts) -> Map<String, Value> {
        let _ = counts;
        Map::new()
    }
}

/// Nobody asked: none was copied.
impl<B: Backend> Reports<B> for () {
    type Counts = ();

    fn counts(&self) {}

    fn report((): &()) -> Map<String, Value> {
        link_report([], 0)
    }
}

/// What a provider's targets hold of a model's experts, and every expert's description.
pub struct Targets<X: Experts> {
    /// Every expert that some target, or the model's own device, has.
    pub catalog: ExpertCatalog<X>,
    /// What each target holds, target 1 first.
    pub held: Vec<Held>,
}

/// Experts that other ranks run, asked over links: target `n` is the rank that link `n` leads to, counted from 1. `L` makes a link, and
/// `P` assigns experts to ranks.
pub struct LinkedExperts<L, P = HelperShare> {
    links: Vec<L>,
    placed: P,
}

impl<L: MakeLink> LinkedExperts<L> {
    /// Over a link to each rank that serves experts: `links` is what makes one once the backend is prepared ([`MakeRequesting`]), or an
    /// array or a [`Vec`] of such, whose ranks are numbered in its order.
    pub fn over(links: impl MakeLinks<Each = L>) -> Self {
        Self {
            links: links.each(),
            placed: HelperShare,
        }
    }
}

impl<L, P> LinkedExperts<L, P> {
    /// Each expert runs on the rank that `strategy` says ([`AssignExperts`]).
    pub fn placed_by<N>(self, strategy: N) -> LinkedExperts<L, N> {
        LinkedExperts {
            links: self.links,
            placed: strategy,
        }
    }
}

/// The experts of ranks over links `L`, at work.
pub type LinkedTo<B, L> = Linked<B, L, <L as Requesting<B>>::Exchange>;

/// Ranks that are linked.
pub struct LinkedRanks<B: Backend, L: Requesting<B>, P> {
    provider: LinkedTo<B, L>,
    /// Until it has assigned the experts.
    placed: Option<P>,
}

impl<B, E, L, P> ExpertProvider<B, E> for LinkedExperts<L, P>
where
    B: Backend + ReadBack,
    E: SharedExperts,
    L: MakeRequesting<B>,
    P: AssignExperts,
{
    type Settings = (L::Settings, P::Settings);
    type Started = LinkedRanks<B, L::Link, P>;
    type Running = LinkedTo<B, L::Link>;

    fn check(&self) -> BuildResult<()> {
        if self.links.is_empty() {
            return Err(BuildError::NoLinks);
        }
        Ok(())
    }

    /// Connects every link. If one fails, those linked before it are let go of.
    fn start(self, backend: &Arc<B>, (linking, _): &Self::Settings) -> BuildResult<Self::Started> {
        let mut linked = BTreeMap::new();
        for (rank, link) in (1..).zip(self.links) {
            match link.requesting(backend, linking) {
                Ok(link) => drop(linked.insert(rank, link)),
                Err(error) => {
                    let error = parallel::of_rank(usize::from(rank), "connect", error);
                    give_up(over::<B, L::Link>(linked), &error.to_string());
                    return Err(error.into());
                }
            }
        }
        Ok(LinkedRanks {
            provider: over(linked),
            placed: Some(self.placed),
        })
    }

    /// Agrees with each rank that it runs the same model, and hears what it has.
    fn targets(started: &mut Self::Started, own: &E) -> BuildResult<Targets<E::Experts>> {
        let (catalog, others) = own.agreed(&started.provider.links())?;
        let held = others.values().map(|has| has.held().collect());
        Ok(Targets {
            catalog,
            held: held.collect(),
        })
    }

    fn assign(
        started: &mut Self::Started,
        catalog: &ExpertCatalog<E::Experts>,
        held: &[Held],
        (_, placing): &Self::Settings,
    ) -> Result<Owners> {
        let placed = started.placed.take();
        let placed = placed.ok_or_else(|| Error::contract(RankError::Repeated))?;
        placed.assign(catalog, held, placing)
    }

    /// The ranks are told once the engine is made: until then a failure lets them go before they load anything.
    fn run(
        started: Self::Started,
        _: &E,
        _: &Arc<B>,
        _: &Arc<ExpertCatalog<E::Experts>>,
        _: &Placement,
    ) -> BuildResult<Self::Running> {
        Ok(started.provider)
    }

    fn give_up(started: Self::Started, why: &str) {
        give_up(started.provider, why);
    }
}

/// The provider over `links`, by the number of the rank that each leads to.
fn over<B: Backend, L: Requesting<B>>(links: BTreeMap<u16, L>) -> LinkedTo<B, L> {
    Linked::exchanging(links).closing(L::close)
}

/// Lets every rank of `provider` go for `why`, and closes its links.
fn give_up<B: Backend, P: Provides<B>>(provider: P, why: &str) {
    parallel::give_up(Arc::new(provider), why, SHUTDOWN);
}

/// How exchanges with other ranks went.
pub struct LinkCounts<C> {
    /// What each link that counts its exchanges counts, by the rank it leads to.
    pub ranks: BTreeMap<u16, Arc<C>>,
    /// Exchanges that could have landed, but were copied as another rank's of the same layer landed.
    pub copied_by_policy: Arc<AtomicU64>,
}

impl<B, L, M> Reports<B> for Linked<B, L, M>
where
    B: Backend + ReadBack,
    L: Requesting<B>,
    M: Exchange<B, L>,
{
    type Counts = LinkCounts<L::Counts>;

    fn counts(&self) -> LinkCounts<L::Counts> {
        let ranks = self.links().into_iter();
        LinkCounts {
            ranks: ranks
                .filter_map(|(rank, link)| Some((rank, link.counts()?)))
                .collect(),
            copied_by_policy: self.copied_by_policy(),
        }
    }

    /// One link's counts beside the pass's own, several links' under `ranks`, by the rank each leads to.
    fn report(counts: &LinkCounts<L::Counts>) -> Map<String, Value> {
        let ranks =
            (counts.ranks.iter()).map(|(rank, counts)| (rank.to_string(), L::report(counts)));
        link_report(ranks, counts.copied_by_policy.load(Ordering::Relaxed))
    }
}

/// A report of exchanges: what `ranks` say of each rank's, and how many were `copied` as another rank's landed.
fn link_report(
    ranks: impl IntoIterator<Item = (String, Value)>,
    copied: u64,
) -> Map<String, Value> {
    let mut ranks: Vec<_> = ranks.into_iter().collect();
    let mut report = match (ranks.len(), ranks.pop()) {
        (1, Some((_, Value::Object(only)))) => only,
        (2.., last) => {
            ranks.extend(last);
            let ranks: Map<_, _> = ranks.into_iter().collect();
            Map::from_iter([("ranks".to_owned(), ranks.into())])
        }
        _ => Map::new(),
    };
    report.insert("copied_by_policy".into(), copied.into());
    report
}
