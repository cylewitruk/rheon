//! Experts that a device of another host runs, which has joined the engine: the [device](RemoteDevice) itself provides them.

use std::{collections::BTreeMap, sync::Arc, time::Instant};

use rheon_cluster::{DeviceId, RemoteDevice};
use rheon_core::{Backend, Error, ExpertCatalog, ExpertKey, ReadBack, Result};
use rheon_parallel_expert::{
    self as parallel, Acknowledged, Linked, Offer, Placement, Provides, Share,
};
use rheon_settings::{self as settings, Sections as _, Settings};
use serde_json::{Map, Value, json};

use super::{
    BuildError, BuildResult,
    joined::called,
    link::Requesting,
    network::Limited,
    placement::{AssignExperts as _, HelperShare, Owners},
    provider::{
        self, Asks, ExpertProvider, JoinedExperts, LinkCounts, LinkedTo, Names, Reports, Room,
        Start,
    },
    sections::PlacementSettings,
};
use crate::ranks::{RankError, SHUTDOWN};

/// The service that runs a model's experts for another host ([`ServedExperts`](super::ServedExperts)).
pub const EXPERTS: &str = "experts";

/// The one target, as the provider numbers it.
const THERE: u16 = 1;

/// A device of another host that failed at something as the engine was built.
#[derive(Clone, Debug, thiserror::Error)]
#[error("device {device}: {operation}: {source}")]
pub struct AskedError {
    /// What settings call it.
    pub device: String,
    /// What it was asked.
    pub operation: &'static str,
    /// Why it failed.
    pub source: Arc<Error>,
}

/// `error`, which the device `device` failed with, by its name rather than by its number, which is this provider's own.
fn of_device(device: &str, error: Error) -> Error {
    let (operation, source) = match error {
        Error::Rank {
            operation, source, ..
        } => (operation, *source),
        other => return other,
    };
    Error::request(AskedError {
        device: device.to_owned(),
        operation,
        source: Arc::new(source),
    })
}

/// A device of another host that is asked for experts, over a link `L` once it has one.
pub struct RemoteStarted<B: Backend, L: Requesting<B>> {
    asked: Asks,
    /// The device that the model runs on.
    model: DeviceId,
    link: Option<(LinkedTo<B, Limited<L>>, String)>,
}

impl<B: Backend, L: Requesting<B>> RemoteStarted<B, L> {
    /// Its link.
    fn link(&self) -> Result<Arc<Limited<L>>> {
        let links = self.link.as_ref().map(|(linked, _)| linked.links());
        let link = links.and_then(|mut links| links.remove(&THERE));
        link.ok_or_else(|| Error::contract(RankError::Stopped))
    }
}

/// A device of another host at work.
pub struct Asked<B: Backend, L: Requesting<B>> {
    linked: LinkedTo<B, Limited<L>>,
    called: String,
    network: String,
    runs: Runs,
}

/// The experts that a device runs, by layer.
type Runs = Vec<(u16, Vec<u16>)>;

impl<B, E> ExpertProvider<B, E> for &RemoteDevice
where
    B: Backend + ReadBack,
    E: JoinedExperts<B>,
{
    type Settings = PlacementSettings;
    type Started = RemoteStarted<B, E::Link>;
    type Running = Asked<B, E::Link>;

    fn asks(&self) -> Vec<Asks> {
        vec![Asks {
            device: (*self).clone(),
            service: EXPERTS,
        }]
    }

    fn names(&self, _: &DeviceId, _: usize) -> Names {
        let asked = ExpertProvider::<B, E>::asks(self);
        Names {
            own: false,
            others: asked.iter().map(called).collect(),
        }
    }

    fn settings(&self, settings: &mut Settings, _: &DeviceId) -> settings::Result<Self::Settings> {
        PlacementSettings::read(settings)
    }

    fn start(self, on: &mut Start<'_, B>, _: &Self::Settings) -> BuildResult<Self::Started> {
        Ok(RemoteStarted {
            asked: Asks {
                device: self.clone(),
                service: EXPERTS,
            },
            model: on.device.clone(),
            link: None,
        })
    }

    /// Takes its link, now that its host has joined, and agrees with it that both run the same model.
    fn describe(
        started: &mut Self::Started,
        own: &E,
        _: &Self::Settings,
    ) -> BuildResult<ExpertCatalog<E::Experts>> {
        let link = own.link(&started.asked)?;
        let network = link.network().to_owned();
        let links = BTreeMap::from([(THERE, link)]);
        let linked = Linked::exchanging(links).closing(Limited::<E::Link>::close);
        let (linked, _) = started.link.insert((linked, network));
        match own.agreed(&linked.links()) {
            Ok((catalog, _)) => Ok(catalog),
            Err(BuildError::Rank(error)) => Err(of_device(&called(&started.asked), error).into()),
            Err(other) => Err(other),
        }
    }

    /// All that it could run.
    fn offers(
        started: &mut Self::Started,
        _: &E,
        _: &Arc<ExpertCatalog<E::Experts>>,
        _: &Self::Settings,
    ) -> BuildResult<Vec<Offer>> {
        let link = started.link()?;
        let offered = parallel::offered(&*link)
            .map_err(|error| parallel::of_rank(usize::from(THERE), "list what it can run", error))
            .map_err(|error| of_device(&called(&started.asked), error))?;
        Ok(vec![offered.offer()])
    }

    /// As [`HelperShare`] does, which a pool's rule takes the place of.
    fn assign(
        _: &mut Self::Started,
        catalog: &ExpertCatalog<E::Experts>,
        offers: &[Offer],
        settings: &Self::Settings,
    ) -> Result<Owners> {
        HelperShare.assign(catalog, offers, settings)
    }

    /// The rows that go there and come back, on this host. Fails if its network doesn't carry them, or what it is told first.
    fn rooms(
        started: &Self::Started,
        own: &E,
        catalog: &ExpertCatalog<E::Experts>,
        placement: &Placement,
        (_, rows): (&Self::Settings, usize),
    ) -> Result<Vec<Room>> {
        let owned: Vec<ExpertKey> = placement.keys_of(THERE).collect();
        let most = provider::exchanged(own, catalog, owned, rows)?;
        let link = started.link()?;
        link.carries([most.request, most.reply])?;
        link.carries(parallel::told_lengths(placement, THERE))?;
        Ok(vec![Room {
            called: called(&started.asked),
            copies: most.both,
            results: most.reply,
            ..Room::of_store(&started.model, [0, 0], None)
        }])
    }

    /// It is told once the engine is made.
    fn run(
        started: Self::Started,
        _: &E,
        _: &Arc<B>,
        _: &Arc<ExpertCatalog<E::Experts>>,
        placement: &Placement,
        _: &Self::Settings,
    ) -> BuildResult<Self::Running> {
        let RemoteStarted { asked, link, .. } = started;
        let (linked, network) = link.ok_or_else(|| Error::contract(RankError::Stopped))?;
        let owned: Vec<ExpertKey> = placement.keys_of(THERE).collect();
        let runs = (owned.chunk_by(|a, b| a.layer == b.layer))
            .map(|keys| (keys[0].layer, keys.iter().map(|key| key.expert).collect()));
        Ok(Asked {
            linked,
            called: called(&asked),
            network,
            runs: runs.collect(),
        })
    }

    fn give_up(started: Self::Started, why: &str) {
        if let Some((linked, _)) = started.link {
            parallel::give_up(Arc::new(linked), why, SHUTDOWN);
        }
    }
}

impl<B: Backend + ReadBack, L: Requesting<B>> Provides<B> for Asked<B, L> {
    type Underway<'a> = <LinkedTo<B, Limited<L>> as Provides<B>>::Underway<'a>;
    type Landed = <LinkedTo<B, Limited<L>> as Provides<B>>::Landed;

    fn placed(&self, placement: &Placement) -> Result<BTreeMap<u16, Acknowledged>> {
        let placed = self.linked.placed(placement);
        placed.map_err(|error| of_device(&self.called, error))
    }

    fn land(&self, share: &Share<'_, B>, first: bool) -> Result<Option<Self::Landed>> {
        self.linked.land(share, first)
    }

    fn send(&self, share: &Share<'_, B>, rows: &mut B::Buffer) -> Result<Self::Underway<'_>> {
        self.linked.send(share, rows)
    }

    fn stop(&self, until: Option<Instant>) -> Result<()> {
        self.linked.stop(until)
    }

    fn abort(&self, why: &str) {
        self.linked.abort(why);
    }

    fn finish(self, until: Option<Instant>) -> Result<()> {
        self.linked.finish(until)
    }
}

/// What an [asked](Asked) device runs, over which network it was asked, and what its link carried.
pub struct AskedCounts<C> {
    called: String,
    network: String,
    runs: Runs,
    link: LinkCounts<C>,
}

/// By the device's name.
impl<B: Backend + ReadBack, L: Requesting<B>> Reports<B> for Asked<B, L> {
    type Counts = AskedCounts<L::Counts>;

    fn counts(&self) -> Self::Counts {
        AskedCounts {
            called: self.called.clone(),
            network: self.network.clone(),
            runs: self.runs.clone(),
            link: self.linked.counts(),
        }
    }

    fn report(counts: &Self::Counts) -> Map<String, Value> {
        let mut report = <LinkedTo<B, Limited<L>> as Reports<B>>::report(&counts.link);
        report.insert("network".into(), counts.network.clone().into());
        report.insert("runs_layer_experts".into(), json!(counts.runs));
        Map::from_iter([(counts.called.clone(), report.into())])
    }
}
