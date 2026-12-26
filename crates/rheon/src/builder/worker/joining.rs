//! A worker's part in a start: joining the leader, connecting the networks that it says, and closing them.

use std::{
    sync::Arc,
    time::{Duration, Instant},
};

use rheon_cluster::{
    Host, Local,
    description::Host as Described,
    join::{Join, JoinError, Start, Stopping},
};
use rheon_core::{Backend, Error};

use crate::{
    builder::{
        BuildError, BuildResult,
        ending::{failed, within_memory},
        joined::told::{self, Begins, Ends, Says},
        network::{
            Connected, Connecting, Connects, ConnectsOn, Control, Linked, NetworkWork, Networks,
            StartError, Wiring,
        },
        sections::ClusterSettings,
    },
    ranks::SHUTDOWN,
};

/// What a host takes to each start: its kinds of network, `K`, with their settings.
pub struct Part<K: Connects> {
    pub kinds: K,
    pub settings: K::Settings,
    pub cluster: ClusterSettings,
    pub own: Described,
}

/// A start that has begun, whose networks aren't connected yet.
pub struct Begun<K: Connects> {
    start: Start,
    kinds: K,
    settings: K::Settings,
    own: Described,
    networks: Vec<Wiring>,
    until: Instant,
    /// Rows of the longest step.
    pub rows: usize,
}

impl<K: Connects> Part<K> {
    /// That of `host`, as it describes itself.
    pub fn of(
        host: &Host<Local>,
        kinds: K,
        (settings, cluster): (K::Settings, ClusterSettings),
    ) -> BuildResult<Self> {
        let own = host.description().map_err(Error::request)?;
        Ok(Self {
            kinds,
            settings,
            cluster,
            own: own.connecting::<K>(),
        })
    }

    /// Joins by `join`, saying what it `says`, and waits until a start begins, for as long as that takes, or `stopping` was stopped.
    pub fn join(
        &self,
        join: &Join,
        says: &Says,
        stopping: &mut Stopping,
    ) -> Result<Start, JoinError> {
        join.start_while(&self.own, &told::written(says), None, stopping)
    }

    /// Its part in `start`, once it is told that.
    pub fn begun(&self, start: Start) -> Result<Begun<K>, StartError> {
        let until = Instant::now() + Duration::from_secs(self.cluster.connect_s);
        let Begins { networks, rows } = told::heard(&start, Some(until)).map_err(|error| {
            start.abort(&error.to_string());
            StartError::of(error)
        })?;
        Ok(Begun {
            start,
            kinds: self.kinds.clone(),
            settings: self.settings.clone(),
            own: self.own.clone(),
            networks,
            until,
            rows,
        })
    }
}

impl<K: Connects> Begun<K> {
    /// Loses the start for `error`, on every host, and gives what this one fails with: that, unless the start was lost before.
    pub fn fail(self, error: BuildError) -> BuildError {
        let lost = lost_before(&self.start, &error.to_string());
        lost.map_or(error, Into::into)
    }

    /// Connects this host's networks, with links for the device of `backend`, and holds what they keep to the host's memory. Threads at them
    /// hold `work`.
    pub fn connect<B: Backend>(
        self,
        backend: &Arc<B>,
        work: Arc<NetworkWork>,
    ) -> BuildResult<Connected<K::Link, K::Control>>
    where
        K: ConnectsOn<B>,
    {
        let connecting = Connecting::of(self.start, self.kinds, self.settings).as_work(work);
        let connected = connecting.connect(&self.own, self.networks, backend, self.until)?;
        within_memory(&self.own, connected)
    }

    /// Whether anything is asked of this host.
    pub fn is_asked(&self) -> bool {
        self.networks.iter().any(|network| {
            let place = network.hosts.iter().position(|host| *host == self.own.name);
            let mut talks = network.talks.iter();
            talks.any(|talk| Some(talk.serves) == place)
        })
    }

    /// The same, for a host that only passes on what others say.
    pub fn forward(self) -> BuildResult<Networks<K::Control>> {
        let connecting = Connecting::of(self.start, self.kinds, self.settings);
        let networks = connecting.forward(&self.own, self.networks, self.until)?;
        let links = Vec::<Linked<()>>::new();
        let connected = within_memory(&self.own, Connected { networks, links })?;
        Ok(connected.networks)
    }
}

/// Loses `start` for `why`, on every host, unless it was lost before: then it says for what.
pub fn lost_before(start: &Start, why: &str) -> Option<StartError> {
    if start.abort(why) {
        return None;
    }
    start.lost().map(StartError::of)
}

/// Waits until the leader says that the start ends, by `until` if given, then closes `networks`, all of whose links are closed. The start is
/// still to be finished.
pub fn closed<C: Control>(networks: Networks<C>, until: Option<Instant>) -> BuildResult<Start> {
    let Ends = match told::heard(networks.start(), until) {
        Ok(ends) => ends,
        Err(error) => return Err(failed(networks, false, StartError::of(error).into())),
    };
    Ok(networks.close(Instant::now() + SHUTDOWN)?)
}
