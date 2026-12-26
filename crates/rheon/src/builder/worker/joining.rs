//! A worker's part in a start: joining the leader, connecting the networks that it says, and ending with it.

use std::{
    sync::Arc,
    time::{Duration, Instant},
};

use rheon_cluster::{
    Host, Local,
    description::Host as Described,
    join::{Join, Start},
};
use rheon_core::{Backend, Error};

use crate::{
    builder::{
        BuildResult,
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

/// What a host takes to a start: its kinds of network, `K`, with their settings.
pub struct Part<K: Connects> {
    pub kinds: K,
    pub settings: K::Settings,
    pub cluster: ClusterSettings,
    pub own: Described,
}

/// A start that has begun, whose networks aren't connected yet.
pub struct Begun<K: Connects> {
    connecting: Connecting<K>,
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

    /// Joins by `join`, saying what it `says`, and waits for as long as it takes until a start begins and this host is told its part. Threads at
    /// its networks hold `work`.
    pub fn join(
        self,
        join: &Join,
        says: &Says,
        work: Arc<NetworkWork>,
    ) -> Result<Begun<K>, StartError> {
        let start = join.start(&self.own, &told::written(says), None);
        let start = start.map_err(StartError::of)?;

        let until = Instant::now() + Duration::from_secs(self.cluster.connect_s);
        let Begins { networks, rows } = told::heard(&start, Some(until)).map_err(|error| {
            start.abort(&error.to_string());
            StartError::of(error)
        })?;
        Ok(Begun {
            connecting: Connecting::of(start, self.kinds, self.settings).as_work(work),
            own: self.own,
            networks,
            until,
            rows,
        })
    }
}

impl<K: Connects> Begun<K> {
    /// Connects this host's networks, with links for the device of `backend`, and holds what they keep to the host's memory.
    pub fn connect<B: Backend>(
        self,
        backend: &Arc<B>,
    ) -> BuildResult<Connected<K::Link, K::Control>>
    where
        K: ConnectsOn<B>,
    {
        let connecting = self.connecting;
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
        let connecting = self.connecting;
        let networks = connecting.forward(&self.own, self.networks, self.until)?;
        let links = Vec::<Linked<()>>::new();
        let connected = within_memory(&self.own, Connected { networks, links })?;
        Ok(connected.networks)
    }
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

/// Finishes `start` once what this host did for it came to `did`, which it fails with.
pub fn finished<T>(start: Start, did: BuildResult<T>) -> BuildResult<T> {
    let did = match did {
        Ok(did) => did,
        Err(error) if start.abort(&error.to_string()) => return Err(error),
        Err(error) => {
            return Err(start
                .lost()
                .map_or(error, |lost| StartError::of(lost).into()));
        }
    };
    let ended = start.finish(Instant::now() + SHUTDOWN);
    ended.map_err(StartError::of)?;
    Ok(did)
}
