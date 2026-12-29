//! A worker's part in a start: joining the leader, connecting the networks that it says, and closing them.

use std::{
    mem,
    sync::{Arc, OnceLock},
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
        joined::{
            end_of,
            told::{self, Asked, Begins, Ends, Says},
        },
        network::{
            Connected, Connecting, Connects, ConnectsOn, Control, KindError, Limited, Linked,
            NetworkWork, Networks, StartError, Stepwise, Wiring,
        },
    },
    ranks::SHUTDOWN,
};

/// What a host takes to each start: its kinds of network, `K`, among them.
pub struct Part<K: Connects> {
    pub kinds: K,
    /// Within which its networks have to be connected.
    pub connect: Duration,
    pub own: Described,
}

/// A start that has begun, whose networks aren't connected yet.
pub struct Begun<K: Connects> {
    start: Start,
    kinds: K,
    own: Described,
    networks: Vec<Wiring>,
    until: Instant,
    /// What is asked of this host, in the order in which the leader asks. Those over one network have their numbers on its link by this.
    pub asked: Vec<Asked>,
    /// Rows of the longest step.
    pub rows: usize,
}

impl<K: Connects> Part<K> {
    /// That of `host`, as it describes itself.
    pub fn of(host: &Host<Local>, kinds: K, connect: Duration) -> BuildResult<Self> {
        let own = host.description().map_err(Error::request)?;
        Ok(Self {
            kinds,
            connect,
            own: own.connecting::<K>().map_err(Error::request)?,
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
        let until = end_of(self.connect);
        let told = told::heard(&start, Some(until)).map_err(|error| {
            start.abort(&error.to_string());
            StartError::of(error)
        })?;
        let Begins {
            networks,
            rows,
            mut asks,
        } = told;
        asks.retain(|asked| asked.host == self.own.name);
        Ok(Begun {
            start,
            kinds: self.kinds.clone(),
            own: self.own.clone(),
            networks,
            until,
            asked: asks,
            rows,
        })
    }
}

impl<K: Connects> Begun<K> {
    /// This host, as it describes itself.
    pub const fn own(&self) -> &Described {
        &self.own
    }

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
        let connecting = Connecting::of(self.start, self.kinds).as_work(work);
        let connected = connecting.connect(&self.own, self.networks, backend, self.until)?;
        within_memory(&self.own, connected)
    }

    /// Takes this host's networks, which are to be connected in this order, as every host does.
    pub fn take_networks(&mut self) -> Vec<Wiring> {
        let own = |wiring: &Wiring| wiring.hosts.contains(&self.own.name);
        mem::take(&mut self.networks)
            .into_iter()
            .filter(own)
            .collect()
    }

    /// What `over` gives of the networks that it connects one at a time, and the start, whose networks are closed. Threads at them hold `work`. `over`
    /// has let go of every link once it returns.
    pub fn over_steps<T>(
        self,
        work: Arc<NetworkWork>,
        over: impl FnOnce(Stepwise<'_, K>, &Loss<'_, K::Control>) -> BuildResult<T>,
    ) -> BuildResult<(Start, T)> {
        let connecting = Connecting::of(self.start, self.kinds).as_work(work);
        let (networks, (is_own, served)) = connecting.stepwise(&self.own, self.until, |steps| {
            let loss = Loss::over(steps.networks());
            let served = over(steps, &loss);
            (loss.ended(&served), served)
        })?;
        settled(networks, is_own, served)
    }

    /// The same as [`connect`](Self::connect), for a host that only passes on what others say, and needs no device.
    pub fn forward(self) -> BuildResult<Networks<K::Control>> {
        let connecting = Connecting::of(self.start, self.kinds);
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

/// What a session is lost for on this host: the first failure that is told, which every other host hears before this one lets go of anything.
pub struct Loss<'a, C: Control> {
    networks: &'a Networks<C>,
    /// Whether the start was lost for that, once anything was told.
    own: OnceLock<bool>,
}

impl<'a, C: Control> Loss<'a, C> {
    /// Nothing yet, of a session over `networks`.
    pub const fn over(networks: &'a Networks<C>) -> Self {
        Self {
            networks,
            own: OnceLock::new(),
        }
    }

    /// Tells what stops this host from connecting its networks, unless something was told before, and aborts them: then nobody waits for one.
    pub fn abort(&self, why: &str) -> bool {
        let first = self.tell(why, false);
        self.networks.abort(why);
        first
    }

    /// Tells what `served` failed with, if it did and nothing was told before, and gives whether the start was lost for what was told here.
    fn ended<T>(self, served: &BuildResult<T>) -> bool {
        if let Err(error) = served {
            self.tell(&error.to_string(), error.is_lost());
        }
        self.own.into_inner().unwrap_or_default()
    }

    /// Loses the start for `why`, which is that of a link that was lost if `of_link`, unless something was told before; and whether nothing was.
    pub fn tell(&self, why: &str, of_link: bool) -> bool {
        let mut first = false;
        self.own.get_or_init(|| {
            first = true;
            self.networks.lose(why, of_link)
        });
        first
    }
}

/// What `over` gives of the one link that is `connected`, over which the leader alone asks this host, and the start, whose networks are
/// closed.
pub fn over_one_link<L, C: Control, T>(
    connected: Connected<L, C>,
    over: impl FnOnce(Limited<L>, &Loss<'_, C>) -> BuildResult<T>,
) -> BuildResult<(Start, T)> {
    let Connected {
        networks,
        mut links,
    } = connected;
    let loss = Loss::over(&networks);
    let served = match (links.pop(), links.is_empty()) {
        (
            Some(Linked {
                link, asks: false, ..
            }),
            true,
        ) => over(link, &loss),
        (link, _) => {
            drop((link, links));
            Err(Error::contract(KindError::Talks).into())
        }
    };
    let is_own = loss.ended(&served);
    settled(networks, is_own, served)
}

/// `served` over `networks`, all of whose links are closed or dropped, and the start, once the networks are closed. If serving failed, that is the start's
/// loss if it `is_own`.
fn settled<C: Control, T>(
    networks: Networks<C>,
    is_own: bool,
    served: BuildResult<T>,
) -> BuildResult<(Start, T)> {
    match served {
        Ok(did) => Ok((closed(networks, Some(Instant::now() + SHUTDOWN))?, did)),
        Err(error) => Err(failed(networks, is_own, error)),
    }
}
