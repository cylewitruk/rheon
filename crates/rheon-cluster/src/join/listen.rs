//! The leader's side of joining.

use std::{
    collections::BTreeMap,
    hash::{BuildHasher as _, RandomState},
    iter, mem,
    net::TcpListener,
    sync::Arc,
    time::Instant,
};

use serde_json::Value;

use crate::{Host, Remote, Topology, description};

use super::{
    JoinError, Result, Start,
    connection::LAST,
    door, start,
    state::{Patience, Shared, State, say_last},
    wire::{Message, Place, Starts},
};

/// Where other hosts join the one that leads.
///
/// ```no_run
/// use std::time::{Duration, Instant};
///
/// use rheon_cluster::join::Listen;
/// use rheon_cluster::Host;
///
/// let desk = Host::local("desk");
/// let until = Instant::now() + Duration::from_secs(300);
/// let leading = Listen::tcp("0.0.0.0:7000").gather(desk.description()?, ["shelf"], until)?;
/// println!("{} hosts", leading.topology.hosts.len());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug)]
pub struct Listen {
    at: At,
    also: Vec<String>,
    patience: Patience,
}

#[derive(Debug)]
enum At {
    /// An address to listen at once it is needed.
    Address(String),
    Bound(TcpListener),
}

impl Listen {
    /// At `address`, such as `0.0.0.0:7000`: at every address of this host, port 7000.
    pub fn tcp(address: impl Into<String>) -> Self {
        Self::at(At::Address(address.into()))
    }

    /// With `listener`, which is bound already: at a port that the system gave it, say.
    pub fn on(listener: TcpListener) -> Self {
        Self::at(At::Bound(listener))
    }

    fn at(at: At) -> Self {
        Self {
            at,
            also: Vec::new(),
            patience: Patience::default(),
        }
    }

    /// Waits for `hosts` too, which nobody else names: one that only passes messages on behind a switch, or one whose cable only it describes.
    #[must_use]
    pub fn and_by<'a>(mut self, hosts: impl IntoIterator<Item = &'a Host<Remote>>) -> Self {
        self.also.extend(hosts.into_iter().map(Host::name));
        self
    }

    /// With `patience`, which every host of the start has to have.
    #[must_use]
    pub const fn patience(mut self, patience: Patience) -> Self {
        self.patience = patience;
        self
    }

    /// Waits until every host is there that `own`, this one's description, leads to, that `needed` names, or that one of those leads to, and
    /// begins a start with them. Others that came are let go of, and told so. Fails if one isn't there by `until`, naming it.
    pub fn gather<N: Into<String>>(
        self,
        own: description::Host,
        needed: impl IntoIterator<Item = N>,
        until: Instant,
    ) -> Result<Leading> {
        let (listener, at) = match self.at {
            At::Bound(listener) => (Ok(listener), String::new()),
            At::Address(at) => (TcpListener::bind(&at), at),
        };
        let shared = Shared::new(own.name.clone(), self.patience);
        let kept = listener.and_then(|listener| door::keep(listener, Arc::clone(&shared), true));
        kept.map_err(|source| JoinError::Listen {
            at,
            source: Arc::new(source),
        })?;

        let mut names = self.also;
        names.extend(needed.into_iter().map(Into::into));
        let gathered = gathered(&shared, own, &names, until);
        gathered.inspect_err(|error| {
            // Whoever came hears it, and waits for the next.
            shared.fail(error.clone(), None);
            shared.end();
        })
    }
}

/// A start, on the host that leads it.
pub struct Leading {
    /// The start.
    pub start: Start,
    /// Its hosts as they describe themselves, this one first, then the others by name.
    pub topology: Topology,
    /// What else each other host said of itself as it joined, by name.
    pub says: BTreeMap<String, Value>,
}

/// Waits for whom `own` and `names` need, closes the set, and tells each.
fn gathered(
    shared: &Arc<Shared>,
    own: description::Host,
    names: &[String],
    until: Instant,
) -> Result<Leading> {
    let mut state = shared.lock();
    let (topology, unneeded) = loop {
        let topology = here(&state, &own);
        let gathered = topology.gathered(names.iter().map(String::as_str))?;
        if gathered.missing.is_empty() {
            break (topology, gathered.unneeded);
        }
        state = (shared.wait(state, Some(until))).ok_or(JoinError::Missing(gathered.missing))?;
    };

    // Nobody joins from here on.
    let let_go: Vec<_> = (unneeded.iter())
        .filter_map(|name| state.peers.remove(name))
        .collect();
    let others = state.peers.iter();
    let others = others.map(|(name, peer)| Place {
        name: name.clone(),
        at: peer.joined.as_ref().map(|joined| joined.at),
    });
    let first = Place {
        name: own.name,
        at: None,
    };
    let starts = Starts {
        number: drawn(),
        hosts: iter::once(first).chain(others).collect(),
    };
    state.start = Some(starts.clone());
    let says = (state.peers.iter_mut()).filter_map(|(name, peer)| {
        let joined = peer.joined.as_mut()?;
        Some((name.clone(), mem::take(&mut joined.says)))
    });
    let says = says.collect();
    let told: Vec<_> = (state.peers.iter())
        .map(|(name, peer)| (name.clone(), Arc::clone(&peer.connection)))
        .collect();
    drop(state);
    shared.changed();

    // They are all there, so this takes no time, but for one that has gone: it has at least as long as the last that is said.
    let soon = until.max(Instant::now() + LAST);
    let let_go: Vec<_> = let_go.into_iter().map(|peer| peer.connection).collect();
    let why = "nobody in this start needs it".to_owned();
    say_last(&let_go, &Message::Refuses(why));
    let start = start::begun(Arc::clone(shared));
    for (host, connection) in told {
        if let Err(source) = connection.say_by(&Message::Starts(starts.clone()), soon) {
            let source = Arc::new(source);
            let gone = JoinError::Gone {
                host: host.clone(),
                source,
            };
            // The others hear which it was, as they do of any that goes from here on.
            shared.fail(gone, Some(&host));
        }
    }
    start.lost().map_or(Ok(()), Err)?;
    let hosts = topology.hosts.into_iter();
    let hosts = hosts
        .filter(|host| !unneeded.contains(&host.name))
        .collect();
    Ok(Leading {
        start,
        topology: Topology { hosts },
        says,
    })
}

/// The hosts that are there, `own` first, then by name.
fn here(state: &State, own: &description::Host) -> Topology {
    let joined = state.peers.values().filter_map(|peer| peer.joined.as_ref());
    let others = joined.map(|joined| joined.host.clone());
    Topology {
        hosts: iter::once(own.clone()).chain(others).collect(),
    }
}

/// A number that no other start has, as far as chance goes: 64 random bits.
fn drawn() -> u64 {
    // Its keys are drawn from the system's randomness.
    RandomState::new().hash_one(())
}

#[cfg(test)]
mod tests {
    use std::{
        assert_matches,
        net::{SocketAddr, TcpStream},
    };

    use super::*;
    use crate::join::{
        connection::Connection,
        state::{Joined, Peer},
        wire,
    };

    /// A host that has joined `shared`, whom nobody hears: its own end of the connection.
    fn joined(shared: &Shared, name: &str) -> TcpStream {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let there = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (here, _) = listener.accept().unwrap();
        let connection = Connection::new(&here, shared.patience).unwrap();
        let host = description::Host {
            name: name.to_owned(),
            ..description::Host::default()
        };
        let joined = Joined {
            host,
            says: Value::Null,
            at: SocketAddr::from(([127, 0, 0, 1], 1)),
        };
        let peer = Peer::new(connection, Some(joined));
        shared.lock().peers.insert(name.to_owned(), peer);
        there
    }

    /// One that has gone as the start is told, which nobody has noticed: the start fails for that, on the leader and on those that were told.
    #[test]
    fn a_host_that_goes_as_the_start_begins_is_why_it_fails() {
        let shared = Shared::new("desk".to_owned(), Patience::default());
        let mut first = joined(&shared, "attic");
        let gone = joined(&shared, "shelf");
        shared.lock().peers["shelf"].connection.close();
        drop(gone);

        let own = description::Host {
            name: "desk".to_owned(),
            ..description::Host::default()
        };
        let names = ["attic", "shelf"].map(String::from);
        let until = Instant::now() + Patience::default().silent;
        let failed = gathered(&shared, own, &names, until).map(drop);
        assert_matches!(failed, Err(JoinError::Gone { host, .. }) if host == "shelf");
        assert_matches!(wire::read(&mut first), Ok(Message::Starts(_)));
        assert_matches!(wire::read(&mut first), Ok(Message::Fails { host, .. }) if host == "shelf");
        shared.end();
    }
}
