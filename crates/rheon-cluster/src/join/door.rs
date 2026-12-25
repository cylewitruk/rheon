//! Where a host is joined, or met: a listener, and a thread that greets whoever comes.

use std::{
    io,
    net::{Shutdown, SocketAddr, TcpListener, TcpStream},
    sync::{Arc, PoisonError},
    thread,
    time::{Duration, Instant},
};

use super::{
    connection::{Connection, LAST},
    meet,
    state::{Joined, Peer, Shared},
    wire::{self, Joins, Message, Within},
};

/// How often it looks whether somebody has come.
const LOOKS: Duration = Duration::from_millis(5);

/// Greets whoever comes to `listener`, each on a thread of its own, until `shared` says that nobody is met any more. Others join here if this
/// host `leads`.
pub fn keep(listener: TcpListener, shared: Arc<Shared>, leads: bool) -> io::Result<()> {
    listener.set_nonblocking(true)?;
    let door = thread::Builder::new().name("rheon-join door".into());
    let kept = Arc::clone(&shared);
    let door = door.spawn(move || {
        loop {
            let state = shared.lock();
            if state.shut {
                return;
            }
            match listener.accept() {
                Ok((stream, from)) => {
                    drop(state);
                    let shared = Arc::clone(&shared);
                    let greeter = thread::Builder::new().name("rheon-join greeter".into());
                    // One that can't be greeted hears that its connection has ended.
                    drop(greeter.spawn(move || greet(stream, from, &shared, leads)));
                }
                // Nobody, or somebody who has gone already.
                Err(_) => drop(shared.wait(state, Some(Instant::now() + LOOKS))),
            }
        }
    })?;
    *kept.door.lock().unwrap_or_else(PoisonError::into_inner) = Some(door);
    Ok(())
}

/// Hears what `stream`, from `from`, is for, and goes on with it.
fn greet(stream: TcpStream, from: SocketAddr, shared: &Shared, leads: bool) {
    // Somebody who connects and says nothing is waited for no longer than a host that is known.
    let silent = shared.patience.silent;
    let mut within = Within {
        stream: &stream,
        until: Instant::now() + silent,
    };
    let set = stream.set_nonblocking(false);
    let Ok(first) = set.and_then(|()| wire::opened(&mut within)) else {
        return;
    };
    match first {
        Some(Message::Joins(joins)) if leads => admit(joins, stream, from, shared),
        Some(Message::Joins(_)) => {
            refuse(&stream, format!("host {} doesn't lead", shared.own), silent);
        }
        Some(Message::Meets(meeting)) => meet::arrive(meeting, stream, shared),
        _ => refuse(&stream, "it speaks otherwise".to_owned(), silent),
    }
}

/// Lets a host join, and hears it from then on.
fn admit(joins: Joins, stream: TcpStream, mut from: SocketAddr, shared: &Shared) {
    let Joins { host, says, port } = joins;
    from.set_port(port);
    let name = host.name.clone();

    let mut state = shared.lock();
    let refused = if state.start.is_some() || state.shut {
        Some("a start has begun without it".to_owned())
    } else if name == shared.own || state.peers.contains_key(&name) {
        Some(format!("a host called {name} is here already"))
    } else {
        None
    };
    if let Some(why) = refused {
        drop(state);
        return refuse(&stream, why, shared.patience.silent);
    }
    // One that can't be connected hears that its connection has ended.
    let Ok(connection) = Connection::new(&stream, shared.patience) else {
        return;
    };
    let joined = Joined {
        host,
        says,
        at: from,
    };
    let peer = Peer::new(connection, Some(joined));
    state.peers.insert(name.clone(), peer);
    drop(state);
    shared.changed();
    shared.hear(&name, stream);
}

/// Says why whoever is at the other end of `stream` isn't wanted, and ends it once that was read, or `silent` has passed.
pub fn refuse(stream: &TcpStream, why: String, silent: Duration) {
    dismiss(stream, &Message::Refuses(why));
    // Closing on what it still says could take back what was said.
    let until = Instant::now() + silent;
    drop(io::copy(&mut Within { stream, until }, &mut io::sink()));
}

/// Says `message` to whoever is at the other end of `stream`, and nothing more. What it said has been read.
pub fn dismiss(stream: &TcpStream, message: &Message) {
    let until = Instant::now() + LAST;
    if wire::write(&mut Within { stream, until }, message).is_ok() {
        drop(stream.shutdown(Shutdown::Write));
    }
}
