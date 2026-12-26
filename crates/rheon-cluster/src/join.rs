//! Hosts that join a leader, over plain TCP: who is there, that they stay there, and how two of them meet.
//!
//! The leader [listens](Listen) and each other host [joins](Join) it with its description. Once everybody is there whom the leader needs, the
//! set is closed and a *start* begins, which has a number of its own. What follows is told over the same connections, as plain data
//! ([`Start::tell`], [`Start::hear`]); this module doesn't know what it is about. Two hosts of a start [meet](Meets::stream) by a name that
//! both know, which gives them a connection of their own, such as for setting up a network of another kind.
//!
//! Both ends of a joining connection say every second that they are there, from joining until the start has ended, whatever else a host does.
//! One that has said nothing for ten seconds is lost ([`Patience`]). A start ends in order ([`Start::finish`]), or is
//! [aborted](Start::abort): then every host that can be reached hears why, soon. The first failure stays. A host that joins one leader after
//! another is stopped from another thread by a [`Stopper`], whether it waits or is in a start.
//!
//! It has no encryption and asks nobody who they are: it is for networks whose hosts are trusted. It listens only where it is told: the
//! leader at the address that it is given, and each other host at the one that it joins from, at a port that the system gives it.
//!
//! A desk that leads and a shelf that it is cabled to, here in one process. On hosts of their own the leader listens at an address,
//! `Listen::tcp("0.0.0.0:7000")`, and the shelf joins there, `Join::to("192.168.1.10:7000")`.
//!
//! ```
//! # use std::{net::TcpListener, thread, time::{Duration, Instant}};
//! use rheon_cluster::{Host, join::{Join, Listen}, testing::Wire};
//! use serde_json::json;
//!
//! let until = Instant::now() + Duration::from_secs(10);
//! # let listener = TcpListener::bind("127.0.0.1:0")?;
//! # let at = listener.local_addr()?.to_string();
//!
//! // The shelf.
//! let shelf = thread::spawn(move || {
//!     let own = Host::local("shelf").description()?;
//!     let start = Join::to(at).start(&own, &json!({ "serves": "experts" }), Some(until))?;
//!     assert_eq!(start.hear("desk", until)?, json!("run"));
//!     let _large = start.meets().stream("cable", "desk", "large", until)?;
//!     start.finish(until)?;
//!     Ok::<_, Box<dyn std::error::Error + Send + Sync>>(())
//! });
//!
//! // The desk.
//! let desk = Host::local("desk");
//! desk.port("left").offers(Wire).leads_to(&Host::remote("shelf"));
//! let leading = Listen::on(listener).gather(desk.description()?, ["shelf"], until)?;
//! assert_eq!(leading.says["shelf"], json!({ "serves": "experts" }));
//! leading.start.tell("shelf", json!("run"))?;
//! let _large = leading.start.meets().stream("cable", "shelf", "large", until)?;
//! leading.start.finish(until)?;
//! # shelf.join().unwrap().unwrap();
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

mod connection;
mod door;
mod error;
mod host;
mod listen;
mod meet;
mod start;
mod state;
mod stop;
mod wire;

pub use error::JoinError;
pub use host::Join;
pub use listen::{Leading, Listen};
pub use meet::Meets;
pub use start::{Start, StartHandle};
pub use state::Patience;
pub use stop::{Stopper, Stopping};

/// What joining comes to.
pub type Result<T> = std::result::Result<T, JoinError>;
