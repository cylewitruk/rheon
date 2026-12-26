//! What the hosts of a start tell each other of it, over the connection that they joined by.

use std::time::Instant;

use rheon_cluster::join::{JoinError, Start};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use serde_json::Value;

use crate::builder::network::Wiring;

/// What a host says of itself as it joins, beside its description.
#[derive(Clone, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
pub struct Says {
    /// The services that it gives.
    pub services: Vec<Serves>,
}

/// A service that a host gives.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
pub struct Serves {
    /// What the host calls the device that it is on.
    pub device: String,
    /// Its name.
    pub service: String,
}

/// What the leader tells every other host first.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
pub struct Begins {
    /// The networks that are connected, in this order.
    pub networks: Vec<Wiring>,
    /// Rows of the longest step.
    pub rows: usize,
}

/// What it tells them last, once nobody asks any more: that each closes its networks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
pub struct Ends;

/// `told`, as it is written.
pub fn written(told: &impl Serialize) -> Value {
    serde_json::to_value(told).unwrap_or_else(|error| unreachable!("plain data: {error}"))
}

/// What `said`, which the host `host` said, is.
pub fn read<T: DeserializeOwned>(said: Value, host: &str) -> Result<T, JoinError> {
    serde_json::from_value(said).map_err(|_| JoinError::Foreign(host.to_owned()))
}

/// Tells every other host of `start` what is `told`. The leader does.
pub fn tell(start: &Start, told: &impl Serialize) -> Result<(), JoinError> {
    let told = written(told);
    let mut others = start.hosts().into_iter().skip(1);
    others.try_for_each(|host| start.tell(&host, told.clone()))
}

/// What the leader of `start` tells next, by `until` if given.
pub fn heard<T: DeserializeOwned>(start: &Start, until: Option<Instant>) -> Result<T, JoinError> {
    let leader = start.leader();
    read(start.hear(&leader, until)?, &leader)
}
