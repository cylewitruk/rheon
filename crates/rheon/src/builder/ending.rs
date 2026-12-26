//! How a host's part in a start ends otherwise than in order, on the host that leads and on a worker alike: every other host hears why before this
//! one lets go of anything, and this one fails with what the start was lost for.

use rheon_cluster::description::Host;

use crate::builder::{
    BuildError, BuildResult,
    network::{Connected, Control, Networks, StartError},
    provider,
};

/// `connected`, if the host `own` has room for what its networks keep of its memory.
pub fn within_memory<L, C: Control>(
    own: &Host,
    connected: Connected<L, C>,
) -> BuildResult<Connected<L, C>> {
    let Err(error) = provider::fit_networks(own, connected.networks.keeps()) else {
        return Ok(connected);
    };
    let error = BuildError::from(error);
    let Connected { networks, links } = connected;
    let is_own = lose(&networks, &error);
    drop(links);
    Err(failed(networks, is_own, error))
}

/// Loses the start of `networks` for `error`, and says whether it is this that it was lost for ([`Networks::lose`]).
pub fn lose<C: Control>(networks: &Networks<C>, error: &BuildError) -> bool {
    networks.lose(&error.to_string(), error.is_lost())
}

/// What the start of `networks` was lost for, where a link failed with `why`: the host at its other end says that of itself. None if nobody
/// says so soon: then the start is lost for `why`.
pub fn behind<C: Control>(networks: &Networks<C>, why: &str) -> Option<StartError> {
    if networks.lose(why, true) {
        return None;
    }
    networks.lost().map(StartError::of)
}

/// Lets go of `networks`, whose links are closed or dropped, and gives what this host fails with: `error`, if it is what the start was lost for,
/// `is_own`; else what that was. Also that if a network can't be let go of, which it names.
pub fn failed<C: Control>(networks: Networks<C>, is_own: bool, error: BuildError) -> BuildError {
    let ended = networks.fail(&error.to_string());
    if is_own && ended.held.is_empty() {
        return error;
    }
    ended.into()
}
