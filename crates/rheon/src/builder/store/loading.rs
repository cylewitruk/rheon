//! How experts get into the slots of a [`Cache`](super::Cache).

use rheon_core::{
    Backend, Completion as _, ExpertKey, ExpertStore, Priority, Result, prepare::bytes,
};
use rheon_experts::{self as experts, Keep, Reader, Room};
use rheon_settings::Sections;

use crate::builder::sections::OnDemandSettings;

/// How experts get into a cache's slots, and when ([`Cache::loaded_by`](super::Cache::loaded_by)): what threads read them, in what order,
/// and what is loaded before anyone asks. [`OnDemand`] is the one a cache takes unless told otherwise.
///
/// It is given the cache with its slots, its rule and its reader, whatever they are, and makes the store that the engine asks. By itself the
/// cache loads an expert in the request that needs it, one after another: it can be given threads
/// ([`with_workers`](experts::OnDemand::with_workers)), or asked for experts nobody needs yet ([`Priority::Prefetch`]), by the strategy or
/// a store of its own around it, which passes on all that it is asked, how many rows use an expert among it. In what order threads read, and
/// when a guess is given up, are the cache's; a store that does those otherwise is a [`MakeStore`](super::MakeStore). No strategy changes an
/// answer.
///
/// One that also loads the experts beside each that is needed. It holds them until the next request, as a guess that nobody holds is given
/// up:
///
/// ```
/// use std::{collections::BTreeSet, sync::{Mutex, PoisonError}};
///
/// use rheon::{
///     Backend, ExpertKey, ExpertStore, Lease, Priority, Result,
///     builder::store::LoadingStrategy,
///     experts_store::{Keep, OnDemand, Reader, Room},
/// };
///
/// #[derive(Default)]
/// struct WithNeighbours;
///
/// struct Neighbours<B: Backend, R, K, L> {
///     cache: OnDemand<B, R, K, L>,
///     /// The experts that the rank runs: it may have others.
///     owned: BTreeSet<ExpertKey>,
///     beside: Mutex<Vec<Lease<B>>>,
/// }
///
/// impl<B: Backend, R: Reader, K: Keep, L: Room<B>> ExpertStore<B> for Neighbours<B, R, K, L> {
///     fn request(&self, layer: u16, ids: &[u16], prio: Priority) -> Result<Vec<Lease<B>>> {
///         self.request_for(layer, ids, 1, &vec![1; ids.len()], prio)
///     }
///
///     fn request_for(
///         &self,
///         layer: u16,
///         ids: &[u16],
///         rows: usize,
///         used: &[usize],
///         prio: Priority,
///     ) -> Result<Vec<Lease<B>>> {
///         let mut held = self.beside.lock().unwrap_or_else(PoisonError::into_inner);
///         held.clear();
///         let leases = self.cache.request_for(layer, ids, rows, used, prio)?;
///
///         let runs = |&expert: &u16| self.owned.contains(&ExpertKey { layer, expert });
///         let beside: Vec<u16> = ids.iter().map(|id| id ^ 1).filter(runs).collect();
///         *held = self.cache.request(layer, &beside, Priority::Prefetch)?;
///         Ok(leases)
///     }
///
///     // By default a store names none that stay, or that it means to keep.
///     fn stay(&self, layer: u16) -> Result<Vec<Lease<B>>> {
///         self.cache.stay(layer)
///     }
///
///     fn kept(&self, layer: u16, need: usize) -> Result<Vec<Lease<B>>> {
///         self.cache.kept(layer, need)
///     }
/// }
///
/// impl<B: Backend> LoadingStrategy<B> for WithNeighbours {
///     type Settings = ();
///     type Store<R: Reader + 'static, K: Keep + 'static, L: Room<B> + 'static> = Neighbours<B, R, K, L>;
///
///     fn start<R: Reader + 'static, K: Keep + 'static, L: Room<B> + 'static>(
///         self,
///         cache: OnDemand<B, R, K, L>,
///         owned: &[ExpertKey],
///         (): &(),
///     ) -> Result<Neighbours<B, R, K, L>> {
///         Ok(Neighbours {
///             cache: cache.with_workers(4)?,
///             owned: owned.iter().copied().collect(),
///             beside: Mutex::default(),
///         })
///     }
///
///     fn cache<R: Reader + 'static, K: Keep + 'static, L: Room<B> + 'static>(
///         store: &Neighbours<B, R, K, L>,
///     ) -> &OnDemand<B, R, K, L> {
///         &store.cache
///     }
/// }
/// ```
#[diagnostic::on_unimplemented(
    message = "`{Self}` doesn't load experts into a cache on the backend `{B}`",
    label = "chosen with `loaded_by` or `loaded_using`",
    note = "a loading strategy implements `rheon::builder::store::LoadingStrategy`, as `OnDemand` does"
)]
pub trait LoadingStrategy<B: Backend>: Sized {
    /// What it reads of the settings.
    type Settings: Sections;
    /// The store that the engine asks, over a cache that reads by `R`, evicts by `K` and has its slots in `L`.
    type Store<R, K, L>: ExpertStore<B> + 'static
    where
        R: Reader + 'static,
        K: Keep + 'static,
        L: Room<B> + 'static;

    /// Of the cache's `slots`, if they are a fixed number, those that it leaves for any expert that a step asks for, which is all that whoever
    /// places experts counts on: fewer if it holds some for good, and none said if it can't tell. By default all.
    fn slots(&self, slots: usize, settings: &Self::Settings) -> Option<usize> {
        let _ = settings;
        Some(slots)
    }

    /// Makes it of `cache`, for a rank that runs the experts `owned`, by layer and number. The cache records already, if it is to, and
    /// its experts stay, if they are to and it has room for all.
    fn start<R, K, L>(
        self,
        cache: experts::OnDemand<B, R, K, L>,
        owned: &[ExpertKey],
        settings: &Self::Settings,
    ) -> Result<Self::Store<R, K, L>>
    where
        R: Reader + 'static,
        K: Keep + 'static,
        L: Room<B> + 'static;

    /// The cache that `store` loads into, for what a report says of its room and reads.
    fn cache<R, K, L>(store: &Self::Store<R, K, L>) -> &experts::OnDemand<B, R, K, L>
    where
        R: Reader + 'static,
        K: Keep + 'static,
        L: Room<B> + 'static;
}

/// Loads an expert when it is asked for, by a step that needs it or a guess that one will, with threads that read; and first, if
/// `load.preload`, as many of those the rank runs as there is room for.
#[derive(Clone, Copy, Debug, Default)]
pub struct OnDemand;

impl<B: Backend> LoadingStrategy<B> for OnDemand {
    type Settings = OnDemandSettings;
    type Store<R, K, L>
        = experts::OnDemand<B, R, K, L>
    where
        R: Reader + 'static,
        K: Keep + 'static,
        L: Room<B> + 'static;

    fn start<R, K, L>(
        self,
        cache: experts::OnDemand<B, R, K, L>,
        owned: &[ExpertKey],
        settings: &OnDemandSettings,
    ) -> Result<experts::OnDemand<B, R, K, L>>
    where
        R: Reader + 'static,
        K: Keep + 'static,
        L: Room<B> + 'static,
    {
        let reads = &settings.reads;
        let store = cache
            .with_pieces(bytes(reads.piece_kb, 1024)?)
            .with_soonest(reads.soonest)
            .with_guessing(reads.guess_readers)
            .with_workers(reads.readers)?;

        if settings.load.preload {
            preload(&store, owned, store.room_for(owned)?)?;
        }
        Ok(store)
    }

    fn cache<R, K, L>(store: &experts::OnDemand<B, R, K, L>) -> &experts::OnDemand<B, R, K, L>
    where
        R: Reader + 'static,
        K: Keep + 'static,
        L: Room<B> + 'static,
    {
        store
    }
}

/// Loads `owned` into `store`, which has room for `room`, layer by layer, as many as it has room for.
fn preload<B: Backend>(
    store: &impl ExpertStore<B>,
    owned: &[ExpertKey],
    room: usize,
) -> Result<()> {
    for (layer, ids) in preloaded(owned, room) {
        for lease in store.request(layer, &ids, Priority::Demand)? {
            lease.loaded().wait_host()?;
        }
    }
    Ok(())
}

/// The experts that [`preload`] loads of `owned`, with room for `room`: each layer's together.
fn preloaded(owned: &[ExpertKey], room: usize) -> impl Iterator<Item = (u16, Vec<u16>)> {
    (owned[..room.min(owned.len())].chunk_by(|a, b| a.layer == b.layer))
        .map(|layer| (layer[0].layer, layer.iter().map(|key| key.expert).collect()))
}

#[cfg(test)]
mod tests {
    use rheon_core::ExpertKey;

    use super::preloaded;

    #[test]
    fn preloading_goes_layer_by_layer_and_fills_its_room() {
        // None of the first layer's; the room ends inside the third.
        let owned: Vec<ExpertKey> = (1..3)
            .flat_map(|layer| [0, 2].map(|expert| ExpertKey { layer, expert }))
            .collect();
        let preloaded = |room| preloaded(&owned, room).collect::<Vec<_>>();
        assert_eq!(preloaded(3), [(1, vec![0, 2]), (2, vec![0])]);
        assert_eq!(preloaded(0), []);
        assert_eq!(preloaded(10), [(1, vec![0, 2]), (2, vec![0, 2])]);
    }
}
