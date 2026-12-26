//! Experts shared over several providers, such as the devices of one host: [`ExpertPool`].
//!
//! ```ignore
//! let desk = Host::local("desk").memory_gib(40);
//! let gpu = desk.device("gpu").driven_by(Metal::new()).host_memory();
//! let cores = desk.device("cores").driven_by(Cpu).host_memory();
//!
//! let ready = rheon::Engine::for_model::<M>()
//!     .with_tensors(tensors.stored_as::<Affine>())
//!     .on(&gpu)
//!     .with_experts(|experts| experts.provided_by(ExpertPool::over(&gpu).and(&cores)))
//!     .build()?;
//! ```
//!
//! Who runs what is said by the devices' names: `placement.weights = { "desk.cores" = 1.0 }`. A device's store is set in its own layer of
//! the settings: `devices.cores.store.gib = 8`, and `devices.cores.store.record`, if it records, as each records in a file of its own.
//!
//! A device of the pool runs the model's experts, and needs nothing else of the model. One whose backend can't run them isn't taken:
//!
//! ```compile_fail,E0277
//! # use rheon::{Backend, Dense, Engine, builder::{ExpertPool, Opens}, cluster::{Device, InMemory}, cpu::Cpu};
//! # use rheon::{family::Tensors, safetensors::Checkpoint, testing::MadeUpRouted};
//! # fn unable<D: Opens<Backend: Backend>>(
//! #     (cores, npu): (&Device<Cpu, InMemory>, &Device<D, InMemory>),
//! #     tensors: Tensors<Checkpoint<Vec<u8>>>,
//! # ) {
//! let ready = Engine::for_model::<MadeUpRouted>()
//!     .with_tensors(tensors.stored_as::<Dense>())
//!     .on(cores)
//!     .with_experts(|experts| experts.provided_by(ExpertPool::over(cores).and(npu)))
//!     .build();
//! # }
//! ```
//!
//! A device of another host is one too, in an engine that this host has [joined](super::joined).

use std::{
    collections::BTreeMap,
    iter,
    sync::{Arc, OnceLock},
    thread,
    time::Instant,
};

use rheon_cluster::DeviceId;
use rheon_core::{
    Activations, Backend, Error, ExpertCatalog, ExpertKey, Experts, PickId, Result, Routing,
    unwind::contain,
};
use rheon_layers::moe::{PickRows, Sum};
use rheon_parallel_expert::{
    self as parallel, Acknowledged, CannotRun, Offer, Placed, Placement, Provides, Share, Underway,
};
use rheon_settings::{self as settings, Sections as _, Settings};
use serde_json::{Map, Value};

use super::{
    BuildResult,
    parts::AgreementError,
    placement::{AssignExperts, HelperShare, Owners, PlacementError},
    provider::{
        Asks, ExpertProvider, Names, OwnExperts, ProviderError, Reports, Room, Start, called,
    },
};
use crate::ranks::SHUTDOWN;

/// Experts shared over providers, `M`, as `P` says ([`AssignExperts`]). A device is one, given as itself or as
/// [`LocalExperts`](super::LocalExperts); so is anything else that provides experts, but another pool.
///
/// Target 0 is the device that the model runs on, wherever it is listed. A pool that doesn't list it gives it nothing to run. The others'
/// targets follow, in the pool's order.
pub struct ExpertPool<M, P = HelperShare> {
    members: M,
    placed: P,
}

impl<M> ExpertPool<M> {
    /// Over `member` alone, so far.
    pub const fn over(member: M) -> Self {
        Self {
            members: member,
            placed: HelperShare,
        }
    }
}

impl<M, P> ExpertPool<M, P> {
    /// And over `member`.
    pub fn and<N>(self, member: N) -> ExpertPool<And<M, N>, P> {
        ExpertPool {
            members: And(self.members, member),
            placed: self.placed,
        }
    }

    /// Each expert runs where `strategy` says ([`AssignExperts`]).
    pub fn placed_by<N>(self, strategy: N) -> ExpertPool<M, N> {
        ExpertPool {
            members: self.members,
            placed: strategy,
        }
    }
}

/// A pool, started: its providers' `M`, and what assigns their experts, `P`.
pub struct PoolStarted<M, P> {
    members: M,
    /// Until it has assigned the experts.
    placed: Option<P>,
    /// Whether the model's own device is in it.
    own: bool,
    /// What settings call each target, the model's device first, in the pool or not.
    names: Vec<String>,
}

/// The settings that a pool may be given by its targets' names.
const BY_NAME: [&str; 2] = ["weights", "rooms"];

impl<B, E, M, P> ExpertProvider<B, E> for ExpertPool<M, P>
where
    B: Backend,
    E: OwnExperts,
    M: ExpertProvider<B, E>,
    P: AssignExperts,
{
    type Settings = (M::Settings, P::Settings);
    type Started = PoolStarted<M::Started, P>;
    type Running = M::Running;

    fn check(&self) -> BuildResult<()> {
        self.members.check()
    }

    fn asks(&self) -> Vec<Asks> {
        self.members.asks()
    }

    fn names(&self, device: &DeviceId, first: usize) -> Names {
        self.members.names(device, first)
    }

    /// `placement.weights` and `placement.rooms` may be tables by its targets' names, the model's device's among them.
    fn settings(
        &self,
        settings: &mut Settings,
        device: &DeviceId,
    ) -> settings::Result<Self::Settings> {
        // Nothing is called as the model's device is if it isn't in the pool.
        let Names { own, others } = self.members.names(device, 1);
        let own = if own { called(device) } else { String::new() };
        let names: Vec<_> = iter::once(own).chain(others).collect();
        settings.by_name("placement", &BY_NAME, &names, |settings| {
            let members = self.members.settings(settings, device)?;
            Ok((members, P::Settings::read(settings)?))
        })
    }

    fn start(
        self,
        on: &mut Start<'_, B>,
        (settings, _): &Self::Settings,
    ) -> BuildResult<Self::Started> {
        on.pool().map_err(Error::request)?;
        let Names { own, others } = self.members.names(on.device, 1);
        let names: Vec<_> = iter::once(called(on.device)).chain(others).collect();
        let members = self.members.start(on, settings)?;
        let mut sorted = names[usize::from(!own)..].to_vec();
        sorted.sort_unstable();
        if let Some(twice) = sorted.windows(2).find(|two| two[0] == two[1]) {
            let error = ProviderError::Named(twice[0].clone());
            M::give_up(members, &error.to_string());
            return Err(Error::request(error).into());
        }
        Ok(PoolStarted {
            members,
            placed: Some(self.placed),
            own: on.takes_own(),
            names,
        })
    }

    fn describe(
        started: &mut Self::Started,
        own: &E,
        (settings, _): &Self::Settings,
    ) -> BuildResult<ExpertCatalog<E::Experts>> {
        M::describe(&mut started.members, own, settings)
    }

    /// If it is in the pool.
    fn asks_own(started: &Self::Started) -> bool {
        started.own
    }

    fn offers(
        started: &mut Self::Started,
        own: &E,
        catalog: &Arc<ExpertCatalog<E::Experts>>,
        (settings, _): &Self::Settings,
    ) -> BuildResult<Vec<Offer>> {
        let offers = M::offers(&mut started.members, own, catalog, settings)?;
        as_named(started.names.len() - 1, offers)
    }

    fn assign(
        started: &mut Self::Started,
        catalog: &ExpertCatalog<E::Experts>,
        offers: &[Offer],
        (_, settings): &Self::Settings,
    ) -> Result<Owners> {
        let placed = started.placed.take();
        let placed = placed.ok_or_else(|| Error::contract(ProviderError::Assigned))?;
        if started.own {
            return placed.assign(catalog, offers, settings);
        }

        // The model's device has none for it, whatever its disks hold.
        let mut offers = offers.to_vec();
        if let Some(own) = offers.first_mut() {
            *own = Offer::default();
        }
        let owners = placed.assign(catalog, &offers, settings)?;
        for (&layer, targets) in &owners {
            if let Some(expert) = targets.iter().position(|&target| target == 0) {
                return Err(Error::request(PlacementError::Unassigned { layer, expert }));
            }
        }
        Ok(owners)
    }

    /// Names the target as settings call it.
    fn can_run(
        started: &Self::Started,
        offers: &[Offer],
        placement: &Placement,
        runs: impl Fn(ExpertKey) -> bool,
    ) -> BuildResult<()> {
        parallel::can_run(offers, placement, runs).map_err(|source| {
            let (CannotRun::Missing { target, .. }
            | CannotRun::Refused { target, .. }
            | CannotRun::Slots { target, .. }) = source;
            let target = started.names.get(usize::from(target));
            let target = target.cloned().unwrap_or_default();
            Error::request(ProviderError::CannotRun { target, source }).into()
        })
    }

    fn rooms(
        started: &Self::Started,
        own: &E,
        catalog: &ExpertCatalog<E::Experts>,
        placement: &Placement,
        ((settings, _), rows): (&Self::Settings, usize),
    ) -> Result<Vec<Room>> {
        M::rooms(&started.members, own, catalog, placement, (settings, rows))
    }

    fn keeps(started: &Self::Started) -> u64 {
        M::keeps(&started.members)
    }

    fn run(
        started: Self::Started,
        own: &E,
        backend: &Arc<B>,
        catalog: &Arc<ExpertCatalog<E::Experts>>,
        placement: &Placement,
        (settings, _): &Self::Settings,
    ) -> BuildResult<Self::Running> {
        M::run(started.members, own, backend, catalog, placement, settings)
    }

    fn give_up(started: Self::Started, why: &str) {
        M::give_up(started.members, why);
    }
}

/// `offers`, of a provider that named `named` targets. Fails if it gives others.
fn as_named(named: usize, offers: Vec<Offer>) -> BuildResult<Vec<Offer>> {
    let given = offers.len();
    if given == named {
        Ok(offers)
    } else {
        Err(Error::contract(ProviderError::Targets { named, given }).into())
    }
}

/// Two providers of a pool, `A`'s targets first. Either may be two again.
pub struct And<A, C>(A, C);

/// [`And`], started.
pub struct AndStarted<A, C> {
    first: A,
    second: C,
    /// How many targets the first has.
    split: u16,
}

/// The part of `placement` that is for a provider whose targets are `count` from the one after `before` on, numbered as the provider numbers
/// them. What isn't for it is given to 0.
fn part_of(
    placement: &Placement,
    layers: &[(u16, usize)],
    (before, count): (u16, u16),
) -> Placement {
    Placement::by_rule(0, layers.iter().copied(), |key| {
        let own = placement.owner(key).checked_sub(before);
        own.filter(|&own| own <= count).unwrap_or(0)
    })
}

/// How many experts each layer of `catalog` has.
fn sizes<X: Experts>(catalog: &ExpertCatalog<X>) -> Vec<(u16, usize)> {
    let layers = catalog.layers();
    layers
        .map(|(layer, experts)| (layer, experts.count()))
        .collect()
}

impl<A, C> AndStarted<A, C> {
    /// Each one's part of `placement`.
    fn parts<X: Experts>(
        &self,
        catalog: &ExpertCatalog<X>,
        placement: &Placement,
    ) -> [Placement; 2] {
        let layers = sizes(catalog);
        let split = self.split;
        [(0, split), (split, u16::MAX - split)].map(|of| part_of(placement, &layers, of))
    }
}

impl<B, E, A, C> ExpertProvider<B, E> for And<A, C>
where
    B: Backend,
    E: OwnExperts,
    A: ExpertProvider<B, E>,
    C: ExpertProvider<B, E>,
{
    type Settings = (A::Settings, C::Settings);
    type Started = AndStarted<A::Started, C::Started>;
    type Running = AndRunning<A::Running, C::Running>;

    fn check(&self) -> BuildResult<()> {
        self.0.check()?;
        self.1.check()
    }

    fn asks(&self) -> Vec<Asks> {
        let mut asks = self.0.asks();
        asks.extend(self.1.asks());
        asks
    }

    fn names(&self, device: &DeviceId, first: usize) -> Names {
        let mut names = self.0.names(device, first);
        let more = self.1.names(device, first + names.others.len());
        names.own |= more.own;
        names.others.extend(more.others);
        names
    }

    fn settings(
        &self,
        settings: &mut Settings,
        device: &DeviceId,
    ) -> settings::Result<Self::Settings> {
        let first = self.0.settings(settings, device)?;
        Ok((first, self.1.settings(settings, device)?))
    }

    fn start(self, on: &mut Start<'_, B>, settings: &Self::Settings) -> BuildResult<Self::Started> {
        let split = self.0.names(on.device, 1).others.len();
        let split = u16::try_from(split).map_err(Error::request)?;
        let first = self.0.start(on, &settings.0)?;
        match self.1.start(on, &settings.1) {
            Ok(second) => Ok(AndStarted {
                first,
                second,
                split,
            }),
            Err(error) => {
                A::give_up(first, &error.to_string());
                Err(error)
            }
        }
    }

    /// Each may describe experts that the other doesn't.
    fn describe(
        started: &mut Self::Started,
        own: &E,
        settings: &Self::Settings,
    ) -> BuildResult<ExpertCatalog<E::Experts>> {
        let first = A::describe(&mut started.first, own, &settings.0)?;
        let second = C::describe(&mut started.second, own, &settings.1)?;
        if own.agree() {
            let [one, other] = [&first, &second].map(parallel::quantized);
            if let Some((key, [here, there])) = parallel::differing(&one?, &other?) {
                return Err(Error::request(AgreementError::Expert {
                    key,
                    here: here.to_vec(),
                    there: there.to_vec(),
                })
                .into());
            }
        }
        Ok(first.filled_by(second))
    }

    fn offers(
        started: &mut Self::Started,
        own: &E,
        catalog: &Arc<ExpertCatalog<E::Experts>>,
        settings: &Self::Settings,
    ) -> BuildResult<Vec<Offer>> {
        let split = usize::from(started.split);
        let first = A::offers(&mut started.first, own, catalog, &settings.0)?;
        let mut offers = as_named(split, first)?;
        offers.extend(C::offers(&mut started.second, own, catalog, &settings.1)?);
        Ok(offers)
    }

    /// As its first does alone: a pool's rule takes its place.
    fn assign(
        started: &mut Self::Started,
        catalog: &ExpertCatalog<E::Experts>,
        offers: &[Offer],
        settings: &Self::Settings,
    ) -> Result<Owners> {
        A::assign(&mut started.first, catalog, offers, &settings.0)
    }

    fn rooms(
        started: &Self::Started,
        own: &E,
        catalog: &ExpertCatalog<E::Experts>,
        placement: &Placement,
        (settings, rows): (&Self::Settings, usize),
    ) -> Result<Vec<Room>> {
        let [first, second] = started.parts(catalog, placement);
        let mut rooms = A::rooms(&started.first, own, catalog, &first, (&settings.0, rows))?;
        let more = C::rooms(&started.second, own, catalog, &second, (&settings.1, rows))?;
        rooms.extend(more);
        Ok(rooms)
    }

    fn keeps(started: &Self::Started) -> u64 {
        A::keeps(&started.first).saturating_add(C::keeps(&started.second))
    }

    fn run(
        started: Self::Started,
        own: &E,
        backend: &Arc<B>,
        catalog: &Arc<ExpertCatalog<E::Experts>>,
        placement: &Placement,
        settings: &Self::Settings,
    ) -> BuildResult<Self::Running> {
        let parts = started.parts(catalog, placement);
        let AndStarted {
            first,
            second,
            split,
        } = started;
        let first = match A::run(first, own, backend, catalog, &parts[0], &settings.0) {
            Ok(first) => first,
            Err(error) => {
                C::give_up(second, &error.to_string());
                return Err(error);
            }
        };
        match C::run(second, own, backend, catalog, &parts[1], &settings.1) {
            Ok(second) => Ok(AndRunning {
                first,
                second,
                split,
                layers: sizes(catalog),
            }),
            Err(error) => {
                parallel::give_up(Arc::new(first), &error.to_string(), SHUTDOWN);
                Err(error)
            }
        }
    }

    fn give_up(started: Self::Started, why: &str) {
        A::give_up(started.first, why);
        C::give_up(started.second, why);
    }
}

/// [`And`], at work.
pub struct AndRunning<A, C> {
    first: A,
    second: C,
    /// How many targets the first has.
    split: u16,
    /// Each layer, and how many experts it has.
    layers: Vec<(u16, usize)>,
}

/// What two providers' targets say once they are told their experts, both at once, as each may take minutes to load. If one fails, whoever
/// waits for the other is let go of, and the first failure is given.
fn both_placed<B: Backend, A: Provides<B>, C: Provides<B>, T: Send>(
    (one, places): (&A, impl FnOnce(&A) -> Result<T> + Send),
    (other, places_other): (&C, impl FnOnce(&C) -> Result<T> + Send),
) -> Result<(T, T)> {
    let first = OnceLock::new();
    // Whether this failure is the first, which then ends the other's wait.
    let failed = |of_other: bool, error: &Error| {
        if first.set(of_other).is_ok() {
            let why = error.to_string();
            if of_other {
                one.abort(&why);
            } else {
                other.abort(&why);
            }
        }
    };
    let (told, told_other) = thread::scope(|scope| {
        // One that panics is a failure too, as the other may wait until it is let go of.
        let placing = || {
            let told = contain(|| places_other(other)).unwrap_or(Err(Error::WorkerLost));
            told.inspect_err(|error| failed(true, error))
        };
        let placing = match thread::Builder::new().spawn_scoped(scope, placing) {
            Ok(placing) => placing,
            Err(error) => return (Err(error.into()), Err(Error::WorkerLost)),
        };
        let told = contain(|| places(one)).unwrap_or(Err(Error::WorkerLost));
        let told = told.inspect_err(|error| failed(false, error));
        let told_other = placing.join().unwrap_or(Err(Error::WorkerLost));
        (told, told_other)
    });
    match (told, told_other) {
        (Ok(told), Ok(told_other)) => Ok((told, told_other)),
        (Err(_), Err(error)) if first.get() == Some(&true) => Err(error),
        (Err(error), _) | (_, Err(error)) => Err(error),
    }
}

/// One of two: what the first or the second of [`And`] has under way, or had land.
pub enum OneOf<A, C> {
    /// The first's.
    First(A),
    /// The second's, whose targets are numbered from the one after this.
    Second(C, u16),
}

/// `share` as a provider numbers its target whose first is the one after `before`.
const fn from_after<'s, B: Backend>(share: &Share<'s, B>, before: u16) -> Share<'s, B> {
    Share {
        target: share.target - before,
        ..*share
    }
}

impl<A, C> AndRunning<A, C> {
    /// `share` as the one that has its target numbers it, and whether that is the first.
    const fn share<'s, B: Backend>(&self, share: &Share<'s, B>) -> (bool, Share<'s, B>) {
        let first = share.target <= self.split;
        let before = if first { 0 } else { self.split };
        (first, from_after(share, before))
    }
}

impl<B, A, C> Provides<B> for AndRunning<A, C>
where
    B: Backend,
    A: Provides<B>,
    C: Provides<B>,
{
    type Underway<'a> = OneOf<A::Underway<'a>, C::Underway<'a>>;
    type Landed = OneOf<A::Landed, C::Landed>;

    fn placed(&self, placement: &Placement) -> Result<BTreeMap<u16, Acknowledged>> {
        let split = self.split;
        let first = part_of(placement, &self.layers, (0, split));
        let second = part_of(placement, &self.layers, (split, u16::MAX - split));
        let (mut all, more) = both_placed(
            (&self.first, |ranks: &A| ranks.placed(&first)),
            (&self.second, |ranks: &C| ranks.placed(&second)),
        )?;
        all.extend(
            more.into_iter()
                .map(|(target, said)| (split + target, said)),
        );
        Ok(all)
    }

    fn land(&self, share: &Share<'_, B>, first: bool) -> Result<Option<Self::Landed>> {
        Ok(match self.share(share) {
            (true, share) => self.first.land(&share, first)?.map(OneOf::First),
            (false, share) => {
                let landed = self.second.land(&share, first)?;
                landed.map(|landed| OneOf::Second(landed, self.split))
            }
        })
    }

    fn send(&self, share: &Share<'_, B>, rows: &mut B::Buffer) -> Result<Self::Underway<'_>> {
        Ok(match self.share(share) {
            (true, share) => OneOf::First(self.first.send(&share, rows)?),
            (false, share) => OneOf::Second(self.second.send(&share, rows)?, self.split),
        })
    }

    /// Both are told, also if one fails.
    fn stop(&self, until: Option<Instant>) -> Result<()> {
        let stopped = self.first.stop(until);
        stopped.and(self.second.stop(until))
    }

    fn abort(&self, why: &str) {
        self.first.abort(why);
        self.second.abort(why);
    }

    /// Both are ended, also if one fails.
    fn finish(self, until: Option<Instant>) -> Result<()> {
        let finished = self.first.finish(until);
        finished.and(self.second.finish(until))
    }
}

impl<B: Backend, A: Underway<B>, C: Underway<B>> Underway<B> for OneOf<A, C> {
    fn run_here(
        &mut self,
        share: &Share<'_, B>,
        batch: &mut B::Batch,
        rows: &mut B::Buffer,
    ) -> Result<()> {
        match self {
            Self::First(first) => first.run_here(share, batch, rows),
            Self::Second(second, before) => {
                second.run_here(&from_after(share, *before), batch, rows)
            }
        }
    }

    fn receive(self, backend: &B, batch: &mut B::Batch, rows: &mut B::Buffer) -> Result<()> {
        match self {
            Self::First(first) => first.receive(backend, batch, rows),
            Self::Second(second, _) => second.receive(backend, batch, rows),
        }
    }
}

impl<B: Backend, A: Placed<B>, C: Placed<B>> Placed<B> for OneOf<A, C> {
    fn combine(
        &self,
        backend: &B,
        batch: &mut B::Batch,
        activations: &Activations,
        route: &Routing,
        parts: &[PickRows<'_, B>],
        picks: &[PickId],
        sum: Sum<'_, B>,
        out: &mut B::Buffer,
    ) -> Result<()> {
        match self {
            Self::First(first) => {
                first.combine(backend, batch, activations, route, parts, picks, sum, out)
            }
            Self::Second(second, _) => {
                second.combine(backend, batch, activations, route, parts, picks, sum, out)
            }
        }
    }
}

/// Both's, each under its own names.
impl<B: Backend, A: Reports<B>, C: Reports<B>> Reports<B> for AndRunning<A, C> {
    type Counts = (A::Counts, C::Counts);

    fn counts(&self) -> Self::Counts {
        (self.first.counts(), self.second.counts())
    }

    fn report((first, second): &Self::Counts) -> Map<String, Value> {
        let mut report = A::report(first);
        for (name, said) in C::report(second) {
            // Ranks over links of two kinds are reported alike.
            let mut at = name.clone();
            for n in 2.. {
                if !report.contains_key(&at) {
                    break;
                }
                at = format!("{name} {n}");
            }
            report.insert(at, said);
        }
        report
    }
}
