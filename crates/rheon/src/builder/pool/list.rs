//! As many providers of one type as a program finds as it runs, as one: a [`Vec`] of them.

use std::{
    collections::BTreeMap,
    sync::{Arc, OnceLock},
    thread,
    time::Instant,
};

use rheon_cluster::DeviceId;
use rheon_core::{
    Activations, Backend, Error, ExpertCatalog, Experts, PickId, Result, Routing, unwind::contain,
};
use rheon_layers::moe::{PickRows, Sum};
use rheon_parallel_expert::{
    self as parallel, Acknowledged, Offer, Placed, Placement, Provides, Share, Underway,
};
use serde_json::{Map, Value};

use super::{as_named, described, from_after, part_of, reported, sizes};
use crate::{
    builder::{
        BuildResult,
        placement::{HelperShare, Owners, Who},
        provider::{self, Asks, ExpertProvider, OwnExperts, Reports, Room, Start, Targets},
    },
    ranks::SHUTDOWN,
};

/// Of one of a list, `M`, and which of the list's targets are its own.
struct Member<M> {
    it: M,
    /// How many targets those before it have.
    before: u16,
    /// How many it has.
    count: u16,
}

impl<M> Member<M> {
    /// Its part of `placement`, whose layers are of the sizes `layers`.
    fn part(&self, placement: &Placement, layers: &[(u16, usize)]) -> Placement {
        part_of(placement, layers, (self.before, self.count))
    }
}

/// `count` targets, after `before` others. Fails if there are more in all than can be numbered.
fn counted(count: usize, before: u16) -> BuildResult<u16> {
    let count = u16::try_from(count).ok();
    let fits = count.filter(|&count| before.checked_add(count).is_some());
    Ok(fits.ok_or_else(|| Error::request(TooMany))?)
}

/// A list of providers, each started.
pub struct ListStarted<S> {
    members: Vec<Member<S>>,
    /// Who each target is, the model's device first.
    who: Vec<Option<Who>>,
}

impl<S> ListStarted<S> {
    /// Each one's part of `placement`.
    fn parts<X: Experts>(
        &self,
        catalog: &ExpertCatalog<X>,
        placement: &Placement,
    ) -> Vec<Placement> {
        let layers = sizes(catalog);
        (self.members.iter())
            .map(|member| member.part(placement, &layers))
            .collect()
    }
}

/// The targets of each, in the list's order. An empty one has none, so the model's device runs every expert.
impl<B, E, P> ExpertProvider<B, E> for Vec<P>
where
    B: Backend,
    E: OwnExperts,
    P: ExpertProvider<B, E>,
{
    type Started = ListStarted<P::Started>;
    type Running = ListRunning<P::Running>;

    fn check(&self) -> BuildResult<()> {
        self.iter().try_for_each(P::check)
    }

    fn asks(&self) -> Vec<Asks> {
        self.iter().flat_map(P::asks).collect()
    }

    fn targets(&self, device: &DeviceId, first: usize) -> Targets {
        self.iter().fold(Targets::default(), |mut all, provider| {
            let targets = provider.targets(device, first + all.others.len());
            all.own |= targets.own;
            all.others.extend(targets.others);
            all
        })
    }

    fn start(self, on: &mut Start<'_, B>) -> BuildResult<Self::Started> {
        let who = ExpertProvider::<B, E>::targets(&self, on.device, 1).beside(on.device);
        let mut started = Vec::with_capacity(self.len());
        let mut before = 0;
        for provider in self {
            let count = provider.targets(on.device, 1).others.len();
            let member = counted(count, before).and_then(|count| Ok((provider.start(on)?, count)));
            match member {
                Ok((member, count)) => {
                    started.push(Member {
                        it: member,
                        before,
                        count,
                    });
                    before += count;
                }
                Err(error) => {
                    give_up_all::<B, E, P>(started, &error.to_string());
                    return Err(error);
                }
            }
        }
        Ok(ListStarted {
            members: started,
            who,
        })
    }

    /// Each may describe experts that the others don't.
    fn describe(started: &mut Self::Started, own: &E) -> BuildResult<ExpertCatalog<E::Experts>> {
        let mut members = started.members.iter_mut();
        let Some(first) = members.next() else {
            return Ok(own.catalog()?);
        };
        let first = P::describe(&mut first.it, own)?;
        members.try_fold(first, |all, more| {
            described(own, all, P::describe(&mut more.it, own)?)
        })
    }

    fn offers(
        started: &mut Self::Started,
        own: &E,
        catalog: &Arc<ExpertCatalog<E::Experts>>,
    ) -> BuildResult<Vec<Offer>> {
        let mut all = Vec::new();
        for member in &mut started.members {
            let offers = P::offers(&mut member.it, own, catalog)?;
            all.extend(as_named(usize::from(member.count), offers)?);
        }
        Ok(all)
    }

    /// As [`HelperShare`] does by default, which gives them what the model's device lacks. A pool's rule takes its place.
    fn assign(
        started: &mut Self::Started,
        catalog: &ExpertCatalog<E::Experts>,
        offers: &[Offer],
    ) -> Result<Owners> {
        provider::assigned(HelperShare::default(), catalog, (&started.who, offers))
    }

    fn rooms(
        started: &Self::Started,
        own: &E,
        catalog: &ExpertCatalog<E::Experts>,
        placement: &Placement,
    ) -> Result<Vec<Room>> {
        let mut rooms = Vec::new();
        let parts = started.parts(catalog, placement);
        for (member, part) in started.members.iter().zip(&parts) {
            rooms.extend(P::rooms(&member.it, own, catalog, part)?);
        }
        Ok(rooms)
    }

    fn keeps(started: &Self::Started) -> u64 {
        let keeps = started.members.iter().map(|member| P::keeps(&member.it));
        keeps.fold(0, u64::saturating_add)
    }

    fn run(
        started: Self::Started,
        own: &E,
        backend: &Arc<B>,
        catalog: &Arc<ExpertCatalog<E::Experts>>,
        placement: &Placement,
    ) -> BuildResult<Self::Running> {
        let layers = sizes(catalog);
        let mut waiting = started.members.into_iter();
        let mut members = Vec::with_capacity(waiting.len());
        while let Some(next) = waiting.next() {
            let part = next.part(placement, &layers);
            let Member { it, before, count } = next;
            match P::run(it, own, backend, catalog, &part) {
                Ok(it) => members.push(Member { it, before, count }),
                Err(error) => {
                    let why = error.to_string();
                    give_up_all::<B, E, P>(waiting, &why);
                    parallel::give_up(Arc::new(ListRunning { members, layers }), &why, SHUTDOWN);
                    return Err(error);
                }
            }
        }
        Ok(ListRunning { members, layers })
    }

    fn give_up(started: Self::Started, why: &str) {
        give_up_all::<B, E, P>(started.members, why);
    }
}

/// Gives up each of `members`.
fn give_up_all<B, E, P>(members: impl IntoIterator<Item = Member<P::Started>>, why: &str)
where
    B: Backend,
    E: OwnExperts,
    P: ExpertProvider<B, E>,
{
    for member in members {
        P::give_up(member.it, why);
    }
}

/// A list of providers at work.
pub struct ListRunning<R> {
    members: Vec<Member<R>>,
    /// Each layer, and how many experts it has.
    layers: Vec<(u16, usize)>,
}

impl<R> ListRunning<R> {
    /// The one that has the target of `share`, and `share` as that one numbers it.
    fn of<'s, B: Backend>(&self, share: &Share<'s, B>) -> Result<(&Member<R>, Share<'s, B>)> {
        let has = |member: &&Member<R>| {
            let own = share.target.checked_sub(member.before);
            own.is_some_and(|own| (1..=member.count).contains(&own))
        };
        let member = self.members.iter().find(has);
        let member = member.ok_or_else(|| Error::contract(NoTarget(share.target)))?;
        Ok((member, from_after(share, member.before)))
    }

    /// Does `each` to every one, also if one fails, and gives the first failure.
    fn all(&self, each: impl Fn(&R) -> Result<()>) -> Result<()> {
        let mut done = Ok(());
        for member in &self.members {
            done = done.and(each(&member.it));
        }
        done
    }
}

/// More targets than can be numbered.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("a list of providers has more than {} targets", u16::MAX)]
pub struct TooMany;

/// A target that a provider of a list doesn't have.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("there is no target {0} among a list of providers")]
pub struct NoTarget(pub u16);

/// What one of a list has under way, or had land, whose targets are numbered from the one after `before`.
pub struct OfList<T> {
    it: T,
    before: u16,
}

impl<B: Backend, R: Provides<B>> Provides<B> for ListRunning<R> {
    type Underway<'a> = OfList<R::Underway<'a>>;
    type Landed = OfList<R::Landed>;

    /// All at once, as each may take minutes to load. If one fails, whoever waits for the others is let go of, and the first failure is given.
    fn placed(&self, placement: &Placement) -> Result<BTreeMap<u16, Acknowledged>> {
        let first = OnceLock::new();
        let failed = |at: usize, error: &Error| {
            if first.set(at).is_ok() {
                let why = error.to_string();
                let others = self.members.iter().enumerate();
                for (_, other) in others.filter(|&(other, _)| other != at) {
                    // One that panics doesn't keep the rest from being let go of.
                    let _ = contain(|| other.it.abort(&why));
                }
            }
        };
        // One that panics is a failure too, as the others may wait until they are let go of.
        let place = |at: usize| {
            let member = &self.members[at];
            let told = contain(|| member.it.placed(&member.part(placement, &self.layers)));
            let told = told.unwrap_or(Err(Error::WorkerLost));
            told.inspect_err(|error| failed(at, error))
        };

        let told: Vec<_> = thread::scope(|scope| {
            let place = &place;
            let placing = (0..self.members.len()).map(|at| {
                let placing = thread::Builder::new().spawn_scoped(scope, move || place(at));
                placing.map_err(|error| {
                    let error = Error::from(error);
                    failed(at, &error);
                    error
                })
            });
            let placing: Vec<_> = placing.collect();
            let told = placing.into_iter();
            told.map(|placing| placing?.join().unwrap_or(Err(Error::WorkerLost)))
                .collect()
        });

        let mut all = BTreeMap::new();
        for (at, (told, member)) in told.into_iter().zip(&self.members).enumerate() {
            match told {
                Ok(told) => {
                    for (target, said) in told {
                        if !(1..=member.count).contains(&target) {
                            return Err(Error::contract(NoTarget(target)));
                        }
                        all.insert(member.before + target, said);
                    }
                }
                Err(error) if first.get() == Some(&at) => return Err(error),
                // The first is told of instead.
                Err(_) => {}
            }
        }
        Ok(all)
    }

    fn land(&self, share: &Share<'_, B>, first: bool) -> Result<Option<Self::Landed>> {
        let (Member { it, before, .. }, share) = self.of(share)?;
        let landed = it.land(&share, first)?;
        Ok(landed.map(|it| OfList {
            it,
            before: *before,
        }))
    }

    fn send(&self, share: &Share<'_, B>, rows: &mut B::Buffer) -> Result<Self::Underway<'_>> {
        let (Member { it, before, .. }, share) = self.of(share)?;
        Ok(OfList {
            it: it.send(&share, rows)?,
            before: *before,
        })
    }

    fn stop(&self, until: Option<Instant>) -> Result<()> {
        self.all(|member| member.stop(until))
    }

    fn abort(&self, why: &str) {
        for member in &self.members {
            // One that panics doesn't keep the rest from being let go of.
            let _ = contain(|| member.it.abort(why));
        }
    }

    fn finish(self, until: Option<Instant>) -> Result<()> {
        let mut done = Ok(());
        for member in self.members {
            done = done.and(member.it.finish(until));
        }
        done
    }
}

impl<B: Backend, T: Underway<B>> Underway<B> for OfList<T> {
    fn run_here(
        &mut self,
        share: &Share<'_, B>,
        batch: &mut B::Batch,
        rows: &mut B::Buffer,
    ) -> Result<()> {
        let share = from_after(share, self.before);
        self.it.run_here(&share, batch, rows)
    }

    fn receive(self, backend: &B, batch: &mut B::Batch, rows: &mut B::Buffer) -> Result<()> {
        self.it.receive(backend, batch, rows)
    }
}

impl<B: Backend, T: Placed<B>> Placed<B> for OfList<T> {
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
        (self.it).combine(backend, batch, activations, route, parts, picks, sum, out)
    }
}

/// Each under its own names.
impl<B: Backend, R: Reports<B>> Reports<B> for ListRunning<R> {
    type Counts = Vec<R::Counts>;

    fn counts(&self) -> Self::Counts {
        let members = self.members.iter();
        members.map(|member| member.it.counts()).collect()
    }

    fn report(counts: &Self::Counts) -> Map<String, Value> {
        let reports = counts.iter().map(R::report_among);
        reports.fold(Map::new(), reported)
    }
}
