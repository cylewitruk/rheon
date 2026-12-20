//! Fixtures for tests of other crates: a way to run experts that counts what it runs from routes on the device, so that a test sees
//! that a way it chose took that path.

use std::{
    marker::PhantomData,
    sync::atomic::{AtomicUsize, Ordering},
};

use rheon_core::{
    Backend, ExpertCatalog, ExpertParams, ExpertStore, Experts, LayerExperts, RecordArithmetic,
    Result, Routing,
};

use crate::moe::{ExpertRows, MakeRouted, Routes, RunsRouted, Started};

/// Blocks run from routes on the device by [`Counted`] runners, in this process.
static BLOCKS: AtomicUsize = AtomicUsize::new(0);
/// Layers started early by them.
static STARTED: AtomicUsize = AtomicUsize::new(0);

/// The blocks that [`Counted`] runners have run from routes on the device, in this process.
pub fn blocks() -> usize {
    BLOCKS.load(Ordering::Relaxed)
}

/// The layers that they have started early.
pub fn started() -> usize {
    STARTED.load(Ordering::Relaxed)
}

/// Runs experts as `W` does, counting what it runs from routes on the device ([`blocks`], [`started`]).
#[derive(Clone, Copy, Debug, Default)]
pub struct Counting<W>(PhantomData<fn() -> W>);

impl<B: Backend, X: Experts, R: Routes<B>, W: MakeRouted<B, X, R>> MakeRouted<B, X, R>
    for Counting<W>
{
    type Runner = Counted<W::Runner>;

    fn runner(
        backend: &B,
        catalog: &ExpertCatalog<X>,
        store: &impl ExpertStore<B>,
    ) -> Result<Self::Runner> {
        W::runner(backend, catalog, store).map(Counted)
    }
}

/// What a [`Counting`] makes: the runner it wraps.
#[derive(Debug)]
pub struct Counted<N>(N);

impl<B: Backend, X: Experts, R: Routes<B>, N: RunsRouted<B, X, R>> RunsRouted<B, X, R>
    for Counted<N>
{
    type Start = N::Start;

    fn start(
        &self,
        backend: &B,
        store: &impl ExpertStore<B>,
        layer: u16,
        records: &LayerExperts<X>,
        arithmetic: &RecordArithmetic,
        route: &R::Params,
        rows: usize,
    ) -> Result<Option<N::Start>> {
        (self.0).start(backend, store, layer, records, arithmetic, route, rows)
    }

    fn early(
        &self,
        start: N::Start,
        backend: &B,
        batch: &mut B::Batch,
        params: &ExpertParams<X>,
        arithmetic: &RecordArithmetic,
        route: &R::Params,
        picks: &B::Buffer,
        x: &B::Buffer,
    ) -> Result<Started<B>> {
        STARTED.fetch_add(1, Ordering::Relaxed);
        (self.0).early(start, backend, batch, params, arithmetic, route, picks, x)
    }

    fn rest(
        &self,
        backend: &B,
        batch: &mut B::Batch,
        records: &LayerExperts<X>,
        arithmetic: &RecordArithmetic,
        x: &B::Buffer,
        route: &Routing,
        outputs: &B::Buffer,
        experts: Vec<ExpertRows<B>>,
        out: &mut B::Buffer,
    ) -> Result<()> {
        (self.0).rest(
            backend, batch, records, arithmetic, x, route, outputs, experts, out,
        )
    }

    fn takes(&self, backend: &B, layer: u16, arithmetic: &RecordArithmetic) -> bool {
        self.0.takes(backend, layer, arithmetic)
    }

    fn block(
        &self,
        backend: &B,
        batch: &mut B::Batch,
        layer: u16,
        params: &ExpertParams<X>,
        arithmetic: &RecordArithmetic,
        route: &R::Params,
        picks: &B::Buffer,
        x: &B::Buffer,
        out: &mut B::Buffer,
    ) -> Result<()> {
        BLOCKS.fetch_add(1, Ordering::Relaxed);
        (self.0).block(
            backend, batch, layer, params, arithmetic, route, picks, x, out,
        )
    }
}
