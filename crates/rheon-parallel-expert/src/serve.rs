//! The loop of a rank that runs experts for another.

use std::time::Instant;

use rheon_core::{
    Completion as _, Error, Expert as _, ExpertCatalog, ExpertStore, Experts, Guesses, Queue as _,
    ReadBack, Result, TensorView,
};
use rheon_layers_moe::{MoeCombine, RunsExperts};
use rheon_transport::{Request as _, Serves};

use crate::{
    Mark, Marks,
    request::{Asked, counted, needed, unpack},
};

/// Answers requests on `link` with `store`'s experts of `catalog`, on `backend` and its `queue`, until the rank that routes stops.
/// Returns how many it answered. A request that can't be answered is answered with its failure, and the loop goes on.
pub fn serve<B, X, S, V>(
    link: &V,
    backend: &B,
    queue: &B::Queue,
    catalog: &ExpertCatalog<X>,
    store: &S,
) -> Result<usize>
where
    B: MoeCombine + ReadBack,
    X: Experts,
    X::By: RunsExperts<B, X>,
    S: ExpertStore<B>,
    V: Serves,
{
    serve_with(link, (backend, queue), catalog, store, (None, &()))
}

/// As [`serve`], adding where each request's time went to `marks` if given, and telling `guesses` what each request asked for and
/// the rows it was sent.
pub fn serve_with<B, X, S, V, G>(
    link: &V,
    (backend, queue): (&B, &B::Queue),
    catalog: &ExpertCatalog<X>,
    store: &S,
    (marks, guesses): (Option<&Marks>, &G),
) -> Result<usize>
where
    B: MoeCombine + ReadBack,
    X: Experts,
    X::By: RunsExperts<B, X>,
    S: ExpertStore<B>,
    V: Serves,
    G: Guesses,
{
    let mut answered = 0;
    while let Some(request) = link.next(None)? {
        let asked = unpack(request.bytes());
        let rows = asked.as_ref().map_or(0, |asked| asked.picks.rows);
        let reply = asked
            .ok_or_else(|| Error::Shape("a request that can't be read".into()))
            .and_then(|asked| answer(backend, queue, catalog, store, &asked, (marks, guesses)));
        let done = Instant::now();
        // A request is answered once: with its rows, or with what kept them from it.
        let mut request = Some(request);
        let replied = reply.and_then(|rows| {
            let reply = |rows: &[u8]| request.take().map(|request| link.reply(request, rows));
            backend.read_with(&rows, reply)
        });
        match (replied, request) {
            (Ok(sent), _) => {
                sent.transpose()?;
                if let Some(marks) = marks {
                    marks.add(Mark::Reply, rows, done);
                }
            }
            (Err(error), Some(request)) => link.fail(request, &error.to_string())?,
            (Err(error), None) => return Err(error),
        }
        answered += 1;
    }
    Ok(answered)
}

/// Each pick's output row of `asked`, once its work is done.
fn answer<B, X, S, G>(
    backend: &B,
    queue: &B::Queue,
    catalog: &ExpertCatalog<X>,
    store: &S,
    asked: &Asked<'_>,
    (marks, guesses): (Option<&Marks>, &G),
) -> Result<B::Buffer>
where
    B: MoeCombine + ReadBack,
    X: Experts,
    X::By: RunsExperts<B, X>,
    S: ExpertStore<B>,
    G: Guesses,
{
    let begun = Instant::now();
    let records = catalog.layer(asked.layer)?;
    let params = records.params();
    let activations = X::Kind::activations(params);
    let rows = activations.rows(asked.picks.rows);
    let x = backend.upload(&TensorView::new(rows, asked.x)?)?;
    let experts = needed(store, guesses, asked.layer, &asked.picks)?;
    if let Some(marks) = marks {
        marks.experts(asked.layer, asked.picks.rows, || counted(&experts, guesses));
    }
    // What is needed is asked for first; then the guesser hears of it, and of the rows the request carries.
    if guesses.on() {
        guesses.asked(asked.layer);
        guesses.saw(asked.layer, asked.x, activations.dtype, asked.picks.rows);
    }
    let loads: Vec<_> = (marks.iter())
        .flat_map(|_| experts.iter().map(|rows| rows.lease.loaded().clone()))
        .collect();
    let mut out = backend.alloc_unset(&activations.rows(asked.picks.picks.len()))?;
    let mut batch = queue.batch();
    X::By::experts(
        backend,
        &mut batch,
        params,
        records,
        &asked.arithmetic,
        &x,
        experts,
        &mut out,
    )?;
    let done = queue.commit(batch);
    if let Some(marks) = marks {
        let rows = asked.picks.rows;
        let committed = marks.add(Mark::Unpack, rows, begun);
        // Only to see when they're loaded: the work's own outcome says whether they were.
        for load in &loads {
            drop(load.wait_host());
        }
        let loaded = marks.add(Mark::Load, rows, committed);
        done.wait_host()?;
        marks.add(Mark::Compute, rows, loaded);
    } else {
        done.wait_host()?;
    }
    Ok(out)
}
