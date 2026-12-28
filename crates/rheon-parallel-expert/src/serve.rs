//! The loop of a rank that runs experts for another.

use std::time::Instant;

use rheon_core::{
    Backend, Completion as _, DType, DeviceBuffer, Error, Expert as _, ExpertCatalog, ExpertStore,
    Experts, Frozen, Guesses, Pins, Queue as _, ReadBack, Result, TensorDesc, TensorView,
    capability::ResidentStore, observed_by,
};
use rheon_layers::moe::{ExpertBackward, MoeCombine, RunsExperts, RunsExpertsBack};
use rheon_transport::{Request as _, Serves, ServesInPlace};

use crate::{
    BACKWARD_TAG, Copied, ExchangeError, Landing, Mark, Marks, PickGradients, Reads,
    back_request::{AskedBackward, gradient_lengths, reply_frame, reply_ranges, unpack_backward},
    request::{Asked, counted, experts, needed, unpack},
};

/// An expert request cannot be served.
#[derive(Debug, thiserror::Error)]
pub enum ServeError {
    /// This service cannot answer a backward request.
    #[error("a forward-only expert service received a backward request")]
    Training,
    /// A frozen owner has no parameter gradients to compute.
    #[error("a frozen expert service needs at least one cotangent output")]
    Frozen,
    /// Unreadable request.
    #[error("a request that can't be read")]
    Request,
    /// The rows were not made available.
    #[error("rows neither landed nor uploaded")]
    Rows,
}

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
    on: (&B, &B::Queue),
    catalog: &ExpertCatalog<X>,
    store: &S,
    with: (Option<&Marks>, &G),
) -> Result<usize>
where
    B: MoeCombine + ReadBack,
    X: Experts,
    X::By: RunsExperts<B, X>,
    S: ExpertStore<B>,
    V: Serves,
    G: Guesses,
{
    serve_by::<Copied, _, _, _, _, _>(link, on, catalog, store, with)
}

/// As [`serve_with`], reading each request's rows where they landed when they did, rather than copying them up.
pub fn serve_in_place<B, X, S, V, G>(
    link: &V,
    on: (&B, &B::Queue),
    catalog: &ExpertCatalog<X>,
    store: &S,
    with: (Option<&Marks>, &G),
) -> Result<usize>
where
    B: MoeCombine + ReadBack + Pins,
    X: Experts,
    X::By: RunsExperts<B, X>,
    S: ExpertStore<B>,
    V: ServesInPlace<B>,
    G: Guesses,
{
    serve_by::<Landing, _, _, _, _, _>(link, on, catalog, store, with)
}

/// The loop of [`serve_with`], reading requests' rows as `R` says: copied up ([`Copied`]), or where they landed when they did
/// ([`Landing`]).
pub fn serve_by<R, B, X, S, V, G>(
    link: &V,
    (backend, queue): (&B, &B::Queue),
    catalog: &ExpertCatalog<X>,
    store: &S,
    (marks, guesses): (Option<&Marks>, &G),
) -> Result<usize>
where
    R: Reads<B, V>,
    B: MoeCombine + ReadBack,
    X: Experts,
    X::By: RunsExperts<B, X>,
    S: ExpertStore<B>,
    V: Serves,
    G: Guesses,
{
    serve_requests::<R, _, _>(
        link,
        backend,
        marks,
        (
            |asked, landed| {
                answer(
                    backend,
                    queue,
                    catalog,
                    store,
                    &asked,
                    landed,
                    (marks, guesses),
                )
            },
            |_| Err(Error::capability(ServeError::Training)),
        ),
    )
}

/// Answers forward and frozen-backward expert requests with resident records.
pub fn serve_training<B, X, S, V>(
    link: &V,
    on: (&B, &B::Queue),
    catalog: &ExpertCatalog<X>,
    store: &S,
) -> Result<usize>
where
    B: MoeCombine + ReadBack,
    X: Experts,
    X::By: RunsExpertsBack<B, X>,
    S: ResidentStore<B>,
    V: Serves,
{
    serve_training_by::<Copied, _, _, _, _, _>(link, on, catalog, store, (None, &()))
}

/// Serves both directions, landing forward rows as `R` says. Backward frames are copied.
pub fn serve_training_by<R, B, X, S, V, G>(
    link: &V,
    on: (&B, &B::Queue),
    catalog: &ExpertCatalog<X>,
    store: &S,
    with: (Option<&Marks>, &G),
) -> Result<usize>
where
    R: Reads<B, V>,
    B: MoeCombine + ReadBack,
    X: Experts,
    X::By: RunsExpertsBack<B, X>,
    S: ResidentStore<B>,
    V: Serves,
    G: Guesses,
{
    let (backend, queue) = on;
    let (marks, guesses) = with;
    serve_requests::<R, _, _>(
        link,
        backend,
        marks,
        (
            |asked, landed| {
                answer(
                    backend,
                    queue,
                    catalog,
                    store,
                    &asked,
                    landed,
                    (marks, guesses),
                )
            },
            |asked| answer_backward(on, catalog, store, asked),
        ),
    )
}

/// Serves a link with the owner's own forward and backward handlers. The handlers have the landed picks
/// and return finished rows in that order. They can hold any owner-local state, including gradients.
/// The service validates and sends only the requested input and pick-weight cotangents.
pub fn serve_requests<R, B, V>(
    link: &V,
    backend: &B,
    marks: Option<&Marks>,
    (mut forward, mut backward): (
        impl FnMut(Asked<'_>, Option<&Frozen<B::Buffer>>) -> Result<B::Buffer>,
        impl FnMut(AskedBackward<'_>) -> Result<PickGradients<B::Buffer>>,
    ),
) -> Result<usize>
where
    R: Reads<B, V>,
    B: ReadBack,
    V: Serves,
{
    let mut answered = 0;
    while let Some(request) = link.next(None)? {
        let bytes = request.bytes();
        if request.tag() == BACKWARD_TAG {
            let asked = unpack_backward(bytes).ok_or_else(|| Error::mismatch(ServeError::Request));
            match asked.and_then(|asked| reply_backward(backend, asked, &mut backward)) {
                Ok(reply) => link.reply(request, &reply)?,
                Err(error) => link.fail(request, &error.to_string())?,
            }
            answered += 1;
            continue;
        }
        let asked = u16::try_from(request.tag())
            .ok()
            .and_then(|_| unpack(bytes));
        let rows = asked.as_ref().map_or(0, |asked| asked.picks.rows);
        // The rows where they landed, if they did: their place among the request's bytes.
        let landed = asked.as_ref().and_then(|asked| {
            let at = (asked.x.as_ptr() as usize).checked_sub(bytes.as_ptr() as usize)?;
            R::in_place(link, &request, at..at + asked.x.len())
        });
        let reply = asked
            .ok_or_else(|| Error::mismatch(ServeError::Request))
            .and_then(|asked| forward(asked, landed.as_ref()));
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

/// Each pick's output row of `asked`, once its work is done; its rows read where they `landed`, if they did, kept until then.
fn answer<B, X, S, G>(
    backend: &B,
    queue: &B::Queue,
    catalog: &ExpertCatalog<X>,
    store: &S,
    asked: &Asked<'_>,
    landed: Option<&Frozen<B::Buffer>>,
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
    // The rows the request says, either way.
    let rows = TensorView::new(activations.rows(asked.picks.rows), asked.x)?;
    let uploaded = match landed {
        Some(_) => None,
        None => Some(backend.upload(&rows)?),
    };
    let experts = needed(store, guesses, asked.layer, &asked.picks)?;
    if let Some(marks) = marks {
        marks.experts(asked.layer, asked.picks.rows, || counted(&experts, guesses));
    }
    // What is needed is asked for first; then the guesser hears of it, and, where it observes them, of the rows the request carries,
    // which are the router's where the rank that routes let it observe them.
    if guesses.on() {
        guesses.asked(asked.layer);
        if observed_by(guesses).router_input {
            guesses.saw(asked.layer, asked.x, activations.dtype, asked.picks.rows);
        }
    }
    let loads: Vec<_> = (marks.iter())
        .flat_map(|_| experts.iter().map(|rows| rows.lease.loaded().clone()))
        .collect();
    let mut out = backend.alloc_unset(&activations.rows(asked.picks.picks.len()))?;
    let mut batch = queue.batch();
    let x = match (landed, &uploaded) {
        (Some(landed), _) => &**landed,
        (None, Some(uploaded)) => uploaded,
        (None, None) => return Err(Error::contract(ServeError::Rows)),
    };
    X::By::experts(
        backend,
        &mut batch,
        params,
        records,
        &asked.arithmetic,
        x,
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

/// Fills a framed reply directly from the finished output buffers.
pub fn reply_backward<B: Backend + ReadBack>(
    backend: &B,
    asked: AskedBackward<'_>,
    handle: impl FnOnce(AskedBackward<'_>) -> Result<PickGradients<B::Buffer>>,
) -> Result<Vec<u8>> {
    let id = asked.id;
    let stride = asked.dy.len() / asked.asked.picks.rows;
    if stride == 0
        || !stride.is_multiple_of(size_of::<f32>())
        || !asked.dy.len().is_multiple_of(asked.asked.picks.rows)
    {
        return Err(Error::mismatch(ServeError::Request));
    }
    let lengths = gradient_lengths(&asked.out, asked.asked.picks.picks.len(), stride)?;
    let outputs = handle(asked)?;
    if outputs.lengths(DeviceBuffer::byte_len) != lengths {
        return Err(Error::mismatch(ExchangeError::Length));
    }
    let mut reply = reply_frame(id, lengths)?;
    let ranges = reply_ranges(&reply, id, lengths)?;
    for (output, range) in [
        (outputs.inputs, ranges.inputs),
        (outputs.weights, ranges.weights),
    ] {
        if let (Some(output), Some(range)) = (output, range) {
            backend.read_with(&output, |bytes| reply[range].copy_from_slice(bytes))?;
        }
    }
    Ok(reply)
}

/// Differentiates an owner's picks using its native arithmetic and resident records.
fn answer_backward<B, X, S>(
    (backend, queue): (&B, &B::Queue),
    catalog: &ExpertCatalog<X>,
    store: &S,
    AskedBackward { id, asked, dy, out }: AskedBackward<'_>,
) -> Result<PickGradients<B::Buffer>>
where
    B: MoeCombine + ReadBack,
    X: Experts,
    X::By: RunsExpertsBack<B, X>,
    S: ResidentStore<B>,
{
    if out.inputs.is_none() && out.weights.is_none() {
        return Err(Error::capability(ServeError::Frozen));
    }
    let records = catalog.layer(id.layer)?;
    let params = records.params();
    let activations = X::Kind::activations(params);
    let rows = asked.picks.rows;
    let count = asked.picks.picks.len();
    let f32_rows = |n| TensorDesc::new(DType::F32, [n, activations.width]);
    let x = TensorView::new(activations.rows(rows), asked.x)?;
    let dy = TensorView::new(f32_rows(rows), dy)?;
    let leases = experts(store, id.layer, &asked.picks)?;
    let x = backend.upload(&x)?;
    let dy = backend.upload(&dy)?;
    let mut input = out
        .inputs
        .map(|()| backend.alloc_unset(&f32_rows(count)))
        .transpose()?;
    let mut weight = out
        .weights
        .map(|()| backend.alloc_unset(&TensorDesc::new(DType::F32, [count])))
        .transpose()?;

    let mut batch = queue.batch();
    X::By::experts_back(
        backend,
        &mut batch,
        params,
        records,
        &asked.arithmetic,
        leases,
        ExpertBackward {
            listed: None,
            x: &x,
            dy: &dy,
            inputs: input.as_mut(),
            weights: weight.as_mut(),
        },
    )?;
    queue.commit(batch).wait_host()?;
    Ok(PickGradients {
        inputs: input,
        weights: weight,
    })
}
