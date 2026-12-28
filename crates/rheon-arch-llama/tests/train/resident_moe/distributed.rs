//! The actual expert-parallel pass and trainer, over separately owned resident records.

use std::{
    io,
    sync::{Condvar, Mutex, PoisonError, atomic::AtomicBool},
    thread,
    time::{Duration, Instant},
};

use rheon::transport::{Request as _, Requests, Serves, inproc};
use rheon_core::LayerNames;
use rheon_parallel_expert::{
    BACKWARD_TAG, BackwardId, ExpertParallel, Linked, Placement, Provides as _, serve_training,
};

use super::*;

/// Bytes accepted by the link, in request order.
#[derive(Clone, Copy, Debug)]
struct Sent {
    tag: u64,
    request: usize,
    expected: usize,
    id: Option<BackwardId>,
    target: u16,
    picks: usize,
    rows: usize,
    choices: usize,
}

/// Interrupts one send after another peer has received its request, then tracks that reply.
#[derive(Default)]
struct Interruption {
    armed: AtomicBool,
    refused: Mutex<Option<BackwardId>>,
    claimed: Mutex<Vec<(u16, BackwardId)>>,
}

/// A ticket with the exchange identity for the fixture's receipt log.
struct Ticket {
    link: <inproc::Requester as Requests>::Ticket,
    id: Option<BackwardId>,
}

/// Captures the framing actually submitted, separate from the transport's own bytes.
struct Requester {
    link: inproc::Requester,
    sent: Arc<Mutex<Vec<Sent>>>,
    target: u16,
    interrupt: Arc<Interruption>,
}
impl Requests for Requester {
    type Ticket = Ticket;
    #[expect(
        clippy::unwrap_in_result,
        reason = "fixture checks on its own request bytes"
    )]
    fn submit(
        &self,
        tag: u64,
        bytes: &[u8],
        reply: usize,
        until: Option<Instant>,
    ) -> Result<Self::Ticket> {
        let read = |start| u32::from_le_bytes(bytes[start..][..4].try_into().unwrap());
        let id = (tag == BACKWARD_TAG).then(|| BackwardId {
            step: u64::from_le_bytes(bytes[..8].try_into().unwrap()),
            occurrence: read(8),
            layer: u16::from_le_bytes(bytes[12..14].try_into().unwrap()),
        });
        let (rows, picks, choices) = if id.is_some() {
            (
                read(26) as usize,
                read(30) as usize,
                u16::from_le_bytes(bytes[34..36].try_into().unwrap()) as usize,
            )
        } else {
            (0, 0, 0)
        };
        let earlier = || {
            self.sent
                .lock()
                .unwrap()
                .iter()
                .any(|frame| frame.target == 1 && frame.id == id)
        };
        if self.target == 2
            && id.is_some()
            && earlier()
            && self.interrupt.armed.load(Ordering::Acquire)
        {
            *self.interrupt.refused.lock().unwrap() = id;
            self.interrupt.armed.store(false, Ordering::Release);
            return Err(Error::request(io::Error::other(
                "fixture interrupted the second backward send",
            )));
        }
        let ticket = self.link.submit(tag, bytes, reply, until)?;
        self.sent.lock().unwrap().push(Sent {
            tag,
            request: bytes.len(),
            expected: reply,
            id,
            target: self.target,
            rows,
            picks,
            choices,
        });
        Ok(Ticket { link: ticket, id })
    }

    fn wait(&self, ticket: Self::Ticket, into: &mut [u8], until: Option<Instant>) -> Result<usize> {
        let got = self.link.wait(ticket.link, into, until)?;
        if let Some(id) = ticket.id {
            self.interrupt
                .claimed
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push((self.target, id));
        }
        Ok(got)
    }

    fn stop(&self, until: Option<Instant>) -> Result<()> {
        self.link.stop(until)
    }

    fn abort(&self, why: &str) {
        self.link.abort(why);
    }

    fn lost(&self) -> Option<Error> {
        self.link.lost()
    }
}

/// The reply order across peers, recorded before they release their replies.
#[derive(Default)]
struct Replies {
    order: Mutex<BTreeMap<u64, Vec<u16>>>,
    changed: Condvar,
}

/// A serving peer may reject its next backward without losing the link.
struct Server {
    link: inproc::Server,
    reject: Arc<AtomicBool>,
    rank: u16,
    reordered: bool,
    replies: Arc<Replies>,
    interrupt: Arc<Interruption>,
}
impl Serves for Server {
    type Request = <inproc::Server as Serves>::Request;
    fn next(&self, until: Option<Instant>) -> Result<Option<Self::Request>> {
        while let Some(request) = self.link.next(until)? {
            if request.tag() == BACKWARD_TAG && self.reject.swap(false, Ordering::Relaxed) {
                self.link
                    .fail(request, "fixture refused a frozen backward")?;
            } else {
                return Ok(Some(request));
            }
        }
        Ok(None)
    }

    #[expect(
        clippy::unwrap_in_result,
        reason = "fixture checks on its own reply order"
    )]
    fn reply(&self, request: Self::Request, bytes: &[u8]) -> Result<()> {
        if request.tag() == BACKWARD_TAG {
            let request_bytes = request.bytes();
            let step = u64::from_le_bytes(request_bytes[..8].try_into().unwrap());
            let mut order = self.replies.order.lock().unwrap();
            if self.reordered && self.rank == 1 {
                // Top two picks with one expert on peer 2: peer 1 has at least one pick for every row.
                let rows = u32::from_le_bytes(request_bytes[26..30].try_into().unwrap()) as usize;
                let picks = u32::from_le_bytes(request_bytes[30..34].try_into().unwrap()) as usize;
                let has_other = picks < 2 * rows;
                let interrupted = self.interrupt.armed.load(Ordering::Acquire)
                    || self
                        .interrupt
                        .refused
                        .lock()
                        .unwrap()
                        .is_some_and(|id| id.step == step);
                if has_other && !interrupted {
                    let (arrived, timeout) = self
                        .replies
                        .changed
                        .wait_timeout_while(order, Duration::from_secs(5), |order| {
                            !order.get(&step).is_some_and(|ranks| ranks.contains(&2))
                        })
                        .unwrap();
                    assert!(
                        !timeout.timed_out(),
                        "peer 2's reply for step {step} is missing"
                    );
                    order = arrived;
                }
            }
            self.link.reply(request, bytes)?;
            order.entry(step).or_default().push(self.rank);
            self.replies.changed.notify_all();
            return Ok(());
        }
        self.link.reply(request, bytes)
    }

    fn fail(&self, request: Self::Request, why: &str) -> Result<()> {
        self.link.fail(request, why)
    }

    fn abort(&self, why: &str) {
        self.link.abort(why);
    }

    fn lost(&self) -> Option<Error> {
        self.link.lost()
    }
}

/// Loads only a rank's assigned records, with its own budget of records.
fn store_at<B: Device>(
    backend: &B,
    weights: &WeightsOf,
    catalog: &Arc<ExpertCatalog<Experts>>,
    placement: &Placement,
    rank: u16,
    slots: usize,
) -> Resident<B> {
    let reader = SourceReader::new(Arc::clone(catalog), weights);
    let keys: Vec<_> = placement.keys_of(rank).collect();
    assert_eq!(keys.len(), slots);
    Resident::load(backend, &reader, keys).unwrap()
}

/// Checks that the complete request/reply shapes account for their actual bytes.
fn wire(catalog: &ExpertCatalog<Experts>, sent: &[Sent]) -> usize {
    let (_, records) = catalog.layers().next().unwrap();
    let width = records.params().hidden;
    let scalar = records.params().dtype.size_bytes();
    let mut backwards = 0;
    for frame in sent.iter().filter(|s| s.tag == BACKWARD_TAG) {
        assert!(frame.rows <= frame.picks && frame.rows > 0);
        let metadata = (12 + frame.choices + 10 * frame.picks).next_multiple_of(16);
        assert_eq!(
            frame.request,
            24 + metadata + frame.rows * width * (scalar + 4)
        );
        assert_eq!(frame.expected, 16 + frame.picks * 4 * (width + 1));
        backwards += frame.picks;
    }
    assert!(backwards > 0);
    backwards
}

macro_rules! run_split {
    (
        $layers:literal, $lead:expr, $route:ty, $weight:expr, $owners:expr, $exact:literal, $retry:literal,
        [$(($rank:literal, $peer:expr, $slots:literal)),+ $(,)?]
    ) => {{
        let backend = Arc::new($lead);
        let (desc, weights) = described_layers::<$route, OnHost>($weight, $layers);
        let names: Vec<(LayerNames, SwigluParams)> = desc.experts().unwrap();
        let placement = Placement::new(0, names.iter().map(|(layer, _)| (layer.layer, $owners.to_vec())).collect());
        let mut routing_source = described_layers::<$route, OnHost>($weight, $layers).1;
        for (layer, _) in &names {
            for (e, matrices) in layer.experts.iter().enumerate() {
                let key = ExpertKey { layer: layer.layer, expert: u16::try_from(e).unwrap() };
                if placement.owner(key) != 0 {
                    for name in matrices {
                        let tensor = format!("{name}.weight");
                        assert!(routing_source.extras.tensors.remove(&tensor).is_some());
                    }
                }
            }
        }
        let catalog = expert_catalog(&weights, names);
        let requests = Arc::new(Mutex::new(Vec::new()));
        let reject = Arc::new(AtomicBool::new(false));
        let replies = Arc::new(Replies::default());
        let interrupt = Arc::new(Interruption::default());
        let reordered = $owners.contains(&2);

        thread::scope(|scope| {
            let mut links = BTreeMap::new();
            let mut workers = Vec::new();
            $(
                let (client, server) = inproc::link();
                links.insert($rank, Requester {
                    link: client, sent: Arc::clone(&requests), target: $rank, interrupt: Arc::clone(&interrupt),
                });
                let peer = $peer;
                let own = store_at(&peer, &weights, &catalog, &placement, $rank, $layers * $slots);
                let records = Arc::clone(&catalog);
                let failed = if $rank == 1 && !reordered {
                    Arc::clone(&reject)
                } else {
                    Arc::default()
                };
                let observed_replies = Arc::clone(&replies);
                let observed_interrupt = Arc::clone(&interrupt);
                workers.push(scope.spawn(move || {
                    let link = Server {
                        link: server, reject: failed, rank: $rank, reordered, replies: observed_replies, interrupt: observed_interrupt,
                    };
                    let queue = peer.new_queue().unwrap();
                    serve_training(&link, (&peer, &queue), &records, &own)
                }));
            )+
            let links = Arc::new(Linked::new(links));
            let make = |own, source: &WeightsOf| {
                let model = spec::build_with(
                    described_layers::<$route, OnHost>($weight, $layers).0, Arc::clone(&backend), &Dense, source, (Arc::clone(&catalog), own),
                ).unwrap();
                let config = model.config().clone();
                let a = fixture(FILE, &format!("{PRODUCT}.a"));
                let b = fixture(FILE, &format!("{PRODUCT}.b"));
                let record = LowRankRecord {
                    a: upload(&*backend, DType::F32, &a),
                    b: upload(&*backend, DType::F32, &b),
                    rank: RANK,
                    scale: SCALE,
                };
                let product = ProductKey::parse(PRODUCT).unwrap();
                let model = model.with_term_records::<LowRank>(BTreeMap::from([(product, (record, AddAt::Rounded))])).unwrap();
                Trainer::new(
                    (Arc::clone(&backend), backend.new_queue().unwrap()),
                    (model, config), vec![key(PRODUCT)], (CrossEntropy, adam()),
                ).chunks(NonZeroUsize::new(3).unwrap())
            };
            let owner = Arc::new(store_at(
                &*backend, &routing_source, &catalog, &placement, 0, $layers * $owners.iter().filter(|&&id| id == 0).count(),
            ));
            let examples = update();
            for keeping in [true, false] {
                let pass: ExpertParallel<_, Experts, _, _> = ExpertParallel::new(
                    Arc::clone(&backend), placement.clone(), Arc::clone(&links), Arc::clone(&owner),
                );
                let mut split = make(Arc::clone(&owner), &routing_source).keeping(keeping).with_passes(((), pass));
                let mut solo = make(Arc::new(Resident::load(
                    &*backend, &SourceReader::new(Arc::clone(&catalog), &weights),
                    catalog.layers().flat_map(|(layer, records)| records.ids().map(move |expert| ExpertKey { layer, expert })),
                ).unwrap()), &weights).keeping(keeping);
                let expected = solo.gradients(&examples).unwrap().unwrap();
                let read_grads = |grads: &rheon_train::Gradients<_>| {
                    grads.sums[&key(PRODUCT)].iter().flat_map(|buffer| read(&*backend, DType::F32, buffer)).collect::<Vec<_>>()
                };
                let actual = split.gradients(&examples).unwrap().unwrap();
                if $exact {
                    assert_eq!(actual.loss.to_bits(), expected.loss.to_bits());
                    assert_eq!(read_grads(&actual).into_iter().map(f32::to_bits).collect::<Vec<_>>(),
                               read_grads(&expected).into_iter().map(f32::to_bits).collect::<Vec<_>>(), "gradients, keeping={keeping}");
                } else {
                    near(&[actual.loss], &[expected.loss], 2e-5, "mixed loss");
                    near(&read_grads(&actual), &read_grads(&expected), 3e-5, "mixed gradients");
                }
                let params = |p: Vec<&_>| p.into_iter().flat_map(|b| read(&*backend, DType::F32, b)).collect::<Vec<_>>();
                if $retry && keeping {
                    let before = params(split.model().params(&key(PRODUCT)).unwrap());
                    let armed = if reordered { &interrupt.armed } else { &reject };
                    armed.store(true, Ordering::Relaxed);
                    let failed = split.update(&examples);
                    std::assert_matches!(failed, Err(_));
                    assert!(!armed.load(Ordering::Relaxed));
                    assert_eq!(split.count(), 0);
                    assert_eq!(params(split.model().params(&key(PRODUCT)).unwrap()), before);
                }
                let sent_before = requests.lock().unwrap().len();
                split.update(&examples).unwrap();
                if let Some(abandoned) = *interrupt.refused.lock().unwrap() {
                    assert!(interrupt.claimed.lock().unwrap().contains(&(1, abandoned)));
                }
                solo.update(&examples).unwrap();
                let after = params(split.model().params(&key(PRODUCT)).unwrap());
                let want = params(solo.model().params(&key(PRODUCT)).unwrap());
                if $exact {
                    assert_eq!(after.into_iter().map(f32::to_bits).collect::<Vec<_>>(),
                               want.into_iter().map(f32::to_bits).collect::<Vec<_>>(), "update, keeping={keeping}");
                } else {
                    near(&after, &want, 3e-5, "mixed update");
                }
                let sent = requests.lock().unwrap();
                let run = &sent[sent_before..];
                let partitions = wire(&catalog, run);
                assert!(partitions > 1);
                let forwards = run.iter().filter(|r| r.tag != BACKWARD_TAG).count();
                let backwards = run.iter().filter(|r| r.tag == BACKWARD_TAG).count();
                assert_eq!(forwards, backwards, "backward sends no forward exchange");
                let earlier: std::collections::BTreeSet<_> = sent[..sent_before].iter().filter_map(|r| r.id.map(|id| id.step)).collect();
                let identity: Vec<_> = run.iter().filter_map(|r| r.id.map(|id| (id.step, id.occurrence, id.layer, r.target))).collect();
                assert!(identity.iter().all(|(step, _, _, _)| !earlier.contains(step)));
                let distinct = identity.iter().copied().collect::<std::collections::BTreeSet<_>>();
                assert_eq!(identity.len(), distinct.len());
                let layers: std::collections::BTreeSet<_> = identity.iter().map(|(_, _, layer, _)| *layer).collect();
                assert_eq!(layers.len(), $layers);
                if reordered {
                    let shares: Vec<_> = run.iter().filter(|r| r.id.is_some()).collect();
                    assert!(shares.windows(2).any(|pair|
                        [pair[0].target, pair[1].target] == [1, 2] && pair[0].id == pair[1].id
                    ));
                    let answers = replies.order.lock().unwrap();
                    assert!(identity.iter().any(|(step, _, _, _)| answers.get(step).is_some_and(|ranks| ranks == &[2, 1])));
                }
                let (fwd, bwd): (Vec<_>, _) = run.iter().partition(|frame| frame.tag != BACKWARD_TAG);
                let tally = |frames: Vec<&Sent>, len: fn(&Sent) -> usize| frames.iter().map(|frame| len(frame)).sum::<usize>();
                eprintln!(
                    "keeping={keeping} ranks={:?}: forward requests={} replies={}; backward requests={} replies={} pick_rows={partitions}",
                    $owners,
                    tally(fwd.clone(), |frame| frame.request), tally(fwd, |frame| frame.expected),
                    tally(bwd.clone(), |frame| frame.request), tally(bwd, |frame| frame.expected),
                );
            }
            links.stop(Some(Instant::now() + Duration::from_secs(2))).unwrap();
            for worker in workers {
                assert!(worker.join().unwrap().unwrap() > 0);
            }
        });
    }};
}

#[test]
fn two_cpu_ranks() {
    use rheon_backend_cpu::Backend;
    run_split!(
        1,
        Backend::new(),
        Fused,
        PickWeight::Output,
        [0, 1, 1],
        true,
        true,
        [(1, Backend::new(), 2)]
    );
}

#[test]
fn three_cpu_ranks() {
    use rheon_backend_cpu::Backend;
    run_split!(
        1,
        Backend::new(),
        HostScores,
        PickWeight::Activation,
        [1, 2, 1],
        true,
        true,
        [(1, Backend::new(), 2), (2, Backend::new(), 1)]
    );
}

#[cfg(target_os = "macos")]
#[test]
fn a_metal_router_with_a_cpu_owner() {
    run_split!(
        1,
        rheon_backend_metal::Backend::new().unwrap(),
        Soft,
        PickWeight::Output,
        [1, 0, 1],
        false,
        true,
        [(1, rheon_backend_cpu::Backend::new(), 2)]
    );
}

#[cfg(target_os = "macos")]
#[test]
fn a_cpu_router_with_a_metal_owner() {
    run_split!(
        1,
        rheon_backend_cpu::Backend::new(),
        HostScores,
        PickWeight::Activation,
        [1, 0, 1],
        false,
        false,
        [(1, rheon_backend_metal::Backend::new().unwrap(), 2)]
    );
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "needs a Vulkan device"]
fn routing_on_vulkan() {
    run_split!(
        1,
        rheon_backend_vulkan::Backend::new().unwrap(),
        HostScores,
        PickWeight::Activation,
        [1, 0, 1],
        false,
        false,
        [(1, rheon_backend_cpu::Backend::new(), 2)]
    );
}

#[test]
#[ignore = "needs a CUDA device"]
fn routing_on_cuda() {
    run_split!(
        1,
        rheon_backend_cuda::Backend::new().unwrap(),
        Soft,
        PickWeight::Output,
        [1, 0, 1],
        false,
        false,
        [(1, rheon_backend_cpu::Backend::new(), 2)]
    );
}

#[test]
fn split_packed_on_cpu() {
    run_split!(
        1,
        rheon_backend_cpu::Backend::new(),
        Soft,
        PickWeight::Output,
        [1, 0, 1],
        true,
        false,
        [(1, rheon_backend_cpu::Backend::new(), 2)]
    );
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "needs a Vulkan device"]
fn owning_on_vulkan() {
    run_split!(
        1,
        rheon_backend_cpu::Backend::new(),
        HostScores,
        PickWeight::Activation,
        [1, 0, 1],
        false,
        false,
        [(1, rheon_backend_vulkan::Backend::new().unwrap(), 2)]
    );
}

#[test]
#[ignore = "needs a CUDA device"]
fn owning_on_cuda() {
    run_split!(
        1,
        rheon_backend_cpu::Backend::new(),
        Soft,
        PickWeight::Output,
        [1, 0, 1],
        false,
        false,
        [(1, rheon_backend_cuda::Backend::new().unwrap(), 2)]
    );
}

#[test]
fn two_layers_split_over_cpu_ranks() {
    use rheon_backend_cpu::Backend;
    run_split!(
        2,
        Backend::new(),
        Fused,
        PickWeight::Output,
        [0, 1, 1],
        true,
        false,
        [(1, Backend::new(), 2)]
    );
}
