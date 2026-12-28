//! Expert adapter updates on the resident decoder, with real requests and owner-local optimizer state.

use std::{
    sync::Mutex,
    thread,
    time::{Duration, Instant},
};

use rheon::transport::{Request as _, Serves, inproc};
use rheon_layers::ffn::Projection;
use rheon_parallel_expert::{
    Linked, OwnerVersion, Placement, Provides as _, UPDATE_BACKWARD, UPDATE_CONTROL,
    UPDATE_FORWARD, UPDATE_HEAD, serve_updates,
};
use rheon_train_experts::{Layout, Owner, Product, Ranks};

use super::{
    adapters_local::{adapter, records, resident_at, terms_at},
    *,
};

/// Rejects the prepare reply after the owner has actually made its candidate.
struct LosePrepare {
    link: inproc::Server,
    reject: Arc<AtomicBool>,
    sent: Arc<Mutex<Vec<(u64, usize, usize)>>>,
}

impl Serves for LosePrepare {
    type Request = <inproc::Server as Serves>::Request;

    fn next(&self, until: Option<Instant>) -> Result<Option<Self::Request>> {
        self.link.next(until)
    }

    fn reply(&self, request: Self::Request, bytes: &[u8]) -> Result<()> {
        self.sent
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push((request.tag(), request.bytes().len(), bytes.len()));
        if request.tag() == UPDATE_CONTROL
            && request.bytes().first() == Some(&2)
            && self.reject.swap(false, Ordering::Relaxed)
        {
            return self
                .link
                .fail(request, "fixture lost a completed prepare reply");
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

macro_rules! compare {
    ($lead:expr, $route:ty, $weight:expr, $placement:expr, $keep:literal, $mixed:literal, $exact:literal,
     [$(($rank:literal, $peer:expr)),* $(,)?]) => {{
        let backend = Arc::new($lead);
        let (desc, weights) = described_layers::<$route, OnHost>($weight, 1);
        let names = desc.experts().unwrap();
        let placement = Placement::new(0, names.iter().map(|(n, _)| (n.layer, $placement.to_vec())).collect());
        let solo = Placement::new(0, names.iter().map(|(n, _)| (n.layer, vec![0; COUNT])).collect());
        let mut split_weights = described_layers::<$route, OnHost>($weight, 1).1;
        for (layer, _) in &names {
            for (e, matrices) in layer.experts.iter().enumerate() {
                let key = ExpertKey { layer: layer.layer, expert: u16::try_from(e).unwrap() };
                if placement.owner(key) != 0 {
                    for name in matrices {
                        assert!(split_weights.extras.tensors.remove(&format!("{name}.weight")).is_some());
                    }
                }
            }
        }
        let catalog = expert_catalog(&weights, names);

        let make = |store, source: &WeightsOf| {
            let model = spec::build_with(
                described_layers::<$route, OnHost>($weight, 1).0, Arc::clone(&backend), &Dense, source,
                (Arc::clone(&catalog), store),
            ).unwrap();
            let config = model.config().clone();
            let a = fixture(FILE, &format!("{PRODUCT}.a"));
            let b = fixture(FILE, &format!("{PRODUCT}.b"));
            let record = LowRankRecord {
                a: upload(&*backend, DType::F32, &a),
                b: upload(&*backend, DType::F32, &b),
                rank: RANK, scale: SCALE,
            };
            let model = model.with_term_records::<LowRank>(BTreeMap::from([
                (ProductKey::parse(PRODUCT).unwrap(), (record, AddAt::Rounded)),
            ])).unwrap();
            let keys = if $mixed { vec![key(PRODUCT)] } else { vec![] };
            Trainer::new(
                (Arc::clone(&backend), backend.new_queue().unwrap()),
                (model, config), keys, (CrossEntropy, adam()),
            ).chunks(NonZeroUsize::new(3).unwrap()).keeping($keep)
        };

        let local_store = resident_at(&*backend, &catalog, &split_weights, &placement, 0);
        let local_terms = terms_at(&*backend, &catalog, &placement, 0);
        let local = Arc::new(Owner::<_, _, LowRank, _, _>::new(
            0, (Arc::clone(&backend), backend.new_queue().unwrap()), Arc::clone(&catalog),
            Arc::clone(&local_store), (local_terms, adam()),
        ).unwrap());
        let only_store = resident_at(&*backend, &catalog, &weights, &solo, 0);
        let only_terms = terms_at(&*backend, &catalog, &solo, 0);
        let only = Arc::new(Owner::<_, _, LowRank, _, _>::new(
            0, (Arc::clone(&backend), backend.new_queue().unwrap()), Arc::clone(&catalog),
            Arc::clone(&only_store), (only_terms, adam()),
        ).unwrap());
        let no_peers = Arc::new(());
        let work_only = Ranks::new(Arc::clone(&only), Arc::clone(&no_peers), &solo, BTreeMap::new()).unwrap();
        let pass = work_only.into_pass();
        let mut frozen = make(Arc::clone(&only_store), &weights);
        let mut expected = make(only_store, &weights).with_passes(pass);
        let examples = update();
        #[allow(unused_mut, reason = "the zero-peer control uses the same fixture")]
        let mut actual_owners = records(&local, OwnerVersion::default());
        let initial = records(&only, OwnerVersion::default());
        let lost = Arc::new(AtomicBool::new(false));
        let sent = Arc::new(Mutex::new(Vec::<(u64, usize, usize)>::new()));

        thread::scope(|_scope| {
            #[allow(unused_mut, reason = "the zero-peer control uses the same fixture")]
            let (mut links, mut layouts) = (BTreeMap::new(), BTreeMap::new());
            #[allow(unused_mut, reason = "the zero-peer control uses the same fixture")]
            let mut workers: Vec<(thread::ScopedJoinHandle<'_, Result<usize>>, Box<dyn Fn(OwnerVersion) -> BTreeMap<Product, Vec<f32>>>)> = Vec::new();
            $(
                let peer = Arc::new($peer);
                let store = resident_at(&*peer, &catalog, &weights, &placement, $rank);
                let terms = terms_at(&*peer, &catalog, &placement, $rank);
                let owner = Arc::new(Owner::<_, _, LowRank, _, _>::new(
                    $rank, (Arc::clone(&peer), peer.new_queue().unwrap()), Arc::clone(&catalog), store, (terms, adam()),
                ).unwrap());
                actual_owners.extend(records(&owner, OwnerVersion::default()));
                let (client, server) = inproc::link();
                let server = LosePrepare {
                    link: server,
                    reject: if $rank == $placement.iter().copied().max().unwrap() { Arc::clone(&lost) } else { Arc::default() },
                    sent: Arc::clone(&sent),
                };
                let advertised = owner.layout().bytes().to_vec();
                let layout = Layout::from_bytes(&advertised).unwrap();
                assert_eq!(&layout, owner.layout());
                layouts.insert($rank, layout);
                links.insert($rank, client);
                let serving = Arc::clone(&owner);
                let worker = _scope.spawn(move || serve_updates(&server, &*peer, &*serving));
                workers.push((worker, Box::new(move |version| records(&owner, version)) as Box<dyn Fn(OwnerVersion) -> _>));
            )*
            assert_eq!(actual_owners, initial);
            let links = Arc::new(Linked::<_, inproc::Requester>::new(links));
            let work = Ranks::new(Arc::clone(&local), Arc::clone(&links), &placement, layouts).unwrap();
            let pass = work.into_pass();
            let mut actual = make(local_store, &split_weights).with_passes(pass);

            // A pure preview cannot affect any owner's selected terms or moments.
            let preview = actual.gradients(&examples).unwrap().unwrap();
            let control = expected.gradients(&examples).unwrap().unwrap();
            assert_eq!(preview.sums.len(), usize::from($mixed));
            if $exact {
                assert_eq!(preview.loss.to_bits(), control.loss.to_bits());
            } else {
                near(&[preview.loss], &[control.loss], 2e-5, "preview loss");
            }
            if $mixed {
                let read_grads = |grads: &rheon_train::Gradients<_>| {
                    grads.sums[&key(PRODUCT)].iter()
                        .flat_map(|buffer| read(&*backend, DType::F32, buffer)).collect::<Vec<_>>()
                };
                let frozen = frozen.gradients(&examples).unwrap().unwrap();
                let (got, want, plain) = (read_grads(&preview), read_grads(&control), read_grads(&frozen));
                if $exact {
                    assert_eq!(got, want, "routing terms' gradients");
                    assert_eq!(got, plain, "zero terms preserve the frozen model's gradients");
                    assert_eq!(preview.loss.to_bits(), frozen.loss.to_bits());
                } else {
                    near(&got, &want, 3e-5, "routing terms' gradients");
                    near(&got, &plain, 3e-5, "zero terms and the frozen model's gradients");
                }
            }
            assert_eq!(actual.count(), 0);
            if !workers.is_empty() {
                lost.store(true, Ordering::Relaxed);
                std::assert_matches!(actual.update(&examples), Err(_));
                assert!(!lost.load(Ordering::Relaxed));
                assert_eq!(actual.count(), 0);
                let mut after_failure = records(&local, OwnerVersion::default());
                for (_, snapshots) in &workers {
                    after_failure.extend(snapshots(OwnerVersion::default()));
                }
                assert_eq!(after_failure, initial);
            }

            for count in 1..=2 {
                let want = expected.update(&examples).unwrap().unwrap();
                let actual_loss = actual.update(&examples).unwrap().unwrap();
                if $exact {
                    assert_eq!(actual_loss.to_bits(), want.to_bits(), "loss across owners");
                } else {
                    near(&[actual_loss], &[want], 2e-5, "loss across owners");
                }
                if $mixed {
                    let values = |buffers: Vec<&_>| buffers.into_iter()
                        .flat_map(|buffer| read(&*backend, DType::F32, buffer)).collect::<Vec<_>>();
                    let got = values(actual.model().params(&key(PRODUCT)).unwrap());
                    let want = values(expected.model().params(&key(PRODUCT)).unwrap());
                    if $exact {
                        assert_eq!(got, want, "routing terms after update");
                    } else {
                        near(&got, &want, 3e-5, "routing terms after update");
                    }
                    if count == 1 {
                        let loss = frozen.update(&examples).unwrap().unwrap();
                        let plain = values(frozen.model().params(&key(PRODUCT)).unwrap());
                        if $exact {
                            assert_eq!(actual_loss.to_bits(), loss.to_bits());
                            assert_eq!(got, plain, "zero terms preserve the frozen model's update");
                        } else {
                            near(&got, &plain, 3e-5, "zero terms and the frozen model's update");
                        }
                    }
                }
                assert_eq!(actual.count(), count);
                    let actual_version = actual.passes().work().selected();
                let expected_version = expected.passes().work().selected();
                let mut observed = records(&local, actual_version);
                for (_, snapshots) in &workers {
                    observed.extend(snapshots(actual_version));
                }
                let expected_records = records(&only, expected_version);
                assert_ne!(expected_records, initial, "expert parameters or moments must change");
                assert_eq!(observed.keys().collect::<Vec<_>>(), expected_records.keys().collect::<Vec<_>>());
                for (key, values) in &expected_records {
                    if $exact {
                        assert_eq!(observed[key], *values, "{key:?}");
                    } else {
                        near(&observed[key], values, 4e-5, "expert tensors and Adam state");
                    }
                }
            }

            links.stop(Some(Instant::now() + Duration::from_secs(2))).unwrap();
            for (worker, _) in workers {
                assert!(worker.join().unwrap().unwrap() > 0);
            }
            let sent = sent.lock().unwrap();
            if !sent.is_empty() {
                let mut counted: BTreeMap<u64, (usize, usize, usize)> = BTreeMap::new();
                for &(tag, request, reply) in &*sent {
                    let sum = counted.entry(tag).or_default();
                    sum.0 += 1;
                    sum.1 += request;
                    sum.2 += reply;
                    if tag == UPDATE_BACKWARD && !$mixed {
                        assert_eq!(reply, UPDATE_HEAD + 16, "expert-only backward returns no tensors");
                    }
                }
                assert!(counted[&UPDATE_FORWARD].0 >= counted[&UPDATE_BACKWARD].0);
                eprintln!("framed tag -> (count, request bytes, reply bytes): {counted:?}");
            }
        });
    }};
}

/// One owner, no earlier adapters, with activation weighting.
#[test]
fn adapters_one_cpu() {
    use rheon_backend_cpu::Backend;
    compare!(
        Backend::new(),
        HostScores,
        PickWeight::Activation,
        [0, 0, 0],
        false,
        false,
        true,
        []
    );
}

/// A kept, mixed update, again after a peer's prepared reply is lost.
#[test]
fn adapters_two_cpu() {
    use rheon_backend_cpu::Backend;
    compare!(
        Backend::new(),
        Fused,
        PickWeight::Output,
        [0, 1, 1],
        true,
        true,
        true,
        [(1, Backend::new())]
    );
}

/// Three uneven ranks, including a routing rank with no experts.
#[test]
fn adapters_three_cpu() {
    use rheon_backend_cpu::Backend;
    compare!(
        Backend::new(),
        HostScores,
        PickWeight::Activation,
        [1, 2, 1],
        false,
        false,
        true,
        [(1, Backend::new()), (2, Backend::new())]
    );
}

/// Both roles use the same linked fixture and independent CPU-owner control.
macro_rules! heterogeneous {
    ($gpu:expr) => {{
        use rheon_backend_cpu::Backend as Cpu;
        compare!(
            $gpu,
            Fused,
            PickWeight::Output,
            [0, 1, 1],
            true,
            true,
            false,
            [(1, Cpu::new())]
        );
        compare!(
            Cpu::new(),
            HostScores,
            PickWeight::Activation,
            [1, 2, 1],
            false,
            false,
            false,
            [(1, $gpu), (2, Cpu::new())]
        );
    }};
}

#[cfg(target_os = "macos")]
#[test]
fn adapters_metal() {
    heterogeneous!(rheon_backend_metal::Backend::new().unwrap());
}

#[test]
#[ignore = "needs a CUDA device"]
fn adapters_cuda() {
    heterogeneous!(rheon_backend_cuda::Backend::new().unwrap());
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "needs a Vulkan device"]
fn adapters_vulkan() {
    heterogeneous!(rheon_backend_vulkan::Backend::new().unwrap());
}

/// Both versions resume onto fresh owners, trainer and links.
macro_rules! checkpoint_case {
    (@routing false, $model:ident, $backend:ident) => { $model };
    (@routing true, $model:ident, $backend:ident) => {{
        let a = upload(&*$backend, DType::F32, &fixture(FILE, &format!("{PRODUCT}.a")));
        let b = upload(&*$backend, DType::F32, &fixture(FILE, &format!("{PRODUCT}.b")));
        let record = LowRankRecord { a, b, rank: RANK, scale: SCALE };
        $model.with_term_records::<LowRank>(BTreeMap::from([
            (ProductKey::parse(PRODUCT).unwrap(), (record, AddAt::Rounded)),
        ])).unwrap()
    }};
    ($mixed:tt) => {{
    use rheon_backend_cpu::Backend;
    use rheon_layers::base::Version;
    use rheon_train::{CheckpointError, RestoresOwners as _, Run};

    let backend = Arc::new(Backend::new());
    let (desc, weights) = described::<Fused, OnHost>(PickWeight::Output);
    let names = desc.experts().unwrap();
    let placement = Placement::new(
        0,
        names
            .iter()
            .map(|(n, _)| (n.layer, vec![0, 1, 1]))
            .collect(),
    );
    let catalog = expert_catalog(&weights, names);
    let with_scale = |rank, scale| {
        let resident = resident_at(&*backend, &catalog, &weights, &placement, rank);
        let mut terms = if rank == 0 || $mixed {
            terms_at(&*backend, &catalog, &placement, rank)
        } else {
            BTreeMap::new()
        };
        for term in terms.values_mut() {
            term.scale = scale;
        }
        Arc::new(
            Owner::<_, _, LowRank, _, _>::new(
                rank,
                (Arc::clone(&backend), backend.new_queue().unwrap()),
                Arc::clone(&catalog),
                resident,
                (terms, adam()),
            )
            .unwrap(),
        )
    };
    let make_owner = |rank| with_scale(rank, SCALE);
    let build = |(local, peer): (
        &Arc<Owner<_, _, LowRank, _, _>>,
        &Arc<Owner<_, _, LowRank, _, _>>,
    ),
                 link: inproc::Requester,
                 keep| {
        let model = spec::build_with(
            described::<Fused, OnHost>(PickWeight::Output).0,
            Arc::clone(&backend),
            &Dense,
            &weights,
            (Arc::clone(&catalog), Arc::clone(&local.store)),
        )
        .unwrap();
        let config = model.config().clone();
        let model = checkpoint_case!(@routing $mixed, model, backend);
        let provider = Arc::new(Linked::new(BTreeMap::from([(1, link)])));
        let work = Ranks::new(
            Arc::clone(local),
            Arc::clone(&provider),
            &placement,
            BTreeMap::from([(1, peer.layout().clone())]),
        )
        .unwrap();
        let pass = work.into_pass();
        Trainer::new(
            (Arc::clone(&backend), backend.new_queue().unwrap()),
            (model, config),
            if $mixed { vec![key(PRODUCT)] } else { vec![] },
            (CrossEntropy, adam()),
        )
        .chunks(NonZeroUsize::new(3).unwrap())
        .keeping(keep)
        .with_passes(pass)
    };

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("training");
    let base = Version {
        name: "fixture".into(),
        revision: "1".into(),
    };
    let examples = update();
    let (local, peer) = (make_owner(0), make_owner(1));
    let expected = thread::scope(|scope| {
        let (client, server) = inproc::link();
        let (serving, device) = (Arc::clone(&peer), Arc::clone(&backend));
        let worker = scope.spawn(move || serve_updates(&server, &*device, &*serving));
        let mut trainer = build((&local, &peer), client, true);
        trainer.update(&examples).unwrap();

        let mut run = Run::create(&path, "expert terms", &base).unwrap();
        let version = trainer.passes().work().selected();
        std::assert_matches!(
            trainer.save(&mut run, "partial"),
            Err(CheckpointError::Owners)
        );
        std::assert_matches!(
            trainer.save_with_owners(&mut run, "partial", |run, g| {
                Ok(vec![local.save(run, g, version)?])
            }),
            Err(CheckpointError::Owners)
        );
        assert_eq!(run.manifest().generation, 0);
        trainer
            .save_with_owners(&mut run, "after one", |run, g| {
                Ok(vec![
                    local.save(run, g, version)?,
                    peer.save(run, g, version)?,
                ])
            })
            .unwrap();
        assert_eq!(run.manifest().owners.len(), 3);
        assert_eq!(
            run.read("trainer", "terms.safetensors").unwrap().tensors.is_empty(),
            !$mixed,
        );

        // Another live owner with the same rank and stable layout cannot stand in.
        let detached = make_owner(1);
        detached.prepare_resume(&run).unwrap().restore();
        let kept = run.manifest().generation;
        std::assert_matches!(
            trainer.save_with_owners(&mut run, "wrong peer", |run, g| {
                Ok(vec![
                    local.save(run, g, version)?,
                    detached.save(run, g, version)?,
                ])
            }),
            Err(CheckpointError::Owners)
        );
        assert_eq!(run.manifest().generation, kept);

        let loss = trainer.update(&examples).unwrap().unwrap();
        let selected = trainer.passes().work().selected();
        let files = trainer.files(&run, kept, "continued").unwrap()
            .map(|(_, file)| file.tensors);
        trainer
            .passes()
            .provider()
            .stop(Some(Instant::now() + Duration::from_secs(2)))
            .unwrap();
        worker.join().unwrap().unwrap();
        (loss, records(&local, selected), records(&peer, selected), files)
    });

    let (routed, owned) = (make_owner(0), make_owner(1));
    thread::scope(|scope| {
        let run = Run::open(&path, &base).unwrap();
        let (client, server) = inproc::link();
        let mut trainer = build((&routed, &owned), client, false);
        let before = records(&routed, OwnerVersion::default());
        std::assert_matches!(trainer.go_on(&run), Err(CheckpointError::Owners));
        std::assert_matches!(
            trainer.go_on_with_owners(&run, routed.prepare_resume(&run).unwrap()),
            Err(CheckpointError::Owners)
        );
        let wrong_scale = with_scale(0, SCALE * 2.0);
        std::assert_matches!(
            wrong_scale.prepare_resume(&run).map(drop),
            Err(CheckpointError::Owners)
        );
        let detached = make_owner(1);
        std::assert_matches!(
            trainer.go_on_with_owners(
                &run,
                (
                    routed.prepare_resume(&run).unwrap(),
                    detached.prepare_resume(&run).unwrap()
                )
            ),
            Err(CheckpointError::Owners)
        );
        assert_eq!(trainer.count(), 0);
        assert_eq!(records(&routed, OwnerVersion::default()), before);
        let stages = [&*routed, &*owned]
            .into_iter()
            .map(|owner| owner.prepare_resume(&run).unwrap())
            .collect::<Vec<_>>();
        assert_eq!(
            trainer.go_on_with_owners(&run, stages).unwrap(),
            "after one"
        );
        assert_eq!(trainer.count(), 1);

        let (serving, device) = (Arc::clone(&owned), Arc::clone(&backend));
        let worker = scope.spawn(move || serve_updates(&server, &*device, &*serving));
        let actual = trainer.update(&examples).unwrap().unwrap();
        let selected = trainer.passes().work().selected();
        assert_eq!(actual.to_bits(), expected.0.to_bits());
        assert_eq!(records(&routed, selected), expected.1);
        assert_eq!(records(&owned, selected), expected.2);
        let files = trainer.files(&run, run.manifest().generation, "continued").unwrap()
            .map(|(_, file)| file.tensors);
        assert_eq!(files, expected.3);
        trainer
            .passes()
            .provider()
            .stop(Some(Instant::now() + Duration::from_secs(2)))
            .unwrap();
        worker.join().unwrap().unwrap();
    });
    }};
}

/// Plain `NoTerm` routing and a peer without adapters both participate in a complete save.
#[test]
fn expert_adapter_checkpoint_cpu() {
    checkpoint_case!(false);
}

/// Mixed routing and expert updates resume both Adam states, including the remote owner's.
#[test]
fn mixed_expert_adapter_checkpoint_cpu() {
    checkpoint_case!(true);
}

/// An accepted, partially recorded backward cannot be prepared after execution fails.
#[test]
fn a_failed_expert_execution_invalidates_its_attempt_cpu() {
    use rheon_backend_cpu::Backend;
    use rheon_core::pass::TrainAttempt;
    use rheon_parallel_expert::{
        Asked, AskedBackward, BackwardId, PickGradients, Update, UpdateOwner,
    };

    let backend = Arc::new(Backend::new());
    let (desc, weights) = described::<Fused, OnHost>(PickWeight::Output);
    let names = desc.experts().unwrap();
    let catalog = expert_catalog(&weights, names);
    let (layer, layer_records) = catalog.layers().next().unwrap();
    let width = layer_records.params().hidden;
    let key = ExpertKey { layer, expert: 0 };
    let reader = SourceReader::new(Arc::clone(&catalog), &weights);
    let reject = Arc::new(AtomicBool::new(false));
    let store = TrainingStore {
        backend: Arc::clone(&backend),
        resident: Resident::load(&*backend, &reader, [key]).unwrap(),
        reject: Arc::clone(&reject),
        requests: Arc::default(),
    };
    let p = layer_records.params();
    let product = Product {
        key,
        projection: Projection::Down,
    };
    let terms = BTreeMap::from([(product, adapter(&*backend, p.hidden, p.intermediate, 0))]);
    let owner = Owner::<_, _, LowRank, _, _>::new(
        0,
        (Arc::clone(&backend), backend.new_queue().unwrap()),
        catalog,
        store,
        (terms, adam()),
    )
    .unwrap();
    let bytes = pattern(width, 31)
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect::<Vec<_>>();
    let asked = || Asked {
        layer,
        arithmetic: RecordArithmetic::default(),
        picks: Picks {
            rows: 1,
            picks: vec![(
                PickId {
                    row: 0,
                    position: 0,
                },
                0,
            )],
            weights: vec![0.7],
        },
        x: &bytes,
    };
    let base = OwnerVersion::default();
    let attempt = Update {
        attempt: TrainAttempt { id: 1, base: 0 },
        base,
    };
    let id = BackwardId {
        step: 3,
        occurrence: 1,
        layer,
    };
    owner.begin(attempt, owner.layout().bytes()).unwrap();
    UpdateOwner::forward(&owner, attempt, id, asked()).unwrap();
    reject.store(true, Ordering::Relaxed);

    let backward = |id| AskedBackward {
        id,
        asked: asked(),
        dy: &bytes,
        out: PickGradients {
            inputs: None,
            weights: None,
        },
    };
    std::assert_matches!(UpdateOwner::backward(&owner, attempt, backward(id)), Err(_));
    assert!(!reject.load(Ordering::Relaxed));
    std::assert_matches!(owner.prepare(attempt), Err(_));
    std::assert_matches!(owner.read(attempt.candidate().unwrap(), |_| ()), Err(_));

    let retry = Update {
        attempt: TrainAttempt { id: 2, base: 0 },
        base,
    };
    owner.begin(retry, owner.layout().bytes()).unwrap();
    UpdateOwner::forward(&owner, retry, id, asked()).unwrap();
    UpdateOwner::backward(&owner, retry, backward(id)).unwrap();
    owner.prepare(retry).unwrap();
    assert_ne!(
        records(&owner, base),
        records(&owner, retry.candidate().unwrap())
    );
}
