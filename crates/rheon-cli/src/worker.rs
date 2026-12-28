//! `worker`: a host that works for a leader on another, from one session to the next: it serves experts from its devices, or passes on what
//! others say. What each session came to is a line of JSON on standard output.

use std::{fmt::Display, io, path::PathBuf, sync::mpsc};

use rheon::{
    Blocks, Experts, FromFiles,
    builder::{
        ExpertBackend, HasExperts, ServedExperts, Worker,
        guesser::{Lookahead, Routers},
        worker::{Idle, ModelFiles, Serves, ServiceDid, SessionEnded, WorkerHandle},
    },
    cluster::{
        Host,
        join::{Join, Stopper},
    },
    cpu,
    family::{self, StoredAs},
    layers::moe::RunsExperts,
    safetensors::{Checkpoint, Mmap},
};
use rheon_transport_jaccl::builder::OpensRdma;
use serde_json::{Value, json};
use tokio::{runtime::Runtime, sync::oneshot};

use crate::{
    Command, CommandError, Configured, Failure, Head, Io, Linking, Mapped, RoutedTuning, Target,
    Told,
    config::{File, Works},
    hosts::{Beside, Joins, Others, Part, check_ports, unread},
    kept_for_router,
    platform::{Copied, Platform, copied},
    run::open_outputs,
    serve::Stop,
    settings::{Layers, cluster, link, said::Said, store::AnyCache},
};

/// Serves the experts of `M`, stored in format `Q`, from `device`, as `told`, and from those beside it that `part` has.
#[expect(clippy::needless_pass_by_value, reason = "as every command has it")]
pub fn serves<B, M, Q, K>(
    command: &Command,
    tensors: Mapped,
    told: Told<M>,
    device: Target<B>,
    part: Part,
    head: &Head,
    io: &mut Io<'_>,
) -> Result<(), Failure>
where
    B: Platform + Blocks + ExpertBackend<M::Experts>,
    M: Configured<Tuning = RoutedTuning> + ServesEach<Q> + Routers<Q>,
    M::Kind: HasExperts,
    Q: FromFiles,
    K: Linking,
    <M::Experts as Experts>::By: RunsExperts<B, M::Experts>,
{
    let Part::Works(joins) = part else {
        return Err(CommandError::Worker.into());
    };
    let Joins {
        leader,
        connect,
        mut others,
    } = *joins;
    let model = command.model()?;
    let folders = [Some(&model.dir), model.experts.as_ref()].into_iter();
    let reads = folders.flatten().chain(head.files.read_by(head.role));
    let reads: Vec<_> = reads.map(PathBuf::as_path).collect();
    drop(open_outputs(&[], &reads, &head.files.kept())?);

    let Told { options, tuning } = told;
    let agreement = tuning.agreement;
    let (cache, guesser, _) = tuning.experts.chosen();
    let experts = |cache, guesser| {
        let experts = ServedExperts::of_model::<M>(tensors.clone().stored_as::<Q>())
            .with_options(|_| options.clone())
            .cached_in(cache)
            .guessed_by(guesser);
        agreement.tune_served(experts)
    };
    let worker = Worker::on(&device.host());

    let stops = Stops::by(io.stop.take())?;
    let (ended, sessions) = mpsc::channel();
    let join = Join::to(&leader);
    let handle = if others.is_empty() {
        let name = device.id().name();
        worker
            .connecting(B::kinds(&head.link, K::opens()))
            .with_connect_limit(connect)
            .serving(&device, experts(cache, guesser))
            .on_session_ended(move |session| {
                let line = line(session, |served| json!({&name: served.report()}));
                drop(ended.send(line));
            })
            .start(join)?
    } else {
        let first = Beside {
            device,
            cache,
            guesser,
        };
        B::among(&mut others).insert(0, first);
        // On any backend, as each may be asked with others or alone. So one that is asked alone doesn't read in place either.
        let worker = worker
            .connecting(copied(&head.link, K::opens()))
            .with_connect_limit(connect);
        let ended = move |session| {
            let line = line(session, |did: Vec<ServiceDid>| {
                did.into_iter().map(|did| (did.name, did.report)).collect()
            });
            drop(ended.send(line));
        };
        M::start_each(worker, others, experts, ended, join)?
    };
    let mut started = json!({"works_for": leader});
    if let Some(adapter) = head.adapter.get() {
        started["device"] = adapter.clone();
    }
    writeln!(io.stderr, "{}", head.report(started))?;
    until_stopped(handle, stops, &sessions, io)
}

/// Passes on what others say, as `file` says, whose settings `said` has, over kinds of network opened as `K` opens them.
pub fn passes_on<K: Linking>(
    file: &File<Works>,
    said: &Said,
    io: &mut Io<'_>,
) -> Result<(), Failure> {
    check_ports(file)?;
    let mut settings = said.over(Layers::new(), None)?.settings()?;
    let link = settings.section::<link::Tuning>()?;
    let connect = settings.section::<cluster::Joining>()?.connect();
    unread(said, &[(None, &settings)], &file.path)?;
    let affinity = kept_for_router(&link)?;

    // Whatever its devices are, nothing of a network that only passes messages on is theirs.
    let worker = Worker::on(&Host::described(file.host.clone()))
        .connecting(cpu::Backend::kinds(&link, K::opens()))
        .with_connect_limit(connect);
    let stops = Stops::by(io.stop.take())?;
    let (ended, sessions) = mpsc::channel();
    let handle = worker
        .on_session_ended(move |session| drop(ended.send(line(session, |()| Value::Null))))
        .start(Join::to(&file.does.leader))?;
    let started = json!({
        "version": 1, "works_for": file.does.leader, "settings": settings.as_read(), "affinity": affinity,
    });
    writeln!(io.stderr, "{started}")?;
    until_stopped(handle, stops, &sessions, io)
}

/// The experts of `M`, stored in format `Q`, served as settings say.
pub type Kept<M, Q> =
    ServedExperts<ModelFiles<M, Checkpoint<Mmap>, StoredAs<Q>>, AnyCache, Lookahead>;

/// A model whose experts, stored in format `Q`, a worker serves from several devices, on whichever backends this program has.
pub trait ServesEach<Q: FromFiles>: family::Told<Q> + Sized {
    /// Starts `worker`, by `join`, with what `experts` gives on each device that is `on` its host. `ended` hears how each session ended.
    fn start_each<O: OpensRdma>(
        worker: Worker<Idle, Copied<O>>,
        on: Others,
        experts: impl Fn(AnyCache, Lookahead) -> Kept<Self, Q>,
        ended: impl FnMut(SessionEnded<Vec<ServiceDid>>) + Send + 'static,
        join: Join,
    ) -> Result<WorkerHandle, Failure>;
}

/// What `experts` gives, on each of `devices`.
pub fn served<B: Platform, S>(
    devices: Vec<Beside<B>>,
    experts: impl Fn(AnyCache, Lookahead) -> S,
) -> Vec<Serves<B::Driver, S>> {
    let serves = |on: Beside<B>| Serves::on(&on.device, experts(on.cache, on.guesser));
    devices.into_iter().map(serves).collect()
}

/// What a session came to, whose services did what `did` tells, by their devices' names.
fn line<Did>(session: SessionEnded<Did>, did: impl FnOnce(Did) -> Value) -> Value {
    let lost = |how: &str, why: &dyn Display| json!({"session": how, "why": why.to_string()});
    match session {
        SessionEnded::Served(served) => json!({"session": "served", "devices": did(served)}),
        SessionEnded::Unasked => json!({"session": "unasked"}),
        SessionEnded::Refused(why) => lost("refused", &why),
        SessionEnded::Lost(why) => lost("lost", &why),
    }
}

/// Hears that the program is to stop, from before its worker starts: it may take a while until there is one to stop.
struct Stops {
    runtime: Runtime,
    /// Takes what stops the worker, once it has started.
    worker: oneshot::Sender<Stopper>,
}

impl Stops {
    /// By `stop`, or without it by Ctrl-C.
    fn by(stop: Option<oneshot::Receiver<()>>) -> io::Result<Self> {
        let runtime = Runtime::new()?;
        let (worker, started) = oneshot::channel::<Stopper>();
        // Heard before anything starts, whenever the task gets its turn.
        let within = runtime.enter();
        let stop = Stop::by(stop)?;
        drop(within);
        runtime.spawn(async {
            stop.told().await;
            if let Ok(stopper) = started.await {
                stopper.stop();
            }
        });
        Ok(Self { runtime, worker })
    }
}

/// Writes what each of `sessions` came to until the worker was stopped, as `stops` hears, or can't go on.
fn until_stopped(
    handle: WorkerHandle,
    stops: Stops,
    sessions: &mpsc::Receiver<Value>,
    io: &mut Io<'_>,
) -> Result<(), Failure> {
    let Stops { runtime, worker } = stops;
    drop(worker.send(handle.stopper()));

    // Until the worker's thread lets go of what tells of them.
    let mut written = Ok(());
    for session in sessions {
        if written.is_ok() {
            written = writeln!(io.stdout, "{session}").and_then(|()| io.stdout.flush());
        }
        if written.is_err() {
            handle.stopper().stop();
        }
    }
    let ended = handle.wait();
    runtime.shutdown_background();
    ended?;
    Ok(written?)
}
