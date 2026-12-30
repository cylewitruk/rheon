//! Hosts that files describe (`--config`), each a thread, connected on the in-process fabric: a model's experts shared by the devices of one
//! host and of several give one device's ids, a worker goes from one session to the next, and what a file says wrong is refused by name.

use std::{
    io::{BufRead as _, BufReader, Write},
    net::SocketAddr,
    process::{Child, Stdio},
    sync::{Mutex, PoisonError, mpsc::RecvTimeoutError},
    thread::JoinHandle,
    time::{Duration, Instant},
};

use rheon_cli::configured;

use super::*;

/// Longer than anything here takes.
const SOON: Duration = Duration::from_mins(1);

/// What the model, the made-up GLM-5, is told on every host: no extra layer, and room for every expert.
const SETTINGS: &str = "model.drafts = false\nstore.gib = 1\nstore.slots = 15\n";

/// Hosts that share a fabric, their files and the model's folder.
struct Cluster {
    on: OnFabric,
    listener: Arc<TcpListener>,
    made: Made,
    out: Made,
}

/// What the program writes, which others may read meanwhile.
#[derive(Clone, Default)]
struct Shown(Arc<Mutex<Vec<u8>>>);

impl Shown {
    /// All of it so far.
    fn text(&self) -> String {
        String::from_utf8(self.0.lock().unwrap().clone()).unwrap()
    }
}

impl Write for Shown {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        let mut shown = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        shown.write(bytes)
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// A worker on a thread of its own, what it writes, and what stops it.
struct Working {
    stop: oneshot::Sender<()>,
    shown: Shown,
    thread: JoinHandle<Ran>,
}

impl Working {
    /// Stops it once it has said what `count` sessions came to, and gives that, and whatever else it said. A leader may be done with a session a
    /// moment before its worker is.
    #[track_caller]
    fn sessions(self, count: usize) -> Vec<Value> {
        let until = Instant::now() + SOON;
        while self.shown.text().lines().count() < count && !self.thread.is_finished() {
            assert!(Instant::now() < until, "{}", self.shown.text());
            thread::sleep(Duration::from_millis(1));
        }
        // It hears nothing any more if it has ended, which its outcome tells.
        let _ = self.stop.send(());
        let ran = self.thread.join().unwrap();
        ran.outcome.unwrap();
        let lines = ran.stdout.lines();
        lines
            .map(|line| serde_json::from_str(line).unwrap())
            .collect()
    }
}

/// How often a session was served.
fn served(sessions: &[Value]) -> usize {
    let served = sessions
        .iter()
        .filter(|session| session["session"] == "served");
    served.count()
}

impl Cluster {
    fn new() -> Self {
        Self {
            on: OnFabric(Arc::default()),
            listener: Arc::new(TcpListener::bind("127.0.0.1:0").unwrap()),
            made: glm5(&TEXT_FILES),
            out: Made::new("hosts"),
        }
    }

    /// Where workers join.
    fn leader(&self) -> String {
        self.listener.local_addr().unwrap().to_string()
    }

    /// A file of this test.
    fn at(&self, name: &str) -> PathBuf {
        self.out.0.join(name)
    }

    /// The file `text` of the host `name`, which has cables to `leads_to`.
    fn file(&self, name: &str, leads_to: &[&str], text: &str) -> PathBuf {
        let ports = leads_to.iter().map(|other| {
            format!(
                "ports.{other} = {{ to = \"{other}\", rdma = {{ device = \"{name}_{other}\" }} }}\n"
            )
        });
        let ports: String = ports.collect();
        let path = self.at(&format!("{name}.toml"));
        fs::write(&path, format!("name = \"{name}\"\n{ports}{text}")).unwrap();
        path
    }

    /// The file of a host `name` that serves the model's experts from its cores.
    fn serving(&self, name: &str, leads_to: &[&str]) -> PathBuf {
        let (leader, folder) = (self.leader(), at(&self.made.0));
        let text = format!(
            "devices.cores = {{ backend = \"cpu\", memory = \"host\" }}\nleader = \"{leader}\"\n\
             serves = [{{ experts = \"{folder}\", on = \"cores\" }}]\n[settings]\n{SETTINGS}"
        );
        self.file(name, leads_to, &text)
    }

    /// The program with `args` on this thread, as a host of the fabric.
    fn program(&self, args: &[&str], stop: Option<oneshot::Receiver<()>>) -> Ran {
        ran(
            &self.on,
            &self.listener,
            args,
            (stop, None),
            Shown::default(),
        )
    }

    /// `rheon worker` of the file `config`.
    fn worker(&self, config: &Path) -> Working {
        let (stop, stopped) = oneshot::channel();
        let (on, listener) = (self.on.clone(), Arc::clone(&self.listener));
        let config = config.to_owned();
        let shown = Shown::default();
        let writes = shown.clone();
        let thread = thread::spawn(move || {
            let args = ["worker", "--config", at(&config)];
            ran(&on, &listener, &args, (Some(stopped), None), writes)
        });
        Working {
            stop,
            shown,
            thread,
        }
    }

    /// `rheon run` of the file `config` and `more`: its ids and its report.
    fn run(&self, config: &Path, more: &[&str]) -> (Vec<u32>, Value) {
        let input = self.at("in.tok");
        tok::write(&input, &[261, 263, 100, 101]).unwrap();
        let (ids, reported) = (self.at("got.tok"), self.at("report.json"));
        let mut args = vec!["run", "--config", at(config), "--input-tokens", at(&input)];
        args.extend(["--greedy", "--max-tokens", "6"]);
        args.extend(["--output-tokens", at(&ids), "--report", at(&reported)]);
        args.extend(more);
        self.program(&args, None).outcome.unwrap();
        (tok::read(&ids).unwrap(), report(&reported))
    }

    /// `rheon serve` of the file `config`: what it answers to one request, and its report.
    fn serve(&self, config: &Path) -> (Value, Value) {
        let (stop, stopped) = oneshot::channel();
        let (listening, address) = mpsc::channel();
        thread::scope(|scope| {
            let server = scope.spawn(|| {
                let args = ["serve", "--config", at(config), "--id", "made"];
                let args = [&args[..], &["--address", "127.0.0.1:0"]].concat();
                let io = (Some(stopped), Some(listening));
                ran(&self.on, &self.listener, &args, io, Shown::default())
            });
            let answer = completed(address.recv_timeout(SOON).unwrap());
            stop.send(()).unwrap();
            let ran = server.join().unwrap();
            ran.outcome.unwrap();
            // Its report is the last that it writes.
            let report = ran.stderr.lines().last().unwrap();
            (answer, serde_json::from_str(report).unwrap())
        })
    }

    /// Why `args` are refused.
    fn refused(&self, args: &[&str]) -> String {
        self.program(args, None).outcome.unwrap_err().to_string()
    }

    /// That a host alone, whose file has `over` and `settings`, is refused for what `says` says.
    #[track_caller]
    fn refuses(&self, over: &str, settings: &str, says: &str) {
        let input = self.at("in.tok");
        tok::write(&input, &[261, 263]).unwrap();
        let config = self.alone(over);
        let text = fs::read_to_string(&config).unwrap();
        fs::write(&config, format!("{text}{}", Self::settings(settings))).unwrap();
        let args = ["run", "--config", at(&config), "--input-tokens", at(&input)];
        // One that isn't refused ends soon.
        let error = self.refused(&[&args[..], &["--max-tokens", "1"]].concat());
        assert!(error.contains(says), "{error}\nisn't {says}");
    }

    /// What a host alone runs the model on its cores with, beside `text`.
    fn alone(&self, text: &str) -> PathBuf {
        let folder = at(&self.made.0);
        let text = format!(
            "devices.cores = {{ backend = \"cpu\", memory = \"host\" }}\n\
             devices.spare = {{ backend = \"cpu\", memory = \"host\" }}\n{text}\n\
             [model]\nfolder = \"{folder}\"\non = \"cores\"\n"
        );
        self.file("desk", &[], &text)
    }

    /// The settings of a host's file.
    fn settings(more: &str) -> String {
        format!("[settings]\n{SETTINGS}{more}")
    }
}

/// The program with `args` on this thread, a host of `on` that others join at `listener`, stopped by `stop`, whose output is `shown`.
fn ran(
    on: &OnFabric,
    listener: &Arc<TcpListener>,
    args: &[&str],
    (stop, listening): (
        Option<oneshot::Receiver<()>>,
        Option<mpsc::Sender<SocketAddr>>,
    ),
    mut shown: Shown,
) -> Ran {
    HOST.with(|host| *host.borrow_mut() = Some((on.clone(), Arc::clone(listener))));
    let mut stderr = Vec::new();
    let mut io = Io {
        stdin: &mut &b""[..],
        stdout: &mut shown,
        stderr: &mut stderr,
        stop,
        listening,
    };
    let outcome = parse(args).and_then(|command| configured::<Here>(&command, &mut io));
    Ran {
        outcome,
        stdout: shown.text(),
        stderr: String::from_utf8(stderr).unwrap(),
    }
}

/// Everything of an answer to one request at `address`.
fn completed(address: SocketAddr) -> Value {
    let body = json!({"model": "made", "messages": [{"role": "user", "content": "Hi"}], "max_tokens": 4, "temperature": 0});
    let body = body.to_string();
    let mut stream = TcpStream::connect(address).unwrap();
    stream.set_read_timeout(Some(SOON)).unwrap();
    write!(
        stream,
        "POST /v1/chat/completions HTTP/1.1\r\nHost: made\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    let mut answer = String::new();
    stream.read_to_string(&mut answer).unwrap();
    let (head, json) = answer.split_once("\r\n\r\n").unwrap();
    assert!(head.starts_with("HTTP/1.1 200"), "{answer}");
    let answer: Value = serde_json::from_str(json).unwrap();
    answer["choices"][0]["message"].clone()
}

/// A worker that serves behind one that only passes on: a leader that comes twice, and then a server, all have half of the experts there, and say
/// what a host says alone.
#[test]
fn hosts_from_files_give_one_hosts_ids() {
    let cluster = Cluster::new();
    let desk = |over: &str| {
        let folder = at(&cluster.made.0);
        let text = format!(
            "devices.cores = {{ backend = \"cpu\", memory = \"host\" }}\n{over}\n\
             [model]\nfolder = \"{folder}\"\non = \"cores\"\n[settings]\n{SETTINGS}"
        );
        cluster.file("desk", &["relay"], &text)
    };
    let of_shelf = |report: &Value| report["link"]["exchanges"]["shelf.cores"]["served"].clone();
    let serve = |config: &Path| {
        let (answer, report) = cluster.serve(config);
        (answer, of_shelf(&report))
    };
    let alone = desk("");
    let (want, _) = cluster.run(&alone, &[]);
    let (want_answer, _) = serve(&alone);
    assert_ne!(want, [0; 0]);

    let leader = cluster.leader();
    let relay = format!("leader = \"{leader}\"\n");
    let relay = cluster.worker(&cluster.file("relay", &["desk", "shelf"], &relay));
    let shelf = cluster.worker(&cluster.serving("shelf", &["relay"]));

    let shared = desk("listen = \"in the test\"\nexperts.over = [\"cores\", \"shelf.cores\"]");
    let mut reported = Vec::new();
    for _ in 0..2 {
        let (got, report) = cluster.run(&shared, &[]);
        assert_eq!(got, want);
        assert_eq!(report["role"], "lead");
        assert_eq!(report["settings"]["placement"]["helper_share"], 0.5);

        // About half each, over the kind that is preferred.
        let experts = &report["experts"];
        let [here, there] = ["desk.cores", "shelf.cores"].map(|name| experts[name].as_u64());
        let [here, there] = [here.unwrap(), there.unwrap()];
        assert!(here.abs_diff(there) <= 3, "{experts}");
        let network = &report["link"]["exchanges"]["shelf.cores"]["network"];
        let network = network.as_str().unwrap();
        assert!(network.starts_with("jaccl-routed:"), "{network}");
        reported.push(of_shelf(&report));
    }
    let (answer, served_there) = serve(&shared);
    assert_eq!(answer, want_answer);
    reported.push(served_there);

    let sessions = shelf.sessions(3);
    assert_eq!(served(&sessions), 3, "{sessions:?}");
    for session in &sessions {
        let did = &session["devices"]["cores"];
        assert!(did["served"].as_u64() > Some(0), "{session}");
    }
    // The leader has what the worker printed.
    let printed = sessions
        .iter()
        .map(|session| session["devices"]["cores"].clone());
    assert_eq!(reported, printed.collect::<Vec<_>>());
    assert_eq!(relay.sessions(3).len(), 3);
}

/// A worker with two devices, `one`, of the backend `backend`, and the cores as `two`, each with a store of its own: a leader has each run half
/// of the experts, and says what a host says alone.
fn two_devices_of_a_worker_serve(backend: &str) {
    let cluster = Cluster::new();
    let folder = at(&cluster.made.0);
    let desk = |over: &str| {
        let text = format!(
            "devices.cores = {{ backend = \"cpu\", memory = \"host\" }}\n{over}\n\
             [model]\nfolder = \"{folder}\"\non = \"cores\"\n[settings]\n{SETTINGS}"
        );
        cluster.file("desk", &["shelf"], &text)
    };
    let alone = desk("");
    let (want, _) = cluster.run(&alone, &[]);
    let (want_answer, _) = cluster.serve(&alone);

    let leader = cluster.leader();
    let text = format!(
        "devices.one = {{ backend = \"{backend}\", memory = \"host\" }}\n\
         devices.two = {{ backend = \"cpu\", memory = \"host\" }}\nleader = \"{leader}\"\n\
         serves = [{{ experts = \"{folder}\", on = [\"one\", \"two\"] }}]\n[settings]\n{SETTINGS}\
         devices.two.store.slots = 14\n"
    );
    let shelf = cluster.worker(&cluster.file("shelf", &["desk"], &text));
    let shared = desk("listen = \"in the test\"\nexperts.over = [\"shelf.one\", \"shelf.two\"]");
    let mut reports = Vec::new();
    for _ in 0..2 {
        let (got, report) = cluster.run(&shared, &[]);
        assert_eq!(got, want);
        reports.push(report);
    }
    let (answer, report) = cluster.serve(&shared);
    assert_eq!(answer, want_answer);
    reports.push(report);

    let sessions = shelf.sessions(3);
    for (session, report) in sessions.iter().zip(reports) {
        assert_eq!(session["session"], "served", "{session}");
        for name in ["one", "two"] {
            let did = &session["devices"][name];
            assert!(did["served"].as_u64() > Some(0), "{session}");
            let exchanged = &report["link"]["exchanges"][format!("shelf.{name}")];
            assert_eq!(&exchanged["served"], did);
            let shared = json!(["shelf.one", "shelf.two"]);
            assert_eq!(exchanged["link_shared_by"], shared);
        }
        assert_eq!(session["devices"]["two"]["room"][0], 14, "{session}");
    }
}

#[test]
fn a_file_says_which_port_a_device_is_reached_through() {
    let cluster = Cluster::new();
    let folder = at(&cluster.made.0);
    let cables = |own: &str, other: &str| {
        let cable = |port: &str| {
            format!(
                "ports.{port} = {{ to = {{ host = \"{other}\", port = \"{port}\" }}, \
                 rdma = {{ device = \"{own}_{port}\" }} }}\n"
            )
        };
        ["left", "right"].map(cable).concat()
    };
    let desk = |over: &str| {
        let text = format!(
            "{}devices.cores = {{ backend = \"cpu\", memory = \"host\" }}\n{over}\n\
             [model]\nfolder = \"{folder}\"\non = \"cores\"\n[settings]\n{SETTINGS}",
            cables("desk", "shelf")
        );
        cluster.file("desk", &[], &text)
    };
    let alone = desk("");
    let (want, _) = cluster.run(&alone, &[]);
    let (want_answer, _) = cluster.serve(&alone);

    let leader = cluster.leader();
    let text = format!(
        "{}devices.one = {{ backend = \"cpu\", memory = \"host\" }}\n\
         devices.two = {{ backend = \"cpu\", memory = \"host\" }}\nleader = \"{leader}\"\n\
         serves = [{{ experts = \"{folder}\", on = [\"one\", \"two\"] }}]\n[settings]\n{SETTINGS}",
        cables("shelf", "desk")
    );
    let shelf = cluster.worker(&cluster.file("shelf", &[], &text));
    let shared = desk(
        "listen = \"in the test\"\nexperts.over = [{ device = \"shelf.one\", through = \"right\" }, \
         { device = \"shelf.two\", through = \"left\" }]",
    );
    let (got, of_run) = cluster.run(&shared, &[]);
    assert_eq!(got, want);
    let (answer, of_serve) = cluster.serve(&shared);
    assert_eq!(answer, want_answer);

    for report in [of_run, of_serve] {
        for (device, port) in [("shelf.one", "right"), ("shelf.two", "left")] {
            let exchanged = &report["link"]["exchanges"][device];
            let network = exchanged["network"].as_str().unwrap();
            assert!(network.ends_with(&format!("desk.{port}")), "{network}");
            assert!(exchanged.get("link_shared_by").is_none(), "{exchanged}");
        }
    }
    for session in shelf.sessions(2) {
        for name in ["one", "two"] {
            let did = &session["devices"][name];
            assert!(did["served"].as_u64() > Some(0), "{session}");
        }
    }
}

#[test]
fn a_file_names_several_devices_that_serve() {
    two_devices_of_a_worker_serve("cpu");
}

/// Apple's GPU, and the cores.
#[cfg(target_os = "macos")]
#[test]
fn a_file_names_devices_of_unlike_backends_that_serve() {
    two_devices_of_a_worker_serve("metal");
}

/// Of the kinds that a leader names, the first that both hosts have connects them.
#[test]
fn a_leader_says_which_kind_of_network_it_prefers() {
    let cluster = Cluster::new();
    let shelf = cluster.worker(&cluster.serving("shelf", &["desk"]));

    let folder = at(&cluster.made.0);
    let text = format!(
        "networks = [\"jaccl-pair\", \"jaccl-routed\"]\nlisten = \"in the test\"\n\
         devices.cores = {{ backend = \"cpu\", memory = \"host\" }}\nexperts.over = [\"shelf.cores\"]\n\
         [model]\nfolder = \"{folder}\"\non = \"cores\"\n[settings]\nmodel.drafts = false\n"
    );
    // The model's device keeps no expert, so nobody says how much room it has.
    let (_, report) = cluster.run(&cluster.file("desk", &["shelf"], &text), &[]);
    let network = &report["link"]["exchanges"]["shelf.cores"]["network"];
    assert!(
        network.as_str().unwrap().starts_with("jaccl-pair:"),
        "{network}"
    );
    assert_eq!(report["experts"].as_object().unwrap().len(), 1);
    assert_eq!(report["rank"]["room"][0], 0);

    assert_eq!(served(&shelf.sessions(1)), 1);
}

/// Two devices of one host share a model's experts without another host, each with what its settings say.
#[test]
fn devices_of_one_host_have_settings_of_their_own() {
    let cluster = Cluster::new();
    let run = |over: &str, settings: &str, more: &[&str]| {
        let config = cluster.alone(over);
        let text = fs::read_to_string(&config).unwrap();
        fs::write(&config, format!("{text}{}", Cluster::settings(settings))).unwrap();
        cluster.run(&config, more)
    };
    let (want, alone) = run("", "", &[]);
    assert_eq!(alone["role"], "alone");
    assert!(alone.get("experts").is_none());

    let both = "experts.over = [\"cores\", \"spare\"]";
    let own = "devices.spare.store = { slots = 9, layout = \"arena\" }\ndevices.spare.guesses.ahead = [1]\n";
    let (got, report) = run(both, own, &["--set", "devices.cores.store.slots=12"]);
    assert_eq!(got, want);
    assert_eq!(report["settings"]["store"]["slots"], 12);
    let spare = &report["settings"]["devices"]["spare"];
    assert_eq!(spare["store"]["slots"], 9);
    assert_eq!(spare["store"]["layout"], "arena");
    assert_eq!(spare["guesses"]["ahead"], json!([1]));
    assert!(spare.get("placement").is_none());
    // What is said later for all is said for each.
    let (got, report) = run(both, own, &["--set", "store.slots=13"]);
    assert_eq!(got, want);
    assert_eq!(report["settings"]["devices"]["spare"]["store"]["slots"], 13);

    // Shares that settings say, by the devices' names.
    let experts = |report: &Value| {
        ["desk.cores", "desk.spare"].map(|name| report["experts"][name].as_u64().unwrap())
    };
    let (got, report) = run(both, "placement.helper_share = 1.0\n", &[]);
    assert_eq!(got, want);
    let [cores, spare] = experts(&report);
    assert!(cores == 0 && spare > 0);
    let uses = cluster.at("uses.json");
    fs::write(&uses, "[[1, 0, 5], [1, 1, 4]]").unwrap();
    let placed = format!(
        "placement = {{ helper_share = 1.0, uses = {:?}, rooms = {{ cores = 1 }}, weights = {{ spare = 2.0 }} }}\n",
        at(&uses)
    );
    let (got, report) = run(both, &placed, &[]);
    assert_eq!(got, want);
    assert_eq!(experts(&report), [1, spare - 1]);

    // Each records in a file of its own.
    let [first, second] = ["first.bin", "second.bin"].map(|name| cluster.at(name));
    let records = format!(
        "devices.cores.store.record = {:?}\ndevices.spare.store.record = {:?}\n",
        at(&first),
        at(&second)
    );
    let (got, _) = run(both, &records, &[]);
    assert_eq!(got, want);
    for record in [&first, &second] {
        assert!(fs::metadata(record).unwrap().len() > 0);
    }
}

/// What a file says wrong is refused by its name.
#[test]
fn what_a_file_says_wrong_is_refused_by_name() {
    let cluster = Cluster::new();
    let refused = |over: &str, settings: &str, says: &str| cluster.refuses(over, settings, says);
    let both = "experts.over = [\"cores\", \"spare\"]";

    refused("exprets = 3", "", "nothing reads exprets");
    refused(
        "networks = [\"jaccl-pair\", \"pigeons\"]",
        "",
        "no kind of network \"pigeons\"",
    );
    refused("leader = \"shelf:7000\"", "", "nothing reads leader");
    refused("", "store.gbi = 3", "nothing reads settings.store.gbi");
    refused(
        both,
        "devices.spare.store.gbi = 3",
        "nothing reads settings.devices.spare.store.gbi",
    );
    // A device that takes no part has nothing to read its settings.
    refused(
        "",
        "devices.spare.store.gib = 3",
        "nothing reads settings.devices.spare",
    );
    refused(
        both,
        "devices.spare.link.measure = true",
        "settings.devices.spare.link",
    );
    refused("", "cluster.join_s = 3", "nothing reads settings.cluster");
    // Of a section that the model's device reads and the other doesn't ask for.
    refused(
        both,
        "engine.chunck = 3",
        "nothing reads settings.engine.chunck",
    );

    refused(
        "experts.over = [\"card\"]",
        "",
        "the host has no device \"card\"",
    );
    refused("experts.over = []", "", "experts.over names no device");
    refused("experts.over = [\"cores\", \"cores\"]", "", "desk.cores");
    refused(
        "experts.over = [\"cores\", \"spare\", \"spare\"]",
        "",
        "desk.spare",
    );
    refused(
        "experts.over = [\"shelf.gpu\"]",
        "",
        "`listen` says where that joins",
    );
    refused("listen = \"0.0.0.0:7000\"", "", "listen is said");
    refused("also_wait_for = [\"relay\"]", "", "also_wait_for is said");
    for over in ["", both] {
        refused(
            over,
            "placement.weights = { attic = 1.0 }",
            "attic has a weight",
        );
    }
    refused(
        both,
        "placement.weights = { spare = 1.0, \"desk.spare\" = 2.0 }",
        "desk.spare is named twice",
    );
    refused(
        both,
        "placement.rooms = { \"shelf.gpu\" = 1 }",
        "shelf.gpu has a weight or a room",
    );
    refused(
        "devices.npu = { backend = \"npu\", memory = \"host\" }\nexperts.over = [\"cores\", \"npu\"]",
        "",
        "device \"npu\" is one of \"npu\", which this program was built without",
    );
    refused(
        "devices.more = { backend = \"cpu\", memory = \"host\", socket = 1 }\nexperts.over = [\"more\"]",
        "",
        "device \"more\" has socket = 1",
    );

    // Nothing names the model.
    let config = cluster.file(
        "desk",
        &[],
        "devices.cores = { backend = \"cpu\", memory = \"host\" }\nmodel.on = \"cores\"",
    );
    let error = cluster.refused(&["run", "--config", at(&config)]);
    assert!(
        error.contains("nothing names the model's folder"),
        "{error}"
    );
}

/// A port that a device can't be reached through.
#[test]
fn a_wrong_port_for_a_device_is_refused_by_name() {
    let cluster = Cluster::new();
    let refused = |over: &str, says: &str| cluster.refuses(over, "", says);

    refused(
        "experts.over = [{ device = \"shelf.gpu\", through = \"attic\" }]",
        "no port \"attic\"",
    );
    refused(
        "experts.over = [{ device = \"spare\", through = \"left\" }]",
        "experts.over reaches spare through a port",
    );
    refused(
        "experts.over = [{ device = \"shelf.gpu\", trough = \"left\" }]",
        "nothing reads experts.over",
    );
}

/// A port offers what one of the program's kinds of network opens, and nothing else.
#[test]
fn a_port_that_nothing_opens_is_refused() {
    let cluster = Cluster::new();
    let refused = |over: &str, settings: &str, says: &str| cluster.refuses(over, settings, says);
    refused(
        "ports.left = { rdma = { device = \"a\", gdi = \"10.0.0.1\" } }",
        "",
        "port \"left\": nothing reads rdma.gdi",
    );
    refused(
        "ports.left = { rdma = { device = 3 } }",
        "",
        "port \"left\": rdma says which `device`",
    );
    refused(
        "ports.left = { fibre = {} }",
        "",
        "nothing reads ports.left.fibre",
    );
}

/// Whatever a device of the host writes is apart from what any of them reads, and from what another writes.
#[test]
fn no_device_writes_over_a_file_that_another_uses() {
    let cluster = Cluster::new();
    let refused = |over: &str, settings: &str, says: &str| cluster.refuses(over, settings, says);
    let both = "experts.over = [\"cores\", \"spare\"]";

    let model = cluster.made.0.join("config.json");
    let before = fs::read(&model).unwrap();
    let record = format!("devices.spare.store.record = {:?}", at(&model));
    refused(both, &record, "devices.spare.store.record");
    assert_eq!(fs::read(&model).unwrap(), before);

    let record = format!("store.record = {:?}", at(&cluster.at("record.bin")));
    refused(
        both,
        &record,
        "store.record and devices.spare.store.record are one file",
    );
    assert!(!cluster.at("record.bin").exists());

    // The settings file of the command line is read too, and a leader's counts have to be there.
    let settings = cluster.at("more.toml");
    fs::write(&settings, "store.readers = 2\n").unwrap();
    let config = cluster.alone("");
    let text = fs::read_to_string(&config).unwrap();
    fs::write(&config, format!("{text}{}", Cluster::settings(""))).unwrap();
    let args = ["run", "--config", at(&config), "--settings", at(&settings)];
    let args = [&args[..], &["--report", at(&settings)]].concat();
    let error = cluster.refused(&args);
    assert!(error.contains("--report"), "{error}");
    assert_eq!(fs::read(&settings).unwrap(), b"store.readers = 2\n");
    let config = cluster.alone(both);
    let text = fs::read_to_string(&config).unwrap();
    let uses = Cluster::settings("placement.uses = \"nowhere.json\"");
    fs::write(&config, format!("{text}{uses}")).unwrap();
    let report = cluster.at("before.json");
    fs::write(&report, "before").unwrap();
    let error = cluster.refused(&["run", "--config", at(&config), "--report", at(&report)]);
    assert!(error.contains("nowhere.json"), "{error}");
    assert_eq!(fs::read(&report).unwrap(), b"before");

    let config = cluster.at("desk.toml");
    let record = format!("store.record = {:?}", at(&config));
    refused("", &record, "is a file the model is read from");
    assert!(
        fs::read_to_string(&config)
            .unwrap()
            .contains("store.record")
    );
}

/// A model without routed experts runs on the device that a file names, and has nothing for others.
#[test]
fn a_dense_model_runs_from_a_file_alone() {
    let cluster = Cluster::new();
    let dense = qwen4_folder_of("dense", |_| false);
    let input = cluster.at("in.tok");
    tok::write(&input, &[3, 1, 4]).unwrap();
    let run = |over: &str| {
        let text = format!(
            "devices.cores = {{ backend = \"cpu\", memory = \"host\" }}\n\
             devices.spare = {{ backend = \"cpu\", memory = \"host\" }}\n{over}\nmodel.on = \"cores\"\n"
        );
        let config = cluster.file("desk", &[], &text);
        let ids = cluster.at("got.tok");
        let args = [
            "run",
            "--config",
            at(&config),
            "--model",
            at(&dense.0),
            "--greedy",
        ];
        let more = [
            "--max-tokens",
            "3",
            "--input-tokens",
            at(&input),
            "--output-tokens",
            at(&ids),
        ];
        let ran = cluster.program(&[&args[..], &more].concat(), None);
        ran.outcome.map(|()| tok::read(&ids).unwrap())
    };
    assert_ne!(run("").unwrap(), [0; 0]);
    let refused = run("experts.over = [\"cores\", \"spare\"]").unwrap_err();
    assert_matches!(refused, Failure::Command(CommandError::Dense(..)));
}

/// What is wrong with a worker's own file, or with what it names, ends it at once; what is wrong with a leader doesn't.
#[test]
fn a_worker_is_refused_for_what_is_its_own() {
    let cluster = Cluster::new();
    let worker = cluster.serving("shelf", &["desk"]);
    let text = fs::read_to_string(&worker).unwrap();
    let refused = |from: &str, to: &str, says: &str| {
        assert!(text.contains(from), "{from}");
        let config = cluster.at("wrong.toml");
        fs::write(&config, text.replace(from, to)).unwrap();
        let error = cluster.refused(&["worker", "--config", at(&config)]);
        assert!(error.contains(says), "{error}\nisn't {says}");
    };
    refused("leader = ", "laeder = ", "leader");
    refused(
        "on = \"cores\"",
        "on = \"gpu\"",
        "the host has no device \"gpu\"",
    );
    refused(
        "backend = \"cpu\"",
        "backend = \"npu\"",
        "which this program was built without",
    );
    refused("store.gib = 1", "store.gbi = 1", "store");
    refused(
        "[settings]",
        "[settings]\ncluster.join_s = 3",
        "nothing reads settings.cluster.join_s",
    );
    refused(
        "[settings]",
        "listen = \"a\"\n[settings]",
        "nothing reads listen",
    );
    let shard = cluster.made.0.join("config.json");
    let before = fs::read(&shard).unwrap();
    let record = format!("[settings]\nstore.record = {:?}", at(&shard));
    refused("[settings]", &record, "store.record");
    assert_eq!(fs::read(&shard).unwrap(), before);

    let folder = at(&cluster.made.0);
    let serves = format!("{{ experts = \"{folder}\", on = \"cores\" }}");
    refused(
        &serves,
        &format!("{serves}, {serves}"),
        "[[serves]] is there 2 times",
    );
    refused("on = \"cores\"", "on = []", "names no device");
    refused(
        "on = \"cores\"",
        "on = [\"cores\", \"gpu\"]",
        "the host has no device \"gpu\"",
    );
    refused(
        "on = \"cores\"",
        "on = [\"cores\", \"cores\"]",
        "device shelf.cores is given experts to serve twice",
    );
    let dense = qwen4_folder_of("dense", |_| false);
    refused(folder, at(&dense.0), "it has no experts for a helper rank");

    // One that only passes on reads what its networks need, and no more.
    let relay = |settings: &str| {
        let text = format!("leader = \"{}\"\n[settings]\n{settings}", cluster.leader());
        cluster.file("relay", &["desk"], &text)
    };
    let error = cluster.refused(&["worker", "--config", at(&relay("store.gib = 1"))]);
    assert!(error.contains("nothing reads settings.store"), "{error}");
    let config = relay("link.routed_frames = 9\ncluster.connect_s = 30");
    // Told to stop before there is a worker to stop, or as soon as there is.
    let (stop, stopped) = oneshot::channel();
    stop.send(()).unwrap();
    let args = ["worker", "--config", at(&config)];
    let ran = cluster.program(&args, Some(stopped));
    ran.outcome.unwrap();
    assert_eq!(ran.stdout, "");
    assert_eq!(cluster.worker(&config).sessions(0), [""; 0]);
}

/// A file names devices of unlike backends: Apple's GPU runs the model, and the cores half of its experts.
#[cfg(target_os = "macos")]
#[test]
fn the_cores_share_a_models_experts_with_the_gpu() {
    let cluster = Cluster::new();
    let text = format!(
        "devices.gpu = {{ backend = \"metal\", memory = \"host\" }}\n\
         devices.cores = {{ backend = \"cpu\", memory = \"host\" }}\nexperts.over = [\"gpu\", \"cores\"]\n\
         [model]\nfolder = {:?}\non = \"gpu\"\n{}",
        at(&cluster.made.0),
        Cluster::settings("metal.freed_kept_mib = 1\ndevices.cores.store.slots = 14\n")
    );
    let (ids, report) = cluster.run(&cluster.file("desk", &[], &text), &[]);
    assert_ne!(ids, [0; 0]);
    for name in ["desk.gpu", "desk.cores"] {
        assert!(report["experts"][name].as_u64() > Some(0), "{report}");
    }
    // What a preset says for a backend is said to that alone.
    let settings = &report["settings"];
    assert_eq!(settings["metal"]["freed_kept_mib"], 1);
    assert!(settings["devices"]["cores"].get("metal").is_none());
}

/// Standard output that nobody reads any more.
struct Closed;

impl io::Write for Closed {
    fn write(&mut self, _: &[u8]) -> io::Result<usize> {
        Err(io::ErrorKind::BrokenPipe.into())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// A worker that can't say what its sessions came to ends, and says why.
#[test]
fn a_worker_whose_output_is_closed_ends() {
    let cluster = Cluster::new();
    let config = cluster.serving("shelf", &["desk"]);
    let (on, listener) = (cluster.on.clone(), Arc::clone(&cluster.listener));
    let worker = thread::spawn(move || {
        HOST.with(|host| *host.borrow_mut() = Some((on, listener)));
        let mut io = Io {
            stdin: &mut &b""[..],
            stdout: &mut Closed,
            stderr: &mut Vec::new(),
            stop: None,
            listening: None,
        };
        let command = parse(&["worker", "--config", at(&config)])?;
        configured::<Here>(&command, &mut io)
    });

    let folder = at(&cluster.made.0);
    let text = format!(
        "listen = \"in the test\"\ndevices.cores = {{ backend = \"cpu\", memory = \"host\" }}\n\
         experts.over = [\"cores\", \"shelf.cores\"]\n[model]\nfolder = \"{folder}\"\non = \"cores\"\n{}",
        Cluster::settings("")
    );
    cluster.run(&cluster.file("desk", &["shelf"], &text), &[]);
    let ended = worker.join().unwrap().unwrap_err();
    assert_matches!(ended, Failure::Io(error) if error.kind() == io::ErrorKind::BrokenPipe);
}

/// Host files only assign Vulkan devices to experts, even with standalone inference enabled.
#[cfg(all(target_os = "linux", feature = "backend-vulkan"))]
#[test]
fn a_vulkan_host_file_device_serves_experts() {
    let cluster = Cluster::new();
    let config = cluster.alone("devices.card = { backend = \"vulkan\", memory = \"host\" }");
    let text = fs::read_to_string(&config).unwrap();
    fs::write(&config, text.replace("on = \"cores\"", "on = \"card\"")).unwrap();

    let error = cluster.refused(&["run", "--config", at(&config)]);
    assert!(error.contains("serves experts in host files"), "{error}");
    assert!(error.contains("--backend vulkan"), "{error}");
}

/// What a GPU of Linux can't do, or isn't, is refused before it is opened.
#[cfg(all(
    target_os = "linux",
    feature = "backend-cuda",
    feature = "backend-vulkan"
))]
#[test]
fn a_gpu_is_refused_for_what_its_file_says() {
    let cluster = Cluster::new();
    let refused = |over: &str, says: &str| cluster.refuses(over, "", says);
    for backend in ["cuda", "vulkan"] {
        let device = |choice: &str| {
            format!(
                "devices.card = {{ backend = \"{backend}\", own_memory_gib = 1, {choice} }}\n\
                 experts.over = [\"cores\", \"card\"]"
            )
        };
        for wrong in [
            "ordinal = -1",
            "ordinal = \"a\"",
            "kind = \"external\"",
            "uuid = \"GPU-1\"",
        ] {
            refused(&device(wrong), &format!("device \"card\" has {wrong}"));
        }

        // One choice is enough.
        let two = device("ordinal = 0, kind = \"integrated\"");
        refused(&two, "device \"card\" has kind = \"integrated\"");
    }

    // CUDA has no kinds.
    refused(
        "devices.card = { backend = \"cuda\", own_memory_gib = 1, kind = \"discrete\" }\nexperts.over = [\"cores\", \"card\"]",
        "device \"card\" has kind = \"discrete\"",
    );
    refused(
        "devices.card = { backend = \"vulkan\", memory = \"host\" }\nexperts.over = [\"cores\", \"card\"]",
        "which runs affine experts only",
    );

    let worker = cluster.serving("shelf", &["desk"]);
    let text = fs::read_to_string(&worker).unwrap();
    fs::write(&worker, text.replace("\"cpu\"", "\"vulkan\"")).unwrap();
    let error = cluster.refused(&["worker", "--config", at(&worker)]);
    assert!(error.contains("which runs affine experts only"), "{error}");
}

/// The program, which doesn't outlive a test.
struct Running(Child);

impl Drop for Running {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

/// The program itself ends in order on Ctrl-C, while its worker waits for a leader that isn't there.
#[test]
fn ctrl_c_stops_a_worker() {
    let cluster = Cluster::new();
    // Nobody listens at the port once this is gone.
    let nobody = TcpListener::bind("127.0.0.1:0").unwrap();
    let leader = nobody.local_addr().unwrap();
    drop(nobody);
    let text = format!("leader = \"{leader}\"\n");
    let config = cluster.file("relay", &["desk"], &text);
    let mut worker = Command::new(env!("CARGO_BIN_EXE_rheon"))
        .args(["worker", "--config", at(&config)])
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .map(Running)
        .unwrap();

    let said = BufReader::new(worker.0.stderr.take().unwrap()).lines();
    let (says, heard) = mpsc::channel();
    thread::spawn(move || {
        said.map_while(Result::ok)
            .try_for_each(|line| says.send(line))
    });
    let started: Value = serde_json::from_str(&heard.recv_timeout(SOON).unwrap()).unwrap();
    assert_eq!(started["works_for"], leader.to_string());
    let interrupted = Command::new("kill")
        .args(["-INT", &worker.0.id().to_string()])
        .status();
    assert!(interrupted.unwrap().success());
    assert!(heard.recv_timeout(SOON).unwrap().contains("stopping"));
    // It says nothing more, and its standard error closes as it ends.
    assert_matches!(
        heard.recv_timeout(SOON),
        Err(RecvTimeoutError::Disconnected)
    );
    let until = Instant::now() + SOON;
    let ended = loop {
        match worker.0.try_wait().unwrap() {
            Some(ended) => break ended,
            None => assert!(Instant::now() < until, "it doesn't end"),
        }
        thread::sleep(Duration::from_millis(10));
    };
    assert_eq!(ended.code(), Some(0));
}
