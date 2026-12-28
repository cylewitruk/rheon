# rheon-cluster

Hosts that say what they are and what their ports lead to, the cluster that makes, and the ways between them. In code a host is a
value; in plain data it is a document, which a file can say too. Use it to say what hardware there is, real or made up, and to find how a
request gets from one host to another. It doesn't say what the hosts are for, and opens no device. Hosts that run find each other with its
`join` module; nothing else here opens a connection.

## Where it fits

- **`Host`** is the one a program runs on (`Host::local`), described in full, or another (`Host::remote`), which is only named. Devices,
  ports, controllers and disks are made from it: a device from what drives it, a port from what it offers. A port **leads to** another host, a port of one, or a `Switch`. What drives a device
  (`Driver`), what a port offers (`NetworkInterface`) and what a network is (`NetworkKind`) are types of the crates that have to do with
  it: rheon's own drivers are in its backends' crates. The facade re-exports all of this as `rheon::cluster`.
- **`description::Host`** is the same in plain data ([`description`](src/description.rs)), read from a file by
  [`rheon-settings`](../rheon-settings)' `Layers`, with the kinds of network that the host's program can connect. `Host::described` makes a
  value of it, and `driven` its devices, each by its driver. A **`Topology`** is
  such hosts, the leader's first. Nobody writes down how they are cabled as a whole.
- **`gathered(names)`** says whom a leader still waits for, and who came that nobody needs.
- **`Profile`** says what the hardware costs: rates and delays. Any of it may be missing, or all. Measuring is to write it
  ([#502](https://github.com/cylewitruk/rheon/issues/502)); by hand it makes hardware up.
- **`resolve(&profile)`** puts the hosts together: it matches the ends of cables, finds the networks, links their hosts over the hardware
  and asks the networks' kinds for their paths. The `Resolved` it gives has each `Pair` of hosts that can talk and, from any host, the
  `Ways` to the others.
- **`NetworkKind`** is what a transport's crate gives for each kind of network it connects.
  [`rheon-transport-jaccl`](../rheon-transport-jaccl) has `JacclRouted` and `JacclPair`, and `Rdma` for ports.
- What is refused is a typed **`Error`**, which names the host, port or network. A transport's own reason stays in its source chain.
- **`join`** brings hosts together over plain TCP ([an example](src/join.rs)): a leader `Listen`s, and each other host `Join`s it with its
  description. Each gets a `Start`, by which the leader and another host tell each other plain data, hear when one is lost, and get a
  `TcpStream` between any two of them (`Meets`), such as for setting up another network. A `Stopper`
  ends a host's wait, or the start that it is in, from another thread.
- It builds on every target and depends on no crate of rheon's, but for its tests and fixtures. The facade's builder has an engine
  [use the devices of hosts that joined it](../../docs/design/cluster.md#an-engine-over-several-hosts). [Cluster](../../docs/design/cluster.md#hosts-and-networks) owns the
  subject.

## How it is used

A desk, a tower beside it, and a shelf that only the tower is cabled to. Each says so in a program or a file of its own:

```rust
use rheon_cluster::{Host, Profile, Topology};
use rheon_cluster::testing::{Direct, FewestHops, MadeUp, Wire};

# fn main() -> rheon_cluster::Result<()> {
let desk = Host::local("desk").memory_gib(40);
desk.device(MadeUp(0)).named("gpu").host_memory();
desk.disk("/").named("internal");
desk.port(Wire).named("left").leads_to(&Host::remote("tower"));

let tower = Host::local("tower").memory_gib(24);
tower.device(MadeUp(0)).named("card").own_memory_gib(6);
tower.device(MadeUp(1)).named("built-in").host_memory();
tower.port(Wire).named("left").leads_to(&Host::remote("desk"));
tower.port(Wire).named("right").leads_to(&Host::remote("shelf"));

let shelf = Host::local("shelf");
shelf.device(MadeUp(0)).named("gpu").host_memory();
shelf.port(Wire).named("left").leads_to(&Host::remote("tower"));

// Put together, the leader's first.
let hosts = [desk, tower, shelf].map(|host| Ok(host.description()?.connecting::<FewestHops>()?));
let topology = Topology { hosts: hosts.into_iter().collect::<rheon_cluster::Result<_>>()? };
# let readme = include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/README.md"));
# let file = readme.split("```").find_map(|block| block.strip_prefix("toml")).unwrap();
# assert_eq!(rheon_cluster::testing::read::<Topology>(file), topology);

let resolved = topology.resolve::<(Direct, FewestHops)>(&Profile::default())?;
assert_eq!(resolved.networks()[0].name, "fewest-hops:desk.left");

let (from, to) = (resolved.host("desk").unwrap(), resolved.host("shelf").unwrap());
let route = resolved.ways(from, 16).routes(to).next().unwrap();
assert_eq!(resolved.pairs()[route[0]].hosts, [from, to]);
# Ok(())
# }
```

The driver, interface and kinds here are the ones for tests; `rheon-backend-metal` has `Metal`, `rheon-backend-cuda` `Cuda`, and so on. The same as a file, read
with `Layers::new().file(path).read::<Topology>()?`. Each host's part can be a file of its own (`description::Host`), without
`[[hosts]]`:

```toml
[[hosts]]
name = "desk"
networks = ["fewest-hops"]
memory_gib = 40
devices.gpu = { backend = "made-up", memory = "host", number = 0 }
disks.internal = "/"
ports.left = { to = "tower", wire = {} }

[[hosts]]
name = "tower"
networks = ["fewest-hops"]
memory_gib = 24
devices.card = { backend = "made-up", own_memory_gib = 6, number = 0 }
devices.built-in = { backend = "made-up", memory = "host", number = 1 }
ports.left = { to = "desk", wire = {} }
ports.right = { to = "shelf", wire = {} }

[[hosts]]
name = "shelf"
networks = ["fewest-hops"]
devices.gpu = { backend = "made-up", memory = "host", number = 0 }
ports.left = { to = "tower", wire = {} }
```

[`layouts/`](layouts) has whole files with their profiles, and [`tests/layouts.rs`](tests/layouts.rs) the same hosts in code.

## State

Built: hosts as values and in plain data, matching their cables, finding their networks, whom to wait for, profiles, links over hardware,
paths, pairs, ways and routes. Tested on the CPU: hosts made up from 400 seeds, in several orders, with every cost, with costs of zero,
with costs missing and with none; what is refused, by name, and what doesn't compile; a ring of 32 hosts; eleven named layouts, in files
and in code, with their legs and first routes written out; and, in `rheon-transport-jaccl`, `JacclRouted`'s paths against those that
`jaccl-rs` takes on its in-process fabric. No cost in it has been measured. The program [runs from such
files](../rheon-cli/README.md#several-devices-and-hosts).

Joining is built, and tested on threads over loopback: orders of joining, hosts that never come, come twice, go or fall silent, one that
stops reading, one that is stopped, and an end at any point. Not tried between real hosts.

## To know

- **A cable is two ends that agree.** Each names the other's host; one end is enough if it names the port,
  `tower.port("left")` or `to = { host = "tower", port = "left" }`, which is needed where several cables join two hosts. Ends that
  disagree, or that lead where nothing leads back, are refused by name.
- **Networks are found.** A link gets, for each interface that both its ports offer, the first of the leader's kinds that uses it and that
  both hosts can connect. A kind forms one network of each link, or of all that hang together (`Forms`). On one network two hosts are
  joined once: a second cable is for a second one.
- **A device of another host can be reached through a chosen port:** `tower.device("cuda0").through(&left)`. This doesn't change which device it
  is. `Host::described_port` returns a port of a host that was read from a file. A path (`Path::port`) has the port that it starts at.
- **A port may say which network it is for:** `offers_for(&Network::new().named("fast"), …)`, `rdma = { …, network = "fast" }`; and its
  kind. The other end says the same.
- **A network that isn't named is called by its kind and where it begins,** `jaccl-routed:desk.left`. A profile names it so.
- **Order doesn't depend on who comes first:** the leader, then hosts as ports lead to them, by the ports' names, then the rest by name.
- **Each host value is a host of its own,** and what is made from it is added to it. It is described as it is then.
- **Hardware provides default names:** a device's comes from its driver (`metal`, `cuda0`), a port's from its first interface (`rdma_en5`), and a
  disk's is its mount point. `named` replaces the name, before a device's memory is chosen and before a port leads anywhere. Other hosts,
  profiles and placement settings refer to these names, and hosts and networks are ordered by the names of ports.
- **Mistakes in one host are told when it is described:** two devices, ports, disks or controllers with the same name, or a device whose memory isn't chosen. A device
  without a driver, a port without an interface, a port that leads to two things, and describing another host's port don't compile.
- **A lane that ports share** (`through`) is one wherever it is named, on whichever host.
- **Whose memory a device works in is the device's to say,** not its driver's: one may drive GPUs that are part of a host, and cards.
- **A key that nothing reads is listed,** but for a device's options and what a port offers: those are for what drives the device, and for
  transports, to read.
- **A profile fits its hosts or is refused:** a name that isn't there, a link's costs twice or through ports it doesn't use.
- **Without costs there are ways all the same.** If directions need one that is missing, legs and routes go by the number of legs, and
  `Ways::priced` names it. A lane without a rate limits nothing.
- **Joining is for trusted networks.** It has no encryption and asks nobody who they are. It listens only where it is told: the leader at its
  address, and another host at the one that it joined from, at a port that the system gives it.
- **Hosts meet at the addresses that the leader sees them at.** One that shares a computer with the leader joins it by an address that the
  rest can reach too.
- **A start that has failed isn't tried again.** Until a start begins, a host waits for the next leader if one goes or gives up; from then on
  its loss is the caller's to handle.
- **A host's door stays open** until `Meets::close`, or the end of the start: a thread that looks for whoever comes, every 5 ms. Close it once
  everybody has met.
- **Features:** `testing` has the layouts, the made-up hosts, and kinds, interfaces and a driver that nothing real is behind.
