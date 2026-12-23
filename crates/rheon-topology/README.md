# rheon-topology

A cluster: hosts and what is in them, how they are connected, and the ways between them. In code each is a value; in plain data it is a
document, which a file can say too. Use it to say what hardware there is, real or made up, and to find how a request gets from one host
to another. It doesn't say what the hosts are for, and nothing here opens a device or a connection.

## Where it fits

- **`Host`** is the one a program runs on (`Host::local`), described in full, or another (`Host::remote`), of which things are named.
  Devices, ports, controllers and disks are made from it. A **`Cable`** uses up two ports, or one that it plugs into a `Switch`. A
  **`Network`** runs over cables, or among hosts if its kind uses no ports, and a **`Cluster`** has networks. What drives a device (`Driver`), what a port offers (`NetworkInterface`) and what a network is
  (`NetworkKind`) are types of the crates that have to do with it. rheon's own drivers are in the facade's `rheon::cluster`, which
  re-exports all of this.
- **`Topology`** is the same in plain data ([`description`](src/description.rs)), read from a file by
  [`rheon-settings`](../rheon-settings)' `Layers`. `Cluster::topology` puts one together from what a program says and what each other
  host says of itself.
- **`Profile`** says what the hardware costs: rates and delays. Any of it may be missing, or all. Measuring is to write it
  ([#502](https://github.com/cylewitruk/rheon/issues/502)); by hand it makes hardware up.
- **`resolve(&profile)`** finds every name, links the networks' hosts over the hardware and asks the networks' kinds for their paths. The
  `Resolved` it gives has each `Pair` of hosts that can talk and, from any host, the `Ways` to the others.
- **`NetworkKind`** is what a transport's crate gives for each kind of network it connects.
  [`rheon-transport-jaccl`](../rheon-transport-jaccl) has `JacclRouted` and `JacclPair`, and `Rdma` for ports.
- It builds on every target and depends on no crate of rheon's but `rheon-settings`. Nothing builds an engine over a cluster yet
  ([#498](https://github.com/cylewitruk/rheon/issues/498)). [Cluster](../../docs/design/cluster.md#hosts-and-networks) owns the subject.

## How it is used

A desk, a tower beside it, and a shelf that only the tower is cabled to:

```rust
use rheon_topology::{Cable, Cluster, Host, NetworkKind, Profile, Topology};
use rheon_topology::testing::{Direct, FewestHops, MadeUp, Wire};

# fn main() -> rheon_topology::Result<()> {
// This host, in full.
let desk = Host::local("desk").memory_gib(40);
desk.device("gpu").driven_by(MadeUp(0)).host_memory();
desk.disk("internal").at("/");
let left = desk.port("left").offers(Wire);

// Others, by what they call their own.
let tower = Host::remote("tower");
let shelf = Host::remote("shelf");

let to_tower = Cable::between(left, tower.port("left")).named("to-tower");
let to_shelf = Cable::between(tower.port("right"), shelf.port("left")).named("to-shelf");
let mesh = FewestHops.over([&to_tower, &to_shelf]).named("mesh");
let cluster = Cluster::new().network(&mesh);

// What the others say of themselves, each in a program or a file of its own.
let own = Host::local("tower").memory_gib(24);
own.device("card").driven_by(MadeUp(0)).own_memory_gib(6);
own.device("built-in").driven_by(MadeUp(1)).host_memory();
own.port("left").offers(Wire);
own.port("right").offers(Wire);
let tower = own.description()?;

let own = Host::local("shelf");
own.device("gpu").driven_by(MadeUp(0)).host_memory();
own.port("left").offers(Wire);
let shelf = own.description()?;

let topology = cluster.topology([tower, shelf])?;
# let readme = include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/README.md"));
# let file = readme.split("```").find_map(|block| block.strip_prefix("toml")).unwrap();
# let file = rheon_settings::Layers::new().toml(file).read::<Topology>()?;
# assert_eq!((file.settings, file.unread), (topology.clone(), Vec::new()));

let resolved = topology.resolve::<(Direct, FewestHops)>(&Profile::default())?;
let (from, to) = (resolved.host("desk").unwrap(), resolved.host("shelf").unwrap());
let route = resolved.ways(from, 16).routes(to).next().unwrap();
assert_eq!(resolved.pairs()[route[0]].hosts, [from, to]);
# Ok(())
# }
```

The driver, interface and kinds here are the ones for tests; `rheon::cluster` has `Metal`, `Cuda` and the rest. The same as a file, read
with `Layers::new().file(path).read::<Topology>()?`. Each host's part can be a file of its own (`description::Host`):

```toml
[cables]
to-tower = ["desk.left", "tower.left"]
to-shelf = ["tower.right", "shelf.left"]

[[networks]]
name = "mesh"
kind = "fewest-hops"
over = ["to-tower", "to-shelf"]

[[hosts]]
name = "desk"
memory_gib = 40
devices.gpu = { backend = "made-up", memory = "host", number = 0 }
disks.internal = "/"
ports.left = { wire = {} }

[[hosts]]
name = "tower"
memory_gib = 24
devices.card = { backend = "made-up", own_memory_gib = 6, number = 0 }
devices.built-in = { backend = "made-up", memory = "host", number = 1 }
ports.left = { wire = {} }
ports.right = { wire = {} }

[[hosts]]
name = "shelf"
devices.gpu = { backend = "made-up", memory = "host", number = 0 }
ports.left = { wire = {} }
```

[`layouts/`](layouts) has whole files with their profiles, and [`tests/layouts.rs`](tests/layouts.rs) the same in code.

## State

Built: hosts and networks as values and in plain data, profiles, links over hardware, paths, pairs, ways and routes. Tested on the CPU:
topologies made up from 400 seeds, with every cost, with costs of zero, with costs missing and with none; what is refused, by name, and
what doesn't compile; a ring of 32 hosts; eleven named layouts, in files and in code, with their legs and first routes written out; and,
in `rheon-transport-jaccl`, `JacclRouted`'s paths against those that `jaccl-rs` takes on its in-process fabric. No cost in it has been
measured, and nothing runs from it yet.

## To know

- **A name is said once in a program,** where the thing is made. What refers to it has the value. Between programs names are matched as
  text: what a program names of another host is held to what that host says of itself.
- **Each host value is a host of its own,** and what is made from it is added to it. A cluster is read as it is then.
- **Most mistakes are told when a cluster is used:** two things of one name, a device that nothing says how to drive, a port that doesn't
  offer what a network uses. A second use of a port's value, saying twice what drives a device, and describing another host's device don't
  compile.
- **A network's cables join two hosts once.** A second cable between them is for another network.
- **A lane that ports share** (`through`) is one wherever it is named, on whichever host.
- **Whose memory a device works in is the device's to say,** not its driver's: one may drive GPUs that are part of a host, and cards.
- **Order counts:** ties go by the order in which hosts and cables are first given. A network's hosts are numbered so.
- **A key that nothing reads is listed,** but for a device's options and a port's interfaces: those are for what drives the device, and for
  transports, to read.
- **A profile fits its topology or is refused:** a name that isn't there, a link's costs twice or through ports it doesn't use.
- **Without costs there are ways all the same.** If directions need one that is missing, legs and routes go by the number of legs, and
  `Ways::priced` names it. A lane without a rate limits nothing.
- **Features:** `testing` has the layouts, the made-up topologies, and kinds, an interface and a driver that nothing real is behind.
