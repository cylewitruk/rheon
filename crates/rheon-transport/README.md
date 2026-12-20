# rheon-transport

The portable contracts of a link between ranks: one end sends tagged requests and waits for their replies, the other serves them;
and ranks that all take part in one operation, as a group. Its `inproc` module has both, in one process. Implement it to run ranks
over a network rheon doesn't have.

## Where it fits

| Trait | What it is | Implemented by |
| ---- | ---- | ---- |
| `Requests` | The asking end: `submit` a tagged request with its reply's size and a deadline, `wait` for the reply into a buffer, `stop`, `abort` | `inproc::Requester`, `rheon-transport-jaccl`'s `Link`, [`tcp.rs`](../rheon/tests/tcp.rs)' `Asks` |
| `Serves`, `Request` | The serving end: `next` request, `reply` or `fail` | `inproc::Server`, `Link`, [`tcp.rs`](../rheon/tests/tcp.rs)' `Answers` |
| `Lands`, `ServesInPlace` | Replies landing in a backend's pinned memory where the device reads them, and requests read where they landed | `rheon-transport-jaccl`'s link without copies |
| `Group` | Ranks that gather each one's part by tag and deadline, in the ranks' order; sums of `f32` made from a gather | `inproc::group` |

`rheon-parallel-expert` sends its exchanges over `Requests` and serves them over `Serves`. The builder takes links through its own
traits (`rheon::builder::link`: `MakeRequesting`, `MakeServing`, `Requesting`, `ServingLink`), which it implements for `inproc`'s
ends; [`tcp.rs`](../rheon/tests/tcp.rs) is a link over TCP written from outside, with settings of its own, that the
builder's ranks run over. It depends only on `rheon-core`; the facade re-exports it as `rheon::transport`.
[Cluster](../../docs/design/cluster.md#transport) owns the subject.

## How it is used

From `inproc`'s tests:

```rust,ignore
use std::thread;

use rheon_transport::{Request as _, Requests as _, Serves as _, inproc};

let (requester, server) = inproc::link();
thread::spawn(move || {
    while let Some(request) = server.next(None).unwrap() {
        let reply: Vec<u8> = request.bytes().iter().map(|b| b + 1).collect();
        server.reply(request, &reply).unwrap();
    }
});
let ticket = requester.submit(1, &[1, 2], 2, None)?;
let len = requester.wait(ticket, &mut into, None)?;
requester.stop(None)?;
```

The rest is in [the crate's documentation](src/lib.rs).

## State

Built: the contracts, and `inproc`'s link and group. Tested on the CPU: `inproc`'s own tests, every parallelism test of
`rheon-parallel-expert` and the builder (2 to 4 ranks), and a product split over a group (`rheon-backend-cpu`'s `tests/group.rs`).
Nothing but tests uses a `Group` yet. Nothing is measured of this crate; links are measured in
[`rheon-transport-jaccl`](../rheon-transport-jaccl/README.md). A TCP transport is planned, not built
([Crates](../../docs/design/crates.md#crate-layout)).

## To know

- **Every reply is waited for, once,** with a deadline; a reply longer than the buffer, a failed request and a lost link fail
  the wait.
- **A stopped link** still serves what was sent before, and fails at once what is submitted after (`Error::Lost`).
- **A group fails as one, for good:** a part given after its deadline, a wait past its own or a rank that leaves end it. Its sums
  add parts in `f32` in the ranks' order and round once, so every transport gives the same bytes.
- `inproc` copies bytes and brings no dependency; dropping its serving end fails the requests that wait.
