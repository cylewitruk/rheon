# Experts that the GPU finds itself

Today the GPU stops in every layer with experts. It picks them, the CPU reads the picks, finds the experts and starts the GPU again. MLX doesn't stop, if all experts are loaded. This plan takes the stop out where it can, and fills it with work where it can't.

**Done when** a chain of layers with all experts loaded runs without a stop between them, with the same bytes as now, and takes at most 1.05 times as long as MLX's. With some experts missing, the same is measured, and way 2 below is used only where it isn't slower than today.

**Builds on** [one launch for all experts](19-metal-launches.md#3-one-launch-for-all-experts-of-a-step), and on the [kept group](06-loading-experts.md#what-to-keep-10-and-guesses-9) of popular experts, whose memory is ready.

## What a stop costs

| | Known? |
| ---- | ---- |
| 63 µs from commit to the GPU's start, 70 µs from its end to Metal's handler | Measured, for one call alone, back to back ([plan 19](19-metal-launches.md#where-a-call-waits)) |
| rheon's own work there, about 50 µs: the route, finding experts, recording, handing over, waking | Measured in the same way |
| What a layer loses inside a real step | **Not measured.** The [benchmark](17-benchmarks.md#first-results) gives both engines their picks before the clock starts. With 42 layers it would be about 7 ms per token, *if* stops cost as much there and nothing overlaps |

So measuring comes first (step 0). Nothing else is built if there's little to win.

## Three ways to run a layer

Which one depends on where the picked experts are. The **list** says which of a layer's experts the GPU can find by itself.

| | What happens | Stop? |
| ---- | ---- | ---- |
| **1. All of a layer's experts are on the list** | The GPU goes on. The CPU reads the picks after the step, if anybody wants them | No |
| **2. Some are** | The GPU starts at once with those that are. Meanwhile the CPU reads the picks, and loads and runs the others. Then all are added up | Yes, but the GPU works during it |
| **3. None are** | As today | Yes |

A layer's way is chosen before the step is recorded, and the lists are held until it has ended. So it can't change halfway.

**How often, in a recorded session** (698 tokens, three topics, 288 experts per layer, the group takes 90% of the room):

| Host | Picks on the list | Calls with all of theirs on it |
| ---- | ---- | ---- |
| Room for 1,213 of its 6,510 experts | 58% | 16% |
| Room for 2,503 of its 5,586 | 81% | 50% |

These are one host's own calls. A layer goes on only when all hosts have theirs:

| Replayed in the same session | Layers with all on the list, on every host | In runs of two or more |
| ---- | ---- | ---- |
| Two hosts, as above | 9% | 3% |
| Two hosts, room for 2,400 and 2,503 | 21% | 11% |
| One host, room for 79% of all experts | 70% | 64% |
| One host, room for 91% | 79% | 76% |

So way 1 is for models that fit, or nearly. Between that and far too large, way 2 is what helps.

```text
Today   GPU  router ─┐        ┌ experts, combine, next router ┐
        CPU          └ find ──┘                               └ …

Way 1   GPU  router ─ experts ─ combine ─ router ─ experts ─ combine ─ …
        CPU  records ahead, reads picks afterwards

Way 2   GPU  router ─ experts on the list ──────┐┌ the others, combine, next router ┐
        CPU          └ read, load the others ───┘                                   └ …
```

## The list

**One block of memory for many slots.** Today each slot has a buffer of its own, so the GPU would have to be told of every one: 12,000 in a token. Instead, a store's slots are places in a few large buffers, all of the same size. The list then holds a *slot number* for each expert, or *none*. The kernel has the buffers bound, as any other argument.

| Question | Answer |
| ---- | ---- |
| Who wants to be on the list? | The kept group. The store's *wish* pins nothing |
| Who is on a step's list? | When a layer is recorded, a *snapshot* is taken: those of the wish that are loaded. Only snapshots pin, and only until their last reader on the GPU has ended, also if the step is cancelled |
| Can snapshots take the room that a miss needs? | No. All that live leave room for what a layer may still load. If they can't, the snapshot is made smaller, or the layer runs as today. With two slots, both on a list, a third expert couldn't be loaded at all |
| Is an expert on it before it's loaded? | No. If something waits outside the store's lock, slot and expert are checked again after it |
| What about other slots in the same buffer? | Each slot keeps its own identity, pins and access. A write to one doesn't wait for a read of its neighbor. Barriers go by the buffer and the bytes in it, padding and copies included |
| Is it ready on the GPU? | The large buffers are in *one* residency set for all queues (Metal takes 32 at most per queue). A whole buffer is ready or not, cold slots too, so the limit of `Popular` is kept by which slots are in which buffer |

Placing slots together is something a backend *may* do (`alloc_many`, with the meaning of separate buffers). One that doesn't keeps separate ones, and runs as today.

A store with room for everything has one list, for good. That is `Resident`, the simplest store, and it's built first.

If measuring says that bound buffers with slot numbers aren't faster than a table of addresses, the second stays, as it is there.

## A pick that isn't there

- **Way 1 can't have one,** unless something is wrong. The kernel still checks each id, in 32 bits, before it looks it up. An id that isn't an expert, or has no slot, reads nothing. Its output is zeros, and the submission's *error word* is set.
- **A submission has an error word of its own,** zeroed before. What ended it is read before anything is reported, landed or published. The first failure of a step counts, also if later submissions succeed.
- **In way 2** both sides go by the same snapshot. What isn't on it is an ordinary miss, for the CPU. Each side writes its outputs by row and pick, so each pick is run once, by one of them. They are added up once, after both have succeeded.
- **In way 2 the CPU sees the router's end early.** The router is submitted by itself, the experts on the list right behind it. The CPU lands the route while those run. Today, the work behind a boundary is opened only afterwards.
- **If anything fails,** what was submitted is waited for before leases go back. What ran ahead wrote only the step's own memory.

## The same bytes

Each pick runs the same function on the same row and the same weights. A row's picks are added in the same order: as picked, or by expert id, and by place for equal ids. Shared experts stay a sum of their own.

**The first kernel is for** stored weights, one layout for all of a layer's experts, and as many picks for every row. Anything else goes the way it goes today: rounded weights, unquantized or mixed layouts, experts with a formula of one's own, routers that the CPU finishes, several hosts.

## In the code

- **The plan stays as it is.** `Router` and `Moe` are what they are. Passes that need picks on the host, as the one for several hosts, still get them.
- **A route that stays on the device is a value of its own kind** when a step is recorded, so it can't be taken for activations. It is chosen only if the router can make it, the way to run experts can take it, and *nobody else* asks for the picks.
- **Reading picks back** is for whoever wants them: rules of what to keep, traces, tests. If nobody does, it isn't done.
- **Rules of what to keep see every pick, once per call,** however a call is split. Today a request tells them. If only misses were asked for, the most useful experts would look unused, and be dropped. So observing and reserving are two calls.

| Crate | New |
| ---- | ---- |
| `core` | A device route among what lowering binds. Slots from a few large allocations (`Backend::alloc_many`, which by default makes one for each) |
| `rheon-experts` | Lists of what is loaded, `Resident`, and the same from `OnDemand` with a kept group |
| `layers-moe` | `RunsRouted<B, X>`: a way to run experts from a device route and a list. `RunsExperts` stays, and is what it falls back to. Any crate may write either |
| `backend-cpu` | The reference: it reads the route when its op runs |
| `backend-metal` | A kernel that looks up slots, and one that adds up in order. Step ends that look at error words |
| `arch-glm5` | Segments end only at routers whose layer needs the CPU |

**No hidden stop.** Today, work that continues a step makes Metal's thread wait for what came before. Submissions of one step on one queue don't need that, as Metal keeps their order. So a step may have several submissions and one completion. How many may be on the way is bounded by scratch memory, number and time, so a long prompt doesn't fill the queue.

## Loading for what is missing

The GPU can't ask for a file. A kernel can't start a read, or choose one: the CPU says which bytes go where. But between that and the experts' launch, Metal's [loading queue](https://developer.apple.com/documentation/metal/resource-loading) needs no CPU:

| What it has | What it would be for |
| ---- | ---- |
| Loads from a file into a buffer, many at a time, in three priorities, which can be cancelled | Needed experts before guesses. A guess that turns out wrong is cancelled |
| Signals an event when it's done | The GPU waits for it. The CPU doesn't have to wake up after each load |
| Writes how it ended into a buffer | The kernel sees by itself whether the record is whole, and runs nothing if it isn't |
| Waits for an event before it begins | A load that is prepared early, begun at the right time |
| Reads compressed files | Fewer bytes from the disk, if weights can be packed at all, which 4-bit ones rarely can |

| To find out, with a small program first ([idea 13](06-loading-experts.md#the-ideas)) | |
| ---- | ---- |
| Is it faster than reading straight into shared memory? | At one, eight and many loads at a time |
| What happens if a read fails, or is cancelled? | The event only says *in which order*. Whether it worked is the load's own status. Work that waits must not run on half a record, and must not wait for ever. The slot stays pinned until the load has ended in any way |
| From where? | The checkpoint's own files and places, with the system's file cache in the same state for both |
| May submitted work hold its memory while it waits? | [Plan 5](05-routed-layer.md#change-c-get-the-next-work-ready-early-23) says nothing is submitted before what it needs has succeeded |

It fits into way 2, where the others are loaded. It isn't needed for it.

## Later: go on before it's known

The GPU goes on into the next layer although a pick was missing, and what follows does nothing, by sizes of zero that the kernel wrote. The CPU loads what was missing, and records again from that layer.

| What decides whether it's worth it | Known? |
| ---- | ---- |
| How often *several* layers in a row have all they need, over all hosts | Counted above: seldom on two hosts, often where nearly all fits |
| What a retry costs | No |
| Whether a layer's state may be written twice in one step | Appended rows, yes. Others, to be shown |

## Tests

| | Shows |
| ---- | ---- |
| Routed against today's, byte by byte, on the CPU and Metal: 1 to 300 rows, the same expert twice in a row and in all rows, all experts, both orders, equal ids | The same answers |
| Every split of a call between the list and the CPU, from none to all | The same answers, each pick once. What rules counted, and chose, is the same for every split |
| The largest id, one that isn't an expert, one without a slot; an early submission that fails and a later one that succeeds; two steps at once | Nothing outside is read, the step fails, the next one works |
| A list made while an expert loads, fails to load, or is asked for by others; a list dropped or replaced while a step runs; a slot that is wanted for another expert; a full store with two steps, each with a list of its own | Never read before it's loaded, never written while it may be read, no waiting in a circle, always room for a miss |
| A write to one slot while the GPU reads its neighbor in the same buffer, and the other way round | Neither waits, and no byte is mixed |
| A step that is cancelled, dropped, or fails in its middle | Nothing is published, leases go back once the GPU has ended |
| A small model, all three ways, mixed | The same bytes. Stops and submissions are counted |

Planted mistakes, **on hosted CI only**: the bound of an id is left out, a list lets go of its leases early, equal ids are added the other way round.

## Order

| | What | Needs |
| ---- | ---- | ---- |
| 0 | **Measure.** A chain of 8 layers: each one's result goes through the next one's router, which runs in all of them. MLX's graph; rheon as today; rheon with the picks known before, which shows the most that can be won. Pairs, whole time, and the GPU's idle gaps. Layers have their own weights if they fit, else they share, and the report says so. Also: slot numbers against addresses, and ways to declare memory | A free GPU, about half an hour |
| 0b | **Way 2, as a trial:** none, some and all picks on the list; the others loaded already, or on disk. Pairs, whole time, and how much runs at the same time | The same |
| 0c | **Metal's loading queue:** a small program, as above | A free disk and GPU |
| 1 | Slots in large buffers; lists; `Resident`; `RunsRouted` on the CPU; failure tests | CPU |
| 2 | Way 1 on Metal, and GLM-5 | A free GPU |
| 3 | Way 2, with lists from the kept group | A free GPU |
| 4 | The chain again: layers per submission, long prompts, missing experts | A free host |
| 5 | Loading by Metal's queue, and going on before it's known, each only after its own numbers | A free host |

**When it ends early,** each for itself: way 1 isn't built if a layer's gain in step 0 is below 20 µs (0.84 ms over 42 layers) with its whole interval. Way 2 isn't if 0b shows no gain with some picks on the list, or a loss with none that can't be avoided by choosing way 3 before. Loading by Metal's queue isn't if 0c shows none.

## Not decided

| | Choices |
| ---- | ---- |
| How many layers per submission | Tried: all, 1, 4, 8 |
| Long prompts | Each pick reads its expert's weights on its own, as today. From some number of picks on, sorting them by expert is faster |
| Who is on the list besides the group | All that is loaded, if it can be taken off again in time |
| Afterwards | Sampling on the GPU (one more stop per token), and recorded commands used again |
