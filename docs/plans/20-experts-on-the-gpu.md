# Experts that the GPU finds itself

Today the GPU stops in every layer with experts. It picks them, the CPU reads the picks, finds the experts and starts the GPU again. MLX doesn't stop, if all experts are loaded. This plan takes the stop out where it can, and fills it with work where it can't.

**Done when** a chain of layers with all experts loaded runs without a stop between them, with the same bytes as now, and takes at most 1.05 times as long as MLX's. With some experts missing, the same is measured, and way 2 below is used only where it isn't slower than today.

**Builds on** [one launch for all experts](19-metal-launches.md#3-one-launch-for-all-experts-of-a-step), and on the [kept group](06-loading-experts.md#what-to-keep-10-and-guesses-9) of popular experts, whose memory is ready.

## What a stop costs

| | Known? |
| ---- | ---- |
| 63 µs from commit to the GPU's start, 70 µs from its end to Metal's handler | Measured, for one call alone, back to back ([plan 19](19-metal-launches.md#where-a-call-waits)) |
| rheon's own work there, about 50 µs: the route, finding experts, recording, handing over, waking | Measured in the same way |
| What a layer loses in a chain of layers | About 230 µs, below. The [benchmark](17-benchmarks.md#first-results) doesn't show it, as it gives both engines their picks before the clock starts |

## What was measured

A chain of 8 layers: a live router, 8 of 288 experts, a sum, and the next layer, back to back. All layers share one set of experts' weights, as 8 sets don't fit. Apple M4 Pro, display off. 12 rounds, four in each of three processes, in turns; each is the median of 64 samples after 64. All of rheon's ways gave the same bytes. MLX picked the same experts in the one sample whose picks were compared.

| | ms | Time ÷ today's | Saved per layer, µs |
| ---- | ---- | ---- | ---- |
| rheon today | 6.15 | 1 | |
| MLX, one graph | **4.37** | 0.714 (0.706 to 0.723) | 222 |
| MLX that looks at picks on the CPU | 5.51 | 0.899 (0.887 to 0.910) | 82 |
| **No stops,** a submission per layer | **4.30** | 0.702 (0.694 to 0.709) | 231 |
| The same, one submission for all | 4.51 | 0.737 (0.729 to 0.745) | 204 |
| **Start early** on 8 of 8 | 4.37 | 0.713 (0.705 to 0.721) | 223 |
| On 6 of 8 | 4.65 | 0.760 (0.752 to 0.768) | 187 |
| On 4 of 8 | 4.70 | 0.767 (0.758 to 0.776) | 181 |
| On 2 of 8 | 4.79 | 0.780 (0.771 to 0.790) | 170 |
| On none | 6.16 | 0.999 (0.979 to 1.019) | −1 |

- **The single call hid it.** There rheon is 1.06 times as slow as MLX. In a chain it is 1.41 times as slow.
- **Starting early on a few is most of the gain,** as the GPU is kept busy while the CPU looks.
- **These show the direction, not a bound.** Picks were known from a run before. So the GPU didn't look them up, and nothing held the experts back until the router had ended. On the other hand, the CPU still looked experts up.
- **With loads:** where the others take 2.4 ms to come, starting early on 4 of 8 takes 0.884 (0.867 to 0.902) times as long as today with the same wait (49.35 ms), and on 6 of 8 0.850 (0.845 to 0.855). Waits were sleeps, without a disk. This is from before the next point.
- **A hidden stop was found and taken out** for these numbers: a batch that waits for a load that is done already still makes Metal's thread wait for all that came before. With it, "no stops" took 0.935 of today's time. Skipping such waits is right by itself, and comes first.

### Way 1, as built

The same chain, with all experts loaded. 12 rounds, four in each of three processes, in turns. All of rheon's ways gave the same bytes.

| | ms | Time ÷ MLX's |
| ---- | ---- | ---- |
| rheon today | 6.17 | 1.41 |
| MLX, one graph | **4.37** | 1 |
| **The GPU finds the experts,** a submission ends after each router | **4.47** | 1.022 (±0.001) |
| The same, after each layer | 4.57 | 1.05 |
| No stops, with known picks | 4.30 | 0.98 |

- **Done, for this chain:** at most 1.05 was asked for. With at most three submissions under way, it takes as long (4.48 and 4.48 ms).
- **Not like the last row:** there, experts didn't wait for their router, which takes 80 µs by itself.
- **Ordering picks once per row,** not for each value, took off about 11 µs per layer.
- **Telling the GPU of 288 buffers per submission** costs nothing that shows: with the buffers kept ready instead, it took as long. So a table of addresses is what is used, not slots in large buffers.

### Way 2, as built

The same chain, rounds and answers. Each layer has a list of 120 other experts, and of as many of the 8 picked ones as the first column says. Lists' tables were made before. The second half has a sleep of 2.4 ms in each layer with a missing expert, as a stand-in for a load.

| Picked ones on the list | ms | Time ÷ today's | With waits, ms | Time ÷ today's |
| ---- | ---- | ---- | ---- | ---- |
| Today | 6.13 | 1 | 49.11 | 1 |
| None | 6.17 | 0.999 (0.982 to 1.016) | 49.00 | 1.003 (0.994 to 1.012) |
| 2 | 4.64 | 0.756 (0.752 to 0.760) | | |
| 4 | 4.64 | 0.756 (0.753 to 0.759) | 42.54 | 0.871 (0.857 to 0.884) |
| 6 | 4.61 | 0.752 (0.750 to 0.754) | 40.48 | 0.826 (0.816 to 0.836) |
| All 8 | 4.44 | 0.733 (0.724 to 0.742) | | |

- **Nothing is lost that shows** if none of the picked ones are on the list.
- **Two on the list are worth nearly as much as all,** without loads: the GPU is kept busy.
- **Not measured:** real loads, long prompts, what `OnDemand::kept` costs, and whole models.

### Metal's loading queue

One record of 14.2 MB from a file that nothing had read, scattered places, three runs of 60, right bytes:

| | Until it's loaded, ms | Until the GPU has used it, ms |
| ---- | ---- | ---- |
| Reads of 1 MB by 8 threads, past the file cache | **2.5** | **3.1 to 3.2** |
| Metal's queue, one load | 6.4 to 6.8 | 7.0 to 7.3 |
| Metal's queue, loads of 1 MB | 3.8 to 3.9 | 4.3 to 4.4 |

Records read one after another in the file's order, three runs of 16, were the other way round: Metal's queue took 1.6 to 2.0 ms, and reads 2.4 to 2.5. It reads ahead. Experts aren't in order. With 8 or 32 records at once, all are the same within 4%: the disk is the limit.

It leaves a copy of all it loads in the file cache. A load past the file's end was reported as complete, without an error. One that was cancelled hadn't signalled its event after two seconds, so work on the GPU would have waited until somebody else did. **It isn't used.**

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
| One host, room for 79% of all experts | 70% | 63% |
| One host, room for 91% | 79% | 75% |

**Way 1 asks for more:** it's chosen before the picks are known, so *all* of a layer's experts have to be on the list, picked or not. It is for models that fit. The numbers above are for [going on before it's known](#later-go-on-before-its-known), which would take them for models that nearly fit. Until then, way 2 helps there.

```text
Today   GPU  router ─┐        ┌ experts, combine, next router ┐
        CPU          └ find ──┘                               └ …

Way 1   GPU  router ─ experts ─ combine ─ router ─ experts ─ combine ─ …
        CPU  records ahead, reads picks afterwards

Way 2   GPU  router ─ experts on the list ──────┐┌ the others, combine, next router ┐
        CPU          └ read, load the others ───┘                                   └ …
```

## The list

**A table of addresses:** where each expert's matrices are, or *none*. The kernel reads the table, and the GPU is told of all listed buffers once per submission.

**Planned at first, and not needed:** slots as places in a few large buffers, and slot numbers in the list. Telling the GPU of 288 buffers [costs nothing that shows](#way-1-as-built). What the table below says of large buffers is for then.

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

## Way 2 in steps

```text
host   │ router ends a segment │ commit "early" │ wait for router │ read picks, load the missing │ commit "rest"
queue  │ router ──────────────▶│ early: picks on the list ─────────────────────▶│ rest: the missing, add up │
```

**1. Who is on the list.** Pins last as long as the step's work on that layer, not longer. What lasts is the table of addresses, which pins nothing.

| | |
| ---- | ---- |
| Who wants to be | `Keep::stays(key)`: by default nobody. `Popular` says its group |
| `ExpertStore::kept(layer, need)` | Pins those that want to be, and are loaded, while `need` slots stay that nothing pins. `need` is the most experts that the call can ask for: the smaller of rows × picks and the layer's experts |
| The table | Made when it's first needed. It's used again if the same slots hold the same experts. The check compares slots, not only experts |
| A request that finds no slot | Happens only if others took the room meanwhile. Then the host waits until the early work has ended, which gives its pins back, and asks again. So for one step at a time, what works today still works. With several steps on one store, one may find the room taken that another holds early, where it wouldn't today |
| The pins | Are held until the block has asked for all its experts, so that none is dropped and loaded again |

**2. Which layers.** Those whose route has one reader, a `Moe` that can run like this, and whose rows are there when the route is. Its own layer counts, not the router's. Such a layer always lands its route, also if all its picks are listed, so the store's rule sees them. Way 1 is for stores whose experts never leave.

**3. The boundary.** At `Cut::Land`, the callback gets a `Boundary`. It can commit work that starts *early*, as a segment of the step in the same queue, and then wait for the router. That wait is for all that came before, to have succeeded. Early work counts among the three that may be under way. What continues goes by the queue's order. If early work fails, the step does, and nothing lands or is published after it.

**4. Two halves of a block** (`MoeEarly`).

| | |
| ---- | ---- |
| `early` | From the device route: each pick's output, at its row and place. Nothing that counts for one that isn't on the list. An id that isn't an expert fails the batch |
| `rest` | From the landed route: the picks that aren't on the list, into memory of their own, as many as there are. Then the sum of all, each pick once, in the same order as ever. With nothing missing, only the sum |
| Between them | The early outputs and who was listed, bound to the block's own output value: `Bound::Early`. The block's output takes its place, so it's freed then |

**5. What the rule sees.** The host requests *all* of the landed picks, listed or not. Listed ones are there, and their leases go back at once. A rule counts every pick once per call, as today. It may still choose others to drop, as pins take candidates away. That changes reads, and no answer.

**6. When it's worth it** is measured, with real loads: no pick on the list, some, all; one row and long prompts; and against way 3 with the same routes. An engine chooses by that. Nothing runs early unless it's asked for.

## A pick that isn't there

- **Way 1 can't have one,** unless something is wrong. The kernel still checks each id, in 32 bits, before it looks it up. An id that isn't an expert, or has no slot, reads nothing. That pick's output is zeros, the launch's *error word* is set, and the row it's added to holds anything.
- **A launch has an error word of its own,** zeroed before. What follows in the same batch may still run. What ended it is read before anything is reported, landed or published. The first failure of a step counts, also if later submissions succeed.
- **In way 2** both sides go by the same list. What isn't on it is an ordinary miss, for the CPU. Each side writes its outputs by row and pick, so each pick is run once, by one of them. They are added up once, after both have succeeded.
- **In way 2 the CPU sees the router's end early.** The router is submitted by itself, the experts on the list right behind it. The CPU lands the route while those run. Today, the work behind a boundary is opened only afterwards.
- **If anything fails,** what was submitted is waited for before leases go back. What ran ahead wrote only the step's own memory.

## The same bytes

Each pick runs the same function on the same row and the same weights. A row's picks are added in the same order: as picked, or by expert id, and by place for equal ids. Shared experts stay a sum of their own.

**The first kernel is for** stored weights, one layout for all of a layer's experts, and as many picks for every row. Anything else goes the way it goes today: rounded weights, unquantized or mixed layouts, experts with a formula of one's own, routers that the CPU finishes, several hosts.

## In the code

- **The plan stays as it is.** `Router` and `Moe` are what they are. Passes that need picks on the host, as the one for several hosts, still get them.
- **A route that stays on the device is a value of its own kind** when a step is recorded, so it can't be taken for activations. It is chosen only if the router can make it, the way to run experts can take it, and *nobody else* asks for the picks.
- **Reading picks back** is for whoever wants them: rules of what to keep, traces, tests. If nobody does, it isn't done.
- **Rules of what to keep see every pick, once per call,** however a call is split: the landed picks are all requested.

| Crate | New |
| ---- | ---- |
| `core` | A device route among what lowering binds. Cuts that don't wait. Queues with an identity |
| `rheon-experts` | Lists of what is loaded, `Resident`, and the same from `OnDemand` with a kept group |
| `layers-moe` | `RunsRouted<B, X>`: a way to run experts from a device route and a list. `RunsExperts` stays, and is what it falls back to. Any crate may write either |
| `backend-cpu` | The reference: it reads the route when its op runs |
| `backend-metal` | A kernel that looks up addresses, and one that orders picks. Batches that look at error words when they end |
| `arch-glm5` | Every router ends a segment. Only routes that the CPU needs land |

**No hidden stop.** Today, work that continues a step makes Metal's thread wait for what came before. Submissions of one step on one queue don't need that, as Metal keeps their order. So a step may have several submissions and one completion. Three may be on the way, unless the step says otherwise. That is a number, not bytes: for a long prompt, scratch is up to three times a layer's. The host sees nothing of a step after a segment that failed.

## Loading for what is missing

By threads that read straight into the slot, as [plan 6](06-loading-experts.md#reading) has it. Today's store still reads in the request, and copies. [Metal's loading queue](#metals-loading-queue) is no faster here, and less safe. What makes misses cheaper is asking earlier, which way 2 does, and [guesses](06-loading-experts.md).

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
| A list made while an expert loads, fails to load, or is asked for by others; a list dropped or replaced while a step runs; a slot that is wanted for another expert; a full store with two steps, each with a list of its own | Never read before it's loaded, never written while it may be read, no waiting in a circle. For one step at a time, always room for a miss |
| A write to one slot while the GPU reads its neighbor in the same buffer, and the other way round | Neither waits, and no byte is mixed |
| A step that is cancelled, dropped, or fails in its middle | Nothing is published, leases go back once the GPU has ended |
| A small model, all three ways, mixed | The same bytes. Stops and submissions are counted |

Planted mistakes, **on hosted CI only**: the bound of an id is left out, a list lets go of its leases early, equal ids are added the other way round.

## Order

| | What | Needs |
| ---- | ---- | ---- |
| 0 | Measured, as above | Done |
| 0b | Batches don't wait for what is done | CPU, then a free GPU |
| 1 | Lists; `Resident`; `RunsRouted` on the CPU; failure tests | Done |
| 2 | Way 1 on Metal, and GLM-5 | Done |
| 3 | Way 2, with lists from the kept group | Done |
| 4 | The chain again: layers per submission, long prompts, missing experts | A free host |
| 5 | Going on before it's known, only after its own numbers | A free host |

Both ways pass what was asked of them: 20 µs per layer for way 1, and a gain with some picks on the list for way 2. Way 2 with none on the list costs nothing here, as nothing is submitted then. The GPU's version can't know that before, so it's measured again.

## Not decided

| | Choices |
| ---- | ---- |
| How many layers per submission | One is best |
| Long prompts | Each pick reads its expert's weights on its own, as today. From some number of picks on, sorting them by expert is faster |
| Who is on the list besides the group | All that is loaded, if it can be taken off again in time |
| Afterwards | Sampling on the GPU (one more stop per token), and recorded commands used again |
