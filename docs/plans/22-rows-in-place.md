# Rows that stay where they are

Attention reads the rows of earlier tokens. Today each step's rows are in a buffer of their own, and latent attention on Metal copies all of them next to each other, in every layer and for every token. This plan keeps them in one memory, so that a step only adds its own.

**Done when** putting the history together takes as many launches, and copies as many bytes, for a token after 1,000 rows as after 5,000, with the same bytes as now; and a token's time is measured at 4,000, 32,000 and 128,000 rows, before and after.

**Builds on** [piece 6](../design.md#piece-6-kv-contiguous) of the design, and replaces how it does it. Its first rule stays: *published rows are never written again.*

## What is slow

| Per token, in each of 11 layers | At 32,000 rows | At 128,000 |
| ---- | ---- | ---- |
| Latents read and written again, 1 KB each | 33 MB | 131 MB |
| Scratch that is zeroed for them | The same | The same |
| Launches, one for each earlier step | Up to 32,000 | Up to 128,000 |
| All layers, if 400 GB/s were the only limit, estimated | 1.8 ms, and 0.9 ms to zero scratch | 7.2 ms, and 3.6 ms |

What scoring, choosing and reading of rows costs, stays: it's the model's own work.

## What was measured

One layer of latent attention for one token, with made-up `bf16` weights: latents of 512, 64 heads, 2,048 keys chosen in blocks of 16. Apple M4 Pro, display off. 12 rounds, four in each of three processes, in turns; each is the median of 40 samples (16 for steps). All ways gave the same bytes.

| Rows | Today, rows from one prompt | Today, a buffer for each row | Rows in place |
| ---- | ---- | ---- | ---- |
| 4,096 | 1.77 ms | 9.80 ms | **1.74 ms** |
| 32,768 | 2.72 ms | Not measured | **1.78 ms** |
| 128,000 | 5.55 ms | Not measured | **1.83 ms** |

- **More than the estimate:** a copy costs its launch, its scratch and its zeros, not only its bytes.
- **Rows that came one by one were the worst:** each is a copy of its own.
- **Not measured:** whole models, and moves when a memory is full.

## How it works

```text
memory  │ committed rows (read only) │ this step's rows │ room │
                                     ▲ given out only if no handle reaches further
```

A *memory* knows how far its live handles reach. A new buffer is put right behind another one only if that one is the last. So the same bytes are never given out twice, and nobody has to own the room.

| | |
| ---- | ---- |
| **A step** asks for its rows right behind the committed ones | It gets them if there's room, and nobody else has it |
| If it doesn't | It makes a larger memory, with the committed rows first and its own behind them. It copies the committed rows there |
| **Publish** | The step's rows are cut to the accepted ones, and *frozen* onto the committed ones: one handle that reads both |
| **Drop, or cancel** | The rows' handle goes. The room is free again once the last command that uses it is gone |
| **Checkpoint** | Shares the frozen handle, however long it is |
| **Fork, or going back** | Two branches may ask for the same room. The first gets it, and the other moves once |

So there is no tail to own, to give back, or to lose.

## What a backend offers

Optional, as [`keep_ready`](../../crates/rheon-core/src/backend.rs) is. A backend without it keeps a buffer for each step, as today.

| | |
| ---- | ---- |
| `row_bytes_align` | What a row's bytes have to be a multiple of. By default there's nothing like this |
| `move_rows(batch, width, from, out)` | Copies rows one after another |
| `alloc_with_room(desc, room)` | A buffer at the start of a memory with more room |
| `alloc_after(before, desc)` | A buffer right behind `before`, or nothing. It holds anything |
| `freeze(before, buffer, bytes)` | Keeps the buffer's first bytes: one read-only handle over `before` and those. Or the buffer back: if it doesn't follow, can't be cut there, or is in use |

`Frozen<Buffer>` derefs to `&Buffer`, and never gives `&mut`. Whether there's room is asked, and the room is taken, under one lock. A joined handle counts before the one it's made of goes. Every handle has an identity and a count of users of its own, so `in_use`, and the check that a step's buffers weren't exchanged, stay exact.

**Metal.** An `Allocation` becomes a range of a `Memory`: the Metal buffer, who uses it, and the ends of its live handles. Uses have ranges, so a queue that writes a step's rows doesn't keep others from reading the committed ones. All ranges of one memory are taken at once, and memories in order. Barriers go by the memory and its bytes, as they do for parts of an allocation today. Copies use absolute offsets. Memory goes back to the pool once, as a whole. A new memory's first buffer is zeroed. Its room holds anything.

**CPU.** A range of the same locked bytes.

## Who uses it

`Grown`, in `rheon-states`: the rows of one tensor, with the rules above. GLM-5's state uses it, and `Rows` will.

- **Windows.** Rows before the window aren't read any more, and their bytes stay until the memory is full. Then only what is needed moves. So a window of 16 rows in a memory of 256 moves once in 240 tokens. A memory more than twice as large as a new one would be is given up at the next step.
- **Room.** A new memory has room for the larger of a given number and five quarters of what's needed, in steps of 256 rows. Appending alone copies fewer than 5 rows per row.
- **A move** is recorded by the stage that writes the state, into its own batch. Stages that read what is kept read the old rows; the writer reads the new ones. The old memory stays until the step is published.
- **Where rows can't be cut** (their bytes don't fit the alignment), or a backend offers nothing, it's a buffer for each step.
- **The unfinished block.** Index keys and gates before the block that isn't finished are dropped when a step is published, at the block of the *accepted* rows. That helps by itself, and comes first.

## On Metal

`together` looks whether the ranges asked for follow each other in one memory. If so, it returns one view of all, that keeps every handle in use until the GPU is done. Otherwise it copies, as now. The step writes its rows and reads all in one encoder: the ranges overlap, so a barrier is between them.

## Tests

- **Against a plain list of rows:** generated sequences of steps, accepting none, some or all, drops, cancellations, checkpoints, forks and going back, with growth in between; with the number of moves that the rules say. On the CPU, with every checkpoint read again at the end.
- **The memory:** a buffer behind one that isn't the last, behind one whose neighbour is still used by a queued command, behind a frozen range that a checkpoint extends; two branches that ask at once, from two threads; a detached writer; equal parts that are exchanged; shortening and freezing while in use; a recorded read that is committed late.
- **Metal:** offsets that aren't zero, with neighbours that mustn't change; a second queue that reads what is committed while the first appends; a read and a write of neighbours in one encoder.
- **Windows:** thousands of rows, one by one; a verification longer than its window, with one row accepted.
- **Counts:** launches and bytes that put the history together, and buffers, don't depend on its length, whether it came in one prompt or token by token. Moves are counted apart.
- **GLM-5:** the same logits as with a buffer for each step.

**Planted mistakes, on hosted CI only:** room that is given out behind a handle that isn't the last; a move whose copy is left out; ranges taken to follow each other, with one left out between them.

## Order

| | What | Needs |
| ---- | ---- | ---- |
| 1 | Index keys and gates of finished blocks are dropped | Done |
| 2 | The backend's part, on the CPU | Done |
| 3 | `Grown`; GLM-5's latents and pooled keys | Done |
| 4 | The same on Metal; `together` | Done |
| 5 | `Rows`, with windows | Attention on Metal that reads `Rows`: until then, only the CPU runs it |
| 6 | Time per token against its length, before and after | Done for one layer |

## Not decided

| | Choices |
| ---- | ---- |
| Prompts | They still run row by row |
| Delta attention | Its state is replaced, not extended, so nothing here is for it. It's [item 4](21-microseconds.md) |
