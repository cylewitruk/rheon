# Conversations on disk

Step 10 of the [roadmap](../roadmap.md). Reading a long conversation again can take minutes. This plan saves it to disk, so that it can go on after a restart.

**Needs first:** [branches and points](04-turns-and-prefixes.md).

## First version

| Call | What it does |
| ---- | ---- |
| `save(branch)` | Writes one point of one branch to one file |
| `load(file)` | Makes a branch from it |

Each file stands alone and never changes. The engine saves only when it is told to. Sharing parts between files
and saving automatically come later if measurements warrant them. [Plan 41](41-kv-cache.md#backing-file-lifetime)
covers temporary backing for live caches. Those files cannot restore a conversation.

## What is in a file

| Part | Details |
| ---- | ---- |
| **Model** | Its [lasting identity](../design/training.md#model-identity): weights, config, expert map, mask, adapters, limits |
| **Arithmetic** | Its name and version, the activation type and the hardware profile |
| **Branch** | Name and version; its tokens; tokens read. Also, unless its [independence](00-numbers-and-speed.md#promises) is proven: the kinds of steps, cuts, drafts and accepted counts, as [plan 4](04-turns-and-prefixes.md#what-a-branch-remembers) keeps them |
| **What is held** | Nothing, scores, a picked token, or the end |
| **Recurrent layers** | State and window |
| **Attention layers** | Keys, finished blocks, and the unfinished block's parts |
| **Guesser** | Its cache and the row that waits for its next token |
| **A list** | Each part's name, type, shape, place, size and SHA-256. The list has a checksum too |

What is needed to read the conversation again comes first in the file, at a fixed place, with a checksum of its own: the model, the past, tokens read and what is held. So it can be used even when the list or the states are damaged.

Only rows in use are saved, so a file can be loaded into another kind of cache.

**Size**, for the first target at 100,000 tokens: 1.2 GB of caches and 0.15 GB of recurrent state. That is 1.35 GB without the guesser. Reading it at 5 GB/s takes 0.27 seconds in the ideal case.

## When a file can be used

| The file | Result |
| ---- | ---- |
| Same model, and the same arithmetic on hardware that is [qualified](00-numbers-and-speed.md#promises) for it (portable arithmetic: any qualified hardware) | Goes on exactly |
| Same model, other arithmetic | Not loaded. `rebuild(file)` reads the recorded words again instead, also where this arithmetic would have picked another, and works out new scores. The caller has to ask for it, because later words may differ |
| Other model | Refused |
| Newer format | Refused, with its version in the error |
| States damaged, past intact | Not loaded. `rebuild` works |
| Past damaged | Refused |

## Saving safely

1. Take one published point of the branch. It can't change while it is written.
2. Create a new file next to the final place. Its name is unique, and only its owner can read it.
3. Write the parts in small pieces, then the list. Sync the file.
4. Give it its final name, only if nothing has that name yet, and sync the folder. So two processes can't replace each other's file.
5. Only now report success.

- A crash leaves either no new file or a whole one. A file that was saved before stays usable.
- Leftovers from crashed saves are removed at the next start, if no running process owns them.
- If the disk is full, saving fails and the conversation goes on.

## Loading safely

1. Read the list, up to a size limit. Check its checksum, versions, identity and every shape against the model.
2. Ask the [budget](02-plain-engine.md#memory) for room next to what is already there.
3. Read in small pieces into new memory, checking each part.
4. Only then does the branch exist. After any failure, nothing has changed.

## Cost while running

Saving pins the point. If the conversation grows meanwhile, its cache may have to move, and both copies are counted. Reading the memory and using the disk can slow down writing tokens. That is measured, not ruled out.

## Privacy

- Files hold the conversation. The folder and files are for their owner only, from the moment they are created.
- Names are made by rheon and stay inside its folder.
- rheon sends them nowhere. A backup or synced folder that the user chose may still copy them.
- `delete` removes a file. A setting limits how long files are kept.

## Code

| Crate | Holds |
| ---- | ---- |
| `rheon-checkpoint` | Files, checks, saving, loading |
| `rheon-core` | `Persist` writes and reads named parts in pieces. Today it needs everything in memory at once |
| `rheon-arch-glm5` | Its parts, loaded for the model at hand |

## Tests

- *Goes on:* save, end the process, load in a new one, then go on. Same ids, scores, states and caches. Each held thing; mid-block; after guesses; two forks; other kinds of cache; CPU and Metal.
- *Crash:* stopped at every write, sync and rename, for a first save and a later one.
- *Two processes:* the same final name; deleting while the other reads.
- *Damage:* each byte of a small file; cut off; huge sizes in the list.
- *Identity:* each thing that can differ.
- *`rebuild`:* a damaged list; damaged states; a past whose picks this arithmetic wouldn't make; save, rebuild and go on where independence isn't proven.
- *Budget:* loading and saving, one byte below and at the peak, with a cache that moves.
- *Disk:* full, slow, gone.
- *Privacy:* rights of every file, also half-written ones.

## Measured

Time to save and load by length, with checksums and syncs; how much slower writing is meanwhile.
