# More from several hosts

Step 11 of the [roadmap](../roadmap.md). With [expert parallelism](03-expert-parallel.md), one host routes and the others compute their own experts. This plan lists ways to get more out of the same hosts, in the order to try them.

**Needs first:** expert parallelism running, with marks on every host.

## Order

| | Try | Ideas | When |
| ---- | ---- | ---- | ---- |
| 1 | **Better shares.** Only the ownership file changes | 18 | First |
| 2 | **Copies,** then choosing by how busy hosts are | 17, 18 | If a few popular experts often decide who ends last |
| 3 | **Several links** | 20 | If messages wait for a link |
| 4 | **Splitting conversations** | 15 | After [helpers](09-helpers.md), if they are often busy. Needs its own plan |
| 5 | **Reading and writing apart** | 19 | After [saving](10-saving.md), if prompts still hold up writing. Needs its own plan |

Each is kept only if it takes time off whole tokens or prompts. A change can make one part faster and the whole slower. In the prototype, one did, by 15%.

## Finding what is slow

Look at the whole path of a layer, and at what *ended last*:

| Seen | Likely cause | What helps |
| ---- | ---- | ---- |
| Another host starts late | The routing rank sent late | [Plan 5](05-routed-layer.md) |
| Another host waits for its disk | Wrong experts in memory | [Plan 6](06-loading-experts.md), or other shares |
| One host computes longest, again and again | Uneven shares | Better shares, copies |
| Messages wait in line | The other host hasn't made room, or is busy | [Plan 3](03-expert-parallel.md)'s limits, other shares |
| Messages wait in line, and the other host is free | The link is full | Several links |
| Attention or combining takes the time | Not a question of hosts | Elsewhere |

Ideas are ranked by [replay](06-loading-experts.md#replay) on recordings that weren't used for tuning, and then by live runs.

## 1. Better shares

A tool makes a new ownership file from recordings: which experts were used, how long hosts took, what had to be loaded. The answer stays the same, whoever owns what.

**Open.** Keep the ready builder at `8b0462a` as a control. It sends experts missing locally to the serving
rank and uses `in_share` for the rest. Compare on the same eligible sources and [memory budgets](02-plain-engine.md#sizing-the-expert-pool).

1. Replay uniform, skewed and shifting routes. Use frequencies and co-occurring picks, per-rank residency,
   [disk service](06-loading-experts.md#choosing-a-disk), compute and communication to
   [predict](https://github.com/cylewitruk/rheon/issues/125) the last completion at each join. Account for overlap and queueing.
2. Choose a deterministic placement at load time first. Validate coverage, reachability and memory against
   the supplied topology. Compare with the control on held-out routes and live runs. Record prediction error,
   last rank, misses, traffic, prompt time and decode tails. Vary rank counts and uneven budgets in emulation.
3. Only then compare choosing among existing copies with moving ownership during a run. Include transfer,
   synchronization, displaced records, cold misses and how long the new mix lasts. Show the break-even time
   and check that shifting demand cannot cause repeated moves that erase the gain. Finish outstanding work
   against its original placement and preserve pick order and qualified output bytes.

## 2. Copies (17, 18)

An expert may have several possible hosts. That is not the same as being in memory there:

| A host | Costs |
| ---- | ---- |
| **may** compute it: it has a checked copy on disk | Disk space |
| **has** it in memory | A slot, which something else can't have |

**First stage:** for each chunk or wave, an expert gets *one* host, which computes all its picks. Splitting them would load it twice and send rows twice. The choice uses what the routing rank knows: what each host already got in this layer, and what it probably has in memory.

**Second stage:** the choice also uses how fast hosts have been lately, with loads, waiting and messages. It changes slowly, so that work doesn't swing back and forth. A host that gets no copies' work is fine.

Every pick is computed exactly once. The choice may differ between runs. The answer can't.

## 3. Several links (20)

Two hosts may be joined by two cables. But only one message at a time is under way between two hosts today, so a second cable alone gains nothing. So:

| Part | Rule |
| ---- | ---- |
| **Message** | One link carries a request, all its parts and its reply |
| **At once** | One message per link, within a limit on all bytes between the two hosts |
| **Matching** | By ticket and place, in any order |
| **Check** | That links really are different cables |
| **Failure** | If one link breaks, the group ends as [before](03-expert-parallel.md#who-holds-what-until-when), and other links' messages are taken in or closed |

It is worth trying only when much is sent: prompts, or many rows.

## 4. Splitting conversations: what its plan must settle

Every host routes some conversations and computes experts for all. In the prototype, this paid with 8 to 16 conversations, in runs that also changed other things.

| Question | Why |
| ---- | ---- |
| Two hosts that wait for each other | Each could hold its last slot, or its place in line, while it waits. So slots are given back when computing ends. A combine is submitted only when its replies are there. Answers always have room |
| When two hosts' work may share a launch | Same model, layer, layout and arithmetic, and only if both are ready |
| A cancel in a shared launch | One part is thrown away, and the other goes on |
| Memory for both roles | Weights, states and messages, on each host |
| A host that routes but has no experts | It still needs a link to those that do. Only a host that neither asks nor answers for experts needs none |

Tested with one slot and one message each way, and with three hosts in a circle.

## 5. Reading and writing apart: what its plan must settle

One host reads a prompt, and the state moves to the host that writes.

| Question | Why |
| ---- | ---- |
| Who owns the conversation? | Exactly one host may advance it, also if a message is lost. The new host has to have checked everything first |
| Same bytes on both? | Every kernel of prompt, writing and head has to be tested on both GPUs. For hosts that only compute experts, those are enough |
| What does it cost? | 1.35 GB at 100,000 tokens: about 0.25 s on an ideal link, plus both copies in memory. And the *next* tool output has to be read where the state now is, or the state moves back |
| Is anything left to gain? | Both hosts still share experts. Answered on paper from marks first |

## Tests, for 1 to 3

- *Same answer* as the plain engine, alone and together, with 1 to 4 ranks: ids, states, caches, each pick's bytes.
- *Copies:* each possible host; a copy that isn't loaded, or is damaged; each pick exactly once; invented slow hosts, and no swinging.
- *Links:* replies in any order; a half-sent message while the other link has a reply; a slow link; a broken one; the byte limit, also with cancelled work.
- *Memory:* one byte below and at the budget on each host.
