# Benchmarks: experts

Reading experts from disk, what a store keeps, guesses of experts, copies and their encodings. Each record is where its plan has it
until the plan is closed or cut down.

| Record | What was measured |
| ---- | ---- |
| [Reading](reading.md) | GLM-5.3-Flash, 4 bits, on two hosts: guesses of the next layers' experts, rules that count a prompt's rows, sizes of the pieces a read is cut into, the serving rank reading from one disk against two, and `Disks` against the trial's reader |
| [Rules of what to keep, replayed](rules-replayed.md) | One recorded session of 698 tokens, decoding only, room for 13 to 48% of the experts used: loads under `Faded`, `Popular`, a learned rule and knowing the future, next to least recently used |
| [Guesses on one host](guesses-on-one-host.md) | GLM-5.3-Flash on a 48 GB host alone and Qwen4 `bf16` on one host, every expert from disk: plain, split without guessing, and guessing experts; ms a token and bytes read |
| [Where loading still waits, with both guessers](where-loading-waits.md) | GLM-5.3-Flash on two hosts: of the experts each layer asks for, those loaded, guessed and missed, on each rank, and the settings tried against the misses |
| [What each piece is worth](what-each-piece-is-worth.md#one-off-at-a-time) | GLM-5.3-Flash on two hosts: the defaults with one piece off at a time, ms a token |
| [How often a later layer's router names its experts](later-layers-routers.md) | How many of a row's 8 experts a layer's router names from rows 1 to 4 layers earlier |
| [24 prompts, all on against all off, with power](what-each-piece-is-worth.md#24-prompts-all-on-against-all-off-with-power) | GLM-5.3-Flash on two hosts through the trial program: 24 prompts of 26 to 2,277 tokens, every capability on against off; ms a token and power |
| [Memory that is kept ready](memory-kept-ready.md) | One layer's experts on Metal, in paired blocks: all 288 experts in a residency set against none, back to back and after a pause |
| [Metal's loading queue](metals-loading-queue.md) | One record of 14.2 MB read from scattered places: threads reading past the file cache against Metal's loading queue, until loaded and until the GPU has used it |
| [How often a layer's picks are loaded](picks-already-loaded.md) | A recorded session of 698 tokens replayed: picks on a host's list of loaded experts, and layers with all of theirs on it, by room and hosts |
| [Why aligned reads](aligned-reads.md#before-building) | A replay of decode's expert loads on the serving rank of the two-host GLM-5.3-Flash engine: what requests wait for their loads, by how the reads are made |
| [The replay against live recordings](replay-against-live.md) | Three recorded runs of the reference workload, each replayed three times: the replay's waits against the live runs', and what recording costs |
| [The time per token a reacting replay predicts](reacting-replay.md) | The made-up GLM-5 on Metal, room for every expert against for 3: the change in time per token each arm predicts from the other's recordings, against live and against no change |
| [Aligned reads in the replay](aligned-reads.md#in-the-replay) | Each recording replayed with reads as asked and with aligned reads, alternating: request waits, mean and percentiles |
| [Aligned reads in the engine](aligned-reads.md#in-the-engine) | GLM-5.3-Flash on two hosts, the reference workload, reads as asked against aligned reads, alternating runs: ms a token |
| [A contiguous copy](contiguous-copies.md#one-copy-on-the-serving-ranks-external-disk) | The serving rank reading a plain mirror against a contiguous copy of every expert: writing times, the replay's waits, and two hosts' decode |
| [Whole records](whole-records.md) | `store.whole_records` off against on, from a contiguous copy: the replay, random loads and two hosts' decode |
| [Copies on every disk, and on both ranks](contiguous-copies.md#on-every-disk-and-on-both-ranks) | The `migrate` tool writing GLM-5.3's experts, by threads and checksums; then two hosts' decode with the routing rank's folder plain or contiguous, and the serving rank's sources a plain folder with one contiguous copy (the control) against contiguous copies on both disks |
| [Qwen4 `bf16`, one host and two](copies-qwen4.md) | Qwen4-35B-A3B `bf16`: the checkpoint against a contiguous copy, on one disk and two, on a 48 GB host alone and on two hosts preloaded; decode, prompt and start |
| [Why paletted scales](paletted-estimate.md) | GLM-5.3-Flash on two hosts, the reference workload: where decode waits, from each decoded layer's GPU work joined with its store calls and the serving rank's requests |
| [Paletted copies: GLM-5.3's experts migrated](paletted-migration.md) | 12,384 experts migrated on the serving host, plain against two paletted layouts: migration and verify times, size on disk, largest record, slots at each rank's budget, and bytes that start on a block |
| [Paletted copies: two hosts' decode](paletted-two-hosts.md#the-reference-workload) | GLM-5.3-Flash on two hosts, the reference workload: plain copies against paletted ones at equal slots and at the budget's; ms a token and prompt time |
| [Paletted copies: the mixed prompts](paletted-two-hosts.md#the-mixed-prompts) | The 24 mixed prompts, plain copies against paletted, paired by prompt: prompt and decode speed |
| [Paletted copies on two hosts, measured again](paletted-two-hosts-again.md) | GLM-5.3-Flash on two hosts at `a1e5fa9`, the reference workload: plain against paletted copies at equal budgets of 36 and 33 GiB; the earlier arms at 40 GiB with the routing host at its peak, not comparable; ms a token, prompt time, bytes read, peak memory |
| [Paletted copies: Qwen4's real checkpoint](paletted-qwen4.md) | Qwen4-35B-A3B, 4-bit experts, on a 48 GB host alone: the expert folder, a plain contiguous copy and a paletted one; slots and ms a token |
| [Why escaped experts](escaped-experts.md#before-building) | Qwen4-35B-A3B `bf16`: decode and prompt on one 64 GB host against the room for experts, with plain records; a prototype's reads of plain and escaped records from the 48 GB host's disks, as a burst and as a replay of decode's loads; and the room escaped records would give |
| [Escaped experts through the engine](escaped-experts.md#through-the-engine) | Qwen4-35B-A3B `bf16`: plain copies against escaped ones at equal slots and at the budget's, on each host class alone and on two hosts; ms a token and prompt time |
| [Encodings tried and not kept](escaped-experts.md#encodings-tried-and-not-kept) | Huffman-coded exponents of Qwen4's `bf16` experts: record size, and decoding then multiplying against the plain product. Huffman-coded 4-bit weight codes of GLM-5.3's experts: record size, and decoding against the read it saves |
| [Choosing victims in a full pool](choosing-victims.md) | A store's requests on a full pool of 512 to 6,536 slots, on the CPU: before and after a request's victims were chosen in one pass, then one pass against slots kept in order by worth, µs a call by misses and store time a token of decode-shaped requests |
| [Loaded picks first: where the time goes](loaded-picks-estimate.md) | The two-host GLM-5.3-Flash engine, before paletted copies: how many decoded requests mix loaded and missing picks, what the loaded ones wait, and what running them first would save |
