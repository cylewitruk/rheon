# What a palette's lookup costs the GPU

Measured before [palettes](../../design/experts.md#palettes) were built, with a prototype: main at `d3c7044`, GLM-5.3-Flash's
experts in 4 bits, on the routing and the serving host of a two-host run, two Apple silicon hosts of which the routing one's GPU
is about twice as fast per expert. The selections are from recordings of the reference workload (a 283-token prompt, 128 greedy
tokens, drafts and guesses on).

**What the palette costs the GPU.** The production `fused_picked` fast path, against a copy of it that reads scales and biases
through a palette (a three-byte read, a shift, a mask and a lookup): 300 recorded decode selections per rank, their experts' row
counts replayed on 48 real experts of one layer (8- and 9-bit palettes), each run as gate, up and down launches on made-up inputs.
Outputs bitwise equal in every selection. On the serving host the plain kernel took 56.5 µs an expert (the engine: 58), on the
routing host 29.5–30 (the engine: 28.5).

| | Routing host | Serving host |
| ---- | ---- | ---- |
| Whole selections | +4 to +8% | +3 to +4% |
| A selection whose experts each serve one row | 6 to 12 µs faster | 23 to 28 µs faster |
| Each further row of an expert (fitted) | +19 µs | +37 µs |

Likely, though not measured apart: a launch whose weights come from memory reads fewer bytes of metadata, so it is faster; an
expert's second row, whose weights are then cached, pays for the lookup again.

With the kernels as built, a paletted expert's products took less GPU time than a plain one's in the fitted slope of two hosts'
decode ([paletted copies on two hosts](../experts/paletted-two-hosts.md#the-reference-workload)).
