# The GPU kept awake

**What was measured.** GLM-5.3-Flash, 4 bits, on two Apple silicon hosts, decoding after 283 tokens of a prompt: each rank's GPU
left alone or given work that nobody needs (`Backend::keep_awake`: one threadgroup, two launches of 0.5 ms under way at all
times). A model that waits for experts stops its GPU in every layer, and the clock falls to a third or a half of its speed. One
run each, so small differences mean nothing. No revision was recorded; it came with
[#20](https://github.com/cylewitruk/rheon/pull/20).

| | Per token, mean after the first 8 of 160, 32 and 33 GiB of slots | Nothing to load: the last 8 of 40 tokens again, third time | GPU clock of the routing rank |
| ---- | ---- | ---- | ---- |
| Left alone | 181.5 ms | 150 ms | 377 to 650 MHz |
| Routing rank kept awake | | 61 ms | 1578 MHz |
| Serving rank kept awake | | 123 ms | |
| Both kept awake | 154.6 ms by a program beside it, 155.1 ms by rheon | 61 ms | 1578 MHz |

- It costs power: about 8 to 9 W on the routing rank's GPU instead of 0.8 W, and the share of the GPU that one threadgroup has. So
  it is asked for, and not on by itself.
- It doesn't help memory to stay [kept ready](../experts/memory-kept-ready.md): that takes work of a queue that knows it.
