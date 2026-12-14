# Three turns on real checkpoints

A conversation of three turns on a real checkpoint, alone on one host, to see that each turn goes on from what the engine kept of
the one before: the prompt's ids, how many of them were taken from a saved point, and how the reply ended.

Through `examples/chat`, greedy, a tool offered, a reply of at most 256 tokens, three turns (the call, its result, a new user
turn):

| Model and host | Turn 1 | Turn 2 | Turn 3 |
| ---- | ---- | ---- | ---- |
| Qwen4-35B-A3B, 4-bit experts held, on an Apple silicon host (64 GB) | 214 prompt ids, a call `get_weather {"city": "Paris"}`, ended by `<\|im_end\|>` | 258 of 284 prompt ids reused, an answer | 364 of 388 reused, an answer |
| GLM-5.3-Flash, 4 bits, experts read from disk, on an Apple silicon host (48 GB) | 199 prompt ids, a call `get_weather {"city": "Paris", "unit": "c"}`, ended by `<\|observation\|>` | 280 of 298 reused, an answer, ended by `<\|user\|>` | 346 of 362 reused, an answer |

It is a check, not a timing: no times and no revision were recorded. `rheon run --conversation` has since replaced
`examples/chat`.
