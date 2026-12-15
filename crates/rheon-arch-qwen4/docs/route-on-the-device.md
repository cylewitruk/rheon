# Qwen4's route finished on the device

**What was measured.** Whether a layer whose experts are all loaded runs faster from a route that the host never reads, on the real
checkpoint, and what the layer that guesses adds. The hosts, the 33-token prompt and the 512 tokens are those of
[one host, then two](one-host-and-two.md): greedy, three runs each, alternating, guessing off in the table. Every arm here finishes its
route on Metal; "every layer landing" then has the host read it. No revision was recorded; it came with
[#23](https://github.com/cylewitruk/rheon/pull/23).

| Arm | ms a token (last 128) | tok/s | Landings a decoding step |
| ---- | ---- | ---- | ---- |
| One host, `bf16` streamed | 37.3 to 40.0 | 26.1 | 42 |
| Two hosts, `bf16` split, preloaded | 28.3 to 28.6 | 35.1 | |
| One host, 4-bit, preloaded, every layer landing | 24.1 to 24.6 | 41.0 | 42 |
| One host, 4-bit, preloaded, layers on the device | 17.3 | 57.8 | 2 (the table rows) |
| Two hosts, 4-bit split half and half, preloaded | 24.9 to 25.0 | 40.0 | |

Two sequences of 512 tokens again, one a precision: landing or not, one host or two, the same. Against routes finished on the host
([there](one-host-and-two.md)), landing the packed route costs no more (one host `bf16` 37.3 to 40.0 against 39.0 to 40.4; 4-bit
24.1 to 24.6 against 24.1 to 24.8), and its tokens part from theirs (at the 104th token for `bf16`, the 219th for 4-bit), as
Metal's `exp` and its order of the softmax's sum aren't the host's. `bf16` experts didn't take the device path then. The gain is
the whole resident path's, which also changes how experts run; landing's alone isn't isolated.

## The layer that guesses

Milliseconds a token over the last 128 of 512 tokens. One host, 4-bit, its layers on the
device, guessing (`model.guessing`): 14.2 to 14.4 ms a token (70 tok/s, against 17.3 without), three runs, 237 of 274 guesses right
(86%), the same 512 tokens as without guessing. Two hosts, `bf16` split and preloaded, guessing: 22.1 ms a token (28.3 to 28.6
without), 239 of 271 right, the same tokens. Guessing adds the host's decision of what a step keeps to each step's landings, and the
guessing layer's route where it lands: three a step instead of two for the one-host 4-bit arm, whose guessing layer runs on the device
(`Engine::landings`).
