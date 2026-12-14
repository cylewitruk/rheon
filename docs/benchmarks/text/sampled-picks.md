# Sampled picks on the device

What a decoded token costs when a reply is sampled, by where its pick is chosen: the host sorting the whole row of scores, as it
did at first; the host selecting the top `k` and sorting only those, as it does now; and the device (`engine.choose_on_device`),
by the same arithmetic ([choosing](../../design/text-and-serving.md#choosing-tokens)). And how the device's picks were held
against the host's.

## Speed

Measured on an Apple silicon host (64 GB), Qwen4-35B-A3B with 4-bit experts held (`examples/qwen4`, since replaced by `rheon`;
`store.gib=20`, preloaded), a 58-token prompt, sampled by the checkpoint's settings with seed 1, 160 tokens, ms a token over the
calls after the first eight rounds, three runs an arm, arms alternating, warm. No revision was recorded.

| Arm | `top_k` 20 | `top_k` 1024 |
| ---- | ---- | ---- |
| The host sorting the whole row | 37.3 to 42.5 (one slow run; its median call 37.6) | 37.6 to 38.1 |
| The host selecting the top `k` | 28.5 to 29.2 | 28.6 to 29.4 |
| The device | 23.9 to 25.6 | 24.7 to 24.8 |

Every run of both `top_k` gave the same 160 ids. The device chose all 160 picks of each timed run and handed none back; the host
reads 8 bytes a pick in place of a row of 248,320 `f32` scores, and uploads 8 bytes of counts (the reply has no penalties). The
host chooser alone takes 2.5 ms a pick on that row with selection; the rest of the 4 to 5 ms isn't attributed (reading the row
back and converting it weren't timed apart). So Qwen4's presets choose on the device, and GLM-5.3-Flash's doesn't until it is
measured.

Not measured: choosing on the device for GLM-5.3-Flash; where the device and the host cross (`top_k` 1024 is the most the device takes, not a
measured crossing).

## The host's picks

Metal's kernel gives the host chooser's pick on every fixed vector it takes, and in 648 comparisons over 12 random rows of 1 to
248,320 scores in `f32` and `bf16` (each after a row with a NaN, with several seeds, choice indices and positions past 32 bits),
on an Apple silicon GPU; the portable `exp` and the divisions are the host's bit for bit where the host's result is normal, and
the guards hand back the rows they should, a penalty's 50 times over in every SIMD group. Through the engine, on the made-up
GLM-5, Qwen4 and Llama (whose plans score every row of a chunk), replies chosen on the device are the host's across cuts, resumes,
held picks, landings that decide in the step, and rows handed back. CUDA's kernel and its test are written; the test has run with
the CPU in the device's place, not on a GPU.

Metal flushes `f32` subnormals to zero, measured on an Apple silicon GPU with the backend's options: a smallest-normal halved
gives 0, and −1 divided by 10³⁸ gives −0. That is why the kernel has guards.
