# Contiguous copies of Qwen4 `bf16`, one host and two

Qwen4-35B-A3B in `bf16` (revision `849378c8`), through `rheon::ready::qwen4`, built from `9aa435c`, the same build in every arm;
the checkpoint 113.6 GB, of which 41.0 GB are n-gram tables kept on disk, so it runs from about 73 GB. Aligned reads in every arm.

**One host,** an Apple silicon host with 48 GB, `store.gib = 24` (about 40% of the experts), everything read from an external NVMe
disk but C's second copy. Arms: A the checkpoint; B a contiguous copy (62 GB, 3 min 49 s to write); C that copy and a second one
on the internal disk, as `store.sources`. Three runs an arm, the order rotated each round, each from an empty store. Decode over
the last 128 of 512 tokens after a 33-token prompt; prompt speed on the 2,266-token prompt, warmed.

| Arm | ms a token (range) | Tokens a second | Prompt tokens a second (range) | Reads straight, through the buffer |
| ---- | ---- | ---- | ---- | ---- |
| A, the checkpoint | 85.6 (85.3–86.0) | 11.68 | 54.4 (54.3–54.7) | 0, all |
| B, one contiguous copy | 80.4 (78.5–83.1) | 12.44 | 65.8 (65.6–66.0) | all, 0 |
| C, the copy on two disks | 65.9 (64.6–68.1) | 15.18 | 95.9 (95.7–96.0) | all, 0 |

- **The copy decoded 6.1% faster than the checkpoint and read prompts 21% faster; on two disks, 23% and 76%** (B to C: 18% and
  46%). Every range apart. The same bytes read in every arm (93.7 GB a decoding run); C's split between its disks about 45 to 55%.
- **The same 512 token ids in all nine runs, and the same 32 in the prompt runs.** Peak memory 32.0 to 32.5 GB in every arm.

**Two hosts,** that host as the serving rank and one with 64 GB as the routing rank, `bf16` split 52/48, its layer that guesses
on, stores of 33 and 31 GiB. Arms: A each rank's checkpoint; B contiguous copies (the routing rank's on its disk; the serving
rank's on its two). Three runs an arm, alternating.

| Arm | Ready (preloaded) | ms a token, preloaded | Prompt tokens a second, preloaded | ms a token, not preloaded (all 512) | Prompt of 33, not preloaded |
| ---- | ---- | ---- | ---- | ---- | ---- |
| A, checkpoints | 17.3 s (17.2–17.5) | 20.9 (20.5–21.2) | 365.5 (365.0–366.1) | 33.5 (32.8–34.7) | 2.55 s |
| B, contiguous copies | 12.7 s (12.5–13.2) | 20.8 (20.7–20.9) | 364.4 (363.3–365.1) | 29.6 (29.3–29.8) | 1.67 s |

- **Preloaded, the copies start 27% sooner and decode and read prompts alike:** nothing is read once the stores hold every expert.
  Not preloaded, they decode 12% faster over the whole reply and read the prompt 35% faster while the stores fill.
- **The same token ids in each set, and the same guesses** (239 of 271 right over 512 tokens).
