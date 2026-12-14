# Paletted copies of Qwen4's experts

Qwen4-35B-A3B (revision `849378c8`) with its routed experts in 4 bits, through `rheon::ready::qwen4`, built from `1e032ba`, on an
Apple silicon host with 48 GB alone, `store.gib = 6`, everything read from an external NVMe disk. Arms: F the 4-bit expert folder;
P a plain contiguous copy of it (`store.sources`); Q a paletted one, read as the rank's experts (`--experts`), whose catalog it
is. Three runs an arm, the order rotated each round, each from an empty store; 512 tokens after a 33-token prompt, timed over the
last 128. Q's products run `Stored`, decoding before each.

| Arm | ms a token (range) | Tokens a second | Slots at 6 GiB | Reads straight, through the buffer | GB read |
| ---- | ---- | ---- | ---- | ---- | ---- |
| F, the folder | 61.0 (60.6–61.4) | 16.4 | 3,640 | 0, all | 29.7 |
| P, plain copy | 57.8 (57.3–58.3) | 17.3 | 3,640 | all, 0 | 29.7 |
| Q, paletted copy | 59.9 (59.3–60.4) | 16.7 | 3,449 | all, 0 | 33.3 |

- **The same 512 token ids in all nine runs:** Qwen4 reads a paletted copy, its experts `Stored`, with nothing in its crate
  changed.
- **Paletting doesn't pay for Qwen4's 4-bit experts:** their records, whose palettes have 2^13 and 2^14 entries, grow 5.56%
  (1,769,472 to 1,867,776 bytes, 108 to 114 blocks), so the store holds 5.3% fewer and reads 12% more
  bytes, 3.5% slower than the plain copy, as the measured sizes said. Slots are the budget over each record's size.
