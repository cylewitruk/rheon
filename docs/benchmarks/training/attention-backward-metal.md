# Attention backward on Metal

Sharing the Q·K and V·dY dots across gradient tiles made a 32-row backward over 32,768 cached tokens
**9.08× faster** on an Apple M4 Max. Over all 4,096 rows with a 128-token sliding window, the full change
gave **20.53×**. This includes skipping keys outside each intermediate block's span.
The measurements cover one attention backward call. Whole training steps, CUDA and Vulkan are unmeasured here.

## Workload

One sequence, 32 query heads, eight K/V heads and 128 channels per head unless marked otherwise.
The last query ends at the last cached token. Full reads are causal. Window sizes include the current token.
Q, K, V and dY use the shared hashed generator with seeds 1 through 4, scaled by 0.25. Activations use BF16,
dY and gradients use f32, the score scale is the inverse square root of the head width and weighting is wide.
There are no score transforms or sink. Each K and V allocation covers up to 4,096 rows except in contiguous controls.

Measured on one Apple M4 Max with 64 GiB, macOS 27.2.1, Rust 1.100.1 in release.
Both builds use `83ec9f6d953b` plus the same prerequisite, Vulkan LoRA and K/V projection patches
(SHA-256 prefixes `4ec0b0157542`, `18e21c4d20c2`, `b0952b67a27d`). The new arm adds `d17515f23d40`.
Both used identical measurement code. The device reported zero utilization before each case.
A traced call checked launch counts and all three output hashes. Both arms matched byte for byte,
with finite, nonzero gradients and matching hashes again after timing.

## Paired results

Wall time runs from creating a batch to host completion, including cache joins and scratch allocation.
Inputs, output buffers and forward normalizations are already on the device. Both arms used one traced check
and one excluded pilot before ten paired blocks alternating which arm ran first. Each block took the median
of five calls for pilots below 8 ms, three below 100 ms, otherwise one, using the slower pilot for both.
Times are medians across blocks. Speedups are geometric means of paired old/new times with 95% Student
intervals on log ratios. All comparisons in this table cleared the 5% saving threshold.
Peak RSS per process includes setup and verification. It does not measure Metal scratch separately.

| Cached | Queries | Window | Old ms | New ms | Speedup (95% interval) | New launches | Peak RSS MiB, old / new |
| ---- | ---- | ---- | ---- | ---- | ---- | ---- | ---- |
| 256 | 64 | full | 42.067 | 2.776 | 15.02× (14.58–15.47) | 5 | 23.5 / 23.3 |
| 256 | 256 | full | 91.425 | 7.135 | 12.70× (12.32–13.09) | 20 | 41.0 / 40.6 |
| 1,024 | 1,024 | full | 1,153.678 | 90.043 | 12.65× (12.45–12.84) | 160 | 122.1 / 122.8 |
| 1,024 | 32 | full | 101.153 | 6.106 | 16.57× (16.25–16.90) | 5 | 34.9 / 34.8 |
| 4,096 | 32 | full | 396.465 | 42.202 | 9.38× (9.35–9.42) | 20 | 92.2 / 91.5 |
| 16,384 | 32 | full | 1,583.103 | 176.302 | 9.00× (8.92–9.08) | 20 | 354.4 / 353.9 |
| 32,768 | 32 | full | 3,194.581 | 351.584 | 9.08× (9.01–9.15) | 20 | 682.5 / 682.4 |
| 32,768 | 32 | 4,096 | 467.372 | 29.114 | 15.81× (15.25–16.39) | 5 | 668.4 / 667.8 |
| 32,768 | 32 | 128 | 95.531 | 9.444 | 10.10× (9.92–10.27) | 5 | 666.2 / 665.7 |
| 32,768 | 32 | 8 | 84.075 | 8.979 | 9.33× (9.24–9.41) | 5 | 666.2 / 665.5 |
| 4,096 | 4,096 | 128 | 2,078.750 | 100.203 | 20.53× (20.14–20.92) | 320 | 443.0 / 444.2 |
| 4,096 | 4,096 | 8 | 1,118.410 | 19.551 | 57.08× (52.85–61.65) | 320 | 443.0 / 444.2 |
| 32 | 1 | full | 4.792 | 0.484 | 9.60× (7.26–12.71) | 5 | 17.3 / 16.6 |
| 256 | 256 | full (8/2 heads, width 32) | 17.835 | 4.298 | 4.08× (3.96–4.20) | 20 | 18.2 / 17.8 |
| 32,768 | 32 | 128 contiguous | 94.618 | 7.262 | 13.18× (12.88–13.48) | 5 | 594.4 / 593.7 |
| 32,768 | 1 | 128 | 16.312 | 6.957 | 2.31× (2.24–2.38) | 5 | 664.9 / 664.2 |

The old arm issued four attention launches throughout. The new arm issued five per block.
A 32,768-token cache with 32 queries is a late chunk. A full 32,768-row backward was not timed.

## What changes the gain

**Block boundary.** With 4,096 cached tokens and 32 queries, widening the window from 1,024 to
1,025 tokens split one block into two. New latency rose 40% while old latency barely moved.
Allowing the backend to retain 1 GiB of freed buffers left most of the increase in place.
The split adds launches and partial-sum traffic. These runs do not separate those two costs.
The [block sizing comparison](attention-block-sizing-metal.md) tests reusing that space for more rows.

| Window | Freed buffers retained | Old ms | New ms | New / old (95% interval) | New launches |
| ---- | ---- | ---- | ---- | ---- | ---- |
| 1,024 | None | 107.362 | 6.484 | 0.0602 (0.0595–0.0609) | 5 |
| 1,025 | None | 107.566 | 9.082 | 0.0843 (0.0832–0.0854) | 10 |
| 1,024 | 1 GiB | 107.228 | 6.449 | 0.0599 (0.0587–0.0612) | 5 |
| 1,025 | 1 GiB | 107.303 | 8.821 | 0.0818 (0.0809–0.0829) | 10 |
| 4,096 | 1 GiB | 391.809 | 41.556 | 0.1060 (0.1055–0.1065) | 20 |

**Key span control.** Both diagnostic arms used the new kernel over 4,096 queries and cached tokens.
Only the intermediate dK/dV grid changed. Each arm launched attention 320 times. Ranges are the minimum
and maximum of ten block medians.

| Window | Entire cache, ms | Active span, ms |
| ---- | ---- | ---- |
| 8 | 76.297 (76.208–76.485) | 17.493 (17.437–17.593) |
| 128 | 148.121 (147.746–148.457) | 97.394 (97.235–97.681) |

The benefit of skipping untouched keys grew as the window narrowed. The 57.08× result includes both
this change and dot reuse. It cannot be attributed to dot reuse alone.

Raw paired-block SHA-256 prefixes are `44c9f5a56ac7cd` for the main comparison,
`36eac8f3b4248a` for boundary and layout controls and `60846299177908` for the key-span diagnostic.
