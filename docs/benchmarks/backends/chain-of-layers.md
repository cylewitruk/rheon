# A chain of routed layers

**What was measured.** A chain of 8 layers: a live router, 8 of 288 experts, a sum, and the next layer, back to back. A layer can
run in three ways: the GPU stops for the host to read the picks ("today", as rheon did before); it finds all experts itself and
goes on ("no stops"); or it starts with the picked experts that are on a list of loaded ones while the host sees to the others
("start early"). All layers share one set of experts' weights, as 8 sets don't fit. An Apple M4 Pro (48 GB), display off. 12
rounds, four in each of three processes, in turns; each is the median of 64 samples after 64. No revision was recorded. All of
rheon's ways gave the same bytes.

## Before building

A trial with picks known from a run before ([#14](https://github.com/cylewitruk/rheon/pull/14)). MLX picked the same experts in
the one sample whose picks were compared.

| | ms | Time ÷ today's | Saved per layer, µs |
| ---- | ---- | ---- | ---- |
| rheon today | 6.15 | 1 | |
| MLX, one graph | **4.37** | 0.714 (0.706 to 0.723) | 222 |
| MLX that looks at picks on the CPU | 5.51 | 0.899 (0.887 to 0.910) | 82 |
| **No stops,** a submission per layer | **4.30** | 0.702 (0.694 to 0.709) | 231 |
| The same, one submission for all | 4.51 | 0.737 (0.729 to 0.745) | 204 |
| **Start early** on 8 of 8 | 4.37 | 0.713 (0.705 to 0.721) | 223 |
| On 6 of 8 | 4.65 | 0.760 (0.752 to 0.768) | 187 |
| On 4 of 8 | 4.70 | 0.767 (0.758 to 0.776) | 181 |
| On 2 of 8 | 4.79 | 0.780 (0.771 to 0.790) | 170 |
| On none | 6.16 | 0.999 (0.979 to 1.019) | −1 |

- **The single call hid it.** There rheon is 1.06 times as slow as MLX. In a chain it is 1.41 times as slow.
- **Starting early on a few is most of the gain,** as the GPU is kept busy while the CPU looks.
- **These show the direction, not a bound.** Picks were known from a run before. So the GPU didn't look them up, and nothing held
  the experts back until the router had ended. On the other hand, the CPU still looked experts up.
- **With loads:** where the others take 2.4 ms to come, starting early on 4 of 8 takes 0.884 (0.867 to 0.902) times as long as
  today with the same wait (49.35 ms), and on 6 of 8 0.850 (0.845 to 0.855). Waits were sleeps, without a disk. This is from
  before the next point.
- **A hidden stop was found and taken out** for these numbers: a batch that waits for a load that is done already still makes
  Metal's thread wait for all that came before. With it, "no stops" took 0.935 of today's time. Skipping such waits is right by
  itself, and comes first.
- **A submission per layer was best:** recording all 8 before submitting costs 0.2 ms, with the same time on the GPU.

## The GPU finds the experts, as built

With all experts loaded, built in [#15](https://github.com/cylewitruk/rheon/pull/15).

| | ms | Time ÷ MLX's |
| ---- | ---- | ---- |
| rheon today | 6.17 | 1.41 |
| MLX, one graph | **4.37** | 1 |
| **The GPU finds the experts,** a submission ends after each router | **4.47** | 1.022 (±0.001) |
| The same, after each layer | 4.57 | 1.05 |
| No stops, with known picks | 4.30 | 0.98 |

- **Done, for this chain:** at most 1.05 was asked for. With at most three submissions under way, it takes as long (4.48 and 4.48
  ms).
- **Not like the last row:** there, experts didn't wait for their router, which takes 80 µs by itself.
- **Ordering picks once per row,** not for each value, took off about 11 µs per layer.
- **Telling the GPU of 288 buffers per submission** costs nothing that shows: with the buffers kept ready instead, it took as
  long. So a table of addresses is what is used, not slots in large buffers.

## Starting early from a list, as built

Built in [#16](https://github.com/cylewitruk/rheon/pull/16). Each layer has a list of 120 other experts, and of as many of the 8
picked ones as the first column says. Lists' tables were made before. The second half has a sleep of 2.4 ms in each layer with a
missing expert, as a stand-in for a load.

| Picked ones on the list | ms | Time ÷ today's | With waits, ms | Time ÷ today's |
| ---- | ---- | ---- | ---- | ---- |
| Today | 6.13 | 1 | 49.11 | 1 |
| None | 6.17 | 0.999 (0.982 to 1.016) | 49.00 | 1.003 (0.994 to 1.012) |
| 2 | 4.64 | 0.756 (0.752 to 0.760) | | |
| 4 | 4.64 | 0.756 (0.753 to 0.759) | 42.54 | 0.871 (0.857 to 0.884) |
| 6 | 4.61 | 0.752 (0.750 to 0.754) | 40.48 | 0.826 (0.816 to 0.836) |
| All 8 | 4.44 | 0.733 (0.724 to 0.742) | | |

- **Nothing is lost that shows** if none of the picked ones are on the list.
- **Two on the list are worth nearly as much as all,** without loads: the GPU is kept busy.
- **Not measured:** real loads, long prompts, what `OnDemand::kept` costs, and whole models.
