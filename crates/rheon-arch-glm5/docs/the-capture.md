# GLM-5.3-Flash's capture

Every step's logits of GLM-5.3-Flash's own checkpoint through the builder on two hosts (`tests/capture.rs`, ignored), to hold a
later revision to: its file is kept outside the repository, and this page says what made it, so that another revision's run can be
compared bitwise.

## What made it

| | |
| ---- | ---- |
| Revision | `8b6d2f9`, its test binary built in release with the pinned toolchain |
| Checkpoint | `TensorFold/GLM-5.3-Flash-MLX-4bit-MTP`, the MLX conversion in 4 bits that the records use, at revision `d2b17f52` (in its shards' metadata); the routing rank reads a migrated folder of the experts it holds, the serving rank the conversion's own folder and contiguous copies of its experts on two disks |
| Hosts | An Apple M4 Max (64 GB) routing, an Apple M4 Pro (48 GB) serving its experts with `rheon run --role helper` of the same revision, linked by one Thunderbolt RDMA port each, set up over the local network |
| Routing rank | The reference's tuning (`rheon-tuning`'s `presets/glm5-flash.toml`: its layer that guesses on), then `store.gib=36` (`GLM5_SET`); no host file |
| Serving rank | The reference's tuning, then the store's sources (its two disks' copies), then `store.gib=33` |
| Placement | As the ranks are built (`routing_over(link, \|ranks\| ranks)`), as `rheon run` places them: each rank the experts its disks hold |
| Ids | The first 33 ids of the mixed set's `01-math` (`bench/prompts/mixed/01-math.glm5.tok`): 16 read as one prompt, then 16 one a step, each given the id after it for the guess |
| File | `steps.{n}.logits`, `f32`, 17 steps: the prompt's 16 rows, then each decoded row and its guess's; 29,738,448 bytes |

## Result

Two runs, the serving rank started anew for each, gave the same file: md5 `d99fefd79cdd2d6e6fe1520e2e7586a6`.
