# A cut of DeepSeek-V4.1's checkpoint

**What was measured.** How far rheon is from the authors' code on real weights: on the CPU, then on Metal a stage at a time,
then on Metal run through. No host here runs the authors' code on the whole checkpoint, so both sides run a smaller one cut from
it.

It came with [#94](https://github.com/cylewitruk/rheon/pull/94) (`7cfc294`), on two Apple silicon hosts, whose chips weren't
noted: the reference on the 64 GB host's CPU, rheon on the 48 GB host's CPU and then its GPU. Its long prompt was to be piloted
for memory and time first; neither was recorded. The ignored tests of `crates/rheon/tests/deepseek4_cut.rs` run the comparisons,
and say how. Since then the builder reads a folder in another way, and these checks haven't been run again
([#130](https://github.com/cylewitruk/rheon/issues/130)).

**The cut** (`rheon-arch-deepseek4/tests/fixtures/cut.py`), from `DeepSeek-V4.1-Flash-1017` at
`08c8657f02291e11b6f6b63e0e16014f8e748518`:

- Layers 0 to 25, whole and at their own numbers: the window alone; both n-gram layers; sources of entries, keys and picks of
  both compressions with their readers; the candidates' source, its readers, and layers that pick inside the candidates.
- 16 experts a layer, the first by id, the router's rows and biases sliced to them, the shared expert whole.
- The embedding, the last norm and the head whole; the settings' other values as they are; vision and DSpark off. The n-gram
  tables are read whole from the checkpoint's own two shards.

**The prompts,** through the authors' `encoding.py` with the generation prefix (`encode.py`), kept beside their texts in
`bench/prompts` as `.deepseek.tok`: the reference set's short one, 15 ids, and the first 1,200 of its long one's 2,192. Bounds
were frozen on a third, 705 ids (`mixed/20-tests`), which isn't checked by them. The index's cutoffs begin past row 512 at
compression 1 and about row 1,025 at compression 2, so some 175 rows of the long prompt are past every cutoff of the cut. At
that length no candidate block is left out (that needs 16,385 visible entries), so a second cut has 128 candidate blocks on both
sides.

**The reference** runs `model.py` with the six kernels' replacements, so all of this is provisional until those are checked on a
CUDA device. One prefill, on the CPU, in one of two labelled ways:

| Run | Its arithmetic |
| ---- | ---- |
| **rheon's CPU's order of `f32` sums,** the one checked | Every sum the authors' code leaves to torch is added in order from `+0` in `f32`, and its exponentials, logarithms and rotations are taken as rheon's CPU takes them (`cut_reference.py` lists the places). The index's scores, the head's logits and the weighted sums over the four streams keep torch's order. The window's picks are as wide as the window, as the authors' decoding has them, where their prefill of a shorter prompt narrows them |
| **torch's CPU order and functions,** reported beside | The authors' code as it is |

Why the first: torch's CPU products sum in an order that changes with the matrix's shape and row count, and its vectorized
`exp`, `log1p`, `silu`, `sin`, `cos` and complex product differ from the system's in the last place on up to a quarter of
inputs. Each now and then moves a value across a `bf16` or FP8 step, and that grows through the layers. On made-up cuts it was
enough to order the hyper-connections and norms: the reference was then rheon's CPU bytes on every row of three prompts but
those that two ties decide. On the real cut it wasn't: the calibration prompt's logits were 0.13 of the row's largest apart,
departing first in layer 0's attention. With every place in order, its first 128 ids are rheon's CPU bytes in every layer and
row.

## The CPU against the authors' code

Each prompt read in the engine's chunks, teacher-forced, following the authors' selections, rheon's own kept beside them. A row
passes within `E` of its largest logit: twice what the calibration prompt measured, and at least 10^-6.

| | The cut, both prompts | With 128 candidate blocks, the long prompt |
| ---- | ---- | ---- |
| Every row's logits | Without error | Without error |
| Left out by the candidates | None | 2,024 blocks, and 220,824 entries inside the candidates |
| Rows where rheon's own candidate blocks differ | 0 | 18 |
| Rows where its own picks differ | 1,312 | 1,308 |
| Rows where its own experts differ | 2 | 2 |

Each of those rows is an exact tie of the authors' scores. Given rheon's picks, the authors' attention makes rheon's output at
all 1,312.

## Metal against rheon's CPU, stage by stage

Each stage (each sublayer, write-back, index, route and the head) is fed the CPU's inputs. Every output, cache and choice
compared is within its frozen bound on both prompts. The furthest:

| | Furthest | Bound |
| ---- | ---- | ---- |
| Attention, of a row's largest | 0.042; 0.28% of its values past 1/128 | 0.120 |
| The `f32` mixes | 2.1 · 10^-5 | 2 · 10^-4 |
| Logits | 3.3 · 10^-6 | 0.0625 |
| An index's pick, of the row's scale past its cutoff | 4.3 · 10^-3 | 8.5 · 10^-3, allowed on each score |

- **Picks:** Metal picks otherwise than the authors on 1,348 rows of the long prompt: 1,188 as rheon's CPU itself does, their
  attention compared with the CPU's own, and 160 as neither, their attention only checked to be finite.
- **Keys:** 182 of the rows exchange an entry whose key Metal rounded otherwise (58 of 875,520 key values differ). Such entries
  are set apart; with none set apart the worst row needs 9.0 · 10^-3 (scores 1.8 · 10^-2 of the scale apart).
- **The bounds describe more than they test.** Their form was changed twice after earlier ones failed on these prompts: a step
  of `bf16` a value, then picks judged without setting such entries apart, 19 rows past an allowance of 4.6 · 10^-3 (which
  today's rule also keeps). The first held on the made-up cuts and not on the real one: a stage rounds what the device's `exp`
  moved again to FP8, whose steps are up to an eighth, and multiplies it, and an entry kept a step apart is read by every later
  row.

## Run through, reported

Not a pass: agreement within each stage's bound doesn't keep a chained run near. On a made-up cut a stream value on a `bf16`
midpoint took Metal's `sigmoid` (1.6 · 10^-7 from the CPU's, within its bound) to the other side, and a near tie in the next
index turned that step into another pick, the one the CPU makes from Metal's input.

| A row's logits, the median distance of its largest | The long prompt | The short one |
| ---- | ---- | ---- |
| Metal's whole run from the authors' code in rheon's order | 0.10 | 0.15 |
| The authors' code as it is, in torch's order and by its functions, from the same run | 0.10 | 0.17 |

The best token is the same in 82% of the long prompt's rows. The source doesn't say more of that share or of "the same run": the
test for it (`the_cpu_against_the_reference_in_torchs_order_is_reported`) compares rheon's CPU, whose logits are those of the
reference in rheon's order. The tests also write each row past `E`, where it first departs, and the selections that differ at
every cutoff; those counts weren't recorded.
