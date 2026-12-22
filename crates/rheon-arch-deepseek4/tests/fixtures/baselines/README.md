# Baselines

The made-up model's bytes (`model.json`, 10 layers, 15 states) that `tests/baselines.rs` holds every way of loading it to, in each
profile (`replay_*`, `native_*`): after each step, its logits (`steps.{n}.logits`) and what each state keeps, named by the part that
writes it and the state's place among that part's uses (`steps.{n}.part.{p}.use.{u}.{rows.i | raw.i | pooled.i | recurrent.0}`).
The steps are a prompt of 9 rows, three decodes, a check of three rows of which two are kept, then two decodes. Its n-gram tables
gathered by the host from memory and read from disk give the same file.

They were recorded, with `RHEON_RECORD=1`, with the hand loader of revision `ec93601`, with the pinned toolchain, on the CPU
(`*_cpu`, which hold anywhere) and on an Apple silicon host's GPU (`*_metal`, which hold only on the kind named in `gpu.txt`). When the
made-up tokenizer's special tokens moved to their own ids, which changes the model's n-grams, and one token of the prompt changed, as
the earlier prompt then had ties, the same loader (at `72a19f1`), which still gave the earlier bytes on the earlier fixtures, recorded
them again. They are apart from `../recorded`, whose GPU kind they would otherwise write over.
