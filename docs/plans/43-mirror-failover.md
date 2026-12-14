# Retrying an expert read on a mirror

**Recorded, not scheduled:** a protection for after a first release.

[Disk scheduling](06-loading-experts.md#choosing-a-disk) chooses where a piece starts.
At `8b0462a`, both `Disks::read_into` and `read_run_into` return a source error to the store. A later request
can load again. This plan asks when the same load can finish from another source.

## One load, one outcome

1. Keep short reads that make progress and retries of `Interrupted` in the file reader. Exercise its existing
   aligned-to-buffered fallback separately. Classify the remaining errors before retrying. Start with a
   recoverable device I/O error. Never retry an unexpected end, bad range, layout or identity mismatch.
2. Follow [the store's failure rule](../design/experts.md#expert-slots-and-leases). Retain the fill and its pending completion.
   Drain every piece of the first attempt and release its busy reservations before retrying. Make the decision
   at the load boundary, before `Whole::finish` publishes the result, and likewise for synchronous loads.
   A worker holding a piece must never wait for the other pieces to finish. Today's workers retain only
   the first error. Also track the sources that failed, any terminal error and any abandoned piece.
3. If all errors are recoverable, try once per load on one source that did not fail. Require a
   [verified](42-checkpoint-identity.md) alternate with the same inventory and compatible destination layout.
   With none, propagate the failure. Preserve demand promotion and the leases of remaining waiters when a
   caller cancels. An abandoned load never retries.
4. Reread the entire record from the chosen source, recomputing its file ranges and bypassing normal
   per-piece source selection. Overwrite every tensor byte. For a canonical record hash, zero the gaps as
   in [a copy's](../design/experts.md#contiguous-copies). A reused slot's padding can contain arbitrary bytes.
5. Finish the fill once, after all writers have stopped and the result has been checked. On failure every
   waiter sees the original source, range and cause, plus the retry's failure if attempted. Count both
   attempts, their bytes and time by source, including recoveries.

## Proof

Inject interruption, short progress, early end and a device error before and after a partial write. Use distinct
poison bytes to catch a stale prefix. Cross part and whole-record reads with contiguous and scattered mirrors,
an absent or unverified alternate, two failing disks, several readers, cancellation, and a guess promoted to demand.
Hold one writer past another's failure and assert that the retry starts only after it retires. Include concurrent
errors from different sources and a mix of recoverable and terminal errors. Check lease results, busy counts,
the next request's bytes and qualified logits against a clean read. Measure normal overhead and demand tail
latency under faults before choosing a default.
