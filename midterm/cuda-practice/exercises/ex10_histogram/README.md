# ex10 — Histogram: atomics & privatization

**Prerequisites:** [docs/03 §7](../../docs/03_memory_hierarchy.md#7-atomics), [docs/04 §4](../../docs/04_performance.md#4-privatization-histogram)

| Part | Task |
|---|---|
| A | (given) `histogram_racy`: run it and see how many counts are lost |
| B | `histogram_global_atomic` |
| C | `histogram_shared`: per-block private histogram in shared memory, then merge |

The test runs block sizes 64, 256 and 1024 (so zeroing/merging 256 bins must work for any `blockDim.x`) on uniform and skewed data. Counts must be exact.

<details><summary>Hints</summary>

- Grid-stride loop over the input.
- Zero / merge with `for (b = threadIdx.x; b < NUM_BINS; b += blockDim.x)`.
- Barriers: after zeroing, and before merging.

</details>
