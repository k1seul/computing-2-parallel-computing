# ex08 — Transpose: coalescing, shared memory, bank conflicts, midterm Q5

**Prerequisites:** [docs/03 §3, §5, §6](../../docs/03_memory_hierarchy.md#6-bank-conflicts)

| Part | Task |
|---|---|
| A | `transpose_naive`: coalesced reads, strided writes |
| B | `transpose_shared`: tile in shared memory, coalesced reads **and** writes, padded `[TILE][TILE+1]` |
| C | Fix `block_transpose` (practice midterm Q5); run 50× to catch the race |
| D | `column_read_conflict_degree(W)`: bank-conflict arithmetic |

The timing output compares naive, unpadded-shared (harness version) and your padded version. Expect roughly naive < unpadded < padded.

<details><summary>Hints</summary>

- B: after the barrier, swap the **block** coordinates: `out_col = blockIdx.y*TILE + threadIdx.x`, `out_row = blockIdx.x*TILE + threadIdx.y`, and read `tile[threadIdx.x][threadIdx.y]`.
- C: one line.
- D: thread t hits bank `(t*W) % 32`; count the busiest bank.

</details>
