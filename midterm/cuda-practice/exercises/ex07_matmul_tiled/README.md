# ex07 — Tiled matrix multiplication

**Prerequisites:** [docs/03 §4–5](../../docs/03_memory_hierarchy.md#5-__syncthreads-rules), [docs/04 §2](../../docs/04_performance.md#2-tiling-matrix-multiplication)

Shared-memory tiling with `TILE = 16`. It must work for arbitrary `M, N, K` (zero-pad partial tiles). The test compares speed against a naive kernel.

Concept checks (midterm Q7b, Q8): `loads_per_element_tiled(N, T)`, `shared_var_copies(blocks, threads)`, `shared_bytes_per_block()`.

Note: on modern GPUs with large L2 caches, the speedup over naive is modest (≈1.3× on an RTX 4070). See the box in docs/04 §2 for why.

```bash
./check.sh 07
./check.sh -r 07    # racecheck: try removing the second __syncthreads()
```

<details><summary>Hints</summary>

- Phase `t`: `As[ty][tx] = A[row][t*TILE+tx]`, `Bs[ty][tx] = B[t*TILE+ty][col]`; use 0 when out of range.
- Out-of-range threads must still load (zeros) and reach both barriers. Guard only the final store.

</details>
