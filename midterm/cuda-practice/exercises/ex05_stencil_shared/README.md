# ex05 — 1D stencil with shared memory

**Prerequisites:** [docs/03 §4–5](../../docs/03_memory_hierarchy.md#4-shared-memory)

This is the "cooperating threads" stencil from the CUDA basics lecture, made robust: arbitrary `n`, with zero padding outside the array.

| Part | Task |
|---|---|
| A | `stencil_global`: read the `2R+1` neighbours straight from global memory |
| B | `stencil_shared`: stage `BLOCK_SIZE + 2R` elements (with halo) in shared memory |

```bash
./check.sh 05
./check.sh -r 05    # racecheck: remove __syncthreads() and watch it complain
```

<details><summary>Hints</summary>

- `lindex = threadIdx.x + RADIUS`. Threads with `threadIdx.x < RADIUS` load `in[g - RADIUS]` into `temp[lindex - RADIUS]` and `in[g + BLOCK_SIZE]` into `temp[lindex + BLOCK_SIZE]`.
- Out-of-range global indices load 0.
- Don't `return` before `__syncthreads()`. Guard only the final store.

</details>
