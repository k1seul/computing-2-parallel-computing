# ex09 — Parallel reduction

**Prerequisites:** [docs/02 §3](../../docs/02_gpu_execution_model.md#3-control-divergence), [docs/04 §3](../../docs/04_performance.md#3-parallel-reduction)

| Part | Task |
|---|---|
| A | `reduce_interleaved`: `t % (2*stride) == 0` (divergent) |
| B | `reduce_sequential`: `t < stride` (non-divergent) |
| C | `reduce_atomic`: block reduce + one `atomicAdd` per block |
| D | `reduce_warp_shuffle` (bonus): `__shfl_down_sync`, then warp totals through shared memory |

The timing output shows the cost of divergence (A vs B). On the test GPU: A ≈ 1.6 ms, B ≈ 1.1 ms, D ≈ 0.6 ms for 64M floats.

<details><summary>Hints</summary>

- Load `s[t] = (i < n) ? in[i] : 0` so the tree always has `blockDim.x` valid entries.
- `__syncthreads()` after the load and after **every** step, outside the `if`.
- Shuffle: `for (off = 16; off > 0; off /= 2) v += __shfl_down_sync(0xffffffff, v, off);`

</details>
