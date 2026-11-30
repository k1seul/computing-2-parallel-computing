# ex00 — Thread indexing

**Prerequisites:** [docs/00](../../docs/00_c_and_memory_refresher.md) (integer division), [docs/01 §3–4](../../docs/01_cuda_programming_model.md#3-the-thread-hierarchy)

| Part | Task | What the test checks |
|---|---|---|
| A | `record_ids`: each thread writes its `blockIdx.x`, `threadIdx.x` and global index | 4 launch configs (block sizes 32–1024) |
| B | `num_blocks(n, block_size)`: ceiling division | 7 cases including exact multiples and `n = 1` |
| C | `record_2d`: 2D grid of 2D blocks, `out[y*width+x] = y*1000+x` | non-square `grid(5,3) block(16,8)`, so swapped x/y is caught |

```bash
./check.sh 00
```

<details><summary>Hints</summary>

- A: `blockIdx.x * blockDim.x + threadIdx.x`. Never hard-code `256`.
- B: `(n + b - 1) / b`.
- C: x uses `.x` components, y uses `.y` components, same formula as 1D.

</details>
