# ex02 — Grid-stride loops & Unified Memory

**Prerequisites:** [docs/01 §6–7](../../docs/01_cuda_programming_model.md#6-asynchrony-synchronization-and-error-checking)

| Part | Task | What the test checks |
|---|---|---|
| A | `saxpy_grid_stride`: correct for any grid size | launches as small as `<<<1, 32>>>` on 4M elements |
| B | `saxpy_unified`: `cudaMallocManaged`, CPU init, launch, **sync**, read back | n = 1, 1000, 16M |

Experiment: remove the `cudaDeviceSynchronize()` in Part B and run the test again. Why does it fail (or pass only sometimes)?

<details><summary>Hints</summary>

- `for (int i = blockIdx.x*blockDim.x + threadIdx.x; i < n; i += blockDim.x*gridDim.x)`
- Managed memory: plain `memcpy` or a loop works on the CPU side. Free it with `cudaFree`.

</details>
