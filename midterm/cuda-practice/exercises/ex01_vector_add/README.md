# ex01 — Vector add: the full host ↔ device workflow

**Prerequisites:** [docs/01 §2, §5, §6](../../docs/01_cuda_programming_model.md#5-device-memory-management)

Write the kernel **and** the host function: `cudaMalloc` → `cudaMemcpy` H→D → launch → `cudaMemcpy` D→H → `cudaFree`.

The test checks sizes `1, 255, 256, 1000, 2^20, 1000003` (not multiples of 256) and that no device memory leaks after repeated calls.

```bash
./check.sh 01
./check.sh -m 01     # memcheck: catches out-of-bounds writes from a missing if (i < n)
```

<details><summary>Hints</summary>

- Sizes passed to `cudaMalloc`/`cudaMemcpy` are in **bytes**.
- Blocks: `(n + 255) / 256`.
- `cudaMemcpy(dst, src, bytes, kind)`: destination comes **first**.

</details>
