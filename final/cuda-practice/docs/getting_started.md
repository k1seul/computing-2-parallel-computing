# Getting started (read this if CUDA still feels shaky)

You do not need to remember every CUDA API to do these exercises. Each stub already contains the declarations,
the loops and the host boilerplate. You write the few lines that carry the idea of the lecture slide. This page
shows how to work through one exercise and what to do when you are stuck.

## 1. The workflow for one exercise

1. Open `exercises/exNN_*/README.md` and read **What you will learn** and **The picture**. The picture
   usually uses the lecture's own example, so it should look familiar.
2. Open `exercises/exNN_*/exercise.cu`. Read the comment box above each Part. Work through the
   `// STEP 1`, `// STEP 2`, ... comments and replace each `// TODO` with code.
3. Run the checker:
   ```bash
   cd final/cuda-practice
   ./check.sh NN
   ```
   Each part prints `[PASS]` or `[FAIL]` separately, so you can do the parts one at a time.
4. Stuck for more than ~10 minutes? Open **Hint 1** in the README. Try again. Then Hint 2, then Hint 3.
   Hint 3 is nearly the full answer. Use it, and make sure you can explain every line.
5. When everything passes, answer the **Check yourself** questions at the bottom of the README on paper.
   They are written like exam questions. Compare with the hidden answers.
6. Optional: compare with the reference solution:
   ```bash
   diff exercises/exNN_*/exercise.cu solutions/exNN_*/exercise.cu
   ```

To start an exercise over: `git checkout -- exercises/exNN_*/exercise.cu`.

## 2. Reading a failure message

| Message | What it means | Where to look |
|---|---|---|
| `mismatch at [i]: expected X, got Y` | wrong value at index `i` | the index math for element `i`; check the first mismatch only |
| every value is `0` or unchanged | the kernel did nothing | a missing launch, a `return` too early, an empty helper (e.g. a mask that was never uploaded) |
| `out-of-bounds write: P[...] was modified` | a thread wrote past the end | the `if (i < n)` style guard before the store |
| `got nan` | uninitialized value or out-of-bounds read | uninitialized accumulators (`float sum;`), or reading past an array |
| wrong only for large `n` or from block 1 on | per-block offset wrong | `blockIdx.x * <tile size>` vs `blockIdx.x * blockDim.x` |
| `timed out after 60s` | deadlock or infinite loop | a `__syncthreads()` that some threads skip, or a loop variable that never changes |
| `CUDA error ... invalid configuration argument` | bad launch | 0 blocks/threads, more than 1024 threads per block, too much shared memory |
| `CUDA error ... an illegal memory access` | out-of-bounds pointer access | run `./check.sh -m NN` to get the exact line |

Two sanitizer modes are built into the checker:

```bash
./check.sh -m NN    # memcheck: reports the exact source line of an out-of-bounds access
./check.sh -r NN    # racecheck: reports shared-memory races (usually a missing __syncthreads / __syncwarp)
```

## 3. The CUDA you need to read the stubs

```cpp
__global__ void k(const float* in, float* out, int n) {   // runs on the GPU, one call per thread
    int i = blockIdx.x * blockDim.x + threadIdx.x;         // global thread index
    if (i < n) out[i] = 2.0f * in[i];                      // guard: the grid is rounded up
}
k<<<(n + 255) / 256, 256>>>(d_in, d_out, n);               // <<<blocks, threads per block>>>
```

| You see | It means |
|---|---|
| `__shared__ float s[256];` | one array per **block**, visible to all its threads, fast |
| `__syncthreads();` | barrier: every thread of the block waits here. All threads must reach it. |
| `__constant__ float M[15];` | read-only global array, broadcast when a warp reads the same element |
| `atomicAdd(&x, v)` | `x += v` that cannot be interrupted by other threads |
| `__shfl_down_sync(0xffffffff, v, d)` | read `v` from the lane `d` positions higher in the same warp |
| `cudaMemcpyAsync(..., stream)` | copy that returns immediately and runs in `stream` |
| `dim3 block(16, 16); dim3 grid(...)` | 2D blocks/grids: `threadIdx.y`, `blockIdx.y` exist too |

The midterm notes cover all of these in more depth:

- [C and memory refresher](../../../midterm/cuda-practice/docs/00_c_and_memory_refresher.md): pointers, row-major arrays, ceil-div
- [CUDA programming model](../../../midterm/cuda-practice/docs/01_cuda_programming_model.md): kernels, indexing, memory API, errors
- [GPU execution model](../../../midterm/cuda-practice/docs/02_gpu_execution_model.md): warps, SIMT, divergence, occupancy
- [Memory hierarchy](../../../midterm/cuda-practice/docs/03_memory_hierarchy.md): coalescing, shared memory, barriers, banks, atomics
- [Performance](../../../midterm/cuda-practice/docs/04_performance.md): roofline, tiling, reduction, privatization

## 4. If you have little time

Do the ★☆☆ exercises first. Each takes about 20–40 minutes and covers one lecture's core idea. Then do the ★★☆
exercises of the topics you find hardest. The ★★★ exercises are for extra depth. Their "Check yourself"
questions are still worth reading even if you skip the code.
