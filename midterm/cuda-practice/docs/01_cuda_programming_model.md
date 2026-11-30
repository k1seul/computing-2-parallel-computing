# 01 — The CUDA Programming Model

Covers the "CUDA C/C++ Basics" lecture: kernels, launches, the
grid/block/thread hierarchy, indexing, memory management, synchronization,
error handling and Unified Memory.

---

## 1. Heterogeneous computing

A CUDA program runs on two processors:

- **Host**: the CPU and its memory. Runs `main()`, allocates memory, launches work.
- **Device**: the GPU and its memory. Runs **kernels**, functions executed by
  thousands of threads in parallel.

The typical flow (the "simple processing flow" slide):

1. Copy input data from CPU memory to GPU memory.
2. Launch the kernel; the GPU executes it, caching data on chip.
3. Copy results from GPU memory back to CPU memory.

## 2. Function qualifiers and the launch syntax

| Qualifier | Runs on | Called from | Notes |
|---|---|---|---|
| `__global__` | device | host (or device with dynamic parallelism) | a **kernel**; must return `void` |
| `__device__` | device | device | helper functions for kernels |
| `__host__` | host | host | the default; can be combined: `__host__ __device__` |

```cpp
__global__ void mykernel(int *data) { /* ... */ }

mykernel<<<numBlocks, threadsPerBlock>>>(d_data);
```

- `<<<grid, block>>>` is the **execution configuration**. Each argument is an
  `int` (1D) or a `dim3` (up to 3D).
- An optional third argument is the dynamic shared memory size in bytes, and
  a fourth is the stream: `<<<grid, block, smemBytes, stream>>>`.
- Arguments are copied **by value** to the device. Pass device pointers, not
  host pointers.
- `nvcc` splits the source: device code goes to NVIDIA's compiler, host code
  to `gcc`/`cl.exe`.

## 3. The thread hierarchy

```
Grid (one per kernel launch)
├── Block (0,0)   Block (1,0)   Block (2,0)   ...
│     │
│     └── Thread (0,0) Thread (1,0) ... Thread (blockDim.x-1, ...)
```

- A **grid** is made of **blocks**, and a block is made of **threads**.
- Threads in the **same block** can cooperate: they share fast `__shared__`
  memory and can synchronize with `__syncthreads()`.
- Threads in **different blocks** cannot synchronize within a kernel (except
  through atomics, or by ending the kernel). Blocks may run in any order, on
  any SM, concurrently or one after another. Your kernel must be correct for
  **every** order.
- Limits (current GPUs): ≤ 1024 threads per block; `blockDim.z` ≤ 64;
  `gridDim.x` ≤ 2^31−1, `gridDim.y/z` ≤ 65535.

Built-in variables, available inside kernels (all `dim3`/`uint3` with `.x .y .z`):

| Variable | Meaning |
|---|---|
| `threadIdx` | index of this thread **within its block** |
| `blockIdx` | index of this block **within the grid** |
| `blockDim` | number of threads per block (each dimension) |
| `gridDim` | number of blocks in the grid (each dimension) |
| `warpSize` | 32 on all NVIDIA GPUs so far |

## 4. Indexing

### 1D

```cpp
int i = blockIdx.x * blockDim.x + threadIdx.x;   // global thread index
```

Think of it like a building: `blockIdx.x` is the floor and `blockDim.x` is
rooms per floor, so `threadIdx.x` is the room number on that floor.

Example: `blockDim.x = 8`, thread 5 of block 2 → `i = 2*8 + 5 = 21`.

Total threads in the grid: `blockDim.x * gridDim.x`.

**Bounds check.** You almost always launch `ceil(n / B)` blocks, so the last
block may have extra threads:

```cpp
if (i < n) c[i] = a[i] + b[i];
```

### 2D

```cpp
dim3 block(16, 16);                                    // 256 threads
dim3 grid((cols + 15) / 16, (rows + 15) / 16);         // x covers columns!
kernel<<<grid, block>>>(...);

int col = blockIdx.x * blockDim.x + threadIdx.x;
int row = blockIdx.y * blockDim.y + threadIdx.y;
if (row < rows && col < cols) out[row * cols + col] = ...;
```

Rule of thumb: **x ↔ column ↔ contiguous memory**. Threads in a warp are
numbered x-first (see [02](02_gpu_execution_model.md)), so this mapping gives
coalesced accesses.

### Several elements per thread

If each thread handles 2 elements and a block covers `2*blockDim.x`
consecutive elements:

- **Section layout** (coalesced): `i = blockIdx.x * blockDim.x * 2 + threadIdx.x`,
  then the thread processes `i` and `i + blockDim.x`.
- **Adjacent layout**: `i = (blockIdx.x * blockDim.x + threadIdx.x) * 2`, then
  `i` and `i + 1`. Each access then has stride 2 across the warp, which is
  less efficient.

This is the practice midterm Q4/Q6, and the subject of ex03.

## 5. Device memory management

```cpp
float *d_a;
size_t bytes = n * sizeof(float);
cudaMalloc(&d_a, bytes);                                // allocate global memory
cudaMemset(d_a, 0, bytes);                              // byte-wise fill
cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice);    // dst, src, bytes, kind
cudaMemcpy(h_a, d_a, bytes, cudaMemcpyDeviceToHost);
cudaFree(d_a);
```

- Direction enums: `cudaMemcpyHostToDevice`, `cudaMemcpyDeviceToHost`,
  `cudaMemcpyDeviceToDevice` (and `cudaMemcpyDefault` with unified addressing).
- `cudaMemset` sets **bytes**: `cudaMemset(p, 1, bytes)` on an `int` array
  gives `0x01010101 = 16843009`, not 1. Only 0 (and 0xFF → −1 for ints, NaN
  for floats) are "safe" fill values.
- Allocations persist until `cudaFree` or program exit. Forgetting to free in
  a loop leaks GPU memory (ex01 checks for this).

## 6. Asynchrony, synchronization and error checking

**Kernel launches are asynchronous.** Control returns to the CPU immediately,
while the GPU may still be running.

| Call | Behaviour |
|---|---|
| `kernel<<<...>>>()` | returns immediately |
| `cudaMemcpy` | blocks the CPU until the copy is done; starts only after all preceding work on the (default) stream finishes |
| `cudaMemcpyAsync` | does not block the CPU (needs pinned host memory for true overlap) |
| `cudaDeviceSynchronize()` | blocks the CPU until **all** preceding GPU work is complete |

Consequences:

- After `kernel<<<>>>(); cudaMemcpy(D→H);` you don't need an explicit
  synchronize, because the memcpy waits for the kernel.
- With Unified Memory there is no memcpy, so you **must** call
  `cudaDeviceSynchronize()` before the CPU reads the results (ex02).
- To time a kernel, use CUDA events (`cudaEventRecord` /
  `cudaEventElapsedTime`) or synchronize before stopping a CPU timer.
  Otherwise you only measure the launch overhead.

### Errors

Every runtime API call returns a `cudaError_t`. An error may come from the
call itself **or from an earlier asynchronous operation** (e.g. a kernel that
crashed). Kernel launches return nothing, so query them:

```cpp
#define CUDA_CHECK(call) do { cudaError_t e = (call); if (e != cudaSuccess) { \
    printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1);} } while (0)

kernel<<<grid, block>>>(...);
CUDA_CHECK(cudaGetLastError());        // launch errors: bad config, too many threads...
CUDA_CHECK(cudaDeviceSynchronize());   // execution errors: illegal address, ...
```

Common error strings and what they usually mean:

| Error | Typical cause |
|---|---|
| `invalid configuration argument` | 0 blocks, > 1024 threads/block, too much shared memory |
| `an illegal memory access was encountered` | out-of-bounds index, or a host pointer used in a kernel |
| `invalid argument` | wrong memcpy direction, or a host pointer passed where a device pointer is expected |
| `out of memory` | allocation too big, or a leak in a loop |

After an illegal-address error the context is broken. Every later call fails
with the same error, so the *first* report is the one that matters.

### Device management

```cpp
int count; cudaGetDeviceCount(&count);
cudaSetDevice(0);
cudaDeviceProp prop; cudaGetDeviceProperties(&prop, 0);
// prop.name, prop.multiProcessorCount, prop.maxThreadsPerBlock,
// prop.sharedMemPerBlock, prop.warpSize, prop.major/minor (compute capability)
```

## 7. Grid-stride loops and Unified Memory

### Grid-stride loop

```cpp
__global__ void saxpy(int n, float a, const float *x, float *y) {
    int stride = blockDim.x * gridDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
        y[i] = a * x[i] + y[i];
}
```

- Correct for **any** grid size, even one smaller than `n`.
- Lets you size the grid to the hardware (e.g. a few blocks per SM) instead
  of the data, and amortises per-thread setup.
- The accesses stay coalesced: in each iteration, neighbouring threads touch
  neighbouring elements.

### Unified Memory

```cpp
float *x;
cudaMallocManaged(&x, n * sizeof(float));   // one pointer, valid on CPU and GPU
for (int i = 0; i < n; ++i) x[i] = 1.0f;    // CPU writes directly
kernel<<<blocks, threads>>>(n, x);
cudaDeviceSynchronize();                    // REQUIRED before the CPU reads x
printf("%f\n", x[0]);
cudaFree(x);
```

- Pages migrate on demand between CPU and GPU (page faults). This is
  convenient, but the first GPU touch can be slow. `cudaMemPrefetchAsync(x,
  bytes, device)` moves the data ahead of time.
- Unified Memory is still allocated with `cudaMallocManaged` and freed with
  `cudaFree`. `malloc`'d memory is **not** automatically accessible to the
  GPU (except on special systems with HMM/ATS).

## 8. Compiling

```bash
nvcc -O2 -arch=native my.cu -o my     # native = the GPU in this machine
nvcc -arch=sm_75 ...                  # explicit compute capability (Turing)
nvcc -lineinfo ...                    # line numbers in sanitizer/profiler output
```

## 9. Self-check

1. A kernel is launched as `k<<<10, 128>>>()`. How many threads run? What is
   the global index of thread 3 of block 4?
2. Why does `k<<<n/256, 256>>>(...)` give wrong results for `n = 1000`?
3. You launch a kernel, then immediately read a managed array on the CPU.
   What can go wrong?
4. `dim3 block(32, 8); dim3 grid(4, 2);` How many threads per block and in
   total? What is the largest `x` (column) index and `y` (row) index?
5. Can thread 0 of block 0 wait, with `__syncthreads()`, for thread 0 of block 1?

<details><summary>Answers</summary>

1. 1280 threads; `4 * 128 + 3 = 515`.
2. `1000 / 256 = 3` blocks = 768 threads, so elements 768..999 are never processed. Use `(n + 255) / 256`.
3. The GPU may not have finished (launch is async), so you read stale data. Call `cudaDeviceSynchronize()` first.
4. 256 per block, 2048 total; x ∈ [0, 127], y ∈ [0, 15].
5. No. `__syncthreads()` is a barrier among the threads of **one** block only.

</details>
