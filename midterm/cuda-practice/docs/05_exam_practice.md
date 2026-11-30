# 05 — Exam-Style Practice (CUDA code reasoning)

Paper-and-pencil questions in the style of the practice midterm. Try each one
before opening the answer. Every question maps to an exercise you can run to
verify the answer.

---

### Q1. True or false (justify in one sentence)

a. A `__global__` function can return an `int`.
b. Threads in different blocks can synchronize with `__syncthreads()`.
c. `cudaMemcpy` from device to host waits for previously launched kernels.
d. `cudaMallocManaged` memory can be read by the CPU right after the kernel launch returns.
e. A warp's size is chosen by the programmer at launch time.
f. Shared memory is visible to all threads of the grid.
g. Bank conflicts can occur in global memory.
h. With 1D blocks of 64 threads, `if (threadIdx.x < 32)` causes warp divergence.

<details><summary>Answers</summary>

a. **F**: kernels must return `void`; write results through pointers.
b. **F**: it only synchronizes the threads of one block.
c. **T**: on the default stream, cudaMemcpy starts after all preceding work finishes.
d. **F**: the launch is asynchronous; call `cudaDeviceSynchronize()` first.
e. **F**: it is fixed by hardware (32 on NVIDIA).
f. **F**: it is per block.
g. **F**: banks are a shared-memory concept. Global memory has coalescing issues instead.
h. **F**: threads 0–31 form warp 0 (all true) and 32–63 form warp 1 (all false). The condition is warp-uniform.

</details>

---

### Q2. Index expressions

A kernel is launched with `<<<64, 256>>>` and each thread should process the
four elements `i, i + blockDim.x, i + 2*blockDim.x, i + 3*blockDim.x`, with
each block covering `4 * blockDim.x` consecutive elements. Write `i`. How many
elements does the grid cover?

<details><summary>Answer</summary>

`int i = blockIdx.x * blockDim.x * 4 + threadIdx.x;`. The grid covers 64 × 256 × 4 = 65 536 elements. Each of the 4 accesses is coalesced. (ex03 is the 2-element version.)

</details>

---

### Q3. What does this print?

```cpp
__global__ void k(int *out) {
    out[blockIdx.x * blockDim.x + threadIdx.x] = blockIdx.x * 10 + threadIdx.x;
}
// launched as k<<<3, 4>>>(d_out); out is copied back and printed
```

<details><summary>Answer</summary>

`0 1 2 3 10 11 12 13 20 21 22 23`

</details>

---

### Q4. Find the bugs

```cpp
__global__ void scale(float *a, float s, int n) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    a[i] *= s;
}
int main() {
    int n = 1000;
    float *h = (float*)malloc(n * sizeof(float));
    float *d;
    cudaMalloc(&d, n);
    cudaMemcpy(d, h, n * sizeof(float), cudaMemcpyHostToDevice);
    scale<<<n / 256, 256>>>(h, 2.0f, n);
    cudaMemcpy(h, d, n * sizeof(float), cudaMemcpyDeviceToHost);
}
```

<details><summary>Answer</summary>

1. No `if (i < n)` bounds check.
2. `cudaMalloc(&d, n)` allocates n **bytes**; it should be `n * sizeof(float)`.
3. `n / 256 = 3` blocks cover only 768 elements; use `(n + 255) / 256`.
4. The kernel receives the **host** pointer `h`; it should be `d`.
5. (Style) no error checking, and nothing is freed.

(ex11 drills these.)

</details>

---

### Q5. Shared memory variable count

A kernel declares `__shared__ float tile[16][16];` and is launched with a
grid of `(64, 32)` blocks of `(16, 16)` threads. How many copies of `tile` are
created? How much shared memory does each block use?

<details><summary>Answer</summary>

One per block: 64 × 32 = **2048** copies. Each is 16 × 16 × 4 B = **1 KB**.

</details>

---

### Q6. Barrier placement

```cpp
__global__ void k(const float *in, float *out, int n) {
    __shared__ float s[256];
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    s[threadIdx.x] = in[i];
    __syncthreads();
    out[i] = s[255 - threadIdx.x];
}
```

What's wrong when n is not a multiple of 256? Fix it.

<details><summary>Answer</summary>

Threads with `i >= n` return before the barrier, so the barrier is not reached
by all threads of the last block (undefined behaviour, possibly a hang). Also,
the surviving threads may read `s[...]` slots that nobody wrote. Fix:

```cpp
s[threadIdx.x] = (i < n) ? in[i] : 0.0f;
__syncthreads();
if (i < n) out[i] = s[255 - threadIdx.x];
```

(Whether a reversed index makes sense for the partial block is a separate
question. The point is: never skip a barrier.)

</details>

---

### Q7. Coalescing

`float A[1024][1024]` (row-major), one thread per element, 2D blocks of
`(32, 8)`. Kernel 1 reads `A[row][col]` with `col = blockIdx.x*32 + threadIdx.x`.
Kernel 2 reads `A[col][row]`. Which is coalesced? How many 32-byte sectors does
one warp touch in each case?

<details><summary>Answer</summary>

Kernel 1: a warp = 32 consecutive `threadIdx.x` = 32 consecutive floats = 128 B → **4 sectors** (coalesced).
Kernel 2: consecutive threads are 1024 floats apart → **32 sectors**, 12.5% efficiency. (ex08's naive transpose writes this way.)

</details>

---

### Q8. Bank conflicts

`__shared__ float s[32][32];` A warp (threadIdx.x = 0..31, fixed threadIdx.y)
executes each of the following. Give the conflict degree:
(a) `s[threadIdx.y][threadIdx.x]`  (b) `s[threadIdx.x][threadIdx.y]`
(c) `s[threadIdx.y][0]`  (d) same as (b) but declared `s[32][33]`.

<details><summary>Answer</summary>

(a) 1 (conflict-free); (b) 32-way; (c) broadcast: all threads read the same
word → no conflict; (d) 1. (ex08 Part D.)

</details>

---

### Q9. Divergence counting

A block of 256 threads runs `if (threadIdx.x % 64 < 32) A(); else B();`. How
many warps diverge? What if the condition is `threadIdx.x % 16 < 8`?

<details><summary>Answer</summary>

`% 64 < 32`: lanes 0–31 of every warp agree (warp 0 true, warp 1 false, ...)
→ **0** divergent warps. `% 16 < 8`: every warp has both cases → all **8** warps diverge.

</details>

---

### Q10. Tiled matmul numbers

`C = A·B` with N = 2048, tile T = 32.
(a) Threads per block? (b) Shared memory per block? (c) Phases per block?
(d) How many times is each A element loaded from global memory, tiled vs naive?
(e) Max resident blocks per SM on CC 8.9 if only threads limit it?

<details><summary>Answer</summary>

(a) 1024; (b) 2 × 32 × 32 × 4 = 8 KB; (c) 2048 / 32 = 64; (d) 64 vs 2048;
(e) 1536 / 1024 = 1 block (66.7% occupancy). This is why T = 16 (256 threads) is often preferred.

</details>

---

### Q11. Atomics

```cpp
__global__ void count(const int *x, int n, int *c) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && x[i] == 7) (*c)++;
}
```

Why is the result usually too small? Give two fixes, a simple one and a fast one.

<details><summary>Answer</summary>

`(*c)++` is load, add, store. Concurrent threads read the same old value and
overwrite each other's increments. Simple fix: `atomicAdd(c, 1)`. Fast fix:
count per block in shared memory (or with a warp vote: `__popc(__ballot_sync(...))`),
then one `atomicAdd` per block/warp. (ex10, ex11 bug 4.)

</details>

---

### Q12. Practice midterm Q5 (BlockTranspose)

For which `BLOCK_SIZE` values in 1..20 does the unsynchronized BlockTranspose
kernel run correctly, and what's the fix?

<details><summary>Answer</summary>

Classical answer: only when the whole block fits in one warp that executes in
lockstep, i.e. `BLOCK_SIZE² ≤ 32` → **1 ≤ BLOCK_SIZE ≤ 5**. Fix: add
`__syncthreads()` between the write to `blockA[ty][tx]` and the read of
`blockA[tx][ty]`. On Volta and newer, intra-warp lockstep is not
guaranteed, so the barrier (or `__syncwarp()`) is needed even then. (ex08 Part C.)

</details>
