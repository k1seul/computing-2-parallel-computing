// ex02 — Warp-level primitives: shuffle, reduce, atomics, __syncwarp  ★☆☆
//
// Lecture : "Thread Execution Efficiency 2"
//           slides "Synchronizing Threads" (warp-level), "Warp-Level Synchronization",
//           "Shuffle Collectives", "Example: Global Min/Max (Naive)",
//           "Put Together: Warp-Level and Atomic"
//           + "Parallel Patterns (Scan)", slide "Warp-Shuffling Scan"
// Hints   : exercises/ex02_warp_primitives/README.md  (3 levels per part, open one at a time)
// Check   : ./check.sh 02          (and ./check.sh -r 02 for racecheck, Part D)
//
// What we compute (every warp works on its own 32 consecutive elements):
//   A  out[i] = sum of the 32 values of i's warp      (every lane gets the total)
//   B  out[i] = in[first of i's warp] + ... + in[i]   (inclusive scan per warp)
//   C  *result = max(values[0..n-1])                  (one atomic per warp)
//   D  the lecture's 4x8 shared-memory transpose inside one warp
//
// Fill in every block marked TODO. Everything else is already done for you.
// Needs compute capability 8.0+ for __reduce_max_sync (the RTX 4070 is 8.9).

#include <cuda_runtime.h>

#include <climits>

#pragma nv_diag_suppress 550  // silence "set but never used" while the TODOs are empty

#define FULL_MASK 0xffffffffu

// ---------------------------------------------------------------------------
// Part A: butterfly all-reduce with __shfl_xor_sync.
//
// __shfl_xor_sync(mask, v, offset) returns the v of lane (my lane XOR offset).
// offset = 16, 8, 4, 2, 1: after 5 steps EVERY lane holds the sum of all 32.
//
//   offset 16: lane 0 <-> 16, 1 <-> 17, ...  each lane: v = v + partner's v
//   offset  8: lane 0 <->  8, 16 <-> 24, ...
//   ...
//
// (The midterm used __shfl_down_sync: there only lane 0 ends with the total.)
// All 32 lanes call this function (the kernel pads with 0), so FULL_MASK is OK.
// ---------------------------------------------------------------------------
__device__ float warp_allreduce_sum(float v) {
    for (int offset = 16; offset > 0; offset /= 2) {
        // TODO: v += __shfl_xor_sync(FULL_MASK, v, offset);
    }
    return v;
}

// Given. Launched with 256 threads per block and ceil(n / 256) blocks.
// Lanes past the end contribute 0 but still execute the shuffles.
__global__ void allreduce_kernel(const float* in, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float v = (i < n) ? in[i] : 0.0f;
    v = warp_allreduce_sum(v);
    if (i < n) out[i] = v;
}

// ---------------------------------------------------------------------------
// Part B: inclusive scan inside one warp with __shfl_up_sync
// (Scan lecture, slide "Warp-Shuffling Scan"; the same steps as Kogge-Stone).
//
// __shfl_up_sync(mask, v, d) returns the v of lane (my lane - d). For lanes
// with lane < d there is no such lane; they get their OWN v back, so they must
// NOT add it.
//
//   d = 1:  lane k adds lane k-1   (if k >= 1)
//   d = 2:  lane k adds lane k-2   (if k >= 2)
//   d = 4, 8, 16 ...
//
// IMPORTANT: every lane must execute the shuffle (it is a collective named by
// FULL_MASK). Only the ADD is conditional. Do not put the shuffle inside the if.
// ---------------------------------------------------------------------------
__device__ float warp_inclusive_scan(float v) {
    int lane = threadIdx.x % 32;
    for (int d = 1; d < 32; d *= 2) {
        // STEP 1: get the value from d lanes below
        // TODO: float t = __shfl_up_sync(FULL_MASK, v, d);
        // STEP 2: add it only if that lane exists
        // TODO: if (lane >= d) v += t;
    }
    (void)lane;
    return v;
}

// Given. Same padding idea as Part A: lanes past n scan zeros. That is
// harmless because a padded lane only ever adds into lanes ABOVE itself,
// and those are padding too.
// (The slide reads d_data[...] with no bounds check, which is only safe when
//  n is a multiple of the block size, and its __shared__ temp[32] is unused.)
__global__ void scan_kernel(const float* in, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float v = (i < n) ? in[i] : 0.0f;
    v = warp_inclusive_scan(v);
    if (i < n) out[i] = v;
}

// ---------------------------------------------------------------------------
// Part C: global maximum.
//
// Given: the lecture's naive kernel. Every thread does an atomicMax on the
// SAME address. (The slide has no bounds check; we added `if (i < n)`.)
// ---------------------------------------------------------------------------
__global__ void global_max_naive(const int* values, int n, int* gl_max) {
    int i = threadIdx.x + blockDim.x * blockIdx.x;
    if (i < n) atomicMax(gl_max, values[i]);
}

// Write the lecture's warp version: one reduction per warp in registers
// (__reduce_max_sync), then only lane 0 of each warp does an atomicMax.
// The test sets *result = INT_MIN before the launch and uses 256 threads per
// block, ceil(n / 256) blocks.
__global__ void global_max_warp(const int* values, int n, int* result) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    // STEP 1: my value; threads past the end use INT_MIN (it can never win)
    int v = 0;  // TODO

    // STEP 2: maximum over the 32 lanes of my warp (all lanes call it)
    int warpMax = 0;  // TODO: __reduce_max_sync(FULL_MASK, v)

    // STEP 3: lane 0 of each warp updates the global result
    // TODO: if ((threadIdx.x & 31) == 0) atomicMax(result, warpMax);
    (void)i;
    (void)v;
    (void)warpMax;
    (void)values;
    (void)n;
    (void)result;
}

// ---------------------------------------------------------------------------
// Part D: __syncwarp() between a shared-memory write and a read
// (slide "Warp-Level Synchronization"). Blocks of 32 threads; block b works
// on in[b*32 .. b*32+31].
//
//   write: thread t -> smem[t / 8][t % 8]      (row by row: 0 1 2 ... 31)
//   read:  thread t <- smem[t % 4][t / 4]      (column by column)
//
// So out[t] = in[(t % 4) * 8 + t / 4]. Thread t reads a value that ANOTHER
// thread wrote. Without __syncwarp() nothing guarantees that the other thread
// has already written it: do not assume the 32 lanes run in lock-step.
//
// (The slide's second comment table has typos: row 1 should read
//  1 5 9 13 17 21 25 29, row 2: 2 6 10 14 ..., row 3: 3 7 11 15 ...)
// ---------------------------------------------------------------------------
__global__ void warp_transpose(const float* in, float* out) {
    __shared__ float smem[4][8];
    int base = blockIdx.x * 32;
    float val = in[base + threadIdx.x];

    int x1 = threadIdx.x % 8;
    int y1 = threadIdx.x / 8;
    int x2 = threadIdx.x / 4;
    int y2 = threadIdx.x % 4;

    // STEP 1: store my value at (y1, x1)
    // STEP 2: wait until all 32 lanes have stored
    // STEP 3: load the value at (y2, x2) into val
    // TODO
    (void)smem;
    (void)x1;
    (void)y1;
    (void)x2;
    (void)y2;

    out[base + threadIdx.x] = val;
}
