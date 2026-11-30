// ex10 — Histogram: atomics and privatization
//
// Goal: handle write conflicts (many threads updating the same bin) with
// atomicAdd, then cut contention with a per-block private histogram in
// shared memory.
//
// Read first: docs/03_memory_hierarchy.md (section 7: atomics),
//             docs/04_performance.md (section 4: privatization)
// Build & check:  ./check.sh 10
//
// data: n bytes (values 0..255). hist: NUM_BINS unsigned ints, zeroed by the
// test before each launch. The test launches a FIXED grid (e.g. 120 blocks x
// 256 threads), so use a grid-stride loop over the input.

#include <cuda_runtime.h>

#define NUM_BINS 256

// ---------------------------------------------------------------------------
// Part A: what goes wrong without atomics? (already written — don't fix it,
// just run the test and look at the counts it reports)
// ---------------------------------------------------------------------------
__global__ void histogram_racy(const unsigned char* data, int n,
                               unsigned int* hist) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += blockDim.x * gridDim.x)
        hist[data[i]]++;  // read-modify-write race!
}

// ---------------------------------------------------------------------------
// Part B: global-memory atomics. Correct, but every update goes to one of
// only 256 global addresses -> heavy contention.
// ---------------------------------------------------------------------------
__global__ void histogram_global_atomic(const unsigned char* data, int n,
                                        unsigned int* hist) {
    // TODO
}

// ---------------------------------------------------------------------------
// Part C: privatized histogram.
//   1. __shared__ unsigned int local[NUM_BINS]; zero it cooperatively
//      (blockDim.x may be smaller or larger than NUM_BINS!)
//   2. __syncthreads()
//   3. grid-stride loop: atomicAdd(&local[data[i]], 1)   (shared atomics)
//   4. __syncthreads()
//   5. merge: each thread atomicAdd()s some of the bins into global hist
// ---------------------------------------------------------------------------
__global__ void histogram_shared(const unsigned char* data, int n,
                                 unsigned int* hist) {
    // TODO
}
