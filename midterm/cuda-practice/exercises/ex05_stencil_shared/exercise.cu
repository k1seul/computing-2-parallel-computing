// ex05 — 1D stencil with shared memory (the "cooperating threads" example
//        from the CUDA basics lecture, made robust)
//
// Goal: stage data in __shared__ memory including a halo, and use
// __syncthreads() correctly.
//
// Read first: docs/03_memory_hierarchy.md (sections 4–5)
// Build & check:  ./check.sh 05        (and try ./check.sh -r 05 for racecheck)
//
// out[i] = sum of in[j] for j in [i - RADIUS, i + RADIUS]
// Elements outside [0, n) count as 0. n is NOT a multiple of BLOCK_SIZE.

#include <cuda_runtime.h>

#define RADIUS 3
#define BLOCK_SIZE 128  // the test launches blocks of exactly BLOCK_SIZE threads

// ---------------------------------------------------------------------------
// Part A: straightforward version reading global memory directly.
// Each output element reads 2*RADIUS+1 inputs from global memory.
// ---------------------------------------------------------------------------
__global__ void stencil_global(const int* in, int* out, int n) {
    // TODO
}

// ---------------------------------------------------------------------------
// Part B: shared-memory version.
//   1. declare  __shared__ int temp[BLOCK_SIZE + 2 * RADIUS];
//   2. every thread loads its own element into temp[threadIdx.x + RADIUS]
//   3. the first RADIUS threads also load the left halo and the right halo
//      (use 0 for indices outside [0, n))
//   4. __syncthreads()   <-- why is this needed? what goes wrong without it?
//   5. compute the sum from temp, write out[i] (if i < n)
//
// Careful: do not `return` early for i >= n BEFORE __syncthreads() — all
// threads of the block must reach the barrier.
// ---------------------------------------------------------------------------
__global__ void stencil_shared(const int* in, int* out, int n) {
    // TODO
}
