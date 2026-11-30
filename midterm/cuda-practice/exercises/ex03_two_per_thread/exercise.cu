// ex03 — Two output elements per thread (practice-midterm Q4 & Q6)
//
// Goal: map thread/block indices to data indices when each thread handles
// more than one element, and see which mapping gives coalesced accesses.
//
// Read first: docs/03_memory_hierarchy.md (section 3: coalescing)
// Build & check:  ./check.sh 03
//
// In both kernels every block processes 2 * blockDim.x consecutive elements,
// and the test launches ceil(n / (2 * blockDim.x)) blocks.
// n may be odd / not a multiple of anything: guard EVERY access.

#include <cuda_runtime.h>

// ---------------------------------------------------------------------------
// Part A — "sections" layout (midterm Q4)
// The block's 2*blockDim.x elements form two sections of blockDim.x each.
// All threads first handle one element of section 0, then one of section 1.
//
//   block b:  [ section 0: blockDim.x elems ][ section 1: blockDim.x elems ]
//              t0 t1 t2 ...                   t0 t1 t2 ...
// ---------------------------------------------------------------------------
__global__ void vec_add_sections(const float* A, const float* B, float* C,
                                 int n) {
    // TODO: int i = ... ;  (index of the first element of this thread)
    //       process i and i + blockDim.x
    int i = blockIdx.x * blockDim.x * 2 + threadIdx.x;
    if (i < n)
      C[i] = A[i] + B[i];
    i += blockDim.x;
      if (i < n)
    C[i] = A[i] + B[i];

    return;
}

// ---------------------------------------------------------------------------
// Part B — "adjacent" layout
// Each thread handles two ADJACENT elements: i and i + 1.
//
//   block b:  t0 t0 t1 t1 t2 t2 ...
// ---------------------------------------------------------------------------
__global__ void vec_add_adjacent(const float* A, const float* B, float* C,
                                 int n) {
    // TODO
    int i = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    if (i < n)
      C[i] = A[i] + B[i];
    i += 1;
    if (i < n)
      C[i] = A[i] + B[i];

    return;
}

// ---------------------------------------------------------------------------
// Part C — concept check (midterm Q6)
// Which initialisation makes the FIRST access  if (i < n) C[i] = A[i] + B[i];
// correct AND coalesced (consecutive threads in a warp -> consecutive i)?
//   (a) int i = (blockIdx.x * blockDim.x) * 2 + threadIdx.x;
//   (b) int i = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
//   (c) int i = (threadIdx.x * blockDim.x) * 2 + blockIdx.x;
//   (d) int i = (threadIdx.x * blockDim.x + blockIdx.x) * 2;
// Return 'a', 'b', 'c' or 'd'.
// ---------------------------------------------------------------------------
char coalesced_choice() {
    return 'a';  // TODO
}
