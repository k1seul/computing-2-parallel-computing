// ex07 — Tiled matrix multiplication with shared memory
//
// Goal: reduce global-memory traffic by a factor of TILE by staging tiles of
// A and B in shared memory, with two __syncthreads() per tile phase.
//
// Read first: docs/03_memory_hierarchy.md (sections 4–5),
//             docs/04_performance.md (section 2: tiling)
// Build & check:  ./check.sh 07
//
//   A is M x K,  B is K x N,  C is M x N   (row-major, device pointers)
// M, N, K are arbitrary (not multiples of TILE): load 0 for out-of-range
// tile cells so they do not change the sum.

#include <cuda_runtime.h>

#define TILE 16

// Launched with dim3 block(TILE, TILE) and a grid covering C.
__global__ void matmul_tiled(const float* A, const float* B, float* C, int M,
                             int N, int K) {
    // __shared__ float As[TILE][TILE];
    // __shared__ float Bs[TILE][TILE];
    //
    // int row = ..., col = ...;
    // float acc = 0;
    // for (int t = 0; t < (K + TILE - 1) / TILE; ++t) {
    //     1. load As[ty][tx] = A[row][t*TILE + tx]   (or 0 if out of range)
    //     2. load Bs[ty][tx] = B[t*TILE + ty][col]   (or 0 if out of range)
    //     3. __syncthreads()   -- tile fully loaded
    //     4. acc += As[ty][k] * Bs[k][tx] for k in [0, TILE)
    //     5. __syncthreads()   -- everyone done before the tile is overwritten
    // }
    // write C[row][col] if in range
    //
    // TODO
}

void launch_matmul_tiled(const float* A, const float* B, float* C, int M, int N,
                         int K) {
    // TODO
}

// ---------------------------------------------------------------------------
// Concept checks (midterm Q7b, Q8)
// ---------------------------------------------------------------------------
// N x N matrices, T x T tiles (N multiple of T): how many times is each
// element of A loaded from global memory?
long long loads_per_element_tiled(long long N, long long T) {
    return -1;  // TODO
}

// A kernel is launched with `blocks` thread blocks of `threads` threads each
// and declares one __shared__ variable. How many copies of that variable are
// created over the kernel's lifetime?
long long shared_var_copies(long long blocks, long long threads) {
    return -1;  // TODO
}

// Bytes of shared memory used by ONE block of matmul_tiled.
int shared_bytes_per_block() {
    return -1;  // TODO
}
