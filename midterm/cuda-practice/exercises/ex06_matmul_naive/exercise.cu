// ex06 — Naive matrix multiplication
//
// Goal: one thread per output element, 2D indexing, row-major addressing of
// non-square matrices.
//
// Read first: docs/00_c_and_memory_refresher.md (row-major),
//             docs/04_performance.md (section 1: arithmetic intensity)
// Build & check:  ./check.sh 06
//
//   A is M x K,  B is K x N,  C is M x N   (all row-major, device pointers)
//   C[row][col] = sum_k A[row][k] * B[k][col]

#include <cuda_runtime.h>

__global__ void matmul_naive(const float* A, const float* B, float* C, int M,
                             int N, int K) {
    // TODO: row from y, col from x; guard row < M && col < N
}

// Launch with 16 x 16 blocks covering the M x N output.
void launch_matmul_naive(const float* A, const float* B, float* C, int M, int N,
                         int K) {
    // TODO
}

// ---------------------------------------------------------------------------
// Concept check (midterm Q7a). For C = A * B with all matrices N x N and no
// tiling, how many times is EACH element of A requested from global memory
// over the whole kernel?
// ---------------------------------------------------------------------------
long long loads_per_element_naive(long long N) {
    return -1;  // TODO
}
