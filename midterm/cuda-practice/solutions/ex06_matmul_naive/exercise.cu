// ex06 — Naive matrix multiplication (reference solution)
#include <cuda_runtime.h>

__global__ void matmul_naive(const float* A, const float* B, float* C, int M,
                             int N, int K) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < M && col < N) {
        float acc = 0.0f;
        for (int k = 0; k < K; ++k)
            acc += A[row * K + k] * B[k * N + col];
        C[row * N + col] = acc;
    }
}

void launch_matmul_naive(const float* A, const float* B, float* C, int M, int N,
                         int K) {
    dim3 block(16, 16);
    dim3 grid((N + 15) / 16, (M + 15) / 16);
    matmul_naive<<<grid, block>>>(A, B, C, M, N, K);
}

long long loads_per_element_naive(long long N) {
    // A[row][k] is read by every thread of that row: N output columns.
    return N;
}
