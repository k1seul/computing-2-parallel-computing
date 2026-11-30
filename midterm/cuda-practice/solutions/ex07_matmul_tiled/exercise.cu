// ex07 — Tiled matrix multiplication (reference solution)
#include <cuda_runtime.h>

#define TILE 16

__global__ void matmul_tiled(const float* A, const float* B, float* C, int M,
                             int N, int K) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];

    int tx = threadIdx.x, ty = threadIdx.y;
    int row = blockIdx.y * TILE + ty;
    int col = blockIdx.x * TILE + tx;
    float acc = 0.0f;

    for (int t = 0; t < (K + TILE - 1) / TILE; ++t) {
        int a_col = t * TILE + tx;  // column of A this thread loads
        int b_row = t * TILE + ty;  // row of B this thread loads
        As[ty][tx] = (row < M && a_col < K) ? A[row * K + a_col] : 0.0f;
        Bs[ty][tx] = (b_row < K && col < N) ? B[b_row * N + col] : 0.0f;
        __syncthreads();  // tile is complete

        for (int k = 0; k < TILE; ++k) acc += As[ty][k] * Bs[k][tx];
        __syncthreads();  // nobody still reads the tile we overwrite next
    }
    // Out-of-range threads still took part in loading and in the barriers;
    // they just don't store anything.
    if (row < M && col < N) C[row * N + col] = acc;
}

void launch_matmul_tiled(const float* A, const float* B, float* C, int M, int N,
                         int K) {
    dim3 block(TILE, TILE);
    dim3 grid((N + TILE - 1) / TILE, (M + TILE - 1) / TILE);
    matmul_tiled<<<grid, block>>>(A, B, C, M, N, K);
}

long long loads_per_element_tiled(long long N, long long T) {
    // Each A element is loaded once per block-column of C: N / T times.
    return N / T;
}

long long shared_var_copies(long long blocks, long long threads) {
    // One copy per thread BLOCK (shared memory is per-block), regardless of
    // how many threads the block has.
    (void)threads;
    return blocks;
}

int shared_bytes_per_block() {
    return 2 * TILE * TILE * sizeof(float);  // As + Bs = 2 KiB for TILE = 16
}
