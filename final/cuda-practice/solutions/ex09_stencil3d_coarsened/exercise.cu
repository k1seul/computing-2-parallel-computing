// ex09 — 3D stencil: thread coarsening in z and register tiling  (REFERENCE SOLUTION)
//
// Try the exercise first: exercises/ex09_stencil3d_coarsened/exercise.cu

#include <cuda_runtime.h>

#define IN_TILE_DIM 32
#define OUT_TILE_DIM (IN_TILE_DIM - 2)

__constant__ float c0, c1, c2, c3, c4, c5, c6;

void upload_coeffs(const float* h_c) {
    cudaMemcpyToSymbol(c0, &h_c[0], sizeof(float));
    cudaMemcpyToSymbol(c1, &h_c[1], sizeof(float));
    cudaMemcpyToSymbol(c2, &h_c[2], sizeof(float));
    cudaMemcpyToSymbol(c3, &h_c[3], sizeof(float));
    cudaMemcpyToSymbol(c4, &h_c[4], sizeof(float));
    cudaMemcpyToSymbol(c5, &h_c[5], sizeof(float));
    cudaMemcpyToSymbol(c6, &h_c[6], sizeof(float));
}

// Part A
__global__ void stencil_coarsened(const float* in, float* out, int N) {
    int iStart = blockIdx.z * OUT_TILE_DIM;
    int j = blockIdx.y * OUT_TILE_DIM + threadIdx.y - 1;
    int k = blockIdx.x * OUT_TILE_DIM + threadIdx.x - 1;
    int ty = threadIdx.y, tx = threadIdx.x;
    __shared__ float inPrev_s[IN_TILE_DIM][IN_TILE_DIM];
    __shared__ float inCurr_s[IN_TILE_DIM][IN_TILE_DIM];
    __shared__ float inNext_s[IN_TILE_DIM][IN_TILE_DIM];

    bool jk_inside = (j >= 0 && j < N && k >= 0 && k < N);
    if (iStart - 1 >= 0 && iStart - 1 < N && jk_inside)
        inPrev_s[ty][tx] = in[(iStart - 1) * N * N + j * N + k];
    if (iStart >= 0 && iStart < N && jk_inside)
        inCurr_s[ty][tx] = in[iStart * N * N + j * N + k];

    for (int i = iStart; i < iStart + OUT_TILE_DIM; ++i) {
        if (i + 1 >= 0 && i + 1 < N && jk_inside)  // STEP 1
            inNext_s[ty][tx] = in[(i + 1) * N * N + j * N + k];

        __syncthreads();  // STEP 2

        bool compute = (i >= 1 && i < N - 1 && j >= 1 && j < N - 1 && k >= 1 && k < N - 1) &&  // STEP 3
                       (ty >= 1 && ty < IN_TILE_DIM - 1 && tx >= 1 && tx < IN_TILE_DIM - 1);
        if (compute) {
            out[i * N * N + j * N + k] = c0 * inCurr_s[ty][tx]
                                       + c1 * inCurr_s[ty][tx - 1]
                                       + c2 * inCurr_s[ty][tx + 1]
                                       + c3 * inCurr_s[ty - 1][tx]
                                       + c4 * inCurr_s[ty + 1][tx]
                                       + c5 * inPrev_s[ty][tx]
                                       + c6 * inNext_s[ty][tx];
        }

        __syncthreads();  // STEP 4

        inPrev_s[ty][tx] = inCurr_s[ty][tx];  // STEP 5
        inCurr_s[ty][tx] = inNext_s[ty][tx];
    }
}

void launch_stencil_coarsened(const float* d_in, float* d_out, int N) {
    dim3 block(IN_TILE_DIM, IN_TILE_DIM, 1);
    int g = (N + OUT_TILE_DIM - 1) / OUT_TILE_DIM;
    dim3 grid(g, g, g);
    stencil_coarsened<<<grid, block>>>(d_in, d_out, N);
}

// Part B
__global__ void stencil_register_tiled(const float* in, float* out, int N) {
    int iStart = blockIdx.z * OUT_TILE_DIM;
    int j = blockIdx.y * OUT_TILE_DIM + threadIdx.y - 1;
    int k = blockIdx.x * OUT_TILE_DIM + threadIdx.x - 1;
    int ty = threadIdx.y, tx = threadIdx.x;
    __shared__ float inCurr_s[IN_TILE_DIM][IN_TILE_DIM];
    float inPrev = 0.0f;  // the slide leaves these three uninitialized
    float inCurr = 0.0f;
    float inNext = 0.0f;

    bool jk_inside = (j >= 0 && j < N && k >= 0 && k < N);
    if (iStart - 1 >= 0 && iStart - 1 < N && jk_inside)
        inPrev = in[(iStart - 1) * N * N + j * N + k];
    if (iStart >= 0 && iStart < N && jk_inside) {
        inCurr = in[iStart * N * N + j * N + k];
        inCurr_s[ty][tx] = inCurr;
    }

    for (int i = iStart; i < iStart + OUT_TILE_DIM; ++i) {
        if (i + 1 >= 0 && i + 1 < N && jk_inside)  // STEP 1
            inNext = in[(i + 1) * N * N + j * N + k];

        __syncthreads();  // STEP 2

        bool compute = (i >= 1 && i < N - 1 && j >= 1 && j < N - 1 && k >= 1 && k < N - 1) &&  // STEP 3
                       (ty >= 1 && ty < IN_TILE_DIM - 1 && tx >= 1 && tx < IN_TILE_DIM - 1);
        if (compute) {
            float v = c1 * inCurr_s[ty][tx - 1]
                    + c2 * inCurr_s[ty][tx + 1]
                    + c3 * inCurr_s[ty - 1][tx]
                    + c4 * inCurr_s[ty + 1][tx];
            v += c0 * inCurr + c5 * inPrev + c6 * inNext;  // the z column: registers
            out[i * N * N + j * N + k] = v;
        }

        __syncthreads();  // STEP 4

        inPrev = inCurr;  // STEP 5
        inCurr = inNext;
        inCurr_s[ty][tx] = inNext;  // the slide writes "inNext_s" here: a typo
    }
}

void launch_stencil_register_tiled(const float* d_in, float* d_out, int N) {
    dim3 block(IN_TILE_DIM, IN_TILE_DIM, 1);
    int g = (N + OUT_TILE_DIM - 1) / OUT_TILE_DIM;
    dim3 grid(g, g, g);
    stencil_register_tiled<<<grid, block>>>(d_in, d_out, N);
}
