// ex08 — 3D 7-point stencil: basic and shared-memory tiled  (REFERENCE SOLUTION)
//
// Try the exercise first: exercises/ex08_stencil3d/exercise.cu

#include <cuda_runtime.h>

#define OUT_TILE_DIM 6
#define IN_TILE_DIM (OUT_TILE_DIM + 2)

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
__global__ void stencil_basic(const float* in, float* out, int N) {
    int i = blockIdx.z * blockDim.z + threadIdx.z;  // STEP 1
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= 1 && i < N - 1 && j >= 1 && j < N - 1 && k >= 1 && k < N - 1) {  // STEP 2
        out[i * N * N + j * N + k] = c0 * in[i * N * N + j * N + k]  // STEP 3
                                   + c1 * in[i * N * N + j * N + (k - 1)]
                                   + c2 * in[i * N * N + j * N + (k + 1)]
                                   + c3 * in[i * N * N + (j - 1) * N + k]
                                   + c4 * in[i * N * N + (j + 1) * N + k]
                                   + c5 * in[(i - 1) * N * N + j * N + k]
                                   + c6 * in[(i + 1) * N * N + j * N + k];
    }
}

// Part B
__global__ void stencil_tiled(const float* in, float* out, int N) {
    __shared__ float in_s[IN_TILE_DIM][IN_TILE_DIM][IN_TILE_DIM];
    int tz = threadIdx.z, ty = threadIdx.y, tx = threadIdx.x;

    int i = blockIdx.z * OUT_TILE_DIM + tz - 1;  // STEP 1
    int j = blockIdx.y * OUT_TILE_DIM + ty - 1;
    int k = blockIdx.x * OUT_TILE_DIM + tx - 1;

    if (i >= 0 && i < N && j >= 0 && j < N && k >= 0 && k < N) {  // STEP 2
        in_s[tz][ty][tx] = in[i * N * N + j * N + k];
    }

    __syncthreads();  // STEP 3

    bool compute = (i >= 1 && i < N - 1 && j >= 1 && j < N - 1 && k >= 1 && k < N - 1) &&  // STEP 4
                   (tz >= 1 && tz < IN_TILE_DIM - 1 && ty >= 1 && ty < IN_TILE_DIM - 1 &&
                    tx >= 1 && tx < IN_TILE_DIM - 1);
    if (compute) {
        out[i * N * N + j * N + k] = c0 * in_s[tz][ty][tx]
                                   + c1 * in_s[tz][ty][tx - 1]
                                   + c2 * in_s[tz][ty][tx + 1]
                                   + c3 * in_s[tz][ty - 1][tx]
                                   + c4 * in_s[tz][ty + 1][tx]
                                   + c5 * in_s[tz - 1][ty][tx]
                                   + c6 * in_s[tz + 1][ty][tx];
    }
}

void launch_stencil_tiled(const float* d_in, float* d_out, int N) {
    dim3 block(IN_TILE_DIM, IN_TILE_DIM, IN_TILE_DIM);  // one thread per INPUT point of the tile
    int g = (N + OUT_TILE_DIM - 1) / OUT_TILE_DIM;     // one block per OUTPUT tile
    dim3 grid(g, g, g);
    if (block.x == 0 || grid.x == 0) return;
    stencil_tiled<<<grid, block>>>(d_in, d_out, N);
}

// Part C
double op_per_byte_bound(int points) {
    return 2.0 * points / sizeof(float);
}

double tile_load_ratio_3d(int out_tile_dim) {
    double in = out_tile_dim + 2;
    double out = out_tile_dim;
    return (in * in * in) / (out * out * out);
}
