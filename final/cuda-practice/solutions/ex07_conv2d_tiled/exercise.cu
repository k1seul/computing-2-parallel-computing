// ex07 — 2D convolution: constant-memory mask, input tiling, pitch  (REFERENCE SOLUTION)
//
// Try the exercise first: exercises/ex07_conv2d_tiled/exercise.cu

#include <cuda_runtime.h>

#include "harness.cuh"  // CUDA_CHECK, CUDA_CHECK_KERNEL (used by the Part D host code)

#define MAX_MASK_WIDTH 7
#define TILE_SIZE 16

__constant__ float M[MAX_MASK_WIDTH][MAX_MASK_WIDTH];

// Part A1
void upload_mask(const float* h_mask, int mask_width) {
    float padded[MAX_MASK_WIDTH][MAX_MASK_WIDTH] = {};
    for (int i = 0; i < mask_width; i++)  // STEP 1: same layout as M (row stride MAX_MASK_WIDTH)
        for (int j = 0; j < mask_width; j++)
            padded[i][j] = h_mask[i * mask_width + j];
    cudaMemcpyToSymbol(M, padded, sizeof(padded));  // STEP 2
}

// Part A2
__global__ void conv2d_basic(const float* N, float* P, int mask_width, int height, int width) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= height || col >= width) return;  // STEP 1

    int row_start = row - (mask_width / 2);  // STEP 2
    int col_start = col - (mask_width / 2);

    float pvalue = 0.0f;
    for (int i = 0; i < mask_width; i++) {  // STEP 3
        for (int j = 0; j < mask_width; j++) {
            int r = row_start + i;
            int c = col_start + j;
            if (r >= 0 && r < height && c >= 0 && c < width) pvalue += N[r * width + c] * M[i][j];
        }
    }
    P[row * width + col] = pvalue;  // STEP 4
}

// Part B
__global__ void conv2d_tiled(const float* N, float* P, int mask_width, int height, int width) {
    __shared__ float Ns[TILE_SIZE + MAX_MASK_WIDTH - 1][TILE_SIZE + MAX_MASK_WIDTH - 1];
    int tx = threadIdx.x;
    int ty = threadIdx.y;

    int row_o = blockIdx.y * TILE_SIZE + ty;  // STEP 1
    int col_o = blockIdx.x * TILE_SIZE + tx;
    int row_i = row_o - mask_width / 2;
    int col_i = col_o - mask_width / 2;

    if ((row_i >= 0) && (row_i < height) && (col_i >= 0) && (col_i < width)) {  // STEP 2
        Ns[ty][tx] = N[row_i * width + col_i];
    } else {
        Ns[ty][tx] = 0.0f;  // ghost cell
    }

    __syncthreads();  // STEP 3: every thread reaches this (no early return above)

    if (ty < TILE_SIZE && tx < TILE_SIZE && row_o < height && col_o < width) {  // STEP 4
        float output = 0.0f;
        for (int i = 0; i < mask_width; i++) {
            for (int j = 0; j < mask_width; j++) {
                output += M[i][j] * Ns[i + ty][j + tx];
            }
        }
        P[row_o * width + col_o] = output;
    }
}

void launch_conv2d_tiled(const float* d_N, float* d_P, int mask_width, int height, int width) {
    int I = TILE_SIZE + mask_width - 1;  // input tile side
    dim3 block(I, I);
    dim3 grid((width + TILE_SIZE - 1) / TILE_SIZE,    // x = columns
              (height + TILE_SIZE - 1) / TILE_SIZE);  // y = rows
    if (block.x == 0 || block.y == 0 || grid.x == 0 || grid.y == 0) return;
    conv2d_tiled<<<grid, block>>>(d_N, d_P, mask_width, height, width);
}

// Part C
double bandwidth_reduction_2d(int tile, int mask_width) {
    double in_side = tile + mask_width - 1;
    return (double)tile * tile * mask_width * mask_width / (in_side * in_side);
}

// Part D (device)
__global__ void conv2d_basic_pitched(const float* N, float* P, int mask_width, int height,
                                     int width, int pitch) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= height || col >= width) return;  // width (not pitch) is the logical bound

    int row_start = row - (mask_width / 2);
    int col_start = col - (mask_width / 2);
    float pvalue = 0.0f;
    for (int i = 0; i < mask_width; i++) {
        for (int j = 0; j < mask_width; j++) {
            int r = row_start + i;
            int c = col_start + j;
            if (r >= 0 && r < height && c >= 0 && c < width) pvalue += N[r * pitch + c] * M[i][j];
        }
    }
    P[row * pitch + col] = pvalue;
}

// Part D (host)
void conv2d_pitched(const float* h_N, float* h_P, int mask_width, int height, int width) {
    const size_t row_bytes = width * sizeof(float);
    float* d_N = nullptr;
    float* d_P = nullptr;
    size_t pitch_bytes = 0;

    CUDA_CHECK(cudaMallocPitch((void**)&d_N, &pitch_bytes, row_bytes, height));
    CUDA_CHECK(cudaMallocPitch((void**)&d_P, &pitch_bytes, row_bytes, height));
    CUDA_CHECK(cudaMemcpy2D(d_N, pitch_bytes, h_N, row_bytes, row_bytes, height,
                            cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset2D(d_P, pitch_bytes, 0, row_bytes, height));

    int pitch = (int)(pitch_bytes / sizeof(float));  // bytes -> floats

    if (pitch > 0) {
        dim3 block(16, 16);
        dim3 grid((width + 15) / 16, (height + 15) / 16);
        conv2d_basic_pitched<<<grid, block>>>(d_N, d_P, mask_width, height, width, pitch);
        CUDA_CHECK_KERNEL();
    }

    CUDA_CHECK(cudaMemcpy2D(h_P, row_bytes, d_P, pitch_bytes, row_bytes, height,
                            cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_N));
    CUDA_CHECK(cudaFree(d_P));
}
