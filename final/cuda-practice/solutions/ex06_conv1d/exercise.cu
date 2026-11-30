// ex06 — 1D convolution: constant memory and input tiling  (REFERENCE SOLUTION)
//
// Try the exercise first: exercises/ex06_conv1d/exercise.cu

#include <cuda_runtime.h>

#define MAX_MASK_WIDTH 15
#define TILE 256

__constant__ float M[MAX_MASK_WIDTH];

// Part A1
void upload_mask(const float* h_mask, int mask_width) {
    cudaMemcpyToSymbol(M, h_mask, mask_width * sizeof(float));
}

// Part A2
__global__ void conv1d_basic(const float* N, float* P, int mask_width, int width) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= width) return;  // STEP 1: the check the slide forgot

    int n_start_point = i - (mask_width / 2);  // STEP 2
    float pvalue = 0.0f;
    for (int j = 0; j < mask_width; j++) {  // STEP 3
        int k = n_start_point + j;
        if (k >= 0 && k < width) pvalue += N[k] * M[j];
    }
    P[i] = pvalue;  // STEP 4
}

// Part B
__global__ void conv1d_tiled(const float* N, float* P, int mask_width, int width) {
    __shared__ float Ns[TILE + MAX_MASK_WIDTH - 1];
    int tx = threadIdx.x;

    int index_output = blockIdx.x * TILE + tx;           // STEP 1
    int index_input = index_output - (mask_width / 2);

    Ns[tx] = (index_input >= 0 && index_input < width)   // STEP 2
                 ? N[index_input]
                 : 0.0f;

    __syncthreads();  // STEP 3: every thread reaches this (no early return above)

    if (tx < TILE && index_output < width) {  // STEP 4
        float output = 0.0f;
        for (int j = 0; j < mask_width; j++) output += M[j] * Ns[tx + j];
        P[index_output] = output;
    }
}

void launch_conv1d_tiled(const float* d_N, float* d_P, int mask_width, int width) {
    int threads = TILE + mask_width - 1;
    int blocks = (width + TILE - 1) / TILE;
    if (threads == 0 || blocks == 0) return;
    conv1d_tiled<<<blocks, threads>>>(d_N, d_P, mask_width, width);
}

// Part C
double bandwidth_reduction_1d(int tile, int mask_width) {
    return (double)tile * mask_width / (tile + mask_width - 1);
}
