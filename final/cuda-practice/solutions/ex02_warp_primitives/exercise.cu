// ex02 — Warp-level primitives  (REFERENCE SOLUTION)
//
// Try the exercise first: exercises/ex02_warp_primitives/exercise.cu

#include <cuda_runtime.h>

#include <climits>

#define FULL_MASK 0xffffffffu

// Part A
__device__ float warp_allreduce_sum(float v) {
    for (int offset = 16; offset > 0; offset /= 2)
        v += __shfl_xor_sync(FULL_MASK, v, offset);  // partner = lane ^ offset
    return v;  // every lane holds the warp total
}

__global__ void allreduce_kernel(const float* in, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float v = (i < n) ? in[i] : 0.0f;
    v = warp_allreduce_sum(v);
    if (i < n) out[i] = v;
}

// Part B
__device__ float warp_inclusive_scan(float v) {
    int lane = threadIdx.x % 32;
    for (int d = 1; d < 32; d *= 2) {
        float t = __shfl_up_sync(FULL_MASK, v, d);  // every lane executes the shuffle
        if (lane >= d) v += t;                      // only lanes that have a partner add
    }
    return v;
}

__global__ void scan_kernel(const float* in, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float v = (i < n) ? in[i] : 0.0f;
    v = warp_inclusive_scan(v);
    if (i < n) out[i] = v;
}

// Part C (given)
__global__ void global_max_naive(const int* values, int n, int* gl_max) {
    int i = threadIdx.x + blockDim.x * blockIdx.x;
    if (i < n) atomicMax(gl_max, values[i]);
}

// Part C
__global__ void global_max_warp(const int* values, int n, int* result) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int v = (i < n) ? values[i] : INT_MIN;           // STEP 1
    int warpMax = __reduce_max_sync(FULL_MASK, v);   // STEP 2
    if ((threadIdx.x & 31) == 0)                     // STEP 3
        atomicMax(result, warpMax);
}

// Part D
__global__ void warp_transpose(const float* in, float* out) {
    __shared__ float smem[4][8];
    int base = blockIdx.x * 32;
    float val = in[base + threadIdx.x];

    int x1 = threadIdx.x % 8;
    int y1 = threadIdx.x / 8;
    int x2 = threadIdx.x / 4;
    int y2 = threadIdx.x % 4;

    smem[y1][x1] = val;   // STEP 1
    __syncwarp();         // STEP 2
    val = smem[y2][x2];   // STEP 3

    out[base + threadIdx.x] = val;
}
