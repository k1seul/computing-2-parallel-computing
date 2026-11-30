// ex09 — Parallel reduction (reference solution)
#include <cuda_runtime.h>

#define BLOCK 256

__global__ void reduce_interleaved(const float* in, float* partial, int n) {
    __shared__ float s[BLOCK];
    unsigned t = threadIdx.x;
    unsigned i = blockIdx.x * blockDim.x + t;
    s[t] = (i < n) ? in[i] : 0.0f;
    __syncthreads();

    for (unsigned stride = 1; stride < blockDim.x; stride *= 2) {
        // Active threads: 0, 2, 4, ... then 0, 4, 8, ... -> every warp
        // stays partly active, so every warp diverges at every step.
        if (t % (2 * stride) == 0) s[t] += s[t + stride];
        __syncthreads();  // outside the if: all threads must reach it
    }
    if (t == 0) partial[blockIdx.x] = s[0];
}

__global__ void reduce_sequential(const float* in, float* partial, int n) {
    __shared__ float s[BLOCK];
    unsigned t = threadIdx.x;
    unsigned i = blockIdx.x * blockDim.x + t;
    s[t] = (i < n) ? in[i] : 0.0f;
    __syncthreads();

    for (unsigned stride = blockDim.x / 2; stride > 0; stride /= 2) {
        // Active threads are contiguous (0 .. stride-1): whole warps are
        // either fully active or fully idle until stride < 32.
        if (t < stride) s[t] += s[t + stride];
        __syncthreads();
    }
    if (t == 0) partial[blockIdx.x] = s[0];
}

__global__ void reduce_atomic(const float* in, float* result, int n) {
    __shared__ float s[BLOCK];
    unsigned t = threadIdx.x;
    unsigned i = blockIdx.x * blockDim.x + t;
    s[t] = (i < n) ? in[i] : 0.0f;
    __syncthreads();
    for (unsigned stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (t < stride) s[t] += s[t + stride];
        __syncthreads();
    }
    // One atomic per block instead of one per element.
    if (t == 0) atomicAdd(result, s[0]);
}

__device__ float warp_sum(float v) {
    // Each step adds the value held by the lane `offset` positions higher.
    for (int offset = 16; offset > 0; offset /= 2)
        v += __shfl_down_sync(0xffffffff, v, offset);
    return v;  // lane 0 holds the warp total
}

__global__ void reduce_warp_shuffle(const float* in, float* result, int n) {
    __shared__ float warp_totals[32];  // up to 1024 threads = 32 warps
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned lane = threadIdx.x & 31, warp = threadIdx.x >> 5;

    float v = (i < n) ? in[i] : 0.0f;  // all 32 lanes must participate
    v = warp_sum(v);
    if (lane == 0) warp_totals[warp] = v;
    __syncthreads();

    if (warp == 0) {
        unsigned num_warps = (blockDim.x + 31) / 32;
        v = (lane < num_warps) ? warp_totals[lane] : 0.0f;
        v = warp_sum(v);
        if (lane == 0) atomicAdd(result, v);  // one atomic per block
    }
}
