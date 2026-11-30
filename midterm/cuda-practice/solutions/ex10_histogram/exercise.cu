// ex10 — Histogram (reference solution)
#include <cuda_runtime.h>

#define NUM_BINS 256

__global__ void histogram_racy(const unsigned char* data, int n,
                               unsigned int* hist) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += blockDim.x * gridDim.x)
        hist[data[i]]++;  // read-modify-write race!
}

__global__ void histogram_global_atomic(const unsigned char* data, int n,
                                        unsigned int* hist) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += blockDim.x * gridDim.x)
        atomicAdd(&hist[data[i]], 1u);
}

__global__ void histogram_shared(const unsigned char* data, int n,
                                 unsigned int* hist) {
    __shared__ unsigned int local[NUM_BINS];

    // Strided loops work for any blockDim.x (64 or 1024 alike).
    for (int b = threadIdx.x; b < NUM_BINS; b += blockDim.x) local[b] = 0;
    __syncthreads();

    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += blockDim.x * gridDim.x)
        atomicAdd(&local[data[i]], 1u);  // fast on-chip atomics
    __syncthreads();

    // One global atomic per (block, bin) instead of one per element.
    for (int b = threadIdx.x; b < NUM_BINS; b += blockDim.x)
        if (local[b]) atomicAdd(&hist[b], local[b]);
}
