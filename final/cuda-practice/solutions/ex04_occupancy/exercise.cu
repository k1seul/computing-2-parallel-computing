// ex04 — Occupancy: resource limits, the occupancy API, waves  (REFERENCE SOLUTION)
//
// Try the exercise first: exercises/ex04_occupancy/exercise.cu

#include <cuda_runtime.h>

#include <algorithm>

// ---------------------------------------------------------------------------
// Part A
// ---------------------------------------------------------------------------
struct SmLimits {
    int max_threads;  // max resident threads per SM
    int max_blocks;   // max resident thread blocks per SM
    int regs;         // 32-bit registers per SM
    int smem_bytes;   // shared memory per SM, in bytes
};

int max_blocks_per_sm(const SmLimits& sm, int threads_per_block, int regs_per_thread,
                      int smem_per_block) {
    int b_blocks = sm.max_blocks;
    int b_threads = sm.max_threads / threads_per_block;
    int b_regs = (regs_per_thread == 0) ? b_blocks : sm.regs / (threads_per_block * regs_per_thread);
    int b_smem = (smem_per_block == 0) ? b_blocks : sm.smem_bytes / smem_per_block;
    return std::min(std::min(b_blocks, b_threads), std::min(b_regs, b_smem));
}

double theoretical_occupancy(const SmLimits& sm, int threads_per_block, int regs_per_thread,
                             int smem_per_block) {
    int blocks = max_blocks_per_sm(sm, threads_per_block, regs_per_thread, smem_per_block);
    return (double)(blocks * threads_per_block) / sm.max_threads;
}

// ---------------------------------------------------------------------------
// Given kernels (all have the same signature, so one function-pointer type fits)
// ---------------------------------------------------------------------------
typedef void (*Kernel)(const float*, float*, int);

__global__ void scale_kernel(const float* in, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = 2.0f * in[i];
}

__global__ void staged_kernel(const float* in, float* out, int n) {
    extern __shared__ float stage[];
    int t = threadIdx.x;
    int i = blockIdx.x * blockDim.x + t;
    stage[t] = (i < n) ? in[i] : 0.0f;
    __syncthreads();
    if (i < n) out[i] = 2.0f * stage[t];
}

__global__ void reg_heavy_kernel(const float* in, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = in[i];
    float acc[64];  // 64 live values -> many registers per thread
#pragma unroll
    for (int k = 0; k < 64; ++k) acc[k] = x * (float)(k + 1);
#pragma unroll
    for (int r = 0; r < 4; ++r) {
#pragma unroll
        for (int k = 0; k < 64; ++k) acc[k] = acc[k] * acc[(k + 7) % 64] + 0.5f;
    }
    float s = 0.0f;
#pragma unroll
    for (int k = 0; k < 64; ++k) s += acc[k];
    out[i] = s;
}

// ---------------------------------------------------------------------------
// Part B
// ---------------------------------------------------------------------------
SmLimits limits_from_device(const cudaDeviceProp& prop) {
    SmLimits sm;
    sm.max_threads = prop.maxThreadsPerMultiProcessor;
    sm.max_blocks = prop.maxBlocksPerMultiProcessor;
    sm.regs = prop.regsPerMultiprocessor;
    sm.smem_bytes = (int)prop.sharedMemPerMultiprocessor;
    return sm;
}

int api_blocks_per_sm(Kernel kernel, int threads_per_block, size_t dynamic_smem_bytes) {
    int blocksPerSM = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocksPerSM, kernel, threads_per_block,
                                                  dynamic_smem_bytes);
    return blocksPerSM;
}

int api_best_block_size(Kernel kernel, size_t dynamic_smem_bytes, int* min_grid_size) {
    int minGridSize = 0, bestBlockSize = 0;
    cudaOccupancyMaxPotentialBlockSize(&minGridSize, &bestBlockSize, kernel, dynamic_smem_bytes, 0);
    *min_grid_size = minGridSize;
    return bestBlockSize;
}

// ---------------------------------------------------------------------------
// Part C
// ---------------------------------------------------------------------------
int num_waves(int blocks, int sms, int blocks_per_sm) {
    int wave = sms * blocks_per_sm;
    return (blocks + wave - 1) / wave;
}

int blocks_in_last_wave(int blocks, int sms, int blocks_per_sm) {
    int waves = num_waves(blocks, sms, blocks_per_sm);
    if (waves == 0) return 0;
    return blocks - (waves - 1) * sms * blocks_per_sm;
}
