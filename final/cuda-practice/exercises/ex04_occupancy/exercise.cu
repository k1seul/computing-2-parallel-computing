// ex04 — Occupancy: resource limits, the occupancy API, waves      ★☆☆
//
// Lecture : "Performance Considerations"
//           slides "Occupancy", "Resources Are Limited", "Resource Limits",
//           "Thread Block Sizing", "Occupancy" (theoretical: the H100 table),
//           "Occupancy" (achieved: 10 SMs x 2 blocks), "Occupancy Calculator"
// Hints   : exercises/ex04_occupancy/README.md  (3 levels per part, open one at a time)
// Check   : ./check.sh 04
//
// What we compute:
//   A: how many blocks fit on one SM = min(B_blocks, B_threads, B_regs, B_smem),
//      and the theoretical occupancy = resident threads / max threads per SM.
//   B: the same numbers from the real GPU: cudaDeviceProp limits and the two
//      CUDA occupancy API calls from the lecture.
//   C: how many "waves" of blocks a grid needs, and how full the last one is.
//
// Parts A and C are plain host arithmetic (no GPU). Part B calls the CUDA API.
// Fill in every block marked TODO. Everything else is already done for you.

#include <cuda_runtime.h>

#include <algorithm>

// ---------------------------------------------------------------------------
// Part A: the lecture's formula (slide "Occupancy", H100 example)
//
//   B_blocks  = max_blocks                                   (blocks per SM)
//   B_threads = max_threads / threads_per_block              (threads per SM)
//   B_regs    = regs / (threads_per_block * regs_per_thread) (registers per SM)
//   B_smem    = smem_bytes / smem_per_block                  (shared memory per SM)
//   blocks per SM = min(B_blocks, B_threads, B_regs, B_smem)   (integer division!)
//
//   theoretical occupancy = blocks * threads_per_block / max_threads
//
// Lecture example: H100 {2048 threads, 32 blocks, 65536 regs, 228 KB},
//   kernel 256 threads, 64 regs/thread, 64 KB smem/block
//   -> B_threads 8, B_regs 4, B_smem 3 -> 3 blocks = 768 threads = 24 warps = 37.5%
//
// Use the formula exactly as the lecture writes it: no rounding to allocation
// units (Part B shows where the real GPU differs). threads_per_block is always
// a multiple of 32 and regs_per_thread >= 1 in the tests. smem_per_block can be
// 0: then shared memory does not limit anything (do not divide by 0).
// ---------------------------------------------------------------------------
struct SmLimits {
    int max_threads;  // max resident threads per SM
    int max_blocks;   // max resident thread blocks per SM
    int regs;         // 32-bit registers per SM
    int smem_bytes;   // shared memory per SM, in bytes
};

int max_blocks_per_sm(const SmLimits& sm, int threads_per_block, int regs_per_thread,
                      int smem_per_block) {
    // STEP 1: the four limits
    int b_blocks = sm.max_blocks;  // given
    int b_threads = 0;             // TODO
    int b_regs = 0;                // TODO
    int b_smem = 0;                // TODO (if smem_per_block == 0, use b_blocks: "no limit")

    // STEP 2: the tightest limit wins
    (void)threads_per_block;
    (void)regs_per_thread;
    (void)smem_per_block;
    return std::min(std::min(b_blocks, b_threads), std::min(b_regs, b_smem));
}

double theoretical_occupancy(const SmLimits& sm, int threads_per_block, int regs_per_thread,
                             int smem_per_block) {
    const int blocks = max_blocks_per_sm(sm, threads_per_block, regs_per_thread, smem_per_block);
    // TODO: resident threads / max threads per SM, as a double (e.g. 768 / 2048 = 0.375)
    (void)blocks;
    return 0.0;
}

// ---------------------------------------------------------------------------
// GIVEN kernels for Part B. They all have the same signature, so one
// function-pointer type `Kernel` fits all three. You do not run them; you ask
// the CUDA runtime how many of their blocks fit on one SM.
// ---------------------------------------------------------------------------
typedef void (*Kernel)(const float*, float*, int);

// Few registers, no shared memory.
__global__ void scale_kernel(const float* in, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = 2.0f * in[i];
}

// DYNAMIC shared memory: the size is the 3rd launch parameter,
//   staged_kernel<<<blocks, threads, smem_bytes>>>(...)
// so the occupancy depends on what you pass as dynamic_smem_bytes.
__global__ void staged_kernel(const float* in, float* out, int n) {
    extern __shared__ float stage[];
    int t = threadIdx.x;
    int i = blockIdx.x * blockDim.x + t;
    stage[t] = (i < n) ? in[i] : 0.0f;
    __syncthreads();
    if (i < n) out[i] = 2.0f * stage[t];
}

// Many registers per thread (64 values kept live at the same time).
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
// Part B1: fill SmLimits from the real GPU. The cudaDeviceProp fields are:
//   maxThreadsPerMultiProcessor, maxBlocksPerMultiProcessor,
//   regsPerMultiprocessor, sharedMemPerMultiprocessor (a size_t: cast to int)
// ---------------------------------------------------------------------------
SmLimits limits_from_device(const cudaDeviceProp& prop) {
    SmLimits sm = {0, 0, 0, 0};
    // TODO: 4 lines, sm.max_threads = prop.<...>; ...
    (void)prop;
    return sm;
}

// ---------------------------------------------------------------------------
// Part B2: the lecture's "Occupancy Calculator" slide, CUDA Runtime API.
//
//   cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocksPerSM, kernel,
//                                                 threadsPerBlock, dynamicSmemBytes);
//     -> how many blocks of `kernel` can be resident on ONE SM.
//
//   cudaOccupancyMaxPotentialBlockSize(&minGridSize, &bestBlockSize, kernel,
//                                      dynamicSmemBytes, blockSizeLimit);
//     -> the block size with the highest occupancy, and the smallest grid that
//        fills every SM with it. blockSizeLimit = 0 means "no extra limit".
//   (The slide calls the first output "midGridSize"; it is minGridSize.)
// ---------------------------------------------------------------------------
int api_blocks_per_sm(Kernel kernel, int threads_per_block, size_t dynamic_smem_bytes) {
    int blocksPerSM = 0;
    // TODO: one call
    (void)kernel;
    (void)threads_per_block;
    (void)dynamic_smem_bytes;
    return blocksPerSM;
}

// Returns the best block size; writes the minimum grid size to *min_grid_size.
int api_best_block_size(Kernel kernel, size_t dynamic_smem_bytes, int* min_grid_size) {
    int minGridSize = 0, bestBlockSize = 0;
    // TODO: one call
    (void)kernel;
    (void)dynamic_smem_bytes;
    *min_grid_size = minGridSize;
    return bestBlockSize;
}

// ---------------------------------------------------------------------------
// Part C: waves (lecture slide "Occupancy", achieved occupancy).
//   One wave = sms * blocks_per_sm blocks running at the same time.
//   Lecture: 10 SMs x 2 blocks = 20 per wave; 21 blocks -> 2 waves, and the
//   last wave holds only 1 block (19 of the 20 slots are idle).
//   blocks == 0 -> 0 waves and 0 blocks in the last wave.
// ---------------------------------------------------------------------------
int num_waves(int blocks, int sms, int blocks_per_sm) {
    // TODO: ceil(blocks / wave size) with integer arithmetic
    (void)blocks;
    (void)sms;
    (void)blocks_per_sm;
    return -1;
}

int blocks_in_last_wave(int blocks, int sms, int blocks_per_sm) {
    // TODO: blocks minus the blocks in all full waves before the last one
    //       (careful with blocks == 0)
    (void)blocks;
    (void)sms;
    (void)blocks_per_sm;
    return -1;
}
