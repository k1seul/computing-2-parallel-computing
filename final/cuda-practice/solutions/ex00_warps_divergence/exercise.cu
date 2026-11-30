// ex00 — Warps and control divergence  (REFERENCE SOLUTION)
//
// Try the exercise first: exercises/ex00_warps_divergence/exercise.cu

#include <cuda_runtime.h>

#define WARP_SIZE 32

// Part A1
__global__ void record_warp_lane(int* warp, int* lane) {
    int tid = threadIdx.x                                   // STEP 1: x first,
            + threadIdx.y * blockDim.x                      //         then y,
            + threadIdx.z * blockDim.x * blockDim.y;        //         then z
    int w = tid / WARP_SIZE;                                // STEP 2
    int l = tid % WARP_SIZE;
    warp[tid] = w;                                          // STEP 3
    lane[tid] = l;
}

// Part A2
int warps_per_block(dim3 block) {
    int threads = block.x * block.y * block.z;
    return (threads + WARP_SIZE - 1) / WARP_SIZE;  // a partial warp is still a warp
}

// Part B1
__global__ void branch_masks(unsigned* active, unsigned* taken) {
    int tid = threadIdx.x + threadIdx.y * blockDim.x;
    int warp = tid / WARP_SIZE;
    int lane = tid % WARP_SIZE;

    unsigned mask = __activemask();                        // STEP 1
    unsigned t = __ballot_sync(mask, threadIdx.y == 0);    // STEP 2
    if (lane == 0) {                                       // STEP 3
        active[warp] = mask;
        taken[warp] = t;
    }
}

// Part B2
bool warp_diverges(unsigned active, unsigned taken) {
    return taken != 0 && taken != active;
}

// Part C1
int count_warps_launched(int n, int block_size) {
    int blocks = (n + block_size - 1) / block_size;
    int warps_per_blk = (block_size + WARP_SIZE - 1) / WARP_SIZE;
    return blocks * warps_per_blk;
}

// Part C2
int count_divergent_warps(int n, int block_size) {
    int blocks = (n + block_size - 1) / block_size;
    int warps_per_blk = (block_size + WARP_SIZE - 1) / WARP_SIZE;
    int divergent = 0;
    for (int b = 0; b < blocks; ++b) {
        for (int w = 0; w < warps_per_blk; ++w) {
            int first_t = w * WARP_SIZE;                                // STEP 1
            int last_t = (w + 1) * WARP_SIZE - 1;
            if (last_t > block_size - 1) last_t = block_size - 1;       // partial warp
            int first_i = b * block_size + first_t;                     // STEP 2
            int last_i = b * block_size + last_t;
            if (first_i < n && last_i >= n) divergent++;                // STEP 3
        }
    }
    return divergent;
}

// Part D (given)
__host__ __device__ inline unsigned path_a(unsigned x, int iters) {
    for (int k = 0; k < iters; k++) x = x * 1664525u + 1013904223u;
    return x;
}
__host__ __device__ inline unsigned path_b(unsigned x, int iters) {
    for (int k = 0; k < iters; k++) {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
    }
    return x;
}

__global__ void divergent_kernel(const unsigned* in, unsigned* out, int n, int iters) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        if (i % 2 == 0) out[i] = path_a(in[i], iters);
        else            out[i] = path_b(in[i], iters);
    }
}

// Part D
__global__ void warp_aligned_kernel(const unsigned* in, unsigned* out, int n, int iters) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        if ((i / WARP_SIZE) % 2 == 0) out[i] = path_a(in[i], iters);  // whole warp: path A
        else                          out[i] = path_b(in[i], iters);  // whole warp: path B
    }
}
