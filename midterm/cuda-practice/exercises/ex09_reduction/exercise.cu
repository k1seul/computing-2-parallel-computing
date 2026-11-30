// ex09 — Parallel reduction (sum)
//
// Goal: tree reduction in shared memory, the difference between divergent
// and non-divergent addressing, atomics, and warp shuffles.
//
// Read first: docs/02_gpu_execution_model.md (section 3: divergence),
//             docs/04_performance.md (section 3: reduction)
// Build & check:  ./check.sh 09        (try ./check.sh -r 09 for racecheck)
//
// All kernels are launched with BLOCK threads per block (a power of two) and
// ceil(n / BLOCK) blocks; each thread loads ONE element (0 if i >= n).

#include <cuda_runtime.h>

#define BLOCK 256

// ---------------------------------------------------------------------------
// Part A: interleaved addressing (DIVERGENT version, the "textbook first try")
//   for (stride = 1; stride < blockDim.x; stride *= 2)
//       if (threadIdx.x % (2 * stride) == 0) s[t] += s[t + stride];
// Thread 0 of each block writes the block's sum to partial[blockIdx.x].
// ---------------------------------------------------------------------------
__global__ void reduce_interleaved(const float* in, float* partial, int n) {
    // __shared__ float s[BLOCK];
    // TODO
}

// ---------------------------------------------------------------------------
// Part B: sequential addressing (non-divergent until the last 5 steps)
//   for (stride = blockDim.x / 2; stride > 0; stride /= 2)
//       if (threadIdx.x < stride) s[t] += s[t + stride];
// Same output convention as Part A.
// ---------------------------------------------------------------------------
__global__ void reduce_sequential(const float* in, float* partial, int n) {
    // TODO
}

// ---------------------------------------------------------------------------
// Part C: single kernel, single result.
// Reduce in shared memory like Part B, then thread 0 atomicAdd()s the block
// sum into *result. The test zeroes *result before launching.
// ---------------------------------------------------------------------------
__global__ void reduce_atomic(const float* in, float* result, int n) {
    // TODO
}

// ---------------------------------------------------------------------------
// Part D (bonus): warp-level reduction with __shfl_down_sync.
// 1. Implement warp_sum so that lane 0 ends up with the sum of `v` over the
//    32 lanes of the warp (registers only, no shared memory, no barrier).
// 2. reduce_warp_shuffle:
//      v = warp_sum(my element)
//      lane 0 of each warp stores v into  __shared__ float warp_totals[32]
//      __syncthreads()
//      warp 0 loads warp_totals[lane] (0 if lane >= number of warps),
//      calls warp_sum again, and thread 0 atomicAdd()s into *result.
//    (Why not just atomicAdd from lane 0 of every warp? Try it and compare
//    the timing: 8x more atomics, all on the same address.)
// ---------------------------------------------------------------------------
__device__ float warp_sum(float v) {
    // for (int offset = 16; offset > 0; offset /= 2)
    //     v += __shfl_down_sync(0xffffffff, v, offset);
    return v;  // TODO
}

__global__ void reduce_warp_shuffle(const float* in, float* result, int n) {
    // TODO
}
