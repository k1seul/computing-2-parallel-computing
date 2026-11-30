// ex10 — Reduction: the other lecture kernels (#2, #3, unrolled last warp, cascading)  ★★☆
//
// Lecture : "Parallel Patterns (Reduction)"
//           slides "Reduction #2: Interleaved Addressing 2", "Reduction #3:
//           Non-Divergent Reduction", "Unroll Loops" (Option 1 / Option 2),
//           "Unroll the Last Warp", "Parallel Reduction Complexity",
//           "Algorithm Cascading"
// Warm-up : midterm ex09_reduction (#1 interleaved, #4 sequential, atomics, shuffle)
// Hints   : exercises/ex10_reduction_patterns/README.md  (3 levels per part, open one at a time)
// Check   : ./check.sh 10          (and ./check.sh -r 10 for racecheck)
//
// What we compute: the SUM of input[0 .. n-1].
//   A, B, C: every block reduces its own slice and thread 0 writes the block's
//            sum to results[blockIdx.x] (a second pass would add those up).
//   D:       a fixed-size grid; each thread first adds many elements on its own,
//            then the block tree, then one atomicAdd per block into *total.
// Elements past the end of the array count as 0 (the identity of +).
//
// Lecture names: partialSum (shared array), t = threadIdx.x, stride, BLOCK_SIZE.
// Fill in every block marked TODO. Everything else is already done for you.

#include <cuda_runtime.h>

#define BLOCK_SIZE 256  // threads per block (power of two, >= 64). BLOCK_SIZE == blockDim.x

// ---------------------------------------------------------------------------
// Part A: Reduction #2 "Interleaved Addressing 2"
//   Each block takes 2 * BLOCK_SIZE inputs; each thread LOADS TWO of them:
//       partialSum[t]              = input[start + t]
//       partialSum[BLOCK_SIZE + t] = input[start + BLOCK_SIZE + t]
//   (0.0f for an index >= n: the slide has no bounds check, the test does).
//   Then, for stride = 1, 2, 4, ..., blockDim.x:
//       if (t % stride == 0) partialSum[2*t] += partialSum[2*t + stride];
//   All BLOCK_SIZE threads add in the first step (none idle, unlike #1).
//
// Launched by the test with BLOCK_SIZE threads and ceil(n / (2*BLOCK_SIZE))
// blocks; results has one entry per block.
// ---------------------------------------------------------------------------
__global__ void reduce_interleaved2(const float* input, float* results, int n) {
    __shared__ float partialSum[2 * BLOCK_SIZE];
    unsigned int t = threadIdx.x;
    const unsigned int start = 2 * BLOCK_SIZE * blockIdx.x;  // first input of this block

    // STEP 1: load TWO elements per thread (0.0f past n).
    partialSum[t] = 0.0f;               // TODO: input[start + t], or 0.0f if start + t >= n
    partialSum[BLOCK_SIZE + t] = 0.0f;  // TODO: the same for index start + BLOCK_SIZE + t

    // STEP 2: the tree. Here "stride <= blockDim.x" is correct: the array has
    //         2 * BLOCK_SIZE entries, and the last step (stride == BLOCK_SIZE)
    //         adds partialSum[BLOCK_SIZE] into partialSum[0].
    for (unsigned int stride = 1; stride <= blockDim.x; stride *= 2) {
        __syncthreads();  // why at the top? see README "Check yourself"
        // TODO: if (t % stride == 0) ...
    }

    // STEP 3: thread 0 writes the block's sum (given).
    if (t == 0) results[blockIdx.x] = partialSum[0];
    (void)input;
    (void)n;
    (void)start;
}

// ---------------------------------------------------------------------------
// Part B: Reduction #3 "Non-Divergent" (strided index)
//   One input per thread (like #1). Instead of "if (t % (2*stride) == 0)" the
//   thread computes WHICH element it works on:
//       index = 2 * stride * t;
//       if (index < blockDim.x) partialSum[index] += partialSum[index + stride];
//   so the active threads are 0, 1, 2, ... (consecutive) -> whole warps idle,
//   less divergence. Price: shared-memory bank conflicts (2-way, 4-way, ...).
//
//   SLIDE BUG: the slide loops "stride <= blockDim.x". In the last step
//   (stride == blockDim.x) thread 0 then reads partialSum[blockDim.x], one past
//   the end of a BLOCK_SIZE array. Use "stride < blockDim.x".
//   (Real hardware usually just returns whatever is there, so the bug is silent.
//    Here partialSum has one extra guard cell holding NaN, so reading it turns
//    the block's sum into nan and the test tells you.)
//
// Launched with BLOCK_SIZE threads and ceil(n / BLOCK_SIZE) blocks.
// ---------------------------------------------------------------------------
__global__ void reduce_nondivergent(const float* input, float* results, int n) {
    __shared__ float partialSum[BLOCK_SIZE + 1];  // +1: guard cell, do not use it
    unsigned int t = threadIdx.x;
    const unsigned int i = blockIdx.x * blockDim.x + t;

    // STEP 1: load one element per thread (0.0f past n).
    partialSum[t] = 0.0f;  // TODO: input[i], or 0.0f if i >= n
    if (t == 0) partialSum[BLOCK_SIZE] = __int_as_float(0x7fc00000);  // given: NaN guard

    // STEP 2: the tree with the strided index (mind the loop bound!).
    // TODO: for (unsigned int stride = 1; stride ... blockDim.x; stride *= 2) {
    //           __syncthreads();
    //           unsigned int index = ...;
    //           if (index < blockDim.x) ...
    //       }

    // STEP 3: thread 0 writes the block's sum (given).
    if (t == 0) results[blockIdx.x] = partialSum[0];
    (void)input;
    (void)n;
    (void)i;
}

// ---------------------------------------------------------------------------
// Part C: Reduction #4 (sequential addressing, "t < stride") with the LAST
//         WARP UNROLLED, lecture "Option 2 (Safe)".
//
//   1. Shared-memory tree only while stride > 32 (barrier every step).
//   2. One more __syncthreads(), then warp 0 alone finishes in REGISTERS:
//        v = partialSum[t] + partialSum[t + 32];          (64 -> 32 values)
//        for (offset = 16; offset > 0; offset /= 2)
//            v += __shfl_down_sync(0xffffffffu, v, offset);  (32 -> 1)
//      Lane 0 then holds the block's sum.
//
//   Do NOT use Option 1 (six plain "partialSum[t] += partialSum[t + 16]"
//   lines with no barrier): with independent thread scheduling the lanes of a
//   warp are not guaranteed to run in lock-step, so it is a data race.
//
// Launched with BLOCK_SIZE threads and ceil(n / BLOCK_SIZE) blocks.
// ---------------------------------------------------------------------------
__global__ void reduce_unrolled(const float* input, float* results, int n) {
    __shared__ float partialSum[BLOCK_SIZE];
    unsigned int t = threadIdx.x;
    const unsigned int i = blockIdx.x * blockDim.x + t;

    // STEP 1: load one element per thread (0.0f past n).
    partialSum[t] = 0.0f;  // TODO: input[i], or 0.0f if i >= n

    // STEP 2: shared-memory tree, stops when 64 values are left.
    for (unsigned int stride = BLOCK_SIZE / 2; stride > 32; stride /= 2) {
        __syncthreads();
        // TODO: if (t < stride) ...
    }
    __syncthreads();  // the last tree step must be finished before warp 0 reads

    // STEP 3: warp 0 only: 64 -> 32 in a register (given), then 5 shuffles 32 -> 1.
    if (t < 32) {
        float v = partialSum[t] + partialSum[t + 32];

        // TODO: for (int offset = 16; offset > 0; offset /= 2) v += __shfl_down_sync(...);
        //       (all 32 lanes take part: mask 0xffffffffu)

        if (t == 0) results[blockIdx.x] = v;  // given: after the loop only lane 0 has the full sum
    }
    (void)input;
    (void)n;
    (void)i;
}

// ---------------------------------------------------------------------------
// Part D: algorithm cascading (thread coarsening), lecture "Algorithm Cascading"
//   The grid has a FIXED number of blocks (one full wave of the GPU, chosen in
//   launch_reduce_cascade), no matter how large n is. So each thread first
//   adds many elements SEQUENTIALLY with a grid-stride loop:
//       for (i = blockIdx.x * blockDim.x + t; i < n; i += blockDim.x * gridDim.x)
//           sum += input[i];
//   then the block does the usual tree (#4, sequential addressing) on the
//   BLOCK_SIZE per-thread sums, and thread 0 does ONE atomicAdd into *total.
//
// The test launches the kernel with several grid sizes (1, 3, #SMs, ...) and
// zeroes *total first, so the kernel must work for ANY grid size.
// ---------------------------------------------------------------------------
__global__ void reduce_cascade(const float* input, float* total, int n) {
    __shared__ float partialSum[BLOCK_SIZE];
    unsigned int t = threadIdx.x;

    // STEP 1: sequential part: grid-stride loop into a register.
    float sum = 0.0f;
    // TODO: for (int i = ...; i < n; i += ...) sum += input[i];
    partialSum[t] = sum;

    // STEP 2: parallel part: the tree (#4, this one is written for you).
    for (unsigned int stride = BLOCK_SIZE / 2; stride >= 1; stride /= 2) {
        __syncthreads();
        if (t < stride) partialSum[t] += partialSum[t + stride];
    }

    // STEP 3: thread 0 adds the block's sum into the total. One atomic per block.
    // TODO
    (void)input;
    (void)total;
    (void)n;
}

// Part D (host side): choose the FIXED grid size and launch.
void launch_reduce_cascade(const float* d_input, float* d_total, int n) {
    int num_sms = 0;  // number of SMs on this GPU (46 on an RTX 4070)
    cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, 0);
    int blocks_per_sm = 0;  // how many reduce_cascade blocks fit on one SM (see ex04)
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, reduce_cascade, BLOCK_SIZE, 0);

    // STEP 1: one full wave of blocks. Do NOT use n here: that is the point.
    int blocks = 0;  // TODO
    if (blocks == 0) return;  // stub guard, harmless once filled in

    // STEP 2: zero the total, then launch.
    cudaMemset(d_total, 0, sizeof(float));
    // TODO: reduce_cascade<<<..., ...>>>(...);
    (void)d_input;
    (void)n;
}
