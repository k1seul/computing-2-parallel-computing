// ex10 — Reduction: the other lecture kernels (#2, #3, unrolled last warp, cascading)
//        (REFERENCE SOLUTION)
//
// Try the exercise first: exercises/ex10_reduction_patterns/exercise.cu

#include <cuda_runtime.h>

#define BLOCK_SIZE 256  // threads per block (power of two, >= 64)

// Part A: Reduction #2 "Interleaved Addressing 2"
__global__ void reduce_interleaved2(const float* input, float* results, int n) {
    __shared__ float partialSum[2 * BLOCK_SIZE];
    unsigned int t = threadIdx.x;
    unsigned int start = 2 * BLOCK_SIZE * blockIdx.x;

    // STEP 1: each thread loads two elements (0 past the end)
    partialSum[t] = (start + t < n) ? input[start + t] : 0.0f;
    partialSum[BLOCK_SIZE + t] = (start + BLOCK_SIZE + t < n) ? input[start + BLOCK_SIZE + t] : 0.0f;

    // STEP 2: the lecture loop. stride <= blockDim.x is correct HERE: the array
    // has 2 * BLOCK_SIZE entries and the last step adds partialSum[BLOCK_SIZE].
    for (unsigned int stride = 1; stride <= blockDim.x; stride *= 2) {
        __syncthreads();
        if (t % stride == 0) partialSum[2 * t] += partialSum[2 * t + stride];
    }

    // STEP 3
    if (t == 0) results[blockIdx.x] = partialSum[0];
}

// Part B: Reduction #3 "Non-Divergent" (strided index)
__global__ void reduce_nondivergent(const float* input, float* results, int n) {
    __shared__ float partialSum[BLOCK_SIZE + 1];  // +1: guard cell (given in the stub)
    unsigned int t = threadIdx.x;
    unsigned int i = blockIdx.x * blockDim.x + t;
    partialSum[t] = (i < n) ? input[i] : 0.0f;
    if (t == 0) partialSum[BLOCK_SIZE] = __int_as_float(0x7fc00000);  // NaN

    // The slide writes stride <= blockDim.x: with stride == blockDim.x thread 0
    // would read partialSum[blockDim.x], one past the end. Use <.
    for (unsigned int stride = 1; stride < blockDim.x; stride *= 2) {
        __syncthreads();
        unsigned int index = 2 * stride * t;
        if (index < blockDim.x) partialSum[index] += partialSum[index + stride];
    }
    if (t == 0) results[blockIdx.x] = partialSum[0];
}

// Part C: sequential addressing + last warp with __shfl_down_sync (lecture option 2)
__global__ void reduce_unrolled(const float* input, float* results, int n) {
    __shared__ float partialSum[BLOCK_SIZE];
    unsigned int t = threadIdx.x;
    unsigned int i = blockIdx.x * blockDim.x + t;
    partialSum[t] = (i < n) ? input[i] : 0.0f;

    // STEP 1: shared-memory tree while more than one warp is needed
    for (unsigned int stride = BLOCK_SIZE / 2; stride > 32; stride /= 2) {
        __syncthreads();
        if (t < stride) partialSum[t] += partialSum[t + stride];
    }
    __syncthreads();

    // STEP 2: the last 64 -> 1 inside warp 0, in registers
    if (t < 32) {
        float v = partialSum[t] + partialSum[t + 32];
#pragma unroll
        for (int offset = 16; offset > 0; offset /= 2)
            v += __shfl_down_sync(0xffffffffu, v, offset);
        if (t == 0) results[blockIdx.x] = v;
    }
}

// Part D: algorithm cascading (thread coarsening) + one atomicAdd per block
__global__ void reduce_cascade(const float* input, float* total, int n) {
    __shared__ float partialSum[BLOCK_SIZE];
    unsigned int t = threadIdx.x;

    // STEP 1: sequential part: grid-stride loop
    float sum = 0.0f;
    for (int i = blockIdx.x * blockDim.x + t; i < n; i += blockDim.x * gridDim.x) sum += input[i];
    partialSum[t] = sum;

    // STEP 2: parallel part: sequential-addressing tree
    for (unsigned int stride = BLOCK_SIZE / 2; stride >= 1; stride /= 2) {
        __syncthreads();
        if (t < stride) partialSum[t] += partialSum[t + stride];
    }

    // STEP 3: one atomic per block
    if (t == 0) atomicAdd(total, partialSum[0]);
}

void launch_reduce_cascade(const float* d_input, float* d_total, int n) {
    int num_sms = 0;
    cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, 0);
    int blocks_per_sm = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, reduce_cascade, BLOCK_SIZE, 0);

    int blocks = blocks_per_sm * num_sms;  // one full wave; does not grow with n
    if (blocks == 0) return;
    cudaMemset(d_total, 0, sizeof(float));
    reduce_cascade<<<blocks, BLOCK_SIZE>>>(d_input, d_total, n);
}
