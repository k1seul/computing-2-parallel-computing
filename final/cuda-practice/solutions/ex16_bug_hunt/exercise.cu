// ex16 — Bug hunt (REFERENCE SOLUTION; each fix is marked FIX)
//
// Try the exercise first: exercises/ex16_bug_hunt/exercise.cu

#include <cuda_runtime.h>

#define SECTION_SIZE 512
#define BLOCK_SIZE 256

// Bug 1: `float temp;` is never initialised, and `temp += ...` adds the
// partner value to garbage. Threads with j < stride also add that garbage
// into XY[j]. (The lecture slide "Kogge-Stone Kernel" has exactly this bug;
// nvcc even warns: "variable temp is used before its value is set".)
__global__ void ks_scan_two_barriers(const float* X, float* Y, int input_size) {
    __shared__ float XY[SECTION_SIZE];
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = threadIdx.x;
    XY[j] = (i < input_size) ? X[i] : 0.0f;
    for (unsigned int stride = 1; stride < blockDim.x; stride *= 2) {
        __syncthreads();
        float temp = 0.0f;  // FIX
        if (j >= (int)stride) temp += XY[j - stride];
        __syncthreads();
        XY[j] += temp;
    }
    if (i < input_size) Y[i] = XY[j];
}

// Bug 2: read/write race. In one iteration thread j READS XY[j - stride]
// while thread j - stride WRITES XY[j - stride] (it updates its own element).
// If the writer is in a warp that runs first, the reader gets the new value
// and the sum is counted twice. Fix: read into a register, barrier, then
// write (the second barrier of the slide "Kogge-Stone Parallel Scan
// Algorithm": "make sure that previous output has been consumed").
__global__ void ks_scan_one_barrier(const float* X, float* Y, int input_size) {
    __shared__ float XY[SECTION_SIZE];
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = threadIdx.x;
    XY[j] = (i < input_size) ? X[i] : 0.0f;
    for (unsigned int stride = 1; stride < blockDim.x; stride *= 2) {
        __syncthreads();
        float temp = 0.0f;                              // FIX
        if (j >= (int)stride) temp = XY[j - stride];    // FIX: read ...
        __syncthreads();                                // FIX: ... wait ...
        XY[j] += temp;                                  // FIX: ... then write
    }
    if (i < input_size) Y[i] = XY[j];
}

// Bug 3: loop bound copied from Reduction #2 (which has 2 * BLOCK_SIZE
// elements). With BLOCK_SIZE elements the last iteration (stride ==
// blockDim.x) makes thread 0 read partialSum[blockDim.x], one element past
// the end of the shared array, and add that garbage to the sum.
__global__ void reduce_nondivergent(const float* input, float* results) {
    __shared__ float partialSum[BLOCK_SIZE];
    unsigned int t = threadIdx.x;
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    partialSum[t] = input[i];
    for (unsigned int stride = 1; stride < blockDim.x; stride *= 2) {  // FIX: < not <=
        __syncthreads();
        unsigned int index = t * (2 * stride);
        if (index < blockDim.x) partialSum[index] += partialSum[index + stride];
    }
    if (t == 0) results[blockIdx.x] = partialSum[0];
}

// Bug 4: "Option 1 (Potentially unsafe)". Without volatile or __syncwarp the
// compiler may keep values in registers and the lanes are not guaranteed to
// run in lock-step (independent thread scheduling, Volta and newer), so a
// lane can read partialSum[t + 16] before lane t + 16 has updated it.
// Fix: the lecture's Option 2, a warp shuffle (registers, no shared memory).
__global__ void reduce_unrolled(const float* input, float* results) {
    __shared__ float partialSum[BLOCK_SIZE];
    unsigned int t = threadIdx.x;
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    partialSum[t] = input[i];
    for (unsigned int stride = BLOCK_SIZE / 2; stride > 32; stride /= 2) {
        __syncthreads();
        if (t < stride) partialSum[t] += partialSum[t + stride];
    }
    __syncthreads();
    if (t < 32) {  // FIX: Option 2 from the slide
        float v = partialSum[t] + partialSum[t + 32];
#pragma unroll
        for (int offset = 16; offset > 0; offset /= 2)
            v += __shfl_down_sync(0xffffffffu, v, offset);
        if (t == 0) partialSum[t] = v;
    }
    if (t == 0) results[blockIdx.x] = partialSum[0];
}

// Bug 5: several nonzeros belong to the same row, so several threads do a
// read-modify-write on the same y[row] at the same time; updates are lost.
// The slide says it: "Need atomic operations!"
__global__ void spmv_coo(int num_elem, const float* data, const int* col_index,
                         const int* row_index, const float* x, float* y) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < num_elem) {
        atomicAdd(&y[row_index[i]], data[i] * x[col_index[i]]);  // FIX
    }
}

// Bug 6 (a copying slip, the slide itself is correct): the store was inside
// the loop. For an empty row (row_start == row_end, like row 1 of the
// lecture's 4x4 example) the loop body never runs and y[row] is never
// written. Move the store after the loop, as on the slide.
__global__ void spmv_csr(int num_rows, const float* data, const int* col_index,
                         const int* row_ptr, const float* x, float* y) {
    int row = blockDim.x * blockIdx.x + threadIdx.x;
    if (row < num_rows) {
        float dot = 0;
        int row_start = row_ptr[row];
        int row_end = row_ptr[row + 1];
        for (int elem = row_start; elem < row_end; elem++) {
            dot += data[elem] * x[col_index[elem]];
        }
        y[row] = dot;  // FIX: after the loop
    }
}

// Bug 7: two operations in DIFFERENT streams have no ordering ("Stream
// Semantics" rule 3), so the copy started before slow_square had finished.
// Fix: the slide "An Explicit Dependency Between Streams": record an event
// after the kernel in computeStream and make copyStream wait for it.
#define SPIN_CYCLES 4000000LL

__global__ void slow_square(const float* in, float* out, int n) {
    long long start = clock64();
    while (clock64() - start < SPIN_CYCLES) {
    }
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = in[i] * in[i];
}

void square_and_download(const float* d_in, float* d_out, float* h_out, int n,
                         cudaStream_t computeStream, cudaStream_t copyStream) {
    cudaEvent_t ready;                                                   // FIX
    CUDA_CHECK(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));  // FIX

    slow_square<<<(n + 255) / 256, 256, 0, computeStream>>>(d_in, d_out, n);
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaEventRecord(ready, computeStream));         // FIX
    CUDA_CHECK(cudaStreamWaitEvent(copyStream, ready, 0));     // FIX
    CUDA_CHECK(cudaMemcpyAsync(h_out, d_out, n * sizeof(float),
                               cudaMemcpyDeviceToHost, copyStream));
    CUDA_CHECK(cudaStreamSynchronize(copyStream));
    CUDA_CHECK(cudaEventDestroy(ready));                       // FIX
}
