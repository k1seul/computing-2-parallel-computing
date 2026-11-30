// ex11 — Bug hunt
//
// Every function below COMPILES and LOOKS reasonable, but each contains at
// least one classic CUDA bug (the kind exam questions love). Run the test,
// read the failure, find the bug, fix it with a minimal change.
//
// Tools that help:
//   ./check.sh -m 11    compute-sanitizer memcheck  (out-of-bounds accesses)
//   ./check.sh -r 11    compute-sanitizer racecheck (shared-memory races)
//
// Don't change the function signatures. Hints are in the exercise README.

#include <cuda_runtime.h>

// ---------------------------------------------------------------------------
// Bug 1: out[i] = a * in[i] for 0 <= i < n
// Launched with ceil(n / 256) blocks of 256 threads.
// ---------------------------------------------------------------------------
__global__ void scale(const float* in, float* out, float a, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    out[i] = a * in[i];
}

// ---------------------------------------------------------------------------
// Bug 2: out[i] = in[i] + 1 for 0 <= i < n
// Launched with ceil(n / 256) blocks of 256 threads.
// ---------------------------------------------------------------------------
__global__ void add_one(const int* in, int* out, int n) {
    int i = blockIdx.x + threadIdx.x * blockDim.x;
    if (i < n) out[i] = in[i] + 1;
}

// ---------------------------------------------------------------------------
// Bug 3: reverse the elements inside each block of 256:
//   out[b*256 + t] = in[b*256 + (255 - t)]
// n is a multiple of 256. Launched with n / 256 blocks of 256 threads.
// ---------------------------------------------------------------------------
__global__ void reverse_each_block(const int* in, int* out, int n) {
    __shared__ int s[256];
    int t = threadIdx.x;
    int base = blockIdx.x * blockDim.x;
    s[t] = in[base + t];
    out[base + t] = s[blockDim.x - 1 - t];
}

// ---------------------------------------------------------------------------
// Bug 4: count how many elements are > 0. *count is zeroed by the caller.
// Launched with ceil(n / 256) blocks of 256 threads.
// ---------------------------------------------------------------------------
__global__ void count_positive(const float* in, int n, int* count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && in[i] > 0.0f) *count = *count + 1;
}

// ---------------------------------------------------------------------------
// Bug 5 (host code): square every element of h_in into h_out (host arrays).
// There are TWO bugs in this function.
// ---------------------------------------------------------------------------
__global__ void square(const float* in, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = in[i] * in[i];
}

void square_gpu(const float* h_in, float* h_out, int n) {
    size_t bytes = n * sizeof(float);
    float *d_in, *d_out;
    CUDA_CHECK(cudaMalloc(&d_in, bytes));
    CUDA_CHECK(cudaMalloc(&d_out, bytes));
    CUDA_CHECK(cudaMemcpy(d_in, h_in, bytes, cudaMemcpyHostToDevice));

    int threads = 256;
    int blocks = n / threads;
    square<<<blocks, threads>>>(d_in, d_out, n);
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaMemcpy(h_out, d_out, n, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_out));
}

// ---------------------------------------------------------------------------
// Bug 6: block-wise sum, partial[b] = sum of the block's 256 elements.
// n is a multiple of 256. Launched with n / 256 blocks of 256 threads.
// ---------------------------------------------------------------------------
__global__ void block_sum(const float* in, float* partial, int n) {
    __shared__ float s[256];
    int t = threadIdx.x;
    s[t] = in[blockIdx.x * blockDim.x + t];
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (t < stride) s[t] += s[t + stride];
    }
    if (t == 0) partial[blockIdx.x] = s[0];
}
