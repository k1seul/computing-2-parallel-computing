// ex11 — Bug hunt (reference solution; each fix is marked FIX)
#include <cuda_runtime.h>

// Bug 1: missing bounds check. The last block has threads with i >= n that
// read and write past the end of the arrays.
__global__ void scale(const float* in, float* out, float a, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)  // FIX
        out[i] = a * in[i];
}

// Bug 2: block and thread roles swapped in the index formula. With
// blockIdx.x + threadIdx.x * blockDim.x, block 0 thread 1 and block 256
// thread 0 both map to i = 256, while many indices are never produced.
__global__ void add_one(const int* in, int* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;  // FIX
    if (i < n) out[i] = in[i] + 1;
}

// Bug 3: missing barrier. A thread reads s[255 - t], which is written by a
// thread in a different warp that may not have run yet.
__global__ void reverse_each_block(const int* in, int* out, int n) {
    __shared__ int s[256];
    int t = threadIdx.x;
    int base = blockIdx.x * blockDim.x;
    s[t] = in[base + t];
    __syncthreads();  // FIX
    out[base + t] = s[blockDim.x - 1 - t];
}

// Bug 4: `*count = *count + 1` is a non-atomic read-modify-write; concurrent
// threads read the same old value and updates are lost.
__global__ void count_positive(const float* in, int n, int* count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && in[i] > 0.0f) atomicAdd(count, 1);  // FIX
}

__global__ void square(const float* in, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = in[i] * in[i];
}

// Bug 5: (a) n / threads truncates -> the tail is never computed;
//        (b) cudaMemcpy takes a size in BYTES, not elements.
void square_gpu(const float* h_in, float* h_out, int n) {
    size_t bytes = n * sizeof(float);
    float *d_in, *d_out;
    CUDA_CHECK(cudaMalloc(&d_in, bytes));
    CUDA_CHECK(cudaMalloc(&d_out, bytes));
    CUDA_CHECK(cudaMemcpy(d_in, h_in, bytes, cudaMemcpyHostToDevice));

    int threads = 256;
    int blocks = (n + threads - 1) / threads;  // FIX (a)
    square<<<blocks, threads>>>(d_in, d_out, n);
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaMemcpy(h_out, d_out, bytes, cudaMemcpyDeviceToHost));  // FIX (b)
    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_out));
}

// Bug 6: no barrier inside the reduction loop. Step k reads values that
// other warps produce in step k-1.
__global__ void block_sum(const float* in, float* partial, int n) {
    __shared__ float s[256];
    int t = threadIdx.x;
    s[t] = in[blockIdx.x * blockDim.x + t];
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (t < stride) s[t] += s[t + stride];
        __syncthreads();  // FIX (outside the if, so every thread reaches it)
    }
    if (t == 0) partial[blockIdx.x] = s[0];
}
