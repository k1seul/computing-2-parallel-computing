// ex01 — Vector addition (reference solution)
#include <cuda_runtime.h>

__global__ void vector_add_kernel(const float* a, const float* b, float* c,
                                  int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)  // the last block may have threads past the end
        c[i] = a[i] + b[i];
}

void vector_add_gpu(const float* h_a, const float* h_b, float* h_c, int n) {
    size_t bytes = (size_t)n * sizeof(float);
    float *d_a = nullptr, *d_b = nullptr, *d_c = nullptr;

    CUDA_CHECK(cudaMalloc(&d_a, bytes));
    CUDA_CHECK(cudaMalloc(&d_b, bytes));
    CUDA_CHECK(cudaMalloc(&d_c, bytes));

    CUDA_CHECK(cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b, bytes, cudaMemcpyHostToDevice));

    const int threads = 256;
    const int blocks = (n + threads - 1) / threads;
    vector_add_kernel<<<blocks, threads>>>(d_a, d_b, d_c, n);
    CUDA_CHECK(cudaGetLastError());

    // cudaMemcpy waits for the kernel (same default stream) before copying.
    CUDA_CHECK(cudaMemcpy(h_c, d_c, bytes, cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_c));
}
