// ex02 — Grid-stride loops and Unified Memory (reference solution)
#include <cuda_runtime.h>

#include <cstring>

__global__ void saxpy_grid_stride(int n, float a, const float* x, float* y) {
    int stride = blockDim.x * gridDim.x;  // total threads in the grid
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
        y[i] = a * x[i] + y[i];
}

void saxpy_unified(int n, float a, const float* h_x, float* h_y) {
    size_t bytes = (size_t)n * sizeof(float);
    float *x = nullptr, *y = nullptr;
    CUDA_CHECK(cudaMallocManaged(&x, bytes));
    CUDA_CHECK(cudaMallocManaged(&y, bytes));

    // Managed memory is directly accessible from the CPU.
    std::memcpy(x, h_x, bytes);
    std::memcpy(y, h_y, bytes);

    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    if (blocks > 1024) blocks = 1024;  // grid-stride loop covers the rest
    saxpy_grid_stride<<<blocks, threads>>>(n, a, x, y);
    CUDA_CHECK(cudaGetLastError());

    // The launch is asynchronous: without this the CPU could read y before
    // the GPU has finished writing it.
    CUDA_CHECK(cudaDeviceSynchronize());

    std::memcpy(h_y, y, bytes);
    CUDA_CHECK(cudaFree(x));
    CUDA_CHECK(cudaFree(y));
}
