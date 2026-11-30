// ex01 — Vector addition: the full host <-> device workflow
//
// Goal: write the classic 5-step CUDA program yourself:
//   1. cudaMalloc device buffers
//   2. cudaMemcpy host -> device
//   3. launch the kernel with enough blocks
//   4. cudaMemcpy device -> host
//   5. cudaFree
//
// Read first: docs/01_cuda_programming_model.md (sections 2, 5, 6)
// Build & check:  ./check.sh 01

#include <cuda_runtime.h>

// c[i] = a[i] + b[i] for 0 <= i < n.
// n is NOT necessarily a multiple of the block size: guard against
// out-of-range threads.
__global__ void vector_add_kernel(const float* a, const float* b, float* c,
                                  int n) {
    // TODO
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid < 0 || gid >= n){
      return;
    }

    c[gid] = a[gid] + b[gid];

    return;
}

// h_a, h_b, h_c are HOST pointers (ordinary malloc'd / std::vector memory).
// Do everything on the GPU and leave the result in h_c.
// Use 256 threads per block. Check every CUDA call with CUDA_CHECK(...)
// (defined in common/harness.cuh, already included by the test).
void vector_add_gpu(const float* h_a, const float* h_b, float* h_c, int n) {
    size_t bytes = (size_t)n * sizeof(float);
    float *d_a = nullptr, *d_b = nullptr, *d_c = nullptr;

    // TODO 1: allocate d_a, d_b, d_c on the device
    cudaMalloc(&d_a, bytes);
    cudaMalloc(&d_b, bytes);
    cudaMalloc(&d_c, bytes);

    // TODO 2: copy inputs to the device
    cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_c, h_c, bytes, cudaMemcpyHostToDevice);

    // TODO 3: launch vector_add_kernel with ceil(n / 256) blocks of 256 threads
    //         then check for launch errors with CUDA_CHECK(cudaGetLastError())
    vector_add_kernel<<<(n + 255) / 256, 256>>>(d_a, d_b, d_c, n);
    CUDA_CHECK(cudaGetLastError());

    // TODO 4: copy the result back into h_c
    cudaMemcpy(h_c, d_c, bytes, cudaMemcpyDeviceToHost);

    // TODO 5: free device memory
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);

    (void)bytes; (void)d_a; (void)d_b; (void)d_c;  // remove once used
}
