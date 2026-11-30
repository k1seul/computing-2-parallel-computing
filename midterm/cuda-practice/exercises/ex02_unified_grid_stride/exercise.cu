// ex02 — Grid-stride loops and Unified Memory
//
// Goal:
//   * write a kernel that is correct for ANY grid size (grid-stride loop)
//   * use cudaMallocManaged and understand why cudaDeviceSynchronize() is
//     mandatory before the CPU reads the result
//
// Read first: docs/01_cuda_programming_model.md (sections 6–7)
// Build & check:  ./check.sh 02

#include <cuda_runtime.h>

// ---------------------------------------------------------------------------
// Part A: y[i] = a * x[i] + y[i]   (SAXPY) for 0 <= i < n
//
// The test launches this with a FIXED small grid (e.g. 8 blocks x 128 threads)
// on arrays with millions of elements, so "one thread per element" is not
// enough: each thread must loop with a stride of (total threads in the grid).
// ---------------------------------------------------------------------------
__global__ void saxpy_grid_stride(int n, float a, const float* x, float* y) {
    // TODO: start at the global index, step by blockDim.x * gridDim.x
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;

    for (int i = gid; i < n; i += stride){
      y[i] = a * x[i] + y[i];
    }

    return;
}

// ---------------------------------------------------------------------------
// Part B: same computation, but with Unified Memory.
//
// h_x and h_y are ordinary host arrays. Inside this function:
//   1. allocate managed buffers x, y with cudaMallocManaged
//   2. fill them ON THE CPU (plain loop or memcpy — no cudaMemcpy needed)
//   3. launch saxpy_grid_stride with any grid you like
//   4. wait for the GPU  (what happens if you forget? try it!)
//   5. copy y back into h_y on the CPU, then cudaFree both buffers
// ---------------------------------------------------------------------------
void saxpy_unified(int n, float a, const float* h_x, float* h_y) {
    // TODO
    float *x;
    float *y;

    cudaMallocManaged(&x, n * sizeof(float));
    cudaMallocManaged(&y, n * sizeof(float));

    memcpy(x, h_x, n * sizeof(float));
    memcpy(y, h_y, n * sizeof(float));

    saxpy_grid_stride<<<256, 256>>>(n, a, x, y);
    cudaDeviceSynchronize();
    cudaMemcpy(h_y, y, n * sizeof(float), cudaMemcpyDeviceToHost);
    cudaFree(x);
    cudaFree(y);
}
