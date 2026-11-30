// ex05 — 1D stencil with shared memory (reference solution)
#include <cuda_runtime.h>

#define RADIUS 3
#define BLOCK_SIZE 128

__global__ void stencil_global(const int* in, int* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;  // fine here: no barrier in this kernel
    int sum = 0;
    for (int o = -RADIUS; o <= RADIUS; ++o) {
        int j = i + o;
        if (j >= 0 && j < n) sum += in[j];
    }
    out[i] = sum;
}

__global__ void stencil_shared(const int* in, int* out, int n) {
    __shared__ int temp[BLOCK_SIZE + 2 * RADIUS];
    int gindex = blockIdx.x * blockDim.x + threadIdx.x;
    int lindex = threadIdx.x + RADIUS;

    // Centre element (0 if past the end)
    temp[lindex] = (gindex < n) ? in[gindex] : 0;

    // Halo: the first RADIUS threads load RADIUS extra cells on each side.
    if (threadIdx.x < RADIUS) {
        int left = gindex - RADIUS;
        int right = gindex + BLOCK_SIZE;
        temp[lindex - RADIUS] = (left >= 0 && left < n) ? in[left] : 0;
        temp[lindex + BLOCK_SIZE] = (right < n) ? in[right] : 0;
    }

    // Every thread must see the values written by the others (incl. halo)
    // before reading its neighbours.
    __syncthreads();

    if (gindex < n) {
        int sum = 0;
        for (int o = -RADIUS; o <= RADIUS; ++o) sum += temp[lindex + o];
        out[gindex] = sum;
    }
}
