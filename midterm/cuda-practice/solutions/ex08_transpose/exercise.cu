// ex08 — Matrix transpose (reference solution)
#include <cuda_runtime.h>

#define TILE 32

__global__ void transpose_naive(const float* in, float* out, int rows, int cols) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int r = blockIdx.y * blockDim.y + threadIdx.y;
    if (r < rows && c < cols)
        out[c * rows + r] = in[r * cols + c];  // write stride = rows floats
}

__global__ void transpose_shared(const float* in, float* out, int rows, int cols) {
    __shared__ float tile[TILE][TILE + 1];  // +1 column: no bank conflicts

    // Coalesced read: threadIdx.x walks along a row of `in`.
    int c = blockIdx.x * TILE + threadIdx.x;
    int r = blockIdx.y * TILE + threadIdx.y;
    if (r < rows && c < cols) tile[threadIdx.y][threadIdx.x] = in[r * cols + c];

    __syncthreads();

    // The output tile sits at block (blockIdx.y, blockIdx.x) of `out`.
    // threadIdx.x now walks along a row of `out` -> coalesced write.
    int oc = blockIdx.y * TILE + threadIdx.x;  // column in out (< rows)
    int orow = blockIdx.x * TILE + threadIdx.y;  // row in out (< cols)
    if (orow < cols && oc < rows)
        out[orow * rows + oc] = tile[threadIdx.x][threadIdx.y];
}

#define BLOCK_WIDTH 16

__global__ void block_transpose(float* A_elements, int A_width, int A_height) {
    __shared__ float blockA[BLOCK_WIDTH][BLOCK_WIDTH];
    int baseIdx = blockIdx.x * BLOCK_WIDTH + threadIdx.x;
    baseIdx += (blockIdx.y * BLOCK_WIDTH + threadIdx.y) * A_width;
    blockA[threadIdx.y][threadIdx.x] = A_elements[baseIdx];
    // Fix: wait until the whole tile is in shared memory before any thread
    // reads an element written by a different thread.
    __syncthreads();
    A_elements[baseIdx] = blockA[threadIdx.x][threadIdx.y];
}

int column_read_conflict_degree(int W) {
    // Thread t reads word t*W -> bank (t*W) % 32. Count the busiest bank.
    int count[32] = {0};
    int worst = 0;
    for (int t = 0; t < 32; ++t) {
        int b = (t * W) % 32;
        if (++count[b] > worst) worst = count[b];
    }
    return worst;  // closed form: gcd(W, 32)
}
