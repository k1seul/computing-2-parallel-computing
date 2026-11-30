// ex00 — Thread indexing (reference solution)
#include <cuda_runtime.h>

__global__ void record_ids(int* block_ids, int* thread_ids, int* global_ids) {
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    block_ids[gid] = blockIdx.x;
    thread_ids[gid] = threadIdx.x;
    global_ids[gid] = gid;
}

int num_blocks(int n, int block_size) {
    // (n + b - 1) / b rounds up without floating point.
    return (n + block_size - 1) / block_size;
}

__global__ void record_2d(int* out, int width) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;  // column
    int y = blockIdx.y * blockDim.y + threadIdx.y;  // row
    out[y * width + x] = y * 1000 + x;
}
