// ex00 — Thread indexing
//
// Goal: understand blockIdx / blockDim / threadIdx / gridDim and how they
// combine into a unique global thread index.
//
// Read first: docs/01_cuda_programming_model.md (sections 3–4)
// Build & check:  ./check.sh 00

#include <cuda_runtime.h>

// ---------------------------------------------------------------------------
// Part A: every thread records who it is.
//
// The grid is 1D. For each thread, write into position `gid` (its global index):
//   block_ids[gid]  = the block index of this thread
//   thread_ids[gid] = the thread index inside its block
//   global_ids[gid] = gid itself
// The test launches exactly enough threads (no out-of-range threads), with
// several different block sizes — do NOT hard-code the block size.
// ---------------------------------------------------------------------------
__global__ void record_ids(int* block_ids, int* thread_ids, int* global_ids) {
    // TODO: compute the global index and write the three values.
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    block_ids[index] = blockIdx.x;
    thread_ids[index] = threadIdx.x;
    global_ids[index] = index;

    return;
}

// ---------------------------------------------------------------------------
// Part B: how many blocks do we need?
//
// Return the smallest number of blocks of `block_size` threads that covers
// `n` elements (ceiling division, using integer arithmetic only).
//   num_blocks(1000, 256) == 4,   num_blocks(1024, 256) == 4,
//   num_blocks(1, 256) == 1
// ---------------------------------------------------------------------------
int num_blocks(int n, int block_size) {
    // TODO
    return (n + block_size - 1) / block_size;
}

// ---------------------------------------------------------------------------
// Part C: 2D grid of 2D blocks.
//
// The launch is  dim3 block(bx, by); dim3 grid(gx, gy);  and exactly covers
// a width x height image (width = gx*bx, height = gy*by).
// Each thread computes its column (x) and row (y) and writes
//   out[y * width + x] = y * 1000 + x
// `width` is passed in, but you could also derive it from gridDim/blockDim.
// ---------------------------------------------------------------------------
__global__ void record_2d(int* out, int width) {
    // TODO
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    out[y * width + x] = y * 1000 + x;

    return;
}
