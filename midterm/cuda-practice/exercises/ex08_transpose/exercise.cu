// ex08 — Matrix transpose: coalescing, shared memory, bank conflicts
//
// Goal: see why a naive transpose has uncoalesced writes, fix it with a
// shared-memory tile, then remove shared-memory bank conflicts with padding.
// Also fix the BlockTranspose kernel from practice-midterm Q5.
//
// Read first: docs/03_memory_hierarchy.md (sections 3, 4, 6)
// Build & check:  ./check.sh 08        (try ./check.sh -r 08 for racecheck)
//
// `in` is rows x cols (row-major); `out` is cols x rows:
//   out[c * rows + r] = in[r * cols + c]

#include <cuda_runtime.h>

#define TILE 32

// ---------------------------------------------------------------------------
// Part A: naive. One thread per element; x -> column of `in`, y -> row.
// Launched with dim3 block(TILE, TILE), grid covering `in` (cols x rows).
// Reads are coalesced; writes are strided by `rows`.
// ---------------------------------------------------------------------------
__global__ void transpose_naive(const float* in, float* out, int rows, int cols) {
    // TODO
}

// ---------------------------------------------------------------------------
// Part B: shared-memory tile. Same launch as Part A.
//   1. read a TILE x TILE tile of `in` (coalesced) into shared memory
//   2. __syncthreads()
//   3. write the tile to `out` so that consecutive threadIdx.x write
//      consecutive addresses of `out` (coalesced), reading the tile
//      "column-wise":  tile[threadIdx.x][threadIdx.y]
//   Pad the tile as  __shared__ float tile[TILE][TILE + 1];  to avoid
//   32-way bank conflicts on the column-wise read (Part D explains why).
// Handle rows/cols that are not multiples of TILE.
// ---------------------------------------------------------------------------
__global__ void transpose_shared(const float* in, float* out, int rows, int cols) {
    // TODO
}

// ---------------------------------------------------------------------------
// Part C: practice-midterm Q5. This kernel transposes each BLOCK_WIDTH x
// BLOCK_WIDTH tile of A IN PLACE (tiles stay where they are). It is buggy:
// for most block sizes threads read blockA[x][y] before another thread has
// written it. Fix it (minimal change!).
//   dim3 blockDim(BLOCK_WIDTH, BLOCK_WIDTH);
//   dim3 gridDim(A_width / blockDim.x, A_height / blockDim.y);
// ---------------------------------------------------------------------------
#define BLOCK_WIDTH 16

__global__ void block_transpose(float* A_elements, int A_width, int A_height) {
    __shared__ float blockA[BLOCK_WIDTH][BLOCK_WIDTH];
    int baseIdx = blockIdx.x * BLOCK_WIDTH + threadIdx.x;
    baseIdx += (blockIdx.y * BLOCK_WIDTH + threadIdx.y) * A_width;
    blockA[threadIdx.y][threadIdx.x] = A_elements[baseIdx];
    // TODO: fix the bug
    A_elements[baseIdx] = blockA[threadIdx.x][threadIdx.y];
}

// ---------------------------------------------------------------------------
// Part D: bank-conflict arithmetic.
// Shared memory has 32 banks of 4-byte words; word w lives in bank w % 32.
// A tile is declared  __shared__ float tile[32][W];  and the 32 threads of a
// warp read a column: thread t reads tile[t][0].
// Return the conflict degree = the maximum number of threads that hit the
// same bank (1 = conflict-free, 32 = fully serialised).
//   W = 32 -> 32,   W = 33 -> 1
// ---------------------------------------------------------------------------
int column_read_conflict_degree(int W) {
    return -1;  // TODO (simulate it with a loop, or find the closed form)
}
