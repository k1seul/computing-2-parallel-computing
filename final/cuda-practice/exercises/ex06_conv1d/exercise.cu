// ex06 — 1D convolution: constant memory and input tiling          ★★☆
//
// Lecture : "Parallel Patterns (Convolution and Stencil)"
//           slides "A Basic 1D CUDA Kernel", "How to Use Constant Memory",
//           "Two Design Options", "All Threads Participate in Loading Input
//           Tiles", "Bandwidth Analysis: In General for 1D"
// Hints   : exercises/ex06_conv1d/README.md  (3 levels per part, open one at a time)
// Check   : ./check.sh 06          (and ./check.sh -r 06 for racecheck)
//
// What we compute (mask_width W is odd, r = W / 2):
//
//     P[i] = N[i-r]*M[0] + N[i-r+1]*M[1] + ... + N[i+r]*M[W-1]
//
// N[k] with k < 0 or k >= width is a "ghost cell" and counts as 0.
//
// Fill in every block marked TODO. Everything else is already done for you.

#include <cuda_runtime.h>

#pragma nv_diag_suppress 550  // silence "set but never used" while the TODOs are empty

#define MAX_MASK_WIDTH 15  // largest mask the tests use
#define TILE 256           // Part B: output elements computed per block

// The mask lives in CONSTANT memory. It is a global variable (outside any
// function), it is not passed to the kernel, and the kernel only reads it.
// All threads of a warp read the same M[j] at the same time -> broadcast.
__constant__ float M[MAX_MASK_WIDTH];

// ---------------------------------------------------------------------------
// Part A1: copy the mask from the host into the constant-memory array M.
// ---------------------------------------------------------------------------
void upload_mask(const float* h_mask, int mask_width) {
    // TODO: one line, cudaMemcpyToSymbol(destination symbol, source, bytes)
    (void)h_mask;
    (void)mask_width;
}

// ---------------------------------------------------------------------------
// Part A2: basic kernel. One thread per OUTPUT element, reads N directly from
// global memory. Launched by the test with 256 threads per block and
// ceil(width / 256) blocks.
// ---------------------------------------------------------------------------
__global__ void conv1d_basic(const float* N, float* P, int mask_width, int width) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    // STEP 1: threads past the end of the array must not write anything.
    //         (The lecture slide forgets this check. The test catches it.)
    // TODO

    // STEP 2: where does this thread's window start?
    int n_start_point = 0;  // TODO: i - (mask_width / 2)

    // STEP 3: walk the mask. Skip ghost cells.
    float pvalue = 0.0f;
    for (int j = 0; j < mask_width; j++) {
        // TODO: if (n_start_point + j) is inside [0, width):
        //           pvalue += N[n_start_point + j] * M[j];
    }

    // STEP 4: write the result.
    // TODO: P[i] = pvalue;
    (void)n_start_point;
    (void)pvalue;
    (void)i;
}

// ---------------------------------------------------------------------------
// Part B: tiled kernel, lecture "Design 2" (block size == INPUT tile size).
//
//   blockDim.x = TILE + mask_width - 1  -> one thread per input element of the tile
//   gridDim.x  = ceil(width / TILE)     -> one block per OUTPUT tile of TILE elements
//
//   Every thread loads ONE input element into shared memory.
//   Only the first TILE threads compute an output.
//
//   Block b, thread tx:
//     index_output = b * TILE + tx                (output this thread may write)
//     index_input  = index_output - mask_width/2  (input this thread loads)
//   Thread tx computes P[index_output] from Ns[tx], Ns[tx+1], ..., Ns[tx+W-1].
// ---------------------------------------------------------------------------
__global__ void conv1d_tiled(const float* N, float* P, int mask_width, int width) {
    __shared__ float Ns[TILE + MAX_MASK_WIDTH - 1];
    int tx = threadIdx.x;

    // STEP 1: output and input index of this thread.
    //         Careful: use TILE, not blockDim.x. Neighbouring blocks overlap
    //         by mask_width - 1 input elements, so block b starts its OUTPUT
    //         at b * TILE.
    int index_output = 0;  // TODO
    int index_input = 0;   // TODO

    // STEP 2: every thread loads one element (0.0f for a ghost cell).
    // TODO: Ns[tx] = (index_input inside [0, width)) ? N[index_input] : 0.0f;

    // STEP 3: wait until the whole tile is in shared memory.
    // TODO

    // STEP 4: only threads tx < TILE whose index_output < width compute.
    // TODO: float output = 0; for j: output += M[j] * Ns[tx + j]; P[index_output] = output;
    (void)Ns;
    (void)tx;
    (void)index_output;
    (void)index_input;
}

// Part B (host side): choose the launch configuration for conv1d_tiled.
void launch_conv1d_tiled(const float* d_N, float* d_P, int mask_width, int width) {
    int threads = 0;  // TODO: input tile size  = TILE + mask_width - 1
    int blocks = 0;   // TODO: number of output tiles = ceil(width / TILE)
    if (threads == 0 || blocks == 0) return;  // stub guard, harmless once filled in
    conv1d_tiled<<<blocks, threads>>>(d_N, d_P, mask_width, width);
}

// ---------------------------------------------------------------------------
// Part C: the lecture's bandwidth-reduction ratio for 1D tiling (host code).
//   global-memory reads the basic kernel does per tile : tile * mask_width
//   elements the tiled kernel loads per tile           : tile + mask_width - 1
//   ratio = first / second        (e.g. tile = 8, mask_width = 5 -> 40/12 = 3.33)
// ---------------------------------------------------------------------------
double bandwidth_reduction_1d(int tile, int mask_width) {
    (void)tile;
    (void)mask_width;
    return 0.0;  // TODO
}
