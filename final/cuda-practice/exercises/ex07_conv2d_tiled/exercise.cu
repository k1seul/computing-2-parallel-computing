// ex07 — 2D convolution: constant-memory mask, input tiling, pitch   ★★☆
//
// Lecture : "Parallel Patterns (Convolution and Stencil)"
//           slides "2D Convolution", "Padding 2D Image Matrix", "Row-Major Layout
//           with Pitch", "High-Level Tiling Strategy", "Shifting from Output
//           Coordinates to Input Coordinates", "Taking Care of Boundaries",
//           "Some Threads Do Not Write Output", "Bandwidth Analysis: In General for 2D"
// Hints   : exercises/ex07_conv2d_tiled/README.md  (3 levels per part, open one at a time)
// Check   : ./check.sh 07          (and ./check.sh -r 07 for racecheck)
//
// What we compute (mask_width W is odd, r = W / 2), for every pixel (row, col):
//
//     P[row][col] = sum over i, j in [0, W) of  N[row - r + i][col - r + j] * M[i][j]
//
// N outside the image is a ghost cell and counts as 0. Images are row-major:
// N[row][col] is N[row * width + col]   (Part D: N[row * pitch + col]).
//
// This is ex06 (1D) with one more dimension. Fill in every block marked TODO.

#include <cuda_runtime.h>

#include "harness.cuh"  // CUDA_CHECK, CUDA_CHECK_KERNEL (used by the Part D host code)

#pragma nv_diag_suppress 550  // silence "set but never used" while the TODOs are empty

#define MAX_MASK_WIDTH 7  // largest mask the tests use (they use 1, 3, 5, 7)
#define TILE_SIZE 16      // Part B: each block computes a TILE_SIZE x TILE_SIZE output tile

// The 2D mask lives in CONSTANT memory, as in ex06. Note the row length:
// M[i][j] is element i * MAX_MASK_WIDTH + j of this array, NOT i * mask_width + j.
__constant__ float M[MAX_MASK_WIDTH][MAX_MASK_WIDTH];

// ---------------------------------------------------------------------------
// Part A1: copy the host mask into M.
//
//   h_mask is a packed mask_width x mask_width array: h_mask[i * mask_width + j].
//   M has rows of MAX_MASK_WIDTH floats. A single cudaMemcpyToSymbol of
//   mask_width * mask_width floats would put row 1 of the mask into the end of
//   row 0 of M (wrong for every mask_width > 1). So: first copy into a host
//   array with the same shape as M, then upload that whole array.
// ---------------------------------------------------------------------------
void upload_mask(const float* h_mask, int mask_width) {
    float padded[MAX_MASK_WIDTH][MAX_MASK_WIDTH] = {};  // all zeros

    // STEP 1: for i, j < mask_width:  padded[i][j] = h_mask[i * mask_width + j];
    // TODO

    // STEP 2: cudaMemcpyToSymbol(destination symbol, source, bytes)  (bytes = sizeof(padded))
    // TODO
    (void)h_mask;
    (void)mask_width;
    (void)padded;
}

// ---------------------------------------------------------------------------
// Part A2: basic kernel. One thread per OUTPUT pixel, reads N from global memory.
// The test launches it with 16 x 16 threads per block and
// ceil(width / 16) x ceil(height / 16) blocks  (x = column, y = row).
// ---------------------------------------------------------------------------
__global__ void conv2d_basic(const float* N, float* P, int mask_width, int height, int width) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;  // x -> column
    int row = blockIdx.y * blockDim.y + threadIdx.y;  // y -> row

    // STEP 1: threads outside the image must not write anything.
    // TODO

    // STEP 2: top-left corner of this pixel's W x W input window.
    int row_start = 0;  // TODO: row - (mask_width / 2)
    int col_start = 0;  // TODO

    // STEP 3: walk the W x W mask. Skip ghost cells.
    float pvalue = 0.0f;
    for (int i = 0; i < mask_width; i++) {
        for (int j = 0; j < mask_width; j++) {
            // TODO: let r = row_start + i, c = col_start + j.
            //       If 0 <= r < height and 0 <= c < width:
            //           pvalue += N[r * width + c] * M[i][j];
        }
    }

    // STEP 4: write the result.
    // TODO: P[row * width + col] = pvalue;
    (void)row_start;
    (void)col_start;
    (void)pvalue;
    (void)row;
    (void)col;
}

// ---------------------------------------------------------------------------
// Part B: tiled kernel, lecture "High-Level Tiling Strategy" (block = INPUT tile).
//
//   I = TILE_SIZE + mask_width - 1   threads per dimension  (16 and 5 -> 20 x 20 = 400)
//   Every thread loads ONE input pixel into Ns[ty][tx].
//   Only threads with tx < TILE_SIZE and ty < TILE_SIZE compute an output.
//
//   Block (bx, by), thread (tx, ty):
//     row_o = by * TILE_SIZE + ty      col_o = bx * TILE_SIZE + tx   (output pixel)
//     row_i = row_o - mask_width / 2   col_i = col_o - mask_width / 2 (input pixel it loads)
//   Thread (tx, ty) computes P[row_o][col_o] from Ns[ty .. ty+W-1][tx .. tx+W-1].
//
//   The slides use a compile-time MASK_WIDTH. Here mask_width is a runtime
//   argument, so Ns is sized for the largest mask (MAX_MASK_WIDTH).
// ---------------------------------------------------------------------------
__global__ void conv2d_tiled(const float* N, float* P, int mask_width, int height, int width) {
    __shared__ float Ns[TILE_SIZE + MAX_MASK_WIDTH - 1][TILE_SIZE + MAX_MASK_WIDTH - 1];
    int tx = threadIdx.x;
    int ty = threadIdx.y;

    // STEP 1 (slide "Shifting from Output Coordinates to Input Coordinates").
    //         Use TILE_SIZE, not blockDim: neighbouring blocks overlap by
    //         mask_width - 1 input pixels, but their OUTPUT tiles start TILE_SIZE apart.
    int row_o = 0;  // TODO
    int col_o = 0;  // TODO
    int row_i = 0;  // TODO
    int col_i = 0;  // TODO

    // STEP 2 (slide "Taking Care of Boundaries"): every thread loads one value.
    //         Inside the image: N[row_i * width + col_i]. Outside: 0.0f (ghost cell).
    // TODO: Ns[ty][tx] = ...;

    // STEP 3: wait until the whole input tile is in shared memory.
    //         The slides do not show this barrier between the two code fragments,
    //         but without it a thread may read a neighbour's Ns entry too early.
    // TODO

    // STEP 4 (slide "Some Threads Do Not Write Output"):
    //   if (ty < TILE_SIZE && tx < TILE_SIZE && row_o < height && col_o < width) {
    //       output = sum over i, j < mask_width of M[i][j] * Ns[i + ty][j + tx];
    //       P[row_o * width + col_o] = output;
    //   }
    // TODO
    (void)Ns;
    (void)tx;
    (void)ty;
    (void)row_o;
    (void)col_o;
    (void)row_i;
    (void)col_i;
}

// Part B (host side): choose the launch configuration for conv2d_tiled.
void launch_conv2d_tiled(const float* d_N, float* d_P, int mask_width, int height, int width) {
    dim3 block(0, 0);  // TODO: I x I threads, I = TILE_SIZE + mask_width - 1
    dim3 grid(0, 0);   // TODO: one block per OUTPUT tile:
                       //       x = ceil(width / TILE_SIZE)  (columns), y = ceil(height / TILE_SIZE)  (rows)
    if (block.x == 0 || block.y == 0 || grid.x == 0 || grid.y == 0) return;  // stub guard
    conv2d_tiled<<<grid, block>>>(d_N, d_P, mask_width, height, width);
}

// ---------------------------------------------------------------------------
// Part C: the lecture's bandwidth-reduction ratio for 2D tiling (host code).
//   global-memory reads the basic kernel does per tile : TILE^2 * W^2
//   elements the tiled kernel loads per tile           : (TILE + W - 1)^2
//   ratio = first / second   (e.g. TILE 8, W 5 -> 64*25 / 144 = 1600 / 144 = 11.1)
// ---------------------------------------------------------------------------
double bandwidth_reduction_2d(int tile, int mask_width) {
    (void)tile;
    (void)mask_width;
    return 0.0;  // TODO
}

// ---------------------------------------------------------------------------
// Part D: pitched rows (slides "Padding 2D Image Matrix", "Row-Major Layout with Pitch").
//
//   cudaMallocPitch pads every row so the next row starts on an aligned address.
//   The distance between the starts of two rows is the PITCH, and pitch >= width:
//
//       N[row][col]  is  N[row * pitch + col]      (pitch counted in floats)
//
//   width is still the number of REAL pixels per row: the padding columns
//   [width, pitch) are not part of the image (they are not ghost cells either;
//   ghost cells are outside [0, width) and count as 0 as before).
// ---------------------------------------------------------------------------
__global__ void conv2d_basic_pitched(const float* N, float* P, int mask_width, int height,
                                     int width, int pitch) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    // TODO: the same code as your conv2d_basic (STEP 1 to 4), except that a row
    //       is `pitch` floats long in memory:
    //           read  N[r * pitch + c]
    //           write P[row * pitch + col]
    //       (P is also a pitched allocation with the same pitch.)
    (void)N;
    (void)P;
    (void)mask_width;
    (void)height;
    (void)width;
    (void)pitch;
    (void)row;
    (void)col;
}

// Part D (host side). Most of it is given: read it, then fill in the one TODO.
// h_N and h_P are ordinary packed host images (row length = width).
void conv2d_pitched(const float* h_N, float* h_P, int mask_width, int height, int width) {
    const size_t row_bytes = width * sizeof(float);  // real data per row
    float* d_N = nullptr;
    float* d_P = nullptr;
    size_t pitch_bytes = 0;  // filled in by cudaMallocPitch (same width -> same pitch)

    CUDA_CHECK(cudaMallocPitch((void**)&d_N, &pitch_bytes, row_bytes, height));
    CUDA_CHECK(cudaMallocPitch((void**)&d_P, &pitch_bytes, row_bytes, height));

    // cudaMemcpy2D(dst, dst_pitch_bytes, src, src_pitch_bytes, row_bytes, rows, kind):
    // the host image is packed (its pitch is row_bytes), the device one is padded.
    CUDA_CHECK(cudaMemcpy2D(d_N, pitch_bytes, h_N, row_bytes, row_bytes, height,
                            cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset2D(d_P, pitch_bytes, 0, row_bytes, height));

    // STEP 1: cudaMallocPitch returns the pitch in BYTES, but the kernel indexes a
    //         float* and needs the pitch in FLOATS.
    int pitch = 0;  // TODO

    if (pitch > 0) {  // stub guard, harmless once filled in
        dim3 block(16, 16);
        dim3 grid((width + 15) / 16, (height + 15) / 16);
        conv2d_basic_pitched<<<grid, block>>>(d_N, d_P, mask_width, height, width, pitch);
        CUDA_CHECK_KERNEL();
    }

    CUDA_CHECK(cudaMemcpy2D(h_P, row_bytes, d_P, pitch_bytes, row_bytes, height,
                            cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_N));
    CUDA_CHECK(cudaFree(d_P));
}
