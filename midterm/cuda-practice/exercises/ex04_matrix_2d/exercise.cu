// ex04 — 2D grids: matrix addition and RGB -> grayscale
//
// Goal: use dim3 grids/blocks, map (x, y) to (column, row), handle both
// dimensions' boundaries, and access row-major data correctly.
//
// Read first: docs/00_c_and_memory_refresher.md (row-major layout),
//             docs/01_cuda_programming_model.md (section 4: 2D indexing)
// Build & check:  ./check.sh 04
//
// Convention used everywhere in this repo:
//   x  <->  column  (fastest-varying, contiguous in memory)
//   y  <->  row
//   element (row, col) of a rows x cols matrix lives at  row * cols + col

#include <cuda_runtime.h>

// ---------------------------------------------------------------------------
// Part A: C = A + B for rows x cols matrices (device pointers).
// ---------------------------------------------------------------------------
__global__ void matrix_add_kernel(const float* A, const float* B, float* C,
                                  int rows, int cols) {
    // TODO
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;

    int index = cols * row + col;

    if (index < rows * cols)
      C[index] = A[index] + B[index];

    return;
}

// Launch matrix_add_kernel with 16 x 16 thread blocks and a grid that covers
// the whole matrix (rows and cols are NOT multiples of 16).
void launch_matrix_add(const float* dA, const float* dB, float* dC, int rows,
                       int cols) {
    // TODO: dim3 block(...); dim3 grid(...); kernel<<<grid, block>>>(...);
    dim3 block(16, 16);
    dim3 grid((rows + 15) / 16, (cols + 15) / 16);
    matrix_add_kernel<<<grid, block>>>(dA, dB, dC, rows, cols);

    return;
}

// ---------------------------------------------------------------------------
// Part B: RGB image -> grayscale.
// `rgb` holds width*height pixels, 3 bytes each, interleaved: R,G,B,R,G,B,...
// gray[pixel] = (unsigned char)(0.21f*R + 0.72f*G + 0.07f*B)
// Launch is done by the test with 32 x 8 blocks and a covering grid.
// ---------------------------------------------------------------------------
__global__ void rgb_to_gray(const unsigned char* rgb, unsigned char* gray,
                            int width, int height) {
    // TODO
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;

    int index = row * height + col;
    int rgb_index = row * height * 3 + col * 3;

    if (index < width * height)
      gray[index] = (unsigned char)(0.21f * rgb[rgb_index] + 0.72f * rgb[rgb_index + 1] + 0.07f * rgb[rgb_index + 2]);

    return;
}
