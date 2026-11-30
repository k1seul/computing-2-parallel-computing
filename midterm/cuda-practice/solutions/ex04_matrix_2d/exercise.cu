// ex04 — 2D grids (reference solution)
#include <cuda_runtime.h>

__global__ void matrix_add_kernel(const float* A, const float* B, float* C,
                                  int rows, int cols) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < rows && col < cols) {
        int idx = row * cols + col;  // row-major
        C[idx] = A[idx] + B[idx];
    }
}

void launch_matrix_add(const float* dA, const float* dB, float* dC, int rows,
                       int cols) {
    dim3 block(16, 16);
    // grid.x covers columns, grid.y covers rows
    dim3 grid((cols + block.x - 1) / block.x, (rows + block.y - 1) / block.y);
    matrix_add_kernel<<<grid, block>>>(dA, dB, dC, rows, cols);
}

__global__ void rgb_to_gray(const unsigned char* rgb, unsigned char* gray,
                            int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < width && y < height) {
        int p = y * width + x;
        float r = rgb[3 * p], g = rgb[3 * p + 1], b = rgb[3 * p + 2];
        gray[p] = (unsigned char)(0.21f * r + 0.72f * g + 0.07f * b);
    }
}
