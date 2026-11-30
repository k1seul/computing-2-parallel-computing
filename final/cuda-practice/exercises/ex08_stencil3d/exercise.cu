// ex08 — 3D 7-point stencil: basic and shared-memory tiled           ★☆☆
//
// Lecture : "Parallel Patterns (Convolution and Stencil)"
//           slides "Stencil (7-point, 3D)", "Parallel Stencil (3D)",
//           "Shared Memory Tiling" (two slides: the OP/B numbers and the kernel)
// Hints   : exercises/ex08_stencil3d/README.md  (3 levels per part, open one at a time)
// Check   : ./check.sh 08          (and ./check.sh -r 08 for racecheck)
//
// What we compute on an N x N x N grid (i = z = plane, j = y = row, k = x = column):
//
//     out[i][j][k] = c0*in[i][j][k]
//                  + c1*in[i][j][k-1] + c2*in[i][j][k+1]      (x neighbours)
//                  + c3*in[i][j-1][k] + c4*in[i][j+1][k]      (y neighbours)
//                  + c5*in[i-1][j][k] + c6*in[i+1][j][k]      (z neighbours)
//
// ONLY for interior points 1 <= i, j, k <= N-2. Boundary points of `out` must
// not be written at all (the test fills `out` with a sentinel and checks it).
// The arrays are flat: in[i][j][k] is in[i*N*N + j*N + k].
//
// Fill in every block marked TODO. Everything else is already done for you.

#include <cuda_runtime.h>

#pragma nv_diag_suppress 550  // silence "set but never used" while the TODOs are empty

#define OUT_TILE_DIM 6                   // Part B: outputs per block per dimension
#define IN_TILE_DIM (OUT_TILE_DIM + 2)   // Part B: input tile = output tile + 1 halo point per side

// The seven coefficients, in constant memory (every thread reads the same c0..c6).
// The lecture's code uses them as c0 .. c6 without declaring them; here they are
// declared and uploaded for you.
__constant__ float c0, c1, c2, c3, c4, c5, c6;

// Given: copies h_c[0..6] into c0..c6. The test calls it before each launch.
void upload_coeffs(const float* h_c) {
    cudaMemcpyToSymbol(c0, &h_c[0], sizeof(float));
    cudaMemcpyToSymbol(c1, &h_c[1], sizeof(float));
    cudaMemcpyToSymbol(c2, &h_c[2], sizeof(float));
    cudaMemcpyToSymbol(c3, &h_c[3], sizeof(float));
    cudaMemcpyToSymbol(c4, &h_c[4], sizeof(float));
    cudaMemcpyToSymbol(c5, &h_c[5], sizeof(float));
    cudaMemcpyToSymbol(c6, &h_c[6], sizeof(float));
}

// ---------------------------------------------------------------------------
// Part A: basic kernel (slide "Parallel Stencil (3D)"). One thread per grid
// point, reads `in` straight from global memory.
// The test launches it with 32 x 4 x 4 threads per block and enough blocks to
// cover N in x, y and z.
//
// (The slide uses `unsigned int`. We use `int` everywhere so that the tiled
//  kernel in Part B can use index -1 for the halo without surprises.)
// ---------------------------------------------------------------------------
__global__ void stencil_basic(const float* in, float* out, int N) {
    // STEP 1: grid point of this thread.  z -> i,  y -> j,  x -> k
    int i = blockIdx.z * blockDim.z + threadIdx.z;
    int j = 0;  // TODO
    int k = 0;  // TODO

    // STEP 2: only interior points: 1 <= i < N-1, same for j and k.
    // STEP 3: the 7-point formula from the header, with every in[a][b][c]
    //         written as in[a*N*N + b*N + c] and the result stored in
    //         out[i*N*N + j*N + k].
    // TODO: if (...) { out[...] = c0 * in[...] + ...; }
    (void)in;
    (void)out;
    (void)N;
    (void)i;
    (void)j;
    (void)k;
}

// ---------------------------------------------------------------------------
// Part B: shared-memory tiled kernel (slide "Shared Memory Tiling", PMPP Fig 8.8).
//
//   block = IN_TILE_DIM^3 = 8 x 8 x 8 = 512 threads, one per INPUT point of the tile
//   grid  = ceil(N / OUT_TILE_DIM) blocks per dimension (one per OUTPUT tile)
//
//   Thread (tx, ty, tz) of block (bx, by, bz) loads input point
//       i = bz * OUT_TILE_DIM + tz - 1     (the "- 1" is the halo on the low side)
//       j = by * OUT_TILE_DIM + ty - 1
//       k = bx * OUT_TILE_DIM + tx - 1
//   and only the inner 6 x 6 x 6 threads (1 <= tx, ty, tz <= 6) compute an output.
// ---------------------------------------------------------------------------
__global__ void stencil_tiled(const float* in, float* out, int N) {
    __shared__ float in_s[IN_TILE_DIM][IN_TILE_DIM][IN_TILE_DIM];
    int tz = threadIdx.z, ty = threadIdx.y, tx = threadIdx.x;

    // STEP 1: the input point this thread loads (use OUT_TILE_DIM, not blockDim!).
    int i = blockIdx.z * OUT_TILE_DIM + tz - 1;
    int j = 0;  // TODO
    int k = 0;  // TODO

    // STEP 2: if 0 <= i, j, k < N, copy in[i*N*N + j*N + k] into in_s[tz][ty][tx].
    //         (Points outside the grid are never used by an interior output, so
    //          they do not need a value.)
    // TODO

    // STEP 3: wait until the whole input tile is in shared memory.
    // TODO

    // STEP 4: compute only if BOTH are true:
    //   (a) (i, j, k) is an interior grid point: 1 <= i, j, k < N-1
    //   (b) the thread is not on the halo of the tile: 1 <= tz, ty, tx < IN_TILE_DIM-1
    bool compute = false;  // TODO: (a) && (b)

    if (compute) {  // given: the same formula as Part A, reading the shared tile
        out[i * N * N + j * N + k] = c0 * in_s[tz][ty][tx]
                                   + c1 * in_s[tz][ty][tx - 1]
                                   + c2 * in_s[tz][ty][tx + 1]
                                   + c3 * in_s[tz][ty - 1][tx]
                                   + c4 * in_s[tz][ty + 1][tx]
                                   + c5 * in_s[tz - 1][ty][tx]
                                   + c6 * in_s[tz + 1][ty][tx];
    }
}

// Part B (host side): choose the launch configuration for stencil_tiled.
void launch_stencil_tiled(const float* d_in, float* d_out, int N) {
    dim3 block(0, 0, 0);  // TODO: IN_TILE_DIM threads in x, y and z
    dim3 grid(0, 0, 0);   // TODO: ceil(N / OUT_TILE_DIM) blocks in x, y and z
    if (block.x == 0 || grid.x == 0) return;  // stub guard, harmless once filled in
    stencil_tiled<<<grid, block>>>(d_in, d_out, N);
}

// ---------------------------------------------------------------------------
// Part C: the lecture's arithmetic-intensity numbers (host code, plain arithmetic).
//
// op_per_byte_bound(points): a stencil (or convolution) with `points` input
//   points does one multiply and one add per point, so 2 * points operations per
//   output. If every input value is loaded only once (perfect shared-memory
//   reuse), each output costs one 4-byte float load. Upper bound in OP/B:
//       2 * points / 4        (19-point stencil -> 38/4 = 9.5; 7x7x7 conv -> 171.5)
//
// tile_load_ratio_3d(out_tile_dim): input points a 3D tile loads per output it
//   computes, for a 7-point stencil (halo of 1 on each side):
//       (out_tile_dim + 2)^3 / out_tile_dim^3       (6 -> 512 / 216 = 2.37)
// ---------------------------------------------------------------------------
double op_per_byte_bound(int points) {
    (void)points;
    return 0.0;  // TODO
}

double tile_load_ratio_3d(int out_tile_dim) {
    (void)out_tile_dim;
    return 0.0;  // TODO
}
