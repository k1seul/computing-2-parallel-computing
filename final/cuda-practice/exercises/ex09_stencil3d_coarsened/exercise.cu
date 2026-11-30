// ex09 — 3D stencil: thread coarsening in z and register tiling       ★★★
//
// Lecture : "Parallel Patterns (Convolution and Stencil)"
//           slides "Thread Coarsening" (three slides) and "Register Tiling"
//           (PMPP Fig 8.10 and Fig 8.12)
// Hints   : exercises/ex09_stencil3d_coarsened/README.md  (3 levels per part)
// Check   : ./check.sh 09          and   ./check.sh -r 09   (racecheck: do run it!)
//
// Same stencil, same rules as ex08 (do ex08 first):
//
//     out[i][j][k] = c0*in[i][j][k]
//                  + c1*in[i][j][k-1] + c2*in[i][j][k+1]      (x neighbours, same plane)
//                  + c3*in[i][j-1][k] + c4*in[i][j+1][k]      (y neighbours, same plane)
//                  + c5*in[i-1][j][k] + c6*in[i+1][j][k]      (z neighbours: plane before / after)
//
// only for interior points 1 <= i, j, k <= N-2; boundary points are not written.
// i = z = plane, j = y = row, k = x = column; in[i][j][k] is in[i*N*N + j*N + k].
//
// The idea: a 2D block of IN_TILE_DIM x IN_TILE_DIM threads (one thread per x-y
// column of the tile) walks along z through OUT_TILE_DIM planes, keeping only
// three planes of the input at a time. Each thread computes OUT_TILE_DIM outputs.
//
// Fill in every block marked TODO. Everything else is already done for you.

#include <cuda_runtime.h>

#pragma nv_diag_suppress 550  // silence "set but never used" while the TODOs are empty

#define IN_TILE_DIM 32                  // x-y size of the input tile (32 x 32 = 1024 threads)
#define OUT_TILE_DIM (IN_TILE_DIM - 2)  // 30: outputs per block in x, y AND z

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
// Part A: thread coarsening in z (slides "Thread Coarsening", PMPP Fig 8.10).
//
//   Block (bx, by, bz), thread (tx, ty):
//     k = bx * OUT_TILE_DIM + tx - 1     (column this thread owns, -1 = halo)
//     j = by * OUT_TILE_DIM + ty - 1     (row this thread owns)
//     the block computes the planes i = iStart .. iStart + OUT_TILE_DIM - 1,
//     with iStart = bz * OUT_TILE_DIM.
//
//   Shared memory holds three x-y planes of the input tile:
//     inPrev_s = plane i-1,   inCurr_s = plane i,   inNext_s = plane i+1
//
//   For every plane i:
//     1. load plane i+1 into inNext_s       (each thread: its own [ty][tx])
//     2. barrier                            (all three planes complete)
//     3. inner threads with an interior (i, j, k) compute out[i][j][k]
//     4. barrier                            (everyone has finished reading)
//     5. rotate: inPrev_s <- inCurr_s, inCurr_s <- inNext_s (each thread copies its own [ty][tx])
//
//   NOTE: the slide's formula pairs c3 with [ty+1] and c4 with [ty-1], the
//   opposite of the basic kernel. We keep the basic kernel's convention
//   (c3 = j-1, c4 = j+1), so the results equal ex08 exactly. The given
//   formula below already does this.
// ---------------------------------------------------------------------------
__global__ void stencil_coarsened(const float* in, float* out, int N) {
    int iStart = blockIdx.z * OUT_TILE_DIM;
    int j = blockIdx.y * OUT_TILE_DIM + threadIdx.y - 1;
    int k = blockIdx.x * OUT_TILE_DIM + threadIdx.x - 1;
    int ty = threadIdx.y, tx = threadIdx.x;
    __shared__ float inPrev_s[IN_TILE_DIM][IN_TILE_DIM];
    __shared__ float inCurr_s[IN_TILE_DIM][IN_TILE_DIM];
    __shared__ float inNext_s[IN_TILE_DIM][IN_TILE_DIM];

    // Given: is this thread's column (j, k) inside the grid?
    bool jk_inside = (j >= 0 && j < N && k >= 0 && k < N);

    // Given: load the first two planes (iStart - 1 and iStart) before the loop.
    if (iStart - 1 >= 0 && iStart - 1 < N && jk_inside)
        inPrev_s[ty][tx] = in[(iStart - 1) * N * N + j * N + k];
    if (iStart >= 0 && iStart < N && jk_inside)
        inCurr_s[ty][tx] = in[iStart * N * N + j * N + k];

    for (int i = iStart; i < iStart + OUT_TILE_DIM; ++i) {
        // STEP 1: if plane i+1 exists (0 <= i+1 < N) and jk_inside,
        //         load in[(i+1)*N*N + j*N + k] into inNext_s[ty][tx].
        // TODO

        // STEP 2: barrier. Why: the formula reads inCurr_s of the NEIGHBOURS
        //         (tx-1, tx+1, ty-1, ty+1), which other threads wrote.
        // TODO

        // STEP 3: compute only if BOTH are true (same idea as ex08 Part B, one dimension less):
        //   (a) (i, j, k) is an interior grid point: 1 <= i, j, k < N-1
        //   (b) the thread is not on the x-y halo:   1 <= ty, tx < IN_TILE_DIM-1
        //   (There is no z halo test: i always runs over output planes only.)
        bool compute = false;  // TODO
        if (compute) {  // given
            out[i * N * N + j * N + k] = c0 * inCurr_s[ty][tx]
                                       + c1 * inCurr_s[ty][tx - 1]
                                       + c2 * inCurr_s[ty][tx + 1]
                                       + c3 * inCurr_s[ty - 1][tx]
                                       + c4 * inCurr_s[ty + 1][tx]
                                       + c5 * inPrev_s[ty][tx]
                                       + c6 * inNext_s[ty][tx];
        }

        // STEP 4: barrier. Why: STEP 5 overwrites inCurr_s[ty][tx], and a
        //         neighbour may still be reading it in STEP 3.
        // TODO

        // STEP 5: rotate the planes for the next i (each thread moves its own element):
        //         inPrev_s[ty][tx] <- inCurr_s[ty][tx];  inCurr_s[ty][tx] <- inNext_s[ty][tx];
        // TODO
    }
    (void)jk_inside;
}

// Given: 2D blocks of IN_TILE_DIM x IN_TILE_DIM threads. The grid has one block
// per OUTPUT tile in x and y, and in z one block per OUT_TILE_DIM planes
// (each block's loop walks through its OUT_TILE_DIM planes).
void launch_stencil_coarsened(const float* d_in, float* d_out, int N) {
    dim3 block(IN_TILE_DIM, IN_TILE_DIM, 1);
    int g = (N + OUT_TILE_DIM - 1) / OUT_TILE_DIM;
    dim3 grid(g, g, g);
    stencil_coarsened<<<grid, block>>>(d_in, d_out, N);
}

// ---------------------------------------------------------------------------
// Part B: register tiling (slide "Register Tiling", PMPP Fig 8.12).
//
//   In Part A, thread (tx, ty) is the ONLY one that reads inPrev_s[ty][tx] and
//   inNext_s[ty][tx] (the c5 and c6 terms are in its own column). So those two
//   planes do not need to be shared: keep them in registers.
//   inCurr_s stays in shared memory because the 4 in-plane neighbours read it.
//
//     inPrev  (register) = in[i-1][j][k]
//     inCurr  (register) = in[i  ][j][k]    and a copy in inCurr_s[ty][tx]
//     inNext  (register) = in[i+1][j][k]
//
//   Slide bugs fixed here: the three registers are initialised (the slide leaves
//   them uninitialised), the last line of the loop writes inNext (the slide says
//   "inNext_s", which does not exist in this version), and c3/c4 follow the
//   basic kernel as in Part A.
// ---------------------------------------------------------------------------
__global__ void stencil_register_tiled(const float* in, float* out, int N) {
    int iStart = blockIdx.z * OUT_TILE_DIM;
    int j = blockIdx.y * OUT_TILE_DIM + threadIdx.y - 1;
    int k = blockIdx.x * OUT_TILE_DIM + threadIdx.x - 1;
    int ty = threadIdx.y, tx = threadIdx.x;
    __shared__ float inCurr_s[IN_TILE_DIM][IN_TILE_DIM];
    float inPrev = 0.0f;
    float inCurr = 0.0f;
    float inNext = 0.0f;

    bool jk_inside = (j >= 0 && j < N && k >= 0 && k < N);

    // Given: the first two planes, now into REGISTERS (+ the shared copy of inCurr).
    if (iStart - 1 >= 0 && iStart - 1 < N && jk_inside)
        inPrev = in[(iStart - 1) * N * N + j * N + k];
    if (iStart >= 0 && iStart < N && jk_inside) {
        inCurr = in[iStart * N * N + j * N + k];
        inCurr_s[ty][tx] = inCurr;
    }

    for (int i = iStart; i < iStart + OUT_TILE_DIM; ++i) {
        // STEP 1: load plane i+1 into the REGISTER inNext (same condition as Part A).
        // TODO

        // STEP 2: barrier (inCurr_s must be complete before neighbours read it).
        // TODO

        // STEP 3: the same compute condition as Part A.
        bool compute = false;  // TODO
        if (compute) {
            float v = c1 * inCurr_s[ty][tx - 1]  // given: the four in-plane neighbours (shared)
                    + c2 * inCurr_s[ty][tx + 1]
                    + c3 * inCurr_s[ty - 1][tx]
                    + c4 * inCurr_s[ty + 1][tx];
            // TODO: add the three terms of this thread's own z column. They come from
            //       REGISTERS: c0 * (point i), c5 * (point i-1), c6 * (point i+1).
            out[i * N * N + j * N + k] = v;
        }

        // STEP 4: barrier (neighbours must finish reading inCurr_s before STEP 5 overwrites it).
        // TODO

        // STEP 5: rotate the registers, then publish the new current plane to the neighbours:
        //         inPrev <- inCurr;  inCurr <- inNext;  inCurr_s[ty][tx] <- inNext;
        // TODO
    }
    (void)inPrev;
    (void)inNext;
    (void)jk_inside;
}

// Given: same launch configuration as Part A.
void launch_stencil_register_tiled(const float* d_in, float* d_out, int N) {
    dim3 block(IN_TILE_DIM, IN_TILE_DIM, 1);
    int g = (N + OUT_TILE_DIM - 1) / OUT_TILE_DIM;
    dim3 grid(g, g, g);
    stencil_register_tiled<<<grid, block>>>(d_in, d_out, N);
}
