// ex00 — Warps and control divergence                              ★☆☆
//
// Lecture : "Thread Execution Efficiency 1"
//           slides "Warps in Multi-Dimensional Thread Blocks", "Filling Warps",
//           "Control Divergence" (the if (threadIdx.y == 0) example),
//           "Analysis of Vector Size of 1,000 Elements",
//           "Addressing Control Divergence"
// Hints   : exercises/ex00_warps_divergence/README.md  (3 levels per part, open one at a time)
// Check   : ./check.sh 00
//
// What we compute:
//   A  which warp and which lane every thread of a 1D/2D/3D block belongs to
//   B  for the lecture's dim3(40, 2) block: which warps diverge on
//      if (threadIdx.y == 0)  (with __activemask and __ballot_sync)
//   C  how many warps diverge on the boundary check  if (i < n)
//   D  the same expensive work, once with divergence and once without
//
// Fill in every block marked TODO. Everything else is already done for you.

#include <cuda_runtime.h>

#pragma nv_diag_suppress 550  // silence "set but never used" while the TODOs are empty

#define WARP_SIZE 32

// ---------------------------------------------------------------------------
// Part A1: warp and lane of every thread.
//
// The test launches ONE block with shapes like dim3(40,2,1), dim3(16,16,1),
// dim3(8,4,3), dim3(5,7,3). The hardware first linearizes the block:
// x first, then y, then z (row-major, T(row,col) = T(y,x)). Then it cuts the
// linear order into warps of 32 consecutive threads.
//
// Every thread stores its warp index and its lane (position inside the warp)
// at index tid of the two output arrays.
// ---------------------------------------------------------------------------
__global__ void record_warp_lane(int* warp, int* lane) {
    // STEP 1: linear thread id inside the block.
    //         tid = threadIdx.x + threadIdx.y * blockDim.x
    //             + threadIdx.z * blockDim.x * blockDim.y
    int tid = 0;  // TODO

    // STEP 2: warp index and lane index of this thread.
    int w = 0;  // TODO: tid / WARP_SIZE
    int l = 0;  // TODO: tid % WARP_SIZE

    // STEP 3: store both at index tid.
    // TODO: warp[tid] = w;  lane[tid] = l;
    (void)tid;
    (void)w;
    (void)l;
    (void)warp;
    (void)lane;
}

// ---------------------------------------------------------------------------
// Part A2: how many warps does one block of this shape occupy?
// (Slide "Filling Warps": 1 thread -> 1 warp, 32 -> 1 warp, 128 -> 4 warps.)
// ---------------------------------------------------------------------------
int warps_per_block(dim3 block) {
    int threads = block.x * block.y * block.z;
    (void)threads;
    return 0;  // TODO: ceil(threads / WARP_SIZE)
}

// ---------------------------------------------------------------------------
// Part B1: the lecture's divergence example, measured on the real hardware.
//
//   A;
//   if (threadIdx.y == 0) B;
//   else                  C;
//   D;
//
// The test launches ONE block of dim3(40, 2) = 80 threads = 3 warps
// (32 + 32 + 16 threads), plus a few other 2D shapes.
//
// In every warp, lane 0 records two 32-bit masks (bit k = lane k):
//   active[warp] = __activemask()   which lanes exist and run this code
//   taken[warp]  = __ballot_sync(active mask, threadIdx.y == 0)
//                  which of those lanes take the if-branch (B)
//
// Careful: the mask you pass to a *_sync intrinsic must only name lanes that
// exist and execute the call. The third warp of dim3(40,2) has only 16 lanes,
// so 0xffffffff would be WRONG there. Use the mask from __activemask().
// ---------------------------------------------------------------------------
__global__ void branch_masks(unsigned* active, unsigned* taken) {
    int tid = threadIdx.x + threadIdx.y * blockDim.x;  // 2D block: x first, then y
    int warp = tid / WARP_SIZE;
    int lane = tid % WARP_SIZE;

    // STEP 1: which lanes of my warp are active?
    unsigned mask = 0;  // TODO: __activemask()

    // STEP 2: which of those lanes have threadIdx.y == 0?
    unsigned t = 0;  // TODO: __ballot_sync(mask, threadIdx.y == 0)

    // STEP 3: lane 0 writes both masks for its warp.
    // TODO: if (lane == 0) { active[warp] = mask; taken[warp] = t; }
    (void)warp;
    (void)lane;
    (void)mask;
    (void)t;
    (void)active;
    (void)taken;
}

// ---------------------------------------------------------------------------
// Part B2 (host): does a warp with these two masks diverge?
// It diverges when SOME but not ALL of its active lanes take the branch.
// ---------------------------------------------------------------------------
bool warp_diverges(unsigned active, unsigned taken) {
    (void)active;
    (void)taken;
    return false;  // TODO: taken != 0 && taken != active
}

// ---------------------------------------------------------------------------
// Part C (host): divergence caused by the boundary check.
//
//   int i = blockIdx.x * blockDim.x + threadIdx.x;
//   if (i < n) { ... }
//
// launched with blocks = ceil(n / block_size) and block_size threads each.
// Slide "Analysis of Vector Size of 1,000 Elements": n = 1000, 256 threads per
// block -> 4 blocks x 8 warps = 32 warps, and exactly 1 of them diverges.
//
// C1: total number of warps launched. Every block has
//     ceil(block_size / 32) warps; if block_size is not a multiple of 32, the
//     last warp of EVERY block is partial (it has fewer than 32 threads).
//
// C2: number of warps that contain at least one thread with i < n AND at
//     least one thread with i >= n. Only threads that exist count: a partial
//     warp with 16 threads that are all valid does NOT diverge.
// ---------------------------------------------------------------------------
int count_warps_launched(int n, int block_size) {
    // STEP 1: blocks = ceil(n / block_size)
    // STEP 2: warps per block = ceil(block_size / WARP_SIZE)
    (void)n;
    (void)block_size;
    return 0;  // TODO: blocks * warps per block
}

int count_divergent_warps(int n, int block_size) {
    int blocks = 0;         // TODO: same as in C1
    int warps_per_blk = 0;  // TODO: same as in C1
    int divergent = 0;
    for (int b = 0; b < blocks; ++b) {
        for (int w = 0; w < warps_per_blk; ++w) {
            // STEP 1: threadIdx.x of the first and the last thread of warp w.
            //         The last thread is (w+1)*32 - 1, but not more than block_size - 1.
            int first_t = 0;  // TODO
            int last_t = 0;   // TODO

            // STEP 2: their global indices i = b * block_size + threadIdx.x
            int first_i = 0;  // TODO
            int last_i = 0;   // TODO

            // STEP 3: the warp diverges if its first thread is valid (i < n)
            //         but its last thread is not.
            // TODO: if (...) divergent++;
            (void)first_t;
            (void)last_t;
            (void)first_i;
            (void)last_i;
        }
    }
    (void)n;
    (void)block_size;
    return divergent;
}

// ---------------------------------------------------------------------------
// Part D: removing divergence by choosing the branch per WARP.
//
// path_a and path_b are two equally expensive loops (given, do not change).
// divergent_kernel picks the path per THREAD (even/odd i): inside every warp
// half of the lanes want path A and half want path B, so the warp runs BOTH
// loops one after the other (slide "Control Divergence": B and C serialized).
//
// Lecture slide "Addressing Control Divergence":
//   if (threadIdx.x > 2)              -> branch granularity < warp size: divergence
//   if (threadIdx.x / WARP_SIZE > 2)  -> whole warps decide together: no divergence
//
// Write warp_aligned_kernel: the same two paths, but the choice depends on the
// warp index: warp (i / WARP_SIZE) even -> path_a, odd -> path_b. Every thread
// still computes ITS OWN element out[i] (the result differs from
// divergent_kernel on purpose; the test knows the warp-aligned rule).
// The test launches it with 256 threads per block and ceil(n / 256) blocks.
// ---------------------------------------------------------------------------
__host__ __device__ inline unsigned path_a(unsigned x, int iters) {
    for (int k = 0; k < iters; k++) x = x * 1664525u + 1013904223u;
    return x;
}
__host__ __device__ inline unsigned path_b(unsigned x, int iters) {
    for (int k = 0; k < iters; k++) {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
    }
    return x;
}

// Given: branch per thread -> every warp diverges.
__global__ void divergent_kernel(const unsigned* in, unsigned* out, int n, int iters) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        if (i % 2 == 0) out[i] = path_a(in[i], iters);
        else            out[i] = path_b(in[i], iters);
    }
}

__global__ void warp_aligned_kernel(const unsigned* in, unsigned* out, int n, int iters) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    // STEP 1: boundary check (i < n). n is not always a multiple of 32.
    // STEP 2: if warp (i / WARP_SIZE) is even: out[i] = path_a(in[i], iters);
    //         else                             out[i] = path_b(in[i], iters);
    // TODO
    (void)i;
    (void)in;
    (void)out;
    (void)n;
    (void)iters;
}
