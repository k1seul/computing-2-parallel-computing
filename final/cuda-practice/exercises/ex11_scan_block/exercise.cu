// ex11 — Scan inside one block: Kogge-Stone and Brent-Kung          ★★☆
//
// Lecture : "Parallel Patterns (Scan)"  (textbook PMPP chapter 11)
//           slides "Kogge-Stone Parallel Scan Algorithm", "Kogge-Stone Kernel",
//           "Kogge-Stone Kernel?", "Double Buffering", "Double-Buffered Kogge-Stone
//           Parallel Scan", "Work Efficiency Analysis", "Reduction Step Kernel Code",
//           "Post Scan Step", "Work Analysis", "Kogge-Stone vs. Brent-Kung"
// Hints   : exercises/ex11_scan_block/README.md  (3 levels per part, open one at a time)
// Check   : ./check.sh 11          (and ./check.sh -r 11 for racecheck)
//
// What we compute: an INCLUSIVE prefix sum (scan) of every SECTION of X.
// One thread block owns one section and never looks at the other sections:
//
//     Y[i] = X[s] + X[s+1] + ... + X[i]        s = first index of i's section
//
//     X = [3 1 7 0 4 1 6 3]  ->  Y = [3 4 11 11 15 16 22 25]   (one section of 8)
//
// (ex12 then glues the sections together to scan an array of any length.)
//
// Fill in every block marked TODO. Everything else is already done for you.

#include <cuda_runtime.h>

// Stub only: hides "variable was set but never used" warnings until the TODOs
// are filled in. You may delete this line when you are done.
#pragma nv_diag_suppress 550

// Largest section one block scans.
//   Kogge-Stone (Parts A, B): one element per thread, so the section is
//     blockDim.x elements. The test uses blockDim.x = 8, 32, 256 and 1024; the
//     shared arrays are sized for the largest block.
//   Brent-Kung (Part C): the section is exactly SECTION_SIZE = 1024 elements,
//     scanned by SECTION_SIZE / 2 = 512 threads (two elements per thread).
#define SECTION_SIZE 1024

// ---------------------------------------------------------------------------
// Part A: Kogge-Stone kernel. One temp register, TWO barriers per step.
//
//   Block b, thread j owns element i = b * blockDim.x + j.
//   For stride = 1, 2, 4, ... < blockDim.x:
//       XY[j] = XY[j] + XY[j - stride]        (only threads j >= stride add)
//
//   The lecture shows two kernels and BOTH are wrong. Do not copy either:
//
//   slide "Kogge-Stone Kernel":
//       float temp;                       <- never initialised
//       if (j >= stride) temp += XY[j - stride];
//       __syncthreads();
//       XY[j] += temp;                    <- threads j < stride add garbage;
//                                            the others add garbage + the value
//   slide "Kogge-Stone Kernel?":
//       __syncthreads();
//       if (j >= stride) XY[j] += XY[j - stride];     (no second barrier)
//                                         <- RACE: thread j may read XY[j - stride]
//                                            AFTER thread j - stride has already
//                                            updated it in the same step, and then
//                                            adds a too-big value. Warps run in any
//                                            order; even inside one warp there is no
//                                            lockstep guarantee since CC 7.0.
//
//   The fix (slide: "Each iteration requires two barriers"):
//       barrier          the previous step's writes are visible
//       read             temp = XY[j - stride]  (temp = 0 if j < stride)
//       barrier          everybody has READ before anybody WRITES
//       write            XY[j] += temp
//
//   Both slides also forget the end of the array:
//     - for i >= input_size, XY[j] is never set: load 0.0f instead
//     - "Y[i] = XY[j];" writes past the end of Y in the last block: check i
//
//   The test launches KS_scan_kernel<<<ceil(input_size / B), B>>> for B = 8 .. 1024.
// ---------------------------------------------------------------------------
__global__ void KS_scan_kernel(const float *X, float *Y, int input_size) {
    __shared__ float XY[SECTION_SIZE];

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = threadIdx.x;

    // STEP 1: load one element per thread (0.0f past the end of X).
    // TODO: XY[j] = ...;

    // STEP 2: log2(blockDim.x) steps.
    for (unsigned int stride = 1; stride < blockDim.x; stride *= 2) {
        // TODO (5 lines): barrier / read into temp / barrier / write
    }

    // STEP 3: write the result, only for real elements (i < input_size).
    // TODO

    (void)XY;
    (void)i;
    (void)j;
}

// ---------------------------------------------------------------------------
// Part B: double-buffered Kogge-Stone. ONE barrier per step.
//
//   Two shared arrays T0 and T1. Every step READS `source` and WRITES
//   `destination`, then the two pointers swap (slide "Double Buffering").
//   No thread writes the array that others read in the same step, so the
//   second barrier of Part A is not needed.
//
//       step 1: T0 -> T1     step 2: T1 -> T0     step 3: T0 -> T1 ...
//
//   Careful 1 (the slide leaves it out): threads with j < stride must COPY:
//       destination[j] = source[j];
//     Otherwise destination[j] still holds the value from two steps ago.
//   Careful 2: the slide says "after the loop, write destination contents".
//     The swap is at the END of every step here, so after the loop the newest
//     values are in `source`.
// ---------------------------------------------------------------------------
__global__ void KS_scan_double_buffer_kernel(const float *X, float *Y, int input_size) {
    __shared__ float T0[SECTION_SIZE];
    __shared__ float T1[SECTION_SIZE];
    float *source = T0;
    float *destination = T1;

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = threadIdx.x;

    // STEP 1: load into source[j] (0.0f past the end of X).
    // TODO

    for (unsigned int stride = 1; stride < blockDim.x; stride *= 2) {
        // STEP 2: the ONE barrier: last step's destination (= this step's
        //         source) is complete.
        // TODO

        // STEP 3: destination[j] = sum if j >= stride, copy otherwise.
        // TODO

        // STEP 4: swap the roles of the two buffers (done for you).
        float *temp = destination;
        destination = source;
        source = temp;
    }

    // STEP 5: write the result from `source`, only for i < input_size.
    // TODO

    (void)i;
    (void)j;
}

// ---------------------------------------------------------------------------
// Part C: Brent-Kung kernel (work-efficient).
//
//   Section = SECTION_SIZE = 1024 elements, block = SECTION_SIZE / 2 = 512
//   threads. Thread t loads TWO elements, half a section apart:
//       T[t]              <- X[i]                i = 2 * blockIdx.x * blockDim.x + t
//       T[t + blockDim.x] <- X[i + blockDim.x]
//   (neighbouring threads read neighbouring addresses: both loads coalesce)
//
//   Reduction step (slide "Reduction Step Kernel Code"):
//       index = (threadIdx.x + 1) * 2 * stride - 1;
//       if (index < SECTION_SIZE) T[index] += T[index - stride];
//     The slide's loop bound is "stride <= blockDim.x". Is it right for
//     SECTION_SIZE = 2 * blockDim.x? YES: stride runs 1, 2, ..., 512 =
//     SECTION_SIZE / 2, which is log2(1024) = 10 steps. The last step (only
//     thread 0) is the root of the tree: T[1023] += T[511]. With "<" the root
//     is skipped, and T[1023] stays wrong because the post-scan step never
//     writes T[SECTION_SIZE - 1].
//
//   Post-scan step (slide "Post Scan Step"):
//       index = (threadIdx.x + 1) * stride * 2 - 1;
//       if (index + stride < SECTION_SIZE) T[index + stride] += T[index];
//
//   Missing on the slides: a __syncthreads() AFTER the post-scan loop. Every
//   thread then writes two elements that OTHER threads changed in the last step.
// ---------------------------------------------------------------------------
__global__ void BK_scan_kernel(const float *X, float *Y, int input_size) {
    __shared__ float T[SECTION_SIZE];

    int i = 2 * blockIdx.x * blockDim.x + threadIdx.x;  // first of my two elements

    // STEP 1: two loads per thread (0.0f past the end of X).
    // TODO: T[threadIdx.x] = ...;
    // TODO: T[threadIdx.x + blockDim.x] = ...;

    // STEP 2: reduction step (up the tree).
    for (unsigned int stride = 1; stride <= blockDim.x; stride *= 2) {
        __syncthreads();
        // TODO (2 lines): index, then the guarded "+="
    }

    // STEP 3: post-scan step (back down the tree).
    for (int stride = SECTION_SIZE / 4; stride > 0; stride /= 2) {
        __syncthreads();
        // TODO (2 lines): index, then the guarded "+="
    }

    // STEP 4: barrier, then two writes (only where the index is < input_size).
    // TODO

    (void)T;
    (void)i;
    (void)X;
    (void)Y;
    (void)input_size;
}

// Part C (host side): Brent-Kung needs only HALF as many threads as elements.
void launch_BK_scan(const float *d_X, float *d_Y, int input_size) {
    int threads = 0;  // TODO: threads per block (each thread handles two elements)
    int blocks = 0;   // TODO: number of sections = ceil(input_size / SECTION_SIZE)
    if (threads == 0 || blocks == 0) return;  // stub guard, harmless once filled in
    BK_scan_kernel<<<blocks, threads>>>(d_X, d_Y, input_size);
}

// ---------------------------------------------------------------------------
// Part D: count the additions ("+=" that really run) for ONE section of n
// elements, n = 1, 2, 4, ..., 4096 (a power of two). Plain host code.
//
//   ks_adds: Kogge-Stone with blockDim.x = n.
//   bk_adds: Brent-Kung  with SECTION_SIZE = n and blockDim.x = n / 2.
//
//   Do NOT type a formula. Copy the kernel's loop and its if-condition, and
//   replace "all threads of the block" by an inner loop over the thread index.
//   Count 1 every time the condition is true. The test compares your counts
//   with the lecture's formulas. Example, Kogge-Stone with n = 8:
//       stride 1: threads 1..7 add (7), stride 2: 2..7 (6), stride 4: 4..7 (4)
//       -> 7 + 6 + 4 = 17
// ---------------------------------------------------------------------------
long ks_adds(int n) {
    long adds = 0;
    // TODO: loop over stride like Part A (blockDim.x -> n),
    //       inside it loop over j = 0 .. n-1, count j >= stride
    (void)n;
    return adds;
}

long bk_adds(int n) {
    long adds = 0;
    int threads = n / 2;  // blockDim.x
    // TODO 1: the reduction loop of Part C (blockDim.x -> threads,
    //         SECTION_SIZE -> n), inside it loop over t = 0 .. threads-1
    // TODO 2: the post-scan loop of Part C, same idea
    (void)threads;
    return adds;
}
