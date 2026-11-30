// ex12 — Scan of a large array (hierarchical scan) + stream compaction   ★★☆
//
// Lecture : "Parallel Patterns (Scan)"  (textbook PMPP chapter 11)
//           slides "Hierarchical Parallel Scan for Large Inputs", "Working on
//           Arbitrary Length Input", "Scan Example: Compact Operation",
//           "Split and Compact in Parallel"
// Hints   : exercises/ex12_scan_large/README.md  (3 levels per part, open one at a time)
// Check   : ./check.sh 12          (and ./check.sh -r 12 for racecheck)
//
// What we compute:
//   Part A: Y = inclusive scan of the WHOLE array X, input_size <= 1024 * 1024
//               Y[i] = X[0] + X[1] + ... + X[i]
//   Part B: stream compaction: copy the non-zero elements of `in` to the front
//           of `out`, in their original order, and return how many there are
//               [3 0 7 0 4 1 0 3]  ->  [3 7 4 1 3], count = 5
//
// Fill in every block marked TODO. Everything else is already done for you.

#include <cuda_runtime.h>

// Stub only: hides "variable was set but never used" warnings until the TODOs
// are filled in. You may delete this line when you are done.
#pragma nv_diag_suppress 550

#define SECTION_SIZE 1024  // elements per section = threads per block

// ===========================================================================
// Part A: hierarchical scan, three kernels (slide "Hierarchical Parallel Scan
// for Large Inputs"):
//
//   kernel 1  KS_scan_kernel   scan every section on its own (one block each)
//                              and write the section's total into S[blockIdx.x]
//   kernel 2  KS_scan_kernel   scan S itself with ONE block (S has at most
//                              1024 entries here), in place, no S of its own
//   kernel 3  add_sums_kernel  add S[b - 1] (= sum of all sections before b)
//                              to every element of section b > 0
// ===========================================================================

// ---------------------------------------------------------------------------
// Part A1: kernel 1 = ex11 Part A's Kogge-Stone kernel (already correct) plus
// one line at the end. You write only that line.
//
//   After the loop, the LAST thread of the block (j == blockDim.x - 1) holds
//   the total of its section in XY[j]. Elements past input_size were loaded
//   as 0, so this is also right for a partial last section.
//   When the kernel is used for kernel 2, S is nullptr: then skip the write.
// ---------------------------------------------------------------------------
__global__ void KS_scan_kernel(const float *X, float *Y, float *S, int input_size) {
    __shared__ float XY[SECTION_SIZE];

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = threadIdx.x;

    XY[j] = (i < input_size) ? X[i] : 0.0f;

    for (unsigned int stride = 1; stride < blockDim.x; stride *= 2) {
        __syncthreads();
        float temp = 0.0f;
        if (j >= stride) temp = XY[j - stride];
        __syncthreads();
        XY[j] += temp;
    }

    if (i < input_size) Y[i] = XY[j];

    // STEP A1 (one line): the last thread writes the section total to
    //         S[blockIdx.x] (only if S != nullptr).
    // TODO
    (void)S;
}

// ---------------------------------------------------------------------------
// Part A3: kernel 3. Launched with the same grid as kernel 1 (one block of
// SECTION_SIZE threads per section), so block b handles section b again.
//   After kernel 2, S[b] = total of sections 0, 1, ..., b  (inclusive scan),
//   so section b must add S[b - 1]. Section 0 adds nothing.
// ---------------------------------------------------------------------------
__global__ void add_sums_kernel(float *Y, const float *S, int input_size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    // TODO (one line): if (block is not section 0 and i is a real element) Y[i] += ...;

    (void)Y;
    (void)S;
    (void)i;
    (void)input_size;
}

// ---------------------------------------------------------------------------
// Part A4: host function that runs the three kernels. Launches on the default
// stream run one after another, so no cudaDeviceSynchronize() is needed
// between them.
// ---------------------------------------------------------------------------
void scan_large(const float *d_X, float *d_Y, int input_size) {
    if (input_size <= 0) return;

    // STEP 1: number of sections (= blocks of kernels 1 and 3).
    int num_sections = 0;  // TODO: ceil(input_size / SECTION_SIZE)
    if (num_sections == 0) return;  // stub guard, harmless once filled in
    // In this exercise num_sections <= SECTION_SIZE, so S fits in one block.

    // STEP 2: allocate S on the device, one float per section.
    float *d_S = nullptr;
    // TODO: cudaMalloc

    // STEP 3: kernel 1: num_sections blocks of SECTION_SIZE threads, X -> Y, sums -> S.
    // TODO

    // STEP 4: kernel 2: ONE block of SECTION_SIZE threads scans S in place.
    //         Its input and output are both d_S, its own S is nullptr, and its
    //         input_size is num_sections.
    // TODO

    // STEP 5: kernel 3: same grid as kernel 1.
    // TODO

    // STEP 6: free S.
    // TODO

    (void)d_X;
    (void)d_Y;
    (void)d_S;
}

// ===========================================================================
// Part B: stream compaction (slides "Scan Example: Compact Operation",
// "Split and Compact in Parallel"). Each thread must answer
// "where do I write my output?"  Answer: at the number of kept elements that
// come BEFORE me, which is the EXCLUSIVE scan of the flags.
//
//     in      =  3  0  7  0  4  1  0  3
//     flags   =  1  0  1  0  1  1  0  1      (1 = keep)
//     pos     =  1  1  2  2  3  4  4  5      (inclusive scan of flags, Part A)
//     pos-flag=  0  1  1  2  2  3  4  4      (exclusive scan)
//     kept elements go to out[pos - flag]:  out = 3 7 4 1 3,  count = pos[n-1] = 5
// ===========================================================================

// Part B1: flags[i] = 1.0f if in[i] != 0 (keep it), else 0.0f.
__global__ void compact_flags_kernel(const float *in, float *flags, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    // TODO (one line)

    (void)in;
    (void)flags;
    (void)i;
    (void)n;
}

// Part B2: every KEPT element writes itself to out[exclusive position].
__global__ void compact_scatter_kernel(const float *in, const float *flags, const float *pos,
                                       float *out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    // TODO (2-3 lines): if (i < n and element i is kept) {
    //                       int dst = exclusive position (an int!);
    //                       out[dst] = in[i];
    //                   }

    (void)in;
    (void)flags;
    (void)pos;
    (void)out;
    (void)i;
    (void)n;
}

// Part B3: host. Returns the number of kept elements.
int compact(const float *d_in, float *d_out, int n) {
    if (n <= 0) return 0;
    float *d_flags = nullptr, *d_pos = nullptr;
    cudaMalloc(&d_flags, n * sizeof(float));
    cudaMalloc(&d_pos, n * sizeof(float));
    cudaMemset(d_pos, 0, n * sizeof(float));

    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    compact_flags_kernel<<<blocks, threads>>>(d_in, d_flags, n);              // B1
    scan_large(d_flags, d_pos, n);                                            // Part A
    compact_scatter_kernel<<<blocks, threads>>>(d_in, d_flags, d_pos, d_out, n);  // B2

    // STEP 4: the count is the LAST value of the inclusive scan, pos[n - 1].
    //         It is on the device: copy that one float to the host.
    float last = 0.0f;
    // TODO: cudaMemcpy(...)

    cudaFree(d_flags);
    cudaFree(d_pos);
    return (int)last;
}
