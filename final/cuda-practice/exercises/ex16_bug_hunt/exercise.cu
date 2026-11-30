// ex16 — Bug hunt: bugs from the final-exam lectures                 ★★☆
//
// Lectures: "Parallel Patterns (Scan)"         slides "Kogge-Stone Kernel", "Kogge-Stone Kernel?"
//           "Parallel Patterns (Reduction)"    slides "Reduction #3: Non-Divergent Reduction",
//                                              "Unroll the Last Warp" (Option 1 / Option 2)
//           "Parallel Patterns (Sparse Matrix Computations)"
//                                              slides "A Parallel SpMV/CSR Kernel",
//                                              "COO Kernel Design (Accumulating into Output)"
//           "Thread Execution Efficiency 1"    slides "Stream Semantics",
//                                              "An Explicit Dependency Between Streams"
// Hints   : exercises/ex16_bug_hunt/README.md  (3 levels per bug, open one at a time)
// Check   : ./check.sh 16        (the test finds every bug)
//           ./check.sh -r 16     (racecheck points at the exact line of bugs 2 and 4)
//           ./check.sh -m 16     (memcheck: see the README table for what it can and cannot see)
//
// Seven functions. Each one COMPILES, LOOKS like the lecture code, and has
// exactly ONE bug. Bugs 1-3 are copied from lecture slides (the slides really
// have them), bug 4 is the slide's own "potentially unsafe" Option 1, and
// bugs 5-7 are mistakes the lectures warn about or common copying slips.
// The comment above each function says what it should do. Run the test, read the
// failure, find the bug, fix it with a small change. Don't change any
// signature, block size or launch configuration (the test launches the kernels).

#include <cuda_runtime.h>

#define SECTION_SIZE 512  // bugs 1-2: one block scans one section of 512 elements
#define BLOCK_SIZE 256    // bugs 3-4: one block reduces 256 elements

// ---------------------------------------------------------------------------
// Bug 1 (Scan, slide "Kogge-Stone Kernel"):
// Inclusive scan of every section of SECTION_SIZE elements:
//   Y[i] = X[s] + X[s+1] + ... + X[i]   where s = first index of i's section.
// Launched with ceil(input_size / SECTION_SIZE) blocks of SECTION_SIZE threads.
// Each iteration uses TWO barriers: read the partner value into temp, wait
// until everybody has read, then add temp into XY[j].
// ---------------------------------------------------------------------------
__global__ void ks_scan_two_barriers(const float* X, float* Y, int input_size) {
    __shared__ float XY[SECTION_SIZE];
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = threadIdx.x;
    XY[j] = (i < input_size) ? X[i] : 0.0f;
    for (unsigned int stride = 1; stride < blockDim.x; stride *= 2) {
        __syncthreads();
        float temp;
        if (j >= (int)stride) temp += XY[j - stride];
        __syncthreads();
        XY[j] += temp;
    }
    if (i < input_size) Y[i] = XY[j];
}

// ---------------------------------------------------------------------------
// Bug 2 (Scan, slide "Kogge-Stone Kernel?"):
// Same job as bug 1 (inclusive scan of every section), same launch.
// Someone tried to save a barrier.
// ---------------------------------------------------------------------------
__global__ void ks_scan_one_barrier(const float* X, float* Y, int input_size) {
    __shared__ float XY[SECTION_SIZE];
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = threadIdx.x;
    XY[j] = (i < input_size) ? X[i] : 0.0f;
    for (unsigned int stride = 1; stride < blockDim.x; stride *= 2) {
        __syncthreads();
        if (j >= (int)stride) XY[j] += XY[j - stride];
    }
    if (i < input_size) Y[i] = XY[j];
}

// ---------------------------------------------------------------------------
// Bug 3 (Reduction, slide "Reduction #3: Non-Divergent Reduction"):
// results[b] = sum of the BLOCK_SIZE input elements of block b.
// The input length is a multiple of BLOCK_SIZE. Launched with
// n / BLOCK_SIZE blocks of BLOCK_SIZE threads.
// ---------------------------------------------------------------------------
__global__ void reduce_nondivergent(const float* input, float* results) {
    __shared__ float partialSum[BLOCK_SIZE];
    unsigned int t = threadIdx.x;
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    partialSum[t] = input[i];
    for (unsigned int stride = 1; stride <= blockDim.x; stride *= 2) {
        __syncthreads();
        unsigned int index = t * (2 * stride);
        if (index < blockDim.x) partialSum[index] += partialSum[index + stride];
    }
    if (t == 0) results[blockIdx.x] = partialSum[0];
}

// ---------------------------------------------------------------------------
// Bug 4 (Reduction, slide "Unroll the Last Warp", Option 1):
// Same job and launch as bug 3. The last 6 steps (stride 32 .. 1) are done
// by warp 0 only, without __syncthreads.
// ---------------------------------------------------------------------------
__global__ void reduce_unrolled(const float* input, float* results) {
    __shared__ float partialSum[BLOCK_SIZE];
    unsigned int t = threadIdx.x;
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    partialSum[t] = input[i];
    for (unsigned int stride = BLOCK_SIZE / 2; stride > 32; stride /= 2) {
        __syncthreads();
        if (t < stride) partialSum[t] += partialSum[t + stride];
    }
    __syncthreads();
    if (t < 32) {
        partialSum[t] += partialSum[t + 32];
        partialSum[t] += partialSum[t + 16];
        partialSum[t] += partialSum[t + 8];
        partialSum[t] += partialSum[t + 4];
        partialSum[t] += partialSum[t + 2];
        partialSum[t] += partialSum[t + 1];
    }
    if (t == 0) results[blockIdx.x] = partialSum[0];
}

// ---------------------------------------------------------------------------
// Bug 5 (Sparse, slide "COO Kernel Design (Accumulating into Output)" warns about it):
// y += A * x with A in COO format (data, col_index, row_index; num_elem
// nonzeros). One thread per nonzero. y is zeroed by the caller.
// Launched with ceil(num_elem / 256) blocks of 256 threads.
// ---------------------------------------------------------------------------
__global__ void spmv_coo(int num_elem, const float* data, const int* col_index,
                         const int* row_index, const float* x, float* y) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < num_elem) {
        y[row_index[i]] += data[i] * x[col_index[i]];
    }
}

// ---------------------------------------------------------------------------
// Bug 6 (Sparse, based on slide "A Parallel SpMV/CSR Kernel"; the slide is
// correct, this is a copying slip):
// y = A * x with A in CSR format (data, col_index, row_ptr). One thread per
// row. EVERY y[row] must be written, also for rows without nonzeros.
// Launched with ceil(num_rows / 256) blocks of 256 threads.
// ---------------------------------------------------------------------------
__global__ void spmv_csr(int num_rows, const float* data, const int* col_index,
                         const int* row_ptr, const float* x, float* y) {
    int row = blockDim.x * blockIdx.x + threadIdx.x;
    if (row < num_rows) {
        float dot = 0;
        int row_start = row_ptr[row];
        int row_end = row_ptr[row + 1];
        for (int elem = row_start; elem < row_end; elem++) {
            dot += data[elem] * x[col_index[elem]];
            y[row] = dot;
        }
    }
}

// ---------------------------------------------------------------------------
// Bug 7 (host code, Thread Execution Efficiency 1, slides "Stream Semantics"
// and "An Explicit Dependency Between Streams"):
// d_out = d_in^2 is computed on computeStream, and the result is copied to
// the pinned host buffer h_out on copyStream (in a real program the copy
// stream is shared with other transfers, so the copy must stay there).
// When the function returns, h_out must hold the result.
//
// slow_square is artificially slow (it busy-waits ~1-5 ms) so that this bug
// shows up every time instead of once in a while. It is NOT the bug.
// ---------------------------------------------------------------------------
#define SPIN_CYCLES 4000000LL

__global__ void slow_square(const float* in, float* out, int n) {
    long long start = clock64();
    while (clock64() - start < SPIN_CYCLES) {
    }
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = in[i] * in[i];
}

void square_and_download(const float* d_in, float* d_out, float* h_out, int n,
                         cudaStream_t computeStream, cudaStream_t copyStream) {
    slow_square<<<(n + 255) / 256, 256, 0, computeStream>>>(d_in, d_out, n);
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaMemcpyAsync(h_out, d_out, n * sizeof(float),
                               cudaMemcpyDeviceToHost, copyStream));
    CUDA_CHECK(cudaStreamSynchronize(copyStream));
}
