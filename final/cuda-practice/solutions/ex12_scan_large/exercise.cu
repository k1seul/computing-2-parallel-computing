// ex12 — Scan of a large array (hierarchical scan) + stream compaction  (REFERENCE SOLUTION)
//
// Try the exercise first: exercises/ex12_scan_large/exercise.cu

#include <cuda_runtime.h>

#define SECTION_SIZE 1024

// Part A1: kernel 1 (ex11 Part A) + the section sum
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

    // The last thread holds the sum of the whole section (elements past the
    // end were loaded as 0, so this is right for a partial section too).
    if (S != nullptr && j == blockDim.x - 1) S[blockIdx.x] = XY[j];
}

// Part A3: kernel 3
__global__ void add_sums_kernel(float *Y, const float *S, int input_size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (blockIdx.x > 0 && i < input_size) Y[i] += S[blockIdx.x - 1];
}

// Part A4: host orchestration
void scan_large(const float *d_X, float *d_Y, int input_size) {
    if (input_size <= 0) return;
    int num_sections = (input_size + SECTION_SIZE - 1) / SECTION_SIZE;  // STEP 1
    if (num_sections == 0) return;

    float *d_S = nullptr;  // STEP 2
    cudaMalloc(&d_S, num_sections * sizeof(float));

    // STEP 3: kernel 1
    KS_scan_kernel<<<num_sections, SECTION_SIZE>>>(d_X, d_Y, d_S, input_size);
    // STEP 4: kernel 2 (one block, in place, no sums of its own)
    KS_scan_kernel<<<1, SECTION_SIZE>>>(d_S, d_S, nullptr, num_sections);
    // STEP 5: kernel 3
    add_sums_kernel<<<num_sections, SECTION_SIZE>>>(d_Y, d_S, input_size);

    cudaFree(d_S);  // STEP 6
}

// Part B1
__global__ void compact_flags_kernel(const float *in, float *flags, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) flags[i] = (in[i] != 0.0f) ? 1.0f : 0.0f;
}

// Part B2
__global__ void compact_scatter_kernel(const float *in, const float *flags, const float *pos,
                                       float *out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && flags[i] != 0.0f) {
        int dst = (int)(pos[i] - flags[i]);  // exclusive scan = inclusive - own flag
        out[dst] = in[i];
    }
}

// Part B3
int compact(const float *d_in, float *d_out, int n) {
    if (n <= 0) return 0;
    float *d_flags = nullptr, *d_pos = nullptr;
    cudaMalloc(&d_flags, n * sizeof(float));
    cudaMalloc(&d_pos, n * sizeof(float));
    cudaMemset(d_pos, 0, n * sizeof(float));

    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    compact_flags_kernel<<<blocks, threads>>>(d_in, d_flags, n);
    scan_large(d_flags, d_pos, n);
    compact_scatter_kernel<<<blocks, threads>>>(d_in, d_flags, d_pos, d_out, n);

    float last = 0.0f;  // STEP 4: the count = last inclusive value
    cudaMemcpy(&last, d_pos + (n - 1), sizeof(float), cudaMemcpyDeviceToHost);

    cudaFree(d_flags);
    cudaFree(d_pos);
    return (int)last;
}
