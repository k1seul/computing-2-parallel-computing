// ex11 — Scan inside one block: Kogge-Stone and Brent-Kung  (REFERENCE SOLUTION)
//
// Try the exercise first: exercises/ex11_scan_block/exercise.cu

#include <cuda_runtime.h>

#define SECTION_SIZE 1024

// Part A
__global__ void KS_scan_kernel(const float *X, float *Y, int input_size) {
    __shared__ float XY[SECTION_SIZE];

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = threadIdx.x;

    XY[j] = (i < input_size) ? X[i] : 0.0f;  // STEP 1: 0 past the end

    for (unsigned int stride = 1; stride < blockDim.x; stride *= 2) {  // STEP 2
        __syncthreads();             // the previous step's writes are visible
        float temp = 0.0f;           // initialised (the slide forgets this)
        if (j >= stride) temp = XY[j - stride];
        __syncthreads();             // everybody has read before anybody writes
        XY[j] += temp;
    }

    if (i < input_size) Y[i] = XY[j];  // STEP 3: the check the slide forgot
}

// Part B
__global__ void KS_scan_double_buffer_kernel(const float *X, float *Y, int input_size) {
    __shared__ float T0[SECTION_SIZE];
    __shared__ float T1[SECTION_SIZE];
    float *source = T0;
    float *destination = T1;

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = threadIdx.x;

    source[j] = (i < input_size) ? X[i] : 0.0f;  // STEP 1

    for (unsigned int stride = 1; stride < blockDim.x; stride *= 2) {
        __syncthreads();  // STEP 2: the only barrier
        if (j >= stride)  // STEP 3
            destination[j] = source[j] + source[j - stride];
        else
            destination[j] = source[j];  // copy, or the value would be two steps old

        float *temp = destination;  // STEP 4: swap
        destination = source;
        source = temp;
    }

    if (i < input_size) Y[i] = source[j];  // STEP 5: newest values are in source
}

// Part C
__global__ void BK_scan_kernel(const float *X, float *Y, int input_size) {
    __shared__ float T[SECTION_SIZE];

    int i = 2 * blockIdx.x * blockDim.x + threadIdx.x;  // first of my two elements

    // STEP 1: two coalesced loads per thread
    T[threadIdx.x] = (i < input_size) ? X[i] : 0.0f;
    T[threadIdx.x + blockDim.x] = (i + blockDim.x < input_size) ? X[i + blockDim.x] : 0.0f;

    // STEP 2: reduction step (lecture code, bound "stride <= blockDim.x" is correct)
    for (unsigned int stride = 1; stride <= blockDim.x; stride *= 2) {
        __syncthreads();
        int index = (threadIdx.x + 1) * 2 * stride - 1;
        if (index < SECTION_SIZE) T[index] += T[index - stride];
    }

    // STEP 3: post-scan step (lecture code)
    for (int stride = SECTION_SIZE / 4; stride > 0; stride /= 2) {
        __syncthreads();
        int index = (threadIdx.x + 1) * stride * 2 - 1;
        if (index + stride < SECTION_SIZE) T[index + stride] += T[index];
    }

    // STEP 4: barrier the slides leave out, then two coalesced writes
    __syncthreads();
    if (i < input_size) Y[i] = T[threadIdx.x];
    if (i + blockDim.x < input_size) Y[i + blockDim.x] = T[threadIdx.x + blockDim.x];
}

void launch_BK_scan(const float *d_X, float *d_Y, int input_size) {
    int threads = SECTION_SIZE / 2;
    int blocks = (input_size + SECTION_SIZE - 1) / SECTION_SIZE;
    if (threads == 0 || blocks == 0) return;
    BK_scan_kernel<<<blocks, threads>>>(d_X, d_Y, input_size);
}

// Part D
long ks_adds(int n) {
    long adds = 0;
    for (int stride = 1; stride < n; stride *= 2)  // blockDim.x = n
        for (int j = 0; j < n; j++)                // every thread of the block
            if (j >= stride) adds++;
    return adds;
}

long bk_adds(int n) {
    long adds = 0;
    int threads = n / 2;  // blockDim.x, SECTION_SIZE = n
    for (int stride = 1; stride <= threads; stride *= 2)
        for (int t = 0; t < threads; t++) {
            int index = (t + 1) * 2 * stride - 1;
            if (index < n) adds++;
        }
    for (int stride = n / 4; stride > 0; stride /= 2)
        for (int t = 0; t < threads; t++) {
            int index = (t + 1) * stride * 2 - 1;
            if (index + stride < n) adds++;
        }
    return adds;
}
