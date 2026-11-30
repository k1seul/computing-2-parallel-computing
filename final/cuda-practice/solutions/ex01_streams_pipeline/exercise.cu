// ex01 — Streams, events and a copy/compute pipeline  (REFERENCE SOLUTION)
//
// Try the exercise first: exercises/ex01_streams_pipeline/exercise.cu

#include <cuda_runtime.h>

// Part A (given kernel)
__global__ void consume(const float* d, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = 2.0f * d[i] + 1.0f;
}

// Part A
void copy_then_consume(float* d, const float* h, float* out, int n,
                       cudaStream_t copyStream, cudaStream_t computeStream) {
    size_t bytes = (size_t)n * sizeof(float);
    int block = 256;
    int grid = (n + block - 1) / block;

    cudaEvent_t ready;
    CUDA_CHECK(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));

    CUDA_CHECK(cudaMemcpyAsync(d, h, bytes, cudaMemcpyHostToDevice, copyStream));  // STEP 1
    CUDA_CHECK(cudaEventRecord(ready, copyStream));                                // STEP 2
    CUDA_CHECK(cudaStreamWaitEvent(computeStream, ready, 0));                      // STEP 3
    consume<<<grid, block, 0, computeStream>>>(d, out, n);                         // STEP 4
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaEventDestroy(ready));  // safe: released once the event completes
}

// Part B (given kernel)
__global__ void process(const float* in, float* out, int n, int work) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float x = in[i];
        float y = x;
        for (int k = 0; k < work; k++) y = y * 0.999f + x * 0.001f;
        out[i] = y + 1.0f;
    }
}

// Part B
void pipeline(const float* h_in, float* h_out, float* d_in, float* d_out, int n,
              int nchunks, cudaStream_t* streams, int nstreams, int work) {
    int chunk = (n + nchunks - 1) / nchunks;
    for (int c = 0; c < nchunks; ++c) {
        int offset = c * chunk;                                     // STEP 1
        int count = (n - offset < chunk) ? n - offset : chunk;
        if (count <= 0) continue;
        cudaStream_t s = streams[c % nstreams];
        size_t bytes = (size_t)count * sizeof(float);

        CUDA_CHECK(cudaMemcpyAsync(d_in + offset, h_in + offset, bytes,       // STEP 2
                                   cudaMemcpyHostToDevice, s));
        process<<<(count + 255) / 256, 256, 0, s>>>(d_in + offset,           // STEP 3
                                                    d_out + offset, count, work);
        CUDA_CHECK(cudaMemcpyAsync(h_out + offset, d_out + offset, bytes,     // STEP 4
                                   cudaMemcpyDeviceToHost, s));
    }
}

// Part C
float time_h2d_ms(float* d, const float* h, int n, cudaStream_t s) {
    size_t bytes = (size_t)n * sizeof(float);
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    float ms = 0.0f;

    CUDA_CHECK(cudaEventRecord(start, s));                                       // STEP 1
    CUDA_CHECK(cudaMemcpyAsync(d, h, bytes, cudaMemcpyHostToDevice, s));         // STEP 2
    CUDA_CHECK(cudaEventRecord(stop, s));                                        // STEP 3
    CUDA_CHECK(cudaEventSynchronize(stop));                                      // STEP 4
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));                          // STEP 5

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    return ms;
}
