// ex05 — Unified Memory: synchronization, prefetching and advice  (REFERENCE SOLUTION)
//
// Try the exercise first: exercises/ex05_unified_memory/exercise.cu

#include <cuda_runtime.h>

// Given helpers ------------------------------------------------------------
__device__ __forceinline__ unsigned long long global_ns() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

__global__ void scale_add(float* data, int n, float a, float b) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (i == 0) {  // element 0 is deliberately slow (about 20 ms)
        unsigned long long t0 = global_ns();
        while (global_ns() - t0 < 20000000ull) {
        }
    }
    data[i] = a * data[i] + b;
}

void host_init(float* data, int n) {
    for (int i = 0; i < n; ++i) data[i] = (float)(i % 1000);
}

double host_checksum(const float* data, int n) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += data[i];
    return s;
}

// Part A
double managed_checksum(int n) {
    size_t bytes = (size_t)n * sizeof(float);
    float* data = nullptr;

    CUDA_CHECK(cudaMallocManaged(&data, bytes));                 // STEP 1
    if (data == nullptr) return 0.0;

    host_init(data, n);                                          // STEP 2 (given)

    scale_add<<<(n + 255) / 256, 256>>>(data, n, 2.0f, 1.0f);   // STEP 3
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaDeviceSynchronize());                         // STEP 4

    double sum = host_checksum(data, n);                         // STEP 5 (given)

    CUDA_CHECK(cudaFree(data));                                  // STEP 6
    return sum;
}

// Part B1
void prefetch_to_gpu_and_run(float* data, int n, int device, cudaStream_t stream) {
    size_t bytes = (size_t)n * sizeof(float);
    CUDA_CHECK(cudaMemPrefetchAsync(data, bytes, device, stream));       // STEP 1
    scale_add<<<(n + 255) / 256, 256, 0, stream>>>(data, n, 2.0f, 1.0f);  // STEP 2
    CUDA_CHECK(cudaGetLastError());
}

// Part B2
void prefetch_to_cpu_and_wait(float* data, int n, cudaStream_t stream) {
    size_t bytes = (size_t)n * sizeof(float);
    CUDA_CHECK(cudaMemPrefetchAsync(data, bytes, cudaCpuDeviceId, stream));  // STEP 1
    CUDA_CHECK(cudaStreamSynchronize(stream));                               // STEP 2
}

// Part C
void advise_for_gpu(const float* in, float* out, int n, int device) {
    size_t bytes = (size_t)n * sizeof(float);
    CUDA_CHECK(cudaMemAdvise(in, bytes, cudaMemAdviseSetReadMostly, device));             // STEP 1
    CUDA_CHECK(cudaMemAdvise(out, bytes, cudaMemAdviseSetPreferredLocation, device));     // STEP 2
    CUDA_CHECK(cudaMemAdvise(out, bytes, cudaMemAdviseSetAccessedBy, cudaCpuDeviceId));   // STEP 3
}
