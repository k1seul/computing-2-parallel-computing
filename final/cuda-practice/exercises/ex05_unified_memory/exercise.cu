// ex05 — Unified Memory: synchronization, prefetching and advice   ★☆☆
//
// Lecture : "Memory and Data Locality 2"
//           slides "Unified Memory Example", "How Unified Memory Works",
//           "Simplified Memory Management Code", "Performance Tuning" (both)
// Hints   : exercises/ex05_unified_memory/README.md  (3 levels per part, open one at a time)
// Check   : ./check.sh 05          (and ./check.sh -m 05 for memcheck)
//
// What we do with managed memory (one pointer, valid on CPU and GPU):
//   A  allocate, fill on the CPU, run a kernel, WAIT, read on the CPU, free
//   B  the same, but move the data in bulk with cudaMemPrefetchAsync
//      (to the GPU before the kernel, back to the CPU before the CPU reads)
//   C  tell the driver how the data is used with cudaMemAdvise
//
// The midterm (ex02_unified_grid_stride) already did basic cudaMallocManaged.
// This exercise is about getting the ORDER right and about the tuning APIs.
//
// Fill in every block marked TODO. Everything else is already done for you.
// CUDA_CHECK(...) comes from common/harness.cuh: wrap every runtime call in it.

#include <cuda_runtime.h>

#pragma nv_diag_suppress 550  // silence "set but never used" while the TODOs are empty

// ---------------------------------------------------------------------------
// Given helpers (do not change)
// ---------------------------------------------------------------------------
__device__ __forceinline__ unsigned long long global_ns() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));  // GPU wall clock in ns
    return t;
}

// data[i] = a * data[i] + b. Thread 0 first waits about 20 ms, so the kernel
// is guaranteed to still be running right after the launch returns. This
// makes a missing synchronization show up every time, not just sometimes.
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

// CPU code that touches managed memory directly (no cudaMemcpy anywhere).
void host_init(float* data, int n) {
    for (int i = 0; i < n; ++i) data[i] = (float)(i % 1000);
}

double host_checksum(const float* data, int n) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += data[i];
    return s;
}

// ---------------------------------------------------------------------------
// Part A: the lecture's "CUDA Code with Unified Memory" (sortfile example).
//
//   cudaMallocManaged(&data, N);     <- one pointer for CPU and GPU
//   fread(data, ...);                <- CPU writes it
//   qsort<<<...>>>(data, ...);       <- GPU works on it
//   cudaDeviceSynchronize();         <- !!! the launch returns at once
//   use_data(data);                  <- CPU reads it
//   cudaFree(data);
//
// Return the checksum of data AFTER the kernel  (= sum of 2 * (i % 1000) + 1).
// ---------------------------------------------------------------------------
double managed_checksum(int n) {
    size_t bytes = (size_t)n * sizeof(float);
    float* data = nullptr;

    // STEP 1: allocate `bytes` of managed memory into data
    // TODO: CUDA_CHECK(cudaMallocManaged(&data, bytes));
    (void)bytes;
    if (data == nullptr) return 0.0;  // stub guard: keep this line

    // STEP 2 (given): the CPU fills the array, straight through the pointer
    host_init(data, n);

    // STEP 3: launch scale_add(data, n, 2.0f, 1.0f) with 256 threads per block
    //         and enough blocks to cover n
    // TODO

    // STEP 4: the CPU must not read data before the GPU is done
    // TODO

    // STEP 5 (given): the CPU reads every element
    double sum = host_checksum(data, n);

    // STEP 6: free managed memory (cudaFree, the same call as for cudaMalloc)
    // TODO
    return sum;
}

// ---------------------------------------------------------------------------
// Part B: prefetching (slide "Performance Tuning": cudaMemPrefetchAsync).
//
// Without prefetching, the first GPU access to each page causes a page fault,
// and the page moves on demand. That is slow. cudaMemPrefetchAsync moves the
// whole range in bulk, like a cudaMemcpyAsync, and it is ordered in a stream:
//
//   cudaMemPrefetchAsync(ptr, bytes, device, stream);          // -> GPU `device`
//   cudaMemPrefetchAsync(ptr, bytes, cudaCpuDeviceId, stream); // -> CPU
//
// The test allocates and fills `data` (managed memory), then calls B1, then
// B2, and then reads data on the CPU immediately.
// ---------------------------------------------------------------------------

// B1: prefetch data to the GPU, then launch the kernel. Both in `stream`.
//     Do NOT synchronize here.
void prefetch_to_gpu_and_run(float* data, int n, int device, cudaStream_t stream) {
    size_t bytes = (size_t)n * sizeof(float);

    // STEP 1: prefetch [data, data + n) to `device` in `stream`
    // TODO

    // STEP 2: launch scale_add(data, n, 2.0f, 1.0f) in `stream`
    //         <<<blocks, 256, shared-memory bytes = 0, stream>>>
    // TODO
    (void)bytes;
    (void)data;
    (void)n;
    (void)device;
    (void)stream;
}

// B2: prefetch data back to the CPU (in `stream`, after the kernel), then
//     wait until the stream is done, so the CPU can read right away.
void prefetch_to_cpu_and_wait(float* data, int n, cudaStream_t stream) {
    size_t bytes = (size_t)n * sizeof(float);

    // STEP 1: prefetch to cudaCpuDeviceId in `stream`
    // TODO

    // STEP 2: block the host until everything in `stream` has finished
    // TODO
    (void)bytes;
    (void)data;
    (void)n;
    (void)stream;
}

// ---------------------------------------------------------------------------
// Part C: hints for the driver (slide "Performance Tuning": cudaMemAdvise).
//
//   cudaMemAdvise(ptr, bytes, advice, device);
//
//   cudaMemAdviseSetReadMostly         "read duplication": every processor that
//                                      reads gets its own read-only copy
//                                      (device argument is ignored)
//   cudaMemAdviseSetPreferredLocation  "best location": keep the pages on
//                                      `device` if possible
//   cudaMemAdviseSetAccessedBy         "mapping": `device` keeps a mapping to
//                                      the pages, so its accesses do not fault
//
// A kernel will READ `in` and WRITE `out`; afterwards the CPU reads `out`.
// Give these three hints:
//   in : read-mostly
//   out: preferred location = the GPU `device`
//   out: accessed by the CPU (cudaCpuDeviceId), so the CPU can read the
//        results through a mapping instead of faulting the pages back
// ---------------------------------------------------------------------------
void advise_for_gpu(const float* in, float* out, int n, int device) {
    size_t bytes = (size_t)n * sizeof(float);

    // STEP 1: in  -> cudaMemAdviseSetReadMostly
    // STEP 2: out -> cudaMemAdviseSetPreferredLocation on `device`
    // STEP 3: out -> cudaMemAdviseSetAccessedBy cudaCpuDeviceId
    // TODO
    (void)bytes;
    (void)in;
    (void)out;
    (void)n;
    (void)device;
}
