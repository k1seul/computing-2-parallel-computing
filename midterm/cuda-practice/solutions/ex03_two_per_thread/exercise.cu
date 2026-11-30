// ex03 — Two output elements per thread (reference solution)
#include <cuda_runtime.h>

__global__ void vec_add_sections(const float* A, const float* B, float* C,
                                 int n) {
    // Block b starts at element b * (2 * blockDim.x).
    int i = blockIdx.x * blockDim.x * 2 + threadIdx.x;
    if (i < n) C[i] = A[i] + B[i];
    int j = i + blockDim.x;  // same thread, second section
    if (j < n) C[j] = A[j] + B[j];
    // Both accesses are coalesced: neighbouring threads touch neighbouring
    // addresses in each of the two statements.
}

__global__ void vec_add_adjacent(const float* A, const float* B, float* C,
                                 int n) {
    int i = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    if (i < n) C[i] = A[i] + B[i];
    if (i + 1 < n) C[i + 1] = A[i + 1] + B[i + 1];
    // Each statement alone has stride-2 accesses across a warp (half of every
    // fetched segment is unused); caches recover most of it for the second.
}

char coalesced_choice() {
    // (a): thread t -> base + t, consecutive threads hit consecutive floats.
    // (b) has stride 2, (c)/(d) stride by blockDim.x across threads.
    return 'a';
}
