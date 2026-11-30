// ex03 — Memory coalescing: strided access, AoS vs SoA  (REFERENCE SOLUTION)
//
// Try the exercise first: exercises/ex03_coalescing_aos_soa/exercise.cu

#include <cuda_runtime.h>

#include <set>

#define BLOCK 256

struct AoS {
    int key;
    int value;
    int flag;
};

struct SoA {
    int* keys;
    int* values;
    int* flags;
};

__host__ __device__ inline int transform_key(int key) { return 3 * key + 1; }

// Given: the lecture's AoS read (12-byte stride between neighbouring threads).
__global__ void read_keys_aos(const AoS* d_AoS_data, int* out, int n) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < n) out[i] = transform_key(d_AoS_data[i].key);
}

// Part A1
void aos_to_soa(const AoS* h_AoS_data, int n, int* h_keys, int* h_values, int* h_flags) {
    for (int i = 0; i < n; ++i) {
        h_keys[i] = h_AoS_data[i].key;
        h_values[i] = h_AoS_data[i].value;
        h_flags[i] = h_AoS_data[i].flag;
    }
}

// Part A2
SoA upload_soa(const int* h_keys, const int* h_values, const int* h_flags, int n) {
    SoA d_SoA_data;
    size_t bytes = (size_t)n * sizeof(int);
    cudaMalloc(&d_SoA_data.keys, bytes);
    cudaMalloc(&d_SoA_data.values, bytes);
    cudaMalloc(&d_SoA_data.flags, bytes);

    cudaMemcpy(d_SoA_data.keys, h_keys, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_SoA_data.values, h_values, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_SoA_data.flags, h_flags, bytes, cudaMemcpyHostToDevice);
    return d_SoA_data;
}

void free_soa(SoA& d_SoA_data) {
    cudaFree(d_SoA_data.keys);
    cudaFree(d_SoA_data.values);
    cudaFree(d_SoA_data.flags);
    d_SoA_data.keys = d_SoA_data.values = d_SoA_data.flags = nullptr;
}

// Part A3: index of the form keys[X + threadIdx.x] -> 4-byte stride, coalesced.
__global__ void read_keys_soa(SoA d_SoA_data, int* out, int n) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < n) out[i] = transform_key(d_SoA_data.keys[i]);
}

// Part B
double coalescing_efficiency(int stride_elems, int elem_bytes) {
    std::set<long long> sectors;
    for (int lane = 0; lane < 32; ++lane) {
        long long addr = (long long)lane * stride_elems * elem_bytes;
        sectors.insert(addr / 32);
    }
    double useful = 32.0 * elem_bytes;
    double fetched = 32.0 * (double)sectors.size();
    return useful / fetched;
}

// Given (Part C): lane i reads in[i * stride].
__global__ void strided_copy(const float* in, float* out, int n, int stride) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < n) out[i] = in[(size_t)i * stride];
}

// Part C
double effective_bandwidth_gbs(double useful_bytes, double ms) {
    return useful_bytes / (ms * 1e6);
}
