// ex03 — Memory coalescing: strided access, AoS vs SoA              ★☆☆
//
// Lecture : "Performance Considerations"
//           slides "DRAM Burst – A System View", "Memory Coalescing",
//           "Un-coalesced Accesses", "Determine Coalesced Accesses",
//           "Example: Strided Accesses", "Example: Array of Structures",
//           "Example: AoS vs. SoA"
// Hints   : exercises/ex03_coalescing_aos_soa/README.md  (3 levels per part, open one at a time)
// Check   : ./check.sh 03
//
// What we compute:
//   A: the lecture's AoS -> SoA layout change, and a kernel that reads keys[i]
//      (4-byte stride) instead of d_AoS_data[i].key (12-byte stride).
//   B: a host "coalescing calculator": for one warp of 32 lanes, how many
//      32-byte memory sectors are touched, and what fraction of them is used.
//   C: effective bandwidth in GB/s, then the test measures a strided copy.
//
// Fill in every block marked TODO. Everything else is already done for you.

#include <cuda_runtime.h>

#include <set>

#define BLOCK 256  // threads per block for every kernel in this file

// The lecture's two layouts (slide "Example: Array of Structures").
struct AoS {        // Array of Structures: d_AoS_data[i].key, .value, .flag
    int key;        // sizeof(AoS) == 12 bytes
    int value;
    int flag;
};

struct SoA {        // Structure of Arrays: one array per field
    int* keys;      // d_SoA_data.keys[i]
    int* values;
    int* flags;
};

// The "work" done per element (same for both layouts).
__host__ __device__ inline int transform_key(int key) { return 3 * key + 1; }

// GIVEN: the lecture's AoS read. Lane i reads 4 bytes at byte offset 12 * i,
// so a warp touches 32 * 12 = 384 bytes to use 128 of them.
__global__ void read_keys_aos(const AoS* d_AoS_data, int* out, int n) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < n) out[i] = transform_key(d_AoS_data[i].key);  // 12-byte stride
}

// ---------------------------------------------------------------------------
// Part A1: convert the layout on the HOST (plain C loop, no CUDA).
//   h_AoS_data[i] = {key, value, flag}  ->  h_keys[i], h_values[i], h_flags[i]
// ---------------------------------------------------------------------------
void aos_to_soa(const AoS* h_AoS_data, int n, int* h_keys, int* h_values, int* h_flags) {
    for (int i = 0; i < n; ++i) {
        // TODO: 3 lines, one per field
    }
    (void)h_AoS_data;
    (void)h_keys;
    (void)h_values;
    (void)h_flags;
}

// ---------------------------------------------------------------------------
// Part A2: put the three host arrays on the device.
// The SoA struct itself stays on the HOST; only the three arrays it points to
// live in device memory. We pass the struct BY VALUE to the kernel (three
// pointers = 24 bytes of kernel arguments), so it needs no cudaMemcpy itself.
// (The lecture writes "SoA *d_SoA_data" and "d_SoA_data->keys[i]"; that only
//  works if you also copy the struct to the device. By value is simpler.)
// ---------------------------------------------------------------------------
SoA upload_soa(const int* h_keys, const int* h_values, const int* h_flags, int n) {
    SoA d_SoA_data;
    size_t bytes = (size_t)n * sizeof(int);
    cudaMalloc(&d_SoA_data.keys, bytes);  // allocation is done for you
    cudaMalloc(&d_SoA_data.values, bytes);
    cudaMalloc(&d_SoA_data.flags, bytes);

    // TODO: 3 x cudaMemcpy(destination, source, bytes, cudaMemcpyHostToDevice)
    (void)h_keys;
    (void)h_values;
    (void)h_flags;
    return d_SoA_data;
}

// GIVEN: frees what upload_soa allocated (the test calls it).
void free_soa(SoA& d_SoA_data) {
    cudaFree(d_SoA_data.keys);
    cudaFree(d_SoA_data.values);
    cudaFree(d_SoA_data.flags);
    d_SoA_data.keys = d_SoA_data.values = d_SoA_data.flags = nullptr;
}

// ---------------------------------------------------------------------------
// Part A3: the SoA version of read_keys_aos. Same output, but lane i reads
// keys[i], so neighbouring lanes are 4 bytes apart (fully coalesced).
// Launched by the test with BLOCK threads and ceil(n / BLOCK) blocks.
// ---------------------------------------------------------------------------
__global__ void read_keys_soa(SoA d_SoA_data, int* out, int n) {
    const int i = blockDim.x * blockIdx.x + threadIdx.x;

    // TODO: if i is inside the array, out[i] = transform_key(<this thread's key>);
    (void)d_SoA_data;
    (void)out;
    (void)n;
    (void)i;
}

// ---------------------------------------------------------------------------
// Part B: host-side coalescing calculator (no GPU involved).
//
//   One warp = 32 lanes. Lane i reads one element of elem_bytes bytes at
//       byte address  i * stride_elems * elem_bytes      (lane 0 at address 0)
//   Memory delivers whole 32-byte SECTORS: sector number = address / 32.
//   (Every test case has elem_bytes <= 32 and an aligned address, so one
//    element never straddles two sectors.)
//
//   efficiency = useful bytes / fetched bytes
//              = (32 * elem_bytes) / (number of DISTINCT sectors * 32)
//
//   Examples: stride 1 int -> 4 sectors -> 1.0      stride 2 int -> 0.5
//             stride 3 int (AoS key, float3 .x) -> 12 sectors -> 1/3
//             stride 32 int -> 32 sectors -> 0.125
// ---------------------------------------------------------------------------
double coalescing_efficiency(int stride_elems, int elem_bytes) {
    std::set<long long> sectors;  // a set keeps each sector number only once

    for (int lane = 0; lane < 32; ++lane) {
        // STEP 1: byte address of this lane's element (use long long: it can be large)
        // TODO: long long addr = ...;

        // STEP 2: remember which sector it falls into
        // TODO: sectors.insert(...);
    }

    // STEP 3: useful bytes / fetched bytes (as double!). sectors.size() = distinct sectors.
    (void)stride_elems;
    (void)elem_bytes;
    return 0.0;  // TODO
}

// GIVEN (Part C): lane i reads in[i * stride]. The test times it for
// stride = 1, 2, 4, 8, 16, 32 and prints the bandwidth next to Part B's prediction.
__global__ void strided_copy(const float* in, float* out, int n, int stride) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < n) out[i] = in[(size_t)i * stride];
}

// ---------------------------------------------------------------------------
// Part C: effective bandwidth in GB/s (1 GB = 1e9 bytes), from the number of
// USEFUL bytes a kernel reads + writes and its run time in milliseconds.
//   e.g. 1e9 bytes in 1 ms -> 1000 GB/s
// ---------------------------------------------------------------------------
double effective_bandwidth_gbs(double useful_bytes, double ms) {
    (void)useful_bytes;
    (void)ms;
    return 0.0;  // TODO: one line of arithmetic
}
