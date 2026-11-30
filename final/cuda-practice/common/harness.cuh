// harness.cuh — shared test utilities for every exercise.
//
// You do NOT need to edit this file. Each exercise has a `test.cu` that
// #includes your `exercise.cu` (or the reference solution) and uses the
// helpers below to compare GPU results against a CPU reference.
#pragma once

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

// ---------------------------------------------------------------------------
// Error checking
// ---------------------------------------------------------------------------
// Wrap every CUDA runtime call: CUDA_CHECK(cudaMalloc(&p, bytes));
#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t err__ = (call);                                           \
        if (err__ != cudaSuccess) {                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s (%s)\n", __FILE__,  \
                         __LINE__, cudaGetErrorString(err__),                 \
                         cudaGetErrorName(err__));                            \
            std::exit(2);                                                     \
        }                                                                     \
    } while (0)

// Call right after a kernel launch: catches bad launch configs (sync=false)
// and errors raised while the kernel ran (sync=true).
#define CUDA_CHECK_KERNEL()                                                   \
    do {                                                                      \
        CUDA_CHECK(cudaGetLastError());                                       \
        CUDA_CHECK(cudaDeviceSynchronize());                                  \
    } while (0)

// ---------------------------------------------------------------------------
// Tiny test framework
// ---------------------------------------------------------------------------
namespace harness {

struct Suite {
    std::string name;
    int passed = 0;
    int failed = 0;

    explicit Suite(const char* n) : name(n) {
        // keep our output and CUDA error messages (stderr) in order
        std::setvbuf(stdout, nullptr, _IOLBF, 0);
        std::printf("=== %s ===\n", n);
    }

    void record(bool ok, const std::string& what) {
        if (ok) {
            ++passed;
            std::printf("  [PASS] %s\n", what.c_str());
        } else {
            ++failed;
            std::printf("  [FAIL] %s\n", what.c_str());
        }
    }

    // Returns the process exit code: 0 if everything passed.
    int finish() const {
        std::printf("--- %s: %d passed, %d failed ---\n", name.c_str(), passed,
                    failed);
        return failed == 0 ? 0 : 1;
    }
};

// Compare floats with a mixed absolute/relative tolerance. Prints up to
// `max_report` mismatches so you can see *where* your kernel went wrong.
inline bool compare_float(const float* ref, const float* got, size_t n,
                          float tol = 1e-4f, int max_report = 5) {
    size_t bad = 0;
    for (size_t i = 0; i < n; ++i) {
        float diff = std::fabs(ref[i] - got[i]);
        float lim = tol * std::fmax(1.0f, std::fabs(ref[i]));
        if (!(diff <= lim)) {  // also catches NaN
            if (bad < (size_t)max_report)
                std::printf("      mismatch at [%zu]: expected %.6f, got %.6f\n",
                            i, ref[i], got[i]);
            ++bad;
        }
    }
    if (bad > 0)
        std::printf("      %zu / %zu elements wrong\n", bad, n);
    return bad == 0;
}

template <typename T>
inline bool compare_exact(const T* ref, const T* got, size_t n,
                          int max_report = 5) {
    size_t bad = 0;
    for (size_t i = 0; i < n; ++i) {
        if (ref[i] != got[i]) {
            if (bad < (size_t)max_report)
                std::printf("      mismatch at [%zu]: expected %lld, got %lld\n",
                            i, (long long)ref[i], (long long)got[i]);
            ++bad;
        }
    }
    if (bad > 0)
        std::printf("      %zu / %zu elements wrong\n", bad, n);
    return bad == 0;
}

inline std::vector<float> random_floats(size_t n, unsigned seed = 42,
                                        float lo = -1.0f, float hi = 1.0f) {
    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> v(n);
    for (auto& x : v) x = dist(gen);
    return v;
}

// Uniform integers in [lo, hi] (inclusive).
inline std::vector<int> random_ints(size_t n, unsigned seed = 42, int lo = 0,
                                    int hi = 100) {
    std::mt19937 gen(seed);
    std::uniform_int_distribution<int> dist(lo, hi);
    std::vector<int> v(n);
    for (auto& x : v) x = dist(gen);
    return v;
}

// Out-of-bounds write detector. Allocate a DeviceBuffer with `valid + extra`
// elements, call fill_bytes(0xFF) before the kernel, download afterwards, and
// check that every element at index >= valid still has all bytes == 0xFF.
template <typename T>
inline bool tail_untouched(const std::vector<T>& v, size_t valid,
                           const char* what = "output") {
    const unsigned char* p = reinterpret_cast<const unsigned char*>(v.data());
    for (size_t b = valid * sizeof(T); b < v.size() * sizeof(T); ++b) {
        if (p[b] != 0xFF) {
            std::printf("      out-of-bounds write: %s[%zu] was modified "
                        "(only %zu elements are valid)\n",
                        what, b / sizeof(T), valid);
            return false;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// GPU timing with CUDA events (kernel launches are asynchronous, so CPU
// timers would measure only the launch overhead unless you synchronize).
// ---------------------------------------------------------------------------
struct GpuTimer {
    cudaEvent_t start_, stop_;
    GpuTimer() {
        CUDA_CHECK(cudaEventCreate(&start_));
        CUDA_CHECK(cudaEventCreate(&stop_));
    }
    ~GpuTimer() {
        cudaEventDestroy(start_);
        cudaEventDestroy(stop_);
    }
    void start() { CUDA_CHECK(cudaEventRecord(start_)); }
    float stop_ms() {
        CUDA_CHECK(cudaEventRecord(stop_));
        CUDA_CHECK(cudaEventSynchronize(stop_));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start_, stop_));
        return ms;
    }
};

// Benchmarks are skipped when HARNESS_NO_BENCH is set (check.sh sets it for
// compute-sanitizer runs, which are 10-100x slower).
inline bool benchmarks_enabled() { return std::getenv("HARNESS_NO_BENCH") == nullptr; }

// Time `fn` (which should launch one or more kernels), averaged over `reps`.
template <typename F>
inline float time_ms(F fn, int reps = 10) {
    fn();  // warm-up
    CUDA_CHECK_KERNEL();
    GpuTimer t;
    t.start();
    for (int r = 0; r < reps; ++r) fn();
    float ms = t.stop_ms() / reps;
    CUDA_CHECK(cudaGetLastError());
    return ms;
}

// RAII device buffer so tests never leak memory, even on early return.
template <typename T>
struct DeviceBuffer {
    T* ptr = nullptr;
    size_t n = 0;
    explicit DeviceBuffer(size_t count) : n(count) {
        CUDA_CHECK(cudaMalloc(&ptr, count * sizeof(T)));
    }
    DeviceBuffer(const std::vector<T>& host) : DeviceBuffer(host.size()) {
        upload(host);
    }
    ~DeviceBuffer() { cudaFree(ptr); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    void upload(const std::vector<T>& host) {
        CUDA_CHECK(cudaMemcpy(ptr, host.data(), n * sizeof(T),
                              cudaMemcpyHostToDevice));
    }
    std::vector<T> download() const {
        std::vector<T> host(n);
        CUDA_CHECK(cudaMemcpy(host.data(), ptr, n * sizeof(T),
                              cudaMemcpyDeviceToHost));
        return host;
    }
    void fill_bytes(int value) {
        CUDA_CHECK(cudaMemset(ptr, value, n * sizeof(T)));
    }
};

// RAII pinned (page-locked) host buffer: required for cudaMemcpyAsync to be
// truly asynchronous and to overlap with kernels in other streams.
template <typename T>
struct PinnedBuffer {
    T* ptr = nullptr;
    size_t n = 0;
    explicit PinnedBuffer(size_t count) : n(count) {
        CUDA_CHECK(cudaMallocHost(&ptr, count * sizeof(T)));
    }
    ~PinnedBuffer() { cudaFreeHost(ptr); }
    PinnedBuffer(const PinnedBuffer&) = delete;
    PinnedBuffer& operator=(const PinnedBuffer&) = delete;
    T& operator[](size_t i) { return ptr[i]; }
    const T& operator[](size_t i) const { return ptr[i]; }
};

}  // namespace harness
