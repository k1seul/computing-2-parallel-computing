// ex05 checker — do not edit. Compares against a CPU reference.
#include "harness.cuh"

#include <chrono>

#ifndef STUDENT_SRC
#define STUDENT_SRC "exercise.cu"
#endif
#include STUDENT_SRC

using namespace harness;

static double expected_sum(int n) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += 2.0 * (i % 1000) + 1.0;
    return s;
}

static double stale_sum(int n) {  // checksum of the data BEFORE the kernel
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += (double)(i % 1000);
    return s;
}

static int last_prefetch_location(const void* p, size_t bytes) {
    int loc = -100;
    CUDA_CHECK(cudaMemRangeGetAttribute(&loc, sizeof(loc), cudaMemRangeAttributeLastPrefetchLocation,
                                        const_cast<void*>(p), bytes));
    return loc;
}

static const char* loc_name(int loc) {
    if (loc == cudaCpuDeviceId) return "cudaCpuDeviceId (-1)";
    if (loc == cudaInvalidDeviceId) return "none (-2)";
    return "a GPU";
}

// ---------------------------------------------------------------- Part A
static bool check_part_a() {
    for (int n : {1000, 1, (1 << 20) + 3}) {
        double got = managed_checksum(n);
        CUDA_CHECK(cudaDeviceSynchronize());
        double ref = expected_sum(n);
        if (got != ref) {
            std::printf("      n = %d: checksum %.0f, expected %.0f\n", n, got, ref);
            if (got != 0.0 && got < ref)
                std::printf("      (the CPU read data while the kernel was still running: missing "
                            "cudaDeviceSynchronize?%s)\n",
                            got == stale_sum(n) ? " This is exactly the checksum BEFORE the kernel." : "");
            return false;
        }
    }
    return true;
}

// ---------------------------------------------------------------- Part B
static bool check_part_b(int device) {
    cudaStream_t s;
    CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    bool ok = true;
    for (int n : {1000, (1 << 20) + 3}) {
        size_t bytes = (size_t)n * sizeof(float);
        float* data = nullptr;
        CUDA_CHECK(cudaMallocManaged(&data, bytes));
        host_init(data, n);

        prefetch_to_gpu_and_run(data, n, device, s);
        int loc1 = last_prefetch_location(data, bytes);
        prefetch_to_cpu_and_wait(data, n, s);
        std::vector<float> got(data, data + n);  // the CPU reads right away
        int loc2 = last_prefetch_location(data, bytes);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaFree(data));

        std::vector<float> ref(n);
        for (int i = 0; i < n; ++i) ref[i] = 2.0f * (i % 1000) + 1.0f;
        if (loc1 != device) {
            std::printf("      after prefetch_to_gpu_and_run the last prefetch went to %s, expected the GPU %d\n",
                        loc_name(loc1), device);
            ok = false;
        } else if (loc2 != cudaCpuDeviceId) {
            std::printf("      after prefetch_to_cpu_and_wait the last prefetch went to %s, expected cudaCpuDeviceId\n",
                        loc_name(loc2));
            ok = false;
        } else if (!compare_float(ref.data(), got.data(), n, 0.0f, 3)) {
            if (got[0] == 0.0f)
                std::printf("      (data[0] still has its old value: the CPU read before the kernel finished.\n"
                            "       Is the kernel in `stream`, and does B2 wait for the stream?)\n");
            ok = false;
        }
        if (!ok) {
            std::printf("      (failing case: n = %d)\n", n);
            break;
        }
    }
    CUDA_CHECK(cudaStreamDestroy(s));
    return ok;
}

// ---------------------------------------------------------------- Part C
__global__ void twice(const float* in, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = 2.0f * in[i];
}

static bool check_part_c(int device) {
    const int n = (1 << 20) + 5;
    size_t bytes = (size_t)n * sizeof(float);
    float *in = nullptr, *out = nullptr;
    CUDA_CHECK(cudaMallocManaged(&in, bytes));
    CUDA_CHECK(cudaMallocManaged(&out, bytes));
    host_init(in, n);

    advise_for_gpu(in, out, n, device);

    int rm_in = -1, rm_out = -1, pl_in = -100, pl_out = -100;
    int ab[8];
    for (int& x : ab) x = cudaInvalidDeviceId;
    CUDA_CHECK(cudaMemRangeGetAttribute(&rm_in, sizeof(int), cudaMemRangeAttributeReadMostly, in, bytes));
    CUDA_CHECK(cudaMemRangeGetAttribute(&rm_out, sizeof(int), cudaMemRangeAttributeReadMostly, out, bytes));
    CUDA_CHECK(cudaMemRangeGetAttribute(&pl_in, sizeof(int), cudaMemRangeAttributePreferredLocation, in, bytes));
    CUDA_CHECK(cudaMemRangeGetAttribute(&pl_out, sizeof(int), cudaMemRangeAttributePreferredLocation, out, bytes));
    CUDA_CHECK(cudaMemRangeGetAttribute(ab, sizeof(ab), cudaMemRangeAttributeAccessedBy, out, bytes));
    bool cpu_maps_out = false;
    for (int x : ab) cpu_maps_out = cpu_maps_out || x == cudaCpuDeviceId;

    twice<<<(n + 255) / 256, 256>>>(in, out, n);
    CUDA_CHECK_KERNEL();
    std::vector<float> got(out, out + n), ref(n);
    for (int i = 0; i < n; ++i) ref[i] = 2.0f * (i % 1000);
    CUDA_CHECK(cudaFree(in));
    CUDA_CHECK(cudaFree(out));

    if (rm_in != 1) {
        std::printf("      `in` is not read-mostly (cudaMemAdviseSetReadMostly on in)\n");
        return false;
    }
    if (rm_out != 0) {
        std::printf("      `out` is read-mostly, but the kernel WRITES it: every write would invalidate the copies\n");
        return false;
    }
    if (pl_out != device) {
        std::printf("      preferred location of `out` is %s, expected the GPU %d\n", loc_name(pl_out), device);
        return false;
    }
    if (pl_in != cudaInvalidDeviceId) {
        std::printf("      `in` has a preferred location, but only `out` should get one\n");
        return false;
    }
    if (!cpu_maps_out) {
        std::printf("      `out` is not marked as accessed by the CPU (cudaMemAdviseSetAccessedBy, cudaCpuDeviceId)\n");
        return false;
    }
    return compare_float(ref.data(), got.data(), n, 0.0f, 3);
}

// ---------------------------------------------------------------- benchmark
__global__ void plain_scale_add(float* data, int n, float a, float b) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) data[i] = a * data[i] + b;
}

static volatile double g_sink;  // keeps the compiler from dropping the timed CPU loops

static double host_ms(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

static void benchmark(int device) {
    const int n = 1 << 24;  // 64 MB
    const size_t bytes = (size_t)n * sizeof(float);
    const int blocks = (n + 255) / 256;
    GpuTimer t;

    // 1) no prefetch: the kernel faults every page over from the CPU
    float* a = nullptr;
    CUDA_CHECK(cudaMallocManaged(&a, bytes));
    host_init(a, n);
    t.start();
    plain_scale_add<<<blocks, 256>>>(a, n, 2.0f, 1.0f);
    float ms_first_touch = t.stop_ms();
    t.start();
    plain_scale_add<<<blocks, 256>>>(a, n, 2.0f, 1.0f);
    float ms_resident = t.stop_ms();
    auto c0 = std::chrono::steady_clock::now();
    g_sink = host_checksum(a, n);  // the CPU faults the pages back
    double ms_host_fault = host_ms(c0);
    CUDA_CHECK(cudaFree(a));

    // 2) prefetch to the GPU, kernel, prefetch back to the CPU
    float* b = nullptr;
    CUDA_CHECK(cudaMallocManaged(&b, bytes));
    host_init(b, n);
    t.start();
    CUDA_CHECK(cudaMemPrefetchAsync(b, bytes, device, 0));
    float ms_pf_gpu = t.stop_ms();
    t.start();
    plain_scale_add<<<blocks, 256>>>(b, n, 2.0f, 1.0f);
    float ms_after_pf = t.stop_ms();
    t.start();
    CUDA_CHECK(cudaMemPrefetchAsync(b, bytes, cudaCpuDeviceId, 0));
    float ms_pf_cpu = t.stop_ms();
    c0 = std::chrono::steady_clock::now();
    g_sink = host_checksum(b, n);
    double ms_host_resident = host_ms(c0);
    CUDA_CHECK(cudaFree(b));

    std::printf("  [INFO] 64 MB managed array, first filled on the CPU:\n");
    std::printf("  [INFO]   no prefetch : kernel %.2f ms (page faults; the same kernel again: %.2f ms)\n",
                ms_first_touch, ms_resident);
    std::printf("  [INFO]   prefetched  : cudaMemPrefetchAsync -> GPU %.2f ms + kernel %.2f ms\n", ms_pf_gpu,
                ms_after_pf);
    std::printf("  [INFO]   CPU reads it back: on-demand faults %.1f ms | prefetch -> CPU %.1f ms + read %.1f ms\n",
                ms_host_fault, ms_pf_cpu, ms_host_resident);
}

int main() {
    Suite s("ex05 unified memory");
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    int cma = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&cma, cudaDevAttrConcurrentManagedAccess, device));

    // Load the kernels now (lazy loading would otherwise do it at the first launch).
    cudaFuncAttributes attr;
    CUDA_CHECK(cudaFuncGetAttributes(&attr, scale_add));

    s.record(check_part_a(), "A: managed_checksum  (cudaMallocManaged, launch, cudaDeviceSynchronize, cudaFree)");
    if (cma) {
        s.record(check_part_b(device),
                 "B: prefetch_to_gpu_and_run + prefetch_to_cpu_and_wait  (cudaMemPrefetchAsync in the stream)");
        s.record(check_part_c(device),
                 "C: advise_for_gpu  (ReadMostly on in, PreferredLocation + AccessedBy on out)");
    } else {
        std::printf("  [INFO] concurrentManagedAccess = 0 on this GPU/OS: prefetching and advice are not\n"
                    "  [INFO] supported here, so Parts B and C (and the timing) are skipped.\n");
    }

    if (benchmarks_enabled() && s.failed == 0 && cma) benchmark(device);
    return s.finish();
}
