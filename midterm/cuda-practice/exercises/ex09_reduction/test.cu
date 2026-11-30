#include "harness.cuh"

#ifndef STUDENT_SRC
#define STUDENT_SRC "exercise.cu"
#endif
#include STUDENT_SRC

using namespace harness;

static bool close_rel(double ref, double got, double tol = 1e-4) {
    return std::fabs(ref - got) <= tol * std::fmax(1.0, std::fabs(ref));
}

int main() {
    Suite s("ex09 reduction");
    const int sizes[] = {1, 255, 256, 257, 100000, 1 << 22, 5000011};

    typedef void (*PartialKernel)(const float*, float*, int);
    struct { const char* name; PartialKernel k; } partial_kernels[] = {
        {"A: reduce_interleaved", reduce_interleaved},
        {"B: reduce_sequential", reduce_sequential}};
    typedef void (*AtomicKernel)(const float*, float*, int);
    struct { const char* name; AtomicKernel k; } atomic_kernels[] = {
        {"C: reduce_atomic", reduce_atomic},
        {"D: reduce_warp_shuffle", reduce_warp_shuffle}};

    for (auto& kk : partial_kernels) {
        bool ok = true;
        for (int n : sizes) {
            auto in = random_floats(n, 15, 0.0f, 1.0f);
            int blocks = (n + BLOCK - 1) / BLOCK;
            std::vector<double> ref(blocks, 0.0);
            for (int i = 0; i < n; ++i) ref[i / BLOCK] += in[i];
            DeviceBuffer<float> din(in), dpart(blocks);
            dpart.fill_bytes(0xFF);
            kk.k<<<blocks, BLOCK>>>(din.ptr, dpart.ptr, n);
            CUDA_CHECK_KERNEL();
            auto part = dpart.download();
            for (int b = 0; b < blocks; ++b)
                if (!close_rel(ref[b], part[b])) {
                    std::printf("      n = %d: partial[%d] expected %.4f, got %.4f\n",
                                n, b, ref[b], part[b]);
                    ok = false;
                    break;
                }
        }
        s.record(ok, std::string(kk.name) + "  (per-block partial sums)");
    }

    for (auto& kk : atomic_kernels) {
        bool ok = true;
        for (int n : sizes) {
            auto in = random_floats(n, 16, 0.0f, 1.0f);
            double ref = 0;
            for (float v : in) ref += v;
            DeviceBuffer<float> din(in), dres(1);
            dres.fill_bytes(0);
            kk.k<<<(n + BLOCK - 1) / BLOCK, BLOCK>>>(din.ptr, dres.ptr, n);
            CUDA_CHECK_KERNEL();
            float got = dres.download()[0];
            if (!close_rel(ref, got, 1e-3)) {
                std::printf("      n = %d: expected %.3f, got %.3f\n", n, ref, got);
                ok = false;
            }
        }
        s.record(ok, std::string(kk.name) + "  (total sum)");
    }

    if (benchmarks_enabled()) {
        const int n = 1 << 26, blocks = n / BLOCK;
        DeviceBuffer<float> din(n), dpart(blocks);
        din.fill_bytes(0);
        for (auto& kk : partial_kernels) {
            float ms = time_ms([&] { kk.k<<<blocks, BLOCK>>>(din.ptr, dpart.ptr, n); });
            std::printf("  [INFO] %-24s %.3f ms (%.0f GB/s)\n", kk.name, ms, n * 4.0 / (ms * 1e6));
        }
        for (auto& kk : atomic_kernels) {
            float ms = time_ms([&] { kk.k<<<blocks, BLOCK>>>(din.ptr, dpart.ptr, n); });
            std::printf("  [INFO] %-24s %.3f ms (%.0f GB/s)\n", kk.name, ms, n * 4.0 / (ms * 1e6));
        }
    }
    return s.finish();
}
