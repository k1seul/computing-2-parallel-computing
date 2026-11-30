#include "harness.cuh"

#ifndef STUDENT_SRC
#define STUDENT_SRC "exercise.cu"
#endif
#include STUDENT_SRC

using namespace harness;

int main() {
    Suite s("ex05 1D stencil");

    typedef void (*Kernel)(const int*, int*, int);
    struct { const char* name; Kernel k; } kernels[] = {
        {"A: stencil_global", stencil_global},
        {"B: stencil_shared", stencil_shared}};

    const int sizes[] = {1, 5, 128, 129, 1000, 1 << 20, 3000017};
    for (auto& kk : kernels) {
        bool ok = true;
        for (int n : sizes) {
            std::vector<int> in(n), ref(n);
            std::mt19937 gen(12);
            for (auto& v : in) v = (int)(gen() % 100) - 50;
            for (int i = 0; i < n; ++i) {
                int sum = 0;
                for (int o = -RADIUS; o <= RADIUS; ++o)
                    if (i + o >= 0 && i + o < n) sum += in[i + o];
                ref[i] = sum;
            }
            DeviceBuffer<int> din(in), dout(n);
            dout.fill_bytes(0x7F);
            int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
            kk.k<<<blocks, BLOCK_SIZE>>>(din.ptr, dout.ptr, n);
            CUDA_CHECK_KERNEL();
            if (!compare_exact(ref.data(), dout.download().data(), n)) {
                std::printf("      (n = %d)\n", n);
                ok = false;
            }
        }
        s.record(ok, std::string(kk.name) + "  (sizes 1 .. 3M)");
    }

    if (benchmarks_enabled()) {
        const int n = 1 << 25;
        DeviceBuffer<int> din(n), dout(n);
        din.fill_bytes(1);
        int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
        for (auto& kk : kernels) {
            float ms = time_ms([&] { kk.k<<<blocks, BLOCK_SIZE>>>(din.ptr, dout.ptr, n); });
            std::printf("  [INFO] %-20s %.3f ms\n", kk.name, ms);
        }
        std::printf("  [INFO] (L1/L2 caches absorb much of the redundant traffic on "
                    "modern GPUs, so the gap may be small; it grows with RADIUS)\n");
    }
    return s.finish();
}
