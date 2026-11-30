#include "harness.cuh"

#ifndef STUDENT_SRC
#define STUDENT_SRC "exercise.cu"
#endif
#include STUDENT_SRC

using namespace harness;

int main() {
    Suite s("ex03 two elements per thread");

    typedef void (*Kernel)(const float*, const float*, float*, int);
    struct { const char* name; Kernel k; } kernels[] = {
        {"A: vec_add_sections", vec_add_sections},
        {"B: vec_add_adjacent", vec_add_adjacent}};

    const int sizes[] = {1, 511, 512, 513, 100001, 1 << 24};
    const int threads = 256;
    for (auto& kk : kernels) {
        bool ok = true;
        for (int n : sizes) {
            auto a = random_floats(n, 7), b = random_floats(n, 8);
            std::vector<float> ref(n);
            for (int i = 0; i < n; ++i) ref[i] = a[i] + b[i];
            DeviceBuffer<float> da(a), db(b), dc(n + 64);  // +64 = guard zone
            dc.fill_bytes(0xFF);
            int blocks = (n + 2 * threads - 1) / (2 * threads);
            kk.k<<<blocks, threads>>>(da.ptr, db.ptr, dc.ptr, n);
            CUDA_CHECK_KERNEL();
            auto c = dc.download();
            if (!compare_float(ref.data(), c.data(), n)) {
                std::printf("      (n = %d)\n", n);
                ok = false;
            }
            for (int g = n; g < n + 64; ++g)
                if (!std::isnan(c[g])) {
                    std::printf("      wrote past the end at [%d] (n = %d)\n", g, n);
                    ok = false;
                    break;
                }
        }
        s.record(ok, std::string(kk.name) + "  (sizes 1 .. 16M, incl. odd n)");
    }

    // Informational timing
    if (benchmarks_enabled()) {
        const int n = 1 << 25;
        DeviceBuffer<float> da(n), db(n), dc(n);
        da.fill_bytes(0); db.fill_bytes(0);
        int blocks = (n + 2 * threads - 1) / (2 * threads);
        for (auto& kk : kernels) {
            float ms = time_ms([&] { kk.k<<<blocks, threads>>>(da.ptr, db.ptr, dc.ptr, n); });
            double gbs = 3.0 * n * sizeof(float) / (ms * 1e6);
            std::printf("  [INFO] %-22s %.3f ms  (%.0f GB/s effective)\n", kk.name,
                        ms, gbs);
        }
    }

    char ans = coalesced_choice();
    if (ans != 'a' && ans != '?')
        std::printf("      hint: with your choice, how far apart are the i values of "
                    "threadIdx.x = 0 and 1?\n");
    s.record(ans == 'a', "C: coalesced_choice()");
    return s.finish();
}
