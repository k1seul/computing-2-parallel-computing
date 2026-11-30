#include "harness.cuh"

#ifndef STUDENT_SRC
#define STUDENT_SRC "exercise.cu"
#endif
#include STUDENT_SRC

using namespace harness;

static std::vector<unsigned char> make_data(int n, bool skewed) {
    std::mt19937 gen(17);
    std::vector<unsigned char> d(n);
    for (auto& v : d)  // skewed: 90% of values land in 4 bins (high contention)
        v = skewed && (gen() % 10 != 0) ? (unsigned char)(gen() % 4)
                                        : (unsigned char)(gen() & 0xFF);
    return d;
}

int main() {
    Suite s("ex10 histogram");

    typedef void (*Kernel)(const unsigned char*, int, unsigned int*);

    // Part A: demonstrate the race (informational)
    {
        const int n = 1 << 22;
        auto data = make_data(n, true);
        DeviceBuffer<unsigned char> dd(data);
        DeviceBuffer<unsigned int> dh(NUM_BINS);
        dh.fill_bytes(0);
        histogram_racy<<<120, 256>>>(dd.ptr, n, dh.ptr);
        CUDA_CHECK_KERNEL();
        auto h = dh.download();
        long long total = 0;
        for (auto v : h) total += v;
        std::printf("  [INFO] A: histogram_racy counted %lld of %d elements "
                    "(%.1f%% lost to races)\n", total, n, 100.0 * (n - total) / n);
    }

    struct { const char* name; Kernel k; } kernels[] = {
        {"B: histogram_global_atomic", histogram_global_atomic},
        {"C: histogram_shared", histogram_shared}};
    const int launch[][2] = {{1, 64}, {120, 256}, {64, 1024}};
    const int sizes[] = {1, 1000, 1 << 22, 10000019};

    for (auto& kk : kernels) {
        bool ok = true;
        for (int n : sizes)
            for (bool skew : {false, true})
                for (auto& L : launch) {
                    if (!ok) break;
                    auto data = make_data(n, skew);
                    std::vector<unsigned int> ref(NUM_BINS, 0);
                    for (auto v : data) ref[v]++;
                    DeviceBuffer<unsigned char> dd(data);
                    DeviceBuffer<unsigned int> dh(NUM_BINS);
                    dh.fill_bytes(0);
                    kk.k<<<L[0], L[1]>>>(dd.ptr, n, dh.ptr);
                    CUDA_CHECK_KERNEL();
                    if (!compare_exact(ref.data(), dh.download().data(), NUM_BINS)) {
                        std::printf("      (n = %d, %s data, <<<%d, %d>>>)\n", n,
                                    skew ? "skewed" : "uniform", L[0], L[1]);
                        ok = false;
                    }
                }
        s.record(ok, std::string(kk.name) + "  (exact counts, 24 configs)");
    }

    if (benchmarks_enabled()) {
        const int n = 1 << 26;
        for (bool skew : {false, true}) {
            auto data = make_data(n, skew);
            DeviceBuffer<unsigned char> dd(data);
            DeviceBuffer<unsigned int> dh(NUM_BINS);
            for (auto& kk : kernels) {
                float ms = time_ms([&] { kk.k<<<240, 256>>>(dd.ptr, n, dh.ptr); });
                std::printf("  [INFO] %-28s %-8s %.3f ms\n", kk.name,
                            skew ? "skewed" : "uniform", ms);
            }
        }
    }
    return s.finish();
}
