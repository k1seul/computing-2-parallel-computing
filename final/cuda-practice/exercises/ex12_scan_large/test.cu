// ex12 checker — do not edit. Compares against a CPU reference.
#include "harness.cuh"

#ifndef STUDENT_SRC
#define STUDENT_SRC "exercise.cu"
#endif
#include STUDENT_SRC

#include <chrono>

using namespace harness;

// Integer values 0..9 stored as floats. Every prefix sum stays below
// 9 * 2^20 < 2^24, so float represents it exactly in ANY order of additions
// and we can compare with tolerance 0.
static std::vector<float> int_floats(size_t n, unsigned seed) {
    auto v = random_ints(n, seed, 0, 9);
    return std::vector<float>(v.begin(), v.end());
}

static std::vector<float> scan_ref(const std::vector<float>& x) {
    std::vector<float> y(x.size());
    double acc = 0.0;
    for (size_t i = 0; i < x.size(); ++i) {
        acc += x[i];
        y[i] = (float)acc;
    }
    return y;
}

static void print_row(const char* what, const std::vector<float>& v, size_t n) {
    std::printf("      %s [", what);
    for (size_t k = 0; k < n; ++k) std::printf(" %g", v[k]);
    std::printf(" ]\n");
}

// ---------------------------------------------------------------------------
// Part A
// ---------------------------------------------------------------------------
static bool scan_case(const std::vector<float>& x, bool show_all) {
    int n = (int)x.size();
    const int extra = 1024;  // guard zone after the valid output
    DeviceBuffer<float> dX(x), dY(n + extra);
    dY.fill_bytes(0xFF);  // NaN: an element nobody writes is wrong
    scan_large(dX.ptr, dY.ptr, n);
    CUDA_CHECK_KERNEL();
    auto y = dY.download();
    auto ref = scan_ref(x);
    bool ok = compare_float(ref.data(), y.data(), n, 0.0f, 3) && tail_untouched(y, n, "Y");
    if (!ok && show_all) {
        print_row("expected", ref, n);
        print_row("got     ", y, n);
    }
    if (!ok) {
        int sections = (n + SECTION_SIZE - 1) / SECTION_SIZE;
        std::printf("      (failing case: input_size = %d, %d section%s of %d)\n", n, sections,
                    sections == 1 ? "" : "s", SECTION_SIZE);
    }
    return ok;
}

static bool check_scan_large() {
    if (!scan_case({3, 1, 7, 0, 4, 1, 6, 3}, true)) return false;  // the lecture's example
    const int sizes[] = {1, 1000, 1023, 1024, 1025, 2047, 2048, 5000, 100003,
                         (1 << 20) - 1, 1 << 20};
    unsigned seed = 1;
    for (int n : sizes)
        if (!scan_case(int_floats(n, seed++), false)) return false;
    return true;
}

// ---------------------------------------------------------------------------
// Part B
// ---------------------------------------------------------------------------
// keep_percent % of the elements are non-zero (values in [1, 2)), the rest 0.
static std::vector<float> sparse_input(size_t n, int keep_percent, unsigned seed) {
    auto payload = random_floats(n, seed, 1.0f, 2.0f);
    auto dice = random_ints(n, seed + 1000, 0, 99);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = (dice[i] < keep_percent) ? payload[i] : 0.0f;
    return v;
}

static bool compact_case(const std::vector<float>& in, bool show_all) {
    int n = (int)in.size();
    std::vector<float> ref;
    for (float v : in)
        if (v != 0.0f) ref.push_back(v);
    int ref_count = (int)ref.size();

    const int extra = 1024;
    DeviceBuffer<float> dIn(in), dOut(n + extra);
    dOut.fill_bytes(0xFF);
    int count = compact(dIn.ptr, dOut.ptr, n);
    CUDA_CHECK_KERNEL();
    auto out = dOut.download();

    bool ok = true;
    if (count != ref_count) {
        std::printf("      compact returned count = %d, expected %d\n", count, ref_count);
        ok = false;
    }
    ok = ok && compare_float(ref.data(), out.data(), ref_count, 0.0f, 3) &&
         tail_untouched(out, ref_count, "out");
    if (!ok && show_all) {
        print_row("expected", ref, ref_count);
        print_row("got     ", out, n);
    }
    if (!ok) std::printf("      (failing case: n = %d, %d elements kept)\n", n, ref_count);
    return ok;
}

static bool check_compact() {
    // the lecture's "Compact Operation" slide: [3 0 7 0 4 1 0 3] -> [3 7 4 1 3]
    if (!compact_case({3, 0, 7, 0, 4, 1, 0, 3}, true)) return false;
    if (!compact_case({5}, true)) return false;   // n = 1, kept
    if (!compact_case({0}, true)) return false;   // n = 1, removed
    struct Case { int n, keep; };
    const Case cases[] = {{1000, 50}, {1025, 10}, {5000, 0}, {5000, 100},
                          {100003, 50}, {1 << 20, 50}, {1 << 20, 3}};
    unsigned seed = 11;
    for (const Case& c : cases)
        if (!compact_case(sparse_input(c.n, c.keep, seed++), false)) return false;
    return true;
}

int main() {
    Suite s("ex12 hierarchical scan + compaction");

    bool a_ok = check_scan_large();
    s.record(a_ok, "A: scan_large  (scan sections + S[blockIdx.x], scan S, add S[blockIdx.x - 1])");

    bool b_ok = false;
    if (a_ok) {
        b_ok = check_compact();
    } else {
        std::printf("      (Part B calls scan_large from Part A: make Part A pass first)\n");
    }
    s.record(b_ok, "B: compact  (flags, scan, out[pos - flag] = in: \"where do I write my output?\")");

    if (benchmarks_enabled() && s.failed == 0) {
        const int n = 1 << 20;
        auto x = int_floats(n, 5);
        DeviceBuffer<float> dX(x), dY(n);

        // scan_large first: a small allocation that stays alive (like dS below)
        // makes later cudaMalloc/cudaFree pairs much cheaper and would hide their cost.
        float ms_gpu = time_ms([&] { scan_large(dX.ptr, dY.ptr, n); });

        // the same three kernels, with S allocated once outside the timing
        const int sections = (n + SECTION_SIZE - 1) / SECTION_SIZE;
        DeviceBuffer<float> dS(sections);
        float ms_kernels = time_ms([&] {
            KS_scan_kernel<<<sections, SECTION_SIZE>>>(dX.ptr, dY.ptr, dS.ptr, n);
            KS_scan_kernel<<<1, SECTION_SIZE>>>(dS.ptr, dS.ptr, nullptr, sections);
            add_sums_kernel<<<sections, SECTION_SIZE>>>(dY.ptr, dS.ptr, n);
        });
        float ms_copy = time_ms([&] {
            CUDA_CHECK(cudaMemcpy(dY.ptr, dX.ptr, (size_t)n * sizeof(float),
                                  cudaMemcpyDeviceToDevice));
        });

        // the lecture's sequential C scan, best of 5 runs
        std::vector<float> y(n);
        double ms_cpu = 1e30;
        for (int r = 0; r < 5; ++r) {
            auto t0 = std::chrono::high_resolution_clock::now();
            y[0] = x[0];
            for (int i = 1; i < n; i++) y[i] = y[i - 1] + x[i];
            auto t1 = std::chrono::high_resolution_clock::now();
            ms_cpu = std::fmin(ms_cpu, std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
        volatile float sink = y[n - 1];
        (void)sink;

        auto sp = sparse_input(n, 50, 77);
        DeviceBuffer<float> dIn(sp), dOut(n);
        float ms_compact = time_ms([&] { compact(dIn.ptr, dOut.ptr, n); });

        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
        std::printf("  [INFO] n = 2^20 floats: scan_large %.3f ms; its 3 kernels alone"
                    " (S allocated once, outside) %.3f ms\n", ms_gpu, ms_kernels);
        std::printf("  [INFO]   (the gap is the cudaMalloc + cudaFree of S in every call;"
                    " real code allocates scratch once)\n");
        std::printf("  [INFO]   CPU sequential scan (the lecture's C loop): %.3f ms\n", ms_cpu);
        std::printf("  [INFO]   device-to-device copy of X (reads n, writes n): %.3f ms. The scan"
                    " moves about 4n floats,\n"
                    "  [INFO]   and all 8 MB of X and Y fit in the %d MB L2 cache: this size does"
                    " not test DRAM bandwidth\n", ms_copy, prop.l2CacheSize >> 20);
        std::printf("  [INFO] compact, n = 2^20, half the elements kept: %.3f ms"
                    " (5 launches, 2 cudaMalloc, 1 cudaMemcpy back)\n", ms_compact);
    }
    return s.finish();
}
