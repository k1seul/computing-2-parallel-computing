// ex02 checker — do not edit. Compares against a CPU reference.
#include "harness.cuh"

#include <algorithm>
#include <climits>

#ifndef STUDENT_SRC
#define STUDENT_SRC "exercise.cu"
#endif
#include STUDENT_SRC

using namespace harness;

static const int SIZES[] = {1, 31, 32, 33, 1000, 100003};

// ---------------------------------------------------------------- Part A
static bool check_part_a() {
    const int extra = 64;
    unsigned seed = 1;
    for (int n : SIZES) {
        auto in = random_floats(n, seed++);
        DeviceBuffer<float> din(in), dout(n + extra);
        dout.fill_bytes(0xFF);
        allreduce_kernel<<<(n + 255) / 256, 256>>>(din.ptr, dout.ptr, n);
        CUDA_CHECK_KERNEL();
        auto out = dout.download();
        std::vector<float> ref(n);
        for (int w = 0; w * 32 < n; ++w) {
            double s = 0.0;
            for (int i = w * 32; i < n && i < (w + 1) * 32; ++i) s += in[i];
            for (int i = w * 32; i < n && i < (w + 1) * 32; ++i) ref[i] = (float)s;
        }
        bool ok = compare_float(ref.data(), out.data(), n, 1e-4f, 3) && tail_untouched(out, n, "out");
        if (!ok) {
            std::printf("      (failing case: n = %d; every lane must hold its warp's total)\n", n);
            return false;
        }
    }
    return true;
}

// ---------------------------------------------------------------- Part B
static bool check_part_b() {
    const int extra = 64;
    unsigned seed = 100;
    for (int n : SIZES) {
        auto in = random_floats(n, seed++);
        DeviceBuffer<float> din(in), dout(n + extra);
        dout.fill_bytes(0xFF);
        scan_kernel<<<(n + 255) / 256, 256>>>(din.ptr, dout.ptr, n);
        CUDA_CHECK_KERNEL();
        auto out = dout.download();
        std::vector<float> ref(n);
        double s = 0.0;
        for (int i = 0; i < n; ++i) {
            if (i % 32 == 0) s = 0.0;  // each warp segment starts again at 0
            s += in[i];
            ref[i] = (float)s;
        }
        bool ok = compare_float(ref.data(), out.data(), n, 1e-4f, 3) && tail_untouched(out, n, "out");
        if (!ok) {
            std::printf("      (failing case: n = %d; out[i] = in[32*(i/32)] + ... + in[i])\n", n);
            return false;
        }
    }
    return true;
}

// ---------------------------------------------------------------- Part C
static bool run_max(const std::vector<int>& v, const char* what) {
    int n = (int)v.size();
    DeviceBuffer<int> dv(v), dr(std::vector<int>{INT_MIN});
    global_max_warp<<<(n + 255) / 256, 256>>>(dv.ptr, n, dr.ptr);
    CUDA_CHECK_KERNEL();
    int got = dr.download()[0];
    int ref = INT_MIN;
    for (int x : v) ref = std::max(ref, x);
    if (got != ref) {
        std::printf("      n = %d (%s): expected max %d, got %d\n", n, what, ref, got);
        return false;
    }
    return true;
}

static bool check_part_c() {
    unsigned seed = 200;
    for (int n : {1, 31, 32, 33, 1000, (1 << 20) + 7}) {
        if (!run_max(random_ints(n, seed++, -1000000000, 1000000000), "random")) return false;
    }
    // all values negative, n not a multiple of 32: padding with 0 would win
    if (!run_max(random_ints(1000, 7, -100000, -1), "all negative")) return false;
    // the maximum sits in the partial last warp
    auto v = random_ints(1000, 8, -1000, 1000);
    v[999] = 123456;
    if (!run_max(v, "max in the last, partial warp")) return false;
    return true;
}

// ---------------------------------------------------------------- Part D
static bool check_part_d() {
    for (int blocks : {1, 4, 100}) {
        int n = blocks * 32;
        auto in = random_floats(n, 300 + blocks);
        DeviceBuffer<float> din(in), dout(n);
        dout.fill_bytes(0xFF);
        warp_transpose<<<blocks, 32>>>(din.ptr, dout.ptr);
        CUDA_CHECK_KERNEL();
        auto out = dout.download();
        std::vector<float> ref(n);
        for (int b = 0; b < blocks; ++b)
            for (int t = 0; t < 32; ++t) ref[b * 32 + t] = in[b * 32 + (t % 4) * 8 + t / 4];
        if (!compare_float(ref.data(), out.data(), n, 0.0f, 3)) {
            std::printf("      (failing case: %d block(s); out[t] = in[(t %% 4) * 8 + t / 4])\n", blocks);
            return false;
        }
    }
    return true;
}

int main() {
    Suite s("ex02 warp primitives");

    s.record(check_part_a(), "A: warp_allreduce_sum  (__shfl_xor_sync butterfly: every lane gets the sum)");
    s.record(check_part_b(), "B: warp_inclusive_scan  (__shfl_up_sync, add only if lane >= d)");
    s.record(check_part_c(), "C: global_max_warp  (INT_MIN padding, __reduce_max_sync, lane 0 atomicMax)");
    s.record(check_part_d(), "D: warp_transpose  (write, __syncwarp(), read transposed; run -r too)");

    if (benchmarks_enabled() && s.failed == 0) {
        const int n = 1 << 24;
        auto v = random_ints(n, 9, -1000000000, 1000000000);
        DeviceBuffer<int> dv(v), dr(1);
        int blocks = (n + 255) / 256;
        float ms_naive = time_ms([&] { global_max_naive<<<blocks, 256>>>(dv.ptr, n, dr.ptr); });
        float ms_warp = time_ms([&] { global_max_warp<<<blocks, 256>>>(dv.ptr, n, dr.ptr); });
        std::printf("  [INFO] max of 2^24 ints: naive %.3f ms, warp-level %.3f ms (x%.2f)\n", ms_naive, ms_warp,
                    ms_naive / ms_warp);
        std::printf("  [INFO] (atomicMax calls in source: naive %d, warp-level %d. Similar times are normal here:\n"
                    "  [INFO]  nvcc already turns an atomicMax on ONE address into a warp reduction\n"
                    "  [INFO]  plus one atomic per warp. See: cuobjdump -sass <binary> | grep REDUX)\n",
                    n, n / 32);
    }
    return s.finish();
}
