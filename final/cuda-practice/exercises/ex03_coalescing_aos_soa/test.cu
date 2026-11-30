// ex03 checker — do not edit. Compares against a CPU reference.
#include "harness.cuh"

#ifndef STUDENT_SRC
#define STUDENT_SRC "exercise.cu"
#endif
#include STUDENT_SRC

using namespace harness;

// ---------------------------------------------------------------------------
// Part A: aos_to_soa (host), upload_soa (host -> device), read_keys_soa (kernel)
// ---------------------------------------------------------------------------
static bool check_part_a() {
    const int sizes[] = {1, 255, 256, 257, 100003, 1 << 20};
    const int extra = 64;  // guard zone after the valid output
    unsigned seed = 7;
    for (int n : sizes) {
        auto keys = random_ints(n, seed++, -100000, 100000);
        auto values = random_ints(n, seed++, -100000, 100000);
        auto flags = random_ints(n, seed++, 0, 1);
        std::vector<AoS> aos(n);
        for (int i = 0; i < n; ++i) aos[i] = AoS{keys[i], values[i], flags[i]};

        // A1: host conversion
        std::vector<int> hk(n, 0), hv(n, 0), hf(n, 0);
        aos_to_soa(aos.data(), n, hk.data(), hv.data(), hf.data());
        if (hk != keys || hv != values || hf != flags) {
            const char* which = hk != keys ? "keys" : (hv != values ? "values" : "flags");
            std::printf("      aos_to_soa: h_%s is wrong (n = %d)\n", which, n);
            return false;
        }

        // A2: upload (uses the correct host arrays, so A1 bugs cannot leak in here)
        SoA d = upload_soa(keys.data(), values.data(), flags.data(), n);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) {
            std::printf("      upload_soa: a CUDA call failed with \"%s\" (n = %d).\n"
                        "      Check each cudaMemcpy: (destination, source, bytes, cudaMemcpyHostToDevice)\n",
                        cudaGetErrorString(err), n);
            free_soa(d);
            return false;
        }
        std::vector<int> dk(n), dv(n), df(n);
        CUDA_CHECK(cudaMemcpy(dk.data(), d.keys, n * sizeof(int), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(dv.data(), d.values, n * sizeof(int), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(df.data(), d.flags, n * sizeof(int), cudaMemcpyDeviceToHost));
        if (dk != keys || dv != values || df != flags) {
            const char* which = dk != keys ? "keys" : (dv != values ? "values" : "flags");
            std::printf("      upload_soa: device array d_SoA_data.%s does not match the host data (n = %d)\n",
                        which, n);
            free_soa(d);
            return false;
        }

        // A3: kernel
        DeviceBuffer<int> dout(n + extra);
        dout.fill_bytes(0xFF);
        read_keys_soa<<<(n + BLOCK - 1) / BLOCK, BLOCK>>>(d, dout.ptr, n);
        CUDA_CHECK_KERNEL();
        auto out = dout.download();
        std::vector<int> ref(n);
        for (int i = 0; i < n; ++i) ref[i] = transform_key(keys[i]);
        bool ok = compare_exact(ref.data(), out.data(), n, 3) && tail_untouched(out, n, "out");
        free_soa(d);
        if (!ok) {
            std::printf("      read_keys_soa: wrong output (n = %d)\n", n);
            return false;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// Part B: coalescing_efficiency for one warp of 32 lanes, 32-byte sectors
// ---------------------------------------------------------------------------
static bool check_part_b() {
    struct Case { int stride, bytes; double expected; const char* what; };
    const Case cases[] = {
        {1, 4, 1.0, "input[i]  (stride 1)"},
        {2, 4, 0.5, "input[2*i]  (stride 2)"},
        {3, 4, 1.0 / 3.0, "AoS key / float3 .x  (12-byte stride)"},
        {4, 4, 0.25, "stride 4"},
        {5, 4, 0.2, "stride 5"},
        {8, 4, 0.125, "stride 8"},
        {32, 4, 0.125, "stride 32"},
        {1024, 4, 0.125, "column of a 1024-wide matrix"},
        {1, 8, 1.0, "double, stride 1"},
        {2, 8, 0.5, "double, stride 2"},
        {1, 1, 1.0, "char, stride 1"},
        {4, 1, 0.25, "char, stride 4"},
        {2, 2, 0.5, "short, stride 2"},
        {1, 16, 1.0, "float4, stride 1"},
        {2, 16, 0.5, "float4, stride 2"},
    };
    for (const Case& c : cases) {
        double got = coalescing_efficiency(c.stride, c.bytes);
        if (!(std::fabs(got - c.expected) < 1e-9)) {
            std::printf("      stride_elems = %d, elem_bytes = %d [%s]: expected %.4f, got %.4f\n",
                        c.stride, c.bytes, c.what, c.expected, got);
            return false;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// Part C: effective_bandwidth_gbs
// ---------------------------------------------------------------------------
static bool check_part_c() {
    struct Case { double bytes, ms, expected; };
    const Case cases[] = {
        {1e9, 1.0, 1000.0},          // 1 GB in 1 ms
        {504e6, 1.0, 504.0},         // RTX 4070 peak for 1 ms
        {67108864.0, 0.5, 134.217728},  // 64 MiB in 0.5 ms
        {8.0 * (1 << 23), 0.25, 268.435456},
    };
    for (const Case& c : cases) {
        double got = effective_bandwidth_gbs(c.bytes, c.ms);
        if (!(std::fabs(got - c.expected) <= 1e-6 * c.expected)) {
            std::printf("      bytes = %.0f, ms = %.3f: expected %.3f GB/s, got %.3f\n",
                        c.bytes, c.ms, c.expected, got);
            return false;
        }
    }
    return true;
}

int main() {
    Suite s("ex03 coalescing, AoS vs SoA");

    s.record(check_part_a(),
             "A: aos_to_soa + upload_soa + read_keys_soa  (SoA: neighbours 4 bytes apart)");
    s.record(check_part_b(),
             "B: coalescing_efficiency  (distinct 32-byte sectors per warp)");
    s.record(check_part_c(), "C: effective_bandwidth_gbs  (bytes / (ms * 1e6))");

    if (benchmarks_enabled() && s.failed == 0) {
        // ---- Part A: AoS vs SoA -------------------------------------------
        {
            const int n = 1 << 24;  // 16M structs = 192 MB, well above the 36 MB L2
            std::vector<AoS> aos(n);
            for (int i = 0; i < n; ++i) aos[i] = AoS{i, -i, i & 1};
            std::vector<int> hk(n), hv(n), hf(n);
            aos_to_soa(aos.data(), n, hk.data(), hv.data(), hf.data());
            DeviceBuffer<AoS> daos(aos);
            SoA dsoa = upload_soa(hk.data(), hv.data(), hf.data(), n);
            DeviceBuffer<int> dout(n);
            const int blocks = (n + BLOCK - 1) / BLOCK;
            float ms_aos = time_ms([&] { read_keys_aos<<<blocks, BLOCK>>>(daos.ptr, dout.ptr, n); }, 20);
            float ms_soa = time_ms([&] { read_keys_soa<<<blocks, BLOCK>>>(dsoa, dout.ptr, n); }, 20);
            const double useful = 8.0 * n;  // 4 B key read + 4 B out write per element
            std::printf("  [INFO] Part A, n = 2^24: AoS %.3f ms (%.0f GB/s useful), "
                        "SoA %.3f ms (%.0f GB/s useful), AoS/SoA time = %.2f\n",
                        ms_aos, useful / (ms_aos * 1e6), ms_soa, useful / (ms_soa * 1e6),
                        ms_aos / ms_soa);
            std::printf("  [INFO]   AoS pulls all 12 bytes of every struct through DRAM to use 4\n"
                        "  [INFO]   (Part B: efficiency 1/3): 16 B moved per element vs 8 B for SoA.\n");
            free_soa(dsoa);
        }
        // ---- Part C: bandwidth curve of strided_copy -----------------------
        {
            const int n = 1 << 23;  // 8M outputs (32 MB read + 32 MB written at stride 1)
            const int max_stride = 32;
            DeviceBuffer<float> din((size_t)n * max_stride), dout(n);
            din.fill_bytes(0);
            const int blocks = (n + BLOCK - 1) / BLOCK;
            const double useful = 8.0 * n;  // 4 B read + 4 B written per output
            float ms1 = 0.0f;
            std::printf("  [INFO] Part C, strided_copy with n = 2^23 outputs (useful = 4 B read + 4 B write):\n");
            std::printf("  [INFO]   stride   time ms   useful GB/s   time/stride1   Part B predicts\n");
            for (int stride : {1, 2, 4, 8, 16, 32}) {
                float ms = time_ms([&] { strided_copy<<<blocks, BLOCK>>>(din.ptr, dout.ptr, n, stride); }, 20);
                if (stride == 1) ms1 = ms;
                // predicted DRAM bytes: reads inflated by 1/efficiency, writes stay coalesced
                double eff = coalescing_efficiency(stride, 4);
                double predicted = (4.0 / eff + 4.0) / 8.0;
                std::printf("  [INFO]   %6d   %7.3f   %11.0f   %12.2f   %15.2f\n", stride, ms,
                            effective_bandwidth_gbs(useful, ms), ms / ms1, predicted);
            }
            std::printf("  [INFO]   (\"Part B predicts\" = (4/efficiency + 4) / 8: time ratio if DRAM moves\n"
                        "  [INFO]    whole 32-byte sectors and the 4-byte writes stay coalesced.)\n");
        }
    }
    return s.finish();
}
