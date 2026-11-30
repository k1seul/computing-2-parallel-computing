// ex08 checker — do not edit. Compares against a CPU reference.
#include "harness.cuh"

#ifndef STUDENT_SRC
#define STUDENT_SRC "exercise.cu"
#endif
#include STUDENT_SRC

#include <cstdint>

using namespace harness;

// The lecture's 7-point stencil on the interior points 1..N-2 (boundary left at 0).
static std::vector<float> stencil_ref(const std::vector<float>& in, int N, const float* c) {
    std::vector<float> out((size_t)N * N * N, 0.0f);
    auto at = [&](int i, int j, int k) { return (double)in[((size_t)i * N + j) * N + k]; };
    for (int i = 1; i < N - 1; ++i)
        for (int j = 1; j < N - 1; ++j)
            for (int k = 1; k < N - 1; ++k)
                out[((size_t)i * N + j) * N + k] =
                    (float)(c[0] * at(i, j, k) + c[1] * at(i, j, k - 1) + c[2] * at(i, j, k + 1) +
                            c[3] * at(i, j - 1, k) + c[4] * at(i, j + 1, k) +
                            c[5] * at(i - 1, j, k) + c[6] * at(i + 1, j, k));
    return out;
}

static bool untouched(float x) {
    uint32_t bits;
    std::memcpy(&bits, &x, sizeof bits);
    return bits == 0xFFFFFFFFu;
}

// Interior points must match the reference; boundary points (i, j or k equal to
// 0 or N-1) and the guard zone after the array must still hold the 0xFF sentinel.
static bool check_output(const std::vector<float>& got, const std::vector<float>& ref, int N) {
    size_t bad = 0;
    bool boundary_ok = true;
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            for (int k = 0; k < N; ++k) {
                size_t idx = ((size_t)i * N + j) * N + k;
                bool interior = i >= 1 && i < N - 1 && j >= 1 && j < N - 1 && k >= 1 && k < N - 1;
                if (!interior) {
                    if (boundary_ok && !untouched(got[idx])) {
                        std::printf("      boundary point out[%d][%d][%d] (index %zu) was written;"
                                    " only 1..N-2 in every dimension may be written\n",
                                    i, j, k, idx);
                        boundary_ok = false;
                    }
                    continue;
                }
                float diff = std::fabs(ref[idx] - got[idx]);
                if (!(diff <= 1e-4f * std::fmax(1.0f, std::fabs(ref[idx])))) {
                    if (bad < 3)
                        std::printf("      mismatch at out[%d][%d][%d] (i = z, j = y, k = x):"
                                    " expected %.6f, got %.6f\n",
                                    i, j, k, ref[idx], got[idx]);
                    ++bad;
                }
            }
        }
    }
    if (bad > 0) {
        size_t interior = N > 2 ? (size_t)(N - 2) * (N - 2) * (N - 2) : 0;
        std::printf("      %zu / %zu interior points wrong\n", bad, interior);
    }
    return bad == 0 && boundary_ok && tail_untouched(got, (size_t)N * N * N, "out");
}

typedef void (*Launcher)(const float*, float*, int);

static void run_basic(const float* d_in, float* d_out, int N) {
    dim3 block(32, 4, 4);
    dim3 grid((N + 31) / 32, (N + 3) / 4, (N + 3) / 4);
    stencil_basic<<<grid, block>>>(d_in, d_out, N);
}

static bool check_all(Launcher launch) {
    const int sizes[] = {3, 4, 1, 2, 7, 17, 64, 130};
    const size_t extra = 64;
    unsigned seed = 11;
    for (int N : sizes) {
        size_t n3 = (size_t)N * N * N;
        auto in = random_floats(n3, seed++);
        auto c = random_floats(7, seed++);  // seven different coefficients
        upload_coeffs(c.data());
        DeviceBuffer<float> d_in(in), d_out(n3 + extra);
        d_out.fill_bytes(0xFF);
        launch(d_in.ptr, d_out.ptr, N);
        CUDA_CHECK_KERNEL();
        auto got = d_out.download();
        auto ref = stencil_ref(in, N, c.data());
        if (!check_output(got, ref, N)) {
            std::printf("      (failing case: N = %d, grid of N x N x N points)\n", N);
            return false;
        }
    }
    return true;
}

int main() {
    Suite s("ex08 stencil3d");

    s.record(check_all(run_basic),
             "A: stencil_basic  (i = z, j = y, k = x; only interior points written)");
    s.record(check_all(launch_stencil_tiled),
             "B: stencil_tiled + launch_stencil_tiled  (8x8x8 input tile, 6x6x6 outputs)");

    // Part C: the lecture's numbers (19-point -> 9.5 OP/B, 7x7x7 conv -> 171.5 OP/B).
    {
        bool ok = true;
        for (int p : {5, 7, 13, 19, 27, 343}) {
            double ref = 2.0 * p / 4.0, got = op_per_byte_bound(p);
            if (ok && std::fabs(ref - got) > 1e-9) {
                std::printf("      points = %d: expected %.4f OP/B, got %.4f\n", p, ref, got);
                ok = false;
            }
        }
        for (int t : {1, 6, 8, 16, 30}) {
            double ref = std::pow(t + 2.0, 3) / std::pow((double)t, 3), got = tile_load_ratio_3d(t);
            if (ok && std::fabs(ref - got) > 1e-9) {
                std::printf("      out_tile_dim = %d: expected %.4f, got %.4f\n", t, ref, got);
                ok = false;
            }
        }
        s.record(ok, "C: op_per_byte_bound + tile_load_ratio_3d  (38/4 = 9.5 OP/B; 8^3/6^3 = 2.37)");
    }

    if (benchmarks_enabled() && s.failed == 0) {
        const int N = 256;
        size_t n3 = (size_t)N * N * N;
        auto in = random_floats(n3, 99);
        auto c = random_floats(7, 100);
        upload_coeffs(c.data());
        DeviceBuffer<float> d_in(in), d_out(n3);
        float ms_basic = time_ms([&] { run_basic(d_in.ptr, d_out.ptr, N); });
        float ms_tiled = time_ms([&] { launch_stencil_tiled(d_in.ptr, d_out.ptr, N); });
        std::printf("  [INFO] N = %d (%.0f M points): basic %.3f ms, tiled %.3f ms (x%.2f)\n", N,
                    n3 / 1e6, ms_basic, ms_tiled, ms_basic / ms_tiled);
        std::printf("  [INFO] basic moves %.0f GB/s if each point is read once and written once:\n"
                    "  [INFO]  L1/L2 already catch its 7x reuse, so it runs near DRAM bandwidth.\n",
                    2.0 * n3 * sizeof(float) / (ms_basic * 1e6));
        std::printf("  [INFO] (The tiled kernel loads %.2fx more points than it computes, 58%% of its\n"
                    "  [INFO]  threads only load, and its 8-float rows make short memory accesses,\n"
                    "  [INFO]  so it is usually SLOWER here. ex09 makes the tile bigger.)\n",
                    tile_load_ratio_3d(OUT_TILE_DIM));
    }
    return s.finish();
}
