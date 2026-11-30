// ex09 checker — do not edit. Compares against a CPU reference (same as ex08).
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

static bool check_all(Launcher launch) {
    // 30 = OUT_TILE_DIM: 30, 31, 32, 61 cross the tile edges in x, y and z.
    const int sizes[] = {3, 4, 1, 2, 17, 30, 31, 32, 61, 64, 130};
    const size_t extra = 64;
    unsigned seed = 21;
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

// Baseline for the timing only: ex08's basic kernel (one thread per point).
static __global__ void baseline_stencil_basic(const float* in, float* out, int N) {
    int i = blockIdx.z * blockDim.z + threadIdx.z;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1 && i < N - 1 && j >= 1 && j < N - 1 && k >= 1 && k < N - 1) {
        out[i * N * N + j * N + k] = c0 * in[i * N * N + j * N + k]
                                   + c1 * in[i * N * N + j * N + (k - 1)]
                                   + c2 * in[i * N * N + j * N + (k + 1)]
                                   + c3 * in[i * N * N + (j - 1) * N + k]
                                   + c4 * in[i * N * N + (j + 1) * N + k]
                                   + c5 * in[(i - 1) * N * N + j * N + k]
                                   + c6 * in[(i + 1) * N * N + j * N + k];
    }
}

static void run_baseline(const float* d_in, float* d_out, int N) {
    dim3 block(32, 4, 4);
    dim3 grid((N + 31) / 32, (N + 3) / 4, (N + 3) / 4);
    baseline_stencil_basic<<<grid, block>>>(d_in, d_out, N);
}

// Baseline for the timing only: ex08's 3D tiled kernel (8x8x8 input tile, 6x6x6 outputs).
static constexpr int kOut3D = 6, kIn3D = kOut3D + 2;
static __global__ void baseline_stencil_tiled3d(const float* in, float* out, int N) {
    __shared__ float in_s[kIn3D][kIn3D][kIn3D];
    int tz = threadIdx.z, ty = threadIdx.y, tx = threadIdx.x;
    int i = blockIdx.z * kOut3D + tz - 1;
    int j = blockIdx.y * kOut3D + ty - 1;
    int k = blockIdx.x * kOut3D + tx - 1;
    if (i >= 0 && i < N && j >= 0 && j < N && k >= 0 && k < N)
        in_s[tz][ty][tx] = in[i * N * N + j * N + k];
    __syncthreads();
    if (i >= 1 && i < N - 1 && j >= 1 && j < N - 1 && k >= 1 && k < N - 1 && tz >= 1 &&
        tz < kIn3D - 1 && ty >= 1 && ty < kIn3D - 1 && tx >= 1 && tx < kIn3D - 1) {
        out[i * N * N + j * N + k] = c0 * in_s[tz][ty][tx] + c1 * in_s[tz][ty][tx - 1] +
                                     c2 * in_s[tz][ty][tx + 1] + c3 * in_s[tz][ty - 1][tx] +
                                     c4 * in_s[tz][ty + 1][tx] + c5 * in_s[tz - 1][ty][tx] +
                                     c6 * in_s[tz + 1][ty][tx];
    }
}

static void run_baseline_tiled3d(const float* d_in, float* d_out, int N) {
    int g = (N + kOut3D - 1) / kOut3D;
    baseline_stencil_tiled3d<<<dim3(g, g, g), dim3(kIn3D, kIn3D, kIn3D)>>>(d_in, d_out, N);
}

int main() {
    Suite s("ex09 stencil3d coarsened");

    s.record(check_all(launch_stencil_coarsened),
             "A: stencil_coarsened  (2D block marches in z; inPrev_s/inCurr_s/inNext_s rotate)");
    s.record(check_all(launch_stencil_register_tiled),
             "B: stencil_register_tiled  (only inCurr_s shared; inPrev/inNext in registers)");

    if (benchmarks_enabled() && s.failed == 0) {
        const int N = 256;
        size_t n3 = (size_t)N * N * N;
        auto in = random_floats(n3, 99);
        auto c = random_floats(7, 100);
        upload_coeffs(c.data());
        DeviceBuffer<float> d_in(in), d_out(n3);
        float ms_basic = time_ms([&] { run_baseline(d_in.ptr, d_out.ptr, N); });
        float ms_tiled = time_ms([&] { run_baseline_tiled3d(d_in.ptr, d_out.ptr, N); });
        float ms_coarse = time_ms([&] { launch_stencil_coarsened(d_in.ptr, d_out.ptr, N); });
        float ms_reg = time_ms([&] { launch_stencil_register_tiled(d_in.ptr, d_out.ptr, N); });
        double t = OUT_TILE_DIM, in2 = (double)IN_TILE_DIM * IN_TILE_DIM;
        std::printf("  [INFO] N = %d, time per launch (speed vs basic):\n", N);
        std::printf("  [INFO]   basic          (ex08 A)  %.3f ms\n", ms_basic);
        std::printf("  [INFO]   3D tiled 8^3   (ex08 B)  %.3f ms  (x%.2f)  loads/output 2.37\n",
                    ms_tiled, ms_basic / ms_tiled);
        std::printf("  [INFO]   coarsened      (Part A)  %.3f ms  (x%.2f)  loads/output %.2f\n",
                    ms_coarse, ms_basic / ms_coarse, in2 * (t + 2) / (t * t * t));
        std::printf("  [INFO]   register-tiled (Part B)  %.3f ms  (x%.2f)\n", ms_reg,
                    ms_basic / ms_reg);
        std::printf("  [INFO] shared memory per block: coarsened %zu B (3 planes),"
                    " register-tiled %zu B (1 plane)\n",
                    3 * sizeof(float) * IN_TILE_DIM * IN_TILE_DIM,
                    sizeof(float) * IN_TILE_DIM * IN_TILE_DIM);
        std::printf("  [INFO] (Typical on the RTX 4070: coarsening beats the 3D tile, register tiling\n"
                    "  [INFO]  is a bit faster again, and the plain basic kernel is still the fastest,\n"
                    "  [INFO]  because L1/L2 already give it the reuse that the formulas assume\n"
                    "  [INFO]  only shared memory can give. Timings are noisy when the GPU is shared.)\n");
    }
    return s.finish();
}
