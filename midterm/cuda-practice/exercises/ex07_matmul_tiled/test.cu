#include "harness.cuh"
#include "matmul_ref.cuh"

#ifndef STUDENT_SRC
#define STUDENT_SRC "exercise.cu"
#endif
#include STUDENT_SRC

using namespace harness;

// Harness-owned naive kernel for the speed comparison.
__global__ void ref_matmul_naive(const float* A, const float* B, float* C, int M,
                                 int N, int K) {
    int r = blockIdx.y * blockDim.y + threadIdx.y;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (r < M && c < N) {
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) acc += A[r * K + k] * B[k * N + c];
        C[r * N + c] = acc;
    }
}

int main() {
    Suite s("ex07 tiled matmul");

    const int shapes[][3] = {{1, 1, 1},      {16, 16, 16},  {17, 19, 23},
                             {64, 1, 128},   {1, 64, 128},  {200, 150, 100},
                             {33, 31, 1000}, {512, 512, 512}};
    for (auto& sh : shapes) {
        int M = sh[0], N = sh[1], K = sh[2];
        bool ok = run_matmul_case(M, N, K, [&](const float* A, const float* B,
                                               float* C) {
            launch_matmul_tiled(A, B, C, M, N, K);
        });
        char name[80];
        std::snprintf(name, sizeof name, "matmul_tiled  M=%d N=%d K=%d", M, N, K);
        s.record(ok, name);
    }

    if (benchmarks_enabled()) {
        const int n = 2048;
        DeviceBuffer<float> A(random_floats(n * n, 1)), B(random_floats(n * n, 2)),
            C(n * n);
        dim3 blk(16, 16), grd((n + 15) / 16, (n + 15) / 16);
        float ms_naive = time_ms([&] { ref_matmul_naive<<<grd, blk>>>(A.ptr, B.ptr, C.ptr, n, n, n); }, 3);
        float ms_tiled = time_ms([&] { launch_matmul_tiled(A.ptr, B.ptr, C.ptr, n, n, n); }, 3);
        std::printf("  [INFO] 2048^3 naive: %.2f ms (%.0f GFLOP/s)\n", ms_naive,
                    2.0 * n * n * n / (ms_naive * 1e6));
        std::printf("  [INFO] 2048^3 tiled: %.2f ms (%.0f GFLOP/s)  speedup x%.2f\n",
                    ms_tiled, 2.0 * n * n * n / (ms_tiled * 1e6), ms_naive / ms_tiled);
    }

    s.record(loads_per_element_tiled(1024, 16) == 64 &&
                 loads_per_element_tiled(512, 32) == 16,
             "concept: loads_per_element_tiled(N, T)");
    s.record(shared_var_copies(1000, 512) == 1000,
             "concept: shared_var_copies(1000 blocks, 512 threads)");
    s.record(shared_bytes_per_block() == 2 * TILE * TILE * (int)sizeof(float),
             "concept: shared_bytes_per_block()");
    return s.finish();
}
