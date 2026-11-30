#include "harness.cuh"
#include "matmul_ref.cuh"

#ifndef STUDENT_SRC
#define STUDENT_SRC "exercise.cu"
#endif
#include STUDENT_SRC

using namespace harness;

int main() {
    Suite s("ex06 naive matmul");

    const int shapes[][3] = {{1, 1, 1},    {16, 16, 16},   {17, 19, 23},
                             {64, 1, 128}, {1, 64, 128},   {200, 150, 100},
                             {512, 512, 512}};
    for (auto& sh : shapes) {
        int M = sh[0], N = sh[1], K = sh[2];
        bool ok = run_matmul_case(M, N, K, [&](const float* A, const float* B,
                                               float* C) {
            launch_matmul_naive(A, B, C, M, N, K);
        });
        char name[80];
        std::snprintf(name, sizeof name, "matmul_naive  M=%d N=%d K=%d", M, N, K);
        s.record(ok, name);
    }

    if (benchmarks_enabled()) {
        const int n = 2048;
        DeviceBuffer<float> A(n * n), B(n * n), C(n * n);
        A.fill_bytes(0); B.fill_bytes(0);
        float ms = time_ms([&] { launch_matmul_naive(A.ptr, B.ptr, C.ptr, n, n, n); }, 3);
        std::printf("  [INFO] matmul_naive 2048^3: %.2f ms  (%.0f GFLOP/s)\n", ms,
                    2.0 * n * n * n / (ms * 1e6));
    }

    bool okq = loads_per_element_naive(1024) == 1024 &&
               loads_per_element_naive(37) == 37;
    s.record(okq, "concept: loads_per_element_naive(N)");
    return s.finish();
}
