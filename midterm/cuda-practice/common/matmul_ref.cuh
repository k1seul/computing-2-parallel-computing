// matmul_ref.cuh — CPU reference + test driver shared by ex06 and ex07.
#pragma once
#include "harness.cuh"

namespace harness {

// C = A * B, A is MxK, B is KxN, row-major. Accumulates in double.
inline std::vector<float> matmul_cpu(const std::vector<float>& A,
                                     const std::vector<float>& B, int M, int N,
                                     int K) {
    std::vector<float> C((size_t)M * N);
    std::vector<double> row(N);
    for (int i = 0; i < M; ++i) {
        std::fill(row.begin(), row.end(), 0.0);
        for (int k = 0; k < K; ++k) {
            double a = A[(size_t)i * K + k];
            const float* b = &B[(size_t)k * N];
            for (int j = 0; j < N; ++j) row[j] += a * b[j];
        }
        for (int j = 0; j < N; ++j) C[(size_t)i * N + j] = (float)row[j];
    }
    return C;
}

// Runs `launch(dA, dB, dC)` and compares with the CPU result. Also checks
// nothing was written beyond the end of C.
template <typename Launch>
inline bool run_matmul_case(int M, int N, int K, Launch launch) {
    auto A = random_floats((size_t)M * K, 100 + M);
    auto B = random_floats((size_t)K * N, 200 + N);
    auto ref = matmul_cpu(A, B, M, N, K);
    DeviceBuffer<float> dA(A), dB(B), dC((size_t)M * N + 64);
    dC.fill_bytes(0xFF);
    launch(dA.ptr, dB.ptr, dC.ptr);
    CUDA_CHECK_KERNEL();
    auto C = dC.download();
    bool ok = compare_float(ref.data(), C.data(), (size_t)M * N, 1e-3f);
    for (size_t g = (size_t)M * N; g < C.size() && ok; ++g)
        if (!std::isnan(C[g])) {
            std::printf("      wrote past the end of C\n");
            ok = false;
        }
    return ok;
}

}  // namespace harness
