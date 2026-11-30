#include "harness.cuh"

#ifndef STUDENT_SRC
#define STUDENT_SRC "exercise.cu"
#endif
#include STUDENT_SRC

using namespace harness;

int main() {
    Suite s("ex01 vector add");

    const int sizes[] = {1, 255, 256, 1000, 1 << 20, 1000003};
    for (int n : sizes) {
        auto a = random_floats(n, 1), b = random_floats(n, 2);
        std::vector<float> c(n, -12345.0f), ref(n);
        for (int i = 0; i < n; ++i) ref[i] = a[i] + b[i];

        vector_add_gpu(a.data(), b.data(), c.data(), n);
        CUDA_CHECK(cudaDeviceSynchronize());

        char name[64];
        std::snprintf(name, sizeof name, "vector_add_gpu  n = %d", n);
        s.record(compare_float(ref.data(), c.data(), n), name);
    }

    // Leak check: vector_add_gpu should free everything it allocates.
    size_t free_before, free_after, total;
    CUDA_CHECK(cudaMemGetInfo(&free_before, &total));
    std::vector<float> a(1 << 24, 1.0f), c(1 << 24);
    for (int r = 0; r < 4; ++r) vector_add_gpu(a.data(), a.data(), c.data(), 1 << 24);
    CUDA_CHECK(cudaMemGetInfo(&free_after, &total));
    long long leaked = (long long)free_before - (long long)free_after;
    if (leaked > (32ll << 20))
        std::printf("      ~%lld MiB of device memory not freed\n", leaked >> 20);
    s.record(leaked <= (32ll << 20), "no device memory leak (cudaFree called)");

    return s.finish();
}
