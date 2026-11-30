#include "harness.cuh"

#ifndef STUDENT_SRC
#define STUDENT_SRC "exercise.cu"
#endif
#include STUDENT_SRC

using namespace harness;

static std::vector<float> saxpy_ref(float a, const std::vector<float>& x,
                                    std::vector<float> y) {
    for (size_t i = 0; i < x.size(); ++i) y[i] = a * x[i] + y[i];
    return y;
}

int main() {
    Suite s("ex02 grid-stride + unified memory");
    const float a = 2.5f;

    // Part A
    const int grids[][2] = {{1, 32}, {8, 128}, {80, 256}, {4096, 256}};
    const int n = (1 << 22) + 17;
    auto x = random_floats(n, 3), y = random_floats(n, 4);
    auto ref = saxpy_ref(a, x, y);
    for (auto& g : grids) {
        DeviceBuffer<float> dx(x), dy(y);
        saxpy_grid_stride<<<g[0], g[1]>>>(n, a, dx.ptr, dy.ptr);
        CUDA_CHECK_KERNEL();
        char name[80];
        std::snprintf(name, sizeof name, "A: saxpy_grid_stride <<<%d, %d>>> n = %d",
                      g[0], g[1], n);
        s.record(compare_float(ref.data(), dy.download().data(), n), name);
    }

    // Part B
    const int sizes[] = {1, 1000, 1 << 24};
    for (int m : sizes) {
        auto hx = random_floats(m, 5), hy = random_floats(m, 6);
        auto r = saxpy_ref(a, hx, hy);
        saxpy_unified(m, a, hx.data(), hy.data());
        char name[64];
        std::snprintf(name, sizeof name, "B: saxpy_unified n = %d", m);
        s.record(compare_float(r.data(), hy.data(), m), name);
    }
    return s.finish();
}
