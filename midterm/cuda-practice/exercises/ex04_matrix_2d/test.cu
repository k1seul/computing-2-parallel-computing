#include "harness.cuh"

#ifndef STUDENT_SRC
#define STUDENT_SRC "exercise.cu"
#endif
#include STUDENT_SRC

using namespace harness;

int main() {
    Suite s("ex04 2D grids");

    // Part A — rectangular, non-multiple-of-16 shapes catch swapped x/y
    const int shapes[][2] = {{1, 1}, {16, 16}, {17, 33}, {100, 3}, {3, 100},
                             {1023, 777}};
    for (auto& sh : shapes) {
        int rows = sh[0], cols = sh[1], n = rows * cols;
        auto a = random_floats(n, 9), b = random_floats(n, 10);
        std::vector<float> ref(n);
        for (int i = 0; i < n; ++i) ref[i] = a[i] + b[i];
        DeviceBuffer<float> da(a), db(b), dc(n + 64);
        dc.fill_bytes(0xFF);
        launch_matrix_add(da.ptr, db.ptr, dc.ptr, rows, cols);
        CUDA_CHECK_KERNEL();
        auto c = dc.download();
        bool ok = compare_float(ref.data(), c.data(), n);
        for (int g = n; g < n + 64 && ok; ++g)
            if (!std::isnan(c[g])) { std::printf("      wrote past the end\n"); ok = false; }
        char name[64];
        std::snprintf(name, sizeof name, "A: matrix_add  %d x %d", rows, cols);
        s.record(ok, name);
    }

    // Part B
    const int images[][2] = {{32, 8}, {640, 480}, {1001, 333}};
    for (auto& im : images) {
        int w = im[0], h = im[1], px = w * h;
        std::vector<unsigned char> rgb(3 * px), ref(px);
        std::mt19937 gen(11);
        for (auto& v : rgb) v = (unsigned char)(gen() & 0xFF);
        for (int p = 0; p < px; ++p)
            ref[p] = (unsigned char)(0.21f * rgb[3 * p] + 0.72f * rgb[3 * p + 1] +
                                     0.07f * rgb[3 * p + 2]);
        DeviceBuffer<unsigned char> drgb(rgb), dgray(px);
        dgray.fill_bytes(0);
        dim3 block(32, 8), grid((w + 31) / 32, (h + 7) / 8);
        rgb_to_gray<<<grid, block>>>(drgb.ptr, dgray.ptr, w, h);
        CUDA_CHECK_KERNEL();
        auto got = dgray.download();
        // allow +-1 for float rounding differences (FMA contraction)
        size_t bad = 0;
        for (int p = 0; p < px; ++p)
            if (std::abs((int)got[p] - (int)ref[p]) > 1) {
                if (bad < 5)
                    std::printf("      pixel %d (x=%d, y=%d): expected %d, got %d\n",
                                p, p % w, p / w, ref[p], got[p]);
                ++bad;
            }
        char name[64];
        std::snprintf(name, sizeof name, "B: rgb_to_gray  %d x %d", w, h);
        s.record(bad == 0, name);
    }
    return s.finish();
}
