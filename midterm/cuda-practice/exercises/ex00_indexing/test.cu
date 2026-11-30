#include "harness.cuh"

#ifndef STUDENT_SRC
#define STUDENT_SRC "exercise.cu"
#endif
#include STUDENT_SRC

using namespace harness;

int main() {
    Suite s("ex00 indexing");

    // Part A — several block sizes
    const int configs[][2] = {{1, 32}, {4, 64}, {7, 128}, {3, 1024}};
    for (auto& c : configs) {
        int blocks = c[0], threads = c[1], n = blocks * threads;
        DeviceBuffer<int> b(n), t(n), g(n);
        b.fill_bytes(0xFF); t.fill_bytes(0xFF); g.fill_bytes(0xFF);  // -1
        record_ids<<<blocks, threads>>>(b.ptr, t.ptr, g.ptr);
        CUDA_CHECK_KERNEL();
        std::vector<int> rb(n), rt(n), rg(n);
        for (int i = 0; i < n; ++i) {
            rb[i] = i / threads; rt[i] = i % threads; rg[i] = i;
        }
        char name[96];
        std::snprintf(name, sizeof name, "A: record_ids <<<%d, %d>>>", blocks,
                      threads);
        bool ok = compare_exact(rb.data(), b.download().data(), n) &&
                  compare_exact(rt.data(), t.download().data(), n) &&
                  compare_exact(rg.data(), g.download().data(), n);
        s.record(ok, name);
    }

    // Part B
    struct { int n, bs, want; } cases[] = {
        {1000, 256, 4}, {1024, 256, 4}, {1025, 256, 5}, {1, 256, 1},
        {256, 256, 1}, {1 << 20, 512, 2048}, {999999, 128, 7813}};
    bool okB = true;
    for (auto& c : cases) {
        int got = num_blocks(c.n, c.bs);
        if (got != c.want) {
            std::printf("      num_blocks(%d, %d): expected %d, got %d\n", c.n,
                        c.bs, c.want, got);
            okB = false;
        }
    }
    s.record(okB, "B: num_blocks (ceiling division)");

    // Part C — non-square blocks and grids catch swapped x/y
    {
        dim3 block(16, 8), grid(5, 3);
        int width = grid.x * block.x, height = grid.y * block.y;
        DeviceBuffer<int> out(width * height);
        out.fill_bytes(0xFF);
        record_2d<<<grid, block>>>(out.ptr, width);
        CUDA_CHECK_KERNEL();
        std::vector<int> ref(width * height);
        for (int y = 0; y < height; ++y)
            for (int x = 0; x < width; ++x) ref[y * width + x] = y * 1000 + x;
        s.record(compare_exact(ref.data(), out.download().data(), ref.size()),
                 "C: record_2d  grid(5,3) block(16,8)");
    }

    return s.finish();
}
