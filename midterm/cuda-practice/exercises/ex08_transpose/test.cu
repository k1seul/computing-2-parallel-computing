#include "harness.cuh"

#include <numeric>

#ifndef STUDENT_SRC
#define STUDENT_SRC "exercise.cu"
#endif
#include STUDENT_SRC

using namespace harness;

// Harness-owned unpadded tile transpose, to show the cost of bank conflicts.
__global__ void ref_transpose_unpadded(const float* in, float* out, int rows,
                                       int cols) {
    __shared__ float tile[TILE][TILE];
    int x = blockIdx.x * TILE + threadIdx.x, y = blockIdx.y * TILE + threadIdx.y;
    if (x < cols && y < rows) tile[threadIdx.y][threadIdx.x] = in[y * cols + x];
    __syncthreads();
    x = blockIdx.y * TILE + threadIdx.x; y = blockIdx.x * TILE + threadIdx.y;
    if (x < rows && y < cols) out[y * rows + x] = tile[threadIdx.x][threadIdx.y];
}

int main() {
    Suite s("ex08 transpose");

    typedef void (*Kernel)(const float*, float*, int, int);
    struct { const char* name; Kernel k; } kernels[] = {
        {"A: transpose_naive", transpose_naive},
        {"B: transpose_shared", transpose_shared}};

    const int shapes[][2] = {{1, 1}, {32, 32}, {33, 65}, {1, 1000}, {1000, 1},
                             {1024, 768}, {777, 1301}};
    for (auto& kk : kernels) {
        bool ok = true;
        for (auto& sh : shapes) {
            int rows = sh[0], cols = sh[1], n = rows * cols;
            auto in = random_floats(n, 13);
            std::vector<float> ref(n);
            for (int r = 0; r < rows; ++r)
                for (int c = 0; c < cols; ++c) ref[c * rows + r] = in[r * cols + c];
            DeviceBuffer<float> din(in), dout(n + 64);
            dout.fill_bytes(0xFF);
            dim3 block(TILE, TILE), grid((cols + TILE - 1) / TILE, (rows + TILE - 1) / TILE);
            kk.k<<<grid, block>>>(din.ptr, dout.ptr, rows, cols);
            CUDA_CHECK_KERNEL();
            auto out = dout.download();
            if (!compare_float(ref.data(), out.data(), n)) {
                std::printf("      (rows = %d, cols = %d)\n", rows, cols);
                ok = false;
            }
            for (int g = n; g < n + 64 && ok; ++g)
                if (!std::isnan(out[g])) { std::printf("      wrote past the end\n"); ok = false; }
        }
        s.record(ok, std::string(kk.name) + "  (7 shapes, incl. non-multiples of 32)");
    }

    if (benchmarks_enabled()) {
        const int R = 8192, C = 8192;
        DeviceBuffer<float> din(R * C), dout(R * C);
        din.fill_bytes(0);
        dim3 block(TILE, TILE), grid(C / TILE, R / TILE);
        auto report = [&](const char* name, float ms) {
            std::printf("  [INFO] %-28s %.3f ms  (%.0f GB/s)\n", name, ms,
                        2.0 * R * C * sizeof(float) / (ms * 1e6));
        };
        report("naive", time_ms([&] { transpose_naive<<<grid, block>>>(din.ptr, dout.ptr, R, C); }));
        report("shared, unpadded (harness)", time_ms([&] { ref_transpose_unpadded<<<grid, block>>>(din.ptr, dout.ptr, R, C); }));
        report("shared (yours)", time_ms([&] { transpose_shared<<<grid, block>>>(din.ptr, dout.ptr, R, C); }));
    }

    // Part C — repeat several times: races are intermittent
    {
        const int W = 256, H = 128, n = W * H;
        auto in = random_floats(n, 14);
        std::vector<float> ref(n);
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x) {
                int bx = x / BLOCK_WIDTH, by = y / BLOCK_WIDTH;
                int tx = x % BLOCK_WIDTH, ty = y % BLOCK_WIDTH;
                // element (ty, tx) of the tile receives old element (tx, ty)
                ref[y * W + x] = in[(by * BLOCK_WIDTH + tx) * W + bx * BLOCK_WIDTH + ty];
            }
        bool ok = true;
        for (int rep = 0; rep < 50 && ok; ++rep) {
            DeviceBuffer<float> dA(in);
            dim3 block(BLOCK_WIDTH, BLOCK_WIDTH), grid(W / BLOCK_WIDTH, H / BLOCK_WIDTH);
            block_transpose<<<grid, block>>>(dA.ptr, W, H);
            CUDA_CHECK_KERNEL();
            ok = compare_float(ref.data(), dA.download().data(), n);
            if (!ok) std::printf("      (failed on repetition %d / 50)\n", rep + 1);
        }
        s.record(ok, "C: block_transpose fixed (50 repetitions)");
    }

    // Part D
    bool okD = true;
    for (int W : {1, 2, 8, 16, 31, 32, 33, 48, 64, 65, 96}) {
        int want = std::gcd(W, 32);
        int got = column_read_conflict_degree(W);
        if (got != want) {
            std::printf("      W = %d: expected %d-way, got %d\n", W, want, got);
            okD = false;
        }
    }
    s.record(okD, "D: column_read_conflict_degree(W)");
    return s.finish();
}
