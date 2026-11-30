// ex07 checker — do not edit. Compares against a CPU reference.
#include "harness.cuh"

#ifndef STUDENT_SRC
#define STUDENT_SRC "exercise.cu"
#endif
#include STUDENT_SRC

using namespace harness;

// mask is row-major mask_width x mask_width: mask[i * w + j]
static std::vector<float> conv2d_ref(const std::vector<float>& n, int height, int width,
                                     const std::vector<float>& mask, int w) {
    std::vector<float> p((size_t)height * width);
    const int r = w / 2;
    for (int row = 0; row < height; ++row) {
        for (int col = 0; col < width; ++col) {
            double acc = 0.0;
            for (int i = 0; i < w; ++i) {
                for (int j = 0; j < w; ++j) {
                    int rr = row - r + i, cc = col - r + j;
                    if (rr >= 0 && rr < height && cc >= 0 && cc < width)
                        acc += (double)n[(size_t)rr * width + cc] * mask[i * w + j];
                }
            }
            p[(size_t)row * width + col] = (float)acc;
        }
    }
    return p;
}

// A device launcher: (d_N, d_P, mask_width, height, width)
typedef void (*Launcher)(const float*, float*, int, int, int);

static void run_basic(const float* dN, float* dP, int w, int height, int width) {
    dim3 block(16, 16);
    dim3 grid((width + 15) / 16, (height + 15) / 16);
    conv2d_basic<<<grid, block>>>(dN, dP, w, height, width);
}

// Runs one case through a device launcher. Output buffer has a guard zone of
// `extra` elements filled with 0xFF; returns false if the guard zone was written.
static bool run_on_device(Launcher launch, const std::vector<float>& n, int w, int height,
                          int width, std::vector<float>& out) {
    const size_t valid = (size_t)height * width, extra = 64;
    DeviceBuffer<float> dN(n), dP(valid + extra);
    dP.fill_bytes(0xFF);
    launch(dN.ptr, dP.ptr, w, height, width);
    CUDA_CHECK_KERNEL();
    out = dP.download();
    return tail_untouched(out, valid, "P");
}

struct Size {
    int height, width;
};

// `run(n, w, height, width, out)` must fill `out` (>= height*width elements) and
// return false if it detected an out-of-bounds write. Stops at the first failure.
template <typename Run>
static bool check_all(Run run) {
    // 1) The lecture's example: 5x5 image 1..25, cross-shaped 3x3 mask -> P[2][2] = 104.
    {
        std::vector<float> n(25);
        for (int i = 0; i < 25; ++i) n[i] = (float)(i + 1);
        std::vector<float> mask = {0, 1, 0, 1, 4, 1, 0, 1, 0};
        upload_mask(mask.data(), 3);
        std::vector<float> out;
        bool tail_ok = run(n, 3, 5, 5, out);
        auto ref = conv2d_ref(n, 5, 5, mask, 3);
        if (out.size() < 25 || out[2 * 5 + 2] != 104.0f) {
            std::printf("      lecture example (N = 1..25 as 5x5, M = 0 1 0 / 1 4 1 / 0 1 0):\n"
                        "      P[2][2] should be 8 + 12 + 4*13 + 14 + 18 = 104, got %.6g\n",
                        out.size() < 25 ? 0.0 : (double)out[2 * 5 + 2]);
            return false;
        }
        if (!compare_float(ref.data(), out.data(), 25, 1e-5f, 3) || !tail_ok) {
            std::printf("      (failing case: lecture example 5x5, mask_width = 3;"
                        " P[0][0] should be 4*1 + 2 + 6 = 12)\n");
            return false;
        }
    }
    // 2) Random images and masks.
    const Size sizes[] = {{1, 1}, {17, 33}, {33, 17}, {1, 100}, {100, 1}, {64, 64}, {1000, 777}};
    const int masks[] = {1, 3, 5, 7};
    unsigned seed = 7;
    for (int w : masks) {
        for (Size sz : sizes) {
            auto n = random_floats((size_t)sz.height * sz.width, seed++);
            auto mask = random_floats((size_t)w * w, seed++);
            upload_mask(mask.data(), w);
            std::vector<float> out;
            bool tail_ok = run(n, w, sz.height, sz.width, out);
            auto ref = conv2d_ref(n, sz.height, sz.width, mask, w);
            bool ok = compare_float(ref.data(), out.data(), ref.size(), 1e-4f, 3) && tail_ok;
            if (!ok) {
                std::printf("      (failing case: height = %d, width = %d, mask_width = %d;"
                            " element [k] is row k / width, col k %% width)\n",
                            sz.height, sz.width, w);
                return false;
            }
        }
    }
    return true;
}

int main() {
    Suite s("ex07 conv2d");

    s.record(check_all([](const std::vector<float>& n, int w, int h, int wd, std::vector<float>& out) {
                 return run_on_device(run_basic, n, w, h, wd, out);
             }),
             "A: upload_mask + conv2d_basic  (2D mask in constant memory, ghost cells = 0)");

    s.record(check_all([](const std::vector<float>& n, int w, int h, int wd, std::vector<float>& out) {
                 return run_on_device(launch_conv2d_tiled, n, w, h, wd, out);
             }),
             "B: conv2d_tiled + launch_conv2d_tiled  (block = input tile, I = TILE_SIZE + W - 1)");

    // Part C: the lecture's 2D table (TILE_SIZE 8..64, MASK_WIDTH 5 and 9) plus a few more.
    {
        bool ok = true;
        const int tiles[] = {8, 16, 32, 64};
        for (int w : {1, 3, 5, 7, 9}) {
            for (int t : tiles) {
                double in_side = t + w - 1;
                double ref = (double)t * t * w * w / (in_side * in_side);
                double got = bandwidth_reduction_2d(t, w);
                if (ok && std::fabs(ref - got) > 1e-9) {
                    std::printf("      TILE_SIZE = %d, MASK_WIDTH = %d: expected %.4f, got %.4f\n",
                                t, w, ref, got);
                    ok = false;
                }
            }
        }
        s.record(ok, "C: bandwidth_reduction_2d  (lecture: 8x8 tile, W = 5 -> 1600/144 = 11.1)");
    }

    s.record(check_all([](const std::vector<float>& n, int w, int h, int wd, std::vector<float>& out) {
                 out.assign((size_t)h * wd, 0.0f);
                 std::memset(out.data(), 0xFF, out.size() * sizeof(float));
                 conv2d_pitched(n.data(), out.data(), w, h, wd);
                 return true;
             }),
             "D: conv2d_basic_pitched + conv2d_pitched  (cudaMallocPitch, N[row*pitch + col])");

    if (benchmarks_enabled() && s.failed == 0) {
        {
            float* p = nullptr;
            size_t pitch_bytes = 0;
            CUDA_CHECK(cudaMallocPitch((void**)&p, &pitch_bytes, 777 * sizeof(float), 4));
            std::printf("  [INFO] cudaMallocPitch on this GPU: a row of 777 floats (3108 B) gets\n"
                        "  [INFO]  pitch %zu B = %zu floats, so N[r][c] is N[r * %zu + c]\n",
                        pitch_bytes, pitch_bytes / sizeof(float), pitch_bytes / sizeof(float));
            CUDA_CHECK(cudaFree(p));
        }
        const int height = 4096, width = 4096;
        auto n = random_floats((size_t)height * width, 99);
        DeviceBuffer<float> dN(n), dP((size_t)height * width);
        for (int w : {5, 7}) {
            auto mask = random_floats((size_t)w * w, 100 + w);
            upload_mask(mask.data(), w);
            float ms_basic = time_ms([&] { run_basic(dN.ptr, dP.ptr, w, height, width); });
            float ms_tiled =
                time_ms([&] { launch_conv2d_tiled(dN.ptr, dP.ptr, w, height, width); });
            std::printf("  [INFO] 4096x4096, mask %dx%d: basic %.3f ms, tiled %.3f ms (x%.2f);"
                        " formula: %.1fx less DRAM traffic\n",
                        w, w, ms_basic, ms_tiled, ms_basic / ms_tiled,
                        bandwidth_reduction_2d(TILE_SIZE, w));
        }
        std::printf("  [INFO] (The formula counts DRAM reads as if there were no caches. The basic\n"
                    "  [INFO]  kernel's repeated reads mostly hit L1/L2, while the tiled kernel pays\n"
                    "  [INFO]  for idle threads and a barrier, so x1.0 or even slightly below is a\n"
                    "  [INFO]  normal result on this GPU. See Check yourself Q6.)\n");
    }
    return s.finish();
}
