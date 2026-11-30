// ex06 checker — do not edit. Compares against a CPU reference.
#include "harness.cuh"

#ifndef STUDENT_SRC
#define STUDENT_SRC "exercise.cu"
#endif
#include STUDENT_SRC

using namespace harness;

static std::vector<float> conv1d_ref(const std::vector<float>& n,
                                     const std::vector<float>& mask) {
    int width = (int)n.size(), w = (int)mask.size();
    std::vector<float> p(width);
    for (int i = 0; i < width; ++i) {
        double acc = 0.0;
        for (int j = 0; j < w; ++j) {
            int k = i - w / 2 + j;
            if (k >= 0 && k < width) acc += (double)n[k] * mask[j];
        }
        p[i] = (float)acc;
    }
    return p;
}

typedef void (*Runner)(const float*, float*, int, int);

static void run_basic(const float* dN, float* dP, int w, int width) {
    conv1d_basic<<<(width + 255) / 256, 256>>>(dN, dP, w, width);
}

// Runs `run` over every (mask width, array width) pair; stops at the first failure.
static bool check_all(Runner run) {
    const int widths[] = {1, 7, 255, 256, 257, 1000, 100003};
    const int masks[] = {1, 3, 5, 9, 15};
    const int extra = 64;  // guard zone after the valid output
    unsigned seed = 1;
    for (int w : masks) {
        for (int width : widths) {
            auto n = random_floats(width, seed++);
            auto mask = random_floats(w, seed++);
            upload_mask(mask.data(), w);
            DeviceBuffer<float> dN(n), dP(width + extra);
            dP.fill_bytes(0xFF);
            run(dN.ptr, dP.ptr, w, width);
            CUDA_CHECK_KERNEL();
            auto p = dP.download();
            auto ref = conv1d_ref(n, mask);
            bool ok = compare_float(ref.data(), p.data(), width, 1e-4f, 3) &&
                      tail_untouched(p, width, "P");
            if (!ok) {
                std::printf("      (failing case: width = %d, mask_width = %d)\n", width, w);
                return false;
            }
        }
    }
    return true;
}

int main() {
    Suite s("ex06 conv1d");

    s.record(check_all(run_basic),
             "A: upload_mask + conv1d_basic  (constant memory, ghost cells = 0, i < width)");
    s.record(check_all(launch_conv1d_tiled),
             "B: conv1d_tiled + launch_conv1d_tiled  (Design 2: block = input tile)");

    // Part C: the lecture's table (TILE 16..256, MASK_WIDTH 5 and 9) plus 8/5 = 3.33.
    {
        bool ok = true;
        const int tiles[] = {8, 16, 32, 64, 128, 256};
        for (int w : {5, 9}) {
            for (int t : tiles) {
                double ref = (double)t * w / (t + w - 1);
                double got = bandwidth_reduction_1d(t, w);
                if (std::fabs(ref - got) > 1e-9) {
                    std::printf("      tile = %d, mask_width = %d: expected %.4f, got %.4f\n",
                                t, w, ref, got);
                    ok = false;
                }
            }
        }
        s.record(ok, "C: bandwidth_reduction_1d  (lecture table, e.g. 8 and 5 -> 3.33)");
    }

    if (benchmarks_enabled() && s.failed == 0) {
        const int width = 1 << 24, w = 9;
        auto n = random_floats(width, 99);
        auto mask = random_floats(w, 100);
        upload_mask(mask.data(), w);
        DeviceBuffer<float> dN(n), dP(width);
        float ms_basic = time_ms([&] { run_basic(dN.ptr, dP.ptr, w, width); });
        float ms_tiled = time_ms([&] { launch_conv1d_tiled(dN.ptr, dP.ptr, w, width); });
        std::printf("  [INFO] width 2^24, mask 9: basic %.3f ms, tiled %.3f ms (x%.2f)\n",
                    ms_basic, ms_tiled, ms_basic / ms_tiled);
        std::printf("  [INFO] (The 1D formula predicts ~4.9x less DRAM traffic, but it ignores\n"
                    "  [INFO]  caches: on modern GPUs L1/L2 already catch most of this reuse,\n"
                    "  [INFO]  so a measured speedup near 1x is normal here.)\n");
    }
    return s.finish();
}
