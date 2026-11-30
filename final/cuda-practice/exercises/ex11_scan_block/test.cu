// ex11 checker — do not edit. Compares against a CPU reference.
#include "harness.cuh"

#ifndef STUDENT_SRC
#define STUDENT_SRC "exercise.cu"
#endif
#include STUDENT_SRC

using namespace harness;

// Inclusive scan of every section of `section` elements, each one on its own.
static std::vector<float> section_scan_ref(const std::vector<float>& x, int section) {
    std::vector<float> y(x.size());
    double acc = 0.0;
    for (size_t i = 0; i < x.size(); ++i) {
        if (i % section == 0) acc = 0.0;  // a new section starts from 0
        acc += x[i];
        y[i] = (float)acc;
    }
    return y;
}

// Integer values 0..9 stored as floats. Every partial sum of a section is a
// small integer, which float represents exactly in ANY order of additions, so
// the comparison below is exact (tolerance 0).
static std::vector<float> int_floats(size_t n, unsigned seed) {
    auto v = random_ints(n, seed, 0, 9);
    return std::vector<float>(v.begin(), v.end());
}

typedef void (*Runner)(const float*, float*, int, int);

static void run_ks(const float* dX, float* dY, int n, int block) {
    KS_scan_kernel<<<(n + block - 1) / block, block>>>(dX, dY, n);
}
static void run_ks_db(const float* dX, float* dY, int n, int block) {
    KS_scan_double_buffer_kernel<<<(n + block - 1) / block, block>>>(dX, dY, n);
}
static void run_bk(const float* dX, float* dY, int n, int /*block: chosen by launch_BK_scan*/) {
    launch_BK_scan(dX, dY, n);
}

// One input, one block size. `section` = elements per block.
static bool run_case(Runner run, const std::vector<float>& x, int block, int section,
                     bool show_all = false) {
    int n = (int)x.size();
    const int extra = 1024;  // guard zone after the valid output
    DeviceBuffer<float> dX(x), dY(n + extra);
    dY.fill_bytes(0xFF);  // NaN: an element the kernel never writes is wrong
    run(dX.ptr, dY.ptr, n, block);
    CUDA_CHECK_KERNEL();
    auto y = dY.download();
    auto ref = section_scan_ref(x, section);
    bool ok = compare_float(ref.data(), y.data(), n, 0.0f, 3) && tail_untouched(y, n, "Y");
    if (!ok && show_all) {
        std::printf("      expected [");
        for (int k = 0; k < n; ++k) std::printf(" %g", ref[k]);
        std::printf(" ]\n      got      [");
        for (int k = 0; k < n; ++k) std::printf(" %g", y[k]);
        std::printf(" ]\n");
    }
    return ok;
}

// Lecture example first, then many sizes x block sizes. Stops at the first failure.
static bool check_all(Runner run, const std::vector<int>& blocks, bool brent_kung) {
    const std::vector<float> lecture = {3, 1, 7, 0, 4, 1, 6, 3};  // -> 3 4 11 11 15 16 22 25
    int lec_block = brent_kung ? SECTION_SIZE / 2 : 8;
    int lec_section = brent_kung ? SECTION_SIZE : 8;
    if (!run_case(run, lecture, lec_block, lec_section, true)) {
        std::printf("      (failing case: the lecture's [3 1 7 0 4 1 6 3], blockDim.x = %d)\n",
                    lec_block);
        return false;
    }
    const int sizes[] = {1, 31, 32, 33, 255, 256, 257, 1000, 1023, 1024, 1025, 2048, 4097,
                         100003, 1 << 20};
    unsigned seed = 1;
    for (int b : blocks) {
        for (int n : sizes) {
            auto x = int_floats(n, seed++);
            int section = brent_kung ? SECTION_SIZE : b;
            if (!run_case(run, x, b, section)) {
                std::printf("      (failing case: input_size = %d, blockDim.x = %d, "
                            "section = %d elements)\n",
                            n, brent_kung ? SECTION_SIZE / 2 : b, section);
                return false;
            }
        }
    }
    return true;
}

int main() {
    Suite s("ex11 scan inside a block");

    s.record(check_all(run_ks, {32, 256, 1024}, false),
             "A: KS_scan_kernel  (2 barriers per step, temp = 0, load 0 / no write past input_size)");
    s.record(check_all(run_ks_db, {32, 256, 1024}, false),
             "B: KS_scan_double_buffer_kernel  (source/destination swap, 1 barrier per step)");
    s.record(check_all(run_bk, {SECTION_SIZE / 2}, true),
             "C: BK_scan_kernel + launch_BK_scan  (1024-element sections, 512 threads)");

    // Part D: count additions for one section of n = 1, 2, 4, ..., 4096.
    {
        bool ok = true;
        for (int k = 0; k <= 12 && ok; ++k) {
            long n = 1L << k;
            long ks_ref = n * k - (n - 1);   // n log n - (n - 1)
            long bk_ref = 2 * (n - 1) - k;   // (n - 1) + (n - 1 - log n)
            long ks = ks_adds((int)n);
            long bk = bk_adds((int)n);
            if (ks != ks_ref) {
                std::printf("      ks_adds(%ld): expected %ld, got %ld\n", n, ks_ref, ks);
                ok = false;
            }
            if (bk != bk_ref) {
                std::printf("      bk_adds(%ld): expected %ld, got %ld\n", n, bk_ref, bk);
                ok = false;
            }
        }
        s.record(ok, "D: ks_adds + bk_adds  (n = 8: KS 7+6+4 = 17, BK (4+2+1)+(1+3) = 11)");
    }

    if (benchmarks_enabled() && s.failed == 0) {
        const int n = 1 << 24;
        auto x = int_floats(n, 7);
        DeviceBuffer<float> dX(x), dY(n);
        float ms_copy = time_ms([&] {
            CUDA_CHECK(cudaMemcpy(dY.ptr, dX.ptr, (size_t)n * sizeof(float),
                                  cudaMemcpyDeviceToDevice));
        });
        float ms_ks = time_ms([&] { run_ks(dX.ptr, dY.ptr, n, 1024); });
        float ms_db = time_ms([&] { run_ks_db(dX.ptr, dY.ptr, n, 1024); });
        float ms_bk = time_ms([&] { run_bk(dX.ptr, dY.ptr, n, 0); });
        float ms_ks256 = time_ms([&] { run_ks(dX.ptr, dY.ptr, n, 256); });
        std::printf("  [INFO] 2^24 floats, 1024-element sections: KS %.3f ms (1024 thr),"
                    " KS double-buffer %.3f ms, BK %.3f ms (512 thr)\n", ms_ks, ms_db, ms_bk);
        std::printf("  [INFO] KS with 256-element sections (256 thr): %.3f ms;"
                    " device-to-device copy of X: %.3f ms\n", ms_ks256, ms_copy);
        std::printf("  [INFO] (the copy is the floor for any kernel that reads X once and"
                    " writes Y once)\n");
        std::printf("  [INFO] adds per 1024-element section: KS %ld, BK %ld, sequential 1023\n",
                    ks_adds(1024), bk_adds(1024));
    }
    return s.finish();
}
