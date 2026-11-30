#include "harness.cuh"

#ifndef STUDENT_SRC
#define STUDENT_SRC "exercise.cu"
#endif
#include STUDENT_SRC

using namespace harness;

static int blocks_for(int n) { return (n + 255) / 256; }

int main() {
    Suite s("ex11 bug hunt");
    const int REPS = 30;  // races are intermittent: try several times

    // Bug 1 — the guard zone after `out` must stay untouched
    {
        bool ok = true;
        for (int n : {1, 300, 1000003}) {
            const int G = 512;
            auto in = random_floats(n + G, 20);
            std::vector<float> ref(n);
            for (int i = 0; i < n; ++i) ref[i] = 3.0f * in[i];
            DeviceBuffer<float> din(in), dout(n + G);
            dout.fill_bytes(0xFF);
            scale<<<blocks_for(n), 256>>>(din.ptr, dout.ptr, 3.0f, n);
            CUDA_CHECK_KERNEL();
            auto out = dout.download();
            ok = ok && compare_float(ref.data(), out.data(), n);
            for (int g = n; g < n + G && ok; ++g)
                if (!std::isnan(out[g])) {
                    std::printf("      n = %d: out[%d] was written (past the end)\n", n, g);
                    ok = false;
                }
        }
        s.record(ok, "bug 1: scale");
    }

    // Bug 2
    {
        bool ok = true;
        for (int n : {100, 256, 5000, 1 << 20}) {
            std::vector<int> in(n), ref(n);
            for (int i = 0; i < n; ++i) { in[i] = i * 7; ref[i] = i * 7 + 1; }
            DeviceBuffer<int> din(in), dout(n);
            dout.fill_bytes(0);
            add_one<<<blocks_for(n), 256>>>(din.ptr, dout.ptr, n);
            CUDA_CHECK_KERNEL();
            if (!compare_exact(ref.data(), dout.download().data(), n)) {
                std::printf("      (n = %d)\n", n);
                ok = false;
                break;
            }
        }
        s.record(ok, "bug 2: add_one");
    }

    // Bug 3
    {
        const int n = 256 * 4096;
        std::vector<int> in(n), ref(n);
        for (int i = 0; i < n; ++i) in[i] = i;
        for (int i = 0; i < n; ++i) ref[i] = in[(i / 256) * 256 + 255 - i % 256];
        bool ok = true;
        for (int r = 0; r < REPS && ok; ++r) {
            DeviceBuffer<int> din(in), dout(n);
            reverse_each_block<<<n / 256, 256>>>(din.ptr, dout.ptr, n);
            CUDA_CHECK_KERNEL();
            ok = compare_exact(ref.data(), dout.download().data(), n);
            if (!ok) std::printf("      (failed on repetition %d / %d)\n", r + 1, REPS);
        }
        s.record(ok, "bug 3: reverse_each_block");
    }

    // Bug 4
    {
        const int n = 1 << 20;
        auto in = random_floats(n, 21);
        int ref = 0;
        for (float v : in) ref += v > 0.0f;
        bool ok = true;
        for (int r = 0; r < 5 && ok; ++r) {
            DeviceBuffer<float> din(in);
            DeviceBuffer<int> dc(1);
            dc.fill_bytes(0);
            count_positive<<<blocks_for(n), 256>>>(din.ptr, n, dc.ptr);
            CUDA_CHECK_KERNEL();
            int got = dc.download()[0];
            if (got != ref) {
                std::printf("      expected %d, got %d\n", ref, got);
                ok = false;
            }
        }
        s.record(ok, "bug 4: count_positive");
    }

    // Bug 5
    {
        bool ok = true;
        for (int n : {123457, 1000, 256, 100}) {
            auto in = random_floats(n, 22);
            std::vector<float> out(n, 0.0f), ref(n);
            for (int i = 0; i < n; ++i) ref[i] = in[i] * in[i];
            square_gpu(in.data(), out.data(), n);
            if (!compare_float(ref.data(), out.data(), n)) {
                std::printf("      (n = %d)\n", n);
                ok = false;
                break;
            }
        }
        s.record(ok, "bug 5: square_gpu (host code, 2 bugs)");
    }

    // Bug 6
    {
        const int n = 256 * 8192, blocks = n / 256;
        auto in = random_floats(n, 23, 0.0f, 1.0f);
        std::vector<float> ref(blocks, 0.0f);
        for (int b = 0; b < blocks; ++b) {
            double acc = 0;
            for (int t = 0; t < 256; ++t) acc += in[b * 256 + t];
            ref[b] = (float)acc;
        }
        bool ok = true;
        for (int r = 0; r < REPS && ok; ++r) {
            DeviceBuffer<float> din(in), dp(blocks);
            block_sum<<<blocks, 256>>>(din.ptr, dp.ptr, n);
            CUDA_CHECK_KERNEL();
            ok = compare_float(ref.data(), dp.download().data(), blocks, 1e-4f, 3);
            if (!ok) std::printf("      (failed on repetition %d / %d)\n", r + 1, REPS);
        }
        s.record(ok, "bug 6: block_sum");
    }

    return s.finish();
}
