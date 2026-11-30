// ex00 checker — do not edit. Compares against a CPU reference.
#include "harness.cuh"

#ifndef STUDENT_SRC
#define STUDENT_SRC "exercise.cu"
#endif
#include STUDENT_SRC

using namespace harness;

// ---------------------------------------------------------------- Part A
static bool check_part_a() {
    const dim3 shapes[] = {dim3(40, 2, 1), dim3(16, 16, 1), dim3(8, 4, 3), dim3(5, 7, 3),
                           dim3(32, 1, 1), dim3(1, 1, 1),   dim3(3, 3, 3), dim3(1, 64, 1)};
    const int extra = 64;
    for (dim3 b : shapes) {
        int threads = b.x * b.y * b.z;
        DeviceBuffer<int> dw(threads + extra), dl(threads + extra);
        dw.fill_bytes(0xFF);
        dl.fill_bytes(0xFF);
        record_warp_lane<<<1, b>>>(dw.ptr, dl.ptr);
        CUDA_CHECK_KERNEL();
        auto w = dw.download();
        auto l = dl.download();
        std::vector<int> rw(threads), rl(threads);
        for (unsigned z = 0; z < b.z; ++z)
            for (unsigned y = 0; y < b.y; ++y)
                for (unsigned x = 0; x < b.x; ++x) {
                    int tid = x + y * b.x + z * b.x * b.y;
                    rw[tid] = tid / 32;
                    rl[tid] = tid % 32;
                }
        bool ok = compare_exact(rw.data(), w.data(), threads, 3) &&
                  compare_exact(rl.data(), l.data(), threads, 3) &&
                  tail_untouched(w, threads, "warp") && tail_untouched(l, threads, "lane");
        if (!ok) {
            std::printf("      (failing case: record_warp_lane, block = dim3(%u,%u,%u))\n", b.x, b.y, b.z);
            return false;
        }
        int ref = (threads + 31) / 32, got = warps_per_block(b);
        if (got != ref) {
            std::printf("      warps_per_block(dim3(%u,%u,%u)) = %d, expected %d (%d threads)\n",
                        b.x, b.y, b.z, got, ref, threads);
            return false;
        }
    }
    const int sizes[] = {33, 128, 256, 48, 1024};
    for (int t : sizes) {
        int ref = (t + 31) / 32, got = warps_per_block(dim3(t));
        if (got != ref) {
            std::printf("      warps_per_block(dim3(%d)) = %d, expected %d\n", t, got, ref);
            return false;
        }
    }
    return true;
}

// ---------------------------------------------------------------- Part B
static void masks_ref(dim3 b, std::vector<unsigned>& act, std::vector<unsigned>& tak) {
    int threads = b.x * b.y, warps = (threads + 31) / 32;
    act.assign(warps, 0u);
    tak.assign(warps, 0u);
    for (unsigned y = 0; y < b.y; ++y)
        for (unsigned x = 0; x < b.x; ++x) {
            int tid = x + y * b.x;
            act[tid / 32] |= 1u << (tid % 32);
            if (y == 0) tak[tid / 32] |= 1u << (tid % 32);
        }
}

static bool check_part_b(bool print_table) {
    const dim3 shapes[] = {dim3(40, 2), dim3(16, 4), dim3(64, 2), dim3(8, 3), dim3(8, 8)};
    for (dim3 b : shapes) {
        std::vector<unsigned> ra, rt;
        masks_ref(b, ra, rt);
        int warps = (int)ra.size();
        DeviceBuffer<unsigned> da(warps + 4), dt(warps + 4);
        da.fill_bytes(0xFF);
        dt.fill_bytes(0xFF);
        branch_masks<<<1, b>>>(da.ptr, dt.ptr);
        CUDA_CHECK_KERNEL();
        auto a = da.download();
        auto t = dt.download();
        bool ok = true;
        for (int w = 0; w < warps && ok; ++w) {
            if (a[w] != ra[w] || t[w] != rt[w]) {
                std::printf("      warp %d: expected active %08x taken %08x, got active %08x taken %08x\n",
                            w, ra[w], rt[w], a[w], t[w]);
                ok = false;
            }
        }
        ok = ok && tail_untouched(a, warps, "active") && tail_untouched(t, warps, "taken");
        if (!ok) {
            std::printf("      (failing case: branch_masks, block = dim3(%u,%u))\n", b.x, b.y);
            return false;
        }
        if (print_table && b.x == 40 && b.y == 2) {
            std::printf("  [INFO] dim3(40,2), if (threadIdx.y == 0)   (slides count warps from 1):\n");
            for (int w = 0; w < warps; ++w)
                std::printf("  [INFO]   warp %d (slide \"Warp %d\"): active %08x  taken %08x  -> %s\n",
                            w, w + 1, a[w], t[w],
                            warp_diverges(a[w], t[w]) ? "DIVERGES (B and C serialized)" : "no divergence");
        }
    }
    // Host-only checks of warp_diverges (Part B2).
    struct Case { unsigned a, t; bool d; };
    const Case cases[] = {{0xffffffffu, 0xffffffffu, false}, {0xffffffffu, 0x000000ffu, true},
                          {0x0000ffffu, 0x00000000u, false}, {0x0000ffffu, 0x0000ffffu, false},
                          {0x0000ffffu, 0x00000001u, true},  {0xffffffffu, 0x00000000u, false},
                          {0xffffffffu, 0x80000000u, true}};
    for (const Case& c : cases) {
        if (warp_diverges(c.a, c.t) != c.d) {
            std::printf("      warp_diverges(active = %08x, taken = %08x) returned %s, expected %s\n",
                        c.a, c.t, c.d ? "false" : "true", c.d ? "true" : "false");
            return false;
        }
    }
    return true;
}

// ---------------------------------------------------------------- Part C
// Brute force: classify every thread that exists.
static void boundary_ref(int n, int bs, int& launched, int& divergent) {
    int blocks = (n + bs - 1) / bs, wpb = (bs + 31) / 32;
    launched = blocks * wpb;
    divergent = 0;
    for (int b = 0; b < blocks; ++b)
        for (int w = 0; w < wpb; ++w) {
            bool any_valid = false, any_invalid = false;
            for (int t = w * 32; t < (w + 1) * 32 && t < bs; ++t) {
                long long i = (long long)b * bs + t;
                if (i < n) any_valid = true; else any_invalid = true;
            }
            if (any_valid && any_invalid) ++divergent;
        }
}

static bool check_part_c() {
    struct Case { int n, bs; };
    const Case cases[] = {{1000, 256}, {1024, 256}, {992, 256}, {1000, 128}, {100, 48},
                          {96, 48},    {70, 40},    {1, 256},   {1, 1},      {33, 1},
                          {1000000, 256}, {1000001, 256}, {1000, 1000}, {5000, 96}};
    for (const Case& c : cases) {
        int rl, rd;
        boundary_ref(c.n, c.bs, rl, rd);
        int gl = count_warps_launched(c.n, c.bs);
        int gd = count_divergent_warps(c.n, c.bs);
        if (gl != rl || gd != rd) {
            std::printf("      n = %d, block_size = %d: expected %d warps launched / %d divergent, "
                        "got %d / %d\n", c.n, c.bs, rl, rd, gl, gd);
            return false;
        }
    }
    return true;
}

// ---------------------------------------------------------------- Part D
static std::vector<unsigned> aligned_ref(const std::vector<unsigned>& in, int iters) {
    std::vector<unsigned> out(in.size());
    for (size_t i = 0; i < in.size(); ++i)
        out[i] = ((i / 32) % 2 == 0) ? path_a(in[i], iters) : path_b(in[i], iters);
    return out;
}

static std::vector<unsigned> make_input(int n, unsigned seed) {
    auto r = random_ints(n, seed, 0, 0x7fffffff);
    return std::vector<unsigned>(r.begin(), r.end());
}

static bool check_part_d() {
    const int sizes[] = {1, 31, 32, 33, 1000, 100003};
    const int iters = 16, extra = 64;
    unsigned seed = 7;
    for (int n : sizes) {
        auto in = make_input(n, seed++);
        DeviceBuffer<unsigned> din(in), dout(n + extra);
        dout.fill_bytes(0xFF);
        warp_aligned_kernel<<<(n + 255) / 256, 256>>>(din.ptr, dout.ptr, n, iters);
        CUDA_CHECK_KERNEL();
        auto out = dout.download();
        auto ref = aligned_ref(in, iters);
        bool ok = compare_exact(ref.data(), out.data(), n, 3) && tail_untouched(out, n, "out");
        if (!ok) {
            std::printf("      (failing case: n = %d; rule: warp i/32 even -> path_a, odd -> path_b)\n", n);
            return false;
        }
    }
    return true;
}

int main() {
    Suite s("ex00 warps and divergence");

    s.record(check_part_a(),
             "A: record_warp_lane + warps_per_block  (linearize x, y, z; warp = tid/32, lane = tid%32)");

    bool b_ok = check_part_b(false);
    s.record(b_ok, "B: branch_masks + warp_diverges  (dim3(40,2): only the middle warp diverges)");
    if (b_ok) check_part_b(true);  // print the table for the lecture's example

    bool c_ok = check_part_c();
    s.record(c_ok, "C: count_warps_launched + count_divergent_warps  (n = 1000, 256 -> 32 warps, 1 divergent)");
    if (c_ok)
        std::printf("  [INFO] n = 1000, block 256: %d warps launched, %d divergent "
                    "(lecture: impact likely less than 3%%)\n",
                    count_warps_launched(1000, 256), count_divergent_warps(1000, 256));

    s.record(check_part_d(), "D: warp_aligned_kernel  (branch per warp: (i / 32) % 2)");

    if (benchmarks_enabled() && s.failed == 0) {
        const int n = 1 << 20, iters = 256;
        auto in = make_input(n, 99);
        DeviceBuffer<unsigned> din(in), dout(n);
        int blocks = (n + 255) / 256;
        float ms_div = time_ms([&] { divergent_kernel<<<blocks, 256>>>(din.ptr, dout.ptr, n, iters); });
        float ms_al = time_ms([&] { warp_aligned_kernel<<<blocks, 256>>>(din.ptr, dout.ptr, n, iters); });
        std::printf("  [INFO] n = 2^20, %d loop iterations: divergent %.3f ms, warp-aligned %.3f ms (x%.2f)\n",
                    iters, ms_div, ms_al, ms_div / ms_al);
        std::printf("  [INFO] (2 paths per warp -> each warp runs both loops; the cost model predicts ~2x)\n");
    }
    return s.finish();
}
