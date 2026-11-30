// ex15 checker — do not edit. Compares against a single-domain CPU Jacobi.
#include "harness.cuh"

#ifndef STUDENT_SRC
#define STUDENT_SRC "exercise.cu"
#endif
#include STUDENT_SRC

#include <algorithm>
#include <chrono>

using namespace harness;

static const int kMaxDomains = 8;

static void ref_decompose(int ny, int num, int d, int* start, int* rows) {
    int chunk = ny / num, rem = ny % num;
    *rows = chunk + (d < rem ? 1 : 0);
    *start = d * chunk + std::min(d, rem);
}

// One Jacobi step on the whole grid, periodic in y, columns 0 and nx-1 fixed.
// Same float expression and order as jacobi_kernel, so the results match bit for bit.
static double ref_step(const std::vector<float>& a, std::vector<float>& a_new, int nx, int ny) {
    double l2 = 0.0;
    a_new = a;  // keeps the boundary columns
    for (int iy = 0; iy < ny; ++iy) {
        int up = (iy - 1 + ny) % ny, down = (iy + 1) % ny;
        for (int ix = 1; ix < nx - 1; ++ix) {
            float v = 0.25f * (a[iy * nx + ix + 1] + a[iy * nx + ix - 1] + a[up * nx + ix] +
                               a[down * nx + ix]);
            a_new[iy * nx + ix] = v;
            double r = (double)v - a[iy * nx + ix];
            l2 += r * r;
        }
    }
    return std::sqrt(l2);
}

// ---------------------------------------------------------------------------
// Part A
// ---------------------------------------------------------------------------
static bool check_decompose() {
    for (int num = 1; num <= kMaxDomains; ++num) {
        for (int ny = num; ny <= 300; ++ny) {
            int next = 0;
            for (int d = 0; d < num; ++d) {
                int rs = -1, nr = -1, ers, enr;
                decompose(ny, num, d, &rs, &nr);
                ref_decompose(ny, num, d, &ers, &enr);
                if (rs != ers || nr != enr) {
                    std::printf("      ny = %d, num_domains = %d, domain %d: expected row_start = %d,"
                                " num_rows = %d; got row_start = %d, num_rows = %d\n",
                                ny, num, d, ers, enr, rs, nr);
                    return false;
                }
                next += nr;
            }
            if (next != ny) return false;  // cannot happen if the above matched
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// Part B: one round of halo_exchange on a_new with known row values
// ---------------------------------------------------------------------------
static float row_value(int global_row, int ix) { return (float)(global_row * 1000 + ix); }

static bool check_halo() {
    struct Case { int nx, ny, num; };
    const Case cases[] = {{64, 37, 1}, {64, 37, 2}, {5, 5, 4}, {34, 33, 3}, {130, 101, 4}, {40, 64, 8}};
    for (const Case& c : cases) {
        std::vector<float> grid((size_t)c.nx * c.ny, 0.0f);
        Domain dom[kMaxDomains];
        setup_domains(dom, c.num, c.nx, c.ny, grid.data());
        // a_new: owned rows get row_value, halo rows get -1
        for (int d = 0; d < c.num; ++d) {
            Domain& D = dom[d];
            std::vector<float> buf((size_t)(D.iy_end + 1) * c.nx, -1.0f);
            for (int r = D.iy_start; r < D.iy_end; ++r)
                for (int ix = 0; ix < c.nx; ++ix)
                    buf[(size_t)r * c.nx + ix] = row_value(D.row_start + r - D.iy_start, ix);
            CUDA_CHECK(cudaSetDevice(D.dev));
            CUDA_CHECK(cudaMemcpy(D.a_new, buf.data(), buf.size() * sizeof(float),
                                  cudaMemcpyHostToDevice));
        }
        for (int d = 0; d < c.num; ++d) {
            CUDA_CHECK(cudaSetDevice(dom[d].dev));
            halo_exchange(dom, c.num, d, c.nx);
        }
        bool ok = true;
        for (int d = 0; d < c.num && ok; ++d) {
            Domain& D = dom[d];
            CUDA_CHECK(cudaSetDevice(D.dev));
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<float> buf((size_t)(D.iy_end + 1) * c.nx);
            CUDA_CHECK(cudaMemcpy(buf.data(), D.a_new, buf.size() * sizeof(float),
                                  cudaMemcpyDeviceToHost));
            int rows = D.iy_end - D.iy_start;
            for (int r = 0; r <= D.iy_end && ok; ++r) {
                int g = ((D.row_start - 1 + r) % c.ny + c.ny) % c.ny;  // global row expected here
                for (int ix = 0; ix < c.nx; ++ix) {
                    float want = row_value(g, ix), got = buf[(size_t)r * c.nx + ix];
                    if (got != want) {
                        const char* what = r == 0 ? "top halo (local row 0)"
                                         : r == D.iy_end ? "bottom halo (local row iy_end)"
                                                         : "an owned row (must not change)";
                        std::printf("      nx = %d, ny = %d, num_domains = %d: domain %d (owns global"
                                    " rows %d..%d), %s, column %d:\n"
                                    "      expected %.0f (= global row %d), got %.0f%s\n",
                                    c.nx, c.ny, c.num, d, D.row_start, D.row_start + rows - 1, what,
                                    ix, want, g, got, got == -1.0f ? " (never written)" : "");
                        ok = false;
                        break;
                    }
                }
            }
        }
        free_domains(dom, c.num);
        if (!ok) return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Part C: K full iterations vs the single-domain CPU reference
// ---------------------------------------------------------------------------
static bool check_jacobi() {
    struct Grid { int nx, ny; };
    const Grid grids[] = {{5, 5}, {6, 7}, {34, 33}, {64, 37}, {130, 101}, {257, 250}};
    const int K = 12;
    unsigned seed = 7;
    for (const Grid& g : grids) {
        auto init = random_floats((size_t)g.nx * g.ny, seed++, 0.0f, 1.0f);
        // CPU reference: K steps, the L2 norm of every step
        std::vector<float> ref = init, tmp;
        std::vector<float> ref_l2(K);
        for (int k = 0; k < K; ++k) {
            ref_l2[k] = (float)ref_step(ref, tmp, g.nx, g.ny);
            std::swap(ref, tmp);
        }
        for (int num = 1; num <= 4; ++num) {
            if (num > g.ny) continue;
            Domain dom[kMaxDomains];
            setup_domains(dom, num, g.nx, g.ny, init.data());
            std::vector<float> got_l2(K);
            for (int k = 0; k < K; ++k) got_l2[k] = jacobi_iteration(dom, num, g.nx);
            std::vector<float> got((size_t)g.nx * g.ny, -1.0f);
            download_domains(dom, num, g.nx, got.data());
            free_domains(dom, num);
            CUDA_CHECK(cudaGetLastError());

            bool ok = compare_float(ref.data(), got.data(), got.size(), 1e-6f, 3);
            if (ok) {
                ok = compare_float(ref_l2.data(), got_l2.data(), K, 1e-4f, 3);
                if (!ok) std::printf("      (the grid is right, the returned L2 norm per iteration is not)\n");
            } else {
                int ix = -1, iy = -1;
                for (size_t i = 0; i < got.size(); ++i)
                    if (std::fabs(got[i] - ref[i]) > 1e-6f * std::fmax(1.0f, std::fabs(ref[i]))) {
                        iy = (int)(i / g.nx); ix = (int)(i % g.nx);
                        break;
                    }
                std::printf("      first wrong point: row iy = %d, column ix = %d\n", iy, ix);
            }
            if (!ok) {
                std::printf("      (failing case: nx = %d, ny = %d, num_domains = %d, %d iterations)\n",
                            g.nx, g.ny, num, K);
                return false;
            }
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// Part D
// ---------------------------------------------------------------------------
static bool check_peers() {
    const int counts[] = {1, 2, 3, 4, 8};
    for (int dc : counts) {
        for (int num = 1; num <= kMaxDomains; ++num) {
            for (int d = 0; d < num; ++d) {
                int me = d % dc, top = d > 0 ? d - 1 : num - 1, bottom = (d + 1) % num;
                std::vector<int> want;
                if (top % dc != me) want.push_back(top % dc);
                if (bottom % dc != me && bottom % dc != top % dc) want.push_back(bottom % dc);
                int peers[2] = {-1, -1};
                int n = peer_devices(d, num, dc, peers);
                std::vector<int> got;
                if (n >= 0 && n <= 2) got.assign(peers, peers + n);
                std::sort(want.begin(), want.end());
                std::sort(got.begin(), got.end());
                if (n != (int)want.size() || got != want) {
                    std::printf("      device_count = %d, num_domains = %d, domain %d (device %d,"
                                " top = domain %d on device %d, bottom = domain %d on device %d):\n"
                                "      expected %zu peer(s)", dc, num, d, me, top, top % dc, bottom,
                                bottom % dc, want.size());
                    for (int p : want) std::printf(" %d", p);
                    std::printf(", got %d\n", n);
                    return false;
                }
            }
        }
    }
    // enable_p2p must not leave an error behind (call it twice: on a multi-GPU
    // node the second call hits cudaErrorPeerAccessAlreadyEnabled).
    for (int rep = 0; rep < 2; ++rep)
        for (int num = 1; num <= 4; ++num) enable_p2p(num);
    cudaError_t err = cudaGetLastError();
    CUDA_CHECK(cudaSetDevice(0));
    if (err != cudaSuccess) {
        std::printf("      enable_p2p left the error \"%s\" behind (clear it with cudaGetLastError)\n",
                    cudaGetErrorName(err));
        return false;
    }
    return true;
}

int main() {
    Suite s("ex15 multi-GPU Jacobi");

    bool a_ok = check_decompose();
    s.record(a_ok, "A: decompose  (ny rows split as evenly as possible, first ny % num get +1)");

    if (a_ok) {
        s.record(check_halo(), "B: halo_exchange  (first row -> top's bottom halo, last row -> bottom's top halo)");
        s.record(check_jacobi(),
                 "C: jacobi_iteration  (1-4 domains == single-domain CPU Jacobi, grid and L2 norm)");
    } else {
        std::printf("      (B and C need a working Part A: setup_domains uses decompose)\n");
        s.record(false, "B: halo_exchange  (skipped: Part A must pass first)");
        s.record(false, "C: jacobi_iteration  (skipped: Part A must pass first)");
    }

    s.record(check_peers(),
             "D: peer_devices + enable_p2p  (slide \"Enable P2P\"; skip self, skip duplicates)");

    if (benchmarks_enabled() && s.failed == 0) {
        const int nx = 4096, ny = 4096, iters = 50;
        auto init = random_floats((size_t)nx * ny, 99, 0.0f, 1.0f);
        std::printf("  [INFO] this machine has %d real GPU(s); all domains share device 0\n",
                    real_device_count());
        for (int num : {1, 2, 4, 8}) {
            Domain dom[kMaxDomains];
            setup_domains(dom, num, nx, ny, init.data());
            enable_p2p(num);
            for (int k = 0; k < 3; ++k) jacobi_iteration(dom, num, nx);  // warm-up
            auto t0 = std::chrono::steady_clock::now();
            for (int k = 0; k < iters; ++k) jacobi_iteration(dom, num, nx);
            auto t1 = std::chrono::steady_clock::now();
            free_domains(dom, num);
            double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
            double halo_kb = 2.0 * num * nx * sizeof(float) / 1024.0;
            double gbs = 2.0 * nx * ny * sizeof(float) / (ms * 1e6);  // read a + write a_new
            std::printf("  [INFO] %dx%d, %d domain(s): %.3f ms / iteration (~%.0f GB/s), halo copies"
                        " %.0f KB / iteration\n", nx, ny, num, ms, gbs, halo_kb);
        }
        std::printf("  [INFO] (All domains share ONE GPU here, so the time stays about the same for\n"
                    "  [INFO]  1..8 domains: the halo copies are KBs, the grid is 2 x 64 MB per\n"
                    "  [INFO]  iteration. On a real node every domain would have its own GPU and\n"
                    "  [INFO]  memory bandwidth; we cannot measure that here. The numbers jump if\n"
                    "  [INFO]  another program uses the GPU at the same time.)\n");
    }
    return s.finish();
}
