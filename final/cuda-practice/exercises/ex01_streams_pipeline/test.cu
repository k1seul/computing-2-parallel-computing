// ex01 checker — do not edit. Compares against a CPU reference.
#include "harness.cuh"

#include <chrono>

#ifndef STUDENT_SRC
#define STUDENT_SRC "exercise.cu"
#endif
#include STUDENT_SRC

using namespace harness;

// ---------------------------------------------------------------------------
// A "gate": a 1-thread kernel that blocks a stream until the host opens it
// (or until 1 s has passed). With a gate at the front of a stream, nothing the
// student enqueues there can run before the test says so. This makes two
// mistakes visible every time instead of by bad luck:
//   * a missing stream dependency (work runs before the data has arrived)
//   * a host-blocking call inside the student's function (the host cannot
//     open the gate, so the gate times out)
// compute-sanitizer serializes kernel launches, so gates are skipped there.
// ---------------------------------------------------------------------------
static bool under_sanitizer() {
    return std::getenv("HARNESS_NO_BENCH") != nullptr ||
           std::getenv("NV_SANITIZER_INJECTION_PORT_BASE") != nullptr;
}

__device__ __forceinline__ unsigned long long global_ns() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

__global__ void gate_kernel(volatile int* flags, long long timeout_ns) {
    unsigned long long t0 = global_ns();
    while (flags[0] == 0) {
        if ((long long)(global_ns() - t0) > timeout_ns) {
            flags[1] = 1;  // timed out: the host never opened the gate
            break;
        }
    }
}

struct Gates {
    PinnedBuffer<int> flags{2};  // [0] = open, [1] = timed out
    void close(cudaStream_t* streams, int k) {
        flags[0] = 0;
        flags[1] = 0;
        for (int j = 0; j < k; ++j) gate_kernel<<<1, 1, 0, streams[j]>>>(flags.ptr, 1000000000LL);
        CUDA_CHECK(cudaGetLastError());
    }
    bool timed_out() const { return *(volatile const int*)&flags.ptr[1] != 0; }
    void open() { *(volatile int*)&flags.ptr[0] = 1; }
};

static cudaStream_t make_stream() {
    cudaStream_t s;
    CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    return s;
}

static void fill_pinned(PinnedBuffer<float>& p, size_t n, unsigned seed) {
    auto v = random_floats(n, seed, 0.0f, 1.0f);
    std::memcpy(p.ptr, v.data(), n * sizeof(float));
}

// ---------------------------------------------------------------- Part A
static bool check_part_a(bool use_gate) {
    cudaStream_t copyS = make_stream(), compS = make_stream();
    Gates gates;
    const int sizes[] = {1, 1000, 100003, 1 << 22};
    const int extra = 64;
    unsigned seed = 1;
    bool ok = true;
    for (int n : sizes) {
        PinnedBuffer<float> h(n);
        fill_pinned(h, n, seed++);
        DeviceBuffer<float> d(n), out(n + extra);
        d.fill_bytes(0xFF);  // sentinel: NaN until the copy has arrived
        out.fill_bytes(0xFF);
        CUDA_CHECK(cudaDeviceSynchronize());

        if (use_gate) gates.close(&copyS, 1);
        copy_then_consume(d.ptr, h.ptr, out.ptr, n, copyS, compS);
        bool host_waited = false;
        if (use_gate) {
            host_waited = gates.timed_out();
            gates.open();
        }
        CUDA_CHECK(cudaStreamSynchronize(compS));  // like the slide: wait for computeStream only
        auto got = out.download();
        CUDA_CHECK(cudaDeviceSynchronize());

        if (host_waited) {
            std::printf("      copy_then_consume() made the host wait for the copy (cudaMemcpy,\n"
                        "      cudaStreamSynchronize or cudaDeviceSynchronize inside?). Only enqueue.\n");
            ok = false;
        } else {
            std::vector<float> ref(n);
            for (int i = 0; i < n; ++i) ref[i] = 2.0f * h[i] + 1.0f;
            ok = compare_float(ref.data(), got.data(), n, 1e-6f, 3) && tail_untouched(got, n, "out");
        }
        if (!ok) {
            std::printf("      (failing case: n = %d)\n", n);
            break;
        }
    }
    CUDA_CHECK(cudaStreamDestroy(copyS));
    CUDA_CHECK(cudaStreamDestroy(compS));
    return ok;
}

// ---------------------------------------------------------------- Part B
static float process_ref(float x, int work) {
    float y = x;
    for (int k = 0; k < work; k++) y = y * 0.999f + x * 0.001f;
    return y + 1.0f;
}

static bool check_part_b(bool use_gate) {
    cudaStream_t ss[4];
    for (auto& s : ss) s = make_stream();
    Gates gates;
    struct Case { int n, nchunks, nstreams; };
    const Case cases[] = {{1000, 4, 2},    {10, 4, 1},   {10, 8, 4},           {5, 1, 1},
                          {100003, 3, 2},  {1000, 7, 4}, {(1 << 20) + 13, 8, 4}, {(1 << 20) + 13, 5, 1}};
    const int work = 8, extra = 64;
    unsigned seed = 11;
    bool ok = true;
    for (const Case& c : cases) {
        int n = c.n;
        PinnedBuffer<float> h_in(n), h_out(n + extra);
        fill_pinned(h_in, n, seed++);
        std::memset(h_out.ptr, 0xFF, (n + extra) * sizeof(float));
        DeviceBuffer<float> d_in(n), d_out(n);
        d_in.fill_bytes(0xFF);  // NaN until the H2D copy of that chunk has happened
        d_out.fill_bytes(0x00);
        CUDA_CHECK(cudaDeviceSynchronize());

        if (use_gate) gates.close(ss, c.nstreams);
        pipeline(h_in.ptr, h_out.ptr, d_in.ptr, d_out.ptr, n, c.nchunks, ss, c.nstreams, work);
        bool host_waited = false, early_write = false;
        if (use_gate) {
            host_waited = gates.timed_out();
            const unsigned char* p = reinterpret_cast<const unsigned char*>(h_out.ptr);
            for (size_t b = 0; b < (size_t)n * sizeof(float) && !host_waited; ++b)
                if (p[b] != 0xFF) { early_write = true; break; }
            gates.open();
        }
        CUDA_CHECK(cudaDeviceSynchronize());

        if (host_waited) {
            std::printf("      pipeline() made the host wait (a blocking cudaMemcpy or a\n"
                        "      synchronize inside the loop?). Only enqueue async work.\n");
            ok = false;
        } else if (early_write) {
            std::printf("      h_out was written before the streams were allowed to run: a copy did\n"
                        "      not go into streams[c %% nstreams] (blocking cudaMemcpy or stream 0?).\n");
            ok = false;
        } else {
            std::vector<float> got(h_out.ptr, h_out.ptr + n + extra);
            std::vector<float> ref(n);
            for (int i = 0; i < n; ++i) ref[i] = process_ref(h_in[i], work);
            ok = compare_float(ref.data(), got.data(), n, 1e-4f, 3) && tail_untouched(got, n, "h_out");
        }
        if (!ok) {
            std::printf("      (failing case: n = %d, nchunks = %d, nstreams = %d)\n", n, c.nchunks,
                        c.nstreams);
            break;
        }
    }
    for (auto& s : ss) CUDA_CHECK(cudaStreamDestroy(s));
    return ok;
}

// ---------------------------------------------------------------- Part C
static float ref_h2d_ms(float* d, const float* h, size_t bytes, cudaStream_t s) {
    cudaEvent_t a, b;
    CUDA_CHECK(cudaEventCreate(&a));
    CUDA_CHECK(cudaEventCreate(&b));
    CUDA_CHECK(cudaEventRecord(a, s));
    CUDA_CHECK(cudaMemcpyAsync(d, h, bytes, cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaEventRecord(b, s));
    CUDA_CHECK(cudaEventSynchronize(b));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
    CUDA_CHECK(cudaEventDestroy(a));
    CUDA_CHECK(cudaEventDestroy(b));
    return ms;
}

static bool check_part_c(float* out_ms, float* out_ref) {
    const int n = 1 << 23;  // 32 MB
    cudaStream_t s = make_stream();
    PinnedBuffer<float> h(n);
    fill_pinned(h, n, 5);
    DeviceBuffer<float> d(n);
    d.fill_bytes(0);
    CUDA_CHECK(cudaDeviceSynchronize());

    float ref = 1e30f;
    for (int r = 0; r < 3; ++r) ref = std::fmin(ref, ref_h2d_ms(d.ptr, h.ptr, (size_t)n * sizeof(float), s));
    d.fill_bytes(0);
    CUDA_CHECK(cudaDeviceSynchronize());

    float ms = time_h2d_ms(d.ptr, h.ptr, n, s);
    bool idle = cudaStreamQuery(s) == cudaSuccess;  // the copy must be finished on return
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaStreamDestroy(s));
    *out_ms = ms;
    *out_ref = ref;

    auto got = d.download();
    if (!compare_float(h.ptr, got.data(), n, 0.0f, 3)) {
        std::printf("      d does not contain the copied data\n");
        return false;
    }
    if (!idle) {
        std::printf("      time_h2d_ms returned before the copy finished (missing cudaEventSynchronize(stop)?)\n");
        return false;
    }
    if (!(ms > ref / 4.0f && ms < ref * 4.0f)) {
        std::printf("      measured %.4f ms, but this copy takes about %.4f ms. Are start and stop\n"
                    "      recorded in stream s, around the copy, and is ms the elapsed time?\n", ms, ref);
        return false;
    }
    return true;
}

// ---------------------------------------------------------------- benchmark
template <typename F>
static double wall_ms(F fn, int reps = 3) {
    fn();
    CUDA_CHECK(cudaDeviceSynchronize());
    auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < reps; ++r) fn();
    CUDA_CHECK(cudaDeviceSynchronize());
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count() / reps;
}

static void benchmark() {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("  [INFO] %s: asyncEngineCount = %d (copy engines). With 2, H2D, kernel and D2H\n"
                "  [INFO]   of different chunks can all run at the same time (3-way concurrency).\n",
                prop.name, prop.asyncEngineCount);

    const int n = 1 << 24, work = 4096, nchunks = 16;
    const size_t bytes = (size_t)n * sizeof(float);
    PinnedBuffer<float> h_in(n), h_out(n);
    fill_pinned(h_in, n, 3);
    DeviceBuffer<float> d_in(n), d_out(n);
    cudaStream_t ss[4];
    for (auto& s : ss) s = make_stream();
    int blocks = (n + 255) / 256;

    double t_h2d = wall_ms([&] { CUDA_CHECK(cudaMemcpy(d_in.ptr, h_in.ptr, bytes, cudaMemcpyHostToDevice)); });
    double t_k = wall_ms([&] { process<<<blocks, 256>>>(d_in.ptr, d_out.ptr, n, work); });
    double t_d2h = wall_ms([&] { CUDA_CHECK(cudaMemcpy(h_out.ptr, d_out.ptr, bytes, cudaMemcpyDeviceToHost)); });
    double t_serial = wall_ms([&] {
        CUDA_CHECK(cudaMemcpy(d_in.ptr, h_in.ptr, bytes, cudaMemcpyHostToDevice));
        process<<<blocks, 256>>>(d_in.ptr, d_out.ptr, n, work);
        CUDA_CHECK(cudaMemcpy(h_out.ptr, d_out.ptr, bytes, cudaMemcpyDeviceToHost));
    });
    std::printf("  [INFO] n = 2^24 floats (64 MB), work = %d: H2D %.2f ms, kernel %.2f ms, D2H %.2f ms\n",
                work, t_h2d, t_k, t_d2h);
    std::printf("  [INFO] serial (cudaMemcpy, kernel, cudaMemcpy): %.2f ms\n", t_serial);
    for (int ns : {1, 2, 4}) {
        double t = wall_ms([&] { pipeline(h_in.ptr, h_out.ptr, d_in.ptr, d_out.ptr, n, nchunks, ss, ns, work); });
        std::printf("  [INFO] pipeline, %d chunks, %d stream%s: %.2f ms (x%.2f vs serial)\n", nchunks, ns,
                    ns == 1 ? " " : "s", t, t_serial / t);
    }
    std::printf("  [INFO] (1 stream = no overlap. More streams let copies in both directions and\n"
                "  [INFO]  the kernel overlap; the limit is the slowest stage, not the sum.)\n");
    {
        std::vector<float> p_in(h_in.ptr, h_in.ptr + n), p_out(n);
        double t = wall_ms([&] { pipeline(p_in.data(), p_out.data(), d_in.ptr, d_out.ptr, n, nchunks, ss, 4, work); });
        std::printf("  [INFO] same pipeline, 4 streams, but PAGEABLE host buffers: %.2f ms (x%.2f vs serial)\n"
                    "  [INFO]  (from pageable memory cudaMemcpyAsync is staged and cannot overlap)\n",
                    t, t_serial / t);
    }
    for (auto& s : ss) CUDA_CHECK(cudaStreamDestroy(s));
}

int main() {
    Suite s("ex01 streams and pipelining");
    bool gate = !under_sanitizer();

    // Load the kernels now. With CUDA's lazy loading, the FIRST launch of a
    // kernel loads its code, and that load is ordered after all pending work,
    // which would hide a missing stream dependency in the first test case.
    cudaFuncAttributes attr;
    CUDA_CHECK(cudaFuncGetAttributes(&attr, consume));
    CUDA_CHECK(cudaFuncGetAttributes(&attr, process));
    CUDA_CHECK(cudaFuncGetAttributes(&attr, gate_kernel));

    s.record(check_part_a(gate),
             "A: copy_then_consume  (event in copyStream, cudaStreamWaitEvent, kernel in computeStream)");
    s.record(check_part_b(gate),
             "B: pipeline  (chunk offset/count incl. remainder, 3 async ops in streams[c % nstreams])");
    float ms = 0.0f, ref = 0.0f;
    bool c_ok = check_part_c(&ms, &ref);
    s.record(c_ok, "C: time_h2d_ms  (cudaEventRecord x2 in the copy's stream, cudaEventSynchronize)");

    if (benchmarks_enabled() && s.failed == 0) {
        const int n = 1 << 23;
        const size_t bytes = (size_t)n * sizeof(float);
        std::vector<float> pageable(n, 1.0f);
        DeviceBuffer<float> d(n);
        float ms_pageable = time_ms([&] {
            CUDA_CHECK(cudaMemcpy(d.ptr, pageable.data(), bytes, cudaMemcpyHostToDevice));
        }, 3);
        std::printf("  [INFO] 32 MB H2D: pinned %.2f ms (%.1f GB/s, your time_h2d_ms), pageable %.2f ms (%.1f GB/s)\n",
                    ms, bytes / ms / 1e6, ms_pageable, bytes / ms_pageable / 1e6);
        benchmark();
    }
    return s.finish();
}
