// ex04 checker — do not edit. Compares against hand-computed values and direct CUDA API calls.
#include "harness.cuh"

#ifndef STUDENT_SRC
#define STUDENT_SRC "exercise.cu"
#endif
#include STUDENT_SRC

using namespace harness;

// Other programs may share the GPU: take the best of a few timing runs.
template <typename F>
static float best_ms(F fn, int tries = 3, int reps = 10) {
    float best = 1e30f;
    for (int k = 0; k < tries; ++k) best = std::fmin(best, time_ms(fn, reps));
    return best;
}

// ---------------------------------------------------------------------------
// Part A: the lecture's occupancy formula
// ---------------------------------------------------------------------------
static bool check_part_a() {
    const SmLimits H100 = {2048, 32, 65536, 228 * 1024};    // lecture "Hopper SM resources"
    const SmLimits RTX4070 = {1536, 24, 65536, 100 * 1024};  // this machine (CC 8.9)
    struct Case {
        SmLimits sm;
        int threads, regs, smem, blocks;
        double occ;
        const char* what;
    };
    const Case cases[] = {
        {H100, 256, 64, 64 * 1024, 3, 0.375, "lecture H100 example: 8, 4, 3 -> 3 blocks = 24 warps"},
        {H100, 256, 64, 0, 4, 0.5, "same kernel without shared memory: registers limit"},
        {H100, 256, 16, 0, 8, 1.0, "threads-per-SM limit"},
        {H100, 32, 16, 0, 32, 0.5, "1-warp blocks hit the 32-blocks limit"},
        {H100, 1024, 40, 0, 1, 0.5, "1024-thread block: registers fit only once"},
        {H100, 128, 255, 0, 2, 0.125, "255 registers per thread"},
        {H100, 256, 32, 300 * 1024, 0, 0.0, "block needs more shared memory than the SM has"},
        {RTX4070, 1024, 32, 0, 1, 2.0 / 3.0, "RTX 4070: 1536 threads, a 1024-thread block fits once"},
        {RTX4070, 256, 32, 33 * 1024, 3, 0.5, "RTX 4070: 33 KB per block"},
        {RTX4070, 32, 32, 0, 24, 0.5, "RTX 4070: 1-warp blocks hit the 24-blocks limit"},
        {RTX4070, 768, 32, 0, 2, 1.0, "RTX 4070: 2 x 768 = 1536"},
    };
    for (const Case& c : cases) {
        int b = max_blocks_per_sm(c.sm, c.threads, c.regs, c.smem);
        double o = theoretical_occupancy(c.sm, c.threads, c.regs, c.smem);
        if (b != c.blocks || !(std::fabs(o - c.occ) < 1e-9)) {
            std::printf("      SM {threads %d, blocks %d, regs %d, smem %d B}, block of %d threads,\n"
                        "      %d regs/thread, %d B smem/block [%s]:\n"
                        "      expected %d blocks (occupancy %.4f), got %d blocks (occupancy %.4f)\n",
                        c.sm.max_threads, c.sm.max_blocks, c.sm.regs, c.sm.smem_bytes, c.threads,
                        c.regs, c.smem, c.what, c.blocks, c.occ, b, o);
            return false;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// Part B: device limits + occupancy API wrappers, checked against direct calls
// ---------------------------------------------------------------------------
struct KernelInfo {
    const char* name;
    Kernel k;
};
static const KernelInfo kKernels[] = {
    {"scale_kernel", scale_kernel},
    {"staged_kernel", staged_kernel},
    {"reg_heavy_kernel", reg_heavy_kernel},
};

static bool check_part_b(const cudaDeviceProp& prop) {
    SmLimits sm = limits_from_device(prop);
    if (sm.max_threads != prop.maxThreadsPerMultiProcessor ||
        sm.max_blocks != prop.maxBlocksPerMultiProcessor || sm.regs != prop.regsPerMultiprocessor ||
        sm.smem_bytes != (int)prop.sharedMemPerMultiprocessor) {
        std::printf("      limits_from_device: expected {%d, %d, %d, %zu}, got {%d, %d, %d, %d}\n",
                    prop.maxThreadsPerMultiProcessor, prop.maxBlocksPerMultiProcessor,
                    prop.regsPerMultiprocessor, prop.sharedMemPerMultiprocessor, sm.max_threads,
                    sm.max_blocks, sm.regs, sm.smem_bytes);
        return false;
    }
    for (const KernelInfo& ki : kKernels) {
        const bool staged = ki.k == staged_kernel;
        for (int threads : {32, 64, 128, 256, 512, 1024}) {
            for (size_t smem : {0, 4096, 8192, 16384, 33792, 49152}) {
                if (!staged && smem != 0) continue;
                if (staged && smem < threads * sizeof(float)) continue;  // kernel needs 1 float per thread
                int ref = -1;
                CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&ref, ki.k, threads, smem));
                int got = api_blocks_per_sm(ki.k, threads, smem);
                if (got != ref) {
                    std::printf("      api_blocks_per_sm(%s, %d threads, %zu B dynamic smem): "
                                "expected %d, got %d\n",
                                ki.name, threads, smem, ref, got);
                    return false;
                }
            }
        }
        size_t smem = staged ? 33792 : 0;
        int ref_grid = -1, ref_block = -1;
        CUDA_CHECK(cudaOccupancyMaxPotentialBlockSize(&ref_grid, &ref_block, ki.k, smem, 0));
        int got_grid = -1;
        int got_block = api_best_block_size(ki.k, smem, &got_grid);
        if (got_block != ref_block || got_grid != ref_grid) {
            std::printf("      api_best_block_size(%s, %zu B dynamic smem): expected block %d, "
                        "min grid %d; got block %d, min grid %d\n",
                        ki.name, smem, ref_block, ref_grid, got_block, got_grid);
            return false;
        }
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

// ---------------------------------------------------------------------------
// Part C: waves and the tail effect
// ---------------------------------------------------------------------------
static bool check_part_c() {
    struct Case { int blocks, sms, per_sm, waves, last; const char* what; };
    const Case cases[] = {
        {21, 10, 2, 2, 1, "lecture: 10 SMs x 2 blocks, 21 blocks"},
        {20, 10, 2, 1, 20, "exactly one full wave"},
        {40, 10, 2, 2, 20, "exactly two full waves"},
        {41, 10, 2, 3, 1, "one block more than two waves"},
        {1, 10, 2, 1, 1, "a single block"},
        {0, 10, 2, 0, 0, "no blocks at all"},
        {276, 46, 6, 1, 276, "RTX 4070: 46 SMs x 6 blocks"},
        {277, 46, 6, 2, 1, "RTX 4070: one block too many"},
        {1000, 46, 6, 4, 172, "RTX 4070: 1000 blocks"},
    };
    for (const Case& c : cases) {
        int w = num_waves(c.blocks, c.sms, c.per_sm);
        int l = blocks_in_last_wave(c.blocks, c.sms, c.per_sm);
        if (w != c.waves || l != c.last) {
            std::printf("      %d blocks, %d SMs, %d blocks/SM [%s]: expected %d waves with %d "
                        "blocks in the last, got %d waves with %d\n",
                        c.blocks, c.sms, c.per_sm, c.what, c.waves, c.last, w, l);
            return false;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// Benchmark-only kernels
// ---------------------------------------------------------------------------
// Every block spins for `cycles` clock ticks: all blocks take the same time.
static __global__ void spin_kernel(long long cycles) {
    long long start = clock64();
    while (clock64() - start < cycles) {
    }
}

// Like staged_kernel, but each thread copies FOUR independent elements
// (4 loads in flight per thread). The dynamic shared memory is only padding.
static __global__ void copy4_kernel(const float* in, float* out, int n) {
    extern __shared__ float pad[];
    int base = blockIdx.x * blockDim.x * 4 + threadIdx.x;
    float v[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        int i = base + k * blockDim.x;
        v[k] = (i < n) ? in[i] : 0.0f;
    }
    if (threadIdx.x == 0) pad[0] = v[0];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        int i = base + k * blockDim.x;
        if (i < n) out[i] = 2.0f * v[k];
    }
}

static void print_api_vs_formula(const cudaDeviceProp& prop) {
    SmLimits sm = limits_from_device(prop);
    std::printf("  [INFO] Part B on %s: %d SMs, per SM %d threads, %d blocks, %d regs, %d B smem\n",
                prop.name, prop.multiProcessorCount, sm.max_threads, sm.max_blocks, sm.regs,
                sm.smem_bytes);
    std::printf("  [INFO]   (the driver also reserves %zu B of shared memory per block)\n",
                prop.reservedSharedMemPerBlock);
    std::printf("  [INFO]   kernel             regs threads dyn smem | formula  API | occupancy(API)\n");
    struct Row { Kernel k; const char* name; int threads; int smem; };
    const Row rows[] = {
        {scale_kernel, "scale_kernel", 32, 0},       {scale_kernel, "scale_kernel", 256, 0},
        {scale_kernel, "scale_kernel", 1024, 0},     {reg_heavy_kernel, "reg_heavy_kernel", 256, 0},
        {staged_kernel, "staged_kernel", 128, 8192}, {staged_kernel, "staged_kernel", 256, 16384},
        {staged_kernel, "staged_kernel", 256, 32768}, {staged_kernel, "staged_kernel", 256, 33792},
    };
    for (const Row& r : rows) {
        cudaFuncAttributes attr;
        CUDA_CHECK(cudaFuncGetAttributes(&attr, r.k));
        int formula = max_blocks_per_sm(sm, r.threads, attr.numRegs,
                                        (int)attr.sharedSizeBytes + r.smem);
        int api = api_blocks_per_sm(r.k, r.threads, r.smem);
        std::printf("  [INFO]   %-17s %5d %7d %8d | %7d %4d | %5.1f%%%s\n", r.name, attr.numRegs,
                    r.threads, r.smem, formula, api, 100.0 * api * r.threads / sm.max_threads,
                    formula != api ? "   <- differs" : "");
    }
    for (const KernelInfo& ki : kKernels) {
        size_t smem = ki.k == staged_kernel ? 33792 : 0;
        int grid = 0, block = api_best_block_size(ki.k, smem, &grid);
        std::printf("  [INFO]   cudaOccupancyMaxPotentialBlockSize(%s, %zu B): block %d, min grid %d\n",
                    ki.name, smem, block, grid);
    }
}

static void print_tail_effect(const cudaDeviceProp& prop) {
    int per_sm = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, spin_kernel, 256, 0));
    const int sms = prop.multiProcessorCount, wave = sms * per_sm;
    std::printf("  [INFO] Part C tail effect: every block spins for the same time; "
                "%d SMs x %d blocks = %d per wave\n", sms, per_sm, wave);
    float ms1 = 0.0f;
    for (int g : {wave, wave + 1, 2 * wave, 2 * wave + 1}) {
        float ms = best_ms([&] { spin_kernel<<<g, 256>>>(100000); }, 3, 5);
        if (g == wave) ms1 = ms;
        std::printf("  [INFO]   %4d blocks: %d wave(s), %3d in the last: %.3f ms (%.2fx one wave)\n", g,
                    num_waves(g, sms, per_sm), blocks_in_last_wave(g, sms, per_sm), ms, ms / ms1);
    }
}

static void print_bandwidth_vs_occupancy(const cudaDeviceProp& prop) {
    const int n = 1 << 26, threads = 256;  // 256 MB in + 256 MB out
    CUDA_CHECK(cudaFuncSetAttribute(staged_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024));
    CUDA_CHECK(cudaFuncSetAttribute(copy4_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024));
    DeviceBuffer<float> din(n), dout(n);
    din.fill_bytes(0);
    std::printf("  [INFO] Demo: memory-bound copy of 2^26 floats, 256 threads/block, occupancy lowered\n"
                "  [INFO]   by asking for unused dynamic shared memory (best of 3 runs, GB/s = 8n / time):\n");
    std::printf("  [INFO]   dyn smem  blocks/SM  occupancy | 1 elem/thread  4 elems/thread\n");
    for (int kb : {1, 16, 20, 32, 48, 96}) {
        size_t smem = (size_t)kb * 1024;
        int per_sm = api_blocks_per_sm(staged_kernel, threads, smem);
        float ms1 = best_ms([&] { staged_kernel<<<(n + threads - 1) / threads, threads, smem>>>(din.ptr, dout.ptr, n); });
        float ms4 = best_ms([&] { copy4_kernel<<<(n + 4 * threads - 1) / (4 * threads), threads, smem>>>(din.ptr, dout.ptr, n); });
        std::printf("  [INFO]   %5d KB  %9d  %8.1f%% | %8.0f GB/s  %9.0f GB/s\n", kb, per_sm,
                    100.0 * per_sm * threads / prop.maxThreadsPerMultiProcessor, 8.0 * n / (ms1 * 1e6),
                    8.0 * n / (ms4 * 1e6));
    }
    std::printf("  [INFO]   (Bandwidth usually stays near the top well below 100%% occupancy, and the\n"
                "  [INFO]    4-elements version keeps it to lower occupancy: more loads in flight per thread.\n"
                "  [INFO]    Other programs on the GPU make these numbers noisy.)\n");
}

int main() {
    Suite s("ex04 occupancy");
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));

    s.record(check_part_a(),
             "A: max_blocks_per_sm + theoretical_occupancy  (min of the 4 limits, lecture H100 example)");
    s.record(check_part_b(prop),
             "B: limits_from_device + api_blocks_per_sm + api_best_block_size  (occupancy API)");
    s.record(check_part_c(), "C: num_waves + blocks_in_last_wave  (lecture: 21 blocks on 10 SMs x 2)");

    if (benchmarks_enabled() && s.failed == 0) {
        print_api_vs_formula(prop);
        print_tail_effect(prop);
        print_bandwidth_vs_occupancy(prop);
    }
    return s.finish();
}
