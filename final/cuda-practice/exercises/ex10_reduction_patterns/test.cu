// ex10 checker — do not edit. Compares against a CPU reference.
#include "harness.cuh"

#ifndef STUDENT_SRC
#define STUDENT_SRC "exercise.cu"
#endif
#include STUDENT_SRC

using namespace harness;

// Inputs are small integers stored as floats (0, 1, 2 or 3). Every partial sum
// is then an exact integer below 2^24, so float addition in ANY order gives
// exactly the CPU result: one missing or doubled element is always caught.
static std::vector<float> int_valued_input(int n, unsigned seed) {
    auto ints = random_ints(n, seed, 0, 3);
    return std::vector<float>(ints.begin(), ints.end());
}

static const int kSizes[] = {1, 255, 256, 257, 511, 512, 513, 100000, 1 << 22, 4000037};

typedef void (*PartialKernel)(const float*, float*, int);

// Per-block partial sums: block b reduces input[b*per_block .. (b+1)*per_block - 1].
static bool check_partial(PartialKernel k, int per_block, const char* name) {
    const int extra = 64;  // guard zone after the valid results
    unsigned seed = 100;
    for (int n : kSizes) {
        auto in = int_valued_input(n, seed++);
        const int blocks = (n + per_block - 1) / per_block;
        std::vector<float> ref(blocks, 0.0f);
        for (int b = 0; b < blocks; ++b) {
            double acc = 0.0;
            for (int i = b * per_block; i < n && i < (b + 1) * per_block; ++i) acc += in[i];
            ref[b] = (float)acc;
        }
        DeviceBuffer<float> din(in), dres(blocks + extra);
        dres.fill_bytes(0xFF);
        k<<<blocks, BLOCK_SIZE>>>(din.ptr, dres.ptr, n);
        CUDA_CHECK_KERNEL();
        auto res = dres.download();
        bool ok = compare_float(ref.data(), res.data(), blocks, 0.0f, 3) &&
                  tail_untouched(res, blocks, "results");
        if (!ok) {
            std::printf("      (failing case: %s, n = %d, %d blocks of %d threads, %d inputs per block)\n",
                        name, n, blocks, BLOCK_SIZE, per_block);
            return false;
        }
    }
    return true;
}

static bool check_cascade() {
    int num_sms = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, 0));
    unsigned seed = 300;
    for (int n : kSizes) {
        auto in = int_valued_input(n, seed++);
        double acc = 0.0;
        for (float v : in) acc += v;
        const float ref = (float)acc;
        DeviceBuffer<float> din(in), dtotal(1);

        // 1) the kernel alone, with several FIXED grid sizes (grid-stride loop)
        for (int grid : {1, 3, num_sms, 4 * num_sms}) {
            dtotal.fill_bytes(0);
            reduce_cascade<<<grid, BLOCK_SIZE>>>(din.ptr, dtotal.ptr, n);
            CUDA_CHECK_KERNEL();
            float got = dtotal.download()[0];
            if (got != ref) {
                std::printf("      reduce_cascade<<<%d, %d>>>, n = %d: expected %.9g, got %.9g\n", grid,
                            BLOCK_SIZE, n, ref, got);
                return false;
            }
        }
        // 2) the host wrapper (it zeroes *d_total itself); start from garbage
        dtotal.fill_bytes(0x7F);
        launch_reduce_cascade(din.ptr, dtotal.ptr, n);
        CUDA_CHECK_KERNEL();
        float got = dtotal.download()[0];
        if (got != ref) {
            std::printf("      launch_reduce_cascade, n = %d: expected %.9g, got %.9g\n", n, ref, got);
            return false;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// Baselines for the timing table only: the midterm ex09 kernels #1 and #4.
// ---------------------------------------------------------------------------
static __global__ void baseline_reduce1(const float* input, float* results, int n) {
    __shared__ float partialSum[BLOCK_SIZE];
    unsigned int t = threadIdx.x, i = blockIdx.x * blockDim.x + t;
    partialSum[t] = (i < n) ? input[i] : 0.0f;
    for (unsigned int stride = 1; stride < blockDim.x; stride *= 2) {
        __syncthreads();
        if (t % (2 * stride) == 0) partialSum[t] += partialSum[t + stride];
    }
    if (t == 0) results[blockIdx.x] = partialSum[0];
}

static __global__ void baseline_reduce4(const float* input, float* results, int n) {
    __shared__ float partialSum[BLOCK_SIZE];
    unsigned int t = threadIdx.x, i = blockIdx.x * blockDim.x + t;
    partialSum[t] = (i < n) ? input[i] : 0.0f;
    for (unsigned int stride = BLOCK_SIZE / 2; stride >= 1; stride /= 2) {
        __syncthreads();
        if (t < stride) partialSum[t] += partialSum[t + stride];
    }
    if (t == 0) results[blockIdx.x] = partialSum[0];
}

// Other programs may share the GPU: take the best of a few timing runs.
template <typename F>
static float best_ms(F fn, int tries = 3, int reps = 10) {
    float best = 1e30f;
    for (int k = 0; k < tries; ++k) best = std::fmin(best, time_ms(fn, reps));
    return best;
}

int main() {
    Suite s("ex10 reduction patterns");

    s.record(check_partial(reduce_interleaved2, 2 * BLOCK_SIZE, "reduce_interleaved2"),
             "A: reduce_interleaved2  (#2: 2 inputs per thread, t % stride, partialSum[2*t])");
    s.record(check_partial(reduce_nondivergent, BLOCK_SIZE, "reduce_nondivergent"),
             "B: reduce_nondivergent  (#3: index = 2*stride*t, stride < blockDim.x)");
    s.record(check_partial(reduce_unrolled, BLOCK_SIZE, "reduce_unrolled"),
             "C: reduce_unrolled  (#4 + last warp with __shfl_down_sync)");
    s.record(check_cascade(),
             "D: reduce_cascade + launch_reduce_cascade  (grid-stride sum, tree, 1 atomicAdd per block)");

    if (benchmarks_enabled() && s.failed == 0) {
        const int n = 1 << 26;  // 256 MB of floats
        DeviceBuffer<float> din(n), dres(n / BLOCK_SIZE);
        din.fill_bytes(0);
        const int b1 = n / BLOCK_SIZE, b2 = n / (2 * BLOCK_SIZE);
        struct Row { const char* name; float ms; };
        Row rows[] = {
            {"#1 interleaved (midterm)", best_ms([&] { baseline_reduce1<<<b1, BLOCK_SIZE>>>(din.ptr, dres.ptr, n); })},
            {"A  #2 interleaved 2", best_ms([&] { reduce_interleaved2<<<b2, BLOCK_SIZE>>>(din.ptr, dres.ptr, n); })},
            {"B  #3 non-divergent", best_ms([&] { reduce_nondivergent<<<b1, BLOCK_SIZE>>>(din.ptr, dres.ptr, n); })},
            {"#4 sequential (midterm)", best_ms([&] { baseline_reduce4<<<b1, BLOCK_SIZE>>>(din.ptr, dres.ptr, n); })},
            {"C  #4 + shuffle last warp", best_ms([&] { reduce_unrolled<<<b1, BLOCK_SIZE>>>(din.ptr, dres.ptr, n); })},
            {"D  cascade (total sum)", best_ms([&] { launch_reduce_cascade(din.ptr, dres.ptr, n); })},
            {"D  kernel, n/256 blocks", best_ms([&] {
                 CUDA_CHECK(cudaMemset(dres.ptr, 0, sizeof(float)));
                 reduce_cascade<<<b1, BLOCK_SIZE>>>(din.ptr, dres.ptr, n);
             })},
        };
        std::printf("  [INFO] n = 2^26 floats (256 MB), %d threads/block, best of 3 runs:\n", BLOCK_SIZE);
        for (const Row& r : rows)
            std::printf("  [INFO]   %-26s %7.3f ms  %5.0f GB/s\n", r.name, r.ms, 4.0 * n / (r.ms * 1e6));
        std::printf("  [INFO]   (#1..C write one partial sum per block and would need a 2nd pass;\n"
                    "  [INFO]    D produces the final total. The last row is the same D kernel without\n"
                    "  [INFO]    coarsening: 1 element per thread, n/256 blocks, n/256 atomics.\n"
                    "  [INFO]    RTX 4070 DRAM peak is about 504 GB/s.)\n");
    }
    return s.finish();
}
