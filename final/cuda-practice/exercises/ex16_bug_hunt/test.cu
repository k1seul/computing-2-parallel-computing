// ex16 checker — do not edit. One check per bug, each against a CPU reference.
#include "harness.cuh"

#ifndef STUDENT_SRC
#define STUDENT_SRC "exercise.cu"
#endif
#include STUDENT_SRC

#include <algorithm>

using namespace harness;

// Under compute-sanitizer (HARNESS_NO_BENCH set) everything is 10-100x
// slower, so we use smaller inputs and fewer repetitions there.
static bool sanitizer_run() { return !benchmarks_enabled(); }
static int reps(int normal) { return sanitizer_run() ? 1 : normal; }

// Small integers stored as floats: every partial sum is exact, so the
// GPU result must match the CPU result exactly (no rounding questions).
static std::vector<float> small_int_floats(size_t n, unsigned seed, int hi = 7) {
    auto v = random_ints(n, seed, 0, hi);
    return std::vector<float>(v.begin(), v.end());
}

// ---------------------------------------------------------------------------
// Bugs 1 and 2: section-wise inclusive scan
// ---------------------------------------------------------------------------
typedef void (*ScanKernel)(const float*, float*, int);

static std::vector<float> scan_ref(const std::vector<float>& x) {
    std::vector<float> y(x.size());
    for (size_t s = 0; s < x.size(); s += SECTION_SIZE) {
        float acc = 0.0f;
        for (size_t i = s; i < std::min(x.size(), s + SECTION_SIZE); ++i) {
            acc += x[i];
            y[i] = acc;
        }
    }
    return y;
}

static bool check_scan(ScanKernel k) {
    // The big case comes first: a race needs many busy warps to show up.
    const int big = sanitizer_run() ? SECTION_SIZE * 16 - 77 : SECTION_SIZE * 512 - 77;
    const int sizes[] = {big, 1, 7, SECTION_SIZE, SECTION_SIZE + 1, 3000};
    unsigned seed = 11;
    for (int n : sizes) {
        auto x = small_int_floats(n, seed++);
        auto ref = scan_ref(x);
        const int R = (n == big) ? reps(10) : 1;
        for (int r = 0; r < R; ++r) {
            DeviceBuffer<float> dX(x), dY(n);
            dY.fill_bytes(0xFF);
            k<<<(n + SECTION_SIZE - 1) / SECTION_SIZE, SECTION_SIZE>>>(dX.ptr, dY.ptr, n);
            CUDA_CHECK_KERNEL();
            auto y = dY.download();
            if (!compare_float(ref.data(), y.data(), n, 1e-6f, 3)) {
                std::printf("      (failing case: input_size = %d, repetition %d / %d)\n", n,
                            r + 1, R);
                return false;
            }
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// Bugs 3 and 4: block-wise sum of BLOCK_SIZE elements
// ---------------------------------------------------------------------------
typedef void (*ReduceKernel)(const float*, float*);

// Shared memory is not cleared between kernels. A fresh process often has
// zeros there, so reading one element past a shared array can "luckily" add 0.
// We first fill the SMs' shared memory with a marker value, so that such a
// read gives a visibly wrong sum every time.
__global__ void poison_shared_memory(int nfloats) {
    extern __shared__ float junk[];
    for (int k = threadIdx.x; k < nfloats; k += blockDim.x) junk[k] = 1000.0f;
}

static void poison_all_sms() {
    int dev = 0, sms = 1;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    const int bytes = 48 * 1024;  // the most a block may use without opting in
    poison_shared_memory<<<sms * 4, 256, bytes>>>(bytes / (int)sizeof(float));
    CUDA_CHECK_KERNEL();
}

static bool check_reduce(ReduceKernel k) {
    const int blocks = sanitizer_run() ? 256 : 8192;
    const int n = blocks * BLOCK_SIZE;
    auto x = small_int_floats(n, 21);
    std::vector<float> ref(blocks, 0.0f);
    for (int b = 0; b < blocks; ++b)
        for (int t = 0; t < BLOCK_SIZE; ++t) ref[b] += x[b * BLOCK_SIZE + t];
    const int R = reps(5);
    for (int r = 0; r < R; ++r) {
        DeviceBuffer<float> dIn(x), dRes(blocks);
        dRes.fill_bytes(0xFF);
        poison_all_sms();
        k<<<blocks, BLOCK_SIZE>>>(dIn.ptr, dRes.ptr);
        CUDA_CHECK_KERNEL();
        auto res = dRes.download();
        if (!compare_float(ref.data(), res.data(), blocks, 1e-6f, 3)) {
            std::printf("      (failing case: %d blocks of %d, repetition %d / %d)\n", blocks,
                        BLOCK_SIZE, r + 1, R);
            return false;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// Bugs 5 and 6: SpMV. A sparse matrix in CSR form; COO is derived from it.
// ---------------------------------------------------------------------------
struct Csr {
    int num_rows = 0, num_cols = 0;
    std::vector<int> row_ptr, col_index;
    std::vector<float> data;
};

// The lecture's 4x4 example (row 1 is empty):
//   3 0 1 0
//   0 0 0 0
//   0 2 4 1
//   1 0 0 1
static Csr lecture_matrix() {
    Csr a;
    a.num_rows = a.num_cols = 4;
    a.row_ptr = {0, 2, 2, 5, 7};
    a.col_index = {0, 2, 1, 2, 3, 0, 3};
    a.data = {3, 1, 2, 4, 1, 1, 1};
    return a;
}

// Random matrix: some rows empty, some long; small integer values.
static Csr random_matrix(int rows, int cols, unsigned seed) {
    std::mt19937 gen(seed);
    std::uniform_int_distribution<int> len(0, 40), val(1, 4), col(0, cols - 1), empty(0, 4);
    Csr a;
    a.num_rows = rows;
    a.num_cols = cols;
    a.row_ptr.push_back(0);
    for (int r = 0; r < rows; ++r) {
        int l = (empty(gen) == 0) ? 0 : len(gen);  // ~20% empty rows
        for (int k = 0; k < l; ++k) {
            a.col_index.push_back(col(gen));
            a.data.push_back((float)val(gen));
        }
        a.row_ptr.push_back((int)a.col_index.size());
    }
    return a;
}

static std::vector<float> spmv_ref(const Csr& a, const std::vector<float>& x) {
    std::vector<float> y(a.num_rows, 0.0f);
    for (int r = 0; r < a.num_rows; ++r)
        for (int e = a.row_ptr[r]; e < a.row_ptr[r + 1]; ++e) y[r] += a.data[e] * x[a.col_index[e]];
    return y;
}

static bool check_spmv(bool coo) {
    const int R = reps(3);
    for (int which = 0; which < 3; ++which) {
        Csr a = which == 0 ? lecture_matrix() : random_matrix(which == 1 ? 1000 : 5000, 700, 30 + which);
        std::vector<float> x;
        if (which == 0) x = {1, 2, 3, 4};
        else x = small_int_floats(a.num_cols, 40 + which, 3);
        auto ref = spmv_ref(a, x);
        int nnz = (int)a.data.size();
        std::vector<int> row_index(nnz);
        for (int r = 0; r < a.num_rows; ++r)
            for (int e = a.row_ptr[r]; e < a.row_ptr[r + 1]; ++e) row_index[e] = r;

        for (int rep = 0; rep < R; ++rep) {
            DeviceBuffer<float> dData(a.data), dX(x), dY(a.num_rows);
            DeviceBuffer<int> dCol(a.col_index), dPtr(a.row_ptr), dRow(row_index);
            if (coo) {
                dY.fill_bytes(0);  // COO accumulates: the caller zeroes y
                spmv_coo<<<(nnz + 255) / 256, 256>>>(nnz, dData.ptr, dCol.ptr, dRow.ptr, dX.ptr,
                                                     dY.ptr);
            } else {
                dY.fill_bytes(0xFF);  // NaN: a row that is never written shows up as nan
                spmv_csr<<<(a.num_rows + 255) / 256, 256>>>(a.num_rows, dData.ptr, dCol.ptr,
                                                            dPtr.ptr, dX.ptr, dY.ptr);
            }
            CUDA_CHECK_KERNEL();
            auto y = dY.download();
            if (!compare_float(ref.data(), y.data(), a.num_rows, 1e-6f, 4)) {
                if (which == 0)
                    std::printf("      (failing case: the lecture's 4x4 matrix, x = [1 2 3 4],"
                                " expected y = [6 0 20 5])\n");
                else
                    std::printf("      (failing case: random %d x %d matrix, %d nonzeros, "
                                "repetition %d / %d)\n",
                                a.num_rows, a.num_cols, nnz, rep + 1, R);
                return false;
            }
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// Bug 7: kernel in one stream, copy in another
// ---------------------------------------------------------------------------
static bool check_streams() {
    const int n = 1 << 16;
    auto x = random_floats(n, 50);
    DeviceBuffer<float> dIn(x), dOut(n);
    PinnedBuffer<float> h(n);
    cudaStream_t computeStream, copyStream;
    CUDA_CHECK(cudaStreamCreate(&computeStream));
    CUDA_CHECK(cudaStreamCreate(&copyStream));
    bool ok = true;
    const int R = reps(5);
    for (int r = 0; r < R && ok; ++r) {
        dOut.fill_bytes(0xFF);  // NaN until slow_square has written its result
        std::memset(h.ptr, 0, n * sizeof(float));
        square_and_download(dIn.ptr, dOut.ptr, h.ptr, n, computeStream, copyStream);
        // Inspect h right away: when the function returns, the result must be there.
        std::vector<float> ref(n), got(h.ptr, h.ptr + n);
        for (int i = 0; i < n; ++i) ref[i] = x[i] * x[i];
        if (!compare_float(ref.data(), got.data(), n, 1e-6f, 3)) {
            std::printf("      (repetition %d / %d: h_out was read before slow_square finished?)\n",
                        r + 1, R);
            ok = false;
        }
        CUDA_CHECK(cudaDeviceSynchronize());  // drain both streams before the next try
    }
    CUDA_CHECK(cudaStreamDestroy(computeStream));
    CUDA_CHECK(cudaStreamDestroy(copyStream));
    return ok;
}

int main() {
    Suite s("ex16 bug hunt");

    s.record(check_scan(ks_scan_two_barriers),
             "bug 1: ks_scan_two_barriers  (Scan, slide \"Kogge-Stone Kernel\")");
    s.record(check_scan(ks_scan_one_barrier),
             "bug 2: ks_scan_one_barrier  (Scan, slide \"Kogge-Stone Kernel?\")");
    s.record(check_reduce(reduce_nondivergent),
             "bug 3: reduce_nondivergent  (Reduction #3 loop bound)");
    s.record(check_reduce(reduce_unrolled),
             "bug 4: reduce_unrolled  (Unroll the Last Warp, Option 1)");
    s.record(check_spmv(true), "bug 5: spmv_coo  (COO: accumulating into y)");
    s.record(check_spmv(false), "bug 6: spmv_csr  (CSR: every row gets a y value)");
    s.record(check_streams(), "bug 7: square_and_download  (kernel and copy in different streams)");

    return s.finish();
}
