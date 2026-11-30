// ex14 checker — do not edit. Compares against a CPU reference (double accumulation).
#include "harness.cuh"

#include <algorithm>

#ifndef STUDENT_SRC
#define STUDENT_SRC "exercise.cu"
#endif
#include STUDENT_SRC

using namespace harness;

static const int BLOCK = 256;  // threads per block for the row-based kernels
static const int GUARD = 64;   // extra y elements after num_rows (out-of-bounds detector)

// ---------------------------------------------------------------------------
// Host helpers: CSR matrix, random generators, CPU reference
// ---------------------------------------------------------------------------
struct Csr {
    const char* name = "";
    int num_rows = 0, num_cols = 0;
    std::vector<float> data;
    std::vector<int> col_index;
    std::vector<int> row_ptr;  // num_rows + 1 entries
    int nnz() const { return row_ptr.back(); }
    int len(int row) const { return row_ptr[row + 1] - row_ptr[row]; }
};

// The lecture's running example:  A = [[3,0,1,0],[0,0,0,0],[0,2,4,1],[1,0,0,1]]
static Csr lecture_example() {
    Csr A;
    A.name = "lecture 4x4 example";
    A.num_rows = 4;
    A.num_cols = 4;
    A.data = {3, 1, 2, 4, 1, 1, 1};
    A.col_index = {0, 2, 1, 2, 3, 0, 3};
    A.row_ptr = {0, 2, 2, 5, 7};
    return A;
}

enum class Rows { Uniform, OneLongRow, EmptyRows, AllEmpty, Triangular, Skewed };

// k distinct columns in [0, num_cols), sorted.
static std::vector<int> pick_columns(std::mt19937& gen, int k, int num_cols) {
    std::vector<int> cols;
    if (2 * k >= num_cols) {
        cols.resize(num_cols);
        for (int c = 0; c < num_cols; ++c) cols[c] = c;
        std::shuffle(cols.begin(), cols.end(), gen);
        cols.resize(k);
    } else {
        std::uniform_int_distribution<int> dist(0, num_cols - 1);
        while ((int)cols.size() < k) {
            while ((int)cols.size() < k) cols.push_back(dist(gen));
            std::sort(cols.begin(), cols.end());
            cols.erase(std::unique(cols.begin(), cols.end()), cols.end());
        }
    }
    std::sort(cols.begin(), cols.end());
    return cols;
}

// Random CSR matrix with values in [-1, 1]. Row lengths:
//   Uniform    : lo..hi nonzeros in every row
//   OneLongRow : like Uniform, but row num_rows/2 has long_len nonzeros
//                (lecture: 1000x1000, ~10 per row, one row with 200)
//   EmptyRows  : ~70% of the rows are empty (always row 0 and the last row)
//   AllEmpty   : no nonzeros at all
//   Triangular : lower triangular, row r has r+1 nonzeros (columns 0..r)
//   Skewed     : 90% of the rows have 1..8, 10% have 32..256, in random order
static Csr make_csr(const char* name, int num_rows, int num_cols, Rows kind,
                    unsigned seed, int lo = 8, int hi = 12, int long_len = 200) {
    std::mt19937 gen(seed);
    std::uniform_int_distribution<int> len_dist(lo, hi);
    std::uniform_int_distribution<int> short_dist(1, hi);
    std::uniform_int_distribution<int> skew_short(1, 8), skew_long(32, 256);
    std::uniform_real_distribution<float> val(-1.0f, 1.0f);
    std::bernoulli_distribution empty(0.7), is_long(0.1);
    Csr A;
    A.name = name;
    A.num_rows = num_rows;
    A.num_cols = num_cols;
    A.row_ptr.assign(num_rows + 1, 0);
    for (int r = 0; r < num_rows; ++r) {
        int len = 0;
        switch (kind) {
            case Rows::Uniform: len = len_dist(gen); break;
            case Rows::OneLongRow: len = (r == num_rows / 2) ? long_len : len_dist(gen); break;
            case Rows::EmptyRows:
                len = (r == 0 || r == num_rows - 1 || empty(gen)) ? 0 : short_dist(gen);
                break;
            case Rows::AllEmpty: len = 0; break;
            case Rows::Triangular: len = r + 1; break;
            case Rows::Skewed: len = is_long(gen) ? skew_long(gen) : skew_short(gen); break;
        }
        len = std::min(len, num_cols);
        std::vector<int> cols;
        if (kind == Rows::Triangular) {
            for (int c = 0; c < len; ++c) cols.push_back(c);
        } else {
            cols = pick_columns(gen, len, num_cols);
        }
        for (int c : cols) {
            A.col_index.push_back(c);
            A.data.push_back(val(gen));
        }
        A.row_ptr[r + 1] = (int)A.col_index.size();
    }
    return A;
}

// y = A x in double. mag[r] = sum |a_rj * x_j| sets the rounding tolerance of row r.
static void spmv_ref(const Csr& A, const std::vector<float>& x, std::vector<float>& y,
                     std::vector<float>& mag) {
    y.assign(A.num_rows, 0.0f);
    mag.assign(A.num_rows, 0.0f);
    for (int r = 0; r < A.num_rows; ++r) {
        double acc = 0.0, m = 0.0;
        for (int e = A.row_ptr[r]; e < A.row_ptr[r + 1]; ++e) {
            double t = (double)A.data[e] * x[A.col_index[e]];
            acc += t;
            m += std::fabs(t);
        }
        y[r] = (float)acc;
        mag[r] = (float)m;
    }
}

// A float dot product (or atomic sum, in any order) differs from the double
// reference only by rounding: allow 1e-5 * max(1, sum |a_rj * x_j|) per row.
static bool compare_y(const std::vector<float>& ref, const std::vector<float>& mag,
                      const std::vector<float>& got, int n) {
    int bad = 0;
    for (int i = 0; i < n; ++i) {
        float lim = 1e-5f * std::max(1.0f, mag[i]);
        if (!(std::fabs(ref[i] - got[i]) <= lim)) {
            if (bad < 3)
                std::printf("      mismatch at y[%d]: expected %.6f, got %.6f\n", i, ref[i], got[i]);
            ++bad;
        }
    }
    if (bad > 0) std::printf("      %d / %d elements of y wrong\n", bad, n);
    return bad == 0;
}

// cudaMalloc of 0 bytes is not useful: give empty arrays one dummy element.
template <typename T>
static std::vector<T> nonempty(std::vector<T> v) {
    if (v.empty()) v.push_back(T{});
    return v;
}

template <typename T>
static void print_vec(const char* label, const std::vector<T>& v) {
    std::printf("      %s = {", label);
    for (size_t i = 0; i < v.size() && i < 16; ++i)
        std::printf("%s%g", i ? ", " : " ", (double)v[i]);
    std::printf("%s }\n", v.size() > 16 ? ", ..." : "");
}

// Compares two arrays; prints the size or the first 3 differences.
template <typename T>
static bool same_vec(const char* label, const std::vector<T>& ref, const std::vector<T>& got) {
    if (ref.size() != got.size()) {
        std::printf("      %s has %zu elements, expected %zu\n", label, got.size(), ref.size());
        return false;
    }
    int bad = 0;
    for (size_t i = 0; i < ref.size(); ++i)
        if (ref[i] != got[i] && bad++ < 3)
            std::printf("      %s[%zu]: expected %g, got %g\n", label, i, (double)ref[i],
                        (double)got[i]);
    if (bad > 3) std::printf("      ... %d elements of %s wrong\n", bad, label);
    return bad == 0;
}

// ---------------------------------------------------------------------------
// Reference conversions (the kernels are tested with these, independently of
// your host conversions)
// ---------------------------------------------------------------------------
static std::vector<int> coo_ref(const Csr& A) {
    std::vector<int> row_index(A.nnz());
    for (int r = 0; r < A.num_rows; ++r)
        for (int e = A.row_ptr[r]; e < A.row_ptr[r + 1]; ++e) row_index[e] = r;
    return row_index;
}

struct Jds {
    std::vector<int> row_index, row_ptr;  // jds_row_index, jds_row_ptr
    std::vector<float> data;
    std::vector<int> col_index;
};

static Jds jds_ref(const Csr& A) {
    Jds J;
    J.row_index.resize(A.num_rows);
    for (int r = 0; r < A.num_rows; ++r) J.row_index[r] = r;
    std::stable_sort(J.row_index.begin(), J.row_index.end(),
                     [&](int a, int b) { return A.len(a) > A.len(b); });
    J.row_ptr.assign(A.num_rows + 1, 0);
    for (int r = 0; r < A.num_rows; ++r) J.row_ptr[r + 1] = J.row_ptr[r] + A.len(J.row_index[r]);
    J.data.resize(A.nnz());
    J.col_index.resize(A.nnz());
    for (int r = 0; r < A.num_rows; ++r) {
        int src = A.row_ptr[J.row_index[r]], dst = J.row_ptr[r];
        for (int i = 0; i < A.len(J.row_index[r]); ++i) {
            J.data[dst + i] = A.data[src + i];
            J.col_index[dst + i] = A.col_index[src + i];
        }
    }
    return J;
}

struct JdsT {
    int num_jdiag = 0;
    std::vector<int> col_ptr;  // jds_t_col_ptr
    std::vector<float> data;
    std::vector<int> col_index;
};

static JdsT jds_t_ref(const Jds& J, int num_rows) {
    JdsT T;
    T.num_jdiag = num_rows > 0 ? J.row_ptr[1] - J.row_ptr[0] : 0;
    std::vector<int> longer(T.num_jdiag + 1, 0);  // longer[i] = rows with length > i
    for (int r = 0; r < num_rows; ++r) {
        int len = J.row_ptr[r + 1] - J.row_ptr[r];
        if (len > 0) longer[len - 1]++;
    }
    for (int i = T.num_jdiag - 2; i >= 0; --i) longer[i] += longer[i + 1];
    T.col_ptr.assign(T.num_jdiag + 1, 0);
    for (int i = 0; i < T.num_jdiag; ++i) T.col_ptr[i + 1] = T.col_ptr[i] + longer[i];
    int nnz = num_rows > 0 ? J.row_ptr[num_rows] : 0;
    T.data.resize(nnz);
    T.col_index.resize(nnz);
    for (int r = 0; r < num_rows; ++r)
        for (int i = 0; i < J.row_ptr[r + 1] - J.row_ptr[r]; ++i) {
            T.data[T.col_ptr[i] + r] = J.data[J.row_ptr[r] + i];
            T.col_index[T.col_ptr[i] + r] = J.col_index[J.row_ptr[r] + i];
        }
    return T;
}

// ---------------------------------------------------------------------------
// Test cases and the SpMV driver
// ---------------------------------------------------------------------------
struct Case {
    Csr A;
    std::vector<float> x;
};

static std::vector<Case> spmv_cases() {
    std::vector<Case> cs;
    cs.push_back({lecture_example(), {1, 2, 3, 4}});  // y = {6, 0, 20, 5}
    auto add = [&](Csr A, unsigned seed) {
        auto x = random_floats(A.num_cols, seed);
        cs.push_back({std::move(A), std::move(x)});
    };
    add(make_csr("1 row", 1, 50, Rows::Uniform, 11), 12);
    add(make_csr("257 rows, 8..12 per row", 257, 300, Rows::Uniform, 13), 14);
    add(make_csr("lecture 1000x1000: ~10 per row, one row with 200", 1000, 1000,
                 Rows::OneLongRow, 15), 16);
    add(make_csr("2000 rows, ~70% empty", 2000, 2000, Rows::EmptyRows, 17), 18);
    add(make_csr("100 rows, all empty (nnz = 0)", 100, 100, Rows::AllEmpty, 19), 20);
    add(make_csr("lower triangular 600x600", 600, 600, Rows::Triangular, 21), 22);
    add(make_csr("20000 rows, skewed (90%: 1..8, 10%: 32..256)", 20000, 20000, Rows::Skewed, 23), 24);
    add(make_csr("100003 rows, 0..20 per row", 100003, 100003, Rows::Uniform, 25, 0, 20), 26);
    return cs;
}

// run(A, d_x, d_y) uploads A in its format and launches the kernel.
template <typename F>
static bool check_spmv(const std::vector<Case>& cases, F run) {
    for (const Case& c : cases) {
        const Csr& A = c.A;
        std::vector<float> ref, mag;
        spmv_ref(A, c.x, ref, mag);
        DeviceBuffer<float> dx(c.x), dy(A.num_rows + GUARD);
        dy.fill_bytes(0xFF);  // 0xFFFFFFFF is NaN: a row that is never written shows up as nan
        run(A, dx.ptr, dy.ptr);
        auto y = dy.download();
        bool ok = compare_y(ref, mag, y, A.num_rows) && tail_untouched(y, A.num_rows, "y");
        if (!ok) {
            std::printf("      (failing case: %s, num_rows = %d, nnz = %d)\n", A.name,
                        A.num_rows, A.nnz());
            return false;
        }
    }
    return true;
}

static void run_coo(const Csr& A, const float* dx, float* dy) {
    DeviceBuffer<float> d_data(nonempty(A.data));
    DeviceBuffer<int> d_col(nonempty(A.col_index)), d_row(nonempty(coo_ref(A)));
    launch_spmv_coo(A.num_rows, A.nnz(), d_data.ptr, d_col.ptr, d_row.ptr, dx, dy);
    CUDA_CHECK_KERNEL();
}

static void run_jds(const Csr& A, const float* dx, float* dy) {
    Jds J = jds_ref(A);
    DeviceBuffer<float> d_data(nonempty(J.data));
    DeviceBuffer<int> d_col(nonempty(J.col_index)), d_ptr(J.row_ptr), d_perm(J.row_index);
    int blocks = (A.num_rows + BLOCK - 1) / BLOCK;
    SpMV_JDS<<<blocks, BLOCK>>>(A.num_rows, d_data.ptr, d_col.ptr, d_ptr.ptr, d_perm.ptr, dx, dy);
    CUDA_CHECK_KERNEL();
}

static void run_jds_t(const Csr& A, const float* dx, float* dy) {
    Jds J = jds_ref(A);
    JdsT T = jds_t_ref(J, A.num_rows);
    DeviceBuffer<float> d_data(nonempty(T.data));
    DeviceBuffer<int> d_col(nonempty(T.col_index)), d_ptr(T.col_ptr), d_perm(J.row_index);
    int blocks = (A.num_rows + BLOCK - 1) / BLOCK;
    SpMV_JDS_T<<<blocks, BLOCK>>>(A.num_rows, d_data.ptr, d_col.ptr, d_ptr.ptr, d_perm.ptr,
                                  T.num_jdiag, dx, dy);
    CUDA_CHECK_KERNEL();
}

// ---------------------------------------------------------------------------
// Host conversions: lecture example (exact arrays) + random matrices
// ---------------------------------------------------------------------------
static std::vector<Csr> conversion_mats() {
    std::vector<Csr> m;
    m.push_back(make_csr("1 row", 1, 50, Rows::Uniform, 31));
    m.push_back(make_csr("300 rows, ~70% empty", 300, 300, Rows::EmptyRows, 32));
    m.push_back(make_csr("50 rows, all empty", 50, 50, Rows::AllEmpty, 33));
    m.push_back(make_csr("lower triangular 100x100", 100, 100, Rows::Triangular, 34));
    m.push_back(make_csr("3000 rows, skewed", 3000, 3000, Rows::Skewed, 35));
    m.push_back(make_csr("2000 rows, 0..5 per row (many ties)", 2000, 2000, Rows::Uniform, 36, 0, 5));
    return m;
}

static bool check_csr_to_coo() {
    Csr L = lecture_example();
    std::vector<int> ri;
    csr_to_coo(L.num_rows, L.row_ptr, ri);
    if (!same_vec("row_index", coo_ref(L), ri)) {
        print_vec("expected row_index", coo_ref(L));
        print_vec("got      row_index", ri);
        std::printf("      (failing case: %s)\n", L.name);
        return false;
    }
    for (const Csr& A : conversion_mats()) {
        std::vector<int> got;
        csr_to_coo(A.num_rows, A.row_ptr, got);
        if (!same_vec("row_index", coo_ref(A), got)) {
            std::printf("      (failing case: %s, num_rows = %d, nnz = %d)\n", A.name, A.num_rows, A.nnz());
            return false;
        }
    }
    return true;
}

static bool check_csr_to_jds() {
    const std::vector<Csr> mats = conversion_mats();
    for (int t = -1; t < (int)mats.size(); ++t) {
        const Csr A = t < 0 ? lecture_example() : mats[t];
        Jds ref = jds_ref(A), got;
        csr_to_jds(A.num_rows, A.row_ptr, A.col_index, A.data, got.row_index, got.row_ptr,
                   got.data, got.col_index);
        bool ok = same_vec("jds_row_index", ref.row_index, got.row_index) &&
                  same_vec("jds_row_ptr", ref.row_ptr, got.row_ptr) &&
                  same_vec("data", ref.data, got.data) &&
                  same_vec("col_index", ref.col_index, got.col_index);
        if (!ok) {
            if (t < 0) {
                print_vec("expected jds_row_index", ref.row_index);
                print_vec("got      jds_row_index", got.row_index);
                print_vec("expected jds_row_ptr  ", ref.row_ptr);
                print_vec("got      jds_row_ptr  ", got.row_ptr);
                print_vec("expected data         ", ref.data);
                print_vec("got      data         ", got.data);
                print_vec("expected col_index    ", ref.col_index);
                print_vec("got      col_index    ", got.col_index);
            }
            std::printf("      (failing case: %s, num_rows = %d, nnz = %d)\n", A.name, A.num_rows, A.nnz());
            return false;
        }
    }
    return true;
}

static bool check_jds_transpose() {
    const std::vector<Csr> mats = conversion_mats();
    for (int t = -1; t < (int)mats.size(); ++t) {
        const Csr A = t < 0 ? lecture_example() : mats[t];
        Jds J = jds_ref(A);  // input: the reference JDS arrays (Part B1 not needed)
        JdsT ref = jds_t_ref(J, A.num_rows), got;
        got.num_jdiag = jds_transpose(A.num_rows, J.row_ptr, J.data, J.col_index, got.col_ptr,
                                      got.data, got.col_index);
        bool ok = true;
        if (got.num_jdiag != ref.num_jdiag) {
            std::printf("      returned num_jdiag = %d, expected %d (length of the longest row)\n",
                        got.num_jdiag, ref.num_jdiag);
            ok = false;
        }
        ok = ok && same_vec("jds_t_col_ptr", ref.col_ptr, got.col_ptr) &&
             same_vec("data", ref.data, got.data) &&
             same_vec("col_index", ref.col_index, got.col_index);
        if (!ok) {
            if (t < 0) {
                print_vec("expected jds_t_col_ptr", ref.col_ptr);
                print_vec("got      jds_t_col_ptr", got.col_ptr);
                print_vec("expected data         ", ref.data);
                print_vec("got      data         ", got.data);
                print_vec("expected col_index    ", ref.col_index);
                print_vec("got      col_index    ", got.col_index);
            }
            std::printf("      (failing case: %s, num_rows = %d, nnz = %d)\n", A.name, A.num_rows, A.nnz());
            return false;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// [INFO] CSR vs COO vs JDS vs JDS-T timing
// ---------------------------------------------------------------------------
// A copy of the lecture's CSR kernel, as the baseline.
__global__ void bench_SpMV_CSR(int num_rows, const float* data, const int* col_index,
                               const int* row_ptr, const float* x, float* y) {
    int row = blockDim.x * blockIdx.x + threadIdx.x;
    if (row < num_rows) {
        float dot = 0;
        for (int elem = row_ptr[row]; elem < row_ptr[row + 1]; elem++)
            dot += data[elem] * x[col_index[elem]];
        y[row] = dot;
    }
}

static void benchmark() {
    struct Bench {
        const char* label;
        Csr A;
    } benches[] = {
        {"(a) lower triangular 4096 x 4096        ",
         make_csr("bench a", 4096, 4096, Rows::Triangular, 201)},
        {"(b) skewed 2^19 rows (90%: 1..8, 10%: 32..256)",
         make_csr("bench b", 1 << 19, 1 << 19, Rows::Skewed, 202)},
    };
    for (auto& b : benches) {
        const Csr& A = b.A;
        int n = A.num_rows, nnz = A.nnz();
        Jds J = jds_ref(A);
        JdsT T = jds_t_ref(J, n);
        auto x = random_floats(A.num_cols, 203);
        DeviceBuffer<float> dx(x), dy(n);
        DeviceBuffer<float> c_data(A.data), j_data(J.data), t_data(T.data);
        DeviceBuffer<int> c_col(A.col_index), c_ptr(A.row_ptr), c_row(coo_ref(A));
        DeviceBuffer<int> j_col(J.col_index), j_ptr(J.row_ptr), j_perm(J.row_index);
        DeviceBuffer<int> t_col(T.col_index), t_ptr(T.col_ptr);
        int blocks = (n + BLOCK - 1) / BLOCK;
        float ms_csr = time_ms([&] {
            bench_SpMV_CSR<<<blocks, BLOCK>>>(n, c_data.ptr, c_col.ptr, c_ptr.ptr, dx.ptr, dy.ptr);
        }, 20);
        float ms_coo = time_ms([&] {
            launch_spmv_coo(n, nnz, c_data.ptr, c_col.ptr, c_row.ptr, dx.ptr, dy.ptr);
        }, 20);
        float ms_jds = time_ms([&] {
            SpMV_JDS<<<blocks, BLOCK>>>(n, j_data.ptr, j_col.ptr, j_ptr.ptr, j_perm.ptr, dx.ptr, dy.ptr);
        }, 20);
        float ms_jdt = time_ms([&] {
            SpMV_JDS_T<<<blocks, BLOCK>>>(n, t_data.ptr, t_col.ptr, t_ptr.ptr, j_perm.ptr,
                                          T.num_jdiag, dx.ptr, dy.ptr);
        }, 20);
        std::printf("  [INFO] %s: nnz %d\n", b.label, nnz);
        std::printf("  [INFO]     CSR %.3f ms   COO %.3f ms   JDS %.3f ms   JDS-T %.3f ms\n", ms_csr,
                    ms_coo, ms_jds, ms_jdt);
    }
    std::printf(
        "  [INFO] (times exclude the host conversions; COO includes zeroing y)\n"
        "  [INFO] (a) Only 4096 rows = 4096 threads for the row kernels: too few to fill the GPU.\n"
        "  [INFO]     The rows are already ordered by length, so JDS ~ CSR. COO has a thread per\n"
        "  [INFO]     nonzero, but a warp's 32 atomicAdds go to the SAME y[row]: contention.\n"
        "  [INFO] (b) Rows of very different lengths in random order. Sorting (JDS) groups long\n"
        "  [INFO]     rows together, but each thread still walks its own row (uncoalesced), so JDS\n"
        "  [INFO]     alone need not win. JDS-T makes iteration i read consecutive addresses.\n");
}

int main() {
    Suite s("ex14 SpMV COO + JDS");

    auto cases = spmv_cases();
    s.record(check_csr_to_coo(),
             "A1: csr_to_coo  (row_index: one row number per nonzero)");
    s.record(check_spmv(cases, run_coo),
             "A2: SpMV_COO + launch_spmv_coo  (one thread per nonzero, y = 0 first, atomicAdd)");
    s.record(check_csr_to_jds(),
             "B1: csr_to_jds  (stable sort by length, longest first: jds_row_index {2,0,3,1})");
    s.record(check_spmv(cases, run_jds),
             "B2: SpMV_JDS  (y[jds_row_index[row]] = dot)");
    s.record(check_jds_transpose(),
             "C1: jds_transpose  (column i of the sorted rows: jds_t_col_ptr {0,3,6,7})");
    s.record(check_spmv(cases, run_jds_t),
             "C2: SpMV_JDS_T  (data[jds_t_col_ptr[i] + row], coalesced)");

    if (benchmarks_enabled() && s.failed == 0) benchmark();
    return s.finish();
}
