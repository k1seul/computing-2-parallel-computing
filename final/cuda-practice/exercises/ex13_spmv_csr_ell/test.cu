// ex13 checker — do not edit. Compares against a CPU reference (double accumulation).
#include "harness.cuh"

#include <algorithm>

#ifndef STUDENT_SRC
#define STUDENT_SRC "exercise.cu"
#endif
#include STUDENT_SRC

using namespace harness;

static const int BLOCK = 256;  // threads per block for every SpMV launch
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

enum class Rows { Uniform, OneLongRow, EmptyRows, Triangular };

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
//   Triangular : lower triangular, row r has r+1 nonzeros (columns 0..r)
static Csr make_csr(const char* name, int num_rows, int num_cols, Rows kind,
                    unsigned seed, int lo = 8, int hi = 12, int long_len = 200) {
    std::mt19937 gen(seed);
    std::uniform_int_distribution<int> len_dist(lo, hi);
    std::uniform_int_distribution<int> short_dist(1, hi);
    std::uniform_real_distribution<float> val(-1.0f, 1.0f);
    std::bernoulli_distribution empty(0.7);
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
            case Rows::Triangular: len = r + 1; break;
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

// A float dot product differs from the double reference only by rounding:
// allow 1e-5 * max(1, sum |a_rj * x_j|) per row. Also catches NaN.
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

// ---------------------------------------------------------------------------
// Reference ELL conversion (used to test SpMV_ELL independently of Part B1)
// ---------------------------------------------------------------------------
struct Ell {
    int num_elem = 0;
    std::vector<float> data;
    std::vector<int> col_index;
};

static Ell ell_ref(const Csr& A) {
    Ell E;
    for (int r = 0; r < A.num_rows; ++r) E.num_elem = std::max(E.num_elem, A.len(r));
    size_t slots = (size_t)A.num_rows * E.num_elem;
    E.data.assign(slots, 0.0f);
    E.col_index.assign(slots, 0);
    for (int r = 0; r < A.num_rows; ++r)
        for (int i = 0; i < A.len(r); ++i) {
            E.data[r + (size_t)i * A.num_rows] = A.data[A.row_ptr[r] + i];
            E.col_index[r + (size_t)i * A.num_rows] = A.col_index[A.row_ptr[r] + i];
        }
    return E;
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
    add(make_csr("lower triangular 600x600", 600, 600, Rows::Triangular, 19), 20);
    add(make_csr("100003 rows, 0..20 per row", 100003, 100003, Rows::Uniform, 21, 0, 20), 22);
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

static void run_csr(const Csr& A, const float* dx, float* dy) {
    DeviceBuffer<float> d_data(nonempty(A.data));
    DeviceBuffer<int> d_col(nonempty(A.col_index)), d_ptr(A.row_ptr);
    int blocks = (A.num_rows + BLOCK - 1) / BLOCK;
    SpMV_CSR<<<blocks, BLOCK>>>(A.num_rows, d_data.ptr, d_col.ptr, d_ptr.ptr, dx, dy);
    CUDA_CHECK_KERNEL();
}

static void run_ell(const Csr& A, const float* dx, float* dy) {
    Ell E = ell_ref(A);
    DeviceBuffer<float> d_data(nonempty(E.data));
    DeviceBuffer<int> d_col(nonempty(E.col_index));
    int blocks = (A.num_rows + BLOCK - 1) / BLOCK;
    SpMV_ELL<<<blocks, BLOCK>>>(A.num_rows, d_data.ptr, d_col.ptr, E.num_elem, dx, dy);
    CUDA_CHECK_KERNEL();
}

// ---------------------------------------------------------------------------
// Part B1: csr_to_ell against the reference conversion
// ---------------------------------------------------------------------------
template <typename T>
static void print_vec(const char* label, const std::vector<T>& v) {
    std::printf("      %s = {", label);
    for (size_t i = 0; i < v.size() && i < 16; ++i)
        std::printf("%s%g", i ? ", " : " ", (double)v[i]);
    std::printf("%s }\n", v.size() > 16 ? ", ..." : "");
}

static bool check_one_ell(const Csr& A, bool verbose) {
    Ell E = ell_ref(A);
    std::vector<float> d;
    std::vector<int> c;
    int k = csr_to_ell(A.num_rows, A.row_ptr, A.col_index, A.data, d, c);
    size_t slots = (size_t)A.num_rows * E.num_elem;
    bool ok = true;
    if (k != E.num_elem) {
        std::printf("      returned num_elem = %d, expected %d (the longest row)\n", k, E.num_elem);
        ok = false;
    } else if (d.size() != slots || c.size() != slots) {
        std::printf("      ell_data has %zu and ell_col_index has %zu elements, expected "
                    "num_rows * num_elem = %zu\n", d.size(), c.size(), slots);
        ok = false;
    } else {
        int bad = 0;
        for (int i = 0; i < E.num_elem; ++i)
            for (int r = 0; r < A.num_rows; ++r) {
                size_t p = r + (size_t)i * A.num_rows;
                bool real = i < A.len(r);
                if (d[p] != E.data[p]) {
                    if (bad++ < 3)
                        std::printf("      ell_data[%zu] (row %d, slot %d%s): expected %g, got %g\n",
                                    p, r, i, real ? "" : ", padding", E.data[p], d[p]);
                } else if (real && c[p] != E.col_index[p]) {
                    if (bad++ < 3)
                        std::printf("      ell_col_index[%zu] (row %d, slot %d): expected %d, got %d\n",
                                    p, r, i, E.col_index[p], c[p]);
                } else if (!real && (c[p] < 0 || c[p] >= A.num_cols)) {
                    if (bad++ < 3)
                        std::printf("      ell_col_index[%zu] (row %d, slot %d, padding) = %d is not a "
                                    "valid column (use 0)\n", p, r, i, c[p]);
                }
            }
        if (bad > 0) {
            std::printf("      %d slot(s) wrong\n", bad);
            ok = false;
        }
    }
    if (!ok && verbose) {
        print_vec("expected ell_data", E.data);
        print_vec("got      ell_data", d);
        print_vec("expected ell_col_index (padding may be any valid column)", E.col_index);
        print_vec("got      ell_col_index", c);
    }
    if (!ok)
        std::printf("      (failing case: %s, num_rows = %d, nnz = %d)\n", A.name, A.num_rows, A.nnz());
    return ok;
}

static bool check_csr_to_ell() {
    if (!check_one_ell(lecture_example(), true)) return false;
    const Csr mats[] = {
        make_csr("1 row", 1, 50, Rows::Uniform, 31),
        make_csr("257 rows, 8..12 per row", 257, 300, Rows::Uniform, 32),
        make_csr("300 rows, ~70% empty", 300, 300, Rows::EmptyRows, 33),
        make_csr("lecture 1000x1000: ~10 per row, one row with 200", 1000, 1000,
                 Rows::OneLongRow, 34),
    };
    for (const Csr& A : mats)
        if (!check_one_ell(A, false)) return false;
    return true;
}

// ---------------------------------------------------------------------------
// Part C: storage arithmetic
// ---------------------------------------------------------------------------
static bool check_storage() {
    int bad = 0;
    auto expect = [&](const char* what, long long ref, long long got) {
        if (ref != got && bad++ < 3)
            std::printf("      %s: expected %lld, got %lld\n", what, ref, got);
    };
    Csr A = lecture_example();
    expect("ell_padded_elements(lecture 4x4)", 12, ell_padded_elements(A.row_ptr.data(), 4));
    expect("csr_words(4 rows, nnz 7)", 19, csr_words(4, 7));
    expect("ell_words(4 rows, num_elem 3)", 24, ell_words(4, 3));
    expect("coo_words(nnz 7)", 21, coo_words(7));

    // The lecture's "Limitations of ELL Format": 1000 rows with 10 nonzeros,
    // except one row with 200.
    std::vector<int> rp(1001, 0);
    for (int r = 0; r < 1000; ++r) rp[r + 1] = rp[r] + (r == 500 ? 200 : 10);
    expect("nnz of the lecture 1000x1000 example (test setup)", 10190, rp[1000]);
    expect("ell_padded_elements(lecture 1000x1000, one row of 200)", 200000,
           ell_padded_elements(rp.data(), 1000));
    expect("csr_words(1000 rows, nnz 10190)", 21381, csr_words(1000, 10190));
    expect("ell_words(1000 rows, num_elem 200)", 400000, ell_words(1000, 200));
    expect("coo_words(nnz 10190)", 30570, coo_words(10190));

    std::vector<int> empty_rp(51, 0);
    expect("ell_padded_elements(50 empty rows)", 0, ell_padded_elements(empty_rp.data(), 50));
    Csr R = make_csr("random", 777, 777, Rows::EmptyRows, 41);
    int k = 0;
    for (int r = 0; r < R.num_rows; ++r) k = std::max(k, R.len(r));
    expect("ell_padded_elements(777 rows, random lengths)", 777LL * k,
           ell_padded_elements(R.row_ptr.data(), 777));
    expect("ell_words(1000000 rows, num_elem 2000)  [needs 64-bit math]", 4000000000LL,
           ell_words(1000000, 2000));
    if (bad > 3) std::printf("      ... and %d more wrong value(s)\n", bad - 3);
    return bad == 0;
}

// ---------------------------------------------------------------------------
// [INFO] CSR vs ELL timing
// ---------------------------------------------------------------------------
static void benchmark() {
    const int n = 1 << 19;
    struct Bench {
        const char* label;
        Csr A;
    } benches[] = {
        {"(a) uniform, 8..12 per row        ", make_csr("bench a", n, n, Rows::Uniform, 101)},
        {"(b) 8..12 per row + one row of 200", make_csr("bench b", n, n, Rows::OneLongRow, 102)},
    };
    auto x = random_floats(n, 103);
    DeviceBuffer<float> dx(x), dy(n);
    std::printf("  [INFO] %d x %d matrices, %d threads per block, one thread per row\n", n, n, BLOCK);
    for (auto& b : benches) {
        const Csr& A = b.A;
        Ell E = ell_ref(A);
        DeviceBuffer<float> c_data(A.data), e_data(E.data);
        DeviceBuffer<int> c_col(A.col_index), c_ptr(A.row_ptr), e_col(E.col_index);
        int blocks = (n + BLOCK - 1) / BLOCK;
        float ms_csr = time_ms([&] {
            SpMV_CSR<<<blocks, BLOCK>>>(n, c_data.ptr, c_col.ptr, c_ptr.ptr, dx.ptr, dy.ptr);
        }, 20);
        float ms_ell = time_ms([&] {
            SpMV_ELL<<<blocks, BLOCK>>>(n, e_data.ptr, e_col.ptr, E.num_elem, dx.ptr, dy.ptr);
        }, 20);
        std::printf("  [INFO] %s: nnz %d, ELL slots %lld (%.1fx nnz)  CSR %.3f ms, ELL %.3f ms\n",
                    b.label, A.nnz(), (long long)E.data.size(),
                    (double)E.data.size() / A.nnz(), ms_csr, ms_ell);
    }
    std::printf("  [INFO] (a) Little padding: ELL is usually a bit faster. In iteration i, thread row\n"
                "  [INFO]     reads data[row + i*num_rows], so a warp reads 32 consecutive floats (coalesced).\n"
                "  [INFO]     CSR threads read addresses ~10 elements apart; L1/L2 hide part of that cost.\n"
                "  [INFO] (b) ELL pads every row to 200 slots -> ~20x more bytes to read, so ELL is several\n"
                "  [INFO]     times slower. CSR barely changes: only the warp with the long row runs longer.\n");
}

int main() {
    Suite s("ex13 SpMV CSR + ELL");

    auto cases = spmv_cases();
    s.record(check_spmv(cases, run_csr),
             "A: SpMV_CSR  (one thread per row, row_ptr[row]..row_ptr[row+1], empty row -> 0)");
    s.record(check_csr_to_ell(),
             "B1: csr_to_ell  (pad to the longest row, column-major: [row + i * num_rows])");
    s.record(check_spmv(cases, run_ell),
             "B2: SpMV_ELL  (data[row + i * num_rows], coalesced across threads)");
    s.record(check_storage(),
             "C: ell_padded_elements + storage formulas  (lecture: 200,000 slots for 10,190 nonzeros)");

    if (benchmarks_enabled() && s.failed == 0) benchmark();
    return s.finish();
}
