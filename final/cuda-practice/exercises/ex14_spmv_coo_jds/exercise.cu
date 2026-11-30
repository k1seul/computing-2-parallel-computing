// ex14 — SpMV with COO and JDS: atomics, sorting rows, transposed JDS   ★★☆ (Part C ★★★)
//
// Lecture : "Parallel Patterns (Sparse Matrix Computations)"
//           slides "Coordinate (COO) format", "A Sequential SpMV/COO
//           Implementation", "COO Kernel Design (Accumulating into Output)",
//           "JDS Kernel Design for Load Balancing", "CSR to JDS Conversion",
//           "Parallel SpMV/JDS Kernel", "JDS Format with Transposed Layout",
//           "JDS with Transposition: Memory Coalescing", "When to Use What?"
// Hints   : exercises/ex14_spmv_coo_jds/README.md  (3 levels per part, open one at a time)
// Check   : ./check.sh 14
//
// What we compute: y = A * x for a sparse matrix A, in two more formats.
//
// The lecture's running example (used by the tests):
//
//     A = | 3 0 1 0 |   CSR:  data      = { 3, 1, 2, 4, 1, 1, 1 }
//         | 0 0 0 0 |         col_index = { 0, 2, 1, 2, 3, 0, 3 }
//         | 0 2 4 1 |         row_ptr   = { 0, 2, 2, 5, 7 }
//         | 1 0 0 1 |   x = {1,2,3,4}  ->  y = { 6, 0, 20, 5 }
//
// Fill in every block marked TODO. Everything else is already done for you.
// The parts are independent: the kernels are tested with the checker's own
// converted arrays, so a bug in a host conversion does not break a kernel test.

#include <cuda_runtime.h>

#include <algorithm>
#include <vector>

// ===========================================================================
// Part A: COO (coordinate format)
// ===========================================================================
// COO lists every nonzero with its row AND column explicitly:
//
//     data      = { 3, 1, 2, 4, 1, 1, 1 }      (same as CSR)
//     col_index = { 0, 2, 1, 2, 3, 0, 3 }      (same as CSR)
//     row_index = { 0, 0, 2, 2, 2, 3, 3 }      (NEW: replaces row_ptr)
//
// ---------------------------------------------------------------------------
// Part A1 (host): expand row_ptr into row_index. Every nonzero of row `row`
// (positions row_ptr[row] .. row_ptr[row+1]-1) gets the value `row`.
// row_index arrives empty; resize it to nnz = row_ptr[num_rows].
// ---------------------------------------------------------------------------
void csr_to_coo(int num_rows, const std::vector<int>& row_ptr, std::vector<int>& row_index) {
    // STEP 1: one entry per nonzero
    // TODO: row_index.assign(row_ptr[num_rows], 0);

    // STEP 2: fill in the row numbers
    for (int row = 0; row < num_rows; row++) {
        for (int elem = row_ptr[row]; elem < row_ptr[row + 1]; elem++) {
            // TODO: row_index[elem] = row;
        }
    }
    (void)row_index;
}

// ---------------------------------------------------------------------------
// Part A2: SpMV/COO, ONE THREAD PER NONZERO (lecture "COO Kernel Design").
//
//   The sequential loop from the lecture:
//       for (int i = 0; i < num_elem; i++)
//           y[row_index[i]] += data[i] * x[col_index[i]];
//   In parallel, several threads add into the same y[row] at the same time
//   (row 2 has 3 nonzeros -> 3 threads write y[2]), so the += must be an
//   atomicAdd. And because every thread only ADDS, y must start at 0.
//
//   Here num_elem = number of nonzeros (nnz).
// ---------------------------------------------------------------------------
__global__ void SpMV_COO(int num_elem, const float* data, const int* col_index,
                         const int* row_index, const float* x, float* y) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < num_elem) {
        // TODO: atomicAdd(&y[row_index[i]], data[i] * x[col_index[i]]);
    }
    (void)i;
    (void)data;
    (void)col_index;
    (void)row_index;
    (void)x;
    (void)y;
}

// Host wrapper (the test calls this). The pointers are device pointers.
void launch_spmv_coo(int num_rows, int num_elem, const float* d_data, const int* d_col_index,
                     const int* d_row_index, const float* d_x, float* d_y) {
    // STEP 1: set y[0 .. num_rows-1] to 0 (the test fills y with NaN bytes first).
    // TODO: cudaMemset(d_y, 0, num_rows * sizeof(float));

    // STEP 2: one thread per NONZERO (not per row).
    int threads = 256;
    int blocks = 0;  // TODO: ceil(num_elem / threads)
    if (threads == 0 || blocks == 0) return;  // also covers nnz == 0 (y is already 0 then)
    SpMV_COO<<<blocks, threads>>>(num_elem, d_data, d_col_index, d_row_index, d_x, d_y);
    (void)num_rows;
}

// ===========================================================================
// Part B: JDS (jagged diagonal storage)
// ===========================================================================
// Sort the rows by length, LONGEST FIRST, then store them like CSR:
//
//     row lengths: row0 = 2, row1 = 0, row2 = 3, row3 = 2
//     sorted (stable: row 0 stays before row 3, both have 2):
//
//     jds_row_index = { 2, 0, 3, 1 }        original row of each sorted row
//     jds_row_ptr   = { 0, 3, 5, 7, 7 }     like row_ptr, for the sorted rows
//     data          = { 2, 4, 1,  3, 1,  1, 1 }
//     col_index     = { 1, 2, 3,  0, 2,  0, 3 }
//                       row 2    row 0  row 3   (row 1 is empty)
//
// ---------------------------------------------------------------------------
// Part B1 (host): CSR -> JDS. The output vectors arrive empty.
// ---------------------------------------------------------------------------
void csr_to_jds(int num_rows, const std::vector<int>& row_ptr,
                const std::vector<int>& col_index, const std::vector<float>& data,
                std::vector<int>& jds_row_index, std::vector<int>& jds_row_ptr,
                std::vector<float>& jds_data, std::vector<int>& jds_col_index) {
    auto row_len = [&](int r) { return row_ptr[r + 1] - row_ptr[r]; };

    // STEP 1: jds_row_index = 0, 1, ..., num_rows-1, then sort it so that
    //         longer rows come first. stable_sort keeps rows of equal length
    //         in their original order (that gives {2, 0, 3, 1}).
    jds_row_index.resize(num_rows);
    for (int r = 0; r < num_rows; r++) jds_row_index[r] = r;
    std::stable_sort(jds_row_index.begin(), jds_row_index.end(), [&](int a, int b) {
        // TODO: return true when row a must come BEFORE row b (a is longer)
        (void)a;
        (void)b;
        return false;
    });

    // STEP 2: jds_row_ptr[r + 1] = jds_row_ptr[r] + (length of sorted row r).
    //         Sorted row r is original row jds_row_index[r].
    jds_row_ptr.assign(num_rows + 1, 0);
    for (int r = 0; r < num_rows; r++) {
        // TODO: jds_row_ptr[r + 1] = jds_row_ptr[r] + row_len(jds_row_index[r]);
    }

    // STEP 3: copy the nonzeros of every row, in sorted order.
    jds_data.resize(row_ptr[num_rows]);
    jds_col_index.resize(row_ptr[num_rows]);
    for (int r = 0; r < num_rows; r++) {
        int src = row_ptr[jds_row_index[r]];  // where the row starts in CSR
        int dst = jds_row_ptr[r];             // where it starts in JDS
        int len = row_len(jds_row_index[r]);
        for (int i = 0; i < len; i++) {
            // TODO: jds_data[dst + i] = data[src + i];
            // TODO: jds_col_index[dst + i] = col_index[src + i];
        }
        (void)src;
        (void)dst;
    }
    (void)col_index;
    (void)data;
}

// ---------------------------------------------------------------------------
// Part B2: SpMV/JDS (lecture "Parallel SpMV/JDS Kernel").
//
//   Exactly the CSR kernel, but on the sorted rows, so thread `row` computes
//   sorted row `row`, and the result belongs to ORIGINAL row jds_row_index[row].
//   (Slide bug: the slide declares "int jds_row_index", it must be a pointer.)
//   Launched by the test with 256 threads per block, ceil(num_rows / 256) blocks.
// ---------------------------------------------------------------------------
__global__ void SpMV_JDS(int num_rows, const float* data, const int* col_index,
                         const int* jds_row_ptr, const int* jds_row_index,
                         const float* x, float* y) {
    int row = blockDim.x * blockIdx.x + threadIdx.x;
    if (row < num_rows) {
        float dot = 0;
        // STEP 1: TODO row_start / row_end from jds_row_ptr
        int row_start = 0;
        int row_end = 0;
        // STEP 2: same loop body as SpMV_CSR
        for (int elem = row_start; elem < row_end; elem++) {
            // TODO: dot += data[elem] * x[col_index[elem]];
        }
        // STEP 3: un-permute. TODO: y[jds_row_index[row]] = dot;
        (void)dot;
    }
    (void)data;
    (void)col_index;
    (void)jds_row_ptr;
    (void)jds_row_index;
    (void)x;
    (void)y;
}

// ===========================================================================
// Part C (challenge): JDS with TRANSPOSED layout (lecture "JDS Format with
// Transposed Layout"). Same idea as ELL's column-major layout, but without
// padding: store the sorted rows COLUMN BY COLUMN.
//
//     sorted rows (left-packed)       column 0   column 1   column 2
//     sorted row 0 (orig 2):  2 4 1       2          4          1
//     sorted row 1 (orig 0):  3 1         3          1
//     sorted row 2 (orig 3):  1 1         1          1
//     sorted row 3 (orig 1):  (empty)
//
//     data          = { 2, 3, 1,   4, 1, 1,   1 }
//     col_index     = { 1, 0, 0,   2, 2, 3,   3 }
//     jds_t_col_ptr = { 0,         3,         6,  7 }   (num_jdiag + 1 entries)
//
//   A column is one "jagged diagonal". num_jdiag = number of columns = the
//   length of the longest row (3 here).
//
//   KEY FACT: because rows are sorted longest-first, column i contains exactly
//   the sorted rows 0, 1, ..., (count_i - 1), where count_i = number of rows
//   longer than i. So element i of sorted row r sits at  jds_t_col_ptr[i] + r.
// ---------------------------------------------------------------------------
// Part C1 (host): JDS (Part B layout) -> transposed JDS.
//   Inputs are the sorted-row arrays from Part B (jds_row_ptr, data, col_index).
//   Outputs arrive empty. Return num_jdiag.
// ---------------------------------------------------------------------------
int jds_transpose(int num_rows, const std::vector<int>& jds_row_ptr,
                  const std::vector<float>& jds_data, const std::vector<int>& jds_col_index,
                  std::vector<int>& jds_t_col_ptr, std::vector<float>& jds_t_data,
                  std::vector<int>& jds_t_col_index) {
    // STEP 1 (given): number of columns = length of the longest row = sorted row 0.
    int num_jdiag = (num_rows > 0) ? jds_row_ptr[1] - jds_row_ptr[0] : 0;

    // STEP 2: column pointers. Column i has one element per row LONGER than i.
    jds_t_col_ptr.assign(num_jdiag + 1, 0);
    for (int i = 0; i < num_jdiag; i++) {
        int count = 0;
        for (int r = 0; r < num_rows; r++) {
            int len = jds_row_ptr[r + 1] - jds_row_ptr[r];
            // TODO: if (len > i) count++;
            (void)len;
        }
        // TODO: jds_t_col_ptr[i + 1] = jds_t_col_ptr[i] + count;
        (void)count;
    }

    // STEP 3: scatter. Element i of sorted row r -> position jds_t_col_ptr[i] + r.
    int nnz = (num_rows > 0) ? jds_row_ptr[num_rows] : 0;
    jds_t_data.resize(nnz);
    jds_t_col_index.resize(nnz);
    for (int r = 0; r < num_rows; r++) {
        int len = jds_row_ptr[r + 1] - jds_row_ptr[r];
        for (int i = 0; i < len; i++) {
            // TODO: jds_t_data[jds_t_col_ptr[i] + r]      = jds_data[jds_row_ptr[r] + i];
            // TODO: jds_t_col_index[jds_t_col_ptr[i] + r] = jds_col_index[jds_row_ptr[r] + i];
        }
    }
    (void)jds_data;
    (void)jds_col_index;
    return num_jdiag;
}

// ---------------------------------------------------------------------------
// Part C2: SpMV with transposed JDS. Thread `row` = sorted row `row`.
//
//   Iteration i reads element i of the row:  elem = jds_t_col_ptr[i] + row.
//   Threads row, row+1, ... read elem, elem+1, ...  -> coalesced (like ELL).
//   If elem >= jds_t_col_ptr[i + 1], this row has no element in column i (it
//   has only i elements), and no element in any later column either: break.
//   Write the result to the ORIGINAL row, as in Part B2.
//   Launched by the test with 256 threads per block, ceil(num_rows / 256) blocks.
// ---------------------------------------------------------------------------
__global__ void SpMV_JDS_T(int num_rows, const float* data, const int* col_index,
                           const int* jds_t_col_ptr, const int* jds_row_index, int num_jdiag,
                           const float* x, float* y) {
    int row = blockDim.x * blockIdx.x + threadIdx.x;
    if (row < num_rows) {
        float dot = 0;
        for (int i = 0; i < num_jdiag; i++) {
            // STEP 1: TODO position of element i of this row
            int elem = 0;
            // STEP 2: TODO if (elem >= jds_t_col_ptr[i + 1]) break;
            // STEP 3: TODO dot += data[elem] * x[col_index[elem]];
            (void)elem;
        }
        // STEP 4: TODO y[jds_row_index[row]] = dot;
        (void)dot;
    }
    (void)data;
    (void)col_index;
    (void)jds_t_col_ptr;
    (void)jds_row_index;
    (void)num_jdiag;
    (void)x;
    (void)y;
}
