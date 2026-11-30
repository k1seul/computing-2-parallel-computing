// ex13 — SpMV with CSR and ELL: one thread per row, padding, coalescing   ★★☆
//
// Lecture : "Parallel Patterns (Sparse Matrix Computations)"
//           slides "Compressed Sparse Row (CSR) Format", "A Parallel SpMV/CSR
//           Kernel", "CSR Kernel Control/Memory Divergence", "Regularizing SpMV
//           with ELL(PACK) Format", "Parallel SpMV/ELL Kernel", "Memory
//           Coalescing with ELL", "Limitations of ELL Format"
// Hints   : exercises/ex13_spmv_csr_ell/README.md  (3 levels per part, open one at a time)
// Check   : ./check.sh 13
//
// What we compute: y = A * x for a sparse matrix A (num_rows x num_cols).
//
//     y[row] = sum over the nonzeros A[row][col] of  A[row][col] * x[col]
//
// The lecture's running example (used by the tests):
//
//     A = | 3 0 1 0 |     CSR:  data      = { 3, 1, 2, 4, 1, 1, 1 }
//         | 0 0 0 0 |           col_index = { 0, 2, 1, 2, 3, 0, 3 }
//         | 0 2 4 1 |           row_ptr   = { 0, 2, 2, 5, 7 }
//         | 1 0 0 1 |     x = {1,2,3,4}  ->  y = { 6, 0, 20, 5 }
//
// Fill in every block marked TODO. Everything else is already done for you.

#include <cuda_runtime.h>

#include <algorithm>
#include <vector>

// ---------------------------------------------------------------------------
// Part A: SpMV/CSR, ONE THREAD PER ROW (lecture "A Parallel SpMV/CSR Kernel").
//
//   Row `row` owns the nonzeros data[row_ptr[row]] ... data[row_ptr[row+1] - 1]
//   and their columns col_index[...] (same positions).
//   Launched by the test with 256 threads per block and ceil(num_rows / 256)
//   blocks, so some threads have row >= num_rows.
//
//   Row 1 of the lecture example is EMPTY (row_ptr[1] == row_ptr[2] == 2): its
//   loop runs 0 times and y[1] must still be written (= 0). Keep the line
//   y[row] = dot; AFTER the for loop's closing brace, not inside it.
// ---------------------------------------------------------------------------
__global__ void SpMV_CSR(int num_rows, const float* data, const int* col_index,
                         const int* row_ptr, const float* x, float* y) {
    int row = blockDim.x * blockIdx.x + threadIdx.x;
    if (row < num_rows) {
        float dot = 0;

        // STEP 1: where does this row start and end in data / col_index?
        int row_start = 0;  // TODO: row_ptr[row]
        int row_end = 0;    // TODO: row_ptr[row + 1]

        // STEP 2: dot product of the row with x.
        for (int elem = row_start; elem < row_end; elem++) {
            // TODO: dot += data[elem] * x[col_index[elem]];
        }

        // STEP 3: write the result (after the loop).
        // TODO: y[row] = dot;
        (void)dot;
    }
    (void)data;
    (void)col_index;
    (void)row_ptr;
    (void)x;
    (void)y;
}

// ---------------------------------------------------------------------------
// Part B1: CSR -> ELL conversion on the HOST (plain C++, no CUDA).
//
//   ELL pads every row to the same length num_elem = the LONGEST row, and stores
//   the padded num_rows x num_elem table COLUMN-MAJOR ("transposed"):
//
//       element i of row r   ->   ell_data[r + i * num_rows]
//                                 ell_col_index[r + i * num_rows]
//
//   Padding slots: value 0.0f and column 0 (any valid column works, because the
//   value is 0; but it must be a valid index into x).
//
//   Lecture example, num_elem = 3 (row 2 has 3 nonzeros), "*" = padding:
//
//       row-major (CSR with padding)     column-major (what we store)
//       row 0: 3 1 *                     slot 0: 3 * 2 1   <- one per row
//       row 1: * * *                     slot 1: 1 * 4 1
//       row 2: 2 4 1                     slot 2: * * 1 *
//       row 3: 1 1 *
//
//       ell_data      = { 3,0,2,1,  1,0,4,1,  0,0,1,0 }
//       ell_col_index = { 0,0,1,0,  2,0,2,3,  0,0,3,0 }
//
//   Return num_elem. The vectors arrive empty; resize them yourself.
// ---------------------------------------------------------------------------
int csr_to_ell(int num_rows, const std::vector<int>& row_ptr,
               const std::vector<int>& col_index, const std::vector<float>& data,
               std::vector<float>& ell_data, std::vector<int>& ell_col_index) {
    // STEP 1: num_elem = the longest row (row length = row_ptr[row+1] - row_ptr[row]).
    int num_elem = 0;
    for (int row = 0; row < num_rows; row++) {
        // TODO: num_elem = std::max(num_elem, <length of this row>);
    }

    // STEP 2: allocate num_rows * num_elem slots, all padding (0.0f, column 0).
    // TODO: ell_data.assign(num_rows * num_elem, 0.0f);
    // TODO: ell_col_index.assign(num_rows * num_elem, 0);

    // STEP 3: copy element i of every row into slot i (column-major index).
    for (int row = 0; row < num_rows; row++) {
        int row_start = row_ptr[row];
        int len = row_ptr[row + 1] - row_start;
        for (int i = 0; i < len; i++) {
            // TODO: ell_data[row + i * num_rows]      = data[row_start + i];
            // TODO: ell_col_index[row + i * num_rows] = col_index[row_start + i];
        }
    }
    (void)col_index;
    (void)data;
    (void)ell_data;
    (void)ell_col_index;
    return num_elem;
}

// ---------------------------------------------------------------------------
// Part B2: SpMV/ELL, one thread per row (lecture "Parallel SpMV/ELL Kernel").
//
//   num_elem = slots per row (NOT the number of nonzeros). Every thread runs
//   exactly num_elem iterations: no control divergence. In iteration i the 32
//   threads of a warp read data[row + i * num_rows] for 32 consecutive rows,
//   i.e. 32 consecutive floats: coalesced. Padding slots add 0 * x[0].
//   Launched by the test with 256 threads per block, ceil(num_rows / 256) blocks.
// ---------------------------------------------------------------------------
__global__ void SpMV_ELL(int num_rows, const float* data, const int* col_index,
                         int num_elem, const float* x, float* y) {
    int row = blockDim.x * blockIdx.x + threadIdx.x;
    if (row < num_rows) {
        float dot = 0;
        for (int i = 0; i < num_elem; i++) {
            // TODO: dot += data[row + i * num_rows] * x[col_index[row + i * num_rows]];
        }
        // TODO: y[row] = dot;
        (void)dot;
    }
    (void)data;
    (void)col_index;
    (void)x;
    (void)y;
}

// ---------------------------------------------------------------------------
// Part C: the storage trade-off, as host arithmetic (exam style).
//
//   ell_padded_elements: number of slots ELL stores = num_rows * (longest row).
//       Lecture: 1000 rows, ~10 nonzeros per row, ONE row with 200
//                -> every row padded to 200 -> 200,000 slots for 10,190 nonzeros.
//
//   Storage in 4-byte words (a float or an int each), nnz = number of nonzeros:
//       CSR: data + col_index + row_ptr  = 2 * nnz + num_rows + 1
//       ELL: data + col_index (padded)   = 2 * num_rows * num_elem
//       COO: data + col_index + row_index = 3 * nnz
//   Lecture 4x4 example: CSR 19, ELL 24, COO 21.
//   Careful: one test needs more than 2^31, so multiply in long long (2LL * ...).
// ---------------------------------------------------------------------------
long long ell_padded_elements(const int* row_ptr, int num_rows) {
    // STEP 1: longest row (same loop as Part B1, STEP 1)
    int num_elem = 0;
    for (int row = 0; row < num_rows; row++) {
        // TODO
    }
    (void)row_ptr;
    (void)num_elem;
    // STEP 2: TODO: return (long long)num_rows * num_elem;
    return 0;
}

long long csr_words(int num_rows, long long nnz) {
    (void)num_rows;
    (void)nnz;
    return 0;  // TODO
}

long long ell_words(int num_rows, int num_elem) {
    (void)num_rows;
    (void)num_elem;
    return 0;  // TODO
}

long long coo_words(long long nnz) {
    (void)nnz;
    return 0;  // TODO
}
