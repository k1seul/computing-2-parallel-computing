// ex13 — SpMV with CSR and ELL: one thread per row, padding, coalescing  (REFERENCE SOLUTION)
//
// Try the exercise first: exercises/ex13_spmv_csr_ell/exercise.cu

#include <cuda_runtime.h>

#include <algorithm>
#include <vector>

// ---------------------------------------------------------------------------
// Part A: SpMV/CSR, one thread per row (lecture "A Parallel SpMV/CSR Kernel")
// ---------------------------------------------------------------------------
__global__ void SpMV_CSR(int num_rows, const float* data, const int* col_index,
                         const int* row_ptr, const float* x, float* y) {
    int row = blockDim.x * blockIdx.x + threadIdx.x;
    if (row < num_rows) {
        float dot = 0;
        int row_start = row_ptr[row];       // STEP 1
        int row_end = row_ptr[row + 1];
        for (int elem = row_start; elem < row_end; elem++) {  // STEP 2
            dot += data[elem] * x[col_index[elem]];
        }
        y[row] = dot;  // STEP 3: AFTER the loop, so an empty row writes 0
    }
}

// ---------------------------------------------------------------------------
// Part B1: CSR -> ELL on the host (column-major = "transposed" layout)
// ---------------------------------------------------------------------------
int csr_to_ell(int num_rows, const std::vector<int>& row_ptr,
               const std::vector<int>& col_index, const std::vector<float>& data,
               std::vector<float>& ell_data, std::vector<int>& ell_col_index) {
    // STEP 1: num_elem = longest row
    int num_elem = 0;
    for (int row = 0; row < num_rows; row++)
        num_elem = std::max(num_elem, row_ptr[row + 1] - row_ptr[row]);

    // STEP 2: num_rows * num_elem slots, padding = value 0 at column 0
    ell_data.assign((size_t)num_rows * num_elem, 0.0f);
    ell_col_index.assign((size_t)num_rows * num_elem, 0);

    // STEP 3: element i of a row goes to slot i, stored at [row + i * num_rows]
    for (int row = 0; row < num_rows; row++) {
        int row_start = row_ptr[row];
        int len = row_ptr[row + 1] - row_start;
        for (int i = 0; i < len; i++) {
            ell_data[row + i * num_rows] = data[row_start + i];
            ell_col_index[row + i * num_rows] = col_index[row_start + i];
        }
    }
    return num_elem;
}

// ---------------------------------------------------------------------------
// Part B2: SpMV/ELL (lecture "Parallel SpMV/ELL Kernel")
// ---------------------------------------------------------------------------
__global__ void SpMV_ELL(int num_rows, const float* data, const int* col_index,
                         int num_elem, const float* x, float* y) {
    int row = blockDim.x * blockIdx.x + threadIdx.x;
    if (row < num_rows) {
        float dot = 0;
        for (int i = 0; i < num_elem; i++) {
            dot += data[row + i * num_rows] * x[col_index[row + i * num_rows]];
        }
        y[row] = dot;
    }
}

// ---------------------------------------------------------------------------
// Part C: storage trade-off (host arithmetic)
// ---------------------------------------------------------------------------
long long ell_padded_elements(const int* row_ptr, int num_rows) {
    int num_elem = 0;
    for (int row = 0; row < num_rows; row++)
        num_elem = std::max(num_elem, row_ptr[row + 1] - row_ptr[row]);
    return (long long)num_rows * num_elem;
}

long long csr_words(int num_rows, long long nnz) { return 2 * nnz + num_rows + 1; }

long long ell_words(int num_rows, int num_elem) { return 2LL * num_rows * num_elem; }

long long coo_words(long long nnz) { return 3 * nnz; }
