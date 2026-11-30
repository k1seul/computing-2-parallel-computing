// ex14 — SpMV with COO and JDS: atomics, sorting rows, transposed JDS  (REFERENCE SOLUTION)
//
// Try the exercise first: exercises/ex14_spmv_coo_jds/exercise.cu

#include <cuda_runtime.h>

#include <algorithm>
#include <vector>

// ---------------------------------------------------------------------------
// Part A1: CSR -> COO (host). data and col_index stay the same.
// ---------------------------------------------------------------------------
void csr_to_coo(int num_rows, const std::vector<int>& row_ptr, std::vector<int>& row_index) {
    row_index.assign(row_ptr[num_rows], 0);
    for (int row = 0; row < num_rows; row++)
        for (int elem = row_ptr[row]; elem < row_ptr[row + 1]; elem++)
            row_index[elem] = row;
}

// ---------------------------------------------------------------------------
// Part A2: SpMV/COO, one thread per nonzero, accumulate with atomicAdd
// ---------------------------------------------------------------------------
__global__ void SpMV_COO(int num_elem, const float* data, const int* col_index,
                         const int* row_index, const float* x, float* y) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < num_elem) {
        atomicAdd(&y[row_index[i]], data[i] * x[col_index[i]]);
    }
}

void launch_spmv_coo(int num_rows, int num_elem, const float* d_data, const int* d_col_index,
                     const int* d_row_index, const float* d_x, float* d_y) {
    // STEP 1: y starts at 0, the kernel only ADDS into it
    cudaMemset(d_y, 0, num_rows * sizeof(float));
    // STEP 2: one thread per nonzero
    int threads = 256;
    int blocks = (num_elem + threads - 1) / threads;
    if (threads == 0 || blocks == 0) return;  // nnz == 0: y is already all zeros
    SpMV_COO<<<blocks, threads>>>(num_elem, d_data, d_col_index, d_row_index, d_x, d_y);
}

// ---------------------------------------------------------------------------
// Part B1: CSR -> JDS (host)
// ---------------------------------------------------------------------------
void csr_to_jds(int num_rows, const std::vector<int>& row_ptr,
                const std::vector<int>& col_index, const std::vector<float>& data,
                std::vector<int>& jds_row_index, std::vector<int>& jds_row_ptr,
                std::vector<float>& jds_data, std::vector<int>& jds_col_index) {
    auto row_len = [&](int r) { return row_ptr[r + 1] - row_ptr[r]; };

    // STEP 1: original row numbers, sorted by length (longest first, ties keep order)
    jds_row_index.resize(num_rows);
    for (int r = 0; r < num_rows; r++) jds_row_index[r] = r;
    std::stable_sort(jds_row_index.begin(), jds_row_index.end(),
                     [&](int a, int b) { return row_len(a) > row_len(b); });

    // STEP 2: jds_row_ptr = running sum of the sorted row lengths
    jds_row_ptr.assign(num_rows + 1, 0);
    for (int r = 0; r < num_rows; r++)
        jds_row_ptr[r + 1] = jds_row_ptr[r] + row_len(jds_row_index[r]);

    // STEP 3: copy the rows in sorted order
    jds_data.resize(row_ptr[num_rows]);
    jds_col_index.resize(row_ptr[num_rows]);
    for (int r = 0; r < num_rows; r++) {
        int src = row_ptr[jds_row_index[r]];
        int dst = jds_row_ptr[r];
        int len = row_len(jds_row_index[r]);
        for (int i = 0; i < len; i++) {
            jds_data[dst + i] = data[src + i];
            jds_col_index[dst + i] = col_index[src + i];
        }
    }
}

// ---------------------------------------------------------------------------
// Part B2: SpMV/JDS (lecture "Parallel SpMV/JDS Kernel", with jds_row_index
// declared as a pointer)
// ---------------------------------------------------------------------------
__global__ void SpMV_JDS(int num_rows, const float* data, const int* col_index,
                         const int* jds_row_ptr, const int* jds_row_index,
                         const float* x, float* y) {
    int row = blockDim.x * blockIdx.x + threadIdx.x;
    if (row < num_rows) {
        float dot = 0;
        int row_start = jds_row_ptr[row];
        int row_end = jds_row_ptr[row + 1];
        for (int elem = row_start; elem < row_end; elem++) {
            dot += data[elem] * x[col_index[elem]];
        }
        y[jds_row_index[row]] = dot;  // un-permute: sorted row -> original row
    }
}

// ---------------------------------------------------------------------------
// Part C1: JDS -> transposed JDS (host)
// ---------------------------------------------------------------------------
int jds_transpose(int num_rows, const std::vector<int>& jds_row_ptr,
                  const std::vector<float>& jds_data, const std::vector<int>& jds_col_index,
                  std::vector<int>& jds_t_col_ptr, std::vector<float>& jds_t_data,
                  std::vector<int>& jds_t_col_index) {
    // STEP 1: number of jagged diagonals = longest row = sorted row 0
    int num_jdiag = (num_rows > 0) ? jds_row_ptr[1] - jds_row_ptr[0] : 0;

    // STEP 2: column i holds one element of every row that is longer than i
    jds_t_col_ptr.assign(num_jdiag + 1, 0);
    for (int i = 0; i < num_jdiag; i++) {
        int count = 0;
        for (int r = 0; r < num_rows; r++)
            if (jds_row_ptr[r + 1] - jds_row_ptr[r] > i) count++;
        jds_t_col_ptr[i + 1] = jds_t_col_ptr[i] + count;
    }

    // STEP 3: element i of sorted row r goes to position r of column i
    int nnz = num_rows > 0 ? jds_row_ptr[num_rows] : 0;
    jds_t_data.resize(nnz);
    jds_t_col_index.resize(nnz);
    for (int r = 0; r < num_rows; r++) {
        int len = jds_row_ptr[r + 1] - jds_row_ptr[r];
        for (int i = 0; i < len; i++) {
            jds_t_data[jds_t_col_ptr[i] + r] = jds_data[jds_row_ptr[r] + i];
            jds_t_col_index[jds_t_col_ptr[i] + r] = jds_col_index[jds_row_ptr[r] + i];
        }
    }
    return num_jdiag;
}

// ---------------------------------------------------------------------------
// Part C2: SpMV/JDS with the transposed layout
// ---------------------------------------------------------------------------
__global__ void SpMV_JDS_T(int num_rows, const float* data, const int* col_index,
                           const int* jds_t_col_ptr, const int* jds_row_index, int num_jdiag,
                           const float* x, float* y) {
    int row = blockDim.x * blockIdx.x + threadIdx.x;  // position in the SORTED order
    if (row < num_rows) {
        float dot = 0;
        for (int i = 0; i < num_jdiag; i++) {
            int elem = jds_t_col_ptr[i] + row;          // STEP 1
            if (elem >= jds_t_col_ptr[i + 1]) break;    // STEP 2: this row has only i elements
            dot += data[elem] * x[col_index[elem]];     // STEP 3
        }
        y[jds_row_index[row]] = dot;                    // STEP 4
    }
}
