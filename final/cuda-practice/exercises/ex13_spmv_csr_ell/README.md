# ex13 — SpMV with CSR and ELL: one thread per row, padding, coalescing  ★★☆

**Lecture:** *Parallel Patterns (Sparse Matrix Computations)*, slides "Compressed Sparse Row (CSR) Format" → "A Parallel SpMV/CSR Kernel" → "CSR Kernel Control Divergence" → "CSR Kernel Memory Divergence" → "Regularizing SpMV with ELL(PACK) Format" → "Parallel SpMV/ELL Kernel" → "Memory Coalescing with ELL" → "Limitations of ELL Format" (textbook: PMPP chapter 14).
**Optional warm-up:** midterm [ex08_transpose](../../../../midterm/cuda-practice/exercises/ex08_transpose/README.md) (coalescing, and why a transposed layout helps).

## What you will learn

- How CSR stores a sparse matrix in `data`, `col_index` and `row_ptr`, and how **one thread per row** computes `y = A x`.
- Why an **empty row** is an edge case, and where `y[row] = dot;` has to go.
- How ELL pads every row to the same length and stores the table **column-major** (transposed), so a warp reads 32 consecutive floats.
- When ELL is a bad idea: the lecture's 1000×1000 matrix with one row of 200.
- The storage formulas for CSR, ELL and COO that exam questions ask for.

## The picture

The lecture's running example, with `x = {1, 2, 3, 4}`:

```
      A             x        y
| 3 0 1 0 |       | 1 |   |  6 |    row 0: 3*1 + 1*3
| 0 0 0 0 |   *   | 2 | = |  0 |    row 1: empty -> 0
| 0 2 4 1 |       | 3 |   | 20 |    row 2: 2*2 + 4*3 + 1*4
| 1 0 0 1 |       | 4 |   |  5 |    row 3: 1*1 + 1*4

CSR:  data      = { 3, 1,   2, 4, 1,   1, 1 }
      col_index = { 0, 2,   1, 2, 3,   0, 3 }
                    row 0   row 2      row 3     (row 1 has no entries)
      row_ptr   = { 0, 2, 2, 5, 7 }              (num_rows + 1 entries)

thread `row` loops elem = row_ptr[row] .. row_ptr[row+1]-1
row 1: elem = 2 .. 1  -> zero iterations, y[1] must still be written (= 0)
```

ELL with `num_elem = 3` (the longest row, row 2). `*` is padding: value 0, column 0.

```
padded table (one row per line)      stored column-major ("transposed")
row 0:  3 1 *                        index:  0 1 2 3 | 4 5 6 7 | 8 9 10 11
row 1:  * * *                        data:   3 * 2 1 | 1 * 4 1 | * * 1  *
row 2:  2 4 1                                 slot 0    slot 1    slot 2
row 3:  1 1 *
                                     element i of row r  ->  data[r + i * num_rows]
iteration 0: threads 0,1,2,3 read data[0], data[1], data[2], data[3]  -> coalesced
```

## Tasks

| Part | Write | Test line |
|---|---|---|
| A | `SpMV_CSR` (4 lines) | `A: SpMV_CSR  (one thread per row, ...)` |
| B1 | `csr_to_ell`, host conversion (5 lines) | `B1: csr_to_ell  (pad to the longest row, ...)` |
| B2 | `SpMV_ELL` (2 lines) | `B2: SpMV_ELL  (data[row + i * num_rows], ...)` |
| C | `ell_padded_elements`, `csr_words`, `ell_words`, `coo_words` (1 line each) | `C: ell_padded_elements + storage formulas` |

```bash
./check.sh 13        # build + test
./check.sh -m 13     # also run memcheck (out-of-bounds reads of x, row_ptr, ...)
./check.sh -s 13     # run the reference solution instead
```

The parts are independent. B2 is tested with the checker's own ELL arrays, so you can do it before B1.

The test fills `y` with NaN bytes before every launch, so a row your kernel never writes shows up as `nan`. Test matrices: the lecture 4×4 example, 1 row, 257 rows, the lecture's 1000×1000 "~10 per row, one row with 200", 2000 rows that are ~70% empty, a 600×600 lower triangle, and 100,003 rows.

## Hints

Open one hint at a time. Try to write code after each one before you open the next.

### Part A

<details><summary>A · Hint 1: the idea</summary>

CSR keeps all nonzeros in one long array, row after row. Row `row` is the half-open range `[row_ptr[row], row_ptr[row+1])` of `data` and `col_index`. The thread walks over that range, and for each nonzero multiplies its value by the `x` element of its column: `x[col_index[elem]]`.

An empty row has `row_ptr[row] == row_ptr[row+1]`. Its loop runs zero times, and `y[row]` must still become 0.

</details>

<details><summary>A · Hint 2: the steps</summary>

1. `row_start = row_ptr[row];` and `row_end = row_ptr[row + 1];`
2. Loop body: `dot += data[elem] * x[col_index[elem]];`
3. After the loop's closing `}`: `y[row] = dot;`

Trace row 2 of the example: `elem = 2, 3, 4` → `2*x[1] + 4*x[2] + 1*x[3] = 4 + 12 + 4 = 20`.

</details>

<details><summary>A · Hint 3: almost the answer</summary>

```cpp
int row = blockDim.x * blockIdx.x + threadIdx.x;
if (row < num_rows) {
    float dot = 0;
    int row_start = row_ptr[row];
    int row_end = row_ptr[row + 1];
    for (int elem = row_start; elem < row_end; elem++) {
        dot += data[elem] * x[col_index[elem]];
    }
    y[row] = dot;   // after the loop
}
```

</details>

### Part B1

<details><summary>B1 · Hint 1: the idea</summary>

Every row gets the same number of slots: `num_elem` = the length of the longest row. Shorter rows are filled up with padding (value 0, so it adds nothing to the dot product). Picture a `num_rows × num_elem` table in which row `r` keeps its nonzeros in slots 0, 1, 2, ...

ELL stores this table **column by column**: first slot 0 of every row, then slot 1 of every row, and so on. So slot `i` of row `r` lands at index `r + i * num_rows`.

</details>

<details><summary>B1 · Hint 2: the steps</summary>

1. STEP 1 loop body: `num_elem = std::max(num_elem, row_ptr[row + 1] - row_ptr[row]);`
2. STEP 2: `ell_data.assign(num_rows * num_elem, 0.0f);` and `ell_col_index.assign(num_rows * num_elem, 0);` (`assign` resizes and fills in one call).
3. STEP 3 inner loop: copy `data[row_start + i]` and `col_index[row_start + i]` to index `row + i * num_rows`.

Check with the example: row 2, `i = 1` (value 4, column 2) goes to index `2 + 1*4 = 6`, and `ell_data[6]` is 4.

</details>

<details><summary>B1 · Hint 3: almost the answer</summary>

```cpp
int num_elem = 0;
for (int row = 0; row < num_rows; row++)
    num_elem = std::max(num_elem, row_ptr[row + 1] - row_ptr[row]);

ell_data.assign(num_rows * num_elem, 0.0f);
ell_col_index.assign(num_rows * num_elem, 0);

for (int row = 0; row < num_rows; row++) {
    int row_start = row_ptr[row];
    int len = row_ptr[row + 1] - row_start;
    for (int i = 0; i < len; i++) {
        ell_data[row + i * num_rows] = data[row_start + i];
        ell_col_index[row + i * num_rows] = col_index[row_start + i];
    }
}
return num_elem;
```

</details>

### Part B2

<details><summary>B2 · Hint 1: the idea</summary>

The same dot product as CSR, but every thread runs the loop exactly `num_elem` times, and slot `i` of its row is at `row + i * num_rows`. Padding slots hold value 0 and column 0, so they add `0 * x[0] = 0`. You need no `if` inside the loop.

Note the name: in the ELL kernel `num_elem` is the number of **slots per row**, not the number of nonzeros.

</details>

<details><summary>B2 · Hint 2: the steps</summary>

1. Loop body: `dot += data[row + i * num_rows] * x[col_index[row + i * num_rows]];`
2. After the loop: `y[row] = dot;`

</details>

<details><summary>B2 · Hint 3: almost the answer</summary>

```cpp
int row = blockDim.x * blockIdx.x + threadIdx.x;
if (row < num_rows) {
    float dot = 0;
    for (int i = 0; i < num_elem; i++) {
        dot += data[row + i * num_rows] * x[col_index[row + i * num_rows]];
    }
    y[row] = dot;
}
```

</details>

### Part C

<details><summary>C · Hint 1: the idea</summary>

ELL stores `num_rows × num_elem` slots, no matter how many nonzeros there really are, and one long row sets `num_elem` for every row.

For storage, count one 4-byte word per stored number. CSR: a value and a column per nonzero, plus `num_rows + 1` row pointers. ELL: a value and a column per **slot**. COO: a value, a column and a row per nonzero.

</details>

<details><summary>C · Hint 2: the steps</summary>

1. `ell_padded_elements`: the max loop from B1 STEP 1, then `return (long long)num_rows * num_elem;`
2. `csr_words`: `2 * nnz + num_rows + 1` (`nnz` is already `long long`).
3. `ell_words`: `2LL * num_rows * num_elem`. Plain `2 * num_rows * num_elem` is computed in `int` and overflows for 1,000,000 rows × 2000 slots.
4. `coo_words`: `3 * nnz`.

</details>

<details><summary>C · Hint 3: almost the answer</summary>

```cpp
long long ell_padded_elements(const int* row_ptr, int num_rows) {
    int num_elem = 0;
    for (int row = 0; row < num_rows; row++)
        num_elem = std::max(num_elem, row_ptr[row + 1] - row_ptr[row]);
    return (long long)num_rows * num_elem;
}
long long csr_words(int num_rows, long long nnz) { return 2 * nnz + num_rows + 1; }
long long ell_words(int num_rows, int num_elem) { return 2LL * num_rows * num_elem; }
long long coo_words(long long nnz)              { return 3 * nnz; }
```

</details>

## Common mistakes

| Symptom | Cause |
|---|---|
| A: `mismatch at y[1]: expected 0.000000, got -nan` and nothing else | `y[row] = dot;` sits **inside** the `for` loop (a brace slip when copying the slide). The empty row 1 never enters the loop, so it never writes `y`. Move the line after the loop's `}`. |
| A or B2: every `y` is `-nan` | `y[row] = dot;` is still missing |
| A: every `y` is `0` | `row_start` / `row_end` are still 0, so the loop never runs |
| B1: `returned num_elem = 0, expected 3 (the longest row)` | STEP 1 loop is still empty |
| B1: `ell_data has 0 and ell_col_index has 0 elements, ...` | forgot the two `assign` calls (STEP 2) |
| B1: `ell_data[1] (row 1, slot 0, padding): expected 0, got 1` | row-major layout `row * num_elem + i` instead of column-major `row + i * num_rows` |
| B1: `ell_col_index[...] (..., padding) = -1 is not a valid column (use 0)` | padding column must be a valid index into `x`, because the kernel reads `x[col_index[...]]` for padding slots too |
| B2: `mismatch at y[0]: expected 6.000000, got 7.000000` | kernel indexes row-major (`row * num_elem + i`) |
| C: `ell_words(1000000 rows, num_elem 2000) ...: expected 4000000000, got -294967296` | `int` overflow: multiply as `2LL * num_rows * num_elem` |

## Check yourself (exam style)

1. For the lecture's 4×4 example, how many 4-byte words do CSR, ELL and COO need? Which is smallest?
   <details><summary>Answer</summary>nnz = 7, 4 rows, num_elem = 3. CSR: 2·7 + 4 + 1 = 19. ELL: 2·4·3 = 24 (5 of the 12 slots are padding). COO: 3·7 = 21. CSR is the smallest here.</details>
2. The lecture's 1000×1000 matrix has 10 nonzeros per row, except one row with 200. How many slots does ELL store, what fraction is padding, and what happens to the run time of the warps?
   <details><summary>Answer</summary>nnz = 999·10 + 200 = 10,190. Every row is padded to 200: 1000·200 = 200,000 slots, so about 95% is padding (19.6× nnz). ELL needs 400,000 words, CSR 2·10,190 + 1001 = 21,381. Every ELL warp runs 200 iterations. With CSR only the one warp that holds the long row runs long. The `[INFO]` line (b) shows the same effect on a bigger matrix (one row of 200, ~10 elsewhere): ELL reads ~20× more slots and was about 9× slower than CSR on the RTX 4070.</details>
3. Run `SpMV_CSR` on the lecture example with 4 threads in one warp. How many loop iterations does each thread run, and how many does the warp take? Which `data` elements are read in iteration 0?
   <details><summary>Answer</summary>Threads 0–3 run 2, 0, 3, 2 iterations (the row lengths). The warp takes 3 iterations: thread 1 idles the whole time, threads 0 and 3 idle in the last one. This is the **control divergence** of CSR. In iteration 0 the threads read `data[0]`, nothing, `data[2]`, `data[5]`: not adjacent, so the loads are not coalesced. This is the **memory divergence** of CSR.</details>
4. Why is the ELL table stored column-major ("transposed")? Which `data` indices do threads 0–3 read in iteration 1, for column-major and for row-major storage?
   <details><summary>Answer</summary>In iteration `i`, thread `row` reads `data[row + i*num_rows]`. For `i = 1` that is 4, 5, 6, 7: consecutive, so a warp's 32 loads combine into few memory transactions (coalesced). Row-major (`row*num_elem + i`) would give 1, 4, 7, 10, a stride of `num_elem`, which is not coalesced. Both `data` and `col_index` are padded and transposed.</details>
5. When is ELL a good choice, when is it bad, and what can you do in the bad case?
   <details><summary>Answer</summary>Good when row lengths are similar: little padding, every thread runs the same number of iterations (no control divergence), and the reads are coalesced. In `[INFO]` (a) (8–12 per row, 1.2× padding) ELL was a little faster than CSR (about 1.2×). Bad when a few rows are much longer than the others: the padding grows to `num_rows × longest row`, and every warp runs as long as the longest row. Fixes from the lecture: the **hybrid ELL + COO** format (ELL for the typical part of every row, COO for the extra entries of long rows), ELLPACK-R (store each row's length), or simply staying with CSR.</details>
6. ELL removes control divergence. Does that make SpMV compute-bound?
   <details><summary>Answer</summary>No. Each nonzero needs a 4-byte value, a 4-byte column index and a 4-byte `x` element for only 2 FLOPs (multiply and add), so at most about 2/12 ≈ 0.17 FLOP per byte. There is almost no data reuse: SpMV stays memory-bound ("little input data reuse → low arithmetic intensity" on the lecture's "Challenges" slide). That is why the formats try to cut bytes and improve coalescing.</details>
