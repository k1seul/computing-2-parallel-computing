# ex14 — SpMV with COO and JDS: atomics, sorting rows, transposed JDS  ★★☆ (Part C ★★★)

**Lecture:** *Parallel Patterns (Sparse Matrix Computations)*, slides "Coordinate (COO) format" → "A Sequential SpMV/COO Implementation" → "COO Kernel Design (Accumulating into Output)" → "JDS Kernel Design for Load Balancing" → "CSR to JDS Conversion" → "Parallel SpMV/JDS Kernel" → "JDS vs. CSR Control/Memory Divergence" → "JDS Format with Transposed Layout" → "When to Use What?" (textbook: PMPP chapter 14).
**Do first:** [ex13_spmv_csr_ell](../ex13_spmv_csr_ell/README.md) (CSR and ELL). **Optional warm-up:** midterm [ex10_histogram](../../../../midterm/cuda-practice/exercises/ex10_histogram/README.md) (atomics).

## What you will learn

- How COO stores every nonzero as (row, column, value), and why **one thread per nonzero** needs `atomicAdd` and a zeroed `y`.
- How JDS **sorts the rows by length** (longest first) to reduce control divergence, and how `jds_row_index` undoes the permutation.
- Why plain JDS still has memory divergence, and how the **transposed** JDS layout makes the loads coalesced without ELL's padding.
- Which format to pick for which matrix (the lecture's "When to Use What?" slides).

## The picture

The lecture's running example, `A = [[3,0,1,0],[0,0,0,0],[0,2,4,1],[1,0,0,1]]`, `x = {1,2,3,4}`, `y = {6,0,20,5}`.

**COO**: the CSR `data` and `col_index`, plus a row number per nonzero. One thread per nonzero:

```
thread i  :  0  1  2  3  4  5  6
data      :  3  1  2  4  1  1  1
col_index :  0  2  1  2  3  0  3
row_index :  0  0  2  2  2  3  3
             \__/  \_____/  \__/
             y[0]   y[2]    y[3]     threads 2, 3, 4 all add into y[2] -> atomicAdd
```

**JDS**: sort the rows by length, longest first (stable, so row 0 stays before row 3), then store them like CSR:

```
sorted row | original row | nonzeros (value:column)
     0     |      2       | 2:1  4:2  1:3
     1     |      0       | 3:0  1:2
     2     |      3       | 1:0  1:3
     3     |      1       | (empty)

jds_row_index = { 2, 0, 3, 1 }          jds_row_ptr = { 0, 3, 5, 7, 7 }
data          = { 2, 4, 1,  3, 1,  1, 1 }
col_index     = { 1, 2, 3,  0, 2,  0, 3 }
thread row computes sorted row `row` and writes y[jds_row_index[row]]
```

**Transposed JDS**: store the sorted table column by column (no padding, the columns just get shorter):

```
               col 0   col 1   col 2
sorted row 0:    2       4       1
sorted row 1:    3       1
sorted row 2:    1       1
sorted row 3:   (empty)

data          = { 2, 3, 1 | 4, 1, 1 | 1 }
col_index     = { 1, 0, 0 | 2, 2, 3 | 3 }
jds_t_col_ptr = { 0,        3,        6,  7 }

iteration i: thread row reads data[jds_t_col_ptr[i] + row]
i = 0: threads 0, 1, 2 read data[0], data[1], data[2] (coalesced); thread 3: 0 + 3 >= jds_t_col_ptr[1] -> stop
```

## Tasks

| Part | Write | Test line |
|---|---|---|
| A1 | `csr_to_coo` (2 lines) | `A1: csr_to_coo` |
| A2 | `SpMV_COO` (1 line) and `launch_spmv_coo` (2 lines) | `A2: SpMV_COO + launch_spmv_coo` |
| B1 | `csr_to_jds`: comparator, prefix sum, copy (4 lines) | `B1: csr_to_jds` |
| B2 | `SpMV_JDS` (4 lines) | `B2: SpMV_JDS` |
| C1 ★★★ | `jds_transpose`: count, column pointer, scatter (4 lines) | `C1: jds_transpose` |
| C2 ★★★ | `SpMV_JDS_T` (4 lines) | `C2: SpMV_JDS_T` |

```bash
./check.sh 14        # build + test
./check.sh -m 14     # also run memcheck (out-of-bounds reads, e.g. a missing break in C2)
./check.sh -s 14     # run the reference solution instead
```

The parts are independent. The kernels (A2, B2, C2) are tested with the checker's own converted arrays, and C1 gets the checker's JDS arrays as input.

The test fills `y` with NaN bytes before every launch, so a row you never write shows up as `nan`. Test matrices: the lecture 4×4 example, 1 row, 257 rows, the lecture's 1000×1000 "one row with 200", 2000 rows that are ~70% empty, 100 rows with no nonzeros at all, a 600×600 lower triangle, 20,000 rows with skewed lengths, and 100,003 rows.

**Slide bugs.** The "Parallel SpMV/JDS Kernel" slide declares `int jds_row_index` (it must be a pointer, `int *jds_row_index`), and the JDS slides label `jds_row_ptr[4]` although it has `num_rows + 1 = 5` entries. The stub already has the corrected signature.

## Hints

Open one hint at a time. Try to write code after each one before you open the next.

### Part A

<details><summary>A · Hint 1: the idea</summary>

A1: COO keeps CSR's `data` and `col_index` unchanged and adds `row_index`: for every nonzero, the row it belongs to. All nonzeros between `row_ptr[row]` and `row_ptr[row+1]` get the value `row`.

A2: thread `i` handles nonzero `i`. It computes one product `data[i] * x[col_index[i]]` and adds it into `y[row_index[i]]`. Several threads add into the same `y` element at the same time (three threads for row 2), so a plain `+=` loses updates: use `atomicAdd`. Because the kernel only adds, `y` must be 0 before it starts. Launch one thread per **nonzero**, not per row.

</details>

<details><summary>A · Hint 2: the steps</summary>

1. A1: `row_index.assign(row_ptr[num_rows], 0);` then, in the loop, `row_index[elem] = row;`
2. A2 kernel: `atomicAdd(&y[row_index[i]], data[i] * x[col_index[i]]);` (the `if (i < num_elem)` is already there).
3. A2 wrapper: `cudaMemset(d_y, 0, num_rows * sizeof(float));` (a byte value of 0 is the float 0.0f).
4. A2 wrapper: `blocks = (num_elem + threads - 1) / threads;`

</details>

<details><summary>A · Hint 3: almost the answer</summary>

```cpp
void csr_to_coo(int num_rows, const std::vector<int>& row_ptr, std::vector<int>& row_index) {
    row_index.assign(row_ptr[num_rows], 0);
    for (int row = 0; row < num_rows; row++)
        for (int elem = row_ptr[row]; elem < row_ptr[row + 1]; elem++)
            row_index[elem] = row;
}

// kernel body
int i = blockDim.x * blockIdx.x + threadIdx.x;
if (i < num_elem) {
    atomicAdd(&y[row_index[i]], data[i] * x[col_index[i]]);
}

// wrapper
cudaMemset(d_y, 0, num_rows * sizeof(float));
int threads = 256;
int blocks = (num_elem + threads - 1) / threads;
if (threads == 0 || blocks == 0) return;
SpMV_COO<<<blocks, threads>>>(num_elem, d_data, d_col_index, d_row_index, d_x, d_y);
```

</details>

### Part B1

<details><summary>B1 · Hint 1: the idea</summary>

`jds_row_index` starts as `0, 1, ..., num_rows-1`. Sorting it with "longer row first" gives the new order of the rows: entry `r` says which original row is now in position `r`. `std::stable_sort` keeps rows of equal length in their original order, which is what gives `{2, 0, 3, 1}` (row 0 before row 3).

After that, JDS is just CSR for the reordered rows: `jds_row_ptr` is the running sum of the sorted row lengths, and each row's nonzeros are copied, unchanged, to their new start.

</details>

<details><summary>B1 · Hint 2: the steps</summary>

1. Comparator: `return row_len(a) > row_len(b);` (`>` means longest first. `>=` is not a valid comparator).
2. Prefix sum: `jds_row_ptr[r + 1] = jds_row_ptr[r] + row_len(jds_row_index[r]);`
3. Copy: `jds_data[dst + i] = data[src + i];` and the same for `col_index`.

Check with the example: lengths in sorted order are 3, 2, 2, 0, so `jds_row_ptr = {0, 3, 5, 7, 7}`.

</details>

<details><summary>B1 · Hint 3: almost the answer</summary>

```cpp
std::stable_sort(jds_row_index.begin(), jds_row_index.end(),
                 [&](int a, int b) { return row_len(a) > row_len(b); });

jds_row_ptr.assign(num_rows + 1, 0);
for (int r = 0; r < num_rows; r++)
    jds_row_ptr[r + 1] = jds_row_ptr[r] + row_len(jds_row_index[r]);

for (int r = 0; r < num_rows; r++) {
    int src = row_ptr[jds_row_index[r]];
    int dst = jds_row_ptr[r];
    int len = row_len(jds_row_index[r]);
    for (int i = 0; i < len; i++) {
        jds_data[dst + i] = data[src + i];
        jds_col_index[dst + i] = col_index[src + i];
    }
}
```

</details>

### Part B2

<details><summary>B2 · Hint 1: the idea</summary>

It is the CSR kernel from ex13 with `jds_row_ptr` in place of `row_ptr`. The only new thing is the last line: thread `row` computed **sorted** row `row`, which is original row `jds_row_index[row]`, so that is where the result goes.

</details>

<details><summary>B2 · Hint 2: the steps</summary>

1. `row_start = jds_row_ptr[row]; row_end = jds_row_ptr[row + 1];`
2. Loop body: `dot += data[elem] * x[col_index[elem]];`
3. After the loop: `y[jds_row_index[row]] = dot;`

</details>

<details><summary>B2 · Hint 3: almost the answer</summary>

```cpp
int row = blockDim.x * blockIdx.x + threadIdx.x;
if (row < num_rows) {
    float dot = 0;
    int row_start = jds_row_ptr[row];
    int row_end = jds_row_ptr[row + 1];
    for (int elem = row_start; elem < row_end; elem++) {
        dot += data[elem] * x[col_index[elem]];
    }
    y[jds_row_index[row]] = dot;   // after the loop: the empty row writes 0
}
```

</details>

### Part C1

<details><summary>C1 · Hint 1: the idea</summary>

Column `i` of the sorted table holds element `i` of every row that has more than `i` elements. Because the rows are sorted longest first, those rows are exactly sorted rows `0, 1, ..., count_i - 1`, with no gaps. So column `i` starts at `jds_t_col_ptr[i]` and element `i` of sorted row `r` sits at `jds_t_col_ptr[i] + r`.

`jds_t_col_ptr` is a running sum of the column lengths `count_i`, like `row_ptr` is a running sum of row lengths.

</details>

<details><summary>C1 · Hint 2: the steps</summary>

1. STEP 2, inner loop: `if (len > i) count++;`
2. STEP 2, after the inner loop: `jds_t_col_ptr[i + 1] = jds_t_col_ptr[i] + count;`
3. STEP 3: `jds_t_data[jds_t_col_ptr[i] + r] = jds_data[jds_row_ptr[r] + i];` and the same for `col_index`.

Check with the example: rows longer than 0, 1, 2 are 3, 3, 1, so `jds_t_col_ptr = {0, 3, 6, 7}`. Element 1 of sorted row 2 (value 1, column 3) goes to `3 + 2 = 5`.

</details>

<details><summary>C1 · Hint 3: almost the answer</summary>

```cpp
for (int i = 0; i < num_jdiag; i++) {
    int count = 0;
    for (int r = 0; r < num_rows; r++) {
        int len = jds_row_ptr[r + 1] - jds_row_ptr[r];
        if (len > i) count++;
    }
    jds_t_col_ptr[i + 1] = jds_t_col_ptr[i] + count;
}
...
for (int r = 0; r < num_rows; r++) {
    int len = jds_row_ptr[r + 1] - jds_row_ptr[r];
    for (int i = 0; i < len; i++) {
        jds_t_data[jds_t_col_ptr[i] + r] = jds_data[jds_row_ptr[r] + i];
        jds_t_col_index[jds_t_col_ptr[i] + r] = jds_col_index[jds_row_ptr[r] + i];
    }
}
return num_jdiag;
```

</details>

### Part C2

<details><summary>C2 · Hint 1: the idea</summary>

Thread `row` walks over the columns `i = 0, 1, ...` and takes element `i` of its sorted row from `jds_t_col_ptr[i] + row`. Neighbouring threads read neighbouring addresses: coalesced, like ELL. A row with only `i` elements has no entry in column `i`. You can see that because `jds_t_col_ptr[i] + row` has already reached the start of the next column. Rows are sorted, so it has no entry in any later column either: stop the loop.

</details>

<details><summary>C2 · Hint 2: the steps</summary>

1. `int elem = jds_t_col_ptr[i] + row;`
2. `if (elem >= jds_t_col_ptr[i + 1]) break;`
3. `dot += data[elem] * x[col_index[elem]];`
4. After the loop: `y[jds_row_index[row]] = dot;`

</details>

<details><summary>C2 · Hint 3: almost the answer</summary>

```cpp
int row = blockDim.x * blockIdx.x + threadIdx.x;
if (row < num_rows) {
    float dot = 0;
    for (int i = 0; i < num_jdiag; i++) {
        int elem = jds_t_col_ptr[i] + row;
        if (elem >= jds_t_col_ptr[i + 1]) break;
        dot += data[elem] * x[col_index[elem]];
    }
    y[jds_row_index[row]] = dot;
}
```

</details>

## Common mistakes

| Symptom | Cause |
|---|---|
| A1: `row_index has 0 elements, expected 7` | forgot `row_index.assign(row_ptr[num_rows], 0)` |
| A2: every `y` is `nan` or `-nan` | `y` was not zeroed (`cudaMemset` missing), so the kernel adds onto NaN |
| A2: `mismatch at y[0]: expected 6.000000, got 3.000000` | plain `y[...] += ...` instead of `atomicAdd`: threads of the same row overwrite each other |
| A2: the 4×4 case passes, `257 rows, 8..12 per row` fails with many `0.000000` | `blocks` computed from `num_rows`; COO needs one thread per **nonzero** (`num_elem`) |
| B1: `got jds_row_index = { 1, 0, 3, 2 }` | comparator uses `<` (shortest first) |
| B1: the 4×4 case passes, `300 rows, ~70% empty` has many wrong `jds_row_index` | `std::sort` instead of `std::stable_sort`: rows of equal length come out in a different order |
| B2: `mismatch at y[0]: expected 6.000000, got 20.000000` | wrote `y[row]` instead of `y[jds_row_index[row]]` (sorted row 0 is original row 2) |
| B2: only `y[1]` is `-nan` | `y[jds_row_index[row]] = dot;` is inside the `for` loop. The empty row never writes. |
| C1: `got data = { 2, 4, 1, 3, 1, 1, 1 }` | copied row by row (that is plain JDS); the position must be `jds_t_col_ptr[i] + r` |
| C2: `mismatch at y[1]: expected 0.000000, got 16.000000` | missing `break`: the empty row read elements of other rows from columns 0 and 1 |

## Check yourself (exam style)

1. The lecture's "When to Use What?" slides show five 40×40 matrices. Which format would you try first for each, and why? (a) every row has about 4 nonzeros, (b) same, but a few rows are much longer, (c) only 7 nonzeros in the whole matrix, most rows empty, (d) lower triangular, (e) only a few populated diagonals.
   <details><summary>Answer</summary>(a) CSR as the baseline. ELL (or sliced ELL) works well because padding is small and the row lengths balance the work. (b) Look beyond the average: plain ELL would pad every row to the longest one. CSR handles the long rows, or use hybrid ELL + COO, where COO holds the irregular tail. (c) COO: CSR needs `rows + 1` offsets even for empty rows, COO only `nnz` row indices. Remember to zero `y` and count the atomic cost. (d) Row lengths grow steadily, so grouping/sorting rows (JDS) gives warps rows of similar length. Weigh it against the permutation and the conversion. (e) DIA: it stores whole diagonals plus one offset per diagonal, with no column index per entry. ELL also fits, since all rows have similar length.</details>
2. For the lecture's 40×40 matrix with 7 nonzeros, how many 4-byte words do CSR and COO need? What about a 1,000,000-row matrix with the same 7 nonzeros?
   <details><summary>Answer</summary>CSR = 2·nnz + rows + 1. COO = 3·nnz. For 40 rows: CSR 14 + 41 = 55, COO 21. For 1,000,000 rows: CSR 14 + 1,000,001 = 1,000,015, while COO is still 21. The row pointers of empty rows cost CSR storage, and COO pays nothing for them.</details>
3. In `SpMV_COO` on the lecture example, which threads write `y[2]`? What goes wrong with `y[row_index[i]] += ...`, and why must `y` be zeroed first? What did the `[INFO]` timing show for COO on the triangular matrix?
   <details><summary>Answer</summary>Threads 2, 3 and 4 (`row_index` = 2). A plain `+=` is read, add, write. Overlapping threads read the same old value and the last write wins, so updates are lost (the test then shows e.g. `expected 20, got 4`). `atomicAdd` makes each read-modify-write indivisible. Every thread only adds its product, so the starting value must be 0. In `[INFO]` (a), COO took about 6–7 ms against about 0.6 ms for CSR on the RTX 4070. The nonzeros of a row are neighbours, so a warp's 32 atomics usually hit the same `y[row]` and are serialized (contention). This is the "atomic/reduction cost" from the slide.</details>
4. Eight rows have lengths `{1, 8, 1, 8, 1, 8, 1, 8}`. Take "warps" of 4 threads, one thread per row. How many loop iterations do the two warps take in total with CSR, and with JDS? What fraction of thread-iterations does useful work?
   <details><summary>Answer</summary>CSR: each warp contains an 8-row, so 8 + 8 = 16 warp-iterations, i.e. 64 thread slots for 4·8 + 4·1 = 36 useful iterations, which is 56%. JDS sorts to `{8,8,8,8 | 1,1,1,1}`: 8 + 1 = 9 warp-iterations, 36 slots, 100%. Sorting puts rows of similar length next to each other ("less control divergence, better thread utilization"). On the 4×4 example it changes nothing, because all 4 rows share one warp: still 3 iterations.</details>
5. In iteration 0, which `data` indices do threads 0–3 read in `SpMV_JDS`, and in `SpMV_JDS_T`? What does that mean for the measured times?
   <details><summary>Answer</summary>JDS: `jds_row_ptr = {0,3,5,7,7}`, so threads 0, 1, 2 read `data[0]`, `data[3]`, `data[5]` and thread 3 reads nothing. The addresses are not adjacent: sorting fixed control divergence but **not memory divergence**. JDS-T: `data[0]`, `data[1]`, `data[2]`, consecutive, so the load is coalesced. In `[INFO]` (b) (2^19 rows with skewed lengths in random order) the RTX 4070 gave about CSR 0.35 ms, JDS 0.46 ms, JDS-T 0.27 ms. Sorting alone did not pay off there, but sorting plus transposing was the fastest. On the 4096-row triangle the row kernels have only 4096 threads, too few to fill the GPU, and JDS-T was slower than CSR there (≈1.4 vs ≈0.6 ms). Measure, do not assume.</details>
6. The lecture's "Reduced Padding with Hybrid Format" slide keeps 2 ELL slots per row for the 4×4 example and moves the rest to COO. What goes into COO, and how many words does the hybrid need compared with pure ELL?
   <details><summary>Answer</summary>Only row 2 has a third element: COO holds `data {1}`, `col_index {3}`, `row_index {2}`. The ELL part has 4 rows · 2 slots: `data {3,*,2,1, 1,*,4,1}`. Words: ELL 2·4·2 = 16, plus COO 3·1 = 3, so 19, against 2·4·3 = 24 for pure ELL. On the GPU the ELL part runs as `SpMV_ELL`. The few COO entries are added afterwards, often in sequential host code, as the slide notes.</details>
