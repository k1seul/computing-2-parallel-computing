# ex11 — Scan inside one block: Kogge-Stone and Brent-Kung  ★★☆

**Lecture:** *Parallel Patterns (Scan)* (PMPP chapter 11), slides "Kogge-Stone Parallel Scan Algorithm" → "Kogge-Stone Kernel" → "Kogge-Stone Kernel?" → "Double Buffering" → "Work Efficiency Analysis" → "Reduction Step Kernel Code" → "Post Scan Step" → "Kogge-Stone vs. Brent-Kung".
**Optional warm-up:** midterm [ex09_reduction](../../../../midterm/cuda-practice/exercises/ex09_reduction/README.md) (the Brent-Kung reduction step is the same tree as a reduction).

## What you will learn

- What an **inclusive scan** computes, and how one block scans one **section** on its own (ex12 joins the sections).
- **Kogge-Stone**: `log n` steps, and why every step needs **two barriers** (or **two buffers**).
- **Brent-Kung**: a reduction tree up, a post-scan tree down, half as many threads, `O(n)` work.
- How to count the additions: `n log n − (n − 1)` for Kogge-Stone versus `2(n − 1) − log n` for Brent-Kung.
- How to spot the bugs in the lecture's kernels: an uninitialised `temp`, a missing barrier, missing `i < input_size` checks.

## The picture

**Kogge-Stone** on the lecture's array, one thread per element (`blockDim.x = 8`):

```
            j:   0   1   2   3   4   5   6   7
start      XY:   3   1   7   0   4   1   6   3
stride 1   XY:   3   4   8   7   4   5   7   9    threads 1..7 add XY[j-1]   (7 adds)
stride 2   XY:   3   4  11  11  12  12  11  14    threads 2..7 add XY[j-2]   (6 adds)
stride 4   XY:   3   4  11  11  15  16  22  25    threads 4..7 add XY[j-4]   (4 adds)
```

Why two barriers: at stride 1, thread 2 must read the **old** `XY[1] = 1` and get `7 + 1 = 8`. If thread 1 has already written `XY[1] = 4`, thread 2 gets `7 + 4 = 11`, which is wrong. So all threads read first (into a register `temp`), wait at a barrier, and only then write.

**Brent-Kung** on the same array, `SECTION_SIZE = 8`, 4 threads (two elements each):

```
              index:   0   1   2   3   4   5   6   7
start            T:    3   1   7   0   4   1   6   3
reduce stride 1  T:    3   4   7   7   4   5   6   9    index = 1,3,5,7 : T[index] += T[index-1]
reduce stride 2  T:    3   4   7  11   4   5   6  14    index = 3,7     : T[index] += T[index-2]
reduce stride 4  T:    3   4   7  11   4   5   6  25    index = 7       : the root, total = 25
post   stride 2  T:    3   4   7  11   4  16   6  25    index = 3       : T[5] += T[3]
post   stride 1  T:    3   4  11  11  15  16  22  25    index = 1,3,5   : T[2], T[4], T[6]
```

Kogge-Stone: 3 steps, 8 threads, 7 + 6 + 4 = **17** adds. Brent-Kung: 5 steps, 4 threads, (4 + 2 + 1) + (1 + 3) = **11** adds. A sequential loop needs 7.

## Tasks

| Part | Write | Test line |
|---|---|---|
| A | `KS_scan_kernel`: the load, the loop body (2 barriers), the guarded write | `A: KS_scan_kernel  (2 barriers per step, ...)` |
| B | `KS_scan_double_buffer_kernel`: load, 1 barrier, sum-or-copy, write | `B: KS_scan_double_buffer_kernel  (...)` |
| C | `BK_scan_kernel` and the two numbers in `launch_BK_scan` | `C: BK_scan_kernel + launch_BK_scan  (...)` |
| D | `ks_adds` and `bk_adds` (host loops that count additions) | `D: ks_adds + bk_adds  (...)` |

```bash
./check.sh 11        # build + test
./check.sh -r 11     # also run racecheck (catches a missing __syncthreads in A, B or C; ~20 s)
./check.sh -m 11     # also run memcheck
./check.sh -s 11     # run the reference solution instead
```

Parts A, B and C are independent. Part D copies the loops of Parts A and C, so do it last.
The test runs the lecture's example first, then many sizes (1, 31, 1000, 1025, 100003, 2^20, ...) with
`blockDim.x = 32, 256, 1024` for Kogge-Stone and 1024-element sections for Brent-Kung. Each section is
scanned on its own: element `i` only sums up to the start of its own section.

## Hints

Open one hint at a time. Try to write code after each one before you open the next.

### Part A

<details><summary>A · Hint 1: the idea</summary>

Thread `j` keeps "its" running sum in `XY[j]`. In the step with distance `stride`, it adds the value that is `stride` places to its left, if there is one (`j >= stride`). After the steps with stride 1, 2, 4, ..., `XY[j]` holds the sum of `X` from the start of the section up to element `j`.

The danger is that thread `j` reads `XY[j - stride]` while thread `j - stride` writes it in the same step. Split every step into a **read phase** and a **write phase** with a barrier between them. The value lives in a register (`temp`) between the two phases. A second barrier at the start of the step makes the previous step's writes visible.

Past the end of `X` there is no element: load `0.0f` so the tree still works, and do not write `Y[i]`.

</details>

<details><summary>A · Hint 2: the steps</summary>

1. `XY[j] = (i < input_size) ? X[i] : 0.0f;`
2. Inside the loop:
   - `__syncthreads();`
   - `float temp = 0.0f;` (the slide's `float temp;` is never initialised)
   - `if (j >= stride) temp = XY[j - stride];`
   - `__syncthreads();`
   - `XY[j] += temp;`
3. After the loop: `if (i < input_size) Y[i] = XY[j];`

All threads must reach every `__syncthreads()`, so do not put it inside the `if`, and do not `return` early.

</details>

<details><summary>A · Hint 3: almost the answer</summary>

```cpp
XY[j] = (i < input_size) ? X[i] : 0.0f;

for (unsigned int stride = 1; stride < blockDim.x; stride *= 2) {
    __syncthreads();
    float temp = 0.0f;
    if (j >= stride) temp = XY[j - stride];
    __syncthreads();
    XY[j] += temp;
}

if (i < input_size) Y[i] = XY[j];
```

No barrier is needed before the final write: thread `j` reads `XY[j]`, which only thread `j` wrote.

</details>

### Part B

<details><summary>B · Hint 1: the idea</summary>

The race in Part A comes from reading and writing the **same** array in one step. With two arrays the step reads only `source` and writes only `destination`, so nobody overwrites a value that someone else still needs. One barrier at the start of each step is enough: it guarantees that the previous step finished writing (the new `source`) and finished reading (the new `destination`).

Every thread must write `destination[j]` in every step, also the threads that do not add. Otherwise `destination[j]` keeps a value from two steps ago.

</details>

<details><summary>B · Hint 2: the steps</summary>

1. `source[j] = (i < input_size) ? X[i] : 0.0f;`
2. In the loop: `__syncthreads();`
3. `if (j >= stride) destination[j] = source[j] + source[j - stride]; else destination[j] = source[j];`
4. The swap is given.
5. After the loop the swap has just made `source` point to the newest data: `if (i < input_size) Y[i] = source[j];`

</details>

<details><summary>B · Hint 3: almost the answer</summary>

```cpp
source[j] = (i < input_size) ? X[i] : 0.0f;

for (unsigned int stride = 1; stride < blockDim.x; stride *= 2) {
    __syncthreads();
    if (j >= stride)
        destination[j] = source[j] + source[j - stride];
    else
        destination[j] = source[j];

    float *temp = destination;   // given
    destination = source;
    source = temp;
}

if (i < input_size) Y[i] = source[j];
```

The slide says "write destination contents". That is true only if you do **not** swap after the last step. Here we always swap, so the result is in `source`.

</details>

### Part C

<details><summary>C · Hint 1: the idea</summary>

A block of 512 threads scans 1024 elements, so every thread loads two elements and writes two results. The two elements are half a section apart (`t` and `t + blockDim.x`), so the threads of a warp touch consecutive addresses in each load.

The **reduction step** builds partial sums up a tree: at stride `s`, the element at the right end of every block of `2s` elements adds the element `s` to its left. At the end `T[1023]` holds the sum of the whole section. The **post-scan step** walks back down and pushes each partial sum into the middle of the gap where it is still missing (`T[index + stride] += T[index]`).

The lecture's reduction loop bound `stride <= blockDim.x` is **correct** here: `blockDim.x = SECTION_SIZE / 2`, so the last stride is 512 and thread 0 does the root addition `T[1023] += T[511]`. With `<` the root is skipped, and nobody fixes `T[1023]` later.

</details>

<details><summary>C · Hint 2: the steps</summary>

1. Load: `T[threadIdx.x] = (i < input_size) ? X[i] : 0.0f;` and the same for `i + blockDim.x` into `T[threadIdx.x + blockDim.x]`.
2. Reduction loop body (after the given barrier): `int index = (threadIdx.x + 1) * 2 * stride - 1;` then `if (index < SECTION_SIZE) T[index] += T[index - stride];`
3. Post-scan loop body: `int index = (threadIdx.x + 1) * stride * 2 - 1;` then `if (index + stride < SECTION_SIZE) T[index + stride] += T[index];`
4. `__syncthreads();` then write `Y[i]` and `Y[i + blockDim.x]`, each only if its index is `< input_size`.
5. `launch_BK_scan`: `threads = SECTION_SIZE / 2`, `blocks = (input_size + SECTION_SIZE - 1) / SECTION_SIZE`.

</details>

<details><summary>C · Hint 3: almost the answer</summary>

```cpp
T[threadIdx.x] = (i < input_size) ? X[i] : 0.0f;
T[threadIdx.x + blockDim.x] = (i + blockDim.x < input_size) ? X[i + blockDim.x] : 0.0f;

for (unsigned int stride = 1; stride <= blockDim.x; stride *= 2) {
    __syncthreads();
    int index = (threadIdx.x + 1) * 2 * stride - 1;
    if (index < SECTION_SIZE) T[index] += T[index - stride];
}

for (int stride = SECTION_SIZE / 4; stride > 0; stride /= 2) {
    __syncthreads();
    int index = (threadIdx.x + 1) * stride * 2 - 1;
    if (index + stride < SECTION_SIZE) T[index + stride] += T[index];
}

__syncthreads();
if (i < input_size) Y[i] = T[threadIdx.x];
if (i + blockDim.x < input_size) Y[i + blockDim.x] = T[threadIdx.x + blockDim.x];
```

```cpp
int threads = SECTION_SIZE / 2;
int blocks = (input_size + SECTION_SIZE - 1) / SECTION_SIZE;
```

</details>

### Part D

<details><summary>D · Hint 1: the idea</summary>

The GPU runs the loop body once per thread. On the CPU, write the same loop and put an inner loop "for every thread" inside it. Wherever the kernel has `if (condition) ... += ...`, write `if (condition) adds++;`. Use the kernel's own loop bounds with `blockDim.x` and `SECTION_SIZE` replaced by the numbers for one section of `n` elements.

</details>

<details><summary>D · Hint 2: the steps</summary>

1. `ks_adds`: `for (int stride = 1; stride < n; stride *= 2)`, inside `for (int j = 0; j < n; j++)`, count `j >= stride`.
2. `bk_adds`, reduction: `for (int stride = 1; stride <= threads; stride *= 2)`, inside `for (int t = 0; t < threads; t++)`, `index = (t + 1) * 2 * stride - 1`, count `index < n`.
3. `bk_adds`, post-scan: `for (int stride = n / 4; stride > 0; stride /= 2)`, same inner loop, `index = (t + 1) * stride * 2 - 1`, count `index + stride < n`.
4. Check by hand: `n = 8` gives 17 and 11.

</details>

<details><summary>D · Hint 3: almost the answer</summary>

```cpp
long ks_adds(int n) {
    long adds = 0;
    for (int stride = 1; stride < n; stride *= 2)
        for (int j = 0; j < n; j++)
            if (j >= stride) adds++;
    return adds;
}

long bk_adds(int n) {
    long adds = 0;
    int threads = n / 2;
    for (int stride = 1; stride <= threads; stride *= 2)
        for (int t = 0; t < threads; t++) {
            int index = (t + 1) * 2 * stride - 1;
            if (index < n) adds++;
        }
    for (int stride = n / 4; stride > 0; stride /= 2)
        for (int t = 0; t < threads; t++) {
            int index = (t + 1) * stride * 2 - 1;
            if (index + stride < n) adds++;
        }
    return adds;
}
```

</details>

## Common mistakes

| Symptom | Cause |
|---|---|
| Every value is `-nan` | `Y` is never written. The test fills `Y` with `0xFF` bytes, which is NaN. |
| A: huge or random values such as `-1.98027e+11` | `float temp;` without `= 0.0f` (the bug on the slide "Kogge-Stone Kernel"). The garbage depends on the compiler, so this can even pass by luck: always initialise. |
| A: the lecture example passes, then values too large at `input_size = 100003, blockDim.x = 256` (or a racecheck report) | no second barrier between the read and the write (the slide "Kogge-Stone Kernel?") |
| `out-of-bounds write: Y[1] was modified (only 1 elements are valid)` | the final write has no `i < input_size` check |
| B: got `[ 1 4 8 7 15 13 20 25 ]` | threads with `j < stride` do not copy `destination[j] = source[j]` |
| B: got `[ 3 4 11 11 12 12 11 14 ]` (the stride-2 row) | wrote `Y` from `destination` after the loop. After the last swap the newest data is in `source`. |
| C: only `mismatch at [1023]` (the last element of each section) | reduction loop with `stride < blockDim.x`: the root step is skipped |
| C: wrong values in the middle, for example `[ 3 4 7 11 4 16 6 25 ]`, or a racecheck report | no `__syncthreads()` after the post-scan loop |
| C: `an illegal memory access was encountered` | `launch_BK_scan` uses `SECTION_SIZE` threads: `T[threadIdx.x + blockDim.x]` then runs past the end of `T` |
| C: correct up to 511, then `mismatch at [512]` (values restart from 0) | `i` is missing the factor 2: block `b` starts at `2 * b * blockDim.x = b * SECTION_SIZE` |
| D: counts too large | you count every thread instead of only the ones whose `if` is true |

## Check yourself (exam style)

1. Run Kogge-Stone by hand on `[3, 1, 7, 0, 4, 1, 6, 3]`. Write `XY` after each step and count the additions. Then explain what goes wrong in the slide "Kogge-Stone Kernel?" if thread 1 runs before thread 2 at stride 1.
   <details><summary>Answer</summary>Stride 1: `[3 4 8 7 4 5 7 9]`, stride 2: `[3 4 11 11 12 12 11 14]`, stride 4: `[3 4 11 11 15 16 22 25]`. Adds: 7 + 6 + 4 = 17 (the sequential loop needs 7). Without the second barrier, thread 1 may write `XY[1] = 3 + 1 = 4` before thread 2 reads `XY[1]`. Thread 2 then computes `7 + 4 = 11` instead of `7 + 1 = 8`, so `x0` is counted twice. Threads in different warps run in any order, and since Volta (CC 7.0) even threads of one warp are not guaranteed to run in lockstep, so this can happen anywhere.</details>
2. The lecture's bread example: 100 inches of bread, 10 people want `[3 5 2 7 28 4 3 0 8 1]` inches. Give the inclusive scan, the bread left over, and where the cuts for person 5 (28 inches) are.
   <details><summary>Answer</summary>Inclusive scan `[3 8 10 17 45 49 52 52 60 61]`, so 61 inches are used and 100 − 61 = 39 are left. Person 5's piece goes from inch 17 (the previous inclusive value, i.e. the exclusive scan) to inch 45. Every person can cut at once, because the scan tells everyone where their piece starts.</details>
3. One section of `n = 1024` elements. Compare Kogge-Stone and Brent-Kung: number of steps (barrier phases), number of threads, number of additions.
   <details><summary>Answer</summary>Kogge-Stone: log2(1024) = 10 steps, 1024 threads, 1024 · 10 − 1023 = 9217 adds. Brent-Kung: 10 reduction steps + 9 post-scan steps = 19 steps (the lecture rounds this to 2 log n), 512 threads, 2 · 1023 − 10 = 2036 adds. Sequential: 1023 adds. Brent-Kung does about 4.5× less work, with half the threads but twice the steps.</details>
4. Brent-Kung does far fewer additions. Why does the lecture say Kogge-Stone is still more popular inside a block?
   <details><summary>Answer</summary>Inside a block `n ≤ 1024`, so the extra factor is at most log n = 10. Kogge-Stone needs half as many steps, so fewer barriers and a shorter latency. Brent-Kung's threads still run every step (compute `index`, test the `if`, wait at the barrier) even when they have nothing to add: n/2 threads × 2 log n steps = n log n thread-steps, the same as Kogge-Stone ("similar efficiency on a GPU"). Measure before you believe it: in this exercise's `[INFO]` line on an RTX 4070, Brent-Kung with 512 threads (about 0.39 ms) beat Kogge-Stone with 1024 threads (about 0.6 ms) on 2^24 elements, but Kogge-Stone with 256-element sections (about 0.32 ms) was almost as fast as a plain copy (about 0.29 ms). The block size mattered as much as the algorithm.</details>
5. The lecture says Kogge-Stone's log n factor "hurts: 20x for 1,000,000 elements". Check this with `n = 2^20`, and derive the slide's count n · log n − (n − 1).
   <details><summary>Answer</summary>log2(2^20) = 20. Kogge-Stone: 2^20 · 20 − (2^20 − 1) = 19,922,945 adds. Sequential: 2^20 − 1 = 1,048,575. Ratio ≈ 19, i.e. about 20×. Brent-Kung: 2 · (2^20 − 1) − 20 = 2,097,130, about 2×. Derivation: the log n steps do (n − 1) + (n − 2) + (n − 4) + ... + (n − n/2) adds = n · log n − (1 + 2 + ... + n/2) = n · log n − (n − 1). For n = 8: 7 + 6 + 4 = 17 = 24 − 7. Keep the parentheses: n · log n − n − 1 would give 15.</details>
6. In the Brent-Kung reduction step the slide uses `for (stride = 1; stride <= blockDim.x; stride *= 2)` with `SECTION_SIZE = 2 * blockDim.x`. Is the bound right? Which threads are active in the first and the last step for `SECTION_SIZE = 1024`?
   <details><summary>Answer</summary>Yes. stride = 1, 2, ..., 512 = blockDim.x gives log2(1024) = 10 steps. In the first step all 512 threads are active (`index = 1, 3, ..., 1023`). In the last step only thread 0 is active (`index = 1023`, the root: `T[1023] += T[511]`). With `<` the root step is missing and `T[1023]` stays wrong, because the post-scan step starts at stride `SECTION_SIZE/4` and never writes `T[SECTION_SIZE − 1]`.</details>
