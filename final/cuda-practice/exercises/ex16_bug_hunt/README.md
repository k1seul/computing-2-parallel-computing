# ex16 — Bug hunt: bugs from the final-exam lectures  ★★☆

**Lectures:** *Parallel Patterns (Scan)*, slides "Kogge-Stone Kernel" → "Kogge-Stone Kernel?" → "Double Buffering"; *Parallel Patterns (Reduction)*, slides "Reduction #3: Non-Divergent Reduction" → "Unroll the Last Warp" (Option 1 / Option 2); *Parallel Patterns (Sparse Matrix Computations)*, slides "A Parallel SpMV/CSR Kernel" → "COO Kernel Design (Accumulating into Output)"; *Thread Execution Efficiency 1*, slides "Stream Semantics" → "An Explicit Dependency Between Streams".
**Warm-up:** the midterm [ex11_bug_hunt](../../../../midterm/cuda-practice/exercises/ex11_bug_hunt/README.md) (bounds checks, index formula, missing barriers, atomics, host code). The bugs here are different. Bugs 1–3 are copied from lecture slides (the slides really contain them), bug 4 is the slide's own "potentially unsafe" Option 1, and bugs 5–7 are mistakes the lectures warn about (5, 7) or a common copying slip (6).

## What you will learn

- To read the lecture kernels critically: two slides in the scan lecture and one in the reduction lecture have a real bug.
- Why Kogge-Stone needs **two** barriers per step, and why "Option 1" of the last-warp unroll is unsafe on modern GPUs.
- When SpMV needs **atomics** (COO) and when it does not (CSR), and that every output row must be written.
- That two streams have **no ordering** unless you add an event (`cudaEventRecord` + `cudaStreamWaitEvent`).
- Which tool finds which bug: the test, `memcheck`, or `racecheck`. A clean sanitizer run does not mean the code is correct.

## The picture

The Kogge-Stone race (bug 2), with the lecture's input `[3 1 7 0 4 1 6 3]` and `stride = 1`:

```
 XY before:   3   1   7   0   4   1   6   3
              t0  t1  t2  ...
 t1 does XY[1] += XY[0]   ->  XY[1] becomes 1 + 3 = 4
 t2 does XY[2] += XY[1]   ->  should read the OLD XY[1] = 1   -> 7 + 1 = 8
                              if t1 was faster, reads NEW 4   -> 7 + 4 = 11  (wrong)
```

Inside one warp the 32 lanes usually read before they write, so this often works. Between warps there is no order: thread 32 reads `XY[31]` while thread 31 (another warp) may already have written it. That is why the slide "Kogge-Stone Parallel Scan Algorithm" says *each iteration requires two barriers*: one before reading ("input is in place"), one before writing ("previous output has been consumed").

The COO race (bug 5), with the lecture's 4x4 matrix and `x = [1 2 3 4]`:

```
 row_index = { 0, 0, 2, 2, 2, 3, 3 }     thread 0 and thread 1 both do  y[0] += ...
 data      = { 3, 1, 2, 4, 1, 1, 1 }     expected y[0] = 3*1 + 1*3 = 6
 col_index = { 0, 2, 1, 2, 3, 0, 3 }     both read y[0] = 0, one write wins: y[0] = 3
```

## Tasks

Each function has exactly one bug. Fix it with a small change. Don't change signatures, block sizes or launches.

| Bug | Function | Lecture slide | Test line |
|---|---|---|---|
| 1 | `ks_scan_two_barriers` | Scan: "Kogge-Stone Kernel" | `bug 1: ks_scan_two_barriers ...` |
| 2 | `ks_scan_one_barrier` | Scan: "Kogge-Stone Kernel?" | `bug 2: ks_scan_one_barrier ...` |
| 3 | `reduce_nondivergent` | Reduction: "Reduction #3: Non-Divergent Reduction" | `bug 3: reduce_nondivergent ...` |
| 4 | `reduce_unrolled` | Reduction: "Unroll the Last Warp" (Option 1) | `bug 4: reduce_unrolled ...` |
| 5 | `spmv_coo` | Sparse: "COO Kernel Design (Accumulating into Output)" | `bug 5: spmv_coo ...` |
| 6 | `spmv_csr` | Sparse: based on "A Parallel SpMV/CSR Kernel" (the slide is correct; this is a copying slip) | `bug 6: spmv_csr ...` |
| 7 | `square_and_download` (host) | TEE 1: "Stream Semantics", "An Explicit Dependency Between Streams" | `bug 7: square_and_download ...` |

```bash
./check.sh 16        # build + test: every bug has its own PASS/FAIL line
./check.sh -r 16     # racecheck: names the exact line of bugs 2 and 4
./check.sh -m 16     # memcheck: see the table below (it is silent for all seven!)
./check.sh -s 16     # run the reference solution instead
```

### Which tool finds it

| Bug | Test output | memcheck (`-m`) | racecheck (`-r`) |
|---|---|---|---|
| 1 uninitialised `temp` | yes: odd values (`expected 1, got 0.999935`) or huge ones (`got 5.4e+21`) | no | no |
| 2 one barrier | yes (the big case, many warps) | no | **yes, Error**: race between read and write on the `XY[j] += XY[j - stride]` line |
| 3 `stride <= blockDim.x` | yes: every block sum is 1000 too big (`expected 946, got 1946`) | **no** (see note) | no |
| 4 Option 1 unroll | yes: block sums far too small (`expected 946, got 115`) | no | **yes, Warning**: race inside the unrolled `if (t < 32)` block (a warning also fails `check.sh`) |
| 5 COO without atomics | yes: `expected 6, got 3` | no | no: racecheck only checks **shared** memory, `y` is global |
| 6 store inside the loop | yes: `got -nan` for empty rows | no | no |
| 7 copy in another stream | yes: `got -nan` for every element | no | no: the sanitizers do not check stream order |

Notes:

- Bug 1: nvcc itself warns about it, but `check.sh` hides compiler warnings when the build succeeds. To see it, compile by hand:
  `nvcc -O2 -arch=native -Icommon exercises/ex16_bug_hunt/test.cu -o /tmp/t16` (run in the `cuda-practice` folder) prints `warning #549-D: variable "temp" is used before its value is set`. Read compiler warnings: this one is the whole bug.
- Bug 3: the bad read is `partialSum[256]`, only 4 bytes past the array. It is still inside the block's shared-memory allocation, so memcheck cannot see it (on this GPU memcheck only reported shared reads about 1 KB past the end). The value it reads is whatever an earlier kernel left there. The test first fills shared memory with `1000.0f`, so the sum is visibly wrong every time.
- With `-m`, `check.sh` prints "memcheck reported errors" whenever the test fails, even if memcheck itself found nothing. Look at the `ERROR SUMMARY: 0 errors` line.

## Hints

Open one hint at a time. Try to fix the bug after each one before you open the next.

### Bug 1 — `ks_scan_two_barriers`

<details><summary>1 · Hint 1: the symptom</summary>

Almost every element is wrong, also the very first element of a section. Some values are slightly off (`0.999935` instead of `1`), some are huge (`5.4e+21`), and they change between runs. The input is small integers, so a correct scan can only produce integers. Huge or non-integer values mean the kernel adds **garbage**, not a wrong neighbour.

</details>

<details><summary>1 · Hint 2: where to look</summary>

Follow one variable through one iteration for thread `j = 0` (which has no partner, because `j < stride`). What value does `temp` have when `XY[j] += temp;` runs? Where is `temp` given a value for the first time?

</details>

<details><summary>1 · Hint 3: the fix</summary>

`float temp;` is never initialised, and `temp += ...` adds to that garbage. Threads with `j < stride` add the garbage straight into `XY[j]`. This is the bug on the lecture slide "Kogge-Stone Kernel".

```cpp
float temp = 0.0f;
if (j >= (int)stride) temp += XY[j - stride];
```

(We already fixed two other problems of that slide for you: `XY[j]` is set to 0 for `i >= input_size`, and the final `Y[i] = XY[j]` has an `i < input_size` check.)

</details>

### Bug 2 — `ks_scan_one_barrier`

<details><summary>2 · Hint 1: the symptom</summary>

It fails on the big input (`input_size = 262067`, 512 blocks), the wrong values are **too big** (for example `expected 819, got 1035`), and the first wrong index changes from run to run: some partial sums were added twice. Results that change from run to run, and only with many blocks, point to a **race**. `./check.sh -r 16` names the line.

</details>

<details><summary>2 · Hint 2: where to look</summary>

In one iteration, thread `j` reads `XY[j - stride]`, and thread `j - stride` writes `XY[j - stride]` (its own element). Is there anything between that read and that write that forces the read to happen first? Compare with the pseudocode on the slide "Kogge-Stone Parallel Scan Algorithm" (iteration #2).

</details>

<details><summary>2 · Hint 3: the fix</summary>

Read into a register, wait, then write (two barriers per iteration):

```cpp
for (unsigned int stride = 1; stride < blockDim.x; stride *= 2) {
    __syncthreads();                               // input of this step is in place
    float temp = 0.0f;
    if (j >= (int)stride) temp = XY[j - stride];
    __syncthreads();                               // everybody has read
    XY[j] += temp;
}
```

The other lecture fix is **double buffering** (slide "Double Buffering"): read from one array, write to another, swap the pointers. Then one barrier per iteration is enough.

</details>

### Bug 3 — `reduce_nondivergent`

<details><summary>3 · Hint 1: the symptom</summary>

Every block sum is too big by exactly 1000 (`expected 946, got 1946`, `expected 886, got 1886`). The input contains only values 0..7, but the test fills shared memory with `1000.0f` before the launch. So the kernel adds **one shared-memory value that it never wrote**. memcheck and racecheck say nothing: it is not a race, and the bad address is still inside the block's shared-memory allocation.

</details>

<details><summary>3 · Hint 2: where to look</summary>

Count the iterations of the loop for `blockDim.x = 256`: `stride = 1, 2, 4, ..., ?`. In the last iteration, which `index` passes `index < blockDim.x`, and which element does it read as `partialSum[index + stride]`? How many elements does `partialSum` have? Now look at Reduction #2: why is the same loop bound correct there?

</details>

<details><summary>3 · Hint 3: the fix</summary>

The bound `stride <= blockDim.x` comes from Reduction #2, which keeps `2 * BLOCK_SIZE` elements in shared memory. Here there are only `BLOCK_SIZE`, so the last step (`stride = 256`, thread 0, `index = 0`) reads `partialSum[256]`, past the end. 8 steps are enough for 256 elements (log2 256 = 8):

```cpp
for (unsigned int stride = 1; stride < blockDim.x; stride *= 2) {
```

</details>

### Bug 4 — `reduce_unrolled`

<details><summary>4 · Hint 1: the symptom</summary>

Every block sum is far too small (`expected 946, got 115`), but the loop above the `if (t < 32)` block is the same as in a correct reduction. racecheck prints a **Warning** for a line inside the unrolled block. A race between threads of the same warp is reported as a warning.

</details>

<details><summary>4 · Hint 2: where to look</summary>

The slide calls this version "Option 1 (Potentially unsafe)". Two reasons: (1) since Volta, the 32 lanes of a warp are **not guaranteed** to run in lock-step (independent thread scheduling); (2) the compiler may keep `partialSum[...]` values in registers, because nothing tells it that other threads change them. Which slide shows a version that does not use shared memory for the last 6 steps?

</details>

<details><summary>4 · Hint 3: the fix</summary>

Use the lecture's Option 2. The warp exchanges registers with `__shfl_down_sync`, so there is no shared-memory race:

```cpp
if (t < 32) {
    float v = partialSum[t] + partialSum[t + 32];
    for (int offset = 16; offset > 0; offset /= 2)
        v += __shfl_down_sync(0xffffffffu, v, offset);
    if (t == 0) partialSum[t] = v;
}
```

Adding only `volatile` (the old textbook fix) makes the test pass here, but racecheck still warns, and it is not guaranteed on Volta and newer. Another correct fix: split every step into `v = partialSum[t] + partialSum[t + off]; __syncwarp(); partialSum[t] = v; __syncwarp();`.

</details>

### Bug 5 — `spmv_coo`

<details><summary>5 · Hint 1: the symptom</summary>

Lecture matrix: `expected 6, got 3` for `y[0]`, `expected 20, got 4` for `y[2]`. The results are too **small**: some contributions were lost. Row 1 (empty) and every row with a single nonzero would be correct.

</details>

<details><summary>5 · Hint 2: where to look</summary>

In COO, one thread handles one **nonzero**, not one row. Row 0 has two nonzeros, so two threads execute `y[0] += ...` at the same time. `+=` on memory is three steps: load, add, store. What happens when both threads load before either one stores?

</details>

<details><summary>5 · Hint 3: the fix</summary>

The slide says it: "Need atomic operations!"

```cpp
if (i < num_elem) atomicAdd(&y[row_index[i]], data[i] * x[col_index[i]]);
```

CSR (bug 6) does not need this, because there one thread owns a whole row.

</details>

### Bug 6 — `spmv_csr`

<details><summary>6 · Hint 1: the symptom</summary>

Lecture matrix: only `y[1]` is wrong, and it is `-nan`. The test fills `y` with NaN before the launch, so `nan` means: **nobody wrote this element**. Row 1 of the lecture's matrix is the empty row (`row_ptr[1] == row_ptr[2] == 2`).

</details>

<details><summary>6 · Hint 2: where to look</summary>

How many times does the `for (elem ...)` loop run for an empty row? Which statement writes `y[row]`, and does it run when the loop body runs zero times? For a non-empty row the code is correct, just wasteful (it stores in every iteration).

</details>

<details><summary>6 · Hint 3: the fix</summary>

Move the store after the loop, where the lecture slide has it (moving a line into the wrong `{ }` block is an easy slip when you copy code):

```cpp
for (int elem = row_start; elem < row_end; elem++) {
    dot += data[elem] * x[col_index[elem]];
}
y[row] = dot;
```

</details>

### Bug 7 — `square_and_download` (host code)

<details><summary>7 · Hint 1: the symptom</summary>

Every element is `-nan`, the value the test put into `d_out` **before** the kernel ran. So the copy happened before `slow_square` had written anything. The kernel itself is fine (it is slow on purpose, so the bug shows every time).

</details>

<details><summary>7 · Hint 2: where to look</summary>

The kernel runs in `computeStream`, the copy runs in `copyStream`. Rule 3 on the slide "Stream Semantics": two operations issued into **separate** streams have no ordering. `cudaStreamSynchronize(copyStream)` only waits for `copyStream`. What makes `copyStream` wait for work in `computeStream`, without blocking the host?

</details>

<details><summary>7 · Hint 3: the fix</summary>

The slide "An Explicit Dependency Between Streams": record an event after the kernel in `computeStream`, and make `copyStream` wait for it on the GPU:

```cpp
cudaEvent_t ready;
CUDA_CHECK(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
slow_square<<<..., 0, computeStream>>>(d_in, d_out, n);
CUDA_CHECK(cudaEventRecord(ready, computeStream));        // after the kernel
CUDA_CHECK(cudaStreamWaitEvent(copyStream, ready, 0));    // copyStream waits on the GPU
CUDA_CHECK(cudaMemcpyAsync(h_out, d_out, ..., cudaMemcpyDeviceToHost, copyStream));
CUDA_CHECK(cudaStreamSynchronize(copyStream));
CUDA_CHECK(cudaEventDestroy(ready));
```

Issuing the copy into `computeStream` would also be correct (same stream = issue order). `cudaDeviceSynchronize()` before the copy works too, but it blocks the host and waits for every stream.

</details>

## Common mistakes

| Symptom | Cause |
|---|---|
| bug 2 passes once, fails the next time | a race: it depends on warp timing. Run the test several times and use `./check.sh -r 16` |
| bug 2 still fails with `float temp = XY[j - stride]` + barrier | `temp` is only set for `j >= stride`: initialise it to `0.0f` for the other threads (or `XY[j] += temp` only inside `if (j >= stride)`) |
| bug 3 still fails after changing the shared array to `BLOCK_SIZE + 1` | that hides the read, it does not fix it: the extra element holds `1000` from the test's marker fill. Fix the loop bound |
| bug 4 passes, but `-r` says `FAIL(racecheck)` | you only added `volatile`. Use `__shfl_down_sync` (Option 2) or `__syncwarp()` between the read and the write |
| bug 7 still `-nan` after adding an event | `cudaEventRecord` on the wrong stream (it must be `computeStream`), recorded **before** the kernel launch, or `cudaStreamWaitEvent` on `computeStream` instead of `copyStream` |
| `-m` says "memcheck reported errors", log says `ERROR SUMMARY: 0 errors` | only the test failed; memcheck found no bad access |

## Check yourself (exam style)

1. Kogge-Stone with `SECTION_SIZE = 8` and the lecture input `[3 1 7 0 4 1 6 3]`. Write `XY` after the iterations with stride 1, 2 and 4. Why does each iteration need two barriers, and what does double buffering change?
   <details><summary>Answer</summary>stride 1: `[3 4 8 7 4 5 7 9]`, stride 2: `[3 4 11 11 12 12 11 14]`, stride 4: `[3 4 11 11 15 16 22 25]`. Barrier 1: the values from the previous step are in place before anyone reads. Barrier 2: everybody has read `XY[j - stride]` before anyone overwrites its own `XY[j]`. With double buffering, threads read `source` and write `destination` (two arrays), so a write can never destroy a value that is still to be read; only the first barrier is needed.</details>
2. Reduction #3 with `BLOCK_SIZE = 256` and the loop `for (stride = 1; stride <= blockDim.x; stride *= 2)`. How many iterations run, and which access is out of bounds? Why is the same bound correct in Reduction #2?
   <details><summary>Answer</summary>9 iterations (stride 1, 2, ..., 256). In the last one only thread 0 has `index = 0 < 256` and reads `partialSum[0 + 256]`, one past the end. 8 iterations (log2 256) are enough. Reduction #2 keeps `2 * BLOCK_SIZE = 512` elements, so `stride = 256` is needed there and `partialSum[256]` is a valid element.</details>
3. Why is the lecture's "Option 1" last-warp unroll "potentially unsafe", and why is Option 2 safe?
   <details><summary>Answer</summary>Option 1 relies on the 32 lanes of a warp running in lock-step and on every `+=` really going to shared memory. Since Volta (independent thread scheduling) lanes may be interleaved, and the compiler may keep values in registers because nothing marks them as shared with other threads. Option 2 uses `__shfl_down_sync(0xffffffff, v, offset)`: the lanes exchange registers directly, and the `_sync` with the mask makes all named lanes participate together. No shared memory, no race.</details>
4. Why does COO SpMV need atomics but CSR SpMV does not? In the lecture's 4x4 example, which `y` elements have conflicting updates with one thread per nonzero?
   <details><summary>Answer</summary>CSR: one thread per row, so only that thread writes `y[row]`. COO: one thread per nonzero, and several nonzeros can be in the same row. `row_index = {0, 0, 2, 2, 2, 3, 3}`: `y[0]` (2 threads), `y[2]` (3 threads), `y[3]` (2 threads). `y[1]` has no nonzero and is never touched, so the caller must zero `y` first (slide "Many Empty Rows": "Check output initialization").</details>
5. `kernel<<<g, b, 0, s1>>>(d); cudaMemcpyAsync(h, d, bytes, cudaMemcpyDeviceToHost, s2);` Can the copy start before the kernel ends? Give two fixes and say which one blocks the host.
   <details><summary>Answer</summary>Yes. Rule 3 of "Stream Semantics": operations in separate streams have no prescribed order. Fix 1: `cudaEventRecord(e, s1); cudaStreamWaitEvent(s2, e, 0);` before the copy. The GPU orders it and the host does not wait. Fix 2: `cudaStreamSynchronize(s1)` (or `cudaEventSynchronize(e)`, or `cudaDeviceSynchronize()`) before issuing the copy. This blocks the host until the kernel is done. Putting both in the same stream also works.</details>
6. Which of these does `compute-sanitizer --tool racecheck` report: (a) a missing barrier in a shared-memory scan, (b) a missing `atomicAdd` on a global array, (c) a missing event between two streams? And which does memcheck report: (d) `partialSum[256]` read from a `float partialSum[256]`?
   <details><summary>Answer</summary>Only (a): racecheck checks hazards on **shared** memory. (b) and (c) are found only by checking the results. (d) was not reported on this GPU, because 4 bytes past the array are still inside the block's shared-memory allocation. A clean sanitizer run does not prove the code correct.</details>
