# ex12 — Scan of a large array (hierarchical scan) + stream compaction  ★★☆

**Lecture:** *Parallel Patterns (Scan)* (PMPP chapter 11), slides "Hierarchical Parallel Scan for Large Inputs" → "Working on Arbitrary Length Input" → "Scan Example: Split Operation" → "Scan Example: Compact Operation" → "Split and Compact in Parallel".
**Do first:** [ex11_scan_block](../ex11_scan_block/README.md) Part A. Kernel 1 here is that Kogge-Stone kernel.

## What you will learn

- How to scan an array of **any length** (here up to 1024 × 1024) with three kernels: scan each section, scan the section sums `S`, add the sums back.
- Why section `b` adds `S[b − 1]`, and why the **last** thread of a block writes the section total.
- How to write the host code: allocate scratch memory, launch several kernels in a row, free it.
- How scan answers the question **"where do I write my output?"** in stream compaction (and split).
- What the hierarchy costs: more launches and about twice the memory traffic of one pass.

## The picture

The lecture's array plus four more elements, with `SECTION_SIZE = 4` so that it fits on the page (the code uses 1024):

```
X              =  3  1  7  0 |  4  1  6  3 |  5  2  0  1        3 sections

kernel 1       Y  =  3  4 11 11 |  4  5 11 14 |  5  7  7  8      each section on its own
               S  = [11, 14, 8]                                  last value of each section

kernel 2       S  = [11, 25, 33]                                 scan of S (one block)

kernel 3       section 0: + nothing
               section 1: + S[0] = 11  ->  15 16 22 25
               section 2: + S[1] = 25  ->  30 32 32 33

result         Y  =  3  4 11 11 | 15 16 22 25 | 30 32 32 33      = scan of the whole array
```

Compaction on the lecture's example (slide "Scan Example: Compact Operation"):

```
i          0  1  2  3  4  5  6  7
in         3  0  7  0  4  1  0  3
flags      1  0  1  0  1  1  0  1      1 = keep (in[i] != 0)
pos        1  1  2  2  3  4  4  5      inclusive scan of flags (Part A)
pos-flags  0  1  1  2  2  3  4  4      exclusive scan = "how many kept elements come before me"

kept element i writes out[pos[i] - flags[i]]:
   in[0]=3 -> out[0]   in[2]=7 -> out[1]   in[4]=4 -> out[2]   in[5]=1 -> out[3]   in[7]=3 -> out[4]
out = 3 7 4 1 3,   count = pos[7] = 5
```

## Tasks

| Part | Write | Test line |
|---|---|---|
| A | the `S[blockIdx.x]` line in `KS_scan_kernel`, the body of `add_sums_kernel`, and `scan_large` (allocate `S`, 3 launches, free) | `A: scan_large  (...)` |
| B | `compact_flags_kernel` (1 line), `compact_scatter_kernel` (2–3 lines), the count copy in `compact` (1 line) | `B: compact  (...)` |

```bash
./check.sh 12        # build + test
./check.sh -m 12     # also run memcheck (catches out-of-bounds writes)
./check.sh -r 12     # also run racecheck
./check.sh -s 12     # run the reference solution instead
```

Do the parts in order. Part B calls `scan_large`, so the test runs Part B only after Part A passes.
Part A is tested with the lecture's 8 elements and sizes 1 to 2^20 (1, 1000, 1025, 5000, 100003, ...). Part B
uses the lecture's `[3 0 7 0 4 1 0 3]`, `n = 1`, all-zero and all-kept inputs, and large random inputs.

## Hints

Open one hint at a time. Try to write code after each one before you open the next.

### Part A

<details><summary>A · Hint 1: the idea</summary>

One block can only scan one section (at most 1024 elements). So:

1. Every block scans its own section, as in ex11. The section's total is the last scanned value, `XY[blockDim.x - 1]`. The block saves it in `S[blockIdx.x]`.
2. Scan `S`. Now `S[b]` is the total of sections `0 .. b`.
3. Every element of section `b > 0` is still missing the total of all **earlier** sections. That is `S[b − 1]`. Add it.

Kernel 2 is not a new kernel: it is `KS_scan_kernel` again, with one block, on `S`, in place (input and output are both `d_S`). It passes `nullptr` as its own `S`, so the new line in the kernel must check for that.

</details>

<details><summary>A · Hint 2: the steps</summary>

1. In `KS_scan_kernel`: `if (S != nullptr && j == blockDim.x - 1) S[blockIdx.x] = XY[j];`
2. In `add_sums_kernel`: `if (blockIdx.x > 0 && i < input_size) Y[i] += S[blockIdx.x - 1];`
3. In `scan_large`:
   - `num_sections = (input_size + SECTION_SIZE - 1) / SECTION_SIZE;`
   - `cudaMalloc(&d_S, num_sections * sizeof(float));`
   - kernel 1: `<<<num_sections, SECTION_SIZE>>>` with `(d_X, d_Y, d_S, input_size)`
   - kernel 2: `<<<1, SECTION_SIZE>>>` with `(d_S, d_S, nullptr, num_sections)`
   - kernel 3: `<<<num_sections, SECTION_SIZE>>>` with `(d_Y, d_S, input_size)`
   - `cudaFree(d_S);`

You do not need `cudaDeviceSynchronize()` between the launches: kernels in the same stream run in order. Calling `cudaFree(d_S)` right after the launches is safe: it waits until the GPU is done with `S`.

</details>

<details><summary>A · Hint 3: almost the answer</summary>

```cpp
// end of KS_scan_kernel
if (S != nullptr && j == blockDim.x - 1) S[blockIdx.x] = XY[j];
```

```cpp
// add_sums_kernel
int i = blockIdx.x * blockDim.x + threadIdx.x;
if (blockIdx.x > 0 && i < input_size) Y[i] += S[blockIdx.x - 1];
```

```cpp
// scan_large
int num_sections = (input_size + SECTION_SIZE - 1) / SECTION_SIZE;
if (num_sections == 0) return;

float *d_S = nullptr;
cudaMalloc(&d_S, num_sections * sizeof(float));

KS_scan_kernel<<<num_sections, SECTION_SIZE>>>(d_X, d_Y, d_S, input_size);  // kernel 1
KS_scan_kernel<<<1, SECTION_SIZE>>>(d_S, d_S, nullptr, num_sections);       // kernel 2
add_sums_kernel<<<num_sections, SECTION_SIZE>>>(d_Y, d_S, input_size);      // kernel 3

cudaFree(d_S);
```

</details>

### Part B

<details><summary>B · Hint 1: the idea</summary>

Each kept element must know its place in `out`. Its place is **the number of kept elements before it**. Turn "kept" into a number (`flag = 1` or `0`), scan the flags, and every thread can read its place directly. No thread has to wait for or talk to another thread.

Part A gives an **inclusive** scan, which also counts the element itself. Subtract the element's own flag to get the exclusive value: `pos[i] - flags[i]`. The total number of kept elements is the last inclusive value, `pos[n − 1]`.

</details>

<details><summary>B · Hint 2: the steps</summary>

1. Flags: `if (i < n) flags[i] = (in[i] != 0.0f) ? 1.0f : 0.0f;`
2. Scatter: only threads with `i < n` and `flags[i] != 0.0f` write. The slot is `int dst = (int)(pos[i] - flags[i]);`. Then `out[dst] = in[i];`
3. Count: `pos[n − 1]` lives on the device. Copy one float back: `cudaMemcpy(&last, d_pos + (n - 1), sizeof(float), cudaMemcpyDeviceToHost);`

Check with the lecture's example: `in[5] = 1` has `pos[5] = 4` and `flags[5] = 1`, so it goes to `out[3]`.

</details>

<details><summary>B · Hint 3: almost the answer</summary>

```cpp
// compact_flags_kernel
if (i < n) flags[i] = (in[i] != 0.0f) ? 1.0f : 0.0f;
```

```cpp
// compact_scatter_kernel
if (i < n && flags[i] != 0.0f) {
    int dst = (int)(pos[i] - flags[i]);  // exclusive scan = inclusive - own flag
    out[dst] = in[i];
}
```

```cpp
// compact, STEP 4
cudaMemcpy(&last, d_pos + (n - 1), sizeof(float), cudaMemcpyDeviceToHost);
```

The flags and positions are `float` because `scan_large` scans floats. Counts up to 2^24 are exact in `float`, which is enough for `n ≤ 2^20`.

</details>

## Common mistakes

| Symptom | Cause |
|---|---|
| A: all values `-nan` | `scan_large` returns early (`num_sections` still 0) or kernel 1 is not launched. The test fills `Y` with NaN. |
| A: lecture example gives `[ 28 29 36 36 40 41 47 50 ]` (25 too big everywhere) | kernel 3 adds `S[blockIdx.x]` instead of `S[blockIdx.x - 1]`, and section 0 adds its own total |
| A: the first 1024 values are right, everything from `[1024]` on is wrong | `S[blockIdx.x]` is never written, so kernel 3 adds whatever `cudaMalloc` left in `S` |
| A: the first 2048 values are right, wrong from `[2048]` on | kernel 2 is missing: `S` is not scanned, so section 2 adds only the total of section 1 |
| `out-of-bounds write: Y[1025] was modified (only 1025 elements are valid)` | `add_sums_kernel` has no `i < input_size` check |
| `(Part B calls scan_large from Part A: make Part A pass first)` | Part B is not tested until Part A passes |
| B: `compact returned count = 0, expected 5` | the count is never copied back, so `last` stays 0 |
| B: got `[ -nan 3 7 4 1 3 -nan -nan ]` (shifted right by one) | wrote to `out[pos[i]]` (inclusive) instead of `out[pos[i] - flags[i]]` (exclusive) |
| B: got `[ 3 0 0 1 0 ... ]` (zeros inside the output) | the removed elements write too (missing `flags[i] != 0.0f` check): a zero lands in the slot of the next kept element |

## Check yourself (exam style)

1. `n = 2^20` floats and `SECTION_SIZE = 1024`. How many kernel launches does `scan_large` make, with how many blocks each? How many launches does `compact` make?
   <details><summary>Answer</summary>3 launches. Kernel 1: 1024 blocks (one per section). Kernel 2: 1 block (scans the 1024 section sums). Kernel 3: 1024 blocks (block 0 has nothing to add). `compact` makes 5 kernel launches: flags, the 3 of `scan_large`, scatter, plus a `cudaMemset` and one 4-byte `cudaMemcpy` back for the count.</details>
2. How much global-memory traffic does the hierarchical scan cost compared with the minimum?
   <details><summary>Answer</summary>Any scan must read `n` and write `n` elements: `2n`. Here kernel 1 reads `X` and writes `Y` (`2n`), kernel 2 touches only `n/1024` sums, and kernel 3 reads and writes `Y` again (`2n`). Total about `4n`, twice the minimum (16 MB instead of 8 MB for `n = 2^20` floats). The textbook's single-pass scan passes the running sum from block to block to avoid the second pass.</details>
3. What happens with `n = 4,000,000`? How does the lecture handle it?
   <details><summary>Answer</summary>`ceil(4,000,000 / 1024) = 3907` sections, but one block has at most 1024 threads. Our kernel 2 would scan only `S[0..1023]`; later sections would add unscanned values and the result would be silently wrong. The lecture: "May need to break down Sum into multiple sections if it is too big for a block". Apply the same hierarchy to `S`: replace kernel 2 by a recursive `scan_large(d_S, d_S, num_sections)`. 3907 sums → 4 sections → 4 sums → one block. Two levels handle 1024² ≈ 10^6 elements, three levels 1024³ ≈ 10^9.</details>
4. Do the lecture's compact example `[3 0 7 0 4 1 0 3]` by hand: flags, inclusive scan, exclusive scan, where each element goes, and the count.
   <details><summary>Answer</summary>Flags `[1 0 1 0 1 1 0 1]`. Inclusive `[1 1 2 2 3 4 4 5]`. Exclusive `[0 1 1 2 2 3 4 4]`. Kept elements: 3 → out[0], 7 → out[1], 4 → out[2], 1 → out[3], 3 → out[4]. Count = last inclusive value = 5. Each thread answers "where do I write my output?" from its own scan value, without waiting for the others.</details>
5. The lecture's split example: flags `[T F F T F F T F]`, payload `[3 1 7 0 4 1 6 3]` → `[3 0 6 1 7 4 1 3]`. How does one scan produce this?
   <details><summary>Answer</summary>Scan the true-flags `[1 0 0 1 0 0 1 0]`: exclusive `e = [0 1 1 1 2 2 2 3]`, total trues = 3. A true element goes to `e[i]`: 3 → 0, 0 → 1, 6 → 2. A false element goes after all the trues, at `3 + (number of falses before it) = 3 + (i − e[i])`: 1 → 3, 7 → 4, 4 → 5, 1 → 6, 3 → 7. Result `[3 0 6 1 7 4 1 3]`. One split per bit is the core of radix sort ("sorting, building trees" on the slide).</details>
6. In the `[INFO]` output, `scan_large` on `2^20` floats took about 0.14 ms, its three kernels alone about 0.05 ms, and the lecture's sequential C loop about 0.68 ms on the CPU. What explains the gap between the first two numbers, and is the GPU result a fair "speedup"?
   <details><summary>Answer</summary>`scan_large` calls `cudaMalloc` and `cudaFree` for `S` on every call. On this machine that pair cost about 0.09 ms per call, more than the three kernels together (the exact cost depends on the driver and on what else is allocated). Real code allocates scratch memory once and reuses it. The comparison is fair only if the data is already on the GPU. If `X` starts on the host, the PCIe copies (not timed here) also count. Also, at 8 MB, `X` and `Y` fit in the 36 MB L2 cache of this GPU, so this size does not measure DRAM bandwidth.</details>
