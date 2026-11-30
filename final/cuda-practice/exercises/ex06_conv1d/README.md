# ex06 — 1D convolution: constant memory and tiling  ★★☆

**Lecture:** *Parallel Patterns (Convolution and Stencil)*, slides "A Basic 1D CUDA Kernel" → "How to Use Constant Memory" → "Two Design Options" → "Bandwidth Analysis: In General for 1D".
**Optional warm-up:** midterm [ex05_stencil_shared](../../../../midterm/cuda-practice/exercises/ex05_stencil_shared/README.md) (shared memory with a halo).

## What you will learn

- How one output element of a convolution is computed, and what a **ghost cell** is.
- How to put a read-only mask into **`__constant__` memory** with `cudaMemcpyToSymbol`.
- The lecture's **Design 2** tiling: the block is as big as the *input* tile, every thread loads one element, and only some threads compute.
- The **bandwidth-reduction** formula you need for the exam.

## The picture

`width = 7`, `mask_width = 5` (so `r = 2`), computing `P[2]` and `P[0]`:

```
N:      [ g  g | N0  N1  N2  N3  N4  N5  N6 | g  g ]     g = ghost cell = 0
                  \___________________/
P[2] = N0*M0 + N1*M1 + N2*M2 + N3*M3 + N4*M4

P[0] = g*M0 + g*M1 + N0*M2 + N1*M3 + N2*M4    (the two ghosts contribute 0)
```

Tiled version (Design 2), with `TILE = 4` outputs per block and `mask_width = 5`:

```
block 0 loads N[-2 .. 5]   (8 = TILE + W - 1 inputs, threads 0..7)
block 1 loads N[ 2 .. 9]   (overlaps block 0 by W - 1 = 4 inputs)
             threads 0..3 compute P[4..7]; threads 4..7 only load
```

## Tasks

| Part | Write | Test line |
|---|---|---|
| A | `upload_mask` (1 line) and `conv1d_basic` | `A: upload_mask + conv1d_basic` |
| B | `conv1d_tiled` and the two numbers in `launch_conv1d_tiled` | `B: conv1d_tiled + ...` |
| C | `bandwidth_reduction_1d` (1 line of arithmetic) | `C: bandwidth_reduction_1d` |

```bash
./check.sh 06        # build + test
./check.sh -r 06     # also run racecheck (catches a missing __syncthreads in Part B)
./check.sh -s 06     # run the reference solution instead
```

Do the parts in order: Part B reuses `upload_mask` from Part A.

## Hints

Open one hint at a time. Try to write code after each one before you open the next.

### Part A

<details><summary>A · Hint 1: the idea</summary>

Each thread owns one output `P[i]`. It walks over the `mask_width` mask entries, multiplies each with the matching input element and adds them up. If the input index falls outside the array, it skips that term (ghost cell = 0).

`M` is a global `__constant__` array. The host cannot write it with `cudaMemcpy`. It needs `cudaMemcpyToSymbol`, and the kernel just reads `M[j]` like a normal array.

</details>

<details><summary>A · Hint 2: the steps</summary>

1. `upload_mask`: `cudaMemcpyToSymbol(M, h_mask, mask_width * sizeof(float));`
2. In the kernel: `if (i >= width) return;` (the test has a guard zone after the output and reports any write past `width`).
3. `n_start_point = i - mask_width / 2;`
4. Loop `j = 0 .. mask_width-1`; let `k = n_start_point + j`; only if `0 <= k < width` add `N[k] * M[j]`.
5. `P[i] = pvalue;`

</details>

<details><summary>A · Hint 3: almost the answer</summary>

```cpp
int i = blockIdx.x * blockDim.x + threadIdx.x;
if (i >= width) return;
int n_start_point = i - (mask_width / 2);
float pvalue = 0.0f;
for (int j = 0; j < mask_width; j++) {
    int k = n_start_point + j;
    if (k >= 0 && k < width) pvalue += N[k] * M[j];
}
P[i] = pvalue;
```

</details>

### Part B

<details><summary>B · Hint 1: the idea</summary>

The block has `TILE + mask_width - 1` threads, one per input element that the tile needs. Phase 1: **every** thread copies one input element into shared memory `Ns` (or 0 for a ghost). Barrier. Phase 2: the first `TILE` threads each compute one output, reading only from `Ns`.

Thread `tx` of block `b` writes output `b * TILE + tx`. Its window in shared memory is `Ns[tx .. tx + mask_width - 1]`, because `Ns[0]` holds the input `mask_width/2` positions to the left of the block's first output.

</details>

<details><summary>B · Hint 2: the steps</summary>

1. `index_output = blockIdx.x * TILE + tx;` and `index_input = index_output - mask_width / 2;`
2. `Ns[tx] = (index_input >= 0 && index_input < width) ? N[index_input] : 0.0f;`
3. `__syncthreads();` Every thread must reach it, so **no `return` before this line**.
4. `if (tx < TILE && index_output < width) { ... sum M[j] * Ns[tx + j] ...; P[index_output] = output; }`
5. Launch: `threads = TILE + mask_width - 1`, `blocks = (width + TILE - 1) / TILE`.

</details>

<details><summary>B · Hint 3: almost the answer</summary>

```cpp
int index_output = blockIdx.x * TILE + tx;
int index_input  = index_output - (mask_width / 2);
Ns[tx] = (index_input >= 0 && index_input < width) ? N[index_input] : 0.0f;
__syncthreads();
if (tx < TILE && index_output < width) {
    float output = 0.0f;
    for (int j = 0; j < mask_width; j++) output += M[j] * Ns[tx + j];
    P[index_output] = output;
}
```

</details>

### Part C

<details><summary>C · Hint</summary>

Without tiling, each of the `tile` outputs reads `mask_width` inputs from global memory: `tile * mask_width` reads. With tiling, the block loads each of its `tile + mask_width - 1` inputs once. Return the ratio as a `double` (cast before dividing, or integer division will truncate it).

</details>

## Common mistakes

| Symptom | Cause |
|---|---|
| Every output is `0` | `upload_mask` is still empty, so `M` is all zeros |
| `out-of-bounds write: P[...]` | missing `if (i >= width)` (A) or `index_output < width` (B) |
| B is wrong only from block 1 onward | used `blockIdx.x * blockDim.x` instead of `blockIdx.x * TILE` |
| B fails randomly / racecheck error | missing `__syncthreads()`, or a `return` before it |
| C prints 3.0 instead of 3.33 | integer division: cast to `double` first |

## Check yourself (exam style)

1. `TILE = 8`, `mask_width = 5`. How many input elements does one block load, how many global reads does it replace, and what is the bandwidth reduction?
   <details><summary>Answer</summary>8 + 5 − 1 = 12 loads; 8 × 5 = 40 reads; 40 / 12 ≈ 3.3×.</details>
2. What does the reduction approach as `TILE` grows much larger than `mask_width`?
   <details><summary>Answer</summary>`mask_width`: the denominator ≈ TILE, so TILE·W / TILE = W.</details>
3. Why is constant memory a good fit for `M` but not for `N`?
   <details><summary>Answer</summary>At loop step `j` all threads of a warp read the same `M[j]`, which the constant cache broadcasts in one access. `M` is small and never written by the kernel. Threads read *different* `N` elements, which the constant cache would serialize, and `N` can be far larger than the 64 KB of constant memory.</details>
4. In Design 2 with `TILE = 256` and `mask_width = 5`, how many threads per block do not compute an output, and how many warps does the block have?
   <details><summary>Answer</summary>Block = 260 threads → 9 warps (the last warp has only 4 threads). Threads 256–259 (4 threads) only load. In Design 1 the block is 256 threads and some threads load two elements instead.</details>
5. Why might the tiled kernel not be faster than the basic one in the `[INFO]` timing?
   <details><summary>Answer</summary>The formula counts DRAM traffic as if there were no caches. On modern GPUs, the L1/L2 caches already serve most repeated reads of `N` in the basic kernel, and the tiled kernel pays for the extra barrier and idle threads.</details>
