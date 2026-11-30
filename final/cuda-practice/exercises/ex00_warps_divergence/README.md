# ex00 — Warps and control divergence  ★☆☆

**Lecture:** *Thread Execution Efficiency 1*, slides "Warps in Multi-Dimensional Thread Blocks" → "Filling Warps" → "Control Divergence" → "Analysis of Vector Size of 1,000 Elements" → "Addressing Control Divergence".
**Optional warm-up:** midterm [ex09_reduction](../../../../midterm/cuda-practice/exercises/ex09_reduction/README.md) (divergent vs non-divergent reduction).

## What you will learn

- How a 2D or 3D block is **linearized** (x first, then y, then z) and cut into warps of 32 threads.
- How to **see** divergence on real hardware with `__activemask()` and `__ballot_sync()`.
- Why the boundary check `if (i < n)` makes **at most one** warp diverge.
- How to remove divergence by making the branch decision **per warp** instead of per thread.

## The picture

The lecture's block is `dim3(40, 2)` = 80 threads. Linear id `tid = threadIdx.x + threadIdx.y * 40`:

```
threadIdx.y = 0:  x = 0 .. 31 -> tid  0..31  (warp 0)   x = 32..39 -> tid 32..39 (warp 1)
threadIdx.y = 1:  x = 0 .. 23 -> tid 40..63  (warp 1)   x = 24..39 -> tid 64..79 (warp 2, only 16 threads)

if (threadIdx.y == 0) B; else C;

warp 0  (slide "Warp 1"): 32 lanes, all take B          -> no divergence
warp 1  (slide "Warp 2"): lanes 0-7 (tid 32-39) take B,
                          lanes 8-31 (tid 40-63) take C -> DIVERGES: B and C run one after the other
warp 2  (slide "Warp 3"): 16 lanes, all take C          -> no divergence, but half the warp is empty
```

The slides number warps from 1 ("Warp 1/2/3"). In code, `warp = tid / 32` starts at 0. So the slide's "Warp 2" is `warp 1` in the test output.

Boundary check, `n = 1000`, 256 threads per block: 4 blocks × 8 warps = 32 warps. Block 3 holds `i = 768 .. 1023`. Its warp 7 holds `i = 992 .. 1023`: 992–999 are valid and 1000–1023 are not. That is the only divergent warp.

## Tasks

| Part | Write | Test line |
|---|---|---|
| A | `record_warp_lane` (3 lines) and `warps_per_block` (1 line) | `A: record_warp_lane + warps_per_block` |
| B | `branch_masks` (3 lines) and `warp_diverges` (1 line) | `B: branch_masks + warp_diverges` |
| C | `count_warps_launched` and the classification in `count_divergent_warps` | `C: count_warps_launched + count_divergent_warps` |
| D | `warp_aligned_kernel` (3–4 lines) | `D: warp_aligned_kernel` |

```bash
./check.sh 00        # build + test
./check.sh -s 00     # run the reference solution instead
```

The parts are independent. Part C is pure host code (no GPU).

## Hints

Open one hint at a time. Try to write code after each one before you open the next.

### Part A

<details><summary>A · Hint 1: the idea</summary>

Think of the block as a 3D array stored in row-major order with x as the fastest index. The linear id counts how many threads come before you: all full z-planes, then all full y-rows in your plane, then your x. Warps are just consecutive groups of 32 in that order.

A block with 33 threads needs 2 warps. The second warp has only 1 thread, but it still occupies a whole warp slot.

</details>

<details><summary>A · Hint 2: the steps</summary>

1. `tid = threadIdx.x + threadIdx.y * blockDim.x + threadIdx.z * blockDim.x * blockDim.y;`
2. `w = tid / WARP_SIZE;` and `l = tid % WARP_SIZE;`
3. Store both at index `tid`.
4. `warps_per_block`: round up, `(threads + 31) / 32`.

</details>

<details><summary>A · Hint 3: almost the answer</summary>

```cpp
int tid = threadIdx.x + threadIdx.y * blockDim.x
        + threadIdx.z * blockDim.x * blockDim.y;
int w = tid / WARP_SIZE;
int l = tid % WARP_SIZE;
warp[tid] = w;
lane[tid] = l;

// warps_per_block:
return (threads + WARP_SIZE - 1) / WARP_SIZE;
```

</details>

### Part B

<details><summary>B · Hint 1: the idea</summary>

`__activemask()` returns a 32-bit mask with bit k set if lane k is executing this instruction right now. At the start of the kernel, that is every lane that exists.

`__ballot_sync(mask, predicate)` asks every lane in `mask` a yes/no question and returns a mask of the lanes that answered yes. All lanes get the same answer, so lane 0 can store it.

The warp diverges when the "yes" mask is neither empty nor equal to the active mask.

</details>

<details><summary>B · Hint 2: the steps</summary>

1. `unsigned mask = __activemask();`
2. `unsigned t = __ballot_sync(mask, threadIdx.y == 0);` Do not use `0xffffffff` here: in the 16-lane warp it would name lanes that do not exist (undefined behavior).
3. `if (lane == 0) { active[warp] = mask; taken[warp] = t; }`
4. `warp_diverges`: `return taken != 0 && taken != active;`

</details>

<details><summary>B · Hint 3: almost the answer</summary>

```cpp
unsigned mask = __activemask();
unsigned t = __ballot_sync(mask, threadIdx.y == 0);
if (lane == 0) {
    active[warp] = mask;
    taken[warp] = t;
}

// warp_diverges:
return taken != 0 && taken != active;
```

</details>

### Part C

<details><summary>C · Hint 1: the idea</summary>

Only threads that exist count. A block of 48 threads has 2 warps: one with 32 threads and one with 16. There is no thread 48..63 in that block, so the second warp ends at thread 47.

A warp diverges at `if (i < n)` when its threads disagree. Inside one warp, `i` grows by one per lane. So it is enough to look at the first thread and the last thread: the first one passes the check and the last one fails it.

</details>

<details><summary>C · Hint 2: the steps</summary>

1. C1: `blocks = (n + block_size - 1) / block_size;` `wpb = (block_size + 31) / 32;` return `blocks * wpb`.
2. C2: use the same `blocks` and `warps_per_blk` for the loops.
3. `first_t = w * 32;` `last_t = min((w + 1) * 32 - 1, block_size - 1);`
4. `first_i = b * block_size + first_t;` `last_i = b * block_size + last_t;`
5. `if (first_i < n && last_i >= n) divergent++;`

</details>

<details><summary>C · Hint 3: almost the answer</summary>

```cpp
int count_warps_launched(int n, int block_size) {
    int blocks = (n + block_size - 1) / block_size;
    int warps_per_blk = (block_size + WARP_SIZE - 1) / WARP_SIZE;
    return blocks * warps_per_blk;
}

// count_divergent_warps, before the loops:
int blocks = (n + block_size - 1) / block_size;
int warps_per_blk = (block_size + WARP_SIZE - 1) / WARP_SIZE;

// inside the two loops of count_divergent_warps:
int first_t = w * WARP_SIZE;
int last_t = (w + 1) * WARP_SIZE - 1;
if (last_t > block_size - 1) last_t = block_size - 1;
int first_i = b * block_size + first_t;
int last_i = b * block_size + last_t;
if (first_i < n && last_i >= n) divergent++;
```

</details>

### Part D

<details><summary>D · Hint 1: the idea</summary>

In `divergent_kernel`, neighbour threads choose different paths, so every warp has lanes on both paths and runs both loops. If all 32 lanes of a warp make the same choice, the warp runs only one loop. Different warps can take different paths at no extra cost.

With 256 threads per block (a multiple of 32), `i / 32` is exactly the global warp number.

</details>

<details><summary>D · Hint 2: the steps</summary>

1. `if (i < n) { ... }` (the last warp may be partial, and the test checks for writes past `n`).
2. Inside: `if ((i / WARP_SIZE) % 2 == 0)` → `out[i] = path_a(in[i], iters);`
3. `else` → `out[i] = path_b(in[i], iters);`

</details>

<details><summary>D · Hint 3: almost the answer</summary>

```cpp
int i = blockIdx.x * blockDim.x + threadIdx.x;
if (i < n) {
    if ((i / WARP_SIZE) % 2 == 0) out[i] = path_a(in[i], iters);
    else                          out[i] = path_b(in[i], iters);
}
```

</details>

## Common mistakes

| Symptom | Cause |
|---|---|
| A: `mismatch at [...]` only for 3D shapes like `dim3(8,4,3)` | z term wrong: it must be `threadIdx.z * blockDim.x * blockDim.y` |
| A: `warps_per_block(dim3(40,2,1)) = 2, expected 3 (80 threads)` | integer division without rounding up |
| B: `warp 2: expected active 0000ffff ...` | wrote `0xffffffff` instead of the result of `__activemask()` |
| B: `warp N: expected ... got active ffffffff taken ffffffff` | the kernel does not write yet (buffers are pre-filled with `0xFF`) |
| C: `n = 100, block_size = 48: expected 6 warps launched / 1 divergent, got 6 / 2` | treated the partial last warp as 32 threads; it ends at `block_size - 1` |
| C: `got 0 / 0` | `blocks` / `warps_per_blk` in `count_divergent_warps` are still 0 |
| D: `out-of-bounds write: out[...]` | missing `if (i < n)` |
| D: `mismatch` from element 32 on | used `i % 2` (the per-thread rule) instead of `(i / 32) % 2` |

## Check yourself (exam style)

1. A block is `dim3(16, 16)`. Which warp and lane does the thread with `threadIdx = (x = 5, y = 3)` belong to?
   <details><summary>Answer</summary>tid = 5 + 3 · 16 = 53 → warp 53 / 32 = 1, lane 53 % 32 = 21.</details>
2. Block `dim3(40, 2)`, branch `if (threadIdx.y == 0)`. How many warps does the block have, which one diverges, and how many lanes of the last warp are active?
   <details><summary>Answer</summary>80 threads → 3 warps. Only the middle warp (slide "Warp 2", `warp 1` in code) diverges: threads 32–39 take B, threads 40–63 take C, and B and C are serialized. The last warp has 16 active lanes (threads 64–79); it does not diverge, but half of its lanes are idle for the whole kernel.</details>
3. Same branch, but the block is `dim3(64, 2)`. Does any warp diverge? Why?
   <details><summary>Answer</summary>No. `blockDim.x = 64` is a multiple of 32, so every warp lies inside one row and all its lanes have the same `threadIdx.y`. The branch granularity is a whole number of warps.</details>
4. Vector of 1,000 elements, 256 threads per block. How many warps are launched, how many diverge at `if (i < n)`, and why does the lecture say the impact is small?
   <details><summary>Answer</summary>4 blocks × 8 warps = 32 warps. 1 diverges (`i = 992..1023`: 992–999 valid, 1000–1023 not). 1 of 32 warps, and that warp only has one extra short path, so the impact is likely below 3%. Do not remove boundary checks to save time.</details>
5. Which branch diverges in a block of 256 threads: `if (threadIdx.x > 2)` or `if (threadIdx.x / WARP_SIZE > 2)`?
   <details><summary>Answer</summary>The first: warp 0 has threads 0–2 on the else path and 3–31 on the then path. The second decides per warp: warps 0–2 take else, warps 3–7 take then, and no warp has lanes on both paths.</details>
6. Use the lecture's cost model: a warp has k disjoint, equally long paths. What is the lane utilization, and what speedup did you expect (and measure) in Part D?
   <details><summary>Answer</summary>Utilization = 32L / (32 · kL) = 1/k. In `divergent_kernel` k = 2, so 50%: each warp runs both loops. The warp-aligned version has k = 1. Expect about 2×; the `[INFO]` line on the RTX 4070 showed about 1.9×.</details>
