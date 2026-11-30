# ex10 — Reduction: kernels #2 and #3, unrolled last warp, cascading  ★★☆

**Lecture:** *Parallel Patterns (Reduction)*, slides "Reduction #2: Interleaved Addressing 2" → "Reduction #3: Non-Divergent Reduction" → "Unroll Loops" → "Unroll the Last Warp" → "Parallel Reduction Complexity" → "Algorithm Cascading".
**Warm-up first:** midterm [ex09_reduction](../../../../midterm/cuda-practice/exercises/ex09_reduction/README.md). It covers #1 interleaved (`t % (2*stride)`), #4 sequential addressing (`t < stride`), one `atomicAdd` per block and a basic warp shuffle. This exercise does the **other** lecture kernels.

## What you will learn

- **#2:** two inputs per thread. No thread is idle in the first step, and you need half as many blocks.
- **#3:** compute the index from `t` so the active threads stay consecutive (less divergence). The price is shared-memory bank conflicts. The slide's loop bound also has an off-by-one.
- **Unrolling the last warp** safely with `__shfl_down_sync` (lecture Option 2), and why Option 1 is a data race under independent thread scheduling.
- **Algorithm cascading:** a fixed grid where each thread first adds many elements sequentially. The lecture's cost argument: O(n / log n) threads × O(log n) time = O(n).

## The picture

**#2**, the lecture's figure: 8 inputs, 4 threads, thread `t` always works on location `2t`.

```
partialSum:    3   1   7   0   4   1   6   3
stride 1:      4       7       5       9          t = 0,1,2,3 all add: [2t] += [2t+1]
stride 2:     11               14                 t = 0, 2:  [2t] += [2t+2]
stride 4:     25                                  t = 0:     [0]  += [4]
```

**#3**: same additions as #1, but given to consecutive threads (`index = 2*stride*t`), 8 elements:

```
            #1 active threads (t % (2*stride) == 0)      #3 active threads (index < blockDim.x)
stride 1:   t = 0, 2, 4, 6  -> work on 0, 2, 4, 6         t = 0, 1, 2, 3  -> index 0, 2, 4, 6
stride 2:   t = 0, 4        -> work on 0, 4               t = 0, 1        -> index 0, 4
stride 4:   t = 0           -> work on 0                  t = 0           -> index 0
```

**Last warp with shuffles** (Part C): after the shared-memory loop, 64 partial sums are left.

```
warp 0: v = partialSum[t] + partialSum[t + 32]      64 -> 32 values, one per lane (registers)
        offset 16: lane t adds lane t+16            32 -> 16
        offset  8, 4, 2, 1                          16 -> 8 -> 4 -> 2 -> 1   (lane 0 has the sum)
```

**Cascading** (Part D) on the RTX 4070: 6 blocks per SM × 46 SMs = 276 blocks × 256 threads = 70,656 threads. For n = 2^26, each thread adds about 950 elements on its own, then the block tree, then 276 `atomicAdd`s in total.

## Tasks

| Part | Write | Test line |
|---|---|---|
| A | the two loads and the loop body in `reduce_interleaved2` | `A: reduce_interleaved2` |
| B | the load and the loop (about 5 lines) in `reduce_nondivergent` | `B: reduce_nondivergent` |
| C | the load, the loop body and the shuffle loop in `reduce_unrolled` | `C: reduce_unrolled` |
| D | grid-stride loop + `atomicAdd` in `reduce_cascade`; grid size + launch in `launch_reduce_cascade` | `D: reduce_cascade + launch_reduce_cascade` |

```bash
./check.sh 10        # build + test
./check.sh -r 10     # also run racecheck (a missing barrier, or Option 1 in Part C)
./check.sh -m 10     # also run memcheck (a load without the "< n" check)
./check.sh -s 10     # run the reference solution instead
```

The parts are independent. The test inputs are small integers (0 to 3) stored as floats, so every sum is exact and the test compares **exactly**: one missing or doubled element always fails.

When all parts pass, the test times every variant on 2^26 floats. On the RTX 4070 (best of 3 runs) we measured:

| Kernel | ms | GB/s |
|---|---|---|
| #1 interleaved (midterm) | 1.64 | 164 |
| A #2 interleaved 2 | 0.91 | 294 |
| B #3 non-divergent | 1.14–1.17 | about 230 |
| #4 sequential (midterm) | 1.00 | 269 |
| C #4 + shuffle last warp | 0.65 | 416 |
| D cascade (final total) | 0.57 | 469 |
| D kernel with 1 element per thread | 0.91–1.00 | 267–296 |

What it shows: #3 beats #1 (less divergence) but is slower than #4; the lecture's explanation is #3's bank conflicts. #2 beats both #3 and #4 here, because each thread loads two elements: half the blocks, and two loads in flight per thread (a first small step toward cascading). Unrolling the last warp gives a big jump over #4. Cascading reaches about 93 % of the 504 GB/s DRAM peak; the same kernel without coarsening is much slower. Your numbers will move a bit when other programs share the GPU.

## Hints

Open one hint at a time. Try to write code after each one before you open the next.

### Part A

<details><summary>A · Hint 1: the idea</summary>

Compared with #1, each thread now owns two inputs. A block covers `2 * BLOCK_SIZE` elements and `partialSum` is twice as long. Thread `t` always writes location `2t`. At stride `s`, a thread whose `t` is a multiple of `s` adds the element `s` positions to the right of `2t`. In the first step `t % 1 == 0` is true for everyone, so no thread is idle.

The loop goes up to `stride == blockDim.x`. That last step adds `partialSum[BLOCK_SIZE]` (the sum of the right half) into `partialSum[0]`. For #2 this is inside the array, so `<=` is correct here.

</details>

<details><summary>A · Hint 2: the steps</summary>

1. `partialSum[t] = (start + t < n) ? input[start + t] : 0.0f;`
2. The same for `BLOCK_SIZE + t`: index `start + BLOCK_SIZE + t`.
3. In the loop (after the given `__syncthreads()`): `if (t % stride == 0) partialSum[2*t] += partialSum[2*t + stride];`
4. Keep `stride <= blockDim.x`. With `<`, the last step (right half into left half) never runs.

</details>

<details><summary>A · Hint 3: almost the answer</summary>

```cpp
partialSum[t] = (start + t < n) ? input[start + t] : 0.0f;
partialSum[BLOCK_SIZE + t] = (start + BLOCK_SIZE + t < n) ? input[start + BLOCK_SIZE + t] : 0.0f;

for (unsigned int stride = 1; stride <= blockDim.x; stride *= 2) {
    __syncthreads();
    if (t % stride == 0) partialSum[2 * t] += partialSum[2 * t + stride];
}
```

</details>

### Part B

<details><summary>B · Hint 1: the idea</summary>

#1 picks the active threads with `t % (2*stride) == 0`. They are spread out (0, 2, 4, ...), so every warp has some active and some idle threads: divergence. #3 does the **same additions** at the same positions (`index = 2*stride*t` is 0, 2, 4, ... at stride 1), but gives them to threads 0, 1, 2, ... So whole warps are either all active or all idle.

The loop bound: the last useful step is `stride = blockDim.x / 2`, which adds `partialSum[blockDim.x/2]` into `partialSum[0]`. One more step (`stride == blockDim.x`) would still pass `index = 0 < blockDim.x` and read `partialSum[blockDim.x]`, one past the end. That is the slide's bug.

</details>

<details><summary>B · Hint 2: the steps</summary>

1. Load: `partialSum[t] = (i < n) ? input[i] : 0.0f;` (keep the given guard line after it).
2. `for (unsigned int stride = 1; stride < blockDim.x; stride *= 2)`, with `<`, not the slide's `<=`.
3. Inside: `__syncthreads();` first, then `unsigned int index = 2 * stride * t;`
4. `if (index < blockDim.x) partialSum[index] += partialSum[index + stride];`
5. Thread 0 writing the result is given.

</details>

<details><summary>B · Hint 3: almost the answer</summary>

```cpp
partialSum[t] = (i < n) ? input[i] : 0.0f;
if (t == 0) partialSum[BLOCK_SIZE] = __int_as_float(0x7fc00000);  // given guard

for (unsigned int stride = 1; stride < blockDim.x; stride *= 2) {
    __syncthreads();
    unsigned int index = 2 * stride * t;
    if (index < blockDim.x) partialSum[index] += partialSum[index + stride];
}
```

</details>

### Part C

<details><summary>C · Hint 1: the idea</summary>

In #4, once `stride <= 32` only warp 0 does useful work, but every warp still runs the loop, the `if` and the barrier. So stop the shared-memory loop while `stride > 32`, and let warp 0 finish **in registers**.

`__shfl_down_sync(mask, v, offset)` returns the `v` of the lane `offset` positions higher. All lanes in `mask` exchange their values in one instruction, so there is no shared memory and no race.

Option 1 on the slide (six plain `partialSum[t] += partialSum[t + 16]` lines, no barrier) assumes that the 32 lanes run in lock-step. Since Volta, independent thread scheduling does not guarantee that: a lane can read `partialSum[t + 16]` before lane `t + 16` has written its new value. Without `volatile`, the compiler can also keep values in registers instead of writing them to shared memory.

</details>

<details><summary>C · Hint 2: the steps</summary>

1. Load: `partialSum[t] = (i < n) ? input[i] : 0.0f;`
2. Loop body: `if (t < stride) partialSum[t] += partialSum[t + stride];` The loop runs for stride 128 and 64, leaving 64 values.
3. Given: `__syncthreads();` and `float v = partialSum[t] + partialSum[t + 32];` (64 → 32).
4. Shuffle loop: `for (int offset = 16; offset > 0; offset /= 2) v += __shfl_down_sync(0xffffffffu, v, offset);`
5. The full mask `0xffffffffu` is right because `t < 32` is exactly warp 0, so all 32 lanes run the loop.

</details>

<details><summary>C · Hint 3: almost the answer</summary>

```cpp
partialSum[t] = (i < n) ? input[i] : 0.0f;

for (unsigned int stride = BLOCK_SIZE / 2; stride > 32; stride /= 2) {
    __syncthreads();
    if (t < stride) partialSum[t] += partialSum[t + stride];
}
__syncthreads();

if (t < 32) {
    float v = partialSum[t] + partialSum[t + 32];
#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2)
        v += __shfl_down_sync(0xffffffffu, v, offset);
    if (t == 0) results[blockIdx.x] = v;
}
```

</details>

### Part D

<details><summary>D · Hint 1: the idea</summary>

The lecture's **algorithm cascading**: do not launch one thread per element. Launch a **fixed** number of threads (one full wave of the GPU), and let each thread first add many elements sequentially in a register. That part needs no shared memory and no barrier, and it is coalesced: in each round, neighbouring threads read neighbouring elements. Then the usual tree on the `BLOCK_SIZE` per-thread sums, then one `atomicAdd` per block.

A grid-stride loop starts at the thread's global index and jumps by the **total number of threads in the grid**, so the threads together visit every element exactly once, for any grid size.

</details>

<details><summary>D · Hint 2: the steps</summary>

1. `for (int i = blockIdx.x * blockDim.x + t; i < n; i += blockDim.x * gridDim.x) sum += input[i];`
2. After the given tree: `if (t == 0) atomicAdd(total, partialSum[0]);`
3. Launcher: `blocks = blocks_per_sm * num_sms;` (one full wave; see ex04 Part C). Do not use `n` here.
4. Launch: `reduce_cascade<<<blocks, BLOCK_SIZE>>>(d_input, d_total, n);`

</details>

<details><summary>D · Hint 3: almost the answer</summary>

```cpp
// reduce_cascade
float sum = 0.0f;
for (int i = blockIdx.x * blockDim.x + t; i < n; i += blockDim.x * gridDim.x)
    sum += input[i];
partialSum[t] = sum;
// ... given tree ...
if (t == 0) atomicAdd(total, partialSum[0]);

// launch_reduce_cascade
int blocks = blocks_per_sm * num_sms;
if (blocks == 0) return;
cudaMemset(d_total, 0, sizeof(float));
reduce_cascade<<<blocks, BLOCK_SIZE>>>(d_input, d_total, n);
```

</details>

## Common mistakes

| Symptom | Cause |
|---|---|
| B: `expected 2.000000, got nan` | the slide's `stride <= blockDim.x`: the last step read the NaN guard cell `partialSum[BLOCK_SIZE]`. Use `<`. (A load without `i < n` can also give `nan`; `./check.sh -m 10` then shows `Invalid __global__ read`.) |
| A: `expected 394.000000, got 392.000000` for n = 257 | you used `stride < blockDim.x` in #2, so the last step (adding the right half) never runs. #2 needs `<=` |
| A: `expected 710.000000, got 357.000000` for n = 511 | `partialSum[t]` instead of `partialSum[2*t]` (#2 works on location 2t) |
| A: `got nan` for n = 1, and memcheck shows `Invalid __global__ read` | a load without the `< n` check reads past the end of `input` |
| C: every block is wrong (e.g. `expected 396.000000, got 44.000000`), racecheck reports hazards | you used Option 1 (plain shared-memory steps with no barrier) instead of shuffles |
| C: `expected 2.000000, got 4.000000` for n = 1 | the shuffle loop starts at offset 32. A shuffle with offset ≥ 32 returns the lane's own value, so `v` doubles. Start at 16 |
| C: many blocks wrong, racecheck error on the line `float v = ...` | the `__syncthreads()` before `if (t < 32)` was removed |
| D: `reduce_cascade<<<3, 256>>>, n = 257: expected 374, got 376` | grid-stride step is `blockDim.x` instead of `blockDim.x * gridDim.x`: blocks add each other's elements |
| D: `reduce_cascade<<<184, 256>>>, n = 1: expected 1, got 0` | `*total += partialSum[0]` instead of `atomicAdd`: updates from different blocks overwrite each other |
| D: `launch_reduce_cascade, n = 1: expected 1, got 3.39615136e+38` | `blocks` is still 0, so the launcher returns before zeroing and launching |

## Check yourself (exam style)

1. The lecture analyses a reduction tree for N = 1,000,000 inputs. How many parallel steps and how many additions does it take? What is the average parallelism, what is the peak, and why does the lecture call this "not resource-efficient"? Is it work-efficient?
   <details><summary>Answer</summary>Steps: log2(1,000,000) ≈ 20. Additions: n/2 + n/4 + ... + 1 = n − 1 = 999,999. Average parallelism = (n − 1) / log n ≈ 1,000,000 / 20 = 50,000. Peak = n/2 = 500,000 (the first step). You must provide resources for 500,000 parallel additions, but on average only 50,000 are used, which is not resource-efficient. It **is** work-efficient: n − 1 additions, the same as the sequential loop.</details>
2. With sequential addressing (#4) and a 1024-thread block, which steps are free of divergence, and which diverge? What changes in Part C?
   <details><summary>Answer</summary>The first 5 steps have 512, 256, 128, 64 and 32 active threads. These are consecutive, so every warp is either fully active or fully idle: no divergence. The last 5 steps (16, 8, 4, 2, 1 active threads) happen inside warp 0, which then diverges. In Part C those last steps run as shuffles that all 32 lanes execute together: no `if (t < stride)`, no barrier, no shared memory. Some lanes compute values nobody uses, but that costs nothing extra, and the other warps no longer run those iterations at all.</details>
3. The lecture asks: "Why do we not need another barrier at the end of the reduction loop?" (The loop has `__syncthreads()` at the **top** of each iteration.)
   <details><summary>Answer</summary>A barrier is needed only when a thread reads a value that **another** thread wrote. After the last iteration, only thread 0 reads `partialSum[0]`, and thread 0 wrote it itself in that last iteration. A thread always sees its own writes. The barrier at the top of each iteration already separates the previous iteration's writes (or the initial load) from this iteration's reads.</details>
4. The lecture says #3 has 2-way bank conflicts in the first iteration and 4-way in the second. Show why with 32 banks of 4 bytes. Why does #4 have none?
   <details><summary>Answer</summary>Bank = (word index) mod 32. Step 1 (stride 1): thread t writes `partialSum[2t]`, so threads t and t + 16 hit the same bank (2t and 2t + 32): 2-way. Step 2: `index = 4t`, so threads t, t+8, t+16, t+24 share a bank: 4-way. Each further step doubles it. In #4, thread t accesses `partialSum[t]` and `partialSum[t + stride]`: consecutive threads use consecutive words, so 32 different banks. This is why #3 was slower than #4 in the `[INFO]` table.</details>
5. Explain work efficiency vs cost efficiency, and how algorithm cascading fixes the cost. How does the `[INFO]` table support it?
   <details><summary>Answer</summary>The tree does n − 1 additions (work-efficient). But with one thread per element, cost = processors × time = O(n) × O(log n) = O(n log n): not cost-efficient. Cascading uses O(n / log n) threads. Each first adds O(log n) elements sequentially, then the threads run the tree in O(log n) steps. Cost = O(n / log n × log n) = O(n). In practice we use even fewer threads: 70,656 threads for 2^26 elements (about 950 each). In the table, Part D with the fixed grid (0.57 ms) was about 1.6–1.75x faster than the same kernel launched with one element per thread (0.91–1.00 ms in our runs).</details>
6. Reduction does about 0.25 FLOP per byte. What does that tell you about how to judge your kernel? What two assumptions does the slide's Option 1 make, and why are they unsafe?
   <details><summary>Answer</summary>One addition per 4-byte float = 0.25 FLOP/byte. The kernel is memory-bound, so judge it by GB/s against the DRAM peak (about 504 GB/s on the RTX 4070), not by FLOP/s. Part D reached about 469 GB/s, about 93 %. Option 1 assumes (a) the 32 lanes of a warp execute each line in lock-step, and (b) each `+=` is written to shared memory before the next line reads it. Since Volta, independent thread scheduling breaks (a): lanes may be at different lines. Without `volatile`, the compiler breaks (b) by keeping values in registers. When we copied Option 1 from the slide into Part C, every block sum was wrong on this GPU, and racecheck reported hazards. Option 2 avoids shared memory in the last warp: `__shfl_down_sync` exchanges registers in one synchronized instruction.</details>
