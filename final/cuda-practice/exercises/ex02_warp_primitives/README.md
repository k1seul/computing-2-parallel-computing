# ex02 — Warp-level primitives: shuffle, reduce, atomics, `__syncwarp`  ★☆☆

**Lecture:** *Thread Execution Efficiency 2*, slides "Synchronizing Threads" (warp-level) → "Warp-Level Synchronization" → "Shuffle Collectives" → "Atomic Operations" → "Example: Global Min/Max (Naive)" → "Put Together: Warp-Level and Atomic". Part B uses the slide "Warp-Shuffling Scan" from *Parallel Patterns (Scan)*.
**Optional warm-up:** midterm [ex09_reduction](../../../../midterm/cuda-practice/exercises/ex09_reduction/README.md) (Part D there: `warp_sum` with `__shfl_down_sync`).

## What you will learn

- How threads of a warp exchange **registers** with `__shfl_xor_sync` and `__shfl_up_sync`, with no shared memory.
- The difference between a **down** reduction (only lane 0 gets the total) and an **xor butterfly** (every lane gets it).
- The lecture's warp + atomic pattern for a global maximum: `__reduce_max_sync`, then **one** `atomicMax` per warp.
- Why `__syncwarp()` is needed between a shared-memory write and a read by **another** lane of the same warp.

## The picture

Butterfly (`__shfl_xor_sync`), shown for 8 lanes. Each lane adds the value of lane `lane ^ offset`:

```
lane:        0    1    2    3    4    5    6    7
start:       a    b    c    d    e    f    g    h
offset 4:   a+e  b+f  c+g  d+h  e+a  f+b  g+c  h+d      (0<->4, 1<->5, ...)
offset 2:   a+e+c+g  ...  (0<->2, 1<->3, 4<->6, 5<->7)
offset 1:   all 8 lanes hold a+b+c+d+e+f+g+h
```

With `__shfl_down_sync` (the midterm), lane k adds lane k + offset. After 5 steps **only lane 0** has the full sum; the other lanes hold partial sums.

Warp scan (`__shfl_up_sync`), 8 lanes, all values 1:

```
lane:            0  1  2  3  4  5  6  7
start:           1  1  1  1  1  1  1  1
d = 1 (lane>=1): 1  2  2  2  2  2  2  2
d = 2 (lane>=2): 1  2  3  4  4  4  4  4
d = 4 (lane>=4): 1  2  3  4  5  6  7  8    <- inclusive prefix sums
```

Part D (the lecture's 4 × 8 example): thread t writes `smem[t/8][t%8]`, so the array holds 0 … 31 row by row. Thread t then reads `smem[t%4][t/4]`:

```
smem:  0  1  2  3  4  5  6  7          who reads it:  0  4  8 12 16 20 24 28
       8  9 10 11 12 13 14 15                         1  5  9 13 17 21 25 29
      16 17 18 19 20 21 22 23                         2  6 10 14 18 22 26 30
      24 25 26 27 28 29 30 31                         3  7 11 15 19 23 27 31
```

Thread 1 reads `smem[1][0]`, which thread 8 wrote. So `out[t] = in[(t % 4) * 8 + t / 4]`.

The slide's second table has three typos: it shows `1 5 10 13`, `2 6 11 14` and `3 7 12 15`. The correct rows are shown above.

## Tasks

| Part | Write | Test line |
|---|---|---|
| A | 1 line in `warp_allreduce_sum` | `A: warp_allreduce_sum` |
| B | 2 lines in `warp_inclusive_scan` | `B: warp_inclusive_scan` |
| C | 3 lines in `global_max_warp` | `C: global_max_warp` |
| D | 3 lines in `warp_transpose` | `D: warp_transpose` |

```bash
./check.sh 02        # build + test
./check.sh -r 02     # also run racecheck: the ONLY way to catch a missing __syncwarp in Part D
./check.sh -s 02     # run the reference solution instead
```

`__reduce_max_sync` needs compute capability 8.0 or newer. The RTX 4070 is 8.9.

## Hints

Open one hint at a time. Try to write code after each one before you open the next.

### Part A

<details><summary>A · Hint 1: the idea</summary>

In step `offset`, every lane pairs with lane `lane ^ offset` and both add each other's value. Both partners compute the same sum, so after the step they hold the same number. After the 5 steps (16, 8, 4, 2, 1), every lane has combined with every other lane.

</details>

<details><summary>A · Hint 2: the steps</summary>

1. The loop is given: `offset = 16, 8, 4, 2, 1`.
2. In the body: read the partner's `v` with `__shfl_xor_sync(FULL_MASK, v, offset)` and add it to your own `v`.
3. All 32 lanes call the function (the kernel pads with 0), so `FULL_MASK` is correct.

</details>

<details><summary>A · Hint 3: almost the answer</summary>

```cpp
for (int offset = 16; offset > 0; offset /= 2)
    v += __shfl_xor_sync(FULL_MASK, v, offset);
return v;
```

</details>

### Part B

<details><summary>B · Hint 1: the idea</summary>

This is the Kogge-Stone scan, but the "array" is the 32 registers of a warp. In step `d`, lane k adds the value that lane k − d had **before** this step. A shuffle gives you exactly that, because every lane reads at the same moment.

Lanes with `lane < d` have no lane k − d. `__shfl_up_sync` gives them their own value back, so they must not add it.

**Partial last warp:** the kernel pads lanes with `i >= n` with 0 and lets them take part. A scan only moves values **upward**, and the padded lanes are at the top of the warp, so they never change a valid lane. Padding keeps `FULL_MASK` correct, because all 32 lanes really execute the shuffle. The alternative is to build a mask of the valid lanes with `__ballot_sync`, which is more work for no gain here.

</details>

<details><summary>B · Hint 2: the steps</summary>

1. Inside the loop: `float t = __shfl_up_sync(FULL_MASK, v, d);` executed by **every** lane.
2. Then `if (lane >= d) v += t;`
3. Do not put the shuffle inside the `if`. Lanes named in the mask must call it.

</details>

<details><summary>B · Hint 3: almost the answer</summary>

```cpp
int lane = threadIdx.x % 32;
for (int d = 1; d < 32; d *= 2) {
    float t = __shfl_up_sync(FULL_MASK, v, d);
    if (lane >= d) v += t;
}
return v;
```

The slide's version is the same loop, with `tid % 32` instead of `lane`. The slide also reads `d_data[...]` without a bounds check (that is only safe when n is a multiple of the block size), and it declares `__shared__ float temp[32]` but never uses it.

</details>

### Part C

<details><summary>C · Hint 1: the idea</summary>

The naive kernel does one atomic per element, all on the same address. Instead, let the 32 lanes of a warp agree on their maximum first, in registers. Then one lane per warp does the atomic: 32 times fewer atomics.

Lanes past the end of the array still have to take part in `__reduce_max_sync`, because `FULL_MASK` names them. Give them a value that can never be the maximum.

</details>

<details><summary>C · Hint 2: the steps</summary>

1. `int v = (i < n) ? values[i] : INT_MIN;` Not 0: if every value is negative, 0 would win.
2. `int warpMax = __reduce_max_sync(FULL_MASK, v);`: every lane gets the warp's maximum.
3. `if ((threadIdx.x & 31) == 0) atomicMax(result, warpMax);`

</details>

<details><summary>C · Hint 3: almost the answer</summary>

```cpp
int i = blockIdx.x * blockDim.x + threadIdx.x;
int v = (i < n) ? values[i] : INT_MIN;
int warpMax = __reduce_max_sync(FULL_MASK, v);
if ((threadIdx.x & 31) == 0)
    atomicMax(result, warpMax);
```

(The lecture's naive slide has no `n` and no bounds check. The given `global_max_naive` adds `if (i < n)`.)

</details>

### Part D

<details><summary>D · Hint 1: the idea</summary>

Write, wait, read. Each thread reads a cell that a **different** thread wrote. Since Volta, the 32 lanes of a warp are not guaranteed to run in lock-step, so one lane may reach the read before another lane has written. `__syncwarp()` is a barrier for the lanes of one warp, and it also makes their shared-memory writes visible to each other.

</details>

<details><summary>D · Hint 2: the steps</summary>

1. `smem[y1][x1] = val;`
2. `__syncwarp();`
3. `val = smem[y2][x2];`
4. Run `./check.sh -r 02`. Without step 2 the normal test usually still passes, but racecheck reports a hazard.

</details>

<details><summary>D · Hint 3: almost the answer</summary>

```cpp
smem[y1][x1] = val;
__syncwarp();
val = smem[y2][x2];
```

</details>

## Common mistakes

| Symptom | Cause |
|---|---|
| A: lane 0 is right, other lanes `mismatch` | used `__shfl_down_sync`: only lane 0 ends with the total |
| A or B: every element equals its input | the loop body is still empty |
| B: `mismatch at [0]`, values far too big | added `t` without `if (lane >= d)`: lanes below d add their own value again in every step |
| B: lane 0 right, wrong values from lane 1 on | the shuffle is inside `if (lane >= d)`: the low lanes named in `FULL_MASK` never call it, so they never provide their value (undefined behavior) |
| C: `n = 1000 (all negative): expected max -69, got 0` | padded with 0 instead of `INT_MIN` |
| C: `expected max ..., got -2147483648` | no `atomicMax`, or the condition for lane 0 is wrong |
| D: all PASS, but `racecheck reported errors` | missing `__syncwarp()` between the write and the read |

## Check yourself (exam style)

1. After the 5 steps of a `__shfl_down_sync` reduction and of a `__shfl_xor_sync` reduction, which lanes hold the warp total?
   <details><summary>Answer</summary>Down: only lane 0 (lane k only ever adds lanes above it, and values never move back down). Xor: all 32 lanes. In every step the two partners compute the same sum.</details>
2. In `warp_inclusive_scan`, lane 2 executes `__shfl_up_sync(FULL_MASK, v, 4)`. What does it get, and what must it do with it?
   <details><summary>Answer</summary>There is no lane 2 − 4, so it gets its own `v` back unchanged. It must not add it (`lane >= d` is false), or it would double its value.</details>
3. How many steps and how many additions does the warp scan need for 32 elements, compared with a sequential scan?
   <details><summary>Answer</summary>log2(32) = 5 steps (d = 1, 2, 4, 8, 16). Additions: 31 + 30 + 28 + 24 + 16 = 129 (lanes with lane ≥ d), against 31 for a sequential scan. That is the usual Kogge-Stone trade: more work, but only 5 parallel steps.</details>
4. n = 2^24. How many `atomicMax` operations do the naive and the warp-level kernels perform? Why were their times almost the same in the `[INFO]` line?
   <details><summary>Answer</summary>Naive: 16,777,216 atomics, all on one address, so they queue up (the lecture's "whole machine queuing on a single location"). Warp version: 2^24 / 32 = 524,288. On this GPU both took about 0.3–0.5 ms, because nvcc already compiles an `atomicMax` on a single address into a warp reduction (`REDUX`) plus one atomic per warp. You can check with `cuobjdump -sass build/ex02_warp_primitives_solution | grep REDUX`. The idea still matters on hardware and compilers that do not do this, and for addresses that are not the same in every lane.</details>
5. Why can the lanes with `i >= n` not simply `return` before `__reduce_max_sync(0xffffffff, v)`?
   <details><summary>Answer</summary>The mask says all 32 lanes take part. If some of them have exited, the call names lanes that never arrive, which is undefined behavior (wrong results or a hang). Either keep all lanes and give the extra ones `INT_MIN`, or pass a mask of only the valid lanes (e.g. from `__ballot_sync(0xffffffff, i < n)` taken before any lane exits).</details>
6. `x[0] += i;` is executed by every thread of the lecture's `race` kernel. Why is the result wrong, and what does `atomicAdd(&x[0], i)` change?
   <details><summary>Answer</summary>`+=` is three steps: read, add, write. Two threads can read the same old value, and then one update is lost. `atomicAdd` does the read-modify-write as one indivisible operation, so all updates land (in an unspecified order). It returns the old value. A barrier like `__syncthreads()` would not fix this.</details>
