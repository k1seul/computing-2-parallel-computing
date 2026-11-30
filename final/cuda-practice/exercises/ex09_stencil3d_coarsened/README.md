# ex09 — 3D stencil: thread coarsening and register tiling  ★★★

**Lecture:** *Parallel Patterns (Convolution and Stencil)*, slides "Thread Coarsening" (three slides) → "Register Tiling" → "Performance Considerations". The code follows PMPP Fig 8.10 and Fig 8.12.
**Do first:** [ex08_stencil3d](../ex08_stencil3d/README.md). Same stencil, same coefficients, same boundary rule; the results must equal ex08 Part A.

## What you will learn

- **Thread coarsening in z**: a 2D block walks along z, and each thread computes a whole column of outputs.
- Why coarsening makes the tile **bigger without more threads** (32 x 32 instead of 8 x 8 x 8).
- The three-plane window `inPrev_s`, `inCurr_s`, `inNext_s`: how it rotates and why it needs **two** barriers.
- **Register tiling**: why `inPrev` and `inNext` can live in registers, and only `inCurr_s` must be shared.
- Reading lecture code critically: the slides have a `c3`/`c4` swap, uninitialised registers, and an `inNext_s` typo.

## The picture

Tile size, ex08 vs ex09:

```
ex08  3D block  8 x 8 x 8 = 512 threads, one input point each
      -> 6 x 6 x 6 = 216 outputs        loads per output: 512 / 216        = 2.37

ex09  2D block  32 x 32 = 1024 threads, looping over 30 planes (z is a loop, not threads)
      -> 30 x 30 x 30 = 27,000 outputs  loads per output: 32*32*32 / 27000 = 1.21
      each inner thread computes 30 outputs (one per plane)
```

The window that slides along z (one block, planes `i - 1`, `i`, `i + 1`):

```
before the loop:   inPrev_s <- plane iStart-1      inCurr_s <- plane iStart
iteration i:       STEP 1  inNext_s <- plane i+1   (the only new global load)
                   STEP 2  __syncthreads()
                   STEP 3  compute plane i from inPrev_s, inCurr_s, inNext_s
                   STEP 4  __syncthreads()
                   STEP 5  inPrev_s <- inCurr_s,  inCurr_s <- inNext_s   (each thread: its own [ty][tx])
```

What thread `(tx, ty)` reads while computing plane `i`:

```
                     inCurr_s[ty-1][tx]
inCurr_s[ty][tx-1]   inCurr_s[ty][tx]   inCurr_s[ty][tx+1]    <- 4 in-plane neighbours: written by OTHER threads
                     inCurr_s[ty+1][tx]

inPrev_s[ty][tx]  and  inNext_s[ty][tx]                        <- same [ty][tx]: only THIS thread reads them
```

The second group is the whole idea of Part B: data that only one thread uses does not need shared memory.

## Tasks

| Part | Write | Test line |
|---|---|---|
| A | `stencil_coarsened`: load plane `i+1`, two barriers, the `compute` test, the rotation | `A: stencil_coarsened` |
| B | `stencil_register_tiled`: the same five steps with registers, plus the three z-column terms | `B: stencil_register_tiled` |

```bash
./check.sh 09        # build + test
./check.sh -r 09     # racecheck: RUN THIS. A missing barrier can still pass the plain test.
./check.sh -s 09     # run the reference solution instead
```

The launch functions are given: blocks of 32 x 32 x 1 threads, `ceil(N / 30)` blocks in x, y and z. The test uses `N` = 3, 4, 1, 2, 17, 30, 31, 32, 61, 64, 130 (30, 31, 32, 61 cross tile edges).

## Hints

Open one hint at a time. Try to write code after each one before you open the next.

### Part A

<details><summary>A · Hint 1: the idea</summary>

Think of ex08 Part B with the z dimension of the block replaced by a `for` loop. At every step the formula needs three planes: `i - 1`, `i`, `i + 1`. Two of them are already in shared memory from the previous step, so only plane `i + 1` is loaded. After computing, the window moves up by one plane: what was "current" becomes "previous", what was "next" becomes "current".

Two barriers, for two different hazards:
- **before computing**: the neighbours' entries of `inCurr_s` (written by their rotation or their first load) must be visible (read-after-write);
- **before rotating**: a neighbour may still be reading your `inCurr_s[ty][tx]` for plane `i`; you must not overwrite it with plane `i + 1` yet (write-after-read).

</details>

<details><summary>A · Hint 2: the steps</summary>

1. `if (i + 1 >= 0 && i + 1 < N && jk_inside) inNext_s[ty][tx] = in[(i + 1)*N*N + j*N + k];`
2. `__syncthreads();`
3. `compute = (i, j, k all in [1, N-1)) && (ty, tx both in [1, IN_TILE_DIM - 1))`
4. `__syncthreads();`
5. `inPrev_s[ty][tx] = inCurr_s[ty][tx];` **then** `inCurr_s[ty][tx] = inNext_s[ty][tx];` The order matters.

All threads of the block run the same number of loop iterations, so every thread reaches both barriers. Do not `return` or `break` inside the loop.

</details>

<details><summary>A · Hint 3: almost the answer</summary>

```cpp
for (int i = iStart; i < iStart + OUT_TILE_DIM; ++i) {
    if (i + 1 >= 0 && i + 1 < N && jk_inside)
        inNext_s[ty][tx] = in[(i + 1) * N * N + j * N + k];
    __syncthreads();
    bool compute = (i >= 1 && i < N - 1 && j >= 1 && j < N - 1 && k >= 1 && k < N - 1) &&
                   (ty >= 1 && ty < IN_TILE_DIM - 1 && tx >= 1 && tx < IN_TILE_DIM - 1);
    if (compute) { /* given formula */ }
    __syncthreads();
    inPrev_s[ty][tx] = inCurr_s[ty][tx];
    inCurr_s[ty][tx] = inNext_s[ty][tx];
}
```

</details>

### Part B

<details><summary>B · Hint 1: the idea</summary>

Look at the "what thread `(tx, ty)` reads" picture. `inPrev_s[ty][tx]` and `inNext_s[ty][tx]` are read by exactly one thread, the one that also loaded them. So they can be ordinary local variables, which live in registers. `inCurr_s` is still needed in shared memory, because four other threads read each of its entries. Each thread also keeps its own current value in the register `inCurr` for the `c0` term.

The rotation now moves registers (`inPrev = inCurr; inCurr = inNext;`) and then **publishes** the new current value for the neighbours: `inCurr_s[ty][tx] = inNext;`. The two barriers stay, for the same two reasons as in Part A.

</details>

<details><summary>B · Hint 2: the steps</summary>

1. `if (i + 1 >= 0 && i + 1 < N && jk_inside) inNext = in[(i + 1)*N*N + j*N + k];`
2. `__syncthreads();`
3. Same `compute` test as Part A.
4. Inside: `v += c0 * inCurr + c5 * inPrev + c6 * inNext;`
5. `__syncthreads();`
6. `inPrev = inCurr; inCurr = inNext; inCurr_s[ty][tx] = inNext;`

</details>

<details><summary>B · Hint 3: almost the answer</summary>

```cpp
for (int i = iStart; i < iStart + OUT_TILE_DIM; ++i) {
    if (i + 1 >= 0 && i + 1 < N && jk_inside)
        inNext = in[(i + 1) * N * N + j * N + k];
    __syncthreads();
    bool compute = (i >= 1 && i < N - 1 && j >= 1 && j < N - 1 && k >= 1 && k < N - 1) &&
                   (ty >= 1 && ty < IN_TILE_DIM - 1 && tx >= 1 && tx < IN_TILE_DIM - 1);
    if (compute) {
        float v = /* given: c1..c4 terms from inCurr_s */;
        v += c0 * inCurr + c5 * inPrev + c6 * inNext;
        out[i * N * N + j * N + k] = v;
    }
    __syncthreads();
    inPrev = inCurr;
    inCurr = inNext;
    inCurr_s[ty][tx] = inNext;
}
```

</details>

## Common mistakes

| Symptom | Cause |
|---|---|
| Plain test passes, but `./check.sh -r 09` prints `Race reported between Write access ... and Read access` | one of the two `__syncthreads()` is missing |
| A: `mismatch at out[1][1][1] ... (N = 3)` | rotation in the wrong order: `inCurr_s = inNext_s` first, so `inPrev_s` receives plane `i + 1` instead of plane `i` |
| `mismatch` everywhere, with values that look plausible | `c3`/`c4` taken from the slide (`c3` with `[ty+1]`); the basic kernel uses `c3` for `j - 1` |
| B: `mismatch at out[1][1][1] ... (N = 3)` | rotation forgot `inCurr_s[ty][tx] = inNext`, so the neighbours still see the old plane |
| `boundary point out[...] was written` | `compute` is missing the grid test (a) |
| first failure at `N = 32` or larger, near a tile edge | `compute` is missing the halo test (b): a halo thread reads `inCurr_s[ty][32]` or `[-1]` |
| The kernel hangs (`timed out`) | a `return`/`break` inside the loop, so some threads never reach a barrier |

## Check yourself (exam style)

1. With `IN_TILE_DIM = 32`: how many threads per block, how many outputs per block, and how much shared memory do Part A and Part B use per block?
   <details><summary>Answer</summary>32 · 32 = 1,024 threads; 30 · 30 · 30 = 27,000 outputs (each of the 900 inner threads computes 30). Part A: 3 planes · 32 · 32 · 4 B = 12 KB. Part B: 1 plane = 4 KB.</details>
2. Why does thread coarsening let the tile be bigger without more threads? Why could a 32 x 32 x 32 tile not work with the ex08 design?
   <details><summary>Answer</summary>The z extent of the tile is covered by a loop, so the threads only cover x and y. A 3D block of 32³ would need 32,768 threads (the limit is 1,024), and holding the whole 32³ tile would need 128 KB of shared memory (more than the 99 KB a block can get on this GPU). Coarsening needs only three planes at any time (lecture: "does not require all input tiles to be present in the shared memory").</details>
3. How many input points does one coarsened block load per output, and how does it compare with ex08's 8 x 8 x 8 tile?
   <details><summary>Answer</summary>The block loads OUT_TILE_DIM + 2 = 32 planes of 32 × 32 = 32,768 points for 27,000 outputs: 1.21 loads per output, against 512 / 216 = 2.37 for ex08.</details>
4. Why can `inPrev_s` and `inNext_s` become registers, but `inCurr_s` cannot?
   <details><summary>Answer</summary>The c5 and c6 terms read `[ty][tx]`, the thread's own column, so each inPrev/inNext element is used by only one thread (lecture "Register Tiling"). `inCurr_s[ty][tx]` is also read by the four in-plane neighbours (tx ± 1, ty ± 1), and registers cannot be read by other threads.</details>
5. What goes wrong if you remove the barrier between the compute step and the rotation?
   <details><summary>Answer</summary>A write-after-read race: a fast thread overwrites its `inCurr_s[ty][tx]` with plane i + 1 while a slower neighbour still reads it for plane i, so the neighbour uses the wrong plane. It may not show up in every run; racecheck reports it.</details>
6. In our `[INFO]` runs on the RTX 4070 (N = 256): basic about 0.31 ms, ex08's 3D tile about 0.48 ms, coarsened about 0.40 ms, register-tiled about 0.35 ms. Explain the order.
   <details><summary>Answer</summary>Coarsened beats the 3D tile because it loads 1.21 instead of 2.37 points per output and fewer of its threads are idle. Register tiling is faster still: it reads c0, c5, c6 from registers, has no shared-memory plane copies in the rotation, and uses 4 KB instead of 12 KB of shared memory. The basic kernel is still the fastest, because the L1/L2 caches already give it most of the reuse that the tiling formulas assume only shared memory can give, so it runs close to DRAM bandwidth.</details>
