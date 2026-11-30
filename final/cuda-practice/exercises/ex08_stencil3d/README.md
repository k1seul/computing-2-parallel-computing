# ex08 — 3D 7-point stencil: basic and shared-memory tiled  ★☆☆

**Lecture:** *Parallel Patterns (Convolution and Stencil)*, slides "Stencil (7-point, 3D)" → "Parallel Stencil (3D)" → "Shared Memory Tiling" (the OP/B slide and the kernel slide).
**Do first:** [ex07_conv2d_tiled](../ex07_conv2d_tiled/README.md) (input tiling in 2D). **Optional warm-up:** midterm [ex05_stencil_shared](../../../../midterm/cuda-practice/exercises/ex05_stencil_shared/README.md) (a 1D stencil with a halo).

## What you will learn

- The lecture's 7-point 3D stencil: which neighbour gets which coefficient, and the `i = z, j = y, k = x` mapping.
- How to flatten `in[i][j][k]` to `in[i*N*N + j*N + k]`.
- Why only the **interior** points `1 .. N-2` are written.
- The shared-memory tiled stencil (PMPP Fig 8.8): an 8x8x8 input tile, 6x6x6 outputs.
- The lecture's **OP/B** numbers (9.5 vs 171.5) and why 3D stencil tiling pays off less than convolution tiling.

## The picture

One output point and its six neighbours (`N = 5`, interior points are 1..3 in every dimension):

```
                  in[i-1][j][k]  (c5)          i = z = plane
                        |                      j = y = row
  in[i][j][k-1] -- in[i][j][k] -- in[i][j][k+1]          k = x = column
       (c1)       |    (c0)          (c2)
                  in[i][j-1][k] (c3)  and  in[i][j+1][k] (c4)
                        |
                  in[i+1][j][k]  (c6)

flat index of in[i][j][k] = i*N*N + j*N + k
   k-1, k+1  ->  1 float away         (same row)
   j-1, j+1  ->  N floats away        (row above / below)
   i-1, i+1  ->  N*N floats away      (plane before / after)
```

Tiled version, one dimension shown (`OUT_TILE_DIM = 6`, `IN_TILE_DIM = 8`):

```
thread tx:          0   1   2   3   4   5   6   7
block 0 loads k:   -1   0   1   2   3   4   5   6     (k = -1 is outside: not loaded, never used)
block 1 loads k:    5   6   7   8   9  10  11  12     (block b starts at b*6 - 1)
computes?           -   x   x   x   x   x   x   -     only tx = 1..6, and only if k is interior
```

In 3D the block is 8 x 8 x 8 = **512 threads**. All 512 load one point; only 6 x 6 x 6 = **216** compute.

## Tasks

| Part | Write | Test line |
|---|---|---|
| A | `stencil_basic`: two indices, the interior test, the 7-term formula | `A: stencil_basic` |
| B | `stencil_tiled`: two indices, the load, the barrier, the `compute` test; and `launch_stencil_tiled` | `B: stencil_tiled + launch_stencil_tiled` |
| C | `op_per_byte_bound` and `tile_load_ratio_3d` (one line each) | `C: op_per_byte_bound + tile_load_ratio_3d` |

```bash
./check.sh 08        # build + test
./check.sh -r 08     # also run racecheck (catches a missing __syncthreads in Part B)
./check.sh -m 08     # also run memcheck (catches reads outside the grid)
./check.sh -s 08     # run the reference solution instead
```

The test uses `N` = 3, 4, 1, 2, 7, 17, 64, 130 and seven **different** random coefficients, so mixing up `c3` and `c4` is caught. `out` starts filled with a sentinel (`nan`), and the test checks that every boundary point still holds it.

## Hints

Open one hint at a time. Try to write code after each one before you open the next.

### Part A

<details><summary>A · Hint 1: the idea</summary>

One thread per grid point. The x index of the thread is the column `k`, y is the row `j`, z is the plane `i`. This way consecutive threads of a warp (consecutive x) read consecutive floats, which is coalesced.

A thread whose point is on the boundary (any index equal to 0 or N-1) does nothing: its neighbours would be outside the grid. The lecture's kernel has exactly this `if`.

</details>

<details><summary>A · Hint 2: the steps</summary>

1. `j = blockIdx.y * blockDim.y + threadIdx.y;` and `k = blockIdx.x * blockDim.x + threadIdx.x;`
2. `if (i >= 1 && i < N - 1 && j >= 1 && j < N - 1 && k >= 1 && k < N - 1) { ... }`
3. Inside: translate each `in[a][b][c]` of the header formula to `in[a*N*N + b*N + c]`. For example `in[i][j-1][k]` is `in[i*N*N + (j-1)*N + k]`.
4. Store into `out[i*N*N + j*N + k]`.

</details>

<details><summary>A · Hint 3: almost the answer</summary>

```cpp
int j = blockIdx.y * blockDim.y + threadIdx.y;
int k = blockIdx.x * blockDim.x + threadIdx.x;
if (i >= 1 && i < N - 1 && j >= 1 && j < N - 1 && k >= 1 && k < N - 1) {
    out[i*N*N + j*N + k] = c0 * in[i*N*N + j*N + k]
                         + c1 * in[i*N*N + j*N + (k - 1)]
                         + c2 * in[i*N*N + j*N + (k + 1)]
                         + c3 * in[i*N*N + (j - 1)*N + k]
                         + c4 * in[i*N*N + (j + 1)*N + k]
                         + c5 * in[(i - 1)*N*N + j*N + k]
                         + c6 * in[(i + 1)*N*N + j*N + k];
}
```

</details>

### Part B

<details><summary>B · Hint 1: the idea</summary>

Same plan as ex07, one dimension more and a halo of exactly 1. The block is the **input** tile: 8 threads per dimension. Neighbouring blocks overlap by 2 points, so block `b` starts at `b * OUT_TILE_DIM - 1`, not at `b * IN_TILE_DIM`.

Phase 1: each thread copies its point into `in_s[tz][ty][tx]` (if the point exists). Barrier. Phase 2: a thread computes only if its point is interior in the **grid** and the thread is not on the **halo** of the tile (otherwise `tx - 1` or `tx + 1` would leave the tile).

</details>

<details><summary>B · Hint 2: the steps</summary>

1. `j = blockIdx.y * OUT_TILE_DIM + ty - 1;` and `k = blockIdx.x * OUT_TILE_DIM + tx - 1;`
2. `if (i >= 0 && i < N && j >= 0 && j < N && k >= 0 && k < N) in_s[tz][ty][tx] = in[i*N*N + j*N + k];`
3. `__syncthreads();` (no `return` before it).
4. `compute = (1 <= i, j, k < N-1) && (1 <= tz, ty, tx < IN_TILE_DIM - 1)`, written out with `&&`.
5. Launch: `dim3 block(IN_TILE_DIM, IN_TILE_DIM, IN_TILE_DIM);` and `g = ceil(N / OUT_TILE_DIM)` blocks in each of x, y, z.

</details>

<details><summary>B · Hint 3: almost the answer</summary>

```cpp
int j = blockIdx.y * OUT_TILE_DIM + ty - 1;
int k = blockIdx.x * OUT_TILE_DIM + tx - 1;
if (i >= 0 && i < N && j >= 0 && j < N && k >= 0 && k < N)
    in_s[tz][ty][tx] = in[i*N*N + j*N + k];
__syncthreads();
bool compute = (i >= 1 && i < N - 1 && j >= 1 && j < N - 1 && k >= 1 && k < N - 1) &&
               (tz >= 1 && tz < IN_TILE_DIM - 1 && ty >= 1 && ty < IN_TILE_DIM - 1 &&
                tx >= 1 && tx < IN_TILE_DIM - 1);

// launch_stencil_tiled
dim3 block(IN_TILE_DIM, IN_TILE_DIM, IN_TILE_DIM);
int g = (N + OUT_TILE_DIM - 1) / OUT_TILE_DIM;
dim3 grid(g, g, g);
```

</details>

### Part C

<details><summary>C · Hint 1: the idea</summary>

`op_per_byte_bound`: per output there is one multiply and one add per input point. In the best case each input float (4 bytes) is loaded once per output. Divide operations by bytes.

`tile_load_ratio_3d`: a cube of side `T + 2` is loaded to compute a cube of side `T`. Divide the two volumes.

</details>

<details><summary>C · Hint 2: the steps</summary>

1. `2.0 * points / 4` (19 → 9.5, 343 = 7·7·7 → 171.5).
2. `in = T + 2`, ratio = `in³ / T³`, computed in `double` (6 → 512 / 216 = 2.37).

</details>

<details><summary>C · Hint 3: almost the answer</summary>

```cpp
double op_per_byte_bound(int points) { return 2.0 * points / sizeof(float); }

double tile_load_ratio_3d(int out_tile_dim) {
    double in = out_tile_dim + 2, out = out_tile_dim;
    return (in * in * in) / (out * out * out);
}
```

</details>

## Common mistakes

| Symptom | Cause |
|---|---|
| `boundary point out[...] was written` | interior test uses `< N` instead of `< N - 1` (or `>= 0` instead of `>= 1`); in Part B the grid part (a) of `compute` is missing |
| `mismatch at out[1][1][1] ... (N = 3)` with a wrong value | a coefficient goes with the wrong neighbour (for example `c3` and `c4` swapped), or a `N*N` / `N` factor is wrong in an index |
| B: `CUDA error ... an illegal memory access` | part (b) of `compute` is missing: a halo thread reads `in_s[..][..][-1]` or `[8]` |
| B: correct for small `N`, `failing case: N = 64` with many `nan` | grid computed with `IN_TILE_DIM` instead of `OUT_TILE_DIM` (some output tiles have no block) |
| B: wrong from the second tile on | used `blockIdx * blockDim` instead of `blockIdx * OUT_TILE_DIM` |
| B fails randomly / racecheck error | missing `__syncthreads()` |
| C gives 0 or a whole number | integer division: compute in `double` |

Swapping the axes (for example `k` from `threadIdx.z`) still passes: every point is computed, just by a different thread. It is slow, because a warp then reads floats `N*N` apart instead of next to each other.

## Check yourself (exam style)

1. A 3D stencil with 3 points on each side of the centre is a 19-point stencil (lecture). How many operations per output, and what is the OP/B upper bound? What is it for a 7x7x7 convolution?
   <details><summary>Answer</summary>19 · 2 = 38 operations per output; 38 / 4 = 9.5 OP/B. A 7x7x7 convolution has 343 points: 686 / 4 = 171.5 OP/B. The stencil has much less work per loaded value, so tiling helps it less.</details>
2. In the tiled kernel with `IN_TILE_DIM = 8`: how many threads per block, how many compute, and what fraction only load?
   <details><summary>Answer</summary>512 threads, 6³ = 216 compute, 296 / 512 = 58% only load.</details>
3. Why not make the 3D tile bigger, say `IN_TILE_DIM = 32` like a 2D tile? What is the largest cube that fits in one block, and its load ratio?
   <details><summary>Answer</summary>32³ = 32,768 threads, far above the 1,024-thread limit. The largest cube is 10³ = 1,000 threads (OUT_TILE_DIM = 8), ratio 1000 / 512 = 1.95: almost 2 loads per output. Thread coarsening (ex09) gets around this limit.</details>
4. For the 7-point stencil with `OUT_TILE_DIM = 6`, what OP/B does the tiled kernel actually reach (each loaded value counted once)? Compare with the bound.
   <details><summary>Answer</summary>Per block: 216 outputs · 14 ops = 3,024 ops; 512 loads · 4 B = 2,048 B; 3024 / 2048 = 1.48 OP/B, well below the 7 · 2 / 4 = 3.5 OP/B bound. The halo is a large part of a small 3D tile.</details>
5. Each input value of the 7-point stencil is used by how many outputs? Compare with a 3x3 2D convolution (the lecture's comparison).
   <details><summary>Answer</summary>7 outputs (itself and its six neighbours), compared with 9 for a 3x3 convolution and 343 for a 7x7x7 one. Less reuse per value means less to gain from staging it in shared memory.</details>
6. In the `[INFO]` timing the tiled kernel is slower than the basic one on the RTX 4070 (about x0.6). Why?
   <details><summary>Answer</summary>The basic kernel already runs close to DRAM bandwidth: L1/L2 catch most of its 7-fold reuse, so it reads each point about once anyway. The tiled kernel loads 2.37 points per output, leaves 58% of its threads idle during the compute phase, and its 8-float rows give short, poorly coalesced accesses.</details>
