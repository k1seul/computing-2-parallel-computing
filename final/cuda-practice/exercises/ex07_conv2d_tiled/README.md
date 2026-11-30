# ex07 — 2D convolution: constant memory, input tiling, pitch  ★★☆

**Lecture:** *Parallel Patterns (Convolution and Stencil)*, slides "2D Convolution" → "Padding 2D Image Matrix" → "Row-Major Layout with Pitch" → "High-Level Tiling Strategy" → "Shifting from Output Coordinates to Input Coordinates" → "Taking Care of Boundaries" → "Some Threads Do Not Write Output" → "Bandwidth Analysis: In General for 2D".
**Do first:** [ex06_conv1d](../ex06_conv1d/README.md) (the same ideas in 1D). **Optional warm-up:** midterm [ex04_matrix_2d](../../../../midterm/cuda-practice/exercises/ex04_matrix_2d/README.md) (2D grids) and [ex07_matmul_tiled](../../../../midterm/cuda-practice/exercises/ex07_matmul_tiled/README.md) (2D shared-memory tiles).

## What you will learn

- How a 2D mask `M[i][j]` slides over an image, and how ghost cells work in 2D.
- How to upload a 2D mask into a fixed-size `__constant__` array (the row length matters).
- The lecture's **2D input tiling**: block = input tile, `I = TILE_SIZE + MASK_WIDTH - 1` threads per side, `row_o/col_o` vs `row_i/col_i`.
- The 2D **bandwidth-reduction** formula and the lecture's table.
- What a **pitch** is and how `cudaMallocPitch` / `cudaMemcpy2D` change the indexing.

## The picture

The lecture's example: a 5x5 image `N = 1..25` and a 3x3 cross-shaped mask (`W = 3`, `r = 1`):

```
N:                     M:          P[2][2] = 1*8 + 1*12 + 4*13 + 1*14 + 1*18 = 104
  1  2  3  4  5        0 1 0
  6  7 [8] 9 10        1 4 1       P[0][0] = (ghost)*1 + (ghost)*1 + 4*1 + 1*2 + 1*6 = 12
 11[12 13 14]15        0 1 0                  up         left        the ghosts count as 0
 16 17[18]19 20
 21 22 23 24 25
```

The test runs exactly this example first and prints `P[2][2]` if it is not 104.

Tiled version, drawn small: `TILE_SIZE = 4`, `W = 3`, so `I = 4 + 3 - 1 = 6` threads per side. Block `(bx, by) = (1, 0)`:

```
                col_i:  3  4  5  6  7  8         thread (tx, ty) loads N[row_i][col_i]
   row_i = -1:          g  g  g  g  g  g           row_i = 0*4 + ty - 1
   row_i =  0:          .  O  O  O  O  .           col_i = 1*4 + tx - 1
   row_i =  1:          .  O  O  O  O  .
   row_i =  2:          .  O  O  O  O  .         O = also an output pixel of this block
   row_i =  3:          .  O  O  O  O  .         . = halo pixel: loaded, not computed
   row_i =  4:          .  .  .  .  .  .         g = ghost (row -1 is outside): loads 0

36 threads load, 16 threads (tx < 4 && ty < 4) compute.
Thread (tx, ty) computes P[ty][4 + tx] from Ns[ty .. ty+2][tx .. tx+2].
```

With the lecture's numbers (`TILE_SIZE = 16`, `W = 5`) the block is 20 x 20 = 400 threads and 256 of them compute.

Pitch (slide "Row-Major Layout with Pitch"): a 3x3 matrix stored with pitch 4. `M[2][1]` is at `2 * 4 + 1 = 9`, not `2 * 3 + 1 = 7`.

```
memory:  M00 M01 M02  pad | M10 M11 M12  pad | M20 M21 M22  pad
index:    0   1   2    3  |  4   5   6    7  |  8   9  10   11
```

## Tasks

| Part | Write | Test line |
|---|---|---|
| A | `upload_mask` (about 4 lines) and `conv2d_basic` | `A: upload_mask + conv2d_basic` |
| B | `conv2d_tiled` and the two `dim3` in `launch_conv2d_tiled` | `B: conv2d_tiled + launch_conv2d_tiled` |
| C | `bandwidth_reduction_2d` (1–2 lines of arithmetic) | `C: bandwidth_reduction_2d` |
| D | `conv2d_basic_pitched` and the pitch line in `conv2d_pitched` | `D: conv2d_basic_pitched + conv2d_pitched` |

```bash
./check.sh 07        # build + test
./check.sh -r 07     # also run racecheck (catches a missing __syncthreads in Part B)
./check.sh -m 07     # also run memcheck (catches reads outside N)
./check.sh -s 07     # run the reference solution instead
```

Image sizes in the test: the 5x5 lecture example, then 1x1, 17x33, 33x17, 1x100, 100x1, 64x64, 1000x777, each with mask widths 1, 3, 5, 7. Do the parts in order: B and D reuse `upload_mask` from Part A.

## Hints

Open one hint at a time. Try to write code after each one before you open the next.

### Part A

<details><summary>A · Hint 1: the idea</summary>

`upload_mask`: `M` is declared as `M[7][7]`, so in memory one row of `M` is 7 floats long. The host mask is packed: one row is `mask_width` floats long. If you copy the host array straight into `M`, the second row of a 3x3 mask lands at `M[0][3..5]` instead of `M[1][0..2]`. Copy it into a host array with the shape of `M` first, then upload that.

`conv2d_basic`: this is ex06 with two loops instead of one. Each thread owns one output pixel `(row, col)`. Its window starts `mask_width / 2` rows above and `mask_width / 2` columns to the left. A term is skipped if its row **or** its column is outside the image.

</details>

<details><summary>A · Hint 2: the steps</summary>

1. `upload_mask`: two nested loops `padded[i][j] = h_mask[i * mask_width + j];`, then `cudaMemcpyToSymbol(M, padded, sizeof(padded));`
2. In the kernel: `if (row >= height || col >= width) return;`
3. `row_start = row - mask_width / 2;` and `col_start = col - mask_width / 2;`
4. Two loops over `i` (mask row) and `j` (mask column); `r = row_start + i`, `c = col_start + j`; add `N[r * width + c] * M[i][j]` only if `0 <= r < height` and `0 <= c < width`.
5. `P[row * width + col] = pvalue;` The row stride is `width` (columns per row), never `height`.

</details>

<details><summary>A · Hint 3: almost the answer</summary>

```cpp
// upload_mask
for (int i = 0; i < mask_width; i++)
    for (int j = 0; j < mask_width; j++)
        padded[i][j] = h_mask[i * mask_width + j];
cudaMemcpyToSymbol(M, padded, sizeof(padded));

// conv2d_basic
if (row >= height || col >= width) return;
int row_start = row - (mask_width / 2);
int col_start = col - (mask_width / 2);
float pvalue = 0.0f;
for (int i = 0; i < mask_width; i++) {
    for (int j = 0; j < mask_width; j++) {
        int r = row_start + i, c = col_start + j;
        if (r >= 0 && r < height && c >= 0 && c < width)
            pvalue += N[r * width + c] * M[i][j];
    }
}
P[row * width + col] = pvalue;
```

</details>

### Part B

<details><summary>B · Hint 1: the idea</summary>

Same plan as ex06 Design 2, now in x and y. The block has `I x I` threads, one per input pixel of the tile, where `I = TILE_SIZE + mask_width - 1`. Phase 1: **every** thread copies one input pixel (or 0 for a ghost) into `Ns[ty][tx]`. Barrier. Phase 2: the `TILE_SIZE x TILE_SIZE` threads in the top-left corner of the block each compute one output, reading only `Ns` and `M`.

`Ns[0][0]` holds the input pixel `mask_width / 2` rows above and `mask_width / 2` columns left of the block's first output. That is why thread `(tx, ty)` finds its whole window at `Ns[ty + i][tx + j]` with no extra offset.

The grid has one block per **output** tile, so `grid.x` counts tiles across the **width** (columns) and `grid.y` across the **height** (rows).

</details>

<details><summary>B · Hint 2: the steps</summary>

1. `row_o = blockIdx.y * TILE_SIZE + ty;` and `col_o = blockIdx.x * TILE_SIZE + tx;`
2. `row_i = row_o - mask_width / 2;` and `col_i = col_o - mask_width / 2;`
3. If `0 <= row_i < height` and `0 <= col_i < width`: `Ns[ty][tx] = N[row_i * width + col_i];` else `Ns[ty][tx] = 0.0f;`
4. `__syncthreads();` Every thread must reach it, so **no `return` before this line**.
5. `if (ty < TILE_SIZE && tx < TILE_SIZE && row_o < height && col_o < width)`: double loop `output += M[i][j] * Ns[i + ty][j + tx];`, then `P[row_o * width + col_o] = output;`
6. Launch: `int I = TILE_SIZE + mask_width - 1; dim3 block(I, I);` and `dim3 grid(ceil(width / TILE_SIZE), ceil(height / TILE_SIZE));` with integer ceil `(a + b - 1) / b`.

</details>

<details><summary>B · Hint 3: almost the answer</summary>

```cpp
int row_o = blockIdx.y * TILE_SIZE + ty;
int col_o = blockIdx.x * TILE_SIZE + tx;
int row_i = row_o - mask_width / 2;
int col_i = col_o - mask_width / 2;

if (row_i >= 0 && row_i < height && col_i >= 0 && col_i < width)
    Ns[ty][tx] = N[row_i * width + col_i];
else
    Ns[ty][tx] = 0.0f;
__syncthreads();

if (ty < TILE_SIZE && tx < TILE_SIZE && row_o < height && col_o < width) {
    float output = 0.0f;
    for (int i = 0; i < mask_width; i++)
        for (int j = 0; j < mask_width; j++)
            output += M[i][j] * Ns[i + ty][j + tx];
    P[row_o * width + col_o] = output;
}

// launch_conv2d_tiled
int I = TILE_SIZE + mask_width - 1;
dim3 block(I, I);
dim3 grid((width + TILE_SIZE - 1) / TILE_SIZE, (height + TILE_SIZE - 1) / TILE_SIZE);
```

</details>

### Part C

<details><summary>C · Hint 1: the idea</summary>

Count per output tile. Without tiling, each of the `TILE^2` outputs reads `W^2` inputs from global memory. With tiling, the block loads each of its `(TILE + W - 1)^2` inputs once. The ratio of the two is the reduction.

</details>

<details><summary>C · Hint 2: the steps</summary>

1. numerator = `tile * tile * mask_width * mask_width`
2. denominator = `(tile + mask_width - 1)` squared
3. Do the arithmetic in `double` (cast first). In `int`, `64 * 64 * 9 * 9 / 5184` would truncate.

</details>

<details><summary>C · Hint 3: almost the answer</summary>

```cpp
double in_side = tile + mask_width - 1;
return (double)tile * tile * mask_width * mask_width / (in_side * in_side);
```

</details>

### Part D

<details><summary>D · Hint 1: the idea</summary>

Nothing about the convolution changes. Only the address of a pixel changes: a row now starts every `pitch` floats instead of every `width` floats. `width` is still the number of real pixels per row, so it stays the bound in the ghost-cell test and in the "outside the image" test.

`cudaMallocPitch` reports the pitch in **bytes**. Pointer arithmetic on a `float*` counts **floats**.

</details>

<details><summary>D · Hint 2: the steps</summary>

1. Host: `int pitch = (int)(pitch_bytes / sizeof(float));`
2. Kernel: copy your `conv2d_basic` body.
3. Change the read to `N[r * pitch + c]` and the write to `P[row * pitch + col]`.
4. Keep `c < width` and `col >= width` as they are (do not change them to `pitch`).

</details>

<details><summary>D · Hint 3: almost the answer</summary>

```cpp
// conv2d_pitched (host)
int pitch = (int)(pitch_bytes / sizeof(float));

// conv2d_basic_pitched (kernel)
if (row >= height || col >= width) return;
int row_start = row - (mask_width / 2);
int col_start = col - (mask_width / 2);
float pvalue = 0.0f;
for (int i = 0; i < mask_width; i++) {
    for (int j = 0; j < mask_width; j++) {
        int r = row_start + i, c = col_start + j;
        if (r >= 0 && r < height && c >= 0 && c < width)
            pvalue += N[r * pitch + c] * M[i][j];
    }
}
P[row * pitch + col] = pvalue;
```

</details>

## Common mistakes

| Symptom | Cause |
|---|---|
| `P[2][2] should be ... 104, got 0` in every part | `upload_mask` is still empty, so `M` is all zeros |
| `P[2][2] should be ... 104, got 20` | `upload_mask` copied the 9 packed floats straight into `M`, whose rows are `MAX_MASK_WIDTH` long, so mask row 1 landed in `M[0][3..5]` |
| `out-of-bounds write: P[...]` | missing `row >= height \|\| col >= width` check (A) or `row_o < height && col_o < width` (B) |
| `failing case: height = 17, width = 33` (the square cases pass) | `row` and `col` swapped somewhere, `row * height` instead of `row * width`, or `grid.x`/`grid.y` swapped |
| B is right for the first tile only | used `blockIdx * blockDim` instead of `blockIdx * TILE_SIZE` for `row_o`/`col_o` |
| B fails randomly / racecheck error | missing `__syncthreads()`, or a `return` before it |
| B: only the first row of every tile is right (the rest is `nan`) | `dim3 block(I)` instead of `dim3 block(I, I)` |
| D: lecture example wrong although A passes | the kernel still uses `width` as the row stride instead of `pitch` (here pitch = 128 floats, width = 5) |
| D wrong, and `./check.sh -m 07` reports `Invalid __global__ read` | pitch left in bytes, so `row * pitch` jumps 4x too far (past the end of the allocation) |
| C gives a whole number | integer division: cast to `double` first |

## Check yourself (exam style)

1. 8x8 output tile, `MASK_WIDTH = 5`. How many input elements does a block load into shared memory, how many global accesses does it replace, and what is the reduction?
   <details><summary>Answer</summary>(8 + 5 − 1)² = 12² = 144 loads; 8 · 8 · 25 = 1,600 accesses; 1600 / 144 ≈ 11.1× (lecture slide "Bandwidth Analysis: 2D Convolution Example").</details>
2. `TILE_SIZE = 16`, `MASK_WIDTH = 5`. How many threads and warps does a block have, how many threads compute an output, and what fraction only load?
   <details><summary>Answer</summary>I = 20, so 400 threads = 12.5 → 13 warps (the last warp is half empty). 16 · 16 = 256 threads compute; 144 of 400 = 36% only load.</details>
3. The lecture table lists `TILE_SIZE = 32` with `MASK_WIDTH = 5` (19.7×). Can you launch that with this exercise's design (block = input tile)? What is the largest `TILE_SIZE` that works for `MASK_WIDTH = 5`?
   <details><summary>Answer</summary>No: I = 36, so 36 · 36 = 1,296 threads, more than the 1,024-thread limit per block. The largest is TILE_SIZE = 28 (I = 32, 1,024 threads). For bigger tiles use a block the size of the output tile (Design 1) where some threads load several inputs.</details>
4. What value does the reduction approach for large tiles? Why is the table entry for `TILE_SIZE = 64`, `MASK_WIDTH = 9` only 64 and not 81?
   <details><summary>Answer</summary>It approaches MASK_WIDTH² (25 for W = 5, 81 for W = 9). For T = 64, W = 9 the halo is still large: 64² · 81 / 72² = 331,776 / 5,184 = 64.</details>
5. `cudaMallocPitch` returns `pitch_bytes = 512` for an image whose rows have 33 floats. Where is pixel (row 2, col 5)? What happens if you use 512 as the pitch in the kernel?
   <details><summary>Answer</summary>pitch = 512 / 4 = 128 floats, so the pixel is at 2 · 128 + 5 = 261. With 512 the kernel computes 2 · 512 + 5 = 1029, four times too far: wrong data, and for later rows it reads past the end of the allocation (memcheck reports `Invalid __global__ read`; it may even crash).</details>
6. In the `[INFO]` timing the tiled kernel was not faster than the basic one (about x0.8 to x1.0 on the RTX 4070), although the formula promises 16× to 26× less traffic. Give two reasons.
   <details><summary>Answer</summary>(1) The formula counts global reads as if every read went to DRAM. In the basic kernel, neighbouring threads read the same pixels, and L1/L2 serve most of those repeats, so the real DRAM traffic is already close to "each pixel once". (2) The tiled kernel has costs the formula ignores: 36% (W = 5) of its threads only load and then idle, every block waits at a barrier, and a 20-wide block row does not line up with 32-thread warps.</details>