# 00 — C/C++ and Memory Refresher (prerequisites)

CUDA C/C++ is ordinary C++ plus a few extensions. Nearly every CUDA bug that
is *not* a race is really a C bug: wrong pointer arithmetic, wrong sizes or
wrong index math. Make sure everything on this page feels natural before you
start ex00.

---

## 1. Pointers in one page

```c
float x = 3.0f;
float *p = &x;      // p holds the ADDRESS of x
*p = 4.0f;          // dereference: write through the pointer -> x == 4
float *arr = (float*)malloc(10 * sizeof(float));
arr[3] = 1.0f;      // identical to *(arr + 3) = 1.0f
```

- **Pointer arithmetic is in elements, not bytes.** `arr + 3` advances by
  `3 * sizeof(float)` = 12 bytes.
- `sizeof(float) == 4`, `sizeof(int) == 4`, `sizeof(double) == 8`,
  `sizeof(char) == 1`. On a 64-bit system `sizeof(any pointer) == 8`.
- A pointer is just a number. The language cannot tell whether it points into
  CPU memory or GPU memory. **That is your job** (see §4).

### Pointer to pointer: why `cudaMalloc(&d_a, bytes)`?

```c
float *d_a;                     // uninitialised pointer variable
cudaMalloc((void**)&d_a, bytes);
```

C passes arguments by value. For `cudaMalloc` to *change* `d_a`, it needs the
address of `d_a`, which is a `float**`. The `(void**)` cast is only there
because the C API is untyped. In C++ the CUDA headers provide a template
overload, so `cudaMalloc(&d_a, bytes)` works without the cast.

## 2. Sizes: elements vs bytes

| API | Size argument |
|---|---|
| `malloc`, `cudaMalloc`, `cudaMallocManaged` | **bytes** |
| `memcpy`, `cudaMemcpy`, `cudaMemset` | **bytes** |
| your kernels' `int n` parameters | usually **elements** |

The #1 beginner bug is `cudaMemcpy(dst, src, n, ...)` where `n` is an
element count. It silently copies only a quarter of a float array. (ex11 has
this bug.) Always write:

```c
size_t bytes = (size_t)n * sizeof(float);
```

The cast to `size_t` matters once `n * 4` exceeds 2^31 (more than 512 M floats).

## 3. Integer arithmetic you will use constantly

### Ceiling division

How many blocks of 256 cover 1000 elements? `1000 / 256 == 3` in integer
arithmetic (truncation), but you need **4**.

```c
int blocks = (n + threads - 1) / threads;   // ceil(n / threads) for n > 0
```

Why it works: adding `threads - 1` pushes any non-zero remainder over the
next multiple. If `n` is already a multiple, the extra `threads - 1` isn't
enough to reach the next one.

### Division and modulo for decomposition

Given a flat index `i` into a `rows x cols` matrix:

```c
int row = i / cols;
int col = i % cols;
```

And for tiles of size `T`, `tile = i / T` and `offset_in_tile = i % T`.

## 4. Row-major 2D arrays

C stores 2D data **row by row**. Element `(r, c)` of a `rows x cols` matrix is
at:

```
index = r * cols + c
```

```
matrix (rows=3, cols=4)          memory
  c=0 c=1 c=2 c=3
r=0 a   b   c   d               a b c d e f g h i j k l
r=1 e   f   g   h               └ row 0 ┘└ row 1 ┘└ row 2 ┘
r=2 i   j   k   l
```

- Moving along a **row** (`c+1`) is +1 in memory: contiguous.
- Moving down a **column** (`r+1`) is `+cols` in memory: strided.

This matters a lot on GPUs. Consecutive threads should touch consecutive
addresses (coalescing, see [03](03_memory_hierarchy.md)). So the thread
index that varies fastest (`threadIdx.x`) should map to the **column**.

For matrix multiply `C = A·B` with `A: M×K`, `B: K×N`, `C: M×N`:

```
A[row][k]  -> A[row * K + k]
B[k][col]  -> B[k * N + col]
C[row][col]-> C[row * N + col]
```

Double-check which dimension you multiply by: it is always the **number of
columns** (the row length) of *that* matrix.

## 5. Host vs device pointers

```
            CPU (host)                     GPU (device)
        ┌───────────────┐   PCIe bus   ┌───────────────┐
        │  host memory  │◄────────────►│ device memory │
        │ malloc / new  │  cudaMemcpy  │  cudaMalloc   │
        └───────────────┘              └───────────────┘
```

- A pointer from `cudaMalloc` is a **device pointer**. Dereferencing it on
  the CPU (`d_a[0] = 1;`) is undefined, usually a segfault.
- A pointer from `malloc` is a **host pointer**. Dereferencing it in a kernel
  is an illegal address error.
- Naming convention used in this repo: `h_` = host, `d_` = device.
- Exception: **Unified Memory** (`cudaMallocManaged`) returns one pointer
  valid on both sides ([01 §7](01_cuda_programming_model.md#7-grid-stride-loops-and-unified-memory)).

## 6. Floating point is not associative

`(a + b) + c` can differ from `a + (b + c)` in float. A parallel reduction
adds numbers in a different order than a serial loop does, so results differ
in the last bits. The tests therefore compare with a **tolerance**
(`|ref - got| <= tol * max(1, |ref|)`), not with `==`. Integer results
(histograms, stencils on ints) are compared exactly.

## 7. Self-check

Answer without running anything (answers at the bottom).

1. `int *p = (int*)0x1000;` What address is `p + 5`?
2. How many blocks of 128 threads do you need for `n = 1`? For `n = 128`? For `n = 129`?
3. In a `480 x 640` (rows x cols) image, what is the flat index of row 2, column 5?
4. `float *d; cudaMalloc(&d, 100);` How many floats can `d` hold?
5. Which is contiguous in memory for row-major `A`: `A[r][c]` and `A[r][c+1]`, or `A[r][c]` and `A[r+1][c]`?

<details><summary>Answers</summary>

1. `0x1000 + 5 * 4 = 0x1014`
2. 1, 1, 2
3. `2 * 640 + 5 = 1285`
4. 25 (100 bytes / 4)
5. `A[r][c]` and `A[r][c+1]`

</details>
