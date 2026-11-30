# CUDA Programming Practice

Hands-on CUDA exercises for the Computing 2 (Parallel Computing) exam. Each
exercise comes with an automatic checker, a reference solution, and study
notes that cover the background you need before coding.

```
cuda-practice/
├── check.sh                 build + test runner (the only command you need)
├── docs/                    study material: read before the exercises
│   ├── 00_c_and_memory_refresher.md   pointers, bytes vs elements, row-major, ceil-div
│   ├── 01_cuda_programming_model.md   kernels, grid/block/thread, indexing, memory API, sync, errors, UM
│   ├── 02_gpu_execution_model.md      SMs, warps, SIMT, divergence, occupancy
│   ├── 03_memory_hierarchy.md         memory spaces, coalescing, shared memory, barriers, banks, atomics
│   ├── 04_performance.md              roofline, tiling math, reduction, privatization, timing
│   ├── 05_exam_practice.md            12 paper-and-pencil exam-style questions with answers
│   └── cheatsheet.md                  one-page summary + debugging table
├── exercises/exNN_*/
│   ├── README.md            task, prerequisites, hints
│   ├── exercise.cu          ← YOU EDIT THIS (TODOs)
│   └── test.cu              checker: CPU reference, edge cases, timing (don't edit)
├── solutions/exNN_*/exercise.cu   reference solutions (try first!)
└── common/                  shared test harness
```

## Requirements

- An NVIDIA GPU and the CUDA toolkit (`nvcc`). Tested with CUDA 12.4 on an RTX 4070 (compute capability 8.9).
- If `nvcc` is not found: `export PATH=/usr/local/cuda/bin:$PATH`
- Older toolkits without `-arch=native`: `ARCH=sm_75 ./check.sh` (use your GPU's compute capability).

## How to use

```bash
cd cuda-practice
./check.sh 00          # build + test exercise 00 (your exercises/ex00_indexing/exercise.cu)
./check.sh             # test every exercise, then print a summary table
./check.sh -v 03       # show full output even when passing
./check.sh -m 01       # also run compute-sanitizer memcheck (out-of-bounds, leaks)
./check.sh -r 05       # also run compute-sanitizer racecheck (missing __syncthreads)
./check.sh -s 07       # run the REFERENCE solution through the same tests
```

Example output:

```
>> ex07_matmul_tiled
  [PASS] matmul_tiled  M=17 N=19 K=23
  [FAIL] matmul_tiled  M=33 N=31 K=1000
      mismatch at [0]: expected 3.141593, got 2.718282
  [INFO] 2048^3 tiled: 7.24 ms (2372 GFLOP/s)  speedup x1.31
```

Each test compares against a CPU reference over several sizes (including
awkward ones such as `n = 1` and non-multiples of the block size), checks
guard zones for out-of-bounds writes, repeats racy kernels many times, and
prints `[INFO]` timings so you can see the performance effect of each
optimisation.

The stub files compile as-is and fail their tests. Your job is to make them
pass. To start over on an exercise: `git checkout exercises/exNN_*/exercise.cu`.

## Study path

| # | Exercise | Concepts | Read first | Midterm link |
|---|---|---|---|---|
| 00 | indexing | `blockIdx/threadIdx/blockDim`, ceil-div, 2D ids | docs 00, 01 §3–4 | |
| 01 | vector_add | `cudaMalloc/Memcpy/Free`, bounds check | 01 §5–6 | |
| 02 | unified_grid_stride | grid-stride loop, `cudaMallocManaged`, sync | 01 §6–7 | T/F (i) |
| 03 | two_per_thread | multi-element mapping, coalescing | 01 §4, 03 §3 | **Q4, Q6** |
| 04 | matrix_2d | `dim3`, 2D bounds, row-major | 00 §4, 01 §4 | |
| 05 | stencil_shared | `__shared__`, halo, `__syncthreads` | 03 §4–5 | T/F (a), (c) |
| 06 | matmul_naive | 2D indexing, AI | 04 §1 | **Q7a** |
| 07 | matmul_tiled | tiling, two barriers, shared-var count | 04 §2 | **Q7b, Q8, Q9** |
| 08 | transpose | coalesced R/W via smem, bank conflicts, BlockTranspose | 03 §3, §6 | **Q5**, T/F (g) |
| 09 | reduction | tree reduction, divergence, atomics, shuffles | 02 §3, 04 §3 | T/F (h), (j) |
| 10 | histogram | races, atomics, privatization | 03 §7, 04 §4 | |
| 11 | bug_hunt | 6 classic bugs, sanitizer tools | cheatsheet | |

Then do [docs/05_exam_practice.md](docs/05_exam_practice.md) on paper.

Suggested schedule: day 1 = docs 00–01 + ex00–02; day 2 = docs 02–03 + ex03–05;
day 3 = doc 04 + ex06–08; day 4 = ex09–11 + exam practice + cheatsheet review.
