# CUDA Programming Practice: Final Exam

Hands-on CUDA exercises for the final-exam lectures of Computing 2 (Parallel Computing). Every exercise
follows a lecture slide closely, comes with an automatic checker and a reference solution, and is written for
someone who is **not yet confident with CUDA**:

- the stub already contains the declarations, loops and host boilerplate; you fill in the key lines marked
  `// STEP n` / `// TODO`;
- every part is checked separately, so you can finish one part at a time;
- each README has **three hint levels per part** (idea → steps → almost the answer), a table of common
  mistakes, and **exam-style "Check yourself" questions** with hidden answers.

New to this format, or rusty? Read [docs/getting_started.md](docs/getting_started.md) first (10 minutes).
All formulas and APIs in one place: [docs/cheatsheet.md](docs/cheatsheet.md).

```
cuda-practice/
├── check.sh                 build + test runner (the only command you need)
├── docs/
│   ├── getting_started.md   how to work through an exercise, reading failures, CUDA refresher links
│   └── cheatsheet.md        final-range formulas and APIs, lecture by lecture
├── exercises/exNN_*/
│   ├── README.md            the picture, tasks, 3-level hints, common mistakes, exam questions
│   ├── exercise.cu          ← YOU EDIT THIS
│   └── test.cu              checker: CPU reference, edge cases, timing (don't edit)
├── solutions/exNN_*/exercise.cu   reference solutions (try first!)
└── common/harness.cuh       shared test helpers
```

## Requirements

- An NVIDIA GPU and the CUDA toolkit (`nvcc`). Tested with CUDA 12.4 on an RTX 4070 (compute capability 8.9).
- ex02 uses `__reduce_max_sync`, which needs compute capability 8.0 or newer.
- ex15 (multi-GPU) runs on a single GPU by mapping several logical devices onto it; the same code runs on a real
  multi-GPU node.
- If `nvcc` is not found: `export PATH=/usr/local/cuda/bin:$PATH`. Older toolkits without `-arch=native`:
  `ARCH=sm_75 ./check.sh`.

## How to use

```bash
cd final/cuda-practice
./check.sh 06          # build + test exercise 06 (your exercises/ex06_conv1d/exercise.cu)
./check.sh             # test every exercise, then print a summary table
./check.sh -v 06       # show the full output even when passing
./check.sh -m 06       # also run compute-sanitizer memcheck (out-of-bounds accesses)
./check.sh -r 06       # also run compute-sanitizer racecheck (missing __syncthreads / __syncwarp)
./check.sh -s 06       # run the REFERENCE solution through the same tests
```

Example output (stub, before any work):

```
>> ex06_conv1d
  [FAIL] A: upload_mask + conv1d_basic  (constant memory, ghost cells = 0, i < width)
  [FAIL] B: conv1d_tiled + launch_conv1d_tiled  (Design 2: block = input tile)
  [FAIL] C: bandwidth_reduction_1d  (lecture table, e.g. 8 and 5 -> 3.33)
```

`[INFO]` lines appear once all parts pass and show timings, so you can see the performance effect of each
technique on your GPU. To start over on an exercise: `git checkout -- exercises/exNN_*/exercise.cu`.

## Study path

★☆☆ easy (20–40 min), ★★☆ medium (40–90 min), ★★★ challenge.

| # | Exercise | Level | Lecture | Concepts |
|---|---|---|---|---|
| 00 | [warps_divergence](exercises/ex00_warps_divergence/README.md) | ★☆☆ | Thread Execution Efficiency 1 | warp/lane ids in 2D/3D blocks, `__ballot_sync`, divergent-warp counting, branch granularity |
| 01 | [streams_pipeline](exercises/ex01_streams_pipeline/README.md) | ★★☆ | Thread Execution Efficiency 1 | pinned memory, streams, `cudaStreamWaitEvent`, H2D/kernel/D2H overlap, event timing |
| 02 | [warp_primitives](exercises/ex02_warp_primitives/README.md) | ★☆☆ | Thread Execution Efficiency 2 | `__shfl_xor/up_sync`, warp scan, `__reduce_max_sync` + `atomicMax`, `__syncwarp` |
| 03 | [coalescing_aos_soa](exercises/ex03_coalescing_aos_soa/README.md) | ★☆☆ | Performance Considerations | DRAM sectors, strided access, AoS vs SoA |
| 04 | [occupancy](exercises/ex04_occupancy/README.md) | ★☆☆ | Performance Considerations | blocks-per-SM formula, occupancy API, waves and tail effect |
| 05 | [unified_memory](exercises/ex05_unified_memory/README.md) | ★☆☆ | Memory and Data Locality 2 | `cudaMallocManaged`, `cudaMemPrefetchAsync`, `cudaMemAdvise` |
| 06 | [conv1d](exercises/ex06_conv1d/README.md) | ★★☆ | Convolution and Stencil | ghost cells, `__constant__` mask, Design 2 tiling, bandwidth reduction |
| 07 | [conv2d_tiled](exercises/ex07_conv2d_tiled/README.md) | ★★☆ | Convolution and Stencil | 2D input tiles, output/input coordinates, pitch, 2D bandwidth formula |
| 08 | [stencil3d](exercises/ex08_stencil3d/README.md) | ★☆☆ | Convolution and Stencil | 7-point 3D stencil, shared-memory tiling, OP/B bound |
| 09 | [stencil3d_coarsened](exercises/ex09_stencil3d_coarsened/README.md) | ★★★ | Convolution and Stencil | thread coarsening in z, register tiling |
| 10 | [reduction_patterns](exercises/ex10_reduction_patterns/README.md) | ★★☆ | Reduction | kernels #2/#3, safe last-warp unroll, cascading |
| 11 | [scan_block](exercises/ex11_scan_block/README.md) | ★★☆ | Scan | Kogge-Stone (2 barriers, double buffer), Brent-Kung, work counting |
| 12 | [scan_large](exercises/ex12_scan_large/README.md) | ★★☆ | Scan | hierarchical scan, stream compaction |
| 13 | [spmv_csr_ell](exercises/ex13_spmv_csr_ell/README.md) | ★★☆ | Sparse Matrix Computations | CSR kernel, CSR → ELL (transposed), padding cost |
| 14 | [spmv_coo_jds](exercises/ex14_spmv_coo_jds/README.md) | ★★☆ | Sparse Matrix Computations | COO with atomics, JDS, transposed JDS |
| 15 | [multi_gpu_jacobi](exercises/ex15_multi_gpu_jacobi/README.md) | ★★★ | Multi-GPU Programming | `cudaSetDevice`, domain decomposition, halo exchange, P2P |
| 16 | [bug_hunt](exercises/ex16_bug_hunt/README.md) | ★★☆ | Scan, Reduction, Sparse, TEE 1 | 7 bugs in the lecture kernels, 4 of them printed on the slides (scan barriers, reduction bounds, unsafe warp unroll, COO atomics, CSR write, streams); what sanitizers can and cannot catch |

Not covered by code: the Triton tutorial (Python; see the Triton section of the cheat sheet) and the MPI/NCCL
part of the multi-GPU lecture (in ex15's "Check yourself").

Midterm topics that the final builds on (tree reduction, 1D stencil, histogram/privatization, transpose and
bank conflicts) are in [midterm/cuda-practice](../../midterm/cuda-practice/README.md).

### Suggested order if time is short

1. Day 1: ex00, ex02, ex03, ex04 (warps, warp intrinsics, coalescing, occupancy: short and very exam-relevant).
2. Day 2: ex06, ex07, ex08 (convolution and stencil), ex10 (reduction).
3. Day 3: ex11, ex12 (scan), ex13, ex14 (sparse).
4. Day 4: ex01, ex05 (streams, unified memory), ex16 (bug hunt), then ex09/ex15 if there is time.
   Finish with every README's "Check yourself" section and the cheat sheet.
