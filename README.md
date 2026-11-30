# computing-2-parallel-computing

Study repository for Computing 2 (Parallel Computing), split by exam range.

| Folder | Scope |
|---|---|
| [midterm/](midterm/README.md) | Intro to parallel computing, CMP/vector computers, GPU architectures, CUDA basics, OpenMP/MPI, memory and data locality 1 (tiling) |
| [final/](final/README.md) | Memory and data locality 2, thread execution efficiency, performance considerations, parallel patterns, multi-GPU, Triton |

Each exam folder has the same layout:
- `lecture-notes/`: lecture slides (PDF)
- `study-guides/`: consolidated study guides and cheat sheets
- `tasks/`: task/problem files
- `tests/`: mock tests and worked solutions

Each exam folder also has a `cuda-practice/` folder with auto-checked CUDA exercises, solutions and study docs:
- [midterm/cuda-practice/](midterm/cuda-practice/README.md): indexing → tiled matmul → reduction → bug hunt. Run `cd midterm/cuda-practice && ./check.sh`.
- [final/cuda-practice/](final/cuda-practice/README.md): warps, streams, occupancy, convolution/stencil, reduction, scan, SpMV, multi-GPU. Run `cd final/cuda-practice && ./check.sh`.
