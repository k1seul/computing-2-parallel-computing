# Computing 2: Midterm Mock Tests

Each PDF is a self-contained, exam-style chapter test. The question section comes first, followed by a quick answer key and complete worked solutions at the back.

| Chapter | Coverage | Suggested time | File |
|---|---|---:|---|
| 1 | Performance models and parallel design | 45 min | `chapter_01_performance_models_and_parallel_design_mock_test.pdf` |
| 2 | CMP, superscalar, SMT, SIMD, coherence, consistency, and false sharing | 40 min | `chapter_02_cmp_superscalar_smt_simd_and_memory_mock_test.pdf` |
| 3 | GPU architecture, warps, SIMT, divergence, coalescing, and occupancy | 50 min | `chapter_03_gpu_architecture_and_simt_execution_mock_test.pdf` |
| 4 | CUDA indexing, synchronization, coalescing, and Unified Memory | 55 min | `chapter_04_cuda_indexing_coalescing_and_synchronization_mock_test.pdf` |
| 5 | Tiling, matrix multiplication, shared memory, bank conflicts, and occupancy | 55 min | `chapter_05_tiling_matrix_multiplication_and_occupancy_mock_test.pdf` |
| 6 | OpenMP, MPI collectives, task dependencies, and hybrid programming | 55 min | `chapter_06_openmp_mpi_and_hybrid_programming_mock_test.pdf` |

## Other practice sets

| Set | Coverage | Suggested time | File |
|---|---|---:|---|
| Pre-tiling mock exams (3 sets) | Everything before tiling: Amdahl/Gustafson/Roofline, decomposition and collectives, CPU parallelism, coherence/consistency, false sharing, GPU hierarchy and SIMT, CUDA indexing, coalescing, memory spaces, barriers, atomics, OpenMP, MPI. Excludes tiling and occupancy calculations. | 60 min each | `pre_tiling_mock_exams_3sets_en.pdf` |
| Practice midterm worked solutions | Answer key for the course practice midterm (`../lecture-notes/Computing2_practice_midterm_Fall_2026 (1).pdf`) with calculations, lane-level index traces, and code fixes | n/a | `practice_midterm_worked_solutions_en.pdf` |

## Recommended use

1. Print or open one chapter PDF and keep the answer section closed.
2. Stop when the suggested time expires.
3. Grade with the quick key, then read the worked solutions only for missed or uncertain items.
4. Record whether each miss came from a concept, formula setup, indexing, synchronization, or arithmetic error.

The problem style follows the course practice midterm: true/false with justification, short definitions, quantitative performance analysis, CUDA code reasoning, and parallel-programming design questions.
