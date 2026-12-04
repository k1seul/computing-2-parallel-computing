# Final Exam Materials

Final exam lecture notes, study guides, practice tests, and solution sets are organized in this folder.

## Lecture notes
| Topic | File |
|---|---|
| Memory and Data Locality 2 | [PDF](<lecture-notes/Memory and Data Locality 2 (2).pdf>) |
| Thread Execution Efficiency 1 | [PDF](<lecture-notes/Thread Execution Efficiency 1 (updated) (1).pdf>) |
| Thread Execution Efficiency 2 | [PDF](<lecture-notes/Thread Execution Efficiency 2 (1).pdf>) |
| Performance Considerations | [PDF](<lecture-notes/Performance Considerations (1).pdf>) |
| Parallel Patterns: Convolution and Stencil | [PDF](<lecture-notes/Parallel Patterns (Convolution and Stencil) (2).pdf>) |
| Parallel Patterns: Reduction | [PDF](<lecture-notes/Parallel Patterns (Reduction) (1).pdf>) |
| Parallel Patterns: Scan | [PDF](<lecture-notes/Parallel Patterns (Scan) (1).pdf>) |
| Parallel Patterns: Sparse Matrix Computations | [PDF](<lecture-notes/Parallel Patterns (Sparse Matrix Computations) (1).pdf>) |
| Multi-GPU Programming | [PDF](<lecture-notes/Multi-GPU Programming.pdf>) |
| Triton Tutorial | [PDF](lecture-notes/Triton_Tutorial.pdf) |

## Study guide
- [Parallel Computing Final Exam Study Guide (English)](study-guides/parallel_computing_final_exam_study_guide_en.pdf)

## Practice tests
- [Final-scope True/False and multiple-choice questions](tests/final_scope_tf_mcq_practice_questions_en.pdf): 60 English questions covering the lectures through Parallel Patterns: Reduction
- [Separate answer key and explanations](tests/final_scope_tf_mcq_answer_key_en.pdf)
- [Practice-test folder](tests/README.md): scope and searchable Markdown versions

## CUDA programming practice
- [cuda-practice/](cuda-practice/README.md): 17 auto-checked CUDA exercises, one or more per lecture (warps and divergence, streams, warp primitives, coalescing, occupancy, unified memory, convolution, stencil, reduction, scan, SpMV, multi-GPU, bug hunt). Each stub is heavily scaffolded, with 3-level hints, exam-style questions and reference solutions. Run `cd cuda-practice && ./check.sh`.
- [cuda-practice/docs/cheatsheet.md](cuda-practice/docs/cheatsheet.md): final-range formulas and APIs, lecture by lecture.

Some midterm CUDA exercises cover the basics these build on:
- [ex05_stencil_shared](../midterm/cuda-practice/exercises/ex05_stencil_shared/README.md): convolution/stencil with shared memory
- [ex09_reduction](../midterm/cuda-practice/exercises/ex09_reduction/README.md): parallel reduction and control divergence

## Structure
- `lecture-notes/`: lecture slides
- `study-guides/`: consolidated study guides and cheat sheets
- `tasks/`: task/problem files
- `tests/`: mock tests and solutions
- `cuda-practice/`: CUDA exercises, checker, solutions, and docs
