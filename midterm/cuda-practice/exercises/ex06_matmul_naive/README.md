# ex06 — Naive matrix multiplication

**Prerequisites:** [docs/00 §4](../../docs/00_c_and_memory_refresher.md#4-row-major-2d-arrays), [docs/04 §1–2](../../docs/04_performance.md)

`C (M×N) = A (M×K) · B (K×N)`, one thread per element of C, 16×16 blocks. The test uses non-square shapes such as `64×1×128` and `17×19×23`, compares against a double-precision CPU result (relative tolerance 1e-3), and prints GFLOP/s.

Concept check: `loads_per_element_naive(N)` (midterm Q7a).

<details><summary>Hints</summary>

- `A[row*K + k]`, `B[k*N + col]`, `C[row*N + col]`.
- Accumulate in a register (`float acc`), and write C once.

</details>
