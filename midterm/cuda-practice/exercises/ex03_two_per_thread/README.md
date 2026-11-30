# ex03 — Two elements per thread (practice midterm Q4 & Q6)

**Prerequisites:** [docs/01 §4](../../docs/01_cuda_programming_model.md#several-elements-per-thread), [docs/03 §3](../../docs/03_memory_hierarchy.md#3-global-memory-coalescing)

| Part | Task |
|---|---|
| A | `vec_add_sections`: a block covers `2*blockDim.x` elements as two sections |
| B | `vec_add_adjacent`: each thread does `i` and `i+1` |
| C | `coalesced_choice()`: answer midterm Q6 |

The test uses odd `n` and checks a guard zone after the output, so a missing bounds check on the *second* element is caught. It also prints the timing of both layouts.

<details><summary>Hints</summary>

- Sections: `i = blockIdx.x * blockDim.x * 2 + threadIdx.x`, second = `i + blockDim.x`.
- Guard **both** elements separately: `if (i < n)`, `if (j < n)`.

</details>
