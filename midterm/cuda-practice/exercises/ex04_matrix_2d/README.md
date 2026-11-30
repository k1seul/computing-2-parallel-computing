# ex04 — 2D grids: matrix add & RGB → gray

**Prerequisites:** [docs/00 §4](../../docs/00_c_and_memory_refresher.md#4-row-major-2d-arrays), [docs/01 §4](../../docs/01_cuda_programming_model.md#2d)

| Part | Task |
|---|---|
| A | `matrix_add_kernel` + `launch_matrix_add` with 16×16 blocks |
| B | `rgb_to_gray` on an interleaved RGB byte image |

Shapes like `3 × 100` and `100 × 3` catch swapped rows/cols, and `1023 × 777` catches a missing bound in one dimension.

<details><summary>Hints</summary>

- `grid.x` covers **columns**: `(cols + 15) / 16`. `grid.y` covers rows.
- Check `row < rows && col < cols`.
- Pixel `p = y*width + x`; its channels are at `3p`, `3p+1`, `3p+2`.

</details>
