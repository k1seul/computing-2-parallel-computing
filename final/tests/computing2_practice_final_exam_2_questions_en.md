# Computing 2: Practice Final Exam 2

**Question booklet - English**  
**Suggested time:** 90 minutes  
**Total:** 100 points

This set complements the supplied practice final and emphasizes final-exam topics that were only lightly tested there. The answer key is stored separately.

## Question 1 - True / False (10 points)

1. A `cudaMallocManaged` allocation provides one virtual address range, but data placement and page migration can still affect performance.
2. Prefetching managed pages to a GPU before its first access can replace many demand-page faults with bulk migration.
3. A shuffle collective can directly read a register value owned by a lane in a different warp.
4. For `float tile[32][32]`, a warp reading `tile[lane][0]` maps all 32 requested words to the same shared-memory bank in the simple 32-bank model.
5. `__syncthreads()` can synchronize threads in different blocks if those blocks reside on the same SM.
6. Operations in one CUDA stream are ordered; using different streams only makes overlap possible and does not guarantee overlap.
7. A kernel must reach 100% theoretical occupancy before it can reach its best performance.
8. Sorting sparse-matrix rows by decreasing length can reduce intra-warp loop divergence when one thread processes one row.
9. In one-thread-per-nonzero COO SpMV, two threads can update the same output row and therefore require an atomic or structured accumulation method.
10. A Triton program instance identified by `tl.program_id(0)` is equivalent to one CUDA lane.

## Question 2 - Explain the Core Concepts (12 points)

1. Define operational intensity and write the DRAM Roofline performance bound. State what memory-bound means. (3)
2. Distinguish theoretical from achieved occupancy. Why can a stalled warp still count? (3)
3. Define a shared-memory bank conflict and distinguish it from same-address broadcast. (3)
4. Define a halo/ghost region in a multi-GPU stencil and explain why it is exchanged. (3)

## Question 3 - H100 Occupancy and Coarsening (14 points)

Use: 2048 threads, 64 warps, 32 blocks, 65,536 registers, and 228 KB shared memory per SM. Kernel K uses 320 threads/block, 48 registers/thread, and 36 KB shared memory/block.

1. Compute every per-resource block limit. (5)
2. Find resident blocks/warps, limiting resource, and theoretical warp occupancy. (4)
3. Recompute if coarsening raises registers to 80/thread. (3)
4. Why include a warp limit when a thread limit exists? (2)

## Question 4 - Shared-Memory Banks and Swizzling (14 points)

Assume 32 banks, 4-byte words, row-major layout, and `bank = word_index mod 32`.

1. For `tile[32][32]`, lane `t` reads `tile[t][5]`. Derive index, bank, and conflict degree. (4)
2. Repeat for `tile[32][33]`. (3)
3. Prove that `p = c XOR (r AND 31)` is one-to-one over columns 0...31 for fixed row `r`. (4)
4. State one padding-versus-swizzling tradeoff. (3)

## Question 5 - Unified Memory and Multi-GPU Movement (12 points)

1. Prefetch managed A/B to the active GPU, launch a kernel in stream `s`, prefetch C to `cudaCpuDeviceId`, and synchronize before the CPU reads C. (5)
2. Describe an event/stream schedule that overlaps Jacobi interior computation with a two-GPU halo exchange without reading stale halos. (4)
3. What bottleneck can P2P/GPUDirect avoid relative to host staging? (3)

## Question 6 - Tiled 2D Stencil (14 points)

A 5-point float stencil performs 5 multiplies and 4 adds/output. A tiled kernel produces 16x16 outputs from an 18x18 shared input tile.

1. Naive OI with 5 DRAM loads and 1 store/output. (3)
2. Tiled FLOPs, DRAM bytes, and OI if every input is loaded once. (5)
3. Why is the tile 18x18? (2)
4. If 18x18 threads load but only 16x16 compute, find compute-phase active fraction and explain the tradeoff. (4)

## Question 7 - CSR, JDS, and COO (12 points)

Toy warp size = 4. Row lengths: `[8, 1, 7, 2, 6, 2, 5, 1]`. Warp duration equals its longest row.

1. Original useful iterations, issued slots, and utilization. (4)
2. Sort as JDS does and recompute. (3)
3. Why store `jds_row_index`? (2)
4. Why can COO race, and what are two valid accumulation strategies? (3)

## Question 8 - Triton Program Reasoning (12 points)

```python
@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n: tl.constexpr,
               BLOCK: tl.constexpr):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
    y = tl.load(y_ptr + offsets, mask=mask, other=0.0)
    tl.store(out_ptr + offsets, x + y, mask=mask)
```

1. For `n=1000`, `BLOCK=256`, find program count and final-program valid/masked elements. (4)
2. Explain `program_id` and `arange` relative to CUDA concepts. (3)
3. Why mask loads and store? (3)
4. Why are accesses coalesced? (2)
