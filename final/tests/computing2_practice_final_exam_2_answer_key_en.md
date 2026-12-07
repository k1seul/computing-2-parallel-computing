# Computing 2: Practice Final Exam 2 - Answer Key

## Quick answers

- **Q1:** T, T, F, T, F, T, F, T, T, F
- **Q3:** 4 blocks, 40 warps, registers limit, 62.5%; coarsened: 2 blocks, 31.25%
- **Q4:** 32-way conflict; padding removes it; fixed-value XOR is bijective
- **Q6:** 0.375 FLOP/B naive; 0.993 FLOP/B tiled
- **Q7:** 57.1% original; 80.0% after row sorting
- **Q8:** 4 programs; final program has 232 valid and 24 masked elements

## Question 1

1. **True** - unified virtual addressing does not eliminate migration/placement cost.
2. **True** - prefetching can replace many first-touch faults with planned bulk movement.
3. **False** - shuffle exchange is within one participating warp.
4. **True** - bank = `(32t) mod 32 = 0`, with different words: 32-way conflict.
5. **False** - `__syncthreads()` is block-scoped.
6. **True** - separate streams permit but do not guarantee overlap.
7. **False** - sufficient latency hiding or bandwidth saturation can occur below 100%.
8. **True** - similar row lengths reduce masked loop iterations inside a warp.
9. **True** - different nonzeros can share `row_index` and target the same output.
10. **False** - a Triton program owns a tile; `program_id` is closer to a CUDA block index.

## Question 2

- `I = FLOPs / DRAM bytes`; `P = min(P_peak, BW_DRAM * I)`. Memory-bound means the bandwidth roof is lower.
- Theoretical occupancy is resource/launch-limited residency; achieved occupancy is measured time-averaged residency. Waiting warps remain resident.
- Different words in one bank serialize; identical-address reads can broadcast one value.
- A halo is a local copy of neighbor-domain boundary values needed by boundary stencils.

## Question 3

`warps/block = ceil(320/32) = 10`.

- threads: `floor(2048/320)=6`
- warps: `floor(64/10)=6`
- registers: `floor(65536/(320*48))=4`
- shared memory: `floor(228/36)=6`
- blocks: 32

Therefore `B_resident=4`, resident warps = 40, occupancy = `40/64=62.5%`, register-limited.

At 80 registers/thread: `floor(65536/(320*80))=2`, so occupancy = `(2*10)/64=31.25%`. Warp accounting is separate because scheduling/allocation is in warp units and a partial warp consumes a full slot.

## Question 4

- 32 columns: `word=32t+5`, `bank=5`: 32-way conflict.
- 33 columns: `word=33t+5`, `bank=(t+5) mod 32`: all banks distinct.
- Let `k=r AND 31`, `f(c)=c XOR k`. Then `f(f(c))=c`, so `f` is invertible and one-to-one.
- Padding is simpler but consumes shared memory; swizzling is compact/flexible but complicates address mapping.

## Question 5

```cpp
cudaMemPrefetchAsync(A, bytes, dev, s);
cudaMemPrefetchAsync(B, bytes, dev, s);
add_kernel<<<grid, block, 0, s>>>(A, B, C, N);
cudaMemPrefetchAsync(C, bytes, cudaCpuDeviceId, s);
cudaStreamSynchronize(s);
```

For two GPUs, overlap interior computation with peer halo copies, record a halo-ready event, and make the boundary kernel wait for that event. P2P/GPUDirect avoids extra host staging, CPU intervention, and host/system-memory bandwidth pressure.

## Question 6

- Naive: `9 FLOP / ((5+1)*4 B) = 0.375 FLOP/B`.
- Tiled: FLOPs = `16*16*9 = 2304`; bytes = `(18*18 + 16*16)*4 = 2320`; OI = `2304/2320 = 0.993 FLOP/B`.
- Radius one requires a one-cell halo on all sides.
- Compute-phase active fraction = `16^2/18^2 = 79.0%`. Input-sized blocks load simply but leave halo threads inactive during computation.

## Question 7

Useful iterations = 32. Original issued slots = `4*8 + 4*6 = 56`, utilization = `32/56 = 57.1%`.

Sorted lengths = `[8,7,6,5,2,2,1,1]`. Issued slots = `4*8 + 4*2 = 40`, utilization = `32/40 = 80%`. `jds_row_index` maps sorted rows back to original output rows. COO needs atomics or row-wise segmented/warp/block reduction because different nonzeros can share an output row.

## Question 8

`ceil(1000/256)=4` programs. The final program has `1000-3*256=232` valid and 24 masked elements. `program_id` selects a tile; `arange` forms element offsets within the program. Masks prevent tail out-of-bounds reads and writes. Consecutive offsets give adjacent accesses and support coalescing.
