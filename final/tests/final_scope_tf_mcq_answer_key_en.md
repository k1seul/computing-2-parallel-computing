# Final-Scope Answer Key and Explanations

## Quick Answer Key

| Question | Answer | Question | Answer | Question | Answer |
|---:|:---:|---:|:---:|---:|:---:|
| 1 | True | 21 | True | 41 | D |
| 2 | True | 22 | True | 42 | A |
| 3 | False | 23 | False | 43 | C |
| 4 | False | 24 | False | 44 | B |
| 5 | True | 25 | B | 45 | A |
| 6 | False | 26 | C | 46 | C |
| 7 | True | 27 | A | 47 | D |
| 8 | False | 28 | B | 48 | A |
| 9 | True | 29 | D | 49 | B |
| 10 | False | 30 | A | 50 | C |
| 11 | True | 31 | C | 51 | B |
| 12 | False | 32 | B | 52 | D |
| 13 | False | 33 | D | 53 | C |
| 14 | True | 34 | C | 54 | A |
| 15 | True | 35 | B | 55 | B |
| 16 | True | 36 | D | 56 | D |
| 17 | True | 37 | A | 57 | A |
| 18 | False | 38 | C | 58 | C |
| 19 | False | 39 | B | 59 | B |
| 20 | True | 40 | C | 60 | D |

## Detailed Explanations

### Memory and Data Locality 2

#### 1. True

Operational intensity, also called arithmetic intensity in this lecture, is measured in FLOP/byte. It connects computation to off-chip data movement.

*Lecture anchor: Roofline Model, slides 4-6*

#### 2. True

The compute roof and the sloped bandwidth roof jointly bound attainable throughput.

`P_attainable = min(P_peak, BW_peak x I)`

*Lecture anchor: Roofline Model, slides 5-6*

#### 3. False

A memory-bound kernel remains limited by BW_peak x I. Raising only the horizontal compute roof does not raise that sloped bandwidth bound.

*Lecture anchor: Scaling to Future GPUs, slide 10*

#### 4. False

Managed pages can move on demand after a page fault. Servicing many first-touch faults page by page can make a kernel much slower.

*Lecture anchor: Unified Memory, slides 22-24*

#### 5. True

cudaMemPrefetchAsync accepts a destination device and stream. Correct prefetching can replace many demand-fault migrations with bulk movement.

*Lecture anchor: Unified Memory, slide 25*

### Thread Execution Efficiency 1

#### 6. False

Blocks are dispatched whenever SM resources become available, and block execution order is not guaranteed.

*Lecture anchor: Scheduling Thread Blocks, slides 3-4*

#### 7. True

The linear order determines which consecutive thread IDs are placed in each warp.

*Lecture anchor: Warps in Multi-Dimensional Thread Blocks, slides 6-7*

#### 8. False

Control divergence is an intra-warp effect. Separate warps may follow different paths without serializing those paths inside one warp.

*Lecture anchor: Control Divergence, slides 10-24*

#### 9. True

Lanes that finish early are masked while the remaining lanes continue issuing loop instructions.

*Lecture anchor: Divergent Loop Iterations, slide 19*

#### 10. False

Different streams remove a prescribed ordering, but overlap still requires independent work and available copy engines, compute resources, and other hardware support.

*Lecture anchor: CUDA Streams, slides 31-37*

### Thread Execution Efficiency 2

#### 11. True

The barrier coordinates the lanes in the mask and acts as a memory fence for their memory communication.

*Lecture anchor: Warp-Level Synchronization, slides 6-7*

#### 12. False

Shuffle operations communicate register values directly between participating lanes.

*Lecture anchor: Shuffle Collectives, slides 8-10*

#### 13. False

A barrier can order phases, but it does not make the load-modify-store sequence indivisible. An atomic or a structured reduction is needed.

*Lecture anchor: Fine-Grained Synchronization and Atomics, slides 11-16*

#### 14. True

Atomic operations prevent lost read-modify-write updates, but programmers generally cannot depend on the order among concurrent atomics.

*Lecture anchor: Atomic Operations, slides 15-17*

### Performance Considerations

#### 15. True

The hardware services the aligned memory chunks containing the active lanes' requested addresses. Useful contiguous addresses minimize wasted sectors.

*Lecture anchor: Memory Coalescing, slides 9-14*

#### 16. True

The shared-memory system can broadcast a common read. Different words in the same bank are the conflicting case.

*Lecture anchor: Shared Memory Bank Conflicts, slides 26-27*

#### 17. True

Successive rows are 32 words apart, so their column entries map to the same bank in the simple 32-bank model.

*Lecture anchor: Avoiding Bank Conflicts, slides 32-33*

#### 18. False

A kernel may already have enough eligible warps or enough outstanding memory requests. More occupancy helps only while it removes a limiting stall source.

*Lecture anchor: Occupancy and Performance, slide 43*

#### 19. False

Coarsening can improve reuse and instruction-level parallelism, but it can raise register pressure, reduce resident blocks, and shrink the grid.

*Lecture anchor: Thread Granularity and Coarsening, slides 54-55*

### Parallel Patterns: Reduction

#### 20. True

Those properties allow the input to be partitioned and combined with a tree in an order different from the sequential traversal.

*Lecture anchor: Reduction: Computation, slides 3-4*

#### 21. True

The work is N/2 + N/4 + ... + 1 = N - 1, while each level halves the number of live partial results.

*Lecture anchor: A Quick Analysis, slide 9*

#### 22. True

Each thread loads two values, so all threads can participate in the initial combine and the grid produces fewer block-level partial sums.

*Lecture anchor: Reduction #2, slides 17-20*

#### 23. False

The contiguous active-thread condition improves divergence, but its strided shared-memory indices create increasing bank-conflict degrees.

*Lecture anchor: Reduction #3, slides 21-23*

#### 24. False

Independent thread scheduling makes an implicitly lockstep shared-memory tail unsafe. A synchronized design or register shuffle is the safe approach.

*Lecture anchor: Unroll Loops, slides 39-41*

### Memory and Data Locality 2

#### 25. B

The bandwidth roof is 1.5 TB/s x 4 FLOP/byte = 6 TFLOP/s. Because 6 is below the 30 TFLOP/s compute roof, the kernel is memory-bound.

`P_attainable = min(30, 1.5 x 4) = 6 TFLOP/s`

*Lecture anchor: Roofline Model, slides 5-9*

#### 26. C

The ridge point, or machine balance, is peak compute throughput divided by peak bandwidth: 30 / 1.5 = 20 FLOP/byte.

`I_ridge = P_peak / BW_peak = 20 FLOP/byte`

*Lecture anchor: Roofline Model, slide 6*

#### 27. A

Moving right means increasing operations per DRAM byte. Reusing a tile from shared memory or registers reduces repeated off-chip traffic.

*Lecture anchor: Driving Performance Optimization and Operational Intensity, slides 14-16*

#### 28. B

The access can fault and trigger migration or mapping work. Repeating this page by page adds first-touch service overhead.

*Lecture anchor: Unified Memory, slides 22-24*

#### 29. D

cudaMemPrefetchAsync supplies the pointer, byte count, destination, and stream. It is the Unified Memory analogue of arranging bulk movement in advance.

*Lecture anchor: Unified Memory, slide 25*

#### 30. A

SetReadMostly communicates a read-dominated access pattern. The other advice modes express preferred location or likely access by a device.

*Lecture anchor: Unified Memory, slide 25*

#### 31. C

Unified Memory simplifies a single-pointer programming model and can help with pointer-rich structures, but migration and placement still determine performance.

*Lecture anchor: Unified Memory, slides 18-25*

### Thread Execution Efficiency 1

#### 32. B

The linear ID is x + blockDim.x x y = 3 + 16 x 2 = 35. Therefore warp = floor(35/32) = 1 and lane = 35 mod 32 = 3.

`linear_id = x + blockDim.x x y`

*Lecture anchor: Warps in Multi-Dimensional Thread Blocks, slides 6-7*

#### 33. D

ceil(300/32) = 10 warps. The first nine cover 288 threads, leaving 12 active lanes and 20 inactive lanes in the tenth warp.

`warps_per_block = ceil(300/32) = 10`

*Lecture anchor: Filling Warps, slides 8-9*

#### 34. C

threadIdx.x / 32 is constant for every lane in the same warp, so an entire warp takes one side. The individual-lane conditions split warps.

*Lecture anchor: Addressing Control Divergence, slide 24*

#### 35. B

The model gives utilization 1/k. With four equally costly serialized paths, useful-lane utilization is 1/4 = 25 percent.

`utilization = 1/k = 1/4`

*Lecture anchor: Simple Divergence Cost Model, slide 21*

#### 36. D

Overlap needs independent operations, different appropriate streams, pinned host memory for asynchronous host transfers, and hardware resources able to run the operations concurrently.

*Lecture anchor: Requirements for Concurrency and Pinned Memory, slides 37-39*

#### 37. A

A stream is an in-order device queue. B does not begin until the prior operation A in that stream has completed.

*Lecture anchor: Stream Semantics, slide 35*

#### 38. C

Recording an event after the copy and making the compute stream wait on that event creates a device-side cross-stream dependency. The host can continue until a later synchronization is actually needed.

*Lecture anchor: Explicit Stream Dependency, slides 44-45*

### Thread Execution Efficiency 2

#### 39. B

__shfl_down_sync lets each lane obtain a value from a higher-numbered lane. Repeated offsets 16, 8, 4, 2, and 1 form a warp reduction.

*Lecture anchor: Shuffle Collectives, slides 8-10*

#### 40. C

A shuffle-down with delta 2 requests v from lane ID + 2, so lane 5 receives lane 7's value when both lanes are valid participants.

*Lecture anchor: Shuffle Collectives, slide 10*

#### 41. D

It synchronizes the lanes named in the mask and orders their memory operations. It is neither a block barrier nor a grid barrier.

*Lecture anchor: Warp-Level Synchronization, slides 6-7*

#### 42. A

atomicAdd atomically stores old + val and returns the value that was stored at address before this thread's update.

*Lecture anchor: Atomic Operations in CUDA, slide 17*

#### 43. C

The update is a contended read-modify-write on a shared bucket. atomicAdd makes each increment indivisible.

*Lecture anchor: Color Histogram, slide 18*

#### 44. B

The warp first combines values through registers, so only one lane contends for the global destination. This reduces the number of atomics by up to a factor of the warp size.

*Lecture anchor: Warp-Level and Atomic Reduction, slides 20-22*

### Performance Considerations

#### 45. A

For a fixed block, consecutive lanes obtain consecutive i values. The factor of two is applied to the block's section offset, not to threadIdx.x.

*Lecture anchor: Coalescing and Thread Coarsening, slides 14 and 54-55*

#### 46. C

A structure of arrays places all x values contiguously. In an array of structures, consecutive x fields are separated by the full structure stride.

*Lecture anchor: Array of Structures vs. Structure of Arrays, slides 20-22*

#### 47. D

Every word index is a multiple of 32, so all lanes map to bank 0 while requesting different words. The request is serialized as a 32-way conflict.

*Lecture anchor: Shared Memory Organization and Bank Addressing, slides 26-29*

#### 48. A

The extra word shifts each row's bank mapping. Entries from one column now advance through the banks instead of repeatedly mapping to one bank.

*Lecture anchor: Avoiding Bank Conflicts, slides 32-33*

#### 49. B

XOR with the same fixed value is its own inverse: (c XOR r) XOR r = c. Therefore two distinct logical columns cannot map to the same physical column for that row.

*Lecture anchor: Swizzled Memory, slides 34-35*

#### 50. C

Thread limit gives 8 blocks, warp limit gives 8, registers give 4, shared memory gives floor(228/64) = 3, and hardware gives 32. The minimum is 3 blocks.

`B_resident = min(8, 8, 4, 3, 32) = 3`

*Lecture anchor: Occupancy Example, slide 47*

#### 51. B

Shared memory limits residency to 3 blocks. Each block contains 256/32 = 8 warps, so 24 of the SM's 64 warp slots are resident: 24/64 = 37.5 percent.

`occupancy = (3 x 8) / 64 = 37.5 percent`

*Lecture anchor: Occupancy Example, slide 47*

#### 52. D

Coarsening may improve reuse and amortize control or synchronization, but additional per-thread state can raise register use and fewer blocks can reduce parallelism.

*Lecture anchor: Thread Granularity and Coarsening, slides 53-55*

### Parallel Patterns: Reduction

#### 53. C

The identity must not defeat any real input. The smallest representable signed integer, such as INT_MIN, is the conventional identity for maximum.

*Lecture anchor: Efficient Sequential Reduction, slide 6*

#### 54. A

The tree performs N - 1 = 1023 combines, has log2(1024) = 10 levels, and begins with N/2 = 512 independent combines. Its total work is Theta(N), so it is work-efficient.

`W = N - 1; S = log2(N); peak = N/2`

*Lecture anchor: Reduction Tree Analysis, slides 7-9*

#### 55. B

The condition t mod (2 x stride) = 0 selects even threads at stride 1: 0, 2, 4, 6, and so on.

*Lecture anchor: Reduction #1, slides 11-16*

#### 56. D

Each thread loads two inputs, all threads participate in the initial combine, and each block covers twice as many input elements. The remaining tree still requires coordination.

*Lecture anchor: Reduction #2, slides 17-20*

#### 57. A

Although active threads are grouped contiguously, the generated shared-memory addresses create 2-way, 4-way, and increasing bank conflicts.

*Lecture anchor: Reduction #3, slides 21-23*

#### 58. C

Sequential addressing starts with half the block active and repeatedly halves the contiguous active prefix. Each active thread adds the partner stride positions above it.

*Lecture anchor: Reduction #4, slides 25-29*

#### 59. B

If each thread first reduces Theta(log N) inputs, only Theta(N/log N) parallel workers are needed for Theta(log N) time. Their product is Theta(N), matching sequential work.

`cost = P x T = Theta(N/log N) x Theta(log N) = Theta(N)`

*Lecture anchor: Algorithm Cascading, slides 35-36*

#### 60. D

After the block-level tree has produced one value per lane, an unrolled __shfl_down_sync sequence exchanges register values with an explicit participation mask.

*Lecture anchor: Loop Unrolling and Last-Warp Reduction, slides 38-41*
