# Final-range CUDA cheat sheet

Formulas and APIs from the final-exam lectures, in lecture order. The midterm cheat sheet
([midterm/cuda-practice/docs/cheatsheet.md](../../../midterm/cuda-practice/docs/cheatsheet.md)) still applies
for indexing, memory spaces and the basic API.

## Roofline and Unified Memory (Memory and Data Locality 2)

- Attainable GFLOP/s = `min(peak GFLOP/s, AI × peak GB/s)`, AI = FLOPs / DRAM bytes. Ridge point ("machine balance") = `peak / BW`.
- Naive matmul: 2 loads (8 B) per multiply-add (2 FLOPs) → 0.25 FLOP/B. Slide example: 1.6 TFLOP/s and 600 GB/s cap the kernel at 600 × 0.25 = 150 GFLOP/s, under 10 % of peak.
- To move right on the roofline: data reuse (tiling, fusion). To get closer to the roof: coalescing, less divergence, FMA.

```cpp
cudaMallocManaged(&p, bytes);                       // one pointer, valid on host and device
cudaMemPrefetchAsync(p, bytes, dev, stream);        // bulk move instead of page faults
cudaMemPrefetchAsync(p, bytes, cudaCpuDeviceId, s); // ... and back to the CPU
cudaMemAdvise(p, bytes, cudaMemAdviseSetReadMostly, dev);          // read duplication
cudaMemAdvise(p, bytes, cudaMemAdviseSetPreferredLocation, dev);   // where it should live
cudaMemAdvise(p, bytes, cudaMemAdviseSetAccessedBy, dev);          // map, avoid faults
cudaDeviceSynchronize();                            // before the host reads managed data
```

## Warps and divergence (Thread Execution Efficiency 1)

- Block threads are linearized x first, then y, then z: `tid = x + y·Dx + z·Dx·Dy`; `warp = tid / 32`, `lane = tid % 32`.
- Divergence: paths inside one warp run one after another, with the other lanes masked. With k equally long paths, lane utilization = 1/k.
- Different warps taking different paths cost nothing. Branch on `threadIdx.x / 32`, not on `threadIdx.x`.
- Boundary check `if (i < n)`: only the warp that contains `n` diverges. Slide: n = 1000, 256 threads/block → 4 blocks, 32 warps, 1 divergent (threads 992–1023).
- Conditional `__syncthreads()` must be reached by all threads of the block (or none).

## Streams, pinned memory, events (Thread Execution Efficiency 1)

- Kernel launches are async w.r.t. the host; `cudaMemcpy` blocks; `cudaMemcpyAsync` is async only with **pinned** host memory (`cudaMallocHost` / `cudaHostAlloc` / `cudaHostRegister`).
- Same stream → issue order. Different streams → no ordering. Legacy default stream (0) orders with other blocking streams; `cudaStreamNonBlocking` streams and `--default-stream per-thread` opt out.
- Implicit synchronization: `cudaMallocHost`/`cudaHostAlloc`, `cudaMalloc`, non-async `cudaMemcpy`/`cudaMemset`, `cudaDeviceSetCacheConfig`.
- Overlap needs: independent work in different non-default streams, pinned memory, free engines (copy engines per direction, SM resources).

```cpp
cudaStream_t s; cudaStreamCreate(&s);  k<<<g, b, smem, s>>>(...);  cudaStreamSynchronize(s);
cudaEvent_t e; cudaEventCreateWithFlags(&e, cudaEventDisableTiming);
cudaEventRecord(e, producerStream);  cudaStreamWaitEvent(consumerStream, e, 0);  // GPU-side wait
cudaEventSynchronize(e);  cudaEventQuery(e);  cudaStreamQuery(s);                  // host-side
```

## Warp-level primitives and atomics (Thread Execution Efficiency 2)

| Call | Meaning |
|---|---|
| `__syncwarp(mask)` | the lanes in `mask` wait for each other; orders their memory accesses |
| `__shfl_sync(m, v, src)` | read `v` of lane `src` |
| `__shfl_up_sync(m, v, d)` / `__shfl_down_sync(m, v, d)` | read `v` of lane `lane − d` / `lane + d` |
| `__shfl_xor_sync(m, v, x)` | read `v` of lane `lane ^ x` (butterfly: every lane gets the result) |
| `__any_sync`, `__all_sync`, `__ballot_sync(m, pred)` | vote; ballot returns a 32-bit mask of lanes with `pred` true |
| `__reduce_max_sync(m, v)` | warp max in one instruction (CC ≥ 8.0, integers) |
| `atomicAdd/Sub/Min/Max/Inc/Dec/Exch/CAS(addr, v)` | read-modify-write without interruption; returns the **old** value |

- Never assume lock-step execution within a warp. Use `__syncwarp()` or `_sync` intrinsics.
- Atomics on one address serialize. Build a hierarchy: warp → block (shared memory) → one global atomic per block.

## Coalescing, banks, occupancy, coarsening (Performance Considerations)

- Coalesced: `A[X + threadIdx.x]` with `X` independent of `threadIdx.x`. A permutation inside the same sectors costs nothing extra.
- Stride `s` (4-byte elements, 32-byte sectors): efficiency ≈ `1/s` up to `s = 8`; worst case 32 separate sectors. AoS field reads waste bandwidth; SoA makes them unit-stride.
- Shared memory: 32 banks, `bank = (byte address / 4) % 32`. N lanes hitting different words of one bank → N-way serialization; same word → broadcast. Column access of `float t[32][32]` → 32-way conflict; pad to `[32][33]` or XOR-swizzle.
- Occupancy = resident warps / max warps per SM. Blocks per SM = `min(B_limit, T_SM / T_block, R_SM / (T_block × r), S_SM / s_block)`.
  Slide (H100: 2048 threads, 32 blocks, 64K regs, 228 KB): 256 threads, 64 regs, 64 KB → min(32, 8, 4, 3) = 3 blocks = 24 warps = 37.5 %.
- Waves: blocks per wave = SMs × blocks/SM. Slide: 10 SMs × 2 = 20; 21 blocks → 2 waves, the last one with 1 block (tail effect).
- Start with 128–256 threads per block (a multiple of 32). 100 % occupancy is not needed once the bandwidth is saturated.
- `cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, kernel, threads, dynSmem)`, `cudaOccupancyMaxPotentialBlockSize(&minGrid, &block, kernel, dynSmem, limit)`.
- Thread coarsening: more outputs per thread → less redundant loading, but more registers and fewer blocks.

## Convolution and stencil

- 1D: `P[i] = Σ_j N[i − W/2 + j]·M[j]`; ghost cells = 0. Mask in `__constant__`, uploaded with `cudaMemcpyToSymbol`.
- Input tile = `TILE + W − 1` (1D), `(TILE + W − 1)²` (2D). Design 1: block = output tile (some threads load 2). Design 2: block = input tile (some threads only load).
- Bandwidth reduction. 1D: `TILE·W / (TILE + W − 1)` → W (8, 5 → 40/12 = 3.3). 2D: `TILE²·W² / (TILE + W − 1)²` → W² (8×8, 5 → 1600/144 = 11.1).
- Pitch: element (r, c) at `r·pitch + c`; `cudaMallocPitch`, `cudaMemcpy2D` (pitch is in **bytes** there).
- im2col + GEMM (explicit: extra memory; implicit GEMM: tiles on the fly). Winograd F(2,3): 6 → 4 multiplies; F(2×2, 3×3): 36 → 16.
- Stencil: fewer reuse than convolution. 19-point 3D (radius 3): 38 ops / 4 B ≤ 9.5 OP/B vs 171.5 OP/B for a 7×7×7 convolution.
- 3D stencil coarsening in z: a 2D block marches through planes `inPrev_s`, `inCurr_s`, `inNext_s` (bigger tiles, same threads). Register tiling: `inPrev`/`inNext` in registers, only `inCurr_s` shared.

## Reduction

- Tree: `n − 1` operations in `log₂ n` steps (work-efficient). n = 10⁶: 20 steps, average parallelism 50,000, peak 500,000.
- Variants. #1 `t % (2·stride) == 0`: divergent. #2: two loads per thread, `t % stride`. #3 `index = 2·stride·t`: no divergence, bank conflicts. #4 `t < stride`, stride halving: no divergence, no conflicts.
- 1024-thread block with #4: steps with 512…32 active threads have no divergence; the last 5 steps diverge.
- Unrolling the last warp: plain shared memory without barriers is unsafe (independent thread scheduling). Use `__shfl_down_sync`.
- Cascading: each thread first sums `O(log n)` elements serially → `O(n / log n)` threads, cost `O(n)`.
- About 1 FLOP per 4-byte input → 0.25 FLOP/B: memory-bound, so aim for bandwidth.

## Scan (prefix sum)

| | Kogge-Stone | Brent-Kung |
|---|---|---|
| steps | `log₂ n` | `2·log₂ n` |
| adds | `n·log₂ n − (n − 1)` (not work-efficient) | `2(n − 1) − log₂ n` (≤ 2× sequential) |
| threads per n elements | n | n/2 (each loads 2) |
| barriers | 2 per step (1 with double buffering) | 1 per step |

- Inclusive `[3,1,7,0,4,1,6,3]` → `[3,4,11,11,15,16,22,25]`. Exclusive = shift right with identity 0.
- Large inputs: (1) scan each section and store its total in `S[b]`, (2) scan `S`, (3) add `S[b − 1]` to section `b`.
- Warp scan: `t = __shfl_up_sync(FULL, v, d); if (lane >= d) v += t;` for `d = 1, 2, 4, 8, 16`.
- Uses: compaction/split ("where do I write my output?"), radix sort, recurrences, histograms.

## Sparse matrices (SpMV)

| Format | Stores | Size | Good when | Weakness |
|---|---|---|---|---|
| CSR | `data`, `col_index` (nnz each), `row_ptr` (rows + 1) | 2·nnz + rows + 1 | baseline, long rows | divergence (row lengths), uncoalesced |
| ELL | rows × K slots, column-major (transposed) | 2·rows·K | similar row lengths | padding explodes with one long row |
| COO | `data`, `col_index`, `row_index` | 3·nnz | very irregular, many empty rows | needs atomics |
| Hybrid | ELL for typical part + COO for the long tail | | a few long rows | two kernels |
| JDS | rows sorted by length + `jds_row_index` permutation | nnz·2 + 2·rows + 1 | reduce divergence | still uncoalesced unless transposed |
| DIA / BSR | dense diagonals / dense blocks | | banded / block-sparse | internal zeros |

- Lecture example: `A = [[3,0,1,0],[0,0,0,0],[0,2,4,1],[1,0,0,1]]`, CSR `data {3,1,2,4,1,1,1}`, `col_index {0,2,1,2,3,0,3}`, `row_ptr {0,2,2,5,7}`; JDS `jds_row_index {2,0,3,1}`, `jds_row_ptr {0,3,5,7,7}`.
- SpMV is memory-bound with little reuse. Performance = regularity (divergence, load balance) + DRAM burst use (layout).

## Multi-GPU

```cpp
cudaSetDevice(d);                                     // later launches/allocs go to device d
cudaDeviceCanAccessPeer(&ok, d, peer);  cudaDeviceEnablePeerAccess(peer, 0);   // GPUDirect P2P
cudaMemcpyPeerAsync(dst, dstDev, src, srcDev, bytes, stream);
cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDefault, stream);   // UVA works out the devices
```

- Streams and events belong to a device. A kernel can launch into a stream, and an event can be recorded into it, only while that stream's device is current. Memcopies can go to any stream. Any stream or event can be queried or synchronized.
- Domain decomposition: horizontal stripes = fewest neighbours (latency-bound); tiles = least surface per volume (bandwidth-bound). Exchange halo rows each iteration.
- Bandwidth: HBM3 ~3 TB/s ≫ NVLink 4 ~900 GB/s ≫ PCIe 5 x16 ~64 GB/s ≫ InfiniBand NDR ~50 GB/s.
- Between nodes: MPI (CUDA-aware MPI takes device pointers; otherwise stage through the host), NCCL for GPU collectives.

## Triton (lecture tutorial; not part of the CUDA exercises)

| CUDA | Triton |
|---|---|
| `blockIdx.x` | `pid = tl.program_id(axis=0)` |
| `blockIdx.x*blockDim.x + threadIdx.x` | `offsets = pid*BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)` |
| `if (i < n)` | `mask = offsets < n` |
| `x[i]` / `out[i] = ...` | `tl.load(x_ptr + offsets, mask=mask)` / `tl.store(...)` |
| `<<<grid, block>>>` | `kernel[grid](..., BLOCK_SIZE=1024, num_warps=4)` |

- You program one **block**; Triton decides which thread handles which element.
- Fused softmax: naive ~8·MN memory traffic over 5 kernels → fused 2·MN (read once, write once).
- Tiled matmul loads `M·N·K·(1/BLOCK_M + 1/BLOCK_N)` instead of `2·M·N·K`. AI: vector add 1/12 ≈ 0.08 FLOP/B, 4096³ FP16 matmul ≈ 1365 FLOP/B.
