# 02 — How the GPU Executes Your Kernel

Covers the GPU Architectures lectures: SMs, warps, SIMT, control divergence,
latency hiding and occupancy. You can write correct CUDA code without this
page, but not *fast* code, and exam questions love it.

---

## 1. Hardware in one picture

```
GPU
├── SM 0 ─┬─ warp schedulers (4 per SM on recent NVIDIA GPUs)
│         ├─ CUDA cores (FP32/INT32 ALUs), SFUs, load/store units, tensor cores
│         ├─ register file (64K × 32-bit registers)
│         └─ L1 cache / shared memory (one configurable on-chip SRAM)
├── SM 1
├── ...
├── L2 cache (shared by all SMs)
└── DRAM (global memory, GDDR/HBM)
```

- **SM (Streaming Multiprocessor)**: the unit that runs thread blocks.
  A block is assigned to exactly one SM and stays there until it finishes.
  An SM can host several blocks at once.
- GPU cores are much simpler than CPU cores: no branch prediction, no
  out-of-order execution, small caches per thread. The transistors go into
  more ALUs and huge register files instead. The design goal is
  **throughput**, not single-thread latency.

The machine these exercises were tested on (RTX 4070, compute capability 8.9)
has the following limits. Query your own GPU with `cudaGetDeviceProperties`.

| Property | RTX 4070 (CC 8.9) |
|---|---|
| SMs | 46 |
| Warp size | 32 |
| Max threads / block | 1024 |
| Max threads / SM | 1536 (= 48 warps) |
| Max blocks / SM | 24 |
| Registers / SM | 65536 |
| Shared memory / SM | 100 KB (max 99 KB per block, 48 KB without opt-in) |
| L2 cache | 36 MB |

## 2. Warps and SIMT

A block is split into **warps of 32 consecutive threads**. Threads are
numbered x first, then y, then z:

```
linear_id = threadIdx.x + threadIdx.y * blockDim.x + threadIdx.z * blockDim.x * blockDim.y
warp      = linear_id / 32
lane      = linear_id % 32
```

So a `16 × 16` block has 8 warps, and warp 0 contains rows `y = 0` and `y = 1`.

- A warp is the unit of **scheduling and execution**. All 32 threads execute
  the same instruction at the same time on different data.
- **SIMT** (Single Instruction, Multiple Threads) vs **SIMD**: with SIMD (e.g.
  AVX), the *programmer/compiler* writes vector instructions with an explicit
  width. With SIMT, you write scalar code for **one thread**, and the
  *hardware* groups threads into warps. Each thread has its own registers and
  (logically) its own program counter, so threads *may* branch differently,
  at a cost (§3).
- Warp size is fixed **by hardware**: 32 on NVIDIA. AMD uses "wavefronts" of
  64 (GCN) or 32/64 (RDNA). Software cannot change it.
- A block size that is not a multiple of 32 wastes lanes: a 100-thread block
  occupies 4 warps (128 lanes), and 28 lanes sit idle.

### Latency hiding

A global memory load takes hundreds of cycles. Instead of stalling, the warp
scheduler simply **switches to another warp** that is ready, with zero-cost
context switches (every warp's registers stay resident). That is why GPUs
need *many* more threads than cores: the extra warps hide memory latency.
This is fine-grained multithreading, comparable to SMT on CPUs but with dozens
of threads per core instead of 2.

## 3. Control divergence

If threads **within one warp** take different paths of a branch, the warp
executes **each path in turn** with the non-participating threads masked off:

```cpp
if (threadIdx.x % 2 == 0) A();   // pass 1: even lanes active, odd lanes idle
else                      B();   // pass 2: odd lanes active, even lanes idle
```

Both passes cost time, so the warp runs at 50% efficiency inside the branch.

- Divergence only happens **within a warp**. If whole warps take the same
  path, there is no penalty:

  ```cpp
  if (threadIdx.x / 32 % 2 == 0) A(); else B();   // warp-uniform → no divergence
  ```

- If all threads in a warp take the same path, there is **no** divergence,
  even though the code contains a branch.
- Boundary checks (`if (i < n)`) diverge in at most one warp per grid, so they
  are cheap.
- Loops whose trip count depends on the thread (`for (k = 0; k < data[i]; ++k)`)
  diverge: the warp runs until its slowest thread finishes.

**Reduction example (ex09).** Interleaved addressing,
`if (t % (2*stride) == 0)`, leaves active threads scattered (0, 2, 4, ...), so
every warp stays partly active and diverges at every step. Sequential
addressing, `if (t < stride)`, keeps active threads contiguous, so whole warps
retire early and divergence only appears once `stride < 32`.

**Volta and newer** (independent thread scheduling): each thread has its own
PC, and diverged paths may interleave. Do **not** assume the threads of a warp
run in lockstep. Use `__syncwarp()` / `__syncthreads()` or `*_sync` intrinsics
when threads exchange data.

## 4. Occupancy

**Occupancy** = active warps per SM ÷ maximum warps per SM. Higher occupancy
gives the scheduler more warps to hide latency with. It is limited by
whichever resource runs out first:

1. **Threads**: ≤ 1536 threads (48 warps) per SM on CC 8.9.
2. **Blocks**: ≤ 24 blocks per SM. Tiny blocks hit this limit. 32-thread
   blocks give 24 × 1 = 24 warps, only 50%.
3. **Registers**: 65536 per SM. A kernel using 64 registers/thread allows
   65536 / 64 = 1024 threads → 32 warps = 67%.
4. **Shared memory**: 100 KB per SM. A block using 48 KB allows only 2 blocks
   per SM.

### Worked example

Kernel: 256 threads/block, 40 registers/thread, 12 KB shared memory/block,
on CC 8.9.

- Threads: 1536 / 256 = **6** blocks
- Blocks: **24**
- Registers: 256 × 40 = 10240 per block → 65536 / 10240 = **6** blocks
- Shared memory: 100 / 12 = **8** blocks

min = 6 blocks → 6 × 8 = 48 warps → **100% occupancy**.

Raise the kernel to 72 registers/thread and you get 256 × 72 = 18432 per
block → 65536 / 18432 = 3 blocks → 24 warps → 50%. (Real hardware allocates
registers in chunks, so actual numbers can be slightly lower. Use
`cudaOccupancyMaxActiveBlocksPerMultiprocessor` or Nsight Compute for exact
figures.)

Higher occupancy is **not always** faster. A kernel with more work per
thread (instruction-level parallelism, register tiling) can beat a
high-occupancy kernel. Occupancy just has to be high *enough* to hide latency.

## 5. Self-check

1. How many warps does a block of `dim3(8, 8, 4)` have? Which threads form warp 1?
2. `if (threadIdx.x < 48) A(); else B();` with 128-thread blocks: which warps diverge?
3. True or false: "the GPU handles control divergence automatically without any penalty."
4. True or false: "even if all threads of a warp take the same control path, divergence may occur."
5. A kernel uses 128 registers/thread and 1024-thread blocks. Can it launch on CC 8.9? What is the occupancy?

<details><summary>Answers</summary>

1. 256 threads → 8 warps. Warp 1 = linear ids 32..63 = `z = 0`, `y = 4..7`, all `x`.
2. Only warp 1 (threads 32..63) diverges. Warp 0 runs only `A`; warps 2–3 run only `B`.
3. False. Divergence is handled automatically (masking), but the paths are serialized, which costs performance.
4. False. Divergence means threads in a warp take *different* paths.
5. 128 × 1024 = 131072 registers > 65536 per block/SM, so the launch fails ("too many resources requested for launch"). Use smaller blocks or fewer registers (`__launch_bounds__`, `-maxrregcount`).

</details>
