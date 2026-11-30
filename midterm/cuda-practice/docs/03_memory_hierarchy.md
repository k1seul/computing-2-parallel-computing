# 03 — The CUDA Memory Hierarchy

Most GPU kernels are limited by **memory**, not arithmetic. This page covers
the memory spaces, coalescing, shared memory, `__syncthreads()`, bank
conflicts and atomics.

---

## 1. Memory spaces

```
                 ┌──────────────────── Grid ─────────────────────┐
                 │  Block (0,0)                Block (1,0)       │
                 │ ┌─────────────────┐       ┌─────────────────┐ │
                 │ │  Shared memory  │       │  Shared memory  │ │
                 │ │ Regs     Regs   │       │ Regs     Regs   │ │
                 │ │ Thread0  Thread1│       │ Thread0  Thread1│ │
                 │ │ Local    Local  │       │ Local    Local  │ │
                 │ └─────────────────┘       └─────────────────┘ │
   Host  ◄──────►│  Global memory (read/write)                   │
         ◄──────►│  Constant memory (read-only from kernels)     │
         ◄──────►│  Texture memory (read-only, cached)           │
                 └───────────────────────────────────────────────┘
```

| Space | Declared as | Scope | Lifetime | Location | Speed |
|---|---|---|---|---|---|
| Registers | automatic scalars `int x;` | thread | thread | on-chip | fastest |
| Local | big/indexed automatic arrays, spills | thread | thread | **off-chip** (DRAM, cached) | slow |
| Shared | `__shared__ float s[256];` | **block** | block | on-chip | very fast |
| Global | `cudaMalloc`, `__device__` globals | grid + host | application | DRAM (L2/L1 cached) | slow |
| Constant | `__constant__ float c[64];` | grid (read-only) | application | DRAM + constant cache | fast if all threads read the **same** address |
| Texture | texture objects | grid (read-only) | application | DRAM + texture cache | good for 2D spatial locality |

Key facts for exams:

- A `__shared__` variable has **one copy per thread block**. A kernel with
  1000 blocks of 512 threads creates **1000** copies of it over its lifetime,
  not 512 000 (practice midterm Q8).
- "Local" memory is private to a thread but lives in **slow DRAM**. The
  compiler uses it for register spills and for arrays indexed dynamically.
- Shared memory is accessed with explicit load/store instructions (it is a
  **scratchpad**, not a cache: *you* decide what goes in it).
- Host code can read and write global, constant and texture memory, but
  **cannot** touch shared memory or registers.
- The **texture cache** is a read-only cache optimised for 2D spatial
  locality, with hardware filtering and addressing modes (clamp/wrap). It
  dates from graphics, but compute kernels can use it too.

## 2. Why shared memory instead of registers? (midterm Q9)

Registers are private to one thread. If several threads need the **same**
value fetched from global memory, shared memory lets one thread (or a few)
load it once and **all threads in the block reuse it**. That cuts global
memory traffic. Tiling in matmul is exactly this: each element loaded into a
tile is used by `TILE` different threads.

## 3. Global memory coalescing

Global memory is accessed in **32-byte sectors** (grouped into 128-byte cache
lines). When a warp issues a load, the hardware merges ("coalesces") the 32
addresses into as few sectors as possible.

```
coalesced: thread t reads a[base + t]          (32 threads × 4 B = 128 B = 4 sectors)
  t:  0  1  2  3 ... 31
      ▼  ▼  ▼  ▼     ▼
     [■][■][■][■] ... [■]                       → 4 transactions, 100% useful

stride 2: thread t reads a[2 * t]
     [■][ ][■][ ] ... [■][ ]                    → 8 transactions, 50% useful

column access in row-major matrix: thread t reads A[t * cols + c]
     each thread hits a different sector       → 32 transactions, 12.5% useful
```

Rules:

1. Map `threadIdx.x` to the **contiguous** dimension (columns in row-major).
2. Consecutive threads → consecutive addresses.
3. When a pattern is inherently strided (transpose, column access), go through
   shared memory: load coalesced, rearrange on chip, store coalesced (ex08).

Practice midterm Q6: `i = (blockIdx.x*blockDim.x)*2 + threadIdx.x` gives
neighbouring threads neighbouring `i`, so it is coalesced. `i =
(blockIdx.x*blockDim.x + threadIdx.x)*2` has stride 2.

## 4. Shared memory

```cpp
__global__ void k(...) {
    __shared__ float tile[16][16];      // static size, known at compile time
    extern __shared__ float buf[];      // dynamic: size = 3rd launch parameter
    ...
}
k<<<grid, block, bytes>>>(...);
```

Typical pattern: **load → sync → compute → sync → (repeat)**.

```cpp
s[threadIdx.x] = in[i];        // 1. each thread loads one element
__syncthreads();               // 2. wait until the whole tile is loaded
float v = s[threadIdx.x + 1];  // 3. now it is safe to read a neighbour's element
```

### Halo cells (stencil, ex05)

A stencil of radius R needs `R` extra elements on each side of the block's
range. The block loads `blockDim.x + 2R` elements, with the first `R` threads
doing the extra loads:

```
temp:  [ R halo | ──── blockDim.x elements ──── | R halo ]
          ▲                                        ▲
   threads 0..R-1 load                 threads 0..R-1 also load
   in[gindex - R]                      in[gindex + blockDim.x]
```

## 5. `__syncthreads()` rules

- It is a **barrier for all threads of the block**. No thread passes until
  every thread of the block has reached it, and all shared/global writes made
  before it are visible to the block after it.
- It does **not** synchronize across blocks.
- Every thread of the block must reach the **same** `__syncthreads()`. Putting
  it inside a branch that only some threads take is undefined behaviour
  (often a hang):

  ```cpp
  if (i >= n) return;     // ✗ threads that returned never reach the barrier
  __syncthreads();

  if (i < n) s[t] = in[i]; else s[t] = 0;   // ✓ keep everyone alive
  __syncthreads();
  ```

- Two common races:
  1. **Read-after-write (RAW)**: reading a shared value before the thread that
     writes it has done so. Fix: a barrier between the write and the read.
  2. **Write-after-read (WAR)**: overwriting a tile (next loop iteration) while
     slower threads are still reading the old one. Fix: a second barrier at the
     end of the loop body (tiled matmul has two barriers for this reason).
- `compute-sanitizer --tool racecheck` finds both (`./check.sh -r NN`).

Practice midterm Q5 (BlockTranspose): the kernel writes
`blockA[ty][tx]` and then reads `blockA[tx][ty]`, which another thread wrote,
with no barrier. It only works when the whole block is a single warp
**and** that warp executes in lockstep, i.e. `BLOCK_SIZE² ≤ 32` →
`BLOCK_SIZE ∈ {1,…,5}`. That is the classical answer; on Volta+ even this is
not guaranteed. Fix: insert `__syncthreads()` between the store and the load.
(ex08 Part C.)

## 6. Bank conflicts

Shared memory is split into **32 banks**, each 4 bytes wide. 4-byte word `w`
lives in bank `w % 32`. A warp's shared access is served in one pass if all 32
threads hit **different banks** (or the same word, which is a broadcast).
Otherwise, accesses to the same bank are **serialised**: an *n-way bank
conflict* costs n passes.

```cpp
__shared__ float tile[32][32];
tile[threadIdx.y][threadIdx.x]   // row access: word = y*32 + x → bank x → conflict-free
tile[threadIdx.x][threadIdx.y]   // column access: word = x*32 + y → bank y for every x → 32-way!
```

**Fix with padding**: `__shared__ float tile[32][33];`. Now word = `x*33 + y`
→ bank `(x + y) % 32`, so all 32 lanes hit different banks.

In general, for a column read with row width W words, the conflict degree is
`gcd(W, 32)`. W = 32 → 32-way, W = 16 → 16-way, W = 33 → conflict-free (ex08
Part D).

"Using shared memory always improves performance" is **false**: bank
conflicts, extra barriers, extra instructions and lower occupancy (shared
memory per SM is limited) can all make it slower. If there is no data reuse,
shared memory just adds a copy.

## 7. Atomics

When many threads update the same location (`count++`, histogram bins), the
read-modify-write races and updates are lost (ex10 Part A loses ~99% of
counts!). Atomic operations perform the whole read-modify-write
indivisibly:

```cpp
atomicAdd(&hist[bin], 1);         // int, unsigned, float, double (CC ≥ 6.0)
atomicSub, atomicMin, atomicMax, atomicExch, atomicCAS, atomicAnd, atomicOr, atomicXor
int old = atomicAdd(p, v);        // returns the OLD value
```

- They work on global and shared memory.
- Atomics to the **same address** serialise. Contention is the cost, so
  reduce it by **privatization**: give each block its own copy in shared
  memory, then merge (ex10 Part C, [04 §4](04_performance.md)).
- Float `atomicAdd` makes the summation order nondeterministic, so results
  vary slightly from run to run.

## 8. Self-check

1. `__shared__ int s[64];` in a kernel launched with 200 blocks of 64 threads: how many `s` arrays exist in total during the kernel?
2. A warp reads `float a[]` at index `32 * threadIdx.x`. How many 32-byte sectors does one warp load touch? How efficient is it?
3. `__shared__ float t[32][64];` and thread `x` reads `t[x][0]`. What is the conflict degree?
4. Why does tiled matmul need **two** `__syncthreads()` per loop iteration?
5. Give a reason shared memory can make a kernel *slower*.

<details><summary>Answers</summary>

1. 200 (one per block).
2. 32 sectors (one per thread); 4 useful bytes out of every 32 → 12.5%.
3. W = 64 → gcd(64, 32) = 32-way.
4. The first prevents RAW (computing before the tile is fully loaded). The second prevents WAR (overwriting the tile in the next iteration while others still read it).
5. Bank conflicts; barrier overhead; no reuse (extra copy for nothing); a large shared footprint lowers occupancy.

</details>
