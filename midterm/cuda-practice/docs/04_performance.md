# 04 — Performance Reasoning: Roofline, Tiling, Reduction, Privatization

This page covers the quantitative side: how to estimate whether a kernel is
memory- or compute-bound, why tiling helps, and the standard patterns behind
ex07, ex09 and ex10.

---

## 1. Arithmetic intensity and the Roofline model

**Arithmetic (operational) intensity**:

```
AI = FLOPs performed / bytes moved to/from DRAM        [FLOP/byte]
```

**Roofline**: attainable performance = `min(peak FLOP/s, AI × peak bandwidth)`.

```
 GFLOP/s
   │                 ┌────────────────────── peak compute (flat roof)
   │               ╱ ·
   │             ╱   ·
   │           ╱     ·      compute-bound  →
   │         ╱       ·
   │       ╱  ← memory-bound (slope = bandwidth)
   │     ╱           ·
   └───┴─────────────┴─────────────────────► AI (FLOP/byte)
                  ridge point = peak FLOP/s / bandwidth
```

- Left of the ridge, the kernel is **memory-bound**: more bandwidth (or less
  traffic) helps; more ALUs do not.
- Right of the ridge, it is **compute-bound**.
- Raising AI only helps while you are left of the ridge. Once compute-bound,
  more intensity changes nothing. So "increasing operational intensity
  *always* increases performance" is **false**.

RTX 4070 (approx.): 29 TFLOP/s FP32, 504 GB/s, so the ridge is about **58 FLOP/byte**.

| Kernel | FLOPs | Bytes | AI | Bound |
|---|---|---|---|---|
| vector add `c = a + b` | 1 | 12 (2 loads + 1 store) | 0.083 | memory |
| SAXPY `y = a·x + y` | 2 | 12 | 0.167 | memory |
| naive matmul inner loop | 2 (mul + add) | 8 (one A, one B) | 0.25 | memory (if no cache) |
| tiled matmul, tile T | 2T per 8 B loaded per thread per phase | | T/4 (= 4 for T = 16) | still memory-ish, much closer |

Memory-bound kernels are judged by **effective bandwidth**:

```
GB/s = (bytes read + bytes written) / time
```

The tests print this, so compare it with your GPU's peak (e.g. ~504 GB/s).

## 2. Tiling (matrix multiplication)

For `C = A·B`, all `N × N`:

**Naive**: each thread computes one `C[row][col]` and reads a full row of A
and a full column of B, so it issues 2N loads. Each `A[row][k]` is read by all
N threads in that row → **each input element is requested N times** (midterm
Q7a). Total requests: `2N³`.

**Tiled** with `T × T` tiles in shared memory: a block loads a `T×T` tile of A
and one of B per phase (`N/T` phases), and each loaded element is reused by T
threads. Each input element is now loaded **N/T times** (Q7b). Total global
traffic is cut by a factor of **T**.

```
for each phase t = 0 .. N/T - 1:
    As[ty][tx] = A[row][t*T + tx]      // coalesced (tx along a row of A)
    Bs[ty][tx] = B[t*T + ty][col]      // coalesced (tx along a row of B)
    __syncthreads()                    // RAW: tile complete
    for k in 0..T-1: acc += As[ty][k] * Bs[k][tx]
    __syncthreads()                    // WAR: everyone done before overwrite
C[row][col] = acc
```

- Shared memory per block = `2 · T² · 4 bytes` (2 KB for T = 16, 8 KB for T = 32).
- For bounds handling with arbitrary M, N, K, load 0 for out-of-range tile
  cells. Zeros don't change the dot product, and out-of-range threads must
  still participate in loading and in the barriers.
- Bigger T means more reuse, but needs `T²` threads per block (≤ 1024 → T ≤ 32)
  and more shared memory, which lowers occupancy.

> **Why is the tiled version only ~1.3× faster in ex07 on a modern GPU?**
> The 36 MB L2 cache (plus L1) already serves most of the naive kernel's
> repeated loads, so the DRAM traffic difference is much smaller than the
> textbook N vs N/T. Large speedups need more work per thread (register
> tiling, each thread computing a 4×4 or 8×8 sub-block). That is what cuBLAS
> does. For the exam, use the textbook model: global memory accesses drop by
> a factor of T.

## 3. Parallel reduction

Summing n numbers: serial is O(n) steps. A tree reduction takes O(log n)
steps with O(n) total work (work-efficient).

```
step 1 (stride 4):  s0+=s4  s1+=s5  s2+=s6  s3+=s7      sequential addressing
step 2 (stride 2):  s0+=s2  s1+=s3
step 3 (stride 1):  s0+=s1                              → s0 = block sum
```

| Version | Active threads | Divergence | Bank conflicts |
|---|---|---|---|
| Interleaved: `if (t % (2*stride) == 0) s[t] += s[t+stride]`, stride = 1,2,4… | scattered | every warp, every step | yes (strided) |
| Sequential: `if (t < stride) s[t] += s[t+stride]`, stride = B/2, B/4… | contiguous | only the last 5 steps (stride < 32) | none |
| Warp shuffle: `v += __shfl_down_sync(0xffffffff, v, offset)` | registers only | none | no shared memory |

Combining block results:

1. Write `partial[blockIdx.x]` and launch a second kernel (or sum on the CPU), or
2. `atomicAdd(result, blockSum)`: one atomic per **block**, not per element.

Every reduction step needs a `__syncthreads()` (except in warp-shuffle code),
placed **outside** the `if`. ex11 bug 6 is the missing-barrier version.

## 4. Privatization (histogram)

Atomics to the same address serialise. A 256-bin histogram over millions of
elements funnels everything into 256 addresses, and skewed data makes it
worse.

**Privatization**: each block keeps a private histogram in **shared memory**
(fast on-chip atomics, contention only within the block), then merges it into
the global histogram with one atomic per bin per block.

```
zero local[bins]            (strided loop over bins; works for any blockDim)
__syncthreads()
grid-stride loop: atomicAdd(&local[data[i]], 1)
__syncthreads()
for each bin b handled by this thread: atomicAdd(&global[b], local[b])
```

On the test GPU this was **~50× faster** than global atomics (ex10 timing).

## 5. Host ↔ device transfer cost

PCIe 4.0 x16 moves roughly 25 GB/s, about 20× slower than GPU DRAM. For a
vector add, copying the inputs over PCIe takes far longer than the kernel
itself. GPU offload pays off when:

- data stays on the GPU across many kernels (copy once, compute a lot), or
- the computation per byte transferred is high (matmul: O(N³) work for O(N²) data).

This is Amdahl's law in disguise: the transfers are the "serial" part.

## 6. Measuring

```cpp
cudaEvent_t start, stop;
cudaEventCreate(&start); cudaEventCreate(&stop);
cudaEventRecord(start);
kernel<<<grid, block>>>(...);
cudaEventRecord(stop);
cudaEventSynchronize(stop);
float ms; cudaEventElapsedTime(&ms, start, stop);
```

- Warm up first: the first launch includes one-time setup costs.
- Average several repetitions.
- Tools: `compute-sanitizer` (correctness), `nsys profile ./app` (timeline:
  copies vs kernels), `ncu ./app` (per-kernel metrics: achieved occupancy,
  memory throughput, bank conflicts, divergence).

## 7. Self-check

1. A kernel reads 2 floats and writes 1 float per element and performs 3 FLOPs. What is its AI? On a GPU with 1 TB/s and 20 TFLOP/s, what bounds it, and what is the attainable GFLOP/s?
2. With 32 × 32 tiles and N = 4096, how many times is each A element loaded from global memory? Without tiling?
3. 256-thread blocks and sequential-addressing reduction: how many `__syncthreads()`-separated steps does the tree have? In how many of them does warp divergence occur?
4. Why is `atomicAdd(result, s[0])` by thread 0 of each block much cheaper than every thread doing `atomicAdd(result, in[i])`?

<details><summary>Answers</summary>

1. 3 FLOPs / 12 B = 0.25 FLOP/B → memory-bound; 0.25 × 1000 GB/s = 250 GFLOP/s (≪ 20 TFLOP/s).
2. 4096 / 32 = 128 times; without tiling 4096 times.
3. log2(256) = 8 steps (stride 128 … 1). Divergence happens when stride < 32: strides 16, 8, 4, 2, 1 → 5 steps.
4. It issues n / 256 atomics instead of n atomics on the same address. Atomics to one address serialise, so the cost drops by 256×.

</details>
