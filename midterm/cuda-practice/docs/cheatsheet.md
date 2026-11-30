# CUDA Cheat Sheet (one page)

## Skeleton

```cpp
__global__ void kernel(const float *in, float *out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = f(in[i]);
}

size_t bytes = n * sizeof(float);
float *d_in, *d_out;
cudaMalloc(&d_in, bytes);  cudaMalloc(&d_out, bytes);
cudaMemcpy(d_in, h_in, bytes, cudaMemcpyHostToDevice);
int threads = 256, blocks = (n + threads - 1) / threads;
kernel<<<blocks, threads>>>(d_in, d_out, n);
cudaGetLastError();                                      // launch errors
cudaMemcpy(h_out, d_out, bytes, cudaMemcpyDeviceToHost); // also waits for kernel
cudaFree(d_in);  cudaFree(d_out);
```

## Indexing

| Pattern | Index |
|---|---|
| 1D global | `i = blockIdx.x * blockDim.x + threadIdx.x` |
| total threads | `blockDim.x * gridDim.x` (grid-stride) |
| 2D | `col = blockIdx.x*blockDim.x + threadIdx.x; row = blockIdx.y*blockDim.y + threadIdx.y` |
| row-major | `A[row][col] = A[row * cols + col]` |
| 2 per thread, coalesced | `i = blockIdx.x*blockDim.x*2 + threadIdx.x` → `i`, `i + blockDim.x` |
| 2D grid size | `dim3 grid((cols+bx-1)/bx, (rows+by-1)/by)` |
| warp / lane | `linear/32`, `linear%32`, `linear = x + y*Dx + z*Dx*Dy` |

## Memory spaces

| | Scope | Speed | Notes |
|---|---|---|---|
| registers | thread | ★★★★ | spills → local (DRAM) |
| `__shared__` | block | ★★★ | 32 banks × 4 B; one copy per block |
| global | grid + host | ★ | coalesce: consecutive threads → consecutive addresses |
| `__constant__` | grid, read-only | ★★★ (broadcast) | `cudaMemcpyToSymbol` |

## Sync & async

- Kernel launch: **async**. `cudaMemcpy`: blocking, ordered after prior work.
- `cudaDeviceSynchronize()`: wait for everything (needed with managed memory, timers).
- `__syncthreads()`: block-wide barrier. **All** threads must reach it; never inside a divergent branch.
- `__syncwarp()`, `__shfl_down_sync(0xffffffff, v, off)`: warp-level.
- No grid-wide barrier inside a normal kernel: end the kernel, or use atomics.

## Atomics

`atomicAdd/Sub/Min/Max/Exch/CAS/And/Or/Xor(addr, val)` return the old value. Same address → serialised; privatize in shared memory.

## Performance numbers to remember

- Warp = 32 threads; ≤ 1024 threads/block; CC 8.9: 1536 threads, 24 blocks, 64K regs, 100 KB smem per SM.
- Occupancy = active warps / max warps, limited by threads, blocks, registers and shared memory.
- AI = FLOPs / bytes; roofline: `min(peak, AI × BW)`; ridge = peak / BW.
- Matmul global loads per element: naive **N**, tiled **N/T**.
- Column read of `float s[32][W]`: conflict degree `gcd(W, 32)`; pad to 33.
- Reduction: log2(B) steps; sequential addressing → divergence only for stride < 32.

## Debug

```bash
compute-sanitizer ./app                    # out-of-bounds, misaligned, leaks
compute-sanitizer --tool racecheck ./app   # shared-memory races (missing __syncthreads)
compute-sanitizer --tool synccheck ./app   # illegal barrier use
nsys profile ./app ; ncu ./app             # timeline ; kernel metrics
```

| Symptom | Usual cause |
|---|---|
| all zeros / unchanged output | kernel never ran (bad config: 0 blocks or >1024 threads), error not checked |
| last part of the array wrong | truncating `n / threads` instead of ceil division |
| quarter of the array right | `cudaMemcpy` size in elements instead of bytes |
| nondeterministic wrong values | missing `__syncthreads()` or a non-atomic `+=` race |
| illegal memory access | missing `if (i < n)`, or a host pointer passed to a kernel |
| hang | `__syncthreads()` in a branch / early return |
