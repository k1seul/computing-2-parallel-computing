# ex05 — Unified Memory: synchronization, prefetching and advice  ★☆☆

**Lecture:** *Memory and Data Locality 2*, slides "Simplified Memory Management Code" → "Unified Memory Example" → "How Unified Memory Works" → "Performance Tuning" (first-touch overhead) → "Performance Tuning" (`cudaMemPrefetchAsync`, `cudaMemAdvise`).
**Optional warm-up:** midterm [ex02_unified_grid_stride](../../../../midterm/cuda-practice/exercises/ex02_unified_grid_stride/README.md) (basic `cudaMallocManaged` with a grid-stride loop).

## What you will learn

- Why code with managed memory still needs `cudaDeviceSynchronize()` before the CPU reads the results.
- What **on-demand paging** costs (first-touch page faults), and how much `cudaMemPrefetchAsync` saves.
- How to prefetch **to the GPU** before a kernel and **back to the CPU** (`cudaCpuDeviceId`) before the CPU reads, in one stream.
- The three `cudaMemAdvise` hints: `SetReadMostly`, `SetPreferredLocation`, `SetAccessedBy`.

## The picture

The lecture's "How Unified Memory Works", for one managed array:

```
cudaMallocManaged(&array, size);   one pointer, valid on CPU and GPU; no page is placed yet
memset(array, 0, size);            CPU touches every page  -> all pages live in CPU memory
setValue<<<...>>>(array, size/2, 5);
                                   GPU touches ONE element -> page fault on the GPU
                                   -> only that page moves over the interconnect
cudaDeviceSynchronize();           the CPU waits for the kernel
useData(array);                    CPU touches that page   -> page fault on the CPU, it moves back
```

Each fault has a fixed service cost, so moving a big array page by page is slow. On the RTX 4070, for a 64 MB array that was filled on the CPU (`[INFO]` lines of the reference solution):

```
no prefetch : kernel 16.1 ms   (page faults; the same kernel run again: 0.28 ms)
prefetched  : cudaMemPrefetchAsync -> GPU 5.4 ms  +  kernel 0.25 ms
```

The kernel in this exercise, `scale_add`, computes `data[i] = 2 * data[i] + 1`. Its thread 0 waits about 20 ms on purpose. So the kernel is surely still running when the launch returns, and reading too early always gives old values.

## Tasks

| Part | Write | Test line |
|---|---|---|
| A | 4 lines in `managed_checksum` (allocate, launch, wait, free) | `A: managed_checksum` |
| B | 2 lines each in `prefetch_to_gpu_and_run` and `prefetch_to_cpu_and_wait` | `B: prefetch_to_gpu_and_run + prefetch_to_cpu_and_wait` |
| C | 3 `cudaMemAdvise` calls in `advise_for_gpu` | `C: advise_for_gpu` |

```bash
./check.sh 05        # build + test (+ timing on success)
./check.sh -m 05     # also run memcheck
./check.sh -s 05     # run the reference solution instead
```

Parts B and C need `concurrentManagedAccess = 1` (Linux, Pascal or newer; the RTX 4070 has it). On a GPU without it, the test skips them and says so.

## Hints

Open one hint at a time. Try to write code after each one before you open the next.

### Part A

<details><summary>A · Hint 1: the idea</summary>

Managed memory removes the `cudaMalloc` + `cudaMemcpy` pair, but it does not change the fact that a kernel launch is asynchronous. The launch returns at once, while the GPU is still working. The CPU must wait before it reads the array, exactly as in the lecture's `sortfile` example (`qsort<<<...>>>` then `cudaDeviceSynchronize()` then `use_data`).

</details>

<details><summary>A · Hint 2: the steps</summary>

1. `cudaMallocManaged(&data, bytes)`: note the `&`, as with `cudaMalloc`.
2. `scale_add<<<(n + 255) / 256, 256>>>(data, n, 2.0f, 1.0f);`
3. `cudaDeviceSynchronize();`
4. After the checksum: `cudaFree(data);`

</details>

<details><summary>A · Hint 3: almost the answer</summary>

```cpp
CUDA_CHECK(cudaMallocManaged(&data, bytes));
if (data == nullptr) return 0.0;
host_init(data, n);
scale_add<<<(n + 255) / 256, 256>>>(data, n, 2.0f, 1.0f);
CUDA_CHECK(cudaGetLastError());
CUDA_CHECK(cudaDeviceSynchronize());
double sum = host_checksum(data, n);
CUDA_CHECK(cudaFree(data));
return sum;
```

</details>

### Part B

<details><summary>B · Hint 1: the idea</summary>

`cudaMemPrefetchAsync` is the managed-memory version of `cudaMemcpyAsync`. It moves whole ranges in bulk instead of waiting for page faults, and it is an operation in a stream. So "prefetch to GPU → kernel → prefetch to CPU" in one stream runs in exactly that order. The host still has to wait for the stream before it reads.

The destination is a device number: the GPU's id (here `device`), or the special id `cudaCpuDeviceId` for the CPU.

</details>

<details><summary>B · Hint 2: the steps</summary>

1. B1: `cudaMemPrefetchAsync(data, bytes, device, stream);`
2. B1: `scale_add<<<(n + 255) / 256, 256, 0, stream>>>(data, n, 2.0f, 1.0f);`
3. B2: `cudaMemPrefetchAsync(data, bytes, cudaCpuDeviceId, stream);`
4. B2: `cudaStreamSynchronize(stream);`

</details>

<details><summary>B · Hint 3: almost the answer</summary>

```cpp
// prefetch_to_gpu_and_run
CUDA_CHECK(cudaMemPrefetchAsync(data, bytes, device, stream));
scale_add<<<(n + 255) / 256, 256, 0, stream>>>(data, n, 2.0f, 1.0f);
CUDA_CHECK(cudaGetLastError());

// prefetch_to_cpu_and_wait
CUDA_CHECK(cudaMemPrefetchAsync(data, bytes, cudaCpuDeviceId, stream));
CUDA_CHECK(cudaStreamSynchronize(stream));
```

</details>

### Part C

<details><summary>C · Hint 1: the idea</summary>

Advice does not move any data. It tells the driver how the data will be used, so the driver can choose better when a fault happens:

- `in` is only read. With **read-mostly**, every processor that reads it gets its own read-only copy, so the CPU and GPU can both read it without moving pages back and forth.
- `out` is written by the GPU. Its **preferred location** should be the GPU, so its pages stay there.
- The CPU reads `out` at the end. With **accessed-by CPU**, the CPU keeps a mapping to those pages and reads them over the interconnect instead of faulting them back.

</details>

<details><summary>C · Hint 2: the steps</summary>

1. `cudaMemAdvise(in, bytes, cudaMemAdviseSetReadMostly, device);` (the device argument is ignored for this hint)
2. `cudaMemAdvise(out, bytes, cudaMemAdviseSetPreferredLocation, device);`
3. `cudaMemAdvise(out, bytes, cudaMemAdviseSetAccessedBy, cudaCpuDeviceId);`

</details>

<details><summary>C · Hint 3: almost the answer</summary>

```cpp
size_t bytes = (size_t)n * sizeof(float);
CUDA_CHECK(cudaMemAdvise(in, bytes, cudaMemAdviseSetReadMostly, device));
CUDA_CHECK(cudaMemAdvise(out, bytes, cudaMemAdviseSetPreferredLocation, device));
CUDA_CHECK(cudaMemAdvise(out, bytes, cudaMemAdviseSetAccessedBy, cudaCpuDeviceId));
```

</details>

## Common mistakes

| Symptom | Cause |
|---|---|
| A: `checksum 0, expected 1000000` | `cudaMallocManaged` missing (the stub guard returns 0) |
| A: `checksum 499500, expected 1000000 ... checksum BEFORE the kernel` | missing `cudaDeviceSynchronize()`: the CPU read while the kernel was running |
| A: crash (segmentation fault) | `cudaFree(data)` before `host_checksum`, or (on systems without concurrent managed access) the CPU touched managed memory while a kernel was running |
| B: `last prefetch went to none (-2), expected the GPU 0` | no `cudaMemPrefetchAsync` to `device` in B1 |
| B: `... expected cudaCpuDeviceId` | B2 does not prefetch to `cudaCpuDeviceId` |
| B: `data[0] still has its old value` | B2 does not call `cudaStreamSynchronize(stream)`, or the kernel was launched without `stream` (then waiting for `stream` does not wait for the kernel) |
| C: `` `in` is not read-mostly `` | `SetReadMostly` missing, or applied to `out` |
| C: `` `out` is read-mostly, but the kernel WRITES it `` | read-mostly on the written array: each write invalidates all copies |
| C: `preferred location of out is none (-2)` | `SetPreferredLocation` missing, or applied to `in` |

## Check yourself (exam style)

1. Lecture example: `cudaMallocManaged(&data, size); memset(data, 0, size); setValue<<<...>>>(data, size/2, 5); cudaDeviceSynchronize(); useData(data);`. Which pages move, and when?
   <details><summary>Answer</summary>`memset` on the CPU touches every page, so they all live in CPU memory. The kernel writes one element: a page fault on the GPU moves only the page that holds `data[size/2]`. When `useData` touches that page on the CPU, it faults and moves back. The other pages never leave the CPU.</details>
2. Remove `cudaDeviceSynchronize()` from Part A. What happens on this machine? What can happen on a system with `concurrentManagedAccess = 0`?
   <details><summary>Answer</summary>Here the launch returns at once, the CPU reads while the kernel is still running, and it sees old values (the test printed exactly the checksum from before the kernel, 499500 instead of 1000000). Without concurrent managed access (e.g. Windows, or GPUs before Pascal), the CPU may not touch managed memory at all while a kernel runs: the program crashes with a segmentation fault.</details>
3. The lecture says the kernel on its "Performance Tuning" slide (`n = 256*256`, `cudaMallocManaged`, then `Kernel<<<256,256>>>(data)`) "may run much slower than the non-UM case". Why, and what is the fix?
   <details><summary>Answer</summary>First-touch overhead: the pages are not on the GPU yet, so the kernel's first access to every page causes a page fault, and each fault has a service cost. The data arrives page by page. The fix is one bulk "memcpy-like" operation before the kernel: `cudaMemPrefetchAsync(data, bytes, device, stream)`. Measured here for 64 MB: 16.1 ms with faults vs 5.4 ms prefetch + 0.25 ms kernel.</details>
4. How is `cudaMemPrefetchAsync(ptr, bytes, cudaCpuDeviceId, s)` different from `cudaMemcpyAsync(h, d, bytes, cudaMemcpyDeviceToHost, s)`?
   <details><summary>Answer</summary>The prefetch has no second buffer: it moves the pages of the same managed range, and `ptr` stays valid everywhere. The memcpy copies between two different allocations. Both are asynchronous and ordered in stream `s`, and both need a synchronization (e.g. `cudaStreamSynchronize(s)`) before the CPU reads.</details>
5. Which `cudaMemAdvise` hint fits each case? (a) A lookup table that the CPU and the GPU read often but never write. (b) A result array that the GPU writes in every iteration and the CPU reads now and then. What does the read-mostly hint cost if someone writes the data?
   <details><summary>Answer</summary>(a) `cudaMemAdviseSetReadMostly`: both sides keep a read-only copy and read without faults. (b) `cudaMemAdviseSetPreferredLocation` = the GPU, plus `cudaMemAdviseSetAccessedBy` = `cudaCpuDeviceId`, so the pages stay on the GPU and the CPU reads them through a mapping. A write to read-mostly data invalidates all the other copies, which is expensive, so do not use it on data that is written.</details>
