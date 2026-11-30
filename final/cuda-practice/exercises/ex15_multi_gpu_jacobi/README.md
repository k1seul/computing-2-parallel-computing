# ex15 — Multi-GPU Jacobi with halo exchange (simulated on one GPU)  ★★★

**Lecture:** *Multi-GPU Programming* (intra-node part), slides "Managing multiple GPUs from a single CPU thread" → "Peer-to-peer memcopy" → "Enabling GPUDirect" → "Unified Virtual Addressing (UVA)" → "The Rules" → "Example: Jacobi Solver" → "Domain Decomposition" → "EXAMPLE JACOBI Top/Bottom Halo" → "SINGLE THREADED MULTI GPU PROGRAMMING" → "GPUDIRECT P2P Enable P2P".
**Optional warm-up:** midterm [ex05_stencil_shared](../../../../midterm/cuda-practice/exercises/ex05_stencil_shared/README.md) (halo cells inside one block). Here the halo is between GPUs.

## One real GPU, many "GPUs"

This machine has **one** GPU, but the exercise is written for many. The grid is split into `num_domains` **domains** (logical GPUs). Domain `d` runs on the real device

```
dev_of(d) = d % device_count        // here device_count = 1, so every domain is on device 0
```

Each domain still gets its **own** `a` / `a_new` buffers, its **own** stream, and the code calls `cudaSetDevice(dev)` before it touches a domain, exactly like the lecture's "SINGLE THREADED MULTI GPU PROGRAMMING" loop. So the same code runs unchanged on a node with 2, 4 or 8 GPUs. On one GPU:

- `cudaMemcpyPeerAsync(dst, 0, src, 0, ...)` is an ordinary device-to-device copy, and that is fine.
- The test checks the numbers exactly, so wrong halo copies or missing synchronization are caught.
- The test **cannot** catch a missing `cudaSetDevice` (there is only one device to set), and `enable_p2p` never calls the P2P functions here (no peer exists). Part D therefore tests the peer **logic** for 1, 2, 3, 4 and 8 simulated GPUs, and checks that `enable_p2p` leaves no error behind.

## What you will learn

- How to split a grid into **horizontal stripes** (slide "Domain Decomposition") with exact row arithmetic.
- What a **halo row** is, and the two halo copies per domain per iteration (slides "Top/Bottom Halo") with `cudaMemcpyPeerAsync`, using **ring neighbours** (periodic in y).
- The single-threaded multi-GPU loop: set the device, queue all work in each domain's stream, **then** wait for all domains, **then** swap `a` and `a_new`.
- How to enable P2P (`cudaDeviceCanAccessPeer`, `cudaDeviceEnablePeerAccess`) and the two cases that must not be treated as errors.
- Exam facts from the lecture: stream/event rules, stripes vs tiles, the bandwidth table, CUDA-aware MPI, NCCL.

## The picture

`ny = 10` rows, `num_domains = 4` → rows `3, 3, 2, 2`, `row_start = 0, 3, 6, 8`. Periodic in y: above row 0 is row 9, below row 9 is row 0.

```
             local row:  0 (top halo)   iy_start .. iy_end-1 (owned)   iy_end (bottom halo)
domain 0 (rows 0-2):     [ row 9 ]      rows 0 1 2   (local 1..3)      [ row 3 ]   (local 4)
domain 1 (rows 3-5):     [ row 2 ]      rows 3 4 5   (local 1..3)      [ row 6 ]   (local 4)
domain 2 (rows 6-7):     [ row 5 ]      rows 6 7     (local 1..2)      [ row 8 ]   (local 3)
domain 3 (rows 8-9):     [ row 7 ]      rows 8 9     (local 1..2)      [ row 0 ]   (local 3)
```

Every domain has `iy_start = 1` and `iy_end = 1 + num_rows`. After its kernel, domain 1 (`top = 0`, `bottom = 2`) sends two rows of its `a_new`:

```
(1) its first row (global 3, local iy_start = 1)    -> domain 0, local row iy_end[0] = 4  (bottom halo)
(2) its last row  (global 5, local iy_end - 1 = 3)  -> domain 2, local row 0              (top halo)
```

With one domain, `top == bottom == 0`: row 0 → own bottom halo, row 9 → own top halo. That is the periodic boundary of the single-GPU version.

One iteration (Part C). Nothing waits until every domain's work is queued, so on a real node all GPUs compute at the same time:

```
host:     setDevice(0), queue in stream 0 | setDevice(1), queue in stream 1 | ... | sync 0, sync 1, ... | swap all
stream d: [memset l2] [jacobi_kernel] [l2 -> host] [row -> top] [row -> bottom]
```

## Tasks

| Part | Write | Test line |
|---|---|---|
| A | `decompose`: 3 lines of integer arithmetic | `A: decompose ...` |
| B | `halo_exchange`: the two neighbours and two `cudaMemcpyPeerAsync` calls | `B: halo_exchange ...` |
| C | `jacobi_iteration`: `cudaSetDevice`, the kernel launch on the domain's stream, the call to Part B, the wait loop, the swap | `C: jacobi_iteration ...` |
| D | `peer_devices` (about 7 lines) and the P2P calls in `enable_p2p` | `D: peer_devices + enable_p2p ...` |

```bash
./check.sh 15        # build + test
./check.sh -m 15     # also run memcheck (should stay clean)
./check.sh -s 15     # run the reference solution instead
```

Do A, B, C in order: `setup_domains` (given) uses your Part A, and Part C calls your Part B. Part D is independent. Part C compares 1, 2, 3 and 4 domains against a single-domain CPU Jacobi after 12 iterations, on grids whose `ny` is usually not divisible by the number of domains. The kernel uses the same float expression as the CPU, so the grids must match exactly; the L2 norm is checked with a small tolerance (float atomics add in any order).

## Hints

Open one hint at a time. Try to write code after each one before you open the next.

### Part A

<details><summary>A · Hint 1: the idea</summary>

Every domain gets `ny / num_domains` rows. That leaves `ny % num_domains` rows over, and the first that many domains take one each. Domain `d` starts after all the rows of domains `0 .. d-1`: that is `d` full chunks plus one extra row for every earlier domain that got one.

`ny = 10`, `num = 4`: chunk 2, remainder 2 → rows `3, 3, 2, 2`, starts `0, 3, 6, 8`.

</details>

<details><summary>A · Hint 2: the steps</summary>

1. `chunk = ny / num_domains;  rem = ny % num_domains;`
2. `*num_rows = chunk + (d < rem ? 1 : 0);`
3. The number of earlier domains with an extra row is `d` if `d < rem`, otherwise `rem`, so `min(d, rem)`.
4. `*row_start = d * chunk + min(d, rem);`

</details>

<details><summary>A · Hint 3: almost the answer</summary>

```cpp
int chunk = ny / num_domains;
int rem = ny % num_domains;
*num_rows = chunk + (d < rem ? 1 : 0);
*row_start = d * chunk + (d < rem ? d : rem);
```

</details>

### Part B

<details><summary>B · Hint 1: the idea</summary>

After the kernel, the owned rows of `a_new` are new, but the halo rows of the neighbours still hold old values. Domain `d` is the only one that knows its first and last row, so it **pushes** them: its first row becomes the bottom halo of the domain above (`top`), its last row becomes the top halo of the domain below (`bottom`). Each domain does this for itself, so after all domains have run Part B, every halo is fresh.

Both copies go into domain `d`'s stream: then they start only after `d`'s kernel has written the rows (same stream = issue order).

</details>

<details><summary>B · Hint 2: the steps</summary>

1. Neighbours, as on the slide: `top = d > 0 ? d - 1 : num_domains - 1;  bottom = (d + 1) % num_domains;`
2. Row `r` of a domain starts at `buffer + r * nx`. One row is `nx * sizeof(float)` bytes.
3. Copy (1): destination `dom[top].a_new + dom[top].iy_end * nx` on device `dom[top].dev`, source `dom[d].a_new + dom[d].iy_start * nx` on device `dom[d].dev`.
4. Copy (2): destination `dom[bottom].a_new` (row 0) on `dom[bottom].dev`, source `dom[d].a_new + (dom[d].iy_end - 1) * nx`.
5. Argument order: `cudaMemcpyPeerAsync(dst, dst_dev, src, src_dev, bytes, stream)`. The destination comes first, like `memcpy`.

</details>

<details><summary>B · Hint 3: almost the answer</summary>

```cpp
const int top = d > 0 ? d - 1 : (num_domains - 1);
const int bottom = (d + 1) % num_domains;
const size_t row_bytes = nx * sizeof(float);
CUDA_CHECK(cudaMemcpyPeerAsync(dom[top].a_new + (size_t)dom[top].iy_end * nx, dom[top].dev,
                               dom[d].a_new + (size_t)dom[d].iy_start * nx, dom[d].dev,
                               row_bytes, dom[d].stream));
CUDA_CHECK(cudaMemcpyPeerAsync(dom[bottom].a_new, dom[bottom].dev,
                               dom[d].a_new + (size_t)(dom[d].iy_end - 1) * nx, dom[d].dev,
                               row_bytes, dom[d].stream));
```

With UVA (slide "Unified Virtual Addressing") the driver knows from the address which GPU a pointer belongs to, so `cudaMemcpyAsync(dst, src, row_bytes, cudaMemcpyDefault, dom[d].stream)` does the same.

</details>

### Part C

<details><summary>C · Hint 1: the idea</summary>

Two phases, like the slide "SINGLE THREADED MULTI GPU PROGRAMMING":

1. **Queue** the work of every domain in its own stream, without waiting: kernel, L2 copy, halo copies. On a real node all GPUs now run at the same time.
2. **Wait** for every domain, and only then swap `a` and `a_new`. The next kernel of domain `d` reads halo rows that its **neighbours'** copies wrote, in the neighbours' streams. Different streams are not ordered, so without this wait the next kernel could read a halo that is not there yet.

Before each domain: `cudaSetDevice(dev)`. Lecture rule ("The Rules"): a kernel can be launched into a stream only if the stream's GPU is the current one.

</details>

<details><summary>C · Hint 2: the steps</summary>

Inside the first loop (memset, launch configuration and L2 copy are given):
1. `CUDA_CHECK(cudaSetDevice(D.dev));`
2. `jacobi_kernel<<<dim_grid, dim_block, 0, D.stream>>>(D.a_new, D.a, D.l2_norm_d, D.iy_start, D.iy_end, nx);` then `CUDA_CHECK(cudaGetLastError());`
3. `halo_exchange(dom, num_domains, d, nx);`

After the first loop:
4. For every domain: `cudaSetDevice(dom[d].dev)`, `cudaStreamSynchronize(dom[d].stream)`, then `l2_norm += *dom[d].l2_norm_h;` (the host value is only valid after the wait).
5. For every domain: `std::swap(dom[d].a, dom[d].a_new);`
6. `return std::sqrt(l2_norm);`

</details>

<details><summary>C · Hint 3: almost the answer</summary>

```cpp
for (int d = 0; d < num_domains; ++d) {
    Domain& D = dom[d];
    CUDA_CHECK(cudaSetDevice(D.dev));
    CUDA_CHECK(cudaMemsetAsync(D.l2_norm_d, 0, sizeof(float), D.stream));
    dim3 dim_block(32, 8);
    dim3 dim_grid((nx - 2 + dim_block.x - 1) / dim_block.x,
                  (D.iy_end - D.iy_start + dim_block.y - 1) / dim_block.y);
    jacobi_kernel<<<dim_grid, dim_block, 0, D.stream>>>(D.a_new, D.a, D.l2_norm_d,
                                                        D.iy_start, D.iy_end, nx);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpyAsync(D.l2_norm_h, D.l2_norm_d, sizeof(float),
                               cudaMemcpyDeviceToHost, D.stream));
    halo_exchange(dom, num_domains, d, nx);
}
float l2_norm = 0.0f;
for (int d = 0; d < num_domains; ++d) {
    CUDA_CHECK(cudaSetDevice(dom[d].dev));
    CUDA_CHECK(cudaStreamSynchronize(dom[d].stream));   // the slide uses cudaDeviceSynchronize()
    l2_norm += *dom[d].l2_norm_h;
}
for (int d = 0; d < num_domains; ++d) std::swap(dom[d].a, dom[d].a_new);
return std::sqrt(l2_norm);
```

The slide launches into the default stream of each device. That works on a real node because every device has its own default stream. Here all domains share one device, so each domain needs its own stream.

</details>

### Part D

<details><summary>D · Hint 1: the idea</summary>

P2P access is a property of a **pair of real devices**, not of domains. Domain `d` writes into the buffers of `top` and `bottom`, so its device needs access to their devices. Skip a neighbour on the **same** device (a device cannot enable peer access to itself, and needs none). Skip the second neighbour if it is on the **same device as the first** (with 2 domains `top == bottom`, which is the slide's `if (top != bottom)`; with 8 domains on 2 GPUs, both neighbours of domain 0 are on device 1).

`cudaDeviceEnablePeerAccess(peer, 0)` enables the **current** device to access `peer`. Two domains on the same device ask for the same pair, so the second call returns `cudaErrorPeerAccessAlreadyEnabled`: not a real problem, but CUDA remembers it as the "last error".

</details>

<details><summary>D · Hint 2: the steps</summary>

`peer_devices`:
1. `me = dev_of(d, device_count)`; `top`, `bottom` as in Part B; `dev_top = dev_of(top, device_count)`, `dev_bottom = dev_of(bottom, device_count)`.
2. `n = 0; if (dev_top != me) peers[n++] = dev_top;`
3. `if (dev_bottom != me && dev_bottom != dev_top) peers[n++] = dev_bottom;`  `return n;`

`enable_p2p`, inside the `k` loop:
4. `cudaDeviceCanAccessPeer(&canAccessPeer, dev, peers[k])` (can `dev` access `peers[k]`?).
5. If yes: `err = cudaDeviceEnablePeerAccess(peers[k], 0)`; if `err == cudaErrorPeerAccessAlreadyEnabled` call `cudaGetLastError()` to clear it, otherwise `CUDA_CHECK(err)`.

</details>

<details><summary>D · Hint 3: almost the answer</summary>

```cpp
int peer_devices(int d, int num_domains, int device_count, int peers[2]) {
    const int me = dev_of(d, device_count);
    const int top = d > 0 ? d - 1 : (num_domains - 1);
    const int bottom = (d + 1) % num_domains;
    const int dev_top = dev_of(top, device_count), dev_bottom = dev_of(bottom, device_count);
    int n = 0;
    if (dev_top != me) peers[n++] = dev_top;
    if (dev_bottom != me && dev_bottom != dev_top) peers[n++] = dev_bottom;
    return n;
}
```

```cpp
// in enable_p2p, for each k:
int canAccessPeer = 0;
CUDA_CHECK(cudaDeviceCanAccessPeer(&canAccessPeer, dev, peers[k]));
if (canAccessPeer) {
    cudaError_t err = cudaDeviceEnablePeerAccess(peers[k], 0);
    if (err == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();  // clear it
    else CUDA_CHECK(err);
}
```

</details>

## Common mistakes

| Symptom | Cause |
|---|---|
| the output stops right after the `A:` line, no `B:` line (the program crashed) | a halo copy uses an address outside the buffers, e.g. row `iy_end + 1`, or `* sizeof(float)` inside the pointer arithmetic (pointers already count in floats). A bad address in a copy crashed the program here instead of giving a CUDA error |
| `A: ... ny = 3, num_domains = 2, domain 0: expected ... num_rows = 2; got ... num_rows = 1` | the extra rows went to the **last** domains; the test wants them in the first `ny % num_domains` domains |
| `B: ... top halo (local row 0) ... got -1 (never written)` | copy (2) is missing, or writes to the wrong row |
| `B: ... top halo ... expected 4000 (= global row 4), got 2000` | `top` and `bottom` swapped: the first row must go **up**, the last row **down** |
| `B: ... num_domains = 1 ... got 0` | copied from `a` instead of `a_new` (the kernel writes `a_new`; the swap comes later) |
| `C:` fails already with `num_domains = 1` | no swap, or `halo_exchange` is not called (with one domain the halo copy **is** the periodic boundary) |
| `C:` passes with 1 domain, small errors with 2 (`expected 0.397095, got 0.397681`) | no wait for **all** domains before the swap: a kernel read a halo before the neighbour's copy had arrived |
| `C: (the grid is right, the returned L2 norm per iteration is not)` | forgot `std::sqrt`, did not add all domains, or read `*l2_norm_h` before the stream was synchronized |
| `D: ... expected 1 peer(s) 1, got 2` | no duplicate check: `top` and `bottom` are on the same device |
| `D: enable_p2p left the error "cudaErrorPeerAccessAlreadyEnabled" behind` | not cleared with `cudaGetLastError()` (only possible on a multi-GPU node) |
| on a real multi-GPU node: the kernel launch fails, here everything passes | `cudaSetDevice(D.dev)` missing: launching into a stream of a device that is not current is an error (slide "Example 2") |

## Check yourself (exam style)

1. Slides "Example 1/2/3": `streamA`, `eventA` are created on device 0 and `streamB`, `eventB` on device 1; device 1 is current. Which of these is an error and why? (a) `kernel<<<..., streamB>>>(); cudaEventRecord(eventB, streamB); cudaEventSynchronize(eventB);` (b) `kernel<<<..., streamA>>>();` (c) `cudaEventRecord(eventA, streamB);` (d) `cudaStreamSynchronize(streamA);`
   <details><summary>Answer</summary>(a) OK: device 1 is current and both belong to device 1. (b) Error: a kernel can be launched into a stream only if the stream's GPU is current, and `streamA` belongs to device 0. (c) Error: an event can be recorded only into a stream of the current device, and the event and the stream must belong to the same device; `eventA` belongs to device 0, `streamB` to device 1. (d) OK: "It is OK to query or synchronize with any event/stream". Memcopies may also be issued into any stream.</details>
2. A 4096 x 4096 float grid on 16 GPUs. Compare horizontal stripes with 4 x 4 tiles: how many neighbours does an inner GPU have, and how many halo values does it send per iteration? When is each one better?
   <details><summary>Answer</summary>Stripes (256 rows each): 2 neighbours, 2 rows x 4096 = 8192 floats (32 KB), each row contiguous in row-major order (one copy per row). Tiles (1024 x 1024): 4 neighbours, 4 edges x 1024 = 4096 floats (16 KB), but the left and right edges are columns (strided, they must be packed or copied with a 2D copy). Lecture: stripes minimize the number of neighbours, which is best when communication is latency-bound; tiles minimize the surface-to-volume ratio (less data), which is best when it is bandwidth-bound.</details>
3. From the lecture's bandwidth table: give the peak bandwidth of HBM3, NVLink 4, PCIe 5.0 x16 and InfiniBand NDR. How long does it take to move one GPU's 32 KB of halo data from question 2 over NVLink 4, PCIe 5.0 x16 and InfiniBand NDR (bandwidth only, ignore latency)?
   <details><summary>Answer</summary>HBM3 ~3.0 TB/s, NVLink 4 ~900 GB/s total, PCIe 5.0 x16 ~64 GB/s, InfiniBand NDR ~50 GB/s (also: HBM2 ~900 GB/s, HBM2e ~1.6 TB/s, PCIe 6.0 x16 ~128 GB/s, CXL same as PCIe, NVLink 3 ~600 GB/s, IB HDR ~25 GB/s, IB XDR ~100 GB/s). 32 KB = 32768 B: NVLink 4 ≈ 36 ns, PCIe 5.0 ≈ 0.5 µs, IB NDR ≈ 0.66 µs. The GPU's own memory is far faster than any link, which is why you keep the grid local and exchange only halos. For such small messages the latency of each transfer, not the bandwidth, usually dominates.</details>
4. What is the difference between CUDA-aware MPI and MPI without CUDA support for sending a halo between two nodes? And what is NCCL, in one line?
   <details><summary>Answer</summary>CUDA-aware MPI accepts device pointers: `MPI_Send(s_buf_d, ...)` / `MPI_Recv(r_buf_d, ...)`. The library can pipeline the transfer and use GPUDirect (P2P inside a node, RDMA between nodes: the network card reads GPU memory directly). Without CUDA support you stage through the host: `cudaMemcpy(s_buf_h, s_buf_d, D2H); MPI_Send(s_buf_h, ...)`, then `MPI_Recv(r_buf_h, ...); cudaMemcpy(r_buf_d, r_buf_h, H2D)`. That is two extra copies with no overlap. NCCL (NVIDIA Collective Communication Library) is a GPU library for collectives like Allreduce and, since 2.8, Send/Recv between GPUs; its calls run as GPU kernels in a stream.</details>
5. What does `cudaDeviceEnablePeerAccess(peer, 0)` enable, in which direction, and what does P2P change for `cudaMemcpyPeerAsync`? Why does the slide check `if (top != bottom)`?
   <details><summary>Answer</summary>It lets the **current** device access memory on `peer`. Only that direction: for the other direction the peer must call it too (the slide's loop runs on every device, so both directions get enabled). `cudaDeviceCanAccessPeer(&can, X, Y)` asks whether X can access Y. Without P2P, `cudaMemcpyPeerAsync` still works, but the data goes through host memory (the slide shows ~5 GB/s via the CPU). With P2P it goes directly GPU to GPU (6.6 GB/s on PCIe gen 2, 12 GB/s on gen 3 on the slide; much more with NVLink/NVSwitch). With 2 devices `top == bottom`, so the second enable would be for the same pair and would fail with "already enabled".</details>
6. In the lecture's loop, why are all kernels and copies issued **before** the first `cudaDeviceSynchronize`, and why must every device be synchronized before `std::swap(a_new, a)`?
   <details><summary>Answer</summary>Kernel launches and async copies return immediately, so the host queues work on GPU 0, then GPU 1, ... and all GPUs compute at the same time. A synchronize inside the first loop would make GPU 1 wait until GPU 0 is done, so the GPUs would run one after another. Before the swap, every halo copy must have arrived: domain d's next kernel reads halo rows written by its neighbours' copies, which run in other streams on other devices with no ordering to d's stream. The L2 norm values on the host are also only valid after the wait.</details>
