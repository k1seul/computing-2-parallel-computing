# ex01 — Streams, events and a copy/compute pipeline  ★★☆

**Lecture:** *Thread Execution Efficiency 1*, slides "Synchronicity with Host Code for CUDA" → "CUDA Streams" → "Concurrency" → "Stream Semantics" → "Requirements for Concurrency" → "Pinned Memory" → "Explicit Synchronization" → "An Explicit Dependency Between Streams" → "Implicit Synchronization".

## What you will learn

- Which CUDA calls **return immediately** (kernel launch, `cudaMemcpyAsync`, `cudaEventRecord`, `cudaStreamWaitEvent`) and which **block the host** (`cudaMemcpy`, `cudaStreamSynchronize`, `cudaEventSynchronize`, `cudaDeviceSynchronize`).
- How an **event** creates an order between two streams without stopping the CPU.
- How to split work into **chunks** so that H2D copies, kernels and D2H copies of different chunks overlap.
- How to **time** GPU work with events, and why the events must be in the same stream as the work.

## The picture

The lecture's "Concurrency" slide. Each stage alone takes time T:

```
Serial:      [====== H2D ======][===== kernel =====][====== D2H ======]          = 3T

Slide:       [====== H2D ======][K1][K2][K3][K4]                                  = T + 5·T/4
             (one big copy,       [D1][D2][D3][D4]                                = 2.25T -> 1.33x
              then 4 streams)

All 3 stages chunked, k chunks, 2 copy engines:
             [H1][H2][H3][H4]
                 [K1][K2][K3][K4]
                     [D1][D2][D3][D4]                                             = (k + 2)·T/k
                                                                                    k = 4: 1.5T -> 2x
```

Part B splits `n` into `nchunks` pieces of `chunk = ceil(n / nchunks)` elements. Chunk `c` goes to `streams[c % nstreams]`:

```
n = 10, nchunks = 4 -> chunk = 3
chunk c:   0        1        2        3
offset:    0        3        6        9
count:     3        3        3        1      <- remainder chunk: min(chunk, n - offset)
stream:    s0       s1       s0       s1     (nstreams = 2)
```

## Tasks

| Part | Write | Test line |
|---|---|---|
| A | 4 calls in `copy_then_consume` (copy, record, wait, launch) | `A: copy_then_consume` |
| B | offset, count and the 3 async operations per chunk in `pipeline` | `B: pipeline` |
| C | 5 calls in `time_h2d_ms` | `C: time_h2d_ms` |

```bash
./check.sh 01        # build + test (+ timing on success)
./check.sh -m 01     # also run memcheck
./check.sh -s 01     # run the reference solution instead
```

How the test catches ordering bugs: it puts a small "gate" kernel at the front of the test's streams. The gate keeps the stream busy until your function has returned. So, if `consume` does not wait for the copy, it **always** reads the sentinel (NaN) instead of the data. If your function blocks the host, the gate cannot be opened, and the test reports that the host waited. (Under compute-sanitizer the gate is switched off.)

## Hints

Open one hint at a time. Try to write code after each one before you open the next.

### Part A

<details><summary>A · Hint 1: the idea</summary>

Operations in one stream run in order. Operations in two different streams have no order at all. The copy is in `copyStream` and the kernel is in `computeStream`, so you must add the order yourself.

An event is a marker in a stream. It "completes" when the stream reaches it. `cudaStreamWaitEvent(computeStream, ready, 0)` tells `computeStream`: "do not start anything I get after this until `ready` has completed". The GPU does the waiting. The host returns at once.

</details>

<details><summary>A · Hint 2: the steps</summary>

1. `cudaMemcpyAsync(d, h, bytes, cudaMemcpyHostToDevice, copyStream)`
2. `cudaEventRecord(ready, copyStream)`: after the copy, in the copy's stream.
3. `cudaStreamWaitEvent(computeStream, ready, 0)`
4. `consume<<<grid, block, 0, computeStream>>>(d, out, n);`: the 4th launch parameter is the stream.
5. No synchronize in this function.

</details>

<details><summary>A · Hint 3: almost the answer</summary>

```cpp
CUDA_CHECK(cudaMemcpyAsync(d, h, bytes, cudaMemcpyHostToDevice, copyStream));
CUDA_CHECK(cudaEventRecord(ready, copyStream));
CUDA_CHECK(cudaStreamWaitEvent(computeStream, ready, 0));
consume<<<grid, block, 0, computeStream>>>(d, out, n);
```

</details>

### Part B

<details><summary>B · Hint 1: the idea</summary>

Each chunk is a small copy of the whole job: copy its part in, run the kernel on its part, copy its part out. The three operations of one chunk go into the **same** stream, so they stay in order. Different chunks go into different streams, so the GPU may overlap them: while chunk 1 computes, chunk 2 can be copied in and chunk 0 copied out.

Every pointer is shifted by `offset`, and every size uses `count`, not `n`.

</details>

<details><summary>B · Hint 2: the steps</summary>

1. `offset = c * chunk;`
2. `count = min(chunk, n - offset);` It can be `<= 0` for the last chunks; the given `continue` skips those.
3. `cudaMemcpyAsync(d_in + offset, h_in + offset, bytes, cudaMemcpyHostToDevice, s);`
4. `process<<<(count + 255) / 256, 256, 0, s>>>(d_in + offset, d_out + offset, count, work);`
5. `cudaMemcpyAsync(h_out + offset, d_out + offset, bytes, cudaMemcpyDeviceToHost, s);`

</details>

<details><summary>B · Hint 3: almost the answer</summary>

```cpp
int offset = c * chunk;
int count = (n - offset < chunk) ? n - offset : chunk;
if (count <= 0) continue;
cudaStream_t s = streams[c % nstreams];
size_t bytes = (size_t)count * sizeof(float);

CUDA_CHECK(cudaMemcpyAsync(d_in + offset, h_in + offset, bytes, cudaMemcpyHostToDevice, s));
process<<<(count + 255) / 256, 256, 0, s>>>(d_in + offset, d_out + offset, count, work);
CUDA_CHECK(cudaMemcpyAsync(h_out + offset, d_out + offset, bytes, cudaMemcpyDeviceToHost, s));
```

</details>

### Part C

<details><summary>C · Hint 1: the idea</summary>

`cudaEventRecord(e, s)` returns at once. It only puts a marker into stream `s`. The GPU writes the time into the event when it gets to that marker. So you put `start` before the copy and `stop` after it, in the same stream. Then the host must wait until `stop` has really happened before it can read the time.

</details>

<details><summary>C · Hint 2: the steps</summary>

1. `cudaEventRecord(start, s);`
2. `cudaMemcpyAsync(d, h, bytes, cudaMemcpyHostToDevice, s);`
3. `cudaEventRecord(stop, s);`
4. `cudaEventSynchronize(stop);`: blocks the host until the copy and `stop` are done.
5. `cudaEventElapsedTime(&ms, start, stop);`

</details>

<details><summary>C · Hint 3: almost the answer</summary>

```cpp
CUDA_CHECK(cudaEventRecord(start, s));
CUDA_CHECK(cudaMemcpyAsync(d, h, bytes, cudaMemcpyHostToDevice, s));
CUDA_CHECK(cudaEventRecord(stop, s));
CUDA_CHECK(cudaEventSynchronize(stop));
CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
```

</details>

## Common mistakes

| Symptom | Cause |
|---|---|
| A: `expected ..., got nan` | `consume` ran before the copy: missing `cudaStreamWaitEvent`, event recorded before the copy, or kernel launched without `computeStream` (stream 0 does not order non-blocking streams) |
| A: `copy_then_consume() made the host wait ...` | `cudaMemcpy` instead of `cudaMemcpyAsync`, or a `cudaStreamSynchronize` / `cudaDeviceSynchronize` inside the function |
| B: `got nan` in some chunks | the kernel is not in stream `s` (it ran before its chunk was copied in) |
| B: `pipeline() made the host wait ...` | a blocking `cudaMemcpy`, or `cudaStreamSynchronize` inside the loop (this also serializes the chunks) |
| B: `CUDA error ... invalid argument` | the last chunk is too long: `count` must be `min(chunk, n - offset)` |
| B: `out-of-bounds write: h_out[...]` | same cause: a copy past `n` |
| C: `returned before the copy finished` | missing `cudaEventSynchronize(stop)`, or `start`/`stop` recorded in stream 0 instead of `s` (stream 0 does not wait for a non-blocking stream, so `stop` completes at once) |
| C: `CUDA error ... device not ready` | `cudaEventElapsedTime` called before `stop` completed (missing `cudaEventSynchronize(stop)`) |
| C: `measured 0.0000 ms, but this copy takes about 2.5 ms` | `ms` never set by `cudaEventElapsedTime`, or both events recorded on the same side of the copy |

## Check yourself (exam style)

1. For each call, does it block the host? Kernel launch, `cudaMemcpy` (H2D), `cudaMemcpyAsync` from pinned memory, `cudaEventRecord`, `cudaStreamWaitEvent`, `cudaEventSynchronize`, `cudaStreamSynchronize`, `cudaDeviceSynchronize`.
   <details><summary>Answer</summary>Do not block: kernel launch, `cudaMemcpyAsync` (pinned), `cudaEventRecord`, `cudaStreamWaitEvent` (only the stream waits). Block the host: `cudaMemcpy`, `cudaEventSynchronize` (until the event), `cudaStreamSynchronize` (until the stream is empty), `cudaDeviceSynchronize` (until all work is done).</details>
2. The lecture lists operations that **implicitly synchronize** all other CUDA work. Name them. Why should they not appear inside a pipeline loop?
   <details><summary>Answer</summary>Pinned allocation (`cudaMallocHost`, `cudaHostAlloc`), device allocation (`cudaMalloc`), non-async memory operations (`cudaMemcpy`, `cudaMemset`), and changing the L1/shared configuration (`cudaDeviceSetCacheConfig`). Inside the loop they would wait for all earlier chunks, so nothing could overlap. Allocate everything before the loop.</details>
3. On the "Concurrency" slide, H2D, kernel and D2H each take T. Only the kernel and the D2H copy are split into 4 chunks. Show where 1.33x comes from. What is the best case if H2D is also split into 4 chunks?
   <details><summary>Answer</summary>Serial = 3T. Slide: T (whole H2D) + K1 (T/4) + 4 · T/4 for the overlapped K/D2H pairs = 2.25T → 3 / 2.25 = 1.33x. All three split into k = 4 chunks: (k + 2) · T/k = 1.5T → 2x. As k grows it approaches 3T / T = 3x (needs 2 copy engines, i.e. `asyncEngineCount = 2`). The RTX 4070 measured about 2.4x with 16 chunks and 4 streams.</details>
4. With 1 stream the pipeline was not faster than the serial version, and 2 streams were slower than 4. Why?
   <details><summary>Answer</summary>One stream runs everything in issue order: H1 K1 D1 H2 K2 D2 ... Nothing overlaps. With 2 streams, the H2D of chunk c+2 is queued behind the D2H of chunk c in the same stream, so it often has to wait. With 4 streams, more independent work is available to fill all three engines.</details>
5. What is the legacy default stream? What would happen in Part A if `consume` were launched without a stream argument and the streams were created with plain `cudaStreamCreate`?
   <details><summary>Answer</summary>Stream 0, used when no stream is given. It orders its work with all other blocking streams in the context: a launch in it waits for earlier work in `copyStream`, and later work in other streams waits for it. So the result would be correct, but only by accident, and all concurrency would be lost. Streams created with `cudaStreamNonBlocking` (as in this test) do not take part in that implicit ordering.</details>
6. Why does `cudaMemcpyAsync` need pinned host memory? What did the pageable `[INFO]` line show?
   <details><summary>Answer</summary>The copy engine uses DMA. DMA needs page-locked memory, because the OS must not move or page out the pages during the copy. From pageable memory the driver first copies into a pinned staging buffer, and the call is not truly asynchronous, so it cannot overlap. On this machine one big pageable copy was almost as fast as a pinned one (about 12 vs 13 GB/s). But the 4-stream pipeline with pageable buffers was slower than the serial version (about 19 ms vs 15.5 ms), because nothing overlapped. Do not pin too much memory: pinned pages are removed from the OS's pageable memory.</details>
