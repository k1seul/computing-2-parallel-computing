# ex03 — Memory coalescing: strided access, AoS vs SoA  ★☆☆

**Lecture:** *Performance Considerations*, slides "DRAM Burst – A System View" → "Memory Coalescing" → "Un-coalesced Accesses" → "Determine Coalesced Accesses" → "Example: Strided Accesses" → "Example: AoS vs. SoA".
**Related midterm exercise:** [ex08_transpose](../../../../midterm/cuda-practice/exercises/ex08_transpose/README.md) (coalesced reads and writes through shared memory).

## What you will learn

- DRAM delivers data in aligned chunks (bursts, 32-byte **sectors**). One warp load costs as many sectors as the 32 lanes touch.
- The lecture's rule: `A[X + threadIdx.x]` is coalesced. A stride wastes bandwidth: stride 2 wastes half, stride 3 (`float3 .x`, AoS key) wastes 2/3.
- Why **SoA** beats **AoS** when a kernel reads only one field: 4-byte stride instead of 12-byte stride.
- How to compute **effective bandwidth** in GB/s and compare it with the GPU's peak (about 504 GB/s on the RTX 4070).

## The picture

One warp, lane `i` reads the 4-byte int at byte address `i * stride * 4`. A sector is 32 bytes = 8 ints.

```
               sector 0    sector 1    sector 2    sector 3          sectors   used / fetched
stride 1   :   lanes 0-7   lanes 8-15  lanes 16-23 lanes 24-31   ->      4      128 / 128  = 100 %
stride 2   :   lanes 0-3   lanes 4-7   lanes 8-11  ...           ->      8      128 / 256  =  50 %
stride 3   :   lanes 0-2   lanes 3-5   ...  (12-byte stride)     ->     12      128 / 384  =  33 %
stride >= 8:   lane 0      lane 1      lane 2      ...           ->     32      128 / 1024 = 12.5 %
```

The lecture's AoS and SoA layouts in memory:

```
AoS  d_AoS_data      : [k0 v0 f0][k1 v1 f1][k2 v2 f2][k3 v3 f3] ...   lane i reads k_i -> 12-byte stride
SoA  d_SoA_data.keys : [k0 k1 k2 k3 k4 k5 ...]                         lane i reads keys[i] -> 4-byte stride
     d_SoA_data.values, d_SoA_data.flags: two more separate arrays
```

## Tasks

| Part | Write | Test line |
|---|---|---|
| A | `aos_to_soa` (3 lines), the 3 `cudaMemcpy` calls in `upload_soa`, the body of `read_keys_soa` (1 line) | `A: aos_to_soa + upload_soa + read_keys_soa` |
| B | `coalescing_efficiency` (about 3 lines, host code) | `B: coalescing_efficiency` |
| C | `effective_bandwidth_gbs` (1 line) | `C: effective_bandwidth_gbs` |

```bash
./check.sh 03        # build + test
./check.sh -m 03     # also run memcheck (catches reads/writes past the arrays)
./check.sh -s 03     # run the reference solution instead
```

When all three parts pass, the test prints `[INFO]` timings:

- **Part A:** `read_keys_aos` vs `read_keys_soa` on 2^24 elements. On the RTX 4070 the AoS kernel took about 2x as long. This matches the byte count: AoS moves 12 B (read) + 4 B (write) per element, SoA moves 4 B + 4 B.
- **Part C:** `strided_copy` for strides 1, 2, 4, 8, 16, 32. Compare the `time/stride1` column with the `Part B predicts` column. We measured about 1.0, 1.5, 2.5, 4.5, 4.5, 4.7. That is very close to the prediction, and the curve is flat from stride 8 onward (one lane per sector).

## Hints

Open one hint at a time. Try to write code after each one before you open the next.

### Part A

<details><summary>A · Hint 1: the idea</summary>

AoS to SoA is only a copy: field `key` of struct `i` goes to `keys[i]`, `value` to `values[i]`, and `flag` to `flags[i]`.

The `SoA` struct holds three pointers. In `upload_soa` they already point to device memory (the `cudaMalloc` calls are given). You only copy each host array into the device array it belongs to.

In the kernel, thread `i` reads `keys[i]`. That index has the form `X + threadIdx.x`, so a warp reads 32 consecutive ints (4 sectors, 100 % used).

</details>

<details><summary>A · Hint 2: the steps</summary>

1. `aos_to_soa`: inside the loop, `h_keys[i] = h_AoS_data[i].key;` and the same for `value` and `flag`.
2. `upload_soa`: `cudaMemcpy(d_SoA_data.keys, h_keys, bytes, cudaMemcpyHostToDevice);`, then the same for `values` and `flags`. The size is `bytes` (n ints), not `sizeof(pointer)`.
3. `read_keys_soa`: `if (i < n) out[i] = transform_key(...);`. The struct was passed by value, so use `d_SoA_data.keys[i]` (a dot, not `->`).

</details>

<details><summary>A · Hint 3: almost the answer</summary>

```cpp
// aos_to_soa
for (int i = 0; i < n; ++i) {
    h_keys[i]   = h_AoS_data[i].key;
    h_values[i] = h_AoS_data[i].value;
    h_flags[i]  = h_AoS_data[i].flag;
}

// upload_soa (after the three cudaMalloc calls)
cudaMemcpy(d_SoA_data.keys,   h_keys,   bytes, cudaMemcpyHostToDevice);
cudaMemcpy(d_SoA_data.values, h_values, bytes, cudaMemcpyHostToDevice);
cudaMemcpy(d_SoA_data.flags,  h_flags,  bytes, cudaMemcpyHostToDevice);

// read_keys_soa
if (i < n) out[i] = transform_key(d_SoA_data.keys[i]);
```

</details>

### Part B

<details><summary>B · Hint 1: the idea</summary>

Think like the memory system. Write down the 32 byte addresses of the warp. Turn each into a sector number (`address / 32`). Count how many **different** sector numbers there are: that is how many sectors DRAM must deliver.

Useful bytes = 32 lanes × `elem_bytes`. Fetched bytes = (number of sectors) × 32. The efficiency is useful / fetched.

`std::set` keeps each value only once, so `sectors.size()` is the count of distinct sectors.

</details>

<details><summary>B · Hint 2: the steps</summary>

1. In the loop: `long long addr = (long long)lane * stride_elems * elem_bytes;` (bytes, not elements).
2. `sectors.insert(addr / 32);`
3. After the loop: return `(32.0 * elem_bytes) / (32.0 * sectors.size())`. Use `32.0`, not `32`, or integer division gives 0.
4. Check by hand: stride 2 int gives addresses 0, 8, ..., 248, so sectors 0..7 (8 sectors) and 128 / 256 = 0.5.

</details>

<details><summary>B · Hint 3: almost the answer</summary>

```cpp
for (int lane = 0; lane < 32; ++lane) {
    long long addr = (long long)lane * stride_elems * elem_bytes;
    sectors.insert(addr / 32);
}
return (32.0 * elem_bytes) / (32.0 * (double)sectors.size());
```

</details>

### Part C

<details><summary>C · Hint 1: the idea</summary>

GB/s means "billions of bytes per second". You have bytes and **milliseconds**, so convert the time to seconds first.

</details>

<details><summary>C · Hint 2: the steps</summary>

1. Seconds = `ms * 1e-3`.
2. Bytes per second = `useful_bytes / seconds`.
3. GB/s = bytes per second / `1e9`.
4. Together: `useful_bytes / (ms * 1e-3) / 1e9`, which is the same as `useful_bytes / (ms * 1e6)`.

</details>

<details><summary>C · Hint 3: almost the answer</summary>

```cpp
return useful_bytes / (ms * 1e6);
```

</details>

## Common mistakes

| Symptom | Cause |
|---|---|
| `aos_to_soa: h_keys is wrong (n = 1)` | the loop body in `aos_to_soa` is still empty, or two fields are swapped |
| `upload_soa: device array d_SoA_data.flags does not match the host data` | one `cudaMemcpy` is missing or copies the wrong host array |
| `upload_soa: a CUDA call failed with "invalid argument"` | wrong byte count: `sizeof(d_SoA_data.keys)` is the size of a **pointer** (8 B), not of the array. Use `bytes` |
| `out-of-bounds write: out[1] was modified (only 1 elements are valid)` | missing `if (i < n)` in `read_keys_soa` |
| B: `expected 0.5000, got 0.0000` | integer division: `32 * elem_bytes / (sectors.size() * 32)`. Make one operand a `double` |
| B: `expected 1.0000, got 4.0000` | address counted in elements, not bytes (forgot `* elem_bytes`), or you used 128-byte lines (`addr / 128`) instead of 32-byte sectors |
| C: `expected 1000.000 GB/s, got 1.000` | milliseconds not converted: use `bytes / (ms * 1e6)` |

## Check yourself (exam style)

1. In the naive matrix multiplication kernel from the lecture, the inner loop reads `M[Row*Width+k]` and `N[k*Width+Col]`, with `Col = blockIdx.x*blockDim.x + threadIdx.x`. Use the `A[X + threadIdx.x]` rule to decide which access is coalesced.
   <details><summary>Answer</summary>`N[k*Width + blockIdx.x*blockDim.x + threadIdx.x]` has the form `X + threadIdx.x` (X = `k*Width + blockIdx.x*blockDim.x` does not depend on `threadIdx.x`), so neighbouring threads read neighbouring floats: coalesced. In the lecture's picture for `M`, thread T0 handles row 0, T1 row 1, and so on. They read `M[0*Width+k]`, `M[1*Width+k]`, ..., which are `Width` floats apart, so every thread hits a different burst: not coalesced (with Width ≥ 8 floats, Part B gives 12.5 %). Note: in the real kernel all 32 threads of a warp usually share one `Row` (when `blockDim.x` ≥ 32), so they all read the *same* `M` element. That is one sector, broadcast to the warp, which is cheap. The fix in the lecture for both cases is tiling: load tiles into shared memory with coalesced reads.</details>
2. Lane `i` reads `in[31 - i]` instead of `in[i]` (a reversed order inside the warp). How many 32-byte sectors does the warp load touch?
   <details><summary>Answer</summary>Still 4, so it is still fully coalesced. The slide says it: "A permutation within the same bursts does not add requests. Address sets determine coalescing." The set of addresses is the same 128 bytes; the order of the lanes does not matter. Part B's function also counts only the set of sectors.</details>
3. The lecture says `input[2*i]` wastes half the bandwidth and `input2[i].x` (a `float3`) wastes 2/3. Show both with sector counts.
   <details><summary>Answer</summary>`input[2*i]`: addresses 0, 8, ..., 248 → sectors 0..7 = 8 sectors = 256 B fetched for 128 B used → 50 % wasted. `float3 .x`: `sizeof(float3)` = 12, addresses 0, 12, ..., 372 → sectors 0..11 = 12 sectors = 384 B for 128 B → 2/3 wasted. The AoS `key` (struct of 3 ints) is exactly the same 12-byte stride.</details>
4. A kernel reads only `key` from 16M elements and writes one int per element. How many bytes cross the DRAM bus per element with AoS and with SoA, and what time ratio do you expect? When is AoS not a problem?
   <details><summary>Answer</summary>AoS: every sector of the struct array is touched, so all 12 B are read, plus 4 B written = 16 B. SoA: 4 B + 4 B = 8 B. Expected ratio about 2x; the `[INFO]` line measured about 2x on the RTX 4070. AoS is fine when each thread uses **all** fields of its struct: the extra bytes are then useful, and the caches keep the sectors between the three loads. (A quick test on the RTX 4070 that reads `key`, `value` and `flag` took the same time with AoS and SoA.) AoS is wasteful when a kernel uses only some of the fields.</details>
5. Modern GPUs have 128-byte L1 cache lines made of four 32-byte sectors. For an int access with stride 32, what is the efficiency if memory moves whole sectors? What would it be if it had to move whole 128-byte lines? Which matches the `[INFO]` table?
   <details><summary>Answer</summary>Sectors: each lane needs its own sector, so 4 useful bytes per 32 fetched = 12.5 %. Whole lines: 4 / 128 = 3.1 %. The measured table matches sectors: strides 8, 16 and 32 all take about the same time (about 4.5x stride 1), because from stride 8 on each lane already has its own sector. Only the touched sectors of a line are fetched from L2/DRAM.</details>
6. A kernel reads 2^26 floats and writes 2^26 floats in 1.2 ms. What is its effective bandwidth, and what fraction of the RTX 4070's 504 GB/s peak is that?
   <details><summary>Answer</summary>Bytes = 2 × 2^26 × 4 = 536,870,912. GB/s = 536,870,912 / (1.2 × 1e6) ≈ 447 GB/s, about 89 % of 504 GB/s. That is close to the best a simple copy reaches in practice; the stride-1 row of the `[INFO]` table reached about 460 GB/s.</details>
