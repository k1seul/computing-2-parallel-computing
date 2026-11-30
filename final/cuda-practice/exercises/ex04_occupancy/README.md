# ex04 — Occupancy: resource limits, the occupancy API, waves  ★☆☆

**Lecture:** *Performance Considerations*, slides "Occupancy" → "Resources Are Limited" → "Resource Limits" → "Thread Block Sizing" → "Occupancy" (the H100 table) → "Occupancy" (achieved occupancy, 10 SMs × 2 blocks) → "Occupancy and Performance" → "Occupancy Calculator".

## What you will learn

- **Theoretical occupancy** = resident threads per SM / maximum threads per SM. The number of resident blocks is the **minimum** of four limits: blocks, threads, registers, shared memory.
- How to get the real numbers from CUDA: `cudaDeviceProp` limits, `cudaOccupancyMaxActiveBlocksPerMultiprocessor` and `cudaOccupancyMaxPotentialBlockSize`.
- Why the real GPU can fit **fewer** blocks than the lecture formula says (reserved shared memory, allocation granularity).
- **Waves** and the **tail effect**: 21 equal blocks on 20 slots take as long as 40.
- Why a memory-bound kernel does not need 100 % occupancy.

## The picture

The lecture's H100 example:

```
H100 SM : 2048 threads, 32 blocks, 65,536 registers, 228 KB shared memory
kernel  : 256 threads/block, 64 registers/thread, 64 KB shared memory/block

B_blocks  = 32
B_threads = 2048 / 256          = 8
B_regs    = 65536 / (256 * 64)  = 4
B_smem    = floor(228 / 64)     = 3     <- tightest limit
-> 3 blocks = 768 threads = 24 warps -> 768 / 2048 = 37.5 %
```

Waves, from the "achieved occupancy" slide:

```
10 SMs x 2 blocks per SM = 20 slots per wave, grid = 21 equal blocks
wave 1: [####################]  20 blocks
wave 2: [#...................]   1 block, 19 slots idle  -> 2 block-times for 21 blocks of work
```

This machine (RTX 4070, CC 8.9): 46 SMs. Per SM: 1536 threads, 24 blocks, 65,536 registers, 100 KB (102,400 B) shared memory.

## Tasks

| Part | Write | Test line |
|---|---|---|
| A | three limits in `max_blocks_per_sm`, one line in `theoretical_occupancy` (host arithmetic) | `A: max_blocks_per_sm + theoretical_occupancy` |
| B | `limits_from_device` (4 lines), one API call each in `api_blocks_per_sm` and `api_best_block_size` | `B: limits_from_device + api_blocks_per_sm + api_best_block_size` |
| C | `num_waves` and `blocks_in_last_wave` (1–3 lines each, host arithmetic) | `C: num_waves + blocks_in_last_wave` |

```bash
./check.sh 04        # build + test
./check.sh -s 04     # run the reference solution instead
```

The parts are independent; do them in any order. When all pass, the test prints three `[INFO]` blocks:

1. **Formula vs API** on the real GPU, using `cudaFuncGetAttributes(...).numRegs` for each kernel. Rows marked `<- differs` are `staged_kernel` with dynamic shared memory: the API fits fewer blocks because the driver reserves 1 KB of shared memory per block (see Check yourself 5).
2. **Tail effect:** a kernel where every block spins for the same time. On the RTX 4070 (6 blocks of 256 threads per SM → 276 per wave), 277 blocks took about 2x as long as 276, and 553 blocks about 3x.
3. **Bandwidth vs occupancy:** a memory-bound copy whose occupancy is lowered by requesting unused dynamic shared memory. In a quiet run on the RTX 4070, the 1-element-per-thread copy stayed near 460 GB/s down to about 67 % occupancy, dropped a little at 50 % (about 425 GB/s) and clearly at 33 % and 17 % (about 357 and 199 GB/s). The 4-elements-per-thread copy stayed near 460 GB/s down to 33 %. Numbers move around when other programs share the GPU.

## Hints

Open one hint at a time. Try to write code after each one before you open the next.

### Part A

<details><summary>A · Hint 1: the idea</summary>

Each SM resource is a budget. For each budget, ask "how many **whole** blocks fit?" That is an integer division. A block starts only when **all** of its threads, registers and shared memory fit, so the smallest of the four answers wins.

Registers are counted per thread, so one block needs `threads_per_block * regs_per_thread` registers.

Occupancy is about threads: `blocks * threads_per_block` resident threads out of `max_threads`.

</details>

<details><summary>A · Hint 2: the steps</summary>

1. `b_threads = sm.max_threads / threads_per_block;`
2. `b_regs = sm.regs / (threads_per_block * regs_per_thread);`
3. `b_smem`: if `smem_per_block == 0`, use `b_blocks` (shared memory is no limit), otherwise `sm.smem_bytes / smem_per_block`.
4. `theoretical_occupancy`: cast to `double` **before** dividing, e.g. `(double)(blocks * threads_per_block) / sm.max_threads`.
5. Check with the lecture example: 8, 4, 3 → 3 blocks → 768 / 2048 = 0.375.

</details>

<details><summary>A · Hint 3: almost the answer</summary>

```cpp
int b_blocks  = sm.max_blocks;  // given
int b_threads = sm.max_threads / threads_per_block;
int b_regs    = sm.regs / (threads_per_block * regs_per_thread);
int b_smem    = (smem_per_block == 0) ? b_blocks : sm.smem_bytes / smem_per_block;
return std::min(std::min(b_blocks, b_threads), std::min(b_regs, b_smem));

// theoretical_occupancy
return (double)(blocks * threads_per_block) / sm.max_threads;
```

</details>

### Part B

<details><summary>B · Hint 1: the idea</summary>

The driver knows the real SM limits and how many registers and how much static shared memory the compiled kernel uses. The two API calls do the same "min of the limits" as Part A, but with the exact hardware allocation rules. You only call them; the lecture slide "Occupancy Calculator" shows both calls.

`limits_from_device` just copies four `cudaDeviceProp` fields into your struct. Make sure you take the **per-SM** shared memory, not the per-block limit.

</details>

<details><summary>B · Hint 2: the steps</summary>

1. `sm.max_threads = prop.maxThreadsPerMultiProcessor;` and likewise `maxBlocksPerMultiProcessor`, `regsPerMultiprocessor`, `(int)prop.sharedMemPerMultiprocessor`.
2. `cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocksPerSM, kernel, threads_per_block, dynamic_smem_bytes);` The argument order is: output, kernel, block size, dynamic shared memory.
3. `cudaOccupancyMaxPotentialBlockSize(&minGridSize, &bestBlockSize, kernel, dynamic_smem_bytes, 0);` The last argument 0 means "no block size limit".

</details>

<details><summary>B · Hint 3: almost the answer</summary>

```cpp
// limits_from_device
sm.max_threads = prop.maxThreadsPerMultiProcessor;
sm.max_blocks  = prop.maxBlocksPerMultiProcessor;
sm.regs        = prop.regsPerMultiprocessor;
sm.smem_bytes  = (int)prop.sharedMemPerMultiprocessor;

// api_blocks_per_sm
cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocksPerSM, kernel, threads_per_block,
                                              dynamic_smem_bytes);

// api_best_block_size
cudaOccupancyMaxPotentialBlockSize(&minGridSize, &bestBlockSize, kernel, dynamic_smem_bytes, 0);
```

</details>

### Part C

<details><summary>C · Hint 1: the idea</summary>

A wave is every block that can run at the same time: `sms * blocks_per_sm`. The GPU starts new blocks only as old ones finish, so with equal-length blocks the grid runs in waves. The number of waves is a division rounded **up**. The last wave holds whatever is left after the full waves.

</details>

<details><summary>C · Hint 2: the steps</summary>

1. `wave = sms * blocks_per_sm;`
2. `num_waves = (blocks + wave - 1) / wave;` (integer ceil). This gives 0 for `blocks == 0`.
3. `blocks_in_last_wave = blocks - (num_waves - 1) * wave;`, but return 0 when there are no waves.
4. Do not use `blocks % wave`. For 20 blocks on 20 slots it gives 0, but the last (only) wave is full: 20.

</details>

<details><summary>C · Hint 3: almost the answer</summary>

```cpp
int num_waves(int blocks, int sms, int blocks_per_sm) {
    int wave = sms * blocks_per_sm;
    return (blocks + wave - 1) / wave;
}

int blocks_in_last_wave(int blocks, int sms, int blocks_per_sm) {
    int waves = num_waves(blocks, sms, blocks_per_sm);
    if (waves == 0) return 0;
    return blocks - (waves - 1) * sms * blocks_per_sm;
}
```

</details>

## Common mistakes

| Symptom | Cause |
|---|---|
| A: `expected 3 blocks (occupancy 0.3750), got 3 blocks (occupancy 0.0000)` | integer division in `theoretical_occupancy`: cast to `double` first |
| A: `[same kernel without shared memory: registers limit]: expected 4 blocks ..., got 8 blocks` | `sm.regs / regs_per_thread` forgets that a block needs `threads_per_block * regs_per_thread` registers |
| The run stops right after `=== ex04 occupancy ===` with `timeout: the monitored command dumped core` | integer division by zero: some cases have `smem_per_block == 0` |
| B: `limits_from_device: expected {1536, 24, 65536, 102400}, got {1536, 24, 65536, 49152}` | used `sharedMemPerBlock` (the 48 KB per-block default) instead of `sharedMemPerMultiprocessor` |
| B: `api_blocks_per_sm(staged_kernel, 32 threads, 4096 B dynamic smem): expected 20, got 24` | passed `0` instead of `dynamic_smem_bytes` to the API |
| C: `expected 2 waves with 1 blocks in the last, got 1 waves with 21` | rounded the number of waves down instead of up |
| C: `[exactly one full wave]: expected 1 waves with 20 blocks in the last, got 1 waves with 0` | used `blocks % wave` for the last wave |

## Check yourself (exam style)

1. Take the lecture's H100 kernel (256 threads, 64 registers/thread) but give it 32 KB of shared memory per block instead of 64 KB. Which limit is tightest now, and what is the occupancy?
   <details><summary>Answer</summary>B_blocks = 32, B_threads = 8, B_regs = 65536 / (256 × 64) = 4, B_smem = floor(228 / 32) = 7. The minimum is 4 (registers): 4 × 256 = 1024 threads = 32 warps = 50 %. Halving the shared memory moved the bottleneck from shared memory to registers, so it gained only one block.</details>
2. The slide "Resource Limits" says thread blocks can be too small: "1-warp thread blocks → 64 warps per SM (probably not enough)". With the slide's H100 limits, how many warps are actually resident with 32-thread blocks?
   <details><summary>Answer</summary>B_blocks = 32 is the tightest limit (B_threads = 64), so 32 blocks × 1 warp = 32 warps out of the 64 possible = 50 %. 64 warps per SM is the maximum, and 1-warp blocks cannot reach it. On the RTX 4070 (24 blocks per SM, 48 warps max) it is 24 warps = 50 %.</details>
3. The slide also says blocks can be too big: "a thread block is not started until resources are available for all threads". On the H100, a 1024-thread block uses 40 registers per thread. How many blocks fit? On the RTX 4070, what about any 1024-thread block?
   <details><summary>Answer</summary>H100: one block needs 1024 × 40 = 40,960 registers, so B_regs = floor(65536 / 40960) = 1 → 1024 threads = 50 %. The remaining 24,576 registers would be enough for 614 more threads, but not for a whole second block. RTX 4070: B_threads = floor(1536 / 1024) = 1 → 66.7 %, even with few registers. 512- or 768-thread blocks reach 100 % (3 × 512 or 2 × 768 = 1536).</details>
4. Lecture example: 10 SMs, 2 resident blocks per SM, 21 equal-duration blocks. How many waves, how many blocks in the last wave, and what fraction of the slot-time is used? What grid sizes avoid the problem?
   <details><summary>Answer</summary>Wave = 20 blocks. 21 blocks → 2 waves, 1 block in the last. The grid takes 2 block-times for 21 blocks of work: 21 / 40 = 52.5 % of the slots are used, and in the second wave 19 of 20 slots are idle. Use a multiple of the wave size (20, 40, ...), or many more blocks so the tail is a small fraction. Or use fewer, longer blocks that loop over the work (grid-stride loop) with exactly one wave. The `[INFO]` demo shows it: 277 blocks took about 2x as long as 276 on the RTX 4070.</details>
5. The `[INFO]` table shows `staged_kernel` with 256 threads and 16 KB of dynamic shared memory: formula 6 blocks, API 5. Explain the difference. Name another reason the formula can be too optimistic.
   <details><summary>Answer</summary>The driver reserves 1 KB of shared memory per block (`reservedSharedMemPerBlock` = 1024 on this GPU). So each block really needs 16,384 + 1,024 = 17,408 B, and floor(102,400 / 17,408) = 5. With 8 KB: floor(102,400 / 9,216) = 11, not 12. With 32 KB: floor(102,400 / 33,792) = 3, the same as the formula. Other reasons: registers are allocated per warp in units of 256 (registers per thread are rounded up to a multiple of 8), shared memory is allocated in fixed-size units, and the L1/shared-memory split (carveout) can leave less shared memory than the maximum. Nsight Compute and the API include these rules; the lecture formula does not.</details>
6. Why does `cudaOccupancyMaxPotentialBlockSize` pick 896 threads for `reg_heavy_kernel`, which nvcc 12.4 compiles to 72 registers per thread? Is 100 % occupancy needed for good performance?
   <details><summary>Answer</summary>On the RTX 4070, 256 threads: B_regs = floor(65536 / 18432) = 3 → 768 threads (50 %). 896 threads: 896 × 72 = 64,512 ≤ 65,536 → 1 block = 896 threads (58.3 %), the best possible. 1024 threads would need 73,728 registers, so not even one block fits (the launch fails). 100 % is not needed: the lecture says "once the needed occupancy is reached, further increase won't improve performance". In the `[INFO]` demo the memory-bound copy kept close to full bandwidth down to about 67 % occupancy. With 4 independent elements per thread it held up to about 33 %. More independent work per thread means less occupancy is needed.</details>
