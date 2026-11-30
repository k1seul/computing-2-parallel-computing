// ex01 — Streams, events and a copy/compute pipeline                ★★☆
//
// Lecture : "Thread Execution Efficiency 1"
//           slides "CUDA Streams", "Concurrency" (Pipelining Operations on GPU),
//           "Stream Semantics", "Requirements for Concurrency", "Pinned Memory",
//           "Explicit Synchronization", "An Explicit Dependency Between Streams"
// Hints   : exercises/ex01_streams_pipeline/README.md  (3 levels per part, open one at a time)
// Check   : ./check.sh 01          (and ./check.sh -m 01 for memcheck)
//
// What we build:
//   A  copy in one stream, compute in another, and an EVENT that orders them
//      without making the host wait
//   B  a chunked pipeline H2D -> kernel -> D2H spread over several streams, so
//      the copies of one chunk overlap with the kernel of another
//   C  timing one copy with CUDA events (cudaEventRecord / cudaEventSynchronize)
//
// All host buffers in this exercise are PINNED (cudaMallocHost), which
// cudaMemcpyAsync needs in order to be truly asynchronous.
// The test creates the streams with cudaStreamNonBlocking, so the legacy
// default stream (stream 0) does NOT order anything for you here.
//
// Fill in every block marked TODO. Everything else is already done for you.
// CUDA_CHECK(...) comes from common/harness.cuh: wrap every runtime call in it.

#include <cuda_runtime.h>

#pragma nv_diag_suppress 550  // silence "set but never used" while the TODOs are empty
#pragma nv_diag_suppress 177  // silence "declared but never referenced" (same reason)

// ---------------------------------------------------------------------------
// Part A: an explicit dependency between two streams (lecture slide with the
// same name). Given kernel: out[i] = 2 * d[i] + 1.
// ---------------------------------------------------------------------------
__global__ void consume(const float* d, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = 2.0f * d[i] + 1.0f;
}

// Enqueue, in this order:
//   1. copy h -> d (n floats) in copyStream
//   2. record the event `ready` in copyStream (it "fires" when the copy is done)
//   3. make computeStream wait for `ready`  (the GPU waits, the host does NOT)
//   4. launch consume in computeStream
// Then RETURN. Do not synchronize here: the caller does independent CPU work
// and later calls cudaStreamSynchronize(computeStream) itself.
// The test holds copyStream back for a moment and checks that this function
// returns without waiting and that consume never reads d before the copy.
void copy_then_consume(float* d, const float* h, float* out, int n,
                       cudaStream_t copyStream, cudaStream_t computeStream) {
    size_t bytes = (size_t)n * sizeof(float);
    int block = 256;
    int grid = (n + block - 1) / block;

    cudaEvent_t ready;
    CUDA_CHECK(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));

    // STEP 1: asynchronous copy host -> device in copyStream
    // TODO: CUDA_CHECK(cudaMemcpyAsync(d, h, bytes, cudaMemcpyHostToDevice, copyStream));

    // STEP 2: record `ready` in copyStream, right after the copy
    // TODO

    // STEP 3: computeStream waits for `ready` (flags = 0)
    // TODO

    // STEP 4: launch consume(d, out, n) in computeStream
    //         <<<grid, block, shared-memory bytes = 0, stream>>>
    // TODO
    (void)bytes;
    (void)grid;
    (void)d;
    (void)h;
    (void)out;
    (void)copyStream;
    (void)computeStream;

    // Destroying the event here is fine: CUDA releases it once it completes,
    // and cudaStreamWaitEvent has already captured what to wait for.
    CUDA_CHECK(cudaEventDestroy(ready));
}

// ---------------------------------------------------------------------------
// Part B: pipelining H2D -> kernel -> D2H over several streams
// (slide "Concurrency": split the work into chunks; while chunk c computes,
// chunk c+1 is being copied in and chunk c-1 is being copied out).
//
// Given kernel: some arithmetic per element; `work` = loop length (the test
// uses a small value for correctness and a big one for the timing).
//
//   n = 10, nchunks = 4  ->  chunk = ceil(10/4) = 3
//   chunk c:   0       1       2       3
//   offset:    0       3       6       9
//   count:     3       3       3       1   <- remainder chunk
//   stream:    streams[c % nstreams]
// With ceil-sized chunks, the last chunks can even be EMPTY
// (n = 10, nchunks = 8 -> chunk = 2, chunks 5..7 start at 10, 12, 14).
// ---------------------------------------------------------------------------
__global__ void process(const float* in, float* out, int n, int work) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float x = in[i];
        float y = x;
        for (int k = 0; k < work; k++) y = y * 0.999f + x * 0.001f;
        out[i] = y + 1.0f;
    }
}

// h_in / h_out are pinned host buffers, d_in / d_out device buffers, all of
// n floats. Only ENQUEUE the work; the caller synchronizes afterwards.
void pipeline(const float* h_in, float* h_out, float* d_in, float* d_out, int n,
              int nchunks, cudaStream_t* streams, int nstreams, int work) {
    int chunk = (n + nchunks - 1) / nchunks;
    for (int c = 0; c < nchunks; ++c) {
        // STEP 1: where does chunk c start, and how many elements does it have?
        int offset = 0;  // TODO: c * chunk
        int count = 0;   // TODO: chunk, but at most n - offset
        if (count <= 0) continue;  // empty chunk at the end: nothing to do
        cudaStream_t s = streams[c % nstreams];
        size_t bytes = (size_t)count * sizeof(float);

        // STEP 2: copy this chunk of h_in to d_in, asynchronously, in stream s
        // TODO

        // STEP 3: launch process on this chunk in stream s
        //         (count elements, 256 threads per block, ceil(count / 256) blocks)
        // TODO

        // STEP 4: copy this chunk of d_out back to h_out, asynchronously, in s
        // TODO
        (void)s;
        (void)bytes;
    }
    (void)h_in;
    (void)h_out;
    (void)d_in;
    (void)d_out;
    (void)nstreams;
    (void)work;
}

// ---------------------------------------------------------------------------
// Part C: time ONE host -> device copy of n floats in stream s with events,
// and return the time in milliseconds.
// Events are markers in a stream. The GPU stamps the time when it reaches
// them, so `start` and `stop` must be recorded in the SAME stream as the copy.
// ---------------------------------------------------------------------------
float time_h2d_ms(float* d, const float* h, int n, cudaStream_t s) {
    size_t bytes = (size_t)n * sizeof(float);
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    float ms = 0.0f;

    // STEP 1: record start in s
    // STEP 2: cudaMemcpyAsync h -> d in s
    // STEP 3: record stop in s
    // STEP 4: make the HOST wait until stop has happened (cudaEventSynchronize)
    // STEP 5: ms = time between start and stop (cudaEventElapsedTime)
    // TODO
    (void)bytes;
    (void)d;
    (void)h;
    (void)s;

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    return ms;
}
