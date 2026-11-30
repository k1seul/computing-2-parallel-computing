// ex15 — Multi-GPU Jacobi with halo exchange (simulated on one GPU)   ★★★
//
// Lecture : "Multi-GPU Programming" (intra-node part)
//           slides "Managing multiple GPUs from a single CPU thread",
//           "Peer-to-peer memcopy", "Enabling GPUDirect", "The Rules",
//           "Example: Jacobi Solver", "Domain Decomposition",
//           "EXAMPLE JACOBI Top/Bottom Halo",
//           "SINGLE THREADED MULTI GPU PROGRAMMING", "GPUDIRECT P2P Enable P2P"
// Hints   : exercises/ex15_multi_gpu_jacobi/README.md  (3 levels per part, open one at a time)
// Check   : ./check.sh 15          (and ./check.sh -m 15 for memcheck)
//
// What we compute: Jacobi steps on an nx x ny grid, row-major (a[iy * nx + ix]):
//
//     a_new[iy][ix] = 0.25 * (a[iy][ix+1] + a[iy][ix-1] + a[iy-1][ix] + a[iy+1][ix])
//
// for every row iy and the columns 1 <= ix <= nx-2. Columns 0 and nx-1 are
// fixed boundary values (never written). In y the grid is PERIODIC: the row
// above row 0 is row ny-1, the row below row ny-1 is row 0 (as on the slides).
// The rows are split into num_domains horizontal stripes; each stripe is one "GPU".
//
// ONE REAL GPU, MANY LOGICAL GPUs: this machine has one GPU. Domain d runs on
// the real device dev_of(d) = d % device_count, so here every domain lands on
// device 0. Each domain still gets its own buffers and its own stream, and the
// code calls cudaSetDevice(dev) before it works on a domain, exactly like the
// lecture's single-threaded multi-GPU loop. The same code runs unchanged on a
// node with 2, 4 or 8 GPUs.
//
// Do the parts in order: B and C use your Part A, C uses your Part B.
// Part D is independent.

#include <cuda_runtime.h>

#include <cmath>
#include <utility>

#include "harness.cuh"  // CUDA_CHECK

// The TODO placeholders below are "set but never used" until you fill them in.
#pragma nv_diag_suppress 550

static int real_device_count() {
    int count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&count));
    return count;
}

// Logical domain d -> real device id.
static int dev_of(int d, int device_count) { return d % device_count; }

// One domain = one horizontal stripe of the grid = one (logical) GPU.
//
//   local row 0            top halo     (copy of the last row of the domain above)
//   local rows iy_start .. iy_end-1     the rows this domain owns (iy_start = 1)
//   local row iy_end       bottom halo  (copy of the first row of the domain below)
//
// so a and a_new hold (iy_end + 1) * nx floats each, on device `dev`.
struct Domain {
    int dev = 0;              // real device id = dev_of(d, device_count)
    int row_start = 0;        // GLOBAL index of the first row this domain owns
    int iy_start = 1;         // LOCAL index of the first owned row
    int iy_end = 1;           // LOCAL index one past the last owned row
    float* a = nullptr;       // current values (device memory of `dev`)
    float* a_new = nullptr;   // next values
    float* l2_norm_d = nullptr;  // 1 float on the device: sum of squared changes
    float* l2_norm_h = nullptr;  // 1 float in pinned host memory
    cudaStream_t stream = nullptr;  // this domain's stream (created on `dev`)
};

// ---------------------------------------------------------------------------
// GIVEN: the Jacobi kernel (slide "Example: Jacobi Solver"; the slide writes
// -0.25 * -( ... ), which is the same as 0.25 * ( ... )).
// It updates the owned rows iy_start .. iy_end-1, reads one row above and one
// below (the halos for the first and last owned row), and adds the squared
// change of every point to *l2_norm. The block first sums its own values
// (warp shuffles, then shared memory) so there is only ONE atomicAdd per block.
// Needs blockDim.x == 32 (one warp per block row) and blockDim.y <= 32.
// ---------------------------------------------------------------------------
__global__ void jacobi_kernel(float* a_new, const float* a, float* l2_norm, int iy_start,
                              int iy_end, int nx) {
    int iy = blockIdx.y * blockDim.y + threadIdx.y + iy_start;
    int ix = blockIdx.x * blockDim.x + threadIdx.x + 1;
    float local_l2 = 0.0f;
    if (iy < iy_end && ix < nx - 1) {
        float new_val = 0.25f * (a[iy * nx + ix + 1] + a[iy * nx + ix - 1] +
                                 a[(iy - 1) * nx + ix] + a[(iy + 1) * nx + ix]);
        a_new[iy * nx + ix] = new_val;
        float residue = new_val - a[iy * nx + ix];
        local_l2 = residue * residue;
    }
    // block-wide sum of local_l2 (reduction lecture, "Option 2" style)
    __shared__ float warp_sums[32];
    for (int offset = 16; offset > 0; offset /= 2)
        local_l2 += __shfl_down_sync(0xffffffffu, local_l2, offset);
    if (threadIdx.x == 0) warp_sums[threadIdx.y] = local_l2;  // warp = block row
    __syncthreads();
    if (threadIdx.y == 0) {
        float v = (threadIdx.x < blockDim.y) ? warp_sums[threadIdx.x] : 0.0f;
        for (int offset = 16; offset > 0; offset /= 2)
            v += __shfl_down_sync(0xffffffffu, v, offset);
        if (threadIdx.x == 0) atomicAdd(l2_norm, v);
    }
}

// ---------------------------------------------------------------------------
// Part A: domain decomposition (host code, slide "Domain Decomposition").
//
// Split the ny rows into num_domains horizontal stripes, as evenly as
// possible: every domain gets ny / num_domains rows, and the FIRST
// (ny % num_domains) domains get one extra row. Domains are in order, so
// domain d starts right after domain d-1 ends.
//
//   ny = 10, num_domains = 4  ->  rows 3, 3, 2, 2   row_start 0, 3, 6, 8
//
// Output: *row_start = global index of the first row of domain d,
//         *num_rows  = how many rows domain d owns.
// You may assume 1 <= num_domains <= ny.
// ---------------------------------------------------------------------------
void decompose(int ny, int num_domains, int d, int* row_start, int* num_rows) {
    // STEP 1: base size and remainder.
    int chunk = 0;  // TODO: ny / num_domains
    int rem = 0;    // TODO: ny % num_domains

    // STEP 2: domains 0 .. rem-1 get chunk + 1 rows, the others chunk rows.
    // TODO: *num_rows = ...

    // STEP 3: row_start = rows of all domains before d
    //         = d * chunk + (number of earlier domains that got an extra row).
    // TODO: *row_start = ...
    *row_start = 0;
    *num_rows = 0;
    (void)chunk;
    (void)rem;
    (void)ny;
    (void)num_domains;
    (void)d;
}

// ---------------------------------------------------------------------------
// GIVEN: allocate and fill every domain (uses your Part A).
// h_grid holds the whole ny x nx grid. Domain d gets its own rows and the two
// halo rows (with the periodic wrap). Everything is put into BOTH a and a_new,
// so the fixed boundary columns are correct in both buffers.
// Note cudaSetDevice before cudaMalloc / cudaStreamCreate: memory and streams
// belong to the device that is current when they are created.
// ---------------------------------------------------------------------------
void setup_domains(Domain* dom, int num_domains, int nx, int ny, const float* h_grid) {
    const int device_count = real_device_count();
    for (int d = 0; d < num_domains; ++d) {
        Domain& D = dom[d];
        D.dev = dev_of(d, device_count);
        CUDA_CHECK(cudaSetDevice(D.dev));
        int rows = 0;
        decompose(ny, num_domains, d, &D.row_start, &rows);
        D.iy_start = 1;
        D.iy_end = D.iy_start + rows;
        size_t bytes = (size_t)(D.iy_end + 1) * nx * sizeof(float);
        CUDA_CHECK(cudaMalloc(&D.a, bytes));
        CUDA_CHECK(cudaMalloc(&D.a_new, bytes));
        CUDA_CHECK(cudaMalloc(&D.l2_norm_d, sizeof(float)));
        CUDA_CHECK(cudaMallocHost(&D.l2_norm_h, sizeof(float)));
        CUDA_CHECK(cudaStreamCreate(&D.stream));

        const size_t row_bytes = nx * sizeof(float);
        int top_row = (D.row_start - 1 + ny) % ny;  // global row above my first row
        int bottom_row = (D.row_start + rows) % ny;  // global row below my last row
        for (float* buf : {D.a, D.a_new}) {
            if (rows > 0)
                CUDA_CHECK(cudaMemcpy(buf + (size_t)D.iy_start * nx,
                                      h_grid + (size_t)D.row_start * nx, rows * row_bytes,
                                      cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(buf, h_grid + (size_t)top_row * nx, row_bytes,
                                  cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(buf + (size_t)D.iy_end * nx, h_grid + (size_t)bottom_row * nx,
                                  row_bytes, cudaMemcpyHostToDevice));
        }
    }
}

// GIVEN: copy the owned rows of every domain (from `a`, the newest values
// after the swap) back into the whole grid h_grid.
void download_domains(const Domain* dom, int num_domains, int nx, float* h_grid) {
    for (int d = 0; d < num_domains; ++d) {
        const Domain& D = dom[d];
        CUDA_CHECK(cudaSetDevice(D.dev));
        CUDA_CHECK(cudaDeviceSynchronize());
        int rows = D.iy_end - D.iy_start;
        if (rows > 0)
            CUDA_CHECK(cudaMemcpy(h_grid + (size_t)D.row_start * nx, D.a + (size_t)D.iy_start * nx,
                                  (size_t)rows * nx * sizeof(float), cudaMemcpyDeviceToHost));
    }
}

// GIVEN: free everything.
void free_domains(Domain* dom, int num_domains) {
    for (int d = 0; d < num_domains; ++d) {
        Domain& D = dom[d];
        CUDA_CHECK(cudaSetDevice(D.dev));
        CUDA_CHECK(cudaStreamSynchronize(D.stream));
        CUDA_CHECK(cudaStreamDestroy(D.stream));
        CUDA_CHECK(cudaFree(D.a));
        CUDA_CHECK(cudaFree(D.a_new));
        CUDA_CHECK(cudaFree(D.l2_norm_d));
        CUDA_CHECK(cudaFreeHost(D.l2_norm_h));
        D = Domain();
    }
}

// ---------------------------------------------------------------------------
// Part B: halo exchange of domain d (slides "EXAMPLE JACOBI Top/Bottom Halo").
//
// Ring neighbours (periodic in y), exactly as on the slides:
//     top    = d > 0 ? d - 1 : num_domains - 1
//     bottom = (d + 1) % num_domains
//
// After the kernel has written a_new, domain d sends TWO rows of its a_new:
//   (1) its FIRST owned row (local row iy_start)  -> the BOTTOM halo of top
//       (local row iy_end of the top domain)
//   (2) its LAST owned row (local row iy_end - 1) -> the TOP halo of bottom
//       (local row 0 of the bottom domain)
//
//        domain top:    | ...owned rows... | halo row iy_end[top] |  <-- (1)
//        domain d:      | halo 0 | row iy_start ... row iy_end-1 | halo |
//        domain bottom: | halo row 0 | ...owned rows...          <-- (2)
//
// Each copy is one row = nx floats. Use
//     cudaMemcpyPeerAsync(dst, dst_dev, src, src_dev, bytes, stream)
// with dom[d].stream, so the copies run after domain d's kernel (same stream).
// With one domain, top == bottom == d: the copies wrap around inside one
// buffer. That IS the periodic boundary.
// ---------------------------------------------------------------------------
void halo_exchange(Domain* dom, int num_domains, int d, int nx) {
    // STEP 1: the two ring neighbours.
    const int top = 0;     // TODO
    const int bottom = 0;  // TODO
    const size_t row_bytes = nx * sizeof(float);

    // STEP 2: copy (1): first owned row of d -> bottom halo of top.
    //   dst = dom[top].a_new + dom[top].iy_end * nx      (on device dom[top].dev)
    //   src = dom[d].a_new   + dom[d].iy_start * nx      (on device dom[d].dev)
    // TODO: CUDA_CHECK(cudaMemcpyPeerAsync(...));

    // STEP 3: copy (2): last owned row of d -> top halo of bottom.
    //   dst = dom[bottom].a_new                          (local row 0)
    //   src = dom[d].a_new + (dom[d].iy_end - 1) * nx
    // TODO: CUDA_CHECK(cudaMemcpyPeerAsync(...));
    (void)dom;
    (void)top;
    (void)bottom;
    (void)row_bytes;
}

// ---------------------------------------------------------------------------
// Part C: one Jacobi iteration on all domains (slide "SINGLE THREADED MULTI
// GPU PROGRAMMING"). Returns the L2 norm sqrt(sum over all domains of the
// squared changes).
//
//   for every domain d:  set device, reset l2, kernel, copy l2 back, halo exchange
//                        (all on dom[d].stream, nothing waits yet)
//   for every domain d:  set device, WAIT for its stream, add its l2
//   for every domain d:  swap a and a_new
//
// Why wait for ALL domains before the swap: the next kernel of domain d reads
// halo rows that were written by the copies of its NEIGHBOURS, which run in
// the neighbours' streams. Streams are not ordered with each other.
// ---------------------------------------------------------------------------
float jacobi_iteration(Domain* dom, int num_domains, int nx) {
    for (int d = 0; d < num_domains; ++d) {
        Domain& D = dom[d];

        // STEP 1: make this domain's device current (lecture rule: a kernel can
        //         only be launched into a stream of the CURRENT device).
        // TODO: CUDA_CHECK(cudaSetDevice(...));

        CUDA_CHECK(cudaMemsetAsync(D.l2_norm_d, 0, sizeof(float), D.stream));  // given

        dim3 dim_block(32, 8);
        dim3 dim_grid((nx - 2 + dim_block.x - 1) / dim_block.x,
                      (D.iy_end - D.iy_start + dim_block.y - 1) / dim_block.y);

        // STEP 2: launch jacobi_kernel with dim_grid, dim_block, 0 bytes of
        //         shared memory and D.stream. Arguments:
        //         (D.a_new, D.a, D.l2_norm_d, D.iy_start, D.iy_end, nx)
        // TODO
        (void)dim_grid;
        (void)dim_block;

        CUDA_CHECK(cudaMemcpyAsync(D.l2_norm_h, D.l2_norm_d, sizeof(float),
                                   cudaMemcpyDeviceToHost, D.stream));  // given

        // STEP 3: send this domain's boundary rows to its neighbours (Part B).
        // TODO
    }

    // STEP 4: wait for every domain and add up the l2 norms.
    float l2_norm = 0.0f;
    for (int d = 0; d < num_domains; ++d) {
        // TODO: cudaSetDevice(dom[d].dev); cudaStreamSynchronize(dom[d].stream);
        //       l2_norm += *dom[d].l2_norm_h;
    }

    // STEP 5: swap a and a_new of every domain (only the pointers).
    // TODO

    (void)l2_norm;
    return 0.0f;  // TODO: std::sqrt(l2_norm)
}

// ---------------------------------------------------------------------------
// Part D: enable peer-to-peer access (slide "GPUDIRECT P2P Enable P2P").
//
// D1 (pure host logic, tested exactly for 1, 2, 3, 4 and 8 GPUs):
//   Domain d copies into its top and bottom neighbours, so the device of d
//   must be able to access their devices. Write into peers[] the DISTINCT real
//   devices of top and bottom that are NOT d's own device, and return how
//   many there are (0, 1 or 2). Use dev_of(x, device_count).
//     - a device cannot (and need not) enable peer access to itself
//     - with 2 domains top == bottom: the slide's `if (top != bottom)`
//     - 8 domains on 2 GPUs: top and bottom of domain 0 are BOTH on device 1
//
// D2: enable_p2p loops over the domains like the slide and enables access to
//   every peer device. Two things can go wrong:
//     - cudaDeviceCanAccessPeer says no (e.g. GPUs on different PCIe roots): skip it
//     - the pair is already enabled (two domains on the same device ask for the
//       same peer): cudaDeviceEnablePeerAccess returns
//       cudaErrorPeerAccessAlreadyEnabled. That is fine, but the error is also
//       remembered as the "last error", so clear it with cudaGetLastError();
//       otherwise the next CUDA_CHECK(cudaGetLastError()) after a kernel fails.
//   On this 1-GPU machine every peer list is empty, so D2 never calls the
//   P2P functions here. Write it anyway: it is exam material.
// ---------------------------------------------------------------------------
int peer_devices(int d, int num_domains, int device_count, int peers[2]) {
    // STEP 1: my device and the devices of my two ring neighbours.
    // TODO: me, top, bottom, dev_top, dev_bottom

    // STEP 2: add dev_top if it is not me; add dev_bottom if it is neither me
    //         nor dev_top. Return the count.
    // TODO
    (void)d;
    (void)num_domains;
    (void)device_count;
    (void)peers;
    return 0;
}

void enable_p2p(int num_domains) {
    const int device_count = real_device_count();
    for (int d = 0; d < num_domains; ++d) {
        const int dev = dev_of(d, device_count);
        CUDA_CHECK(cudaSetDevice(dev));  // EnablePeerAccess acts on the CURRENT device
        int peers[2];
        int n = peer_devices(d, num_domains, device_count, peers);
        for (int k = 0; k < n; ++k) {
            // STEP 3: int canAccessPeer = 0;
            //         CUDA_CHECK(cudaDeviceCanAccessPeer(&canAccessPeer, dev, peers[k]));
            //         if canAccessPeer: err = cudaDeviceEnablePeerAccess(peers[k], 0);
            //         if err == cudaErrorPeerAccessAlreadyEnabled: cudaGetLastError();
            //         else CUDA_CHECK(err);
            // TODO
        }
    }
}
