// kernels.cu - all GPU code for the DRC minimum-spacing checker.
//
// Hot path (the distance kernels) is hand-written CUDA. Thrust is used ONLY to
// sort shapes into grid cells during setup (a counting sort), never on the hot path.
//
// Output definition (identical for every kernel and for the CPU reference):
//   d_i = min( cutoff, min over j!=i of edge-to-edge-distance(i, j) )
// Capping at `cutoff` is what lets the binned kernel be provably exact: with grid
// cell size = cutoff + maxExtent, every shape within edge distance < cutoff of i
// lies in i's own cell or an immediate (3x3) neighbour cell, so the neighbourhood
// search can never miss a shape that could lower d_i below the cap.

#include "kernels.cuh"
#include "cuda_util.cuh"

#include <thrust/device_ptr.h>
#include <thrust/sort.h>
#include <thrust/sequence.h>

#include <vector>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <chrono>
#ifdef _OPENMP
#include <omp.h>
#endif

// ----------------------------------------------------------------------------
// Types and device helpers
// ----------------------------------------------------------------------------
struct Rect { float x0, y0, x1, y1; };   // 16 bytes, float4-aligned (AoS)

__device__ __forceinline__
float edge_dist(const Rect& a, const Rect& b, float R) {
    float dx = fmaxf(0.f, fmaxf(a.x0 - b.x1, b.x0 - a.x1));
    float dy = fmaxf(0.f, fmaxf(a.y0 - b.y1, b.y0 - a.y1));
    return fminf(R, sqrtf(dx*dx + dy*dy));
}

__device__ __forceinline__
int cell_of(float x0, float y0, float domMinX, float domMinY,
            float cell, int gridW, int gridH, int& cx, int& cy) {
    cx = (int)((x0 - domMinX) / cell); cx = max(0, min(gridW - 1, cx));
    cy = (int)((y0 - domMinY) / cell); cy = max(0, min(gridH - 1, cy));
    return cy * gridW + cx;
}

// ----------------------------------------------------------------------------
// v0: naive all-pairs, one thread per shape, AoS straight from global memory
// ----------------------------------------------------------------------------
__global__ void k_v0(const Rect* __restrict__ r, int n, float R, float* __restrict__ d) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    Rect a = r[i];
    float best = R;
    for (int j = 0; j < n; ++j) {
        if (j == i) continue;
        best = fminf(best, edge_dist(a, r[j], R));
    }
    d[i] = best;
}

// ----------------------------------------------------------------------------
// Opt 1 - shared-memory tiling: block cooperatively stages tiles of shapes into
// shared memory and reuses them across all threads (Ch. 5). Still O(N^2) work.
// Dynamic shared memory size = blockDim.x * sizeof(Rect).
// ----------------------------------------------------------------------------
__global__ void k_tiled(const Rect* __restrict__ r, int n, float R, float* __restrict__ d) {
    extern __shared__ Rect tile[];
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    Rect a;
    if (i < n) a = r[i];
    float best = R;
    for (int base = 0; base < n; base += blockDim.x) {
        int j = base + threadIdx.x;
        if (j < n) tile[threadIdx.x] = r[j];
        __syncthreads();
        int lim = min((int)blockDim.x, n - base);
        if (i < n) {
            for (int t = 0; t < lim; ++t) {
                if (base + t == i) continue;
                best = fminf(best, edge_dist(a, tile[t], R));
            }
        }
        __syncthreads();
    }
    if (i < n) d[i] = best;
}

// ----------------------------------------------------------------------------
// Grid build (setup, not the hot path)
// ----------------------------------------------------------------------------
__global__ void k_keys(const Rect* __restrict__ r, int n,
                       float domMinX, float domMinY, float cell, int gridW, int gridH,
                       int* __restrict__ keys) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int cx, cy;
    keys[i] = cell_of(r[i].x0, r[i].y0, domMinX, domMinY, cell, gridW, gridH, cx, cy);
}

// After sort-by-key, mark where each cell's run of shapes starts/ends.
__global__ void k_bounds(const int* __restrict__ keys, int n,
                         int* __restrict__ cellStart, int* __restrict__ cellEnd) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n) return;
    int c = keys[p];
    if (p == 0 || keys[p-1] != c) cellStart[c] = p;
    if (p == n-1 || keys[p+1] != c) cellEnd[c] = p + 1;
}

// Gather shape coordinates into sorted order (SoA) for the coalesced kernel.
__global__ void k_gather(const int* __restrict__ idx,
                         const float* __restrict__ x0, const float* __restrict__ y0,
                         const float* __restrict__ x1, const float* __restrict__ y1,
                         float* __restrict__ sx0, float* __restrict__ sy0,
                         float* __restrict__ sx1, float* __restrict__ sy1, int n) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n) return;
    int o = idx[p];
    sx0[p] = x0[o]; sy0[p] = y0[o]; sx1[p] = x1[o]; sy1[p] = y1[o];
}

// ----------------------------------------------------------------------------
// Opt 2 - spatial grid binning (AoS). Each shape tests only its 3x3 cell
// neighbourhood; candidates are reached through the sorted index (a gather).
// ----------------------------------------------------------------------------
__global__ void k_binned(const Rect* __restrict__ r, int n, float R,
                         float domMinX, float domMinY, float cell, int gridW, int gridH,
                         const int* __restrict__ sortedIdx,
                         const int* __restrict__ cellStart, const int* __restrict__ cellEnd,
                         float* __restrict__ d,
                         unsigned long long* __restrict__ pairCounter) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    Rect a = r[i];
    int cx, cy;
    cell_of(a.x0, a.y0, domMinX, domMinY, cell, gridW, gridH, cx, cy);
    float best = R;
    unsigned long long cnt = 0;
#ifdef INJECT_BUG
    int xlo = cx;        // BUG (demo): drop the left neighbour column -> misses shapes
#else
    int xlo = cx - 1;
#endif
    for (int ny = cy - 1; ny <= cy + 1; ++ny) {
        if (ny < 0 || ny >= gridH) continue;
        for (int nx = xlo; nx <= cx + 1; ++nx) {
            if (nx < 0 || nx >= gridW) continue;
            int c = ny * gridW + nx;
            int s = cellStart[c], e = cellEnd[c];
            for (int p = s; p < e; ++p) {
                int j = sortedIdx[p];
                if (j == i) continue;
                ++cnt;
                best = fminf(best, edge_dist(a, r[j], R));
            }
        }
    }
    d[i] = best;
    if (pairCounter) atomicAdd(pairCounter, cnt);
}

// ----------------------------------------------------------------------------
// Opt 3 - SoA, bin-sorted traversal, thread coarsening. Shapes are processed in
// sorted order so a warp works on neighbouring cells (shared candidate lists ->
// broadcast reuse), coordinates are read from sorted SoA arrays (coalesced), and
// each thread optionally handles `coarsen` shapes to raise ILP/occupancy.
// ----------------------------------------------------------------------------
__global__ void k_binned_soa(const float* __restrict__ sx0, const float* __restrict__ sy0,
                             const float* __restrict__ sx1, const float* __restrict__ sy1,
                             const int* __restrict__ sortedOrig, int n, float R,
                             float domMinX, float domMinY, float cell, int gridW, int gridH,
                             const int* __restrict__ cellStart, const int* __restrict__ cellEnd,
                             int coarsen, float* __restrict__ d,
                             unsigned long long* __restrict__ pairCounter) {
    unsigned long long cnt = 0;
    for (int k = 0; k < coarsen; ++k) {
        int p = (blockIdx.x * blockDim.x) * coarsen + threadIdx.x + k * blockDim.x;
        if (p >= n) break;
        float ax0 = sx0[p], ay0 = sy0[p], ax1 = sx1[p], ay1 = sy1[p];
        int cx, cy;
        cell_of(ax0, ay0, domMinX, domMinY, cell, gridW, gridH, cx, cy);
        float best = R;
#ifdef INJECT_BUG
        int xlo = cx;
#else
        int xlo = cx - 1;
#endif
        for (int ny = cy - 1; ny <= cy + 1; ++ny) {
            if (ny < 0 || ny >= gridH) continue;
            for (int nx = xlo; nx <= cx + 1; ++nx) {
                if (nx < 0 || nx >= gridW) continue;
                int c = ny * gridW + nx;
                int s = cellStart[c], e = cellEnd[c];
                for (int q = s; q < e; ++q) {
                    if (q == p) continue;
                    float dx = fmaxf(0.f, fmaxf(ax0 - sx1[q], sx0[q] - ax1));
                    float dy = fmaxf(0.f, fmaxf(ay0 - sy1[q], sy0[q] - ay1));
                    ++cnt;
                    best = fminf(best, fminf(R, sqrtf(dx*dx + dy*dy)));
                }
            }
        }
        d[sortedOrig[p]] = best;
    }
    if (pairCounter) atomicAdd(pairCounter, cnt);
}

// ----------------------------------------------------------------------------
// Timing helpers
// ----------------------------------------------------------------------------
static double median_of(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v.empty() ? 0.0 : v[v.size() / 2];
}
static double stddev_of(const std::vector<double>& v) {
    if (v.size() < 2) return 0.0;
    double m = 0; for (double x : v) m += x; m /= v.size();
    double s = 0; for (double x : v) s += (x - m) * (x - m);
    return std::sqrt(s / (v.size() - 1));
}

// ----------------------------------------------------------------------------
// Public helpers
// ----------------------------------------------------------------------------
void print_device_info() {
    int dev = 0; CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp p; CUDA_CHECK(cudaGetDeviceProperties(&p, dev));
    int rt = 0, drv = 0; cudaRuntimeGetVersion(&rt); cudaDriverGetVersion(&drv);
    std::printf("# GPU: %s | SMs: %d | global: %.1f GB | cc %d.%d\n",
                p.name, p.multiProcessorCount,
                p.totalGlobalMem / 1e9, p.major, p.minor);
    std::printf("# CUDA runtime %d.%d, driver %d.%d | maxThreads/SM %d | sharedMem/block %zu KB\n",
                rt/1000, (rt%100)/10, drv/1000, (drv%100)/10,
                p.maxThreadsPerMultiProcessor, p.sharedMemPerBlock/1024);
}

double measure_copy_ceiling_GBs(size_t bytes) {
    void* hbuf = nullptr; void* dbuf = nullptr;
    CUDA_CHECK(cudaMallocHost(&hbuf, bytes));
    CUDA_CHECK(cudaMalloc(&dbuf, bytes));
    cudaEvent_t s, e; CUDA_CHECK(cudaEventCreate(&s)); CUDA_CHECK(cudaEventCreate(&e));
    CUDA_CHECK(cudaMemcpy(dbuf, hbuf, bytes, cudaMemcpyHostToDevice)); // warm
    CUDA_CHECK(cudaEventRecord(s));
    for (int i = 0; i < 10; ++i)
        CUDA_CHECK(cudaMemcpy(dbuf, hbuf, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaEventRecord(e)); CUDA_CHECK(cudaEventSynchronize(e));
    float ms = 0; CUDA_CHECK(cudaEventElapsedTime(&ms, s, e));
    double GBs = (10.0 * bytes / 1e9) / (ms / 1e3);
    cudaFree(dbuf); cudaFreeHost(hbuf);
    cudaEventDestroy(s); cudaEventDestroy(e);
    return GBs;
}

static double theoretical_occupancy(const std::string& which, int block) {
    int dev = 0; cudaGetDevice(&dev);
    cudaDeviceProp prop; cudaGetDeviceProperties(&prop, dev);
    int mb = 0;
    if      (which == "v0")     cudaOccupancyMaxActiveBlocksPerMultiprocessor(&mb, k_v0, block, 0);
    else if (which == "tiled")  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&mb, k_tiled, block, (size_t)block*sizeof(Rect));
    else if (which == "binned") cudaOccupancyMaxActiveBlocksPerMultiprocessor(&mb, k_binned, block, 0);
    else if (which == "soa")    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&mb, k_binned_soa, block, 0);
    return prop.maxThreadsPerMultiProcessor
         ? (double)(mb * block) / (double)prop.maxThreadsPerMultiProcessor : 0.0;
}

// ----------------------------------------------------------------------------
// run_gpu - allocate, (build grid), time the chosen kernel, copy result back.
// ----------------------------------------------------------------------------
GpuRun run_gpu(const Shapes& S, const Params& P, const std::string& which) {
    GpuRun out;
    const int n = S.n;
    const float R = (float)P.cutoff;
    const int block = P.block;
    const int blocks = (n + block - 1) / block;

    // Grid geometry: cell = cutoff + maxExtent guarantees 3x3 neighbourhood is exact.
    const double cell = P.cutoff + S.maxExt;
    const int gridW = std::max(1, (int)std::ceil((S.domMaxX - S.domMinX) / cell) + 1);
    const int gridH = std::max(1, (int)std::ceil((S.domMaxY - S.domMinY) / cell) + 1);
    const long long ncells = (long long)gridW * gridH;
    out.gridW = gridW; out.gridH = gridH; out.cell = cell;

    // Host float AoS + SoA (cast from the double scene).
    std::vector<Rect> hR(n);
    std::vector<float> hx0(n), hy0(n), hx1(n), hy1(n);
    for (int i = 0; i < n; ++i) {
        hR[i] = { (float)S.x0[i], (float)S.y0[i], (float)S.x1[i], (float)S.y1[i] };
        hx0[i]=(float)S.x0[i]; hy0[i]=(float)S.y0[i]; hx1[i]=(float)S.x1[i]; hy1[i]=(float)S.y1[i];
    }

    // Device buffers.
    Rect* dR = nullptr; float* dOut = nullptr;
    CUDA_CHECK(cudaMalloc(&dR, (size_t)n * sizeof(Rect)));
    CUDA_CHECK(cudaMalloc(&dOut, (size_t)n * sizeof(float)));
    unsigned long long* dPairs = nullptr;
    if (P.count_pairs) { CUDA_CHECK(cudaMalloc(&dPairs, sizeof(unsigned long long))); }

    cudaEvent_t t0, t1; CUDA_CHECK(cudaEventCreate(&t0)); CUDA_CHECK(cudaEventCreate(&t1));
    auto eticks = [&](cudaEvent_t a, cudaEvent_t b){ float ms=0; cudaEventElapsedTime(&ms,a,b); return (double)ms; };

    // H2D.
    CUDA_CHECK(cudaEventRecord(t0));
    CUDA_CHECK(cudaMemcpy(dR, hR.data(), (size_t)n*sizeof(Rect), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaEventRecord(t1)); CUDA_CHECK(cudaEventSynchronize(t1));
    out.h2d_ms = eticks(t0, t1);

    const bool needGrid = (which == "binned" || which == "soa");

    // Grid-related device buffers.
    int *dKeys=nullptr, *dIdx=nullptr, *dCellStart=nullptr, *dCellEnd=nullptr;
    float *dsx0=nullptr,*dsy0=nullptr,*dsx1=nullptr,*dsy1=nullptr;
    float *dx0=nullptr,*dy0=nullptr,*dx1=nullptr,*dy1=nullptr;

    if (needGrid) {
        CUDA_CHECK(cudaMalloc(&dKeys, (size_t)n*sizeof(int)));
        CUDA_CHECK(cudaMalloc(&dIdx,  (size_t)n*sizeof(int)));
        CUDA_CHECK(cudaMalloc(&dCellStart, (size_t)ncells*sizeof(int)));
        CUDA_CHECK(cudaMalloc(&dCellEnd,   (size_t)ncells*sizeof(int)));

        CUDA_CHECK(cudaEventRecord(t0));
        k_keys<<<blocks, block>>>(dR, n, (float)S.domMinX, (float)S.domMinY,
                                  (float)cell, gridW, gridH, dKeys);
        thrust::device_ptr<int> kp(dKeys), ip(dIdx);
        thrust::sequence(ip, ip + n);
        thrust::sort_by_key(kp, kp + n, ip);
        CUDA_CHECK(cudaMemset(dCellStart, 0, (size_t)ncells*sizeof(int)));
        CUDA_CHECK(cudaMemset(dCellEnd,   0, (size_t)ncells*sizeof(int)));
        k_bounds<<<blocks, block>>>(dKeys, n, dCellStart, dCellEnd);

        if (which == "soa") {
            CUDA_CHECK(cudaMalloc(&dx0,(size_t)n*4)); CUDA_CHECK(cudaMalloc(&dy0,(size_t)n*4));
            CUDA_CHECK(cudaMalloc(&dx1,(size_t)n*4)); CUDA_CHECK(cudaMalloc(&dy1,(size_t)n*4));
            CUDA_CHECK(cudaMalloc(&dsx0,(size_t)n*4)); CUDA_CHECK(cudaMalloc(&dsy0,(size_t)n*4));
            CUDA_CHECK(cudaMalloc(&dsx1,(size_t)n*4)); CUDA_CHECK(cudaMalloc(&dsy1,(size_t)n*4));
            CUDA_CHECK(cudaMemcpy(dx0,hx0.data(),(size_t)n*4,cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dy0,hy0.data(),(size_t)n*4,cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dx1,hx1.data(),(size_t)n*4,cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dy1,hy1.data(),(size_t)n*4,cudaMemcpyHostToDevice));
            k_gather<<<blocks, block>>>(dIdx, dx0,dy0,dx1,dy1, dsx0,dsy0,dsx1,dsy1, n);
        }
        CUDA_CHECK(cudaEventRecord(t1)); CUDA_CHECK(cudaEventSynchronize(t1));
        out.build_ms = eticks(t0, t1);
    }

    // Launch configuration for the chosen kernel, plus occupancy.
    size_t smem = 0;
    int launchBlocks = blocks;
    auto launch = [&](unsigned long long* pc){
        if (which == "v0") {
            k_v0<<<launchBlocks, block>>>(dR, n, R, dOut);
        } else if (which == "tiled") {
            smem = (size_t)block * sizeof(Rect);
            k_tiled<<<launchBlocks, block, smem>>>(dR, n, R, dOut);
        } else if (which == "binned") {
            k_binned<<<launchBlocks, block>>>(dR, n, R, (float)S.domMinX,(float)S.domMinY,
                (float)cell, gridW, gridH, dIdx, dCellStart, dCellEnd, dOut, pc);
        } else if (which == "soa") {
            launchBlocks = (n + block*P.coarsen - 1) / (block*P.coarsen);
            k_binned_soa<<<launchBlocks, block>>>(dsx0,dsy0,dsx1,dsy1, dIdx, n, R,
                (float)S.domMinX,(float)S.domMinY,(float)cell, gridW, gridH,
                dCellStart, dCellEnd, P.coarsen, dOut, pc);
        }
    };

    // Warmup.
    launch(nullptr);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    // Occupancy for the launched kernel.
    out.occupancy = theoretical_occupancy(which, block);

    // Optional exact pair count (single untimed pass).
    if (P.count_pairs && (which=="binned" || which=="soa")) {
        CUDA_CHECK(cudaMemset(dPairs, 0, sizeof(unsigned long long)));
        launch(dPairs);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(&out.pairs, dPairs, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
    } else if (P.count_pairs) {
        out.pairs = (unsigned long long)n * (unsigned long long)(n-1); // v0/tiled all-pairs
    }

    // Timed repetitions.
    std::vector<double> times; times.reserve(P.reps);
    for (int rep = 0; rep < P.reps; ++rep) {
        CUDA_CHECK(cudaEventRecord(t0));
        launch(nullptr);
        CUDA_CHECK(cudaEventRecord(t1));
        CUDA_CHECK(cudaEventSynchronize(t1));
        times.push_back(eticks(t0, t1));
    }
    out.kernel_ms_med = median_of(times);
    out.kernel_ms_spread = stddev_of(times);
    out.kernel_ms_min = *std::min_element(times.begin(), times.end());

    // D2H.
    out.d.resize(n);
    CUDA_CHECK(cudaEventRecord(t0));
    CUDA_CHECK(cudaMemcpy(out.d.data(), dOut, (size_t)n*sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaEventRecord(t1)); CUDA_CHECK(cudaEventSynchronize(t1));
    out.d2h_ms = eticks(t0, t1);

    out.e2e_ms = out.h2d_ms + out.build_ms + out.kernel_ms_med + out.d2h_ms;

    // Cleanup.
    cudaFree(dR); cudaFree(dOut);
    if (dPairs) cudaFree(dPairs);
    if (dKeys) cudaFree(dKeys); if (dIdx) cudaFree(dIdx);
    if (dCellStart) cudaFree(dCellStart); if (dCellEnd) cudaFree(dCellEnd);
    if (dsx0){cudaFree(dsx0);cudaFree(dsy0);cudaFree(dsx1);cudaFree(dsy1);}
    if (dx0){cudaFree(dx0);cudaFree(dy0);cudaFree(dx1);cudaFree(dy1);}
    cudaEventDestroy(t0); cudaEventDestroy(t1);
    return out;
}

// ============================================================================
// Optional multi-GPU (stretch): domain decomposition with halo cells.
// ============================================================================
int gpu_count() { int n = 0; cudaGetDeviceCount(&n); return n; }

// Cell keys straight from SoA coordinates (local grid build).
__global__ void k_keys_soa(const float* __restrict__ x0, const float* __restrict__ y0,
                           int n, float domMinX, float domMinY, float cell,
                           int gridW, int gridH, int* __restrict__ keys) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int cx, cy;
    keys[i] = cell_of(x0[i], y0[i], domMinX, domMinY, cell, gridW, gridH, cx, cy);
}

// Per-GPU work: build a local grid over [owned band +/- one halo cell] and run the
// soa kernel, returning d for the OWNED shapes (local indices 0..nOwned-1).
// All timing is on this device; must be called after cudaSetDevice(dev).
static void soa_on_device(int dev,
        const std::vector<float>& x0, const std::vector<float>& y0,
        const std::vector<float>& x1, const std::vector<float>& y1,
        int nLocal, int nOwned, float R,
        float domMinX, float domMinY, float cell, int gridW, int gridH, int block,
        std::vector<float>& dOwned,
        double& h2d_ms, double& build_ms, double& kern_ms, double& d2h_ms) {
    cudaSetDevice(dev);
    dOwned.assign(nOwned, R);
    if (nLocal <= 0) { h2d_ms=build_ms=kern_ms=d2h_ms=0; return; }
    const long long ncells = (long long)gridW * gridH;
    const int blocks = (nLocal + block - 1) / block;

    float *dx0,*dy0,*dx1,*dy1,*dsx0,*dsy0,*dsx1,*dsy1,*dOut;
    int *dKeys,*dIdx,*dCellStart,*dCellEnd;
    CUDA_CHECK(cudaMalloc(&dx0,(size_t)nLocal*4)); CUDA_CHECK(cudaMalloc(&dy0,(size_t)nLocal*4));
    CUDA_CHECK(cudaMalloc(&dx1,(size_t)nLocal*4)); CUDA_CHECK(cudaMalloc(&dy1,(size_t)nLocal*4));
    CUDA_CHECK(cudaMalloc(&dsx0,(size_t)nLocal*4)); CUDA_CHECK(cudaMalloc(&dsy0,(size_t)nLocal*4));
    CUDA_CHECK(cudaMalloc(&dsx1,(size_t)nLocal*4)); CUDA_CHECK(cudaMalloc(&dsy1,(size_t)nLocal*4));
    CUDA_CHECK(cudaMalloc(&dOut,(size_t)nLocal*4));
    CUDA_CHECK(cudaMalloc(&dKeys,(size_t)nLocal*sizeof(int)));
    CUDA_CHECK(cudaMalloc(&dIdx,(size_t)nLocal*sizeof(int)));
    CUDA_CHECK(cudaMalloc(&dCellStart,(size_t)ncells*sizeof(int)));
    CUDA_CHECK(cudaMalloc(&dCellEnd,(size_t)ncells*sizeof(int)));

    cudaEvent_t a,b; cudaEventCreate(&a); cudaEventCreate(&b);
    auto el=[&](cudaEvent_t p,cudaEvent_t q){ float ms=0; cudaEventElapsedTime(&ms,p,q); return (double)ms; };

    // H2D (distribute to this GPU).
    cudaEventRecord(a);
    CUDA_CHECK(cudaMemcpy(dx0,x0.data(),(size_t)nLocal*4,cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dy0,y0.data(),(size_t)nLocal*4,cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dx1,x1.data(),(size_t)nLocal*4,cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dy1,y1.data(),(size_t)nLocal*4,cudaMemcpyHostToDevice));
    cudaEventRecord(b); cudaEventSynchronize(b); h2d_ms = el(a,b);

    // Build local grid.
    cudaEventRecord(a);
    k_keys_soa<<<blocks,block>>>(dx0,dy0,nLocal,domMinX,domMinY,cell,gridW,gridH,dKeys);
    thrust::device_ptr<int> kp(dKeys), ip(dIdx);
    thrust::sequence(ip, ip+nLocal);
    thrust::sort_by_key(kp, kp+nLocal, ip);
    CUDA_CHECK(cudaMemset(dCellStart,0,(size_t)ncells*sizeof(int)));
    CUDA_CHECK(cudaMemset(dCellEnd,0,(size_t)ncells*sizeof(int)));
    k_bounds<<<blocks,block>>>(dKeys,nLocal,dCellStart,dCellEnd);
    k_gather<<<blocks,block>>>(dIdx,dx0,dy0,dx1,dy1,dsx0,dsy0,dsx1,dsy1,nLocal);
    cudaEventRecord(b); cudaEventSynchronize(b); build_ms = el(a,b);

    // Distance kernel (soa), coarsen = 1. Computes d for every local shape; owned are
    // the first nOwned local indices (sortedOrig scatters to local index).
    cudaEventRecord(a);
    k_binned_soa<<<blocks,block>>>(dsx0,dsy0,dsx1,dsy1,dIdx,nLocal,R,
        domMinX,domMinY,cell,gridW,gridH,dCellStart,dCellEnd,1,dOut,nullptr);
    cudaEventRecord(b); cudaEventSynchronize(b); kern_ms = el(a,b);

    // D2H (gather owned results; owned occupy local indices 0..nOwned-1).
    cudaEventRecord(a);
    CUDA_CHECK(cudaMemcpy(dOwned.data(), dOut, (size_t)nOwned*4, cudaMemcpyDeviceToHost));
    cudaEventRecord(b); cudaEventSynchronize(b); d2h_ms = el(a,b);

    cudaFree(dx0);cudaFree(dy0);cudaFree(dx1);cudaFree(dy1);
    cudaFree(dsx0);cudaFree(dsy0);cudaFree(dsx1);cudaFree(dsy1);cudaFree(dOut);
    cudaFree(dKeys);cudaFree(dIdx);cudaFree(dCellStart);cudaFree(dCellEnd);
    cudaEventDestroy(a); cudaEventDestroy(b);
}

MultiRun run_multi_gpu(const Shapes& S, const Params& P, int nGPU) {
    MultiRun out; out.nGPU = nGPU;
    out.d.assign(S.n, (float)P.cutoff);
    const int n = S.n;
    const float R = (float)P.cutoff;
    const double cell = P.cutoff + S.maxExt;
    const double H = cell; // one-cell halo
    const double W = (S.domMaxX - S.domMinX) / nGPU;

    // --- Host partition into bands + halos (owned pushed first, then halo) ---
    auto tp0 = std::chrono::high_resolution_clock::now();
    std::vector<std::vector<float>> lx0(nGPU),ly0(nGPU),lx1(nGPU),ly1(nGPU);
    std::vector<std::vector<int>>   ownedIdx(nGPU);
    std::vector<int> nOwned(nGPU,0);
    { int cap = n/nGPU + 64;
      for (int b=0;b<nGPU;++b){ lx0[b].reserve(cap); ly0[b].reserve(cap);
          lx1[b].reserve(cap); ly1[b].reserve(cap); ownedIdx[b].reserve(cap); } }
    auto bandOf = [&](double x){ int b=(int)((x-S.domMinX)/W); return std::max(0,std::min(nGPU-1,b)); };
    // Pass A: owned.
    for (int i=0;i<n;++i){ int b=bandOf(S.x0[i]);
        lx0[b].push_back((float)S.x0[i]); ly0[b].push_back((float)S.y0[i]);
        lx1[b].push_back((float)S.x1[i]); ly1[b].push_back((float)S.y1[i]);
        ownedIdx[b].push_back(i); }
    for (int b=0;b<nGPU;++b) nOwned[b]=(int)ownedIdx[b].size();
    // Pass B: halos (neighbour bands within one cell of the shared boundary).
    for (int i=0;i<n;++i){ int b=bandOf(S.x0[i]);
        double lo=S.domMinX+b*W, hi=S.domMinX+(b+1)*W;
        auto add=[&](int g){ lx0[g].push_back((float)S.x0[i]); ly0[g].push_back((float)S.y0[i]);
                             lx1[g].push_back((float)S.x1[i]); ly1[g].push_back((float)S.y1[i]); };
        if (b>0        && S.x0[i] <  lo + H) add(b-1);
        if (b<nGPU-1   && S.x0[i] >= hi - H) add(b+1);
    }
    auto tp1 = std::chrono::high_resolution_clock::now();
    out.partition_ms = std::chrono::duration<double,std::milli>(tp1-tp0).count();

    out.owned_counts.resize(nGPU); out.local_counts.resize(nGPU);
    std::vector<std::vector<float>> dOwned(nGPU);
    std::vector<double> h2d(nGPU,0),bld(nGPU,0),krn(nGPU,0),d2h(nGPU,0);

    // --- Concurrent compute across GPUs (one host thread per GPU) ---
    auto region = [&](){
        #ifdef _OPENMP
        #pragma omp parallel for num_threads(nGPU) schedule(static,1)
        #endif
        for (int b=0;b<nGPU;++b){
            int nLocal=(int)lx0[b].size();
            double domMinX=S.domMinX+b*W-H, domMaxX=S.domMinX+(b+1)*W+H;
            int gridW=std::max(1,(int)std::ceil((domMaxX-domMinX)/cell)+1);
            int gridH=std::max(1,(int)std::ceil((S.domMaxY-S.domMinY)/cell)+1);
            soa_on_device(b, lx0[b],ly0[b],lx1[b],ly1[b], nLocal, nOwned[b], R,
                          (float)domMinX,(float)S.domMinY,(float)cell,gridW,gridH,P.block,
                          dOwned[b], h2d[b],bld[b],krn[b],d2h[b]);
            out.owned_counts[b]=nOwned[b]; out.local_counts[b]=nLocal;
        }
    };
    // Warm up every GPU's context and the allocator BEFORE timing, so strong-scaling
    // measures work, not one-time per-device initialization.
    for (int b=0;b<nGPU;++b){ cudaSetDevice(b); cudaFree(0); }
    region();  // warmup pass (results discarded)
    auto tc0 = std::chrono::high_resolution_clock::now();
    region();  // timed pass
    auto tc1 = std::chrono::high_resolution_clock::now();
    out.compute_wall_ms = std::chrono::duration<double,std::milli>(tc1-tc0).count();

    // --- Merge owned results back to global order ---
    for (int b=0;b<nGPU;++b)
        for (int k=0;k<nOwned[b];++k) out.d[ownedIdx[b][k]] = dOwned[b][k];

    for (int b=0;b<nGPU;++b){
        out.max_h2d_ms=std::max(out.max_h2d_ms,h2d[b]);
        out.max_build_ms=std::max(out.max_build_ms,bld[b]);
        out.max_kernel_ms=std::max(out.max_kernel_ms,krn[b]);
        out.max_d2h_ms=std::max(out.max_d2h_ms,d2h[b]);
    }
    cudaSetDevice(0);
    return out;
}
