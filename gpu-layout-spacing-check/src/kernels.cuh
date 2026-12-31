// kernels.cuh - host-visible interface to the GPU side (implemented in kernels.cu).
#pragma once
#include "common.h"
#include <string>

struct GpuRun {
    std::vector<float> d;        // per-shape nearest-neighbour distance (capped at cutoff)
    double kernel_ms_med = 0;    // median kernel time over `reps`
    double kernel_ms_spread = 0; // sample stddev of kernel time
    double kernel_ms_min = 0;
    double build_ms = 0;         // grid-build time (binned/soa only), single pass
    double h2d_ms = 0, d2h_ms = 0;
    double e2e_ms = 0;           // H2D + build + one kernel + D2H, single pass
    double occupancy = 0;        // theoretical occupancy of the launched kernel
    unsigned long long pairs = 0;// candidate comparisons (if Params.count_pairs)
    int gridW = 0, gridH = 0;    // grid dims actually used
    double cell = 0;             // grid cell size actually used
};

// Build the scene on the GPU and run `which` in {v0, tiled, binned, soa}.
GpuRun run_gpu(const Shapes& S, const Params& P, const std::string& which);

// Analysis helpers.
void   print_device_info();
double measure_copy_ceiling_GBs(size_t bytes);   // H2D bandwidth for `bytes`
int    gpu_count();

// ---- Optional multi-GPU (stretch) ----
// Domain decomposition: split the layout into `nGPU` vertical bands, give each GPU
// its owned shapes plus a one-cell halo from its neighbours, run the soa kernel per
// band concurrently (OpenMP, one host thread per GPU), and gather the owned results.
struct MultiRun {
    std::vector<float> d;         // full-size merged result
    int nGPU = 0;
    double partition_ms = 0;      // host bucketing into bands + halos
    double compute_wall_ms = 0;   // concurrent wall time: H2D + build + kernel + D2H (all GPUs)
    double max_h2d_ms = 0, max_build_ms = 0, max_kernel_ms = 0, max_d2h_ms = 0; // per-GPU maxima
    std::vector<int> owned_counts, local_counts;
};
MultiRun run_multi_gpu(const Shapes& S, const Params& P, int nGPU);
