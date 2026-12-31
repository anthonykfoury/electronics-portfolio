// common.h - shared host-side types and parameters (no CUDA here, safe for .cpp)
#pragma once
#include <vector>
#include <string>
#include <cmath>

// Host-side scene: axis-aligned rectangles stored structure-of-arrays, in DOUBLE.
// x0<x1, y0<y1.  The GPU side converts to float; the CPU reference stays double.
struct Shapes {
    int n = 0;
    std::vector<double> x0, y0, x1, y1;
    double maxExt = 0.0;                  // max(width,height) over all shapes
    double domMinX = 0, domMaxX = 0;      // bounding box of all shape corners
    double domMinY = 0, domMaxY = 0;
};

// All user-tunable knobs. Nothing about the problem is hard-coded in the kernels;
// size and seed are read at runtime (required by the rubric's grading re-run).
struct Params {
    long long n       = 1000000;  // number of rectangles
    unsigned long long seed = 1;  // RNG seed
    double spacing    = 1.0;      // min-spacing rule s (violation if d_i < s)
    double cutoff     = 4.0;      // capping radius R: output d_i = min(R, true nearest distance)
    int    block      = 256;      // threads per block
    int    coarsen    = 1;        // thread-coarsening factor for the SoA kernel
    int    reps       = 20;       // timed repetitions (>=10 per rubric)
    std::string kernel = "all";   // baseline|v0|tiled|binned|soa|all
    bool   verify     = true;     // compare against CPU double reference
    long long verify_max = 70000; // skip the O(N^2) CPU reference above this N
    bool   count_pairs = false;   // also count candidate comparisons (for analysis)
    std::string csv   = "";       // append one result row per kernel if set
    double tol        = 1e-4;     // relative-L2 tolerance (justified in the report)
};
