#include "cpu_ref.h"
#include <algorithm>

static inline double edge_dist(double ax0,double ay0,double ax1,double ay1,
                               double bx0,double by0,double bx1,double by1,double R){
    double dx = std::max(0.0, std::max(ax0 - bx1, bx0 - ax1));
    double dy = std::max(0.0, std::max(ay0 - by1, by0 - ay1));
    return std::min(R, std::sqrt(dx*dx + dy*dy));
}

std::vector<double> cpu_reference(const Shapes& S, double cutoff) {
    const int n = S.n;
    std::vector<double> d(n, cutoff);
    const double* x0 = S.x0.data(); const double* y0 = S.y0.data();
    const double* x1 = S.x1.data(); const double* y1 = S.y1.data();

    #ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 256)
    #endif
    for (int i = 0; i < n; ++i) {
        double ax0 = x0[i], ay0 = y0[i], ax1 = x1[i], ay1 = y1[i];
        double best = cutoff;
        for (int j = 0; j < n; ++j) {
            if (j == i) continue;
            double e = edge_dist(ax0,ay0,ax1,ay1, x0[j],y0[j],x1[j],y1[j], cutoff);
            if (e < best) best = e;
        }
        d[i] = best;
    }
    return d;
}
