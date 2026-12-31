#include "gen.h"
#include <random>
#include <algorithm>

Shapes generate_shapes(long long n, unsigned long long seed, double spacing) {
    Shapes S;
    S.n = (int)n;
    S.x0.resize(n); S.y0.resize(n); S.x1.resize(n); S.y1.resize(n);

    // Rectangle sizes in [wmin, wmax]; max extent drives the grid cell size later.
    const double wmin = 0.2 * spacing;
    const double wmax = 1.0 * spacing;

    // For uniform-random points of density rho, mean nearest-neighbour distance is
    // ~0.5/sqrt(rho). Pick domain side L so that mean NN spacing ~ 2*s:
    //   0.5 * L / sqrt(n) ~ 2*s   =>   L ~ 4 * s * sqrt(n).
    const double L = 4.0 * spacing * std::sqrt((double)std::max<long long>(n, 1));

    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> uw(wmin, wmax);
    std::uniform_real_distribution<double> up(0.0, L);

    double minX = 1e300, maxX = -1e300, minY = 1e300, maxY = -1e300, maxExt = 0.0;
    for (long long i = 0; i < n; ++i) {
        double w = uw(rng), h = uw(rng);
        double x = up(rng), y = up(rng);
        S.x0[i] = x;      S.y0[i] = y;
        S.x1[i] = x + w;  S.y1[i] = y + h;
        minX = std::min(minX, S.x0[i]); maxX = std::max(maxX, S.x1[i]);
        minY = std::min(minY, S.y0[i]); maxY = std::max(maxY, S.y1[i]);
        maxExt = std::max(maxExt, std::max(w, h));
    }
    S.domMinX = minX; S.domMaxX = maxX;
    S.domMinY = minY; S.domMaxY = maxY;
    S.maxExt  = maxExt;
    return S;
}
