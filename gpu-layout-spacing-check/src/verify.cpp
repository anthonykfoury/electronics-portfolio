#include "verify.h"
#include <cmath>

VerifyResult verify(const std::vector<double>& ref,
                    const std::vector<float>&  got,
                    double spacing, double tol) {
    VerifyResult v;
    const size_t n = ref.size();
    double num = 0.0, den = 0.0, maxAbs = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double r = ref[i];
        double g = (double)got[i];
        double e = g - r;
        num += e * e;
        den += r * r;
        if (std::fabs(e) > maxAbs) maxAbs = std::fabs(e);
        bool vr = r < spacing;
        bool vg = g < spacing;
        if (vr) ++v.nviol_ref;
        if (vg) ++v.nviol_got;
        if (vr != vg) ++v.set_mismatch;
    }
    v.maxAbs = maxAbs;
    v.relL2  = (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
    // Pass: relative L2 within tolerance AND the DRC decision is identical.
    v.pass = (v.relL2 <= tol) && (v.set_mismatch == 0);
    return v;
}
