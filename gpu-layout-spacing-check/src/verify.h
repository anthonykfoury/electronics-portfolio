// verify.h - correctness check: relative L2 error + DRC violation-set agreement.
#pragma once
#include "common.h"

struct VerifyResult {
    double relL2    = 0;   // ||got - ref||_2 / ||ref||_2
    double maxAbs   = 0;   // max_i |got_i - ref_i|
    long long nviol_ref = 0;  // # shapes with d_i < spacing in the reference
    long long nviol_got = 0;  // # shapes with d_i < spacing in the GPU output
    long long set_mismatch = 0; // # shapes where the violation flag disagrees
    bool pass = false;
};

VerifyResult verify(const std::vector<double>& ref,
                    const std::vector<float>&  got,
                    double spacing, double tol);
