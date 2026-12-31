// cpu_ref.h - O(N^2) double-precision reference (the DECLARED baseline).
#pragma once
#include "common.h"

// For each shape i, d_i = min( cutoff, min over j!=i of edge-to-edge distance(i,j) ).
// Edge-to-edge distance of two axis-aligned rectangles; 0 if they overlap.
std::vector<double> cpu_reference(const Shapes& S, double cutoff);
