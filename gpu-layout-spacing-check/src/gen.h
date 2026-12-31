// gen.h - seed-based random layout generator (host only).
#pragma once
#include "common.h"

// Generate `n` axis-aligned rectangles from `seed`. The domain side is chosen so
// the mean nearest-neighbour spacing is a small multiple of `spacing`, which makes
// a realistic mix of violations and non-violations and keeps the grid well-populated.
Shapes generate_shapes(long long n, unsigned long long seed, double spacing);
