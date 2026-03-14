/*
Copyright (c) 2026, PyData Development Team
All rights reserved.

Distributed under the terms of the BSD Simplified License.

The full license is in the LICENSE file, distributed with this software.
*/

// compile with -mvectorize-with-neon-double

#include "pandas/moments_simd.hpp"

template Moments
pandas::moments::accumulate_moments_simd::operator()<xsimd::neon64>(
    xsimd::neon64, const double *, std::size_t, int, const uint8_t *, int);
