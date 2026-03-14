/*
Copyright (c) 2026, PyData Development Team
All rights reserved.

Distributed under the terms of the BSD Simplified License.

The full license is in the LICENSE file, distributed with this software.
*/

// compile with -mavx512f

#include "pandas/moments_simd.hpp"

template Moments
pandas::moments::accumulate_moments_simd::operator()<xsimd::avx512f>(
    xsimd::avx512f, const double *, std::size_t, int, const uint8_t *, int);
