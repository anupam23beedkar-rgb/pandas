/*
Copyright (c) 2026, PyData Development Team
All rights reserved.

Distributed under the terms of the BSD Simplified License.

The full license is in the LICENSE file, distributed with this software.
*/

#include "pandas/moments_simd.hpp"

template Moments
pandas::moments::accumulate_moments_simd::operator()<xsimd::default_arch>(
    xsimd::default_arch, const double *, std::size_t, int, const uint8_t *,
    int);
