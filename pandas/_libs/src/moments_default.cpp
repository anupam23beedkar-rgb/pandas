/*
Copyright (c) 2026, PyData Development Team
All rights reserved.

Distributed under the terms of the BSD Simplified License.

The full license is in the LICENSE file, distributed with this software.
*/

#include "pandas/moments_simd.hpp"

// xsimd::default_arch will utilize, by default,
// the best extension being used to compile the file.
// If this translation unit is compiled with -mavx2,
// default_arch will be xsimd::avx2.
// This allows Meson to use the same file to generate different libraries.
template Moments
pandas::moments::accumulate_moments_simd::operator()<xsimd::default_arch>(
    xsimd::default_arch, const double *, std::size_t, int, const uint8_t *,
    int);
