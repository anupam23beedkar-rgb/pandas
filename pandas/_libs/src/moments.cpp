/*
Copyright (c) 2026, PyData Development Team
All rights reserved.

Distributed under the terms of the BSD Simplified License.

The full license is in the LICENSE file, distributed with this software.
*/

#include "pandas/moments_simd.hpp"
#include <math.h>
#include <stdint.h>

extern "C" Moments accumulate_moments_scalar(const double *values, size_t n,
                                             int skipna, const uint8_t *mask,
                                             int max_moment) {
#if defined(__x86_64__)
  using arch_list = xsimd::arch_list<xsimd::avx2, xsimd::default_arch>;
#elif defined(__aarch64__)
  using arch_list = xsimd::arch_list<xsimd::neon64, xsimd::default_arch>;
#else
  using arch_list = xsimd::arch_list<xsimd::default_arch>;
#endif
  Moments result =
      xsimd::dispatch<arch_list>(pandas::moments::accumulate_moments_simd{})(
          values, n, skipna, mask, max_moment);

  return result;
}
