/*
Copyright (c) 2026, PyData Development Team
All rights reserved.

Distributed under the terms of the BSD Simplified License.

The full license is in the LICENSE file, distributed with this software.
*/

#include "pandas/moments_simd.hpp"
#include <math.h>
#include <stdint.h>

template <>
inline Moments
pandas::moments::accumulate_moments_simd::operator()<xsimd::unavailable>(
    xsimd::unavailable, const double *values, std::size_t n, int skipna,
    const uint8_t *mask, int max_moment) {
  Moments m = {0, 0.0, 0.0, 0.0, 0.0};
  for (std::size_t i = 0; i < n; i++) {
    double val = values[i];
    if (mask && mask[i])
      val = NAN;
    if (skipna && std::isnan(val))
      continue;
    moments_add_value(&m, val, max_moment);
  }
  return m;
}

extern "C" Moments accumulate_moments_scalar(const double *values, size_t n,
                                             int skipna, const uint8_t *mask,
                                             int max_moment) {
  auto moments_dispatch = xsimd::dispatch<pandas::moments::moments_arch_list>(
      pandas::moments::accumulate_moments_simd{});
  return moments_dispatch(values, n, skipna, mask, max_moment);
}
