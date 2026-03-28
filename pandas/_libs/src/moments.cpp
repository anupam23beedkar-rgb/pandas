/*
Copyright (c) 2026, PyData Development Team
All rights reserved.

Distributed under the terms of the BSD Simplified License.

The full license is in the LICENSE file, distributed with this software.
*/

#include "moments_simdconfig.h"
#include "pandas/moments_simd.hpp"
#include <math.h>
#include <stdint.h>

static Moments accumulate_moments_serial(const double *values, std::size_t n,
                                         int skipna, const uint8_t *mask,
                                         int max_moment) {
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

static inline Moments accumulate_moments_dispatch(const double *values,
                                                  std::size_t n, int skipna,
                                                  const uint8_t *mask,
                                                  int max_moment) {
#define dispatch_wrap(arch)                                                    \
  pandas::moments::accumulate_moments_simd{}((arch){}, values, n, skipna,      \
                                             mask, max_moment)
#if defined(HAVE_AVX2)
  if (xsimd::avx2::available()) {
    return dispatch_wrap(xsimd::avx2);
  }
#endif
#if defined(HAVE_SSE2)
  if (xsimd::sse2::available()) {
    return dispatch_wrap(xsimd::sse2);
  }
#endif
#if defined(HAVE_NEON)
  if (xsimd::neon64::available()) {
    return dispatch_wrap(xsimd::neon64);
  }
#endif
  // Fallback scalar version
  return accumulate_moments_serial(values, n, skipna, mask, max_moment);
#undef dispatch_wrap
}

extern "C" Moments accumulate_moments_scalar(const double *values, size_t n,
                                             int skipna, const uint8_t *mask,
                                             int max_moment) {
  return accumulate_moments_dispatch(values, n, skipna, mask, max_moment);
}
