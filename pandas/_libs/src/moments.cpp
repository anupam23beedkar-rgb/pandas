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
pandas::moments::accumulate_moments_simd::operator()<xsimd::common>(
    xsimd::common, const double *values, std::size_t n, int skipna,
    const uint8_t *mask, int max_moment) {
  Moments m = {0, 0.0, 0.0, 0.0, 0.0};
  for (std::size_t i = 0; i < n; i++) {
    double val = values[i];
    if (mask && mask[i])
      val = NAN;
    if (skipna && std::isnan(val))
      continue;
    moments_add_valuem(&m, val, max_moment);
  }
  return m;
}

extern "C" {
void accumulate_moments_scalar(size_t n, const double *values, bool skipna,
                               const uint8_t *mask, int64_t *nobs, double *mean,
                               double *m2, double *m3, double *m4,
                               int max_moment) {
  auto moments_dispatch = xsimd::dispatch<pandas::moments::arch_list>(
      pandas::moments::accumulate_moments_simd{});
  Moments acc = moments_dispatch(values, n, skipna, mask, max_moment);

  Moments tmp = (Moments){.n = static_cast<uint64_t>(*nobs),
                          .mean = *mean,
                          .m2 = *m2,
                          .m3 = 0.0,
                          .m4 = 0.0};
  if (max_moment >= 4) {
    tmp.m4 = *m4;
  }
  if (max_moment >= 3) {
    tmp.m3 = *m3;
  }
  Moments result = moments_merge(tmp, acc, max_moment);

  if (max_moment >= 4) {
    *m4 = result.m4;
  }
  if (max_moment >= 3) {
    *m3 = result.m3;
  }
  *m2 = result.m2;
  *mean = result.mean;
  *nobs = result.n;
}

Moments moments_merge(Moments a, Moments b, int max_moment) {

  if (a.n == 0) {
    return b;
  }
  if (b.n == 0) {
    return a;
  }

  Moments result;

  result.n = a.n + b.n;
  double n_a = (double)a.n;
  double n_b = (double)b.n;
  double delta = b.mean - a.mean;
  double delta_n = delta / (double)result.n;
  double term1 = delta * delta_n * n_a * n_b;

  if (max_moment >= 4) {
    result.m4 =
        a.m4 + b.m4 +
        delta_n * (4.0 * (n_a * b.m3 - n_b * a.m3) +
                   delta_n * (6.0 * (n_a * n_a * b.m2 + n_b * n_b * a.m2) +
                              term1 * (n_a * n_a - n_a * n_b + n_b * n_b)));
  }
  if (max_moment >= 3) {
    result.m3 =
        a.m3 + b.m3 +
        delta_n * (3.0 * (n_a * b.m2 - n_b * a.m2) + term1 * (n_a - n_b));
  }
  result.m2 = a.m2 + b.m2 + term1;
  result.mean = a.mean + delta_n * n_b;

  return result;
}
} // extern "C"
