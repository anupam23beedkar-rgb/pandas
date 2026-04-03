/*
Copyright (c) 2026, PyData Development Team
All rights reserved.

Distributed under the terms of the BSD Simplified License.

The full license is in the LICENSE file, distributed with this software.
*/

#pragma once

#include "moments_simdconfig.h"
#include "pandas/moments.h"
#include "xsimd/xsimd.hpp"

namespace pandas::moments {
namespace {
void moments_add_valuem(Moments *moments, double val, int max_moment) {
  double delta = val - moments->mean;
  moments->n++;
  double n = (double)moments->n;
  double delta_n = delta / n;
  double term1 = delta * delta_n * (n - 1.0);

  if (max_moment >= 4) {
    moments->m4 +=
        delta_n *
        (-4.0 * moments->m3 +
         delta_n * (6.0 * moments->m2 + term1 * (n * n - 3.0 * n + 3.0)));
  }
  if (max_moment >= 3) {
    moments->m3 += delta_n * (term1 * (n - 2.0) - 3.0 * moments->m2);
  }
  moments->m2 += term1;
  moments->mean += delta_n;
}
} // namespace

struct accumulate_moments_simd {
  template <class Arch>
  Moments operator()(Arch, const double *values, std::size_t n, int skipna,
                     const uint8_t *mask, int max_moment);
};

template <class Arch>
Moments accumulate_moments_simd::operator()(Arch, const double *values,
                                            std::size_t n, int skipna,
                                            const uint8_t *mask,
                                            int max_moment) {
  using batch_type = xsimd::batch<double, Arch>;
  constexpr std::size_t step = batch_type::size;

  batch_type v_mean(0.0);
  batch_type v_m2(0.0);
  batch_type v_m3(0.0);
  batch_type v_m4(0.0);
  batch_type v_n(0.0);
  batch_type v_nan(NAN);

  std::size_t vec_size = n - n % step;
  for (std::size_t i = 0; i < vec_size; i += step) {
    batch_type v_val = xsimd::load_unaligned<Arch>(values + i);

    if (mask) {
      uint64_t mask_bits = 0;
      for (std::size_t j = 0; j < step; j++) {
        if (mask[i + j] == 0) {
          mask_bits |= (1ULL << j);
        }
      }
      auto v_mask = xsimd::batch_bool<double, Arch>::from_mask(mask_bits);
      v_val = xsimd::select(v_mask, v_val, v_nan);
    }

    batch_type v_skip_mask(0.0);
    if (skipna) {
      v_skip_mask =
          xsimd::select(xsimd::isnan(v_val), batch_type(1.0), batch_type(0.0));
    }

    // increment by one where not skipping
    batch_type v_n_increment = batch_type(1.0) - v_skip_mask;
    v_n += v_n_increment;
    batch_type v_n_nonzero = xsimd::max(v_n, batch_type(1.0));

    batch_type v_delta = v_val - v_mean;
    v_delta = xsimd::select(v_skip_mask != 0.0, batch_type(0.0), v_delta);

    batch_type v_delta_n = v_delta / v_n_nonzero;
    batch_type v_delta_n2 = v_delta * v_delta_n;
    batch_type v_term1 = v_delta_n2 * (v_n - 1.0);

    if (max_moment >= 4) {
      v_m4 +=
          v_delta_n *
          (-4.0 * v_m3 +
           v_delta_n * (6.0 * v_m2 + v_term1 * (v_n * v_n - 3.0 * v_n + 3.0)));
    }

    if (max_moment >= 3) {
      v_m3 += v_delta_n * (v_term1 * (v_n - 2.0) - 3.0 * v_m2);
    }

    v_m2 += v_term1;
    v_mean += v_delta_n;
  }

  double n_arr[step];
  double mean_arr[step];
  double m2_arr[step];
  double m3_arr[step];
  double m4_arr[step];

  v_n.store_unaligned(n_arr);
  v_mean.store_unaligned(mean_arr);
  v_m2.store_unaligned(m2_arr);
  v_m3.store_unaligned(m3_arr);
  v_m4.store_unaligned(m4_arr);

  Moments moments_arr[step];
  for (size_t i = 0; i < step; i++) {
    moments_arr[i] = {static_cast<uint64_t>(n_arr[i]), mean_arr[i], m2_arr[i],
                      m3_arr[i], m4_arr[i]};
  }

  // Distribute remaining values across chunks
  for (std::size_t i = vec_size; i < n; i++) {
    double val = values[i];
    if (mask && mask[i])
      val = NAN;
    if (skipna && std::isnan(val))
      continue;
    moments_add_valuem(&moments_arr[i % step], val, max_moment);
  }

  // pairwise merge for numerical stability
  static_assert(step && !(step & (step - 1)), "step must be a power of 2");
  for (std::size_t k = step / 2; k >= 1; k >>= 1) {
    for (std::size_t i = 0; i < k; i++) {
      moments_arr[i] =
          moments_merge(moments_arr[i], moments_arr[i + k], max_moment);
    }
  }

  return moments_arr[0];
}

/// Scalar specialization in case of missing vectorization support.
template <>
inline Moments accumulate_moments_simd::operator()<xsimd::common>(
    xsimd::common, const double *values, std::size_t n, int skipna,
    const uint8_t *mask, int max_moment);

#define MOMENTS_EXTERN_TEMPLATE(ARCH)                                          \
  extern template Moments accumulate_moments_simd::operator()<ARCH>(           \
      ARCH, const double *, std::size_t, int, const uint8_t *, int)

#define MOMENTS_INSTANTIATE(ARCH)                                              \
  template Moments accumulate_moments_simd::operator()<ARCH>(                  \
      ARCH, const double *, std::size_t, int, const uint8_t *, int)

#if HAVE_AVX512CD
MOMENTS_EXTERN_TEMPLATE(xsimd::avx512cd);
#endif
#if HAVE_AVX2
MOMENTS_EXTERN_TEMPLATE(xsimd::avx2);
#endif
#if HAVE_SSE2
MOMENTS_EXTERN_TEMPLATE(xsimd::sse2);
#endif
#if HAVE_NEON
MOMENTS_EXTERN_TEMPLATE(xsimd::neon64);
#endif

using arch_list = xsimd::arch_list<
#if HAVE_AVX512CD
    xsimd::avx512cd,
#endif
#if HAVE_AVX2
    xsimd::avx2,
#endif
#if HAVE_SSE2
    xsimd::sse2,
#endif
#if HAVE_NEON
    xsimd::neon64,
#endif
    xsimd::common> // scalar fallback. It's specialized with the dispatch
    ;

} // namespace pandas::moments
