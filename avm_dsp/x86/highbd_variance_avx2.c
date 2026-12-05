/*
 * Copyright (c) 2021, Alliance for Open Media. All rights reserved
 *
 * This source code is subject to the terms of the BSD 3-Clause Clear License
 * and the Alliance for Open Media Patent License 1.0. If the BSD 3-Clause Clear
 * License was not distributed with this source code in the LICENSE file, you
 * can obtain it at aomedia.org/license/software-license/bsd-3-c-c/.  If the
 * Alliance for Open Media Patent License 1.0 was not distributed with this
 * source code in the PATENTS file, you can obtain it at
 * aomedia.org/license/patent-license/.
 */

#include <assert.h>
#include <immintrin.h>  // AVX2

#include "avm_ports/mem.h"
#include "config/avm_dsp_rtcd.h"
#include "avm_dsp/avm_filter.h"
#include "avm_dsp/x86/synonyms.h"

static AVM_FORCE_INLINE __m256i highbd_add_sse32_to_sse64_avx2(
    __m256i v_sse_64, __m256i v_sse_32, __m256i v_zeros) {
  return _mm256_add_epi64(
      v_sse_64, _mm256_add_epi64(_mm256_unpacklo_epi32(v_sse_32, v_zeros),
                                 _mm256_unpackhi_epi32(v_sse_32, v_zeros)));
}

static AVM_FORCE_INLINE uint64_t highbd_reduce_sum32_sse64_avx2(
    const __m256i v_sum_32, const __m256i v_sse_64, int64_t *sum_out) {
  __m128i v_sum_128 = _mm_add_epi32(_mm256_castsi256_si128(v_sum_32),
                                    _mm256_extracti128_si256(v_sum_32, 1));
  v_sum_128 = _mm_add_epi32(v_sum_128, _mm_srli_si128(v_sum_128, 8));
  v_sum_128 = _mm_add_epi32(v_sum_128, _mm_srli_si128(v_sum_128, 4));

  __m128i v_sse_128 = _mm_add_epi64(_mm256_castsi256_si128(v_sse_64),
                                    _mm256_extracti128_si256(v_sse_64, 1));
  v_sse_128 = _mm_add_epi64(v_sse_128, _mm_srli_si128(v_sse_128, 8));

  *sum_out = (int64_t)_mm_cvtsi128_si32(v_sum_128);
#if ARCH_X86_64
  return (uint64_t)_mm_cvtsi128_si64(v_sse_128);
#else
  uint64_t sse;
  xx_storel_64(&sse, v_sse_128);
  return sse;
#endif
}

static AVM_FORCE_INLINE uint32_t get_variance(uint64_t sse_long, int64_t sum,
                                              int bd, int rshift,
                                              uint32_t *sse) {
  if (bd > 8) {
    const int shift = bd - 8;
    *sse = (uint32_t)ROUND_POWER_OF_TWO(sse_long, 2 * shift);
    sum = ROUND_POWER_OF_TWO(sum, shift);
  } else {
    *sse = (uint32_t)sse_long;
  }
  const int64_t var = (int64_t)(*sse) - ((sum * sum) >> rshift);
  return (var >= 0) ? (uint32_t)var : 0;
}

static AVM_FORCE_INLINE __m256i highbd_diff_sse_4x16_avx2(
    const uint16_t *src0, const uint16_t *ref0, const uint16_t *src1,
    const uint16_t *ref1, const uint16_t *src2, const uint16_t *ref2,
    const uint16_t *src3, const uint16_t *ref3, __m256i *v_sse_32) {
  const __m256i v_diff0 =
      _mm256_sub_epi16(_mm256_loadu_si256((const __m256i *)src0),
                       _mm256_loadu_si256((const __m256i *)ref0));
  const __m256i v_diff1 =
      _mm256_sub_epi16(_mm256_loadu_si256((const __m256i *)src1),
                       _mm256_loadu_si256((const __m256i *)ref1));
  const __m256i v_diff2 =
      _mm256_sub_epi16(_mm256_loadu_si256((const __m256i *)src2),
                       _mm256_loadu_si256((const __m256i *)ref2));
  const __m256i v_diff3 =
      _mm256_sub_epi16(_mm256_loadu_si256((const __m256i *)src3),
                       _mm256_loadu_si256((const __m256i *)ref3));

  const __m256i v_sse01 = _mm256_add_epi32(_mm256_madd_epi16(v_diff0, v_diff0),
                                           _mm256_madd_epi16(v_diff1, v_diff1));
  const __m256i v_sse23 = _mm256_add_epi32(_mm256_madd_epi16(v_diff2, v_diff2),
                                           _mm256_madd_epi16(v_diff3, v_diff3));
  *v_sse_32 = _mm256_add_epi32(*v_sse_32, _mm256_add_epi32(v_sse01, v_sse23));

  return _mm256_add_epi16(_mm256_add_epi16(v_diff0, v_diff1),
                          _mm256_add_epi16(v_diff2, v_diff3));
}

static AVM_INLINE uint64_t highbd_calc_var_4xh_avx2(
    const uint16_t *src_ptr, ptrdiff_t src_stride, const uint16_t *ref_ptr,
    ptrdiff_t ref_stride, int height, int bd, int64_t *sum_out) {
  assert(height >= 8 && height <= 64 && (height & 7) == 0);
  assert(bd == 8 || bd == 10);
  (void)bd;
  const __m256i v_ones = _mm256_set1_epi16(1);
  __m256i v_sum_16 = _mm256_setzero_si256();
  __m256i v_sse_32 = _mm256_setzero_si256();
  for (int r = 0; r < height; r += 8) {
    const __m128i v_a0 =
        _mm_loadl_epi64((const __m128i *)(src_ptr + 0 * src_stride));
    const __m128i v_a1 =
        _mm_loadl_epi64((const __m128i *)(src_ptr + 1 * src_stride));
    const __m128i v_a2 =
        _mm_loadl_epi64((const __m128i *)(src_ptr + 2 * src_stride));
    const __m128i v_a3 =
        _mm_loadl_epi64((const __m128i *)(src_ptr + 3 * src_stride));
    const __m128i v_a4 =
        _mm_loadl_epi64((const __m128i *)(src_ptr + 4 * src_stride));
    const __m128i v_a5 =
        _mm_loadl_epi64((const __m128i *)(src_ptr + 5 * src_stride));
    const __m128i v_a6 =
        _mm_loadl_epi64((const __m128i *)(src_ptr + 6 * src_stride));
    const __m128i v_a7 =
        _mm_loadl_epi64((const __m128i *)(src_ptr + 7 * src_stride));

    const __m128i v_b0 =
        _mm_loadl_epi64((const __m128i *)(ref_ptr + 0 * ref_stride));
    const __m128i v_b1 =
        _mm_loadl_epi64((const __m128i *)(ref_ptr + 1 * ref_stride));
    const __m128i v_b2 =
        _mm_loadl_epi64((const __m128i *)(ref_ptr + 2 * ref_stride));
    const __m128i v_b3 =
        _mm_loadl_epi64((const __m128i *)(ref_ptr + 3 * ref_stride));
    const __m128i v_b4 =
        _mm_loadl_epi64((const __m128i *)(ref_ptr + 4 * ref_stride));
    const __m128i v_b5 =
        _mm_loadl_epi64((const __m128i *)(ref_ptr + 5 * ref_stride));
    const __m128i v_b6 =
        _mm_loadl_epi64((const __m128i *)(ref_ptr + 6 * ref_stride));
    const __m128i v_b7 =
        _mm_loadl_epi64((const __m128i *)(ref_ptr + 7 * ref_stride));

    // a00 a10 a01 a11 a02 a12 a03 a13
    const __m128i v_a01 = _mm_unpacklo_epi16(v_a0, v_a1);
    const __m128i v_a23 = _mm_unpacklo_epi16(v_a2, v_a3);
    const __m128i v_a45 = _mm_unpacklo_epi16(v_a4, v_a5);
    const __m128i v_a67 = _mm_unpacklo_epi16(v_a6, v_a7);

    // b00 b10 b01 b11 b02 b12 b03 b13
    const __m128i v_b01 = _mm_unpacklo_epi16(v_b0, v_b1);
    const __m128i v_b23 = _mm_unpacklo_epi16(v_b2, v_b3);
    const __m128i v_b45 = _mm_unpacklo_epi16(v_b4, v_b5);
    const __m128i v_b67 = _mm_unpacklo_epi16(v_b6, v_b7);

    const __m256i v_a0123 =
        _mm256_inserti128_si256(_mm256_castsi128_si256(v_a01), v_a23, 0x1);
    const __m256i v_a4567 =
        _mm256_inserti128_si256(_mm256_castsi128_si256(v_a45), v_a67, 0x1);
    const __m256i v_b0123 =
        _mm256_inserti128_si256(_mm256_castsi128_si256(v_b01), v_b23, 0x1);
    const __m256i v_b4567 =
        _mm256_inserti128_si256(_mm256_castsi128_si256(v_b45), v_b67, 0x1);

    const __m256i v_diff0 = _mm256_sub_epi16(v_a0123, v_b0123);
    const __m256i v_diff1 = _mm256_sub_epi16(v_a4567, v_b4567);

    const __m256i v_sse0 = _mm256_madd_epi16(v_diff0, v_diff0);
    const __m256i v_sse1 = _mm256_madd_epi16(v_diff1, v_diff1);

    v_sum_16 = _mm256_add_epi16(v_sum_16, _mm256_add_epi16(v_diff0, v_diff1));
    v_sse_32 = _mm256_add_epi32(v_sse_32, _mm256_add_epi32(v_sse0, v_sse1));

    src_ptr += 8 * src_stride;
    ref_ptr += 8 * ref_stride;
  }
  const __m256i v_zeros = _mm256_setzero_si256();
  const __m256i v_sse_64 =
      highbd_add_sse32_to_sse64_avx2(v_zeros, v_sse_32, v_zeros);
  return highbd_reduce_sum32_sse64_avx2(_mm256_madd_epi16(v_sum_16, v_ones),
                                        v_sse_64, sum_out);
}

static AVM_INLINE uint64_t highbd_calc_var_8xh_avx2(
    const uint16_t *src_ptr, ptrdiff_t src_stride, const uint16_t *ref_ptr,
    ptrdiff_t ref_stride, int height, int bd, int64_t *sum_out) {
  // Number of rows that can be summed without overflow for bd = 8, 10, 12
  // (2 rows packed per 16-lane vector):
  // - 16-bit signed sum: 2 * floor(INT16_MAX / (2^bd - 1)) -> 256, 64, 16
  static const int max_rows_to_sum_in_16bit_lut[3] = { 256, 64, 16 };
  assert(height >= 4 && height <= 64 && (height & 3) == 0);
  assert(bd == 8 || bd == 10 || bd == 12);
  const int max_rows_to_sum_in_16bit =
      max_rows_to_sum_in_16bit_lut[(bd - 8) >> 1];

  const __m256i v_ones = _mm256_set1_epi16(1);
  __m256i v_sum_16 = _mm256_setzero_si256();
  __m256i v_sum_32 = _mm256_setzero_si256();
  __m256i v_sse_32 = _mm256_setzero_si256();
  int num_rows_in_16bit = 0;

  for (int r = 0; r < height; r += 4) {
    const uint16_t *const src_row2 = src_ptr + 2 * src_stride;
    const uint16_t *const ref_row2 = ref_ptr + 2 * ref_stride;
    const __m256i v_a01 = _mm256_inserti128_si256(
        _mm256_castsi128_si256(_mm_loadu_si128((const __m128i *)src_ptr)),
        _mm_loadu_si128((const __m128i *)(src_ptr + src_stride)), 1);
    const __m256i v_b01 = _mm256_inserti128_si256(
        _mm256_castsi128_si256(_mm_loadu_si128((const __m128i *)ref_ptr)),
        _mm_loadu_si128((const __m128i *)(ref_ptr + ref_stride)), 1);
    const __m256i v_a23 = _mm256_inserti128_si256(
        _mm256_castsi128_si256(_mm_loadu_si128((const __m128i *)src_row2)),
        _mm_loadu_si128((const __m128i *)(src_row2 + src_stride)), 1);
    const __m256i v_b23 = _mm256_inserti128_si256(
        _mm256_castsi128_si256(_mm_loadu_si128((const __m128i *)ref_row2)),
        _mm_loadu_si128((const __m128i *)(ref_row2 + ref_stride)), 1);
    const __m256i v_diff01 = _mm256_sub_epi16(v_a01, v_b01);
    const __m256i v_diff23 = _mm256_sub_epi16(v_a23, v_b23);
    v_sum_16 = _mm256_add_epi16(v_sum_16, _mm256_add_epi16(v_diff01, v_diff23));
    v_sse_32 = _mm256_add_epi32(
        v_sse_32, _mm256_add_epi32(_mm256_madd_epi16(v_diff01, v_diff01),
                                   _mm256_madd_epi16(v_diff23, v_diff23)));
    src_ptr += 4 * src_stride;
    ref_ptr += 4 * ref_stride;
    num_rows_in_16bit += 4;
    if (num_rows_in_16bit == max_rows_to_sum_in_16bit) {
      num_rows_in_16bit = 0;
      v_sum_32 =
          _mm256_add_epi32(v_sum_32, _mm256_madd_epi16(v_sum_16, v_ones));
      v_sum_16 = _mm256_setzero_si256();
    }
  }
  v_sum_32 = _mm256_add_epi32(v_sum_32, _mm256_madd_epi16(v_sum_16, v_ones));
  const __m256i v_zeros = _mm256_setzero_si256();
  const __m256i v_sse_64 =
      highbd_add_sse32_to_sse64_avx2(v_zeros, v_sse_32, v_zeros);
  return highbd_reduce_sum32_sse64_avx2(v_sum_32, v_sse_64, sum_out);
}

static AVM_FORCE_INLINE uint64_t highbd_calc_var_16x4_avx2(
    const uint16_t *src_ptr, ptrdiff_t src_stride, const uint16_t *ref_ptr,
    ptrdiff_t ref_stride, int64_t *sum_out) {
  const __m256i v_ones = _mm256_set1_epi16(1);
  __m256i v_sse_32 = _mm256_setzero_si256();
  const uint16_t *const src_row2 = src_ptr + 2 * src_stride;
  const uint16_t *const ref_row2 = ref_ptr + 2 * ref_stride;
  const __m256i v_sum_16 = highbd_diff_sse_4x16_avx2(
      src_ptr, ref_ptr, src_ptr + src_stride, ref_ptr + ref_stride, src_row2,
      ref_row2, src_row2 + src_stride, ref_row2 + ref_stride, &v_sse_32);
  const __m256i v_zeros = _mm256_setzero_si256();
  const __m256i v_sse_64 =
      highbd_add_sse32_to_sse64_avx2(v_zeros, v_sse_32, v_zeros);
  return highbd_reduce_sum32_sse64_avx2(_mm256_madd_epi16(v_sum_16, v_ones),
                                        v_sse_64, sum_out);
}

static AVM_FORCE_INLINE uint64_t highbd_calc_var_16x8_avx2(
    const uint16_t *src_ptr, ptrdiff_t src_stride, const uint16_t *ref_ptr,
    ptrdiff_t ref_stride, int64_t *sum_out) {
  const __m256i v_ones = _mm256_set1_epi16(1);
  __m256i v_sse_32 = _mm256_setzero_si256();
  const uint16_t *const src_row2 = src_ptr + 2 * src_stride;
  const uint16_t *const ref_row2 = ref_ptr + 2 * ref_stride;
  const __m256i v_sum0 = highbd_diff_sse_4x16_avx2(
      src_ptr, ref_ptr, src_ptr + src_stride, ref_ptr + ref_stride, src_row2,
      ref_row2, src_row2 + src_stride, ref_row2 + ref_stride, &v_sse_32);
  const uint16_t *const src_row4 = src_ptr + 4 * src_stride;
  const uint16_t *const ref_row4 = ref_ptr + 4 * ref_stride;
  const uint16_t *const src_row6 = src_row4 + 2 * src_stride;
  const uint16_t *const ref_row6 = ref_row4 + 2 * ref_stride;
  const __m256i v_sum1 = highbd_diff_sse_4x16_avx2(
      src_row4, ref_row4, src_row4 + src_stride, ref_row4 + ref_stride,
      src_row6, ref_row6, src_row6 + src_stride, ref_row6 + ref_stride,
      &v_sse_32);
  const __m256i v_sum_16 = _mm256_add_epi16(v_sum0, v_sum1);
  const __m256i v_zeros = _mm256_setzero_si256();
  const __m256i v_sse_64 =
      highbd_add_sse32_to_sse64_avx2(v_zeros, v_sse_32, v_zeros);
  return highbd_reduce_sum32_sse64_avx2(_mm256_madd_epi16(v_sum_16, v_ones),
                                        v_sse_64, sum_out);
}

static AVM_NOINLINE uint64_t highbd_calc_var_16xh_avx2(
    const uint16_t *src_ptr, ptrdiff_t src_stride, const uint16_t *ref_ptr,
    ptrdiff_t ref_stride, int height, int64_t *sum_out) {
  assert(height >= 16 && height <= 64 && (height & 3) == 0);
  const __m256i v_ones = _mm256_set1_epi16(1);
  __m256i v_sum_32 = _mm256_setzero_si256();
  __m256i v_sse_32 = _mm256_setzero_si256();
  for (int r = 0; r < height; r += 4) {
    const uint16_t *const src_row2 = src_ptr + 2 * src_stride;
    const uint16_t *const ref_row2 = ref_ptr + 2 * ref_stride;
    const __m256i v_diff_sum4 = highbd_diff_sse_4x16_avx2(
        src_ptr, ref_ptr, src_ptr + src_stride, ref_ptr + ref_stride, src_row2,
        ref_row2, src_row2 + src_stride, ref_row2 + ref_stride, &v_sse_32);
    v_sum_32 =
        _mm256_add_epi32(v_sum_32, _mm256_madd_epi16(v_diff_sum4, v_ones));
    src_ptr += 4 * src_stride;
    ref_ptr += 4 * ref_stride;
  }
  const __m256i v_zeros = _mm256_setzero_si256();
  const __m256i v_sse_64 =
      highbd_add_sse32_to_sse64_avx2(v_zeros, v_sse_32, v_zeros);
  return highbd_reduce_sum32_sse64_avx2(v_sum_32, v_sse_64, sum_out);
}

static AVM_NOINLINE uint64_t highbd_calc_var_32xh_avx2(
    const uint16_t *src_ptr, ptrdiff_t src_stride, const uint16_t *ref_ptr,
    ptrdiff_t ref_stride, int height, int64_t *sum_out) {
  assert(height >= 4 && height <= 64 && (height & 1) == 0);
  const __m256i v_ones = _mm256_set1_epi16(1);
  __m256i v_sum_32 = _mm256_setzero_si256();
  __m256i v_sse_32 = _mm256_setzero_si256();
  for (int r = 0; r < height; r += 2) {
    const __m256i v_diff_sum4 = highbd_diff_sse_4x16_avx2(
        src_ptr, ref_ptr, src_ptr + 16, ref_ptr + 16, src_ptr + src_stride,
        ref_ptr + ref_stride, src_ptr + src_stride + 16,
        ref_ptr + ref_stride + 16, &v_sse_32);
    v_sum_32 =
        _mm256_add_epi32(v_sum_32, _mm256_madd_epi16(v_diff_sum4, v_ones));
    src_ptr += 2 * src_stride;
    ref_ptr += 2 * ref_stride;
  }
  const __m256i v_zeros = _mm256_setzero_si256();
  const __m256i v_sse_64 =
      highbd_add_sse32_to_sse64_avx2(v_zeros, v_sse_32, v_zeros);
  return highbd_reduce_sum32_sse64_avx2(v_sum_32, v_sse_64, sum_out);
}

static AVM_NOINLINE uint64_t highbd_calc_var_64xh_avx2(
    const uint16_t *src_ptr, ptrdiff_t src_stride, const uint16_t *ref_ptr,
    ptrdiff_t ref_stride, int height, int bd, int64_t *sum_out) {
  // Number of rows that can be summed without overflow for bd = 8, 10, 12
  // (8 pixels per 32-bit lane per row):
  // - 32-bit unsigned SSE: floor(UINT32_MAX / (8 * (2^bd - 1)^2)) ->
  //   8192, 512, 32
  static const int max_rows_to_sum_in_32bit_lut[3] = { 8192, 512, 32 };
  assert(height >= 4 && height <= 128 && (height & 3) == 0);
  assert(bd == 8 || bd == 10 || bd == 12);
  const int max_rows_to_sum_in_32bit =
      max_rows_to_sum_in_32bit_lut[(bd - 8) >> 1];
  const int rows_per_sse =
      (height < max_rows_to_sum_in_32bit) ? height : max_rows_to_sum_in_32bit;

  const __m256i v_ones = _mm256_set1_epi16(1);
  const __m256i v_zeros = _mm256_setzero_si256();
  __m256i v_sum_32 = _mm256_setzero_si256();
  __m256i v_sse_64 = _mm256_setzero_si256();

  for (int r = 0; r < height; r += rows_per_sse) {
    __m256i v_sse_32 = _mm256_setzero_si256();
    for (int i = 0; i < rows_per_sse; ++i) {
      const __m256i v_row_sum = highbd_diff_sse_4x16_avx2(
          src_ptr, ref_ptr, src_ptr + 16, ref_ptr + 16, src_ptr + 32,
          ref_ptr + 32, src_ptr + 48, ref_ptr + 48, &v_sse_32);
      v_sum_32 =
          _mm256_add_epi32(v_sum_32, _mm256_madd_epi16(v_row_sum, v_ones));
      src_ptr += src_stride;
      ref_ptr += ref_stride;
    }
    v_sse_64 = highbd_add_sse32_to_sse64_avx2(v_sse_64, v_sse_32, v_zeros);
  }
  return highbd_reduce_sum32_sse64_avx2(v_sum_32, v_sse_64, sum_out);
}

static AVM_NOINLINE uint64_t highbd_calc_var_128xh_avx2(
    const uint16_t *src_ptr, ptrdiff_t src_stride, const uint16_t *ref_ptr,
    ptrdiff_t ref_stride, int height, int bd, int64_t *sum_out) {
  // Number of rows that can be summed without overflow for bd = 8, 10, 12
  // (8 pixels per 16-bit lane and 16 pixels per 32-bit lane per row):
  // - 16-bit signed sum: fits 1 row for 8/10/12-bit (8 * 4095 <= INT16_MAX)
  // - 32-bit unsigned SSE: floor(UINT32_MAX / (16 * (2^bd - 1)^2)) ->
  //   4096, 256, 16
  static const int max_rows_to_sum_in_32bit_lut[3] = { 4096, 256, 16 };
  assert(height >= 64 && height <= 256 && (height & 15) == 0);
  assert(bd == 8 || bd == 10 || bd == 12);
  const int max_rows_to_sum_in_32bit =
      max_rows_to_sum_in_32bit_lut[(bd - 8) >> 1];
  const int rows_per_sse =
      (height < max_rows_to_sum_in_32bit) ? height : max_rows_to_sum_in_32bit;

  const __m256i v_ones = _mm256_set1_epi16(1);
  const __m256i v_zeros = _mm256_setzero_si256();
  __m256i v_sum_32 = _mm256_setzero_si256();
  __m256i v_sse_64 = _mm256_setzero_si256();

  for (int r = 0; r < height; r += rows_per_sse) {
    __m256i v_sse_32 = _mm256_setzero_si256();
    for (int i = 0; i < rows_per_sse; ++i) {
      const __m256i v_sum_left64 = highbd_diff_sse_4x16_avx2(
          src_ptr, ref_ptr, src_ptr + 16, ref_ptr + 16, src_ptr + 32,
          ref_ptr + 32, src_ptr + 48, ref_ptr + 48, &v_sse_32);
      const __m256i v_sum_right64 = highbd_diff_sse_4x16_avx2(
          src_ptr + 64, ref_ptr + 64, src_ptr + 80, ref_ptr + 80, src_ptr + 96,
          ref_ptr + 96, src_ptr + 112, ref_ptr + 112, &v_sse_32);
      v_sum_32 = _mm256_add_epi32(
          v_sum_32, _mm256_madd_epi16(
                        _mm256_add_epi16(v_sum_left64, v_sum_right64), v_ones));
      src_ptr += src_stride;
      ref_ptr += ref_stride;
    }
    v_sse_64 = highbd_add_sse32_to_sse64_avx2(v_sse_64, v_sse_32, v_zeros);
  }
  return highbd_reduce_sum32_sse64_avx2(v_sum_32, v_sse_64, sum_out);
}

static AVM_FORCE_INLINE void highbd_variance_avx2(
    const uint16_t *src, int src_stride, const uint16_t *ref, int ref_stride,
    int w, int h, int bd, uint64_t *sse_out, int64_t *sum_out) {
  switch (w) {
    case 4:
      *sse_out = highbd_calc_var_4xh_avx2(src, src_stride, ref, ref_stride, h,
                                          bd, sum_out);
      break;
    case 8:
      *sse_out = highbd_calc_var_8xh_avx2(src, src_stride, ref, ref_stride, h,
                                          bd, sum_out);
      break;
    case 16:
      if (h == 4) {
        *sse_out = highbd_calc_var_16x4_avx2(src, src_stride, ref, ref_stride,
                                             sum_out);
      } else if (h == 8) {
        *sse_out = highbd_calc_var_16x8_avx2(src, src_stride, ref, ref_stride,
                                             sum_out);
      } else {
        *sse_out = highbd_calc_var_16xh_avx2(src, src_stride, ref, ref_stride,
                                             h, sum_out);
      }
      break;
    case 32:
      *sse_out = highbd_calc_var_32xh_avx2(src, src_stride, ref, ref_stride, h,
                                           sum_out);
      break;
    case 64:
      *sse_out = highbd_calc_var_64xh_avx2(src, src_stride, ref, ref_stride, h,
                                           bd, sum_out);
      break;
    case 128:
      *sse_out = highbd_calc_var_128xh_avx2(src, src_stride, ref, ref_stride, h,
                                            bd, sum_out);
      break;
    default:
      assert(w == 256);
      {
        int64_t left_sum, right_sum;
        const uint64_t left_sse = highbd_calc_var_128xh_avx2(
            src, src_stride, ref, ref_stride, h, bd, &left_sum);
        const uint64_t right_sse = highbd_calc_var_128xh_avx2(
            src + 128, src_stride, ref + 128, ref_stride, h, bd, &right_sum);
        *sse_out = left_sse + right_sse;
        *sum_out = left_sum + right_sum;
      }
      break;
  }
}

#define VAR_FN_BD(W, H, bd, rshift)                                  \
  uint32_t avm_highbd_##bd##_variance##W##x##H##_avx2(               \
      const uint16_t *src, int src_stride, const uint16_t *ref,      \
      int ref_stride, uint32_t *sse) {                               \
    uint64_t sse_long = 0;                                           \
    int64_t sum = 0;                                                 \
    highbd_variance_avx2(src, src_stride, ref, ref_stride, W, H, bd, \
                         &sse_long, &sum);                           \
    return get_variance(sse_long, sum, bd, rshift, sse);             \
  }

#define VAR_FN_BD12(W, H, shift) VAR_FN_BD(W, H, 12, shift)

#define VAR_FN(W, H, shift)  \
  VAR_FN_BD(W, H, 10, shift) \
  VAR_FN_BD(W, H, 8, shift)

VAR_FN(256, 256, 16);
VAR_FN(256, 128, 15);
VAR_FN(128, 256, 15);
VAR_FN(128, 128, 14);
VAR_FN(128, 64, 13);
VAR_FN(64, 128, 13);
VAR_FN(64, 64, 12);
VAR_FN(64, 32, 11);
VAR_FN(32, 64, 11);
VAR_FN(32, 32, 10);
VAR_FN(32, 16, 9);
VAR_FN(16, 32, 9);
VAR_FN(16, 16, 8);
VAR_FN(16, 8, 7);
VAR_FN(8, 8, 6);

VAR_FN(8, 32, 8);
VAR_FN(32, 8, 8);
VAR_FN(16, 64, 10);
VAR_FN(64, 16, 10);
VAR_FN(8, 16, 7);
VAR_FN(16, 4, 6);
VAR_FN(8, 4, 5);
VAR_FN(4, 16, 6);
VAR_FN(4, 8, 5);
VAR_FN(64, 8, 9);
VAR_FN(8, 64, 9);
VAR_FN(64, 4, 8);
VAR_FN(32, 4, 7);
VAR_FN(4, 64, 8);
VAR_FN(4, 32, 7);

VAR_FN_BD12(256, 256, 16);
VAR_FN_BD12(256, 128, 15);
VAR_FN_BD12(128, 256, 15);
VAR_FN_BD12(128, 128, 14);
VAR_FN_BD12(128, 64, 13);
VAR_FN_BD12(64, 128, 13);
VAR_FN_BD12(64, 64, 12);
VAR_FN_BD12(64, 32, 11);
VAR_FN_BD12(32, 64, 11);
VAR_FN_BD12(32, 32, 10);
VAR_FN_BD12(32, 16, 9);
VAR_FN_BD12(16, 32, 9);
VAR_FN_BD12(16, 16, 8);
VAR_FN_BD12(16, 8, 7);
VAR_FN_BD12(8, 8, 6);

VAR_FN_BD12(8, 32, 8);
VAR_FN_BD12(32, 8, 8);
VAR_FN_BD12(16, 64, 10);
VAR_FN_BD12(64, 16, 10);
VAR_FN_BD12(8, 16, 7);
VAR_FN_BD12(64, 8, 9);
VAR_FN_BD12(8, 64, 9);
#undef VAR_FN
#undef VAR_FN_BD12
#undef VAR_FN_BD

static AVM_FORCE_INLINE __m256i highbd_bil_step_avx2(__m256i v_a, __m256i v_b,
                                                     __m256i v_off,
                                                     __m256i v_round_const,
                                                     int offset) {
  if (offset == 4) {
    return _mm256_avg_epu16(v_a, v_b);
  } else {
    return _mm256_add_epi16(
        v_a, _mm256_srai_epi16(
                 _mm256_add_epi16(
                     _mm256_mullo_epi16(_mm256_sub_epi16(v_b, v_a), v_off),
                     v_round_const),
                 3));
  }
}

static AVM_FORCE_INLINE void highbd_filter_row_bil_avx2(
    const uint16_t *src_ptr, const uint16_t *dst_ptr, const uint16_t *sec_ptr,
    __m256i v_x_off, __m256i v_y_off, __m256i v_round_const, int xoffset,
    int yoffset, int has_sec, __m256i *v_prev, __m256i *v_sum_16,
    __m256i *v_sse_32) {
  const __m256i v_a = _mm256_loadu_si256((const __m256i *)src_ptr);
  const __m256i v_cur =
      xoffset ? highbd_bil_step_avx2(
                    v_a, _mm256_loadu_si256((const __m256i *)(src_ptr + 1)),
                    v_x_off, v_round_const, xoffset)
              : v_a;
  __m256i v_pred = yoffset ? highbd_bil_step_avx2(*v_prev, v_cur, v_y_off,
                                                  v_round_const, yoffset)
                           : v_cur;
  *v_prev = v_cur;
  if (has_sec) {
    v_pred =
        _mm256_avg_epu16(v_pred, _mm256_loadu_si256((const __m256i *)sec_ptr));
  }
  const __m256i v_diff =
      _mm256_sub_epi16(v_pred, _mm256_loadu_si256((const __m256i *)dst_ptr));
  *v_sum_16 = _mm256_add_epi16(*v_sum_16, v_diff);
  *v_sse_32 = _mm256_add_epi32(*v_sse_32, _mm256_madd_epi16(v_diff, v_diff));
}

static AVM_FORCE_INLINE void highbd_filter_block2d_bil_core_avx2(
    const uint16_t *src, int src_stride, int w, int h, int xoffset, int yoffset,
    const uint16_t *dst, int dst_stride, const uint16_t *sec, int has_sec,
    int bd, uint64_t *sse_out, int64_t *sum_out) {
  // Number of pixels that can be summed without overflow for bd = 8, 10, 12:
  // - 16-bit signed sum: floor(INT16_MAX / (2^bd - 1)) -> 128, 32, 8
  // - 32-bit unsigned SSE: floor(UINT32_MAX / (2 * (2^bd - 1)^2)) ->
  //   32768, 2048, 128
  static const int max_rows_to_sum_in_16bit_lut[3] = { 128, 32, 8 };
  static const int max_rows_to_sum_in_32bit_lut[3] = { 32768, 2048, 128 };
  assert(w >= 16 && (w & 15) == 0);
  assert((h & 3) == 0);
  assert(bd == 8 || bd == 10 || bd == 12);
  const int bd_idx = (bd - 8) >> 1;
  const int max_rows_to_sum_in_16bit = max_rows_to_sum_in_16bit_lut[bd_idx];
  const int max_rows_to_sum_in_32bit = max_rows_to_sum_in_32bit_lut[bd_idx];

  const __m256i v_x_off = _mm256_set1_epi16((int16_t)xoffset);
  const __m256i v_y_off = _mm256_set1_epi16((int16_t)yoffset);
  const __m256i v_round_const = _mm256_set1_epi16(4);
  const __m256i v_ones = _mm256_set1_epi16(1);
  const __m256i v_zeros = _mm256_setzero_si256();
  __m256i v_sum_16 = _mm256_setzero_si256();
  __m256i v_sum_32 = _mm256_setzero_si256();
  __m256i v_sse_32 = _mm256_setzero_si256();
  __m256i v_sse_64 = _mm256_setzero_si256();
  int num_rows_in_16bit = 0;
  int num_rows_in_32bit = 0;

  for (int c = 0; c < w; c += 16) {
    const uint16_t *src_ptr = src + c;
    const uint16_t *dst_ptr = dst + c;
    const uint16_t *sec_ptr = sec + c;
    __m256i v_prev = _mm256_setzero_si256();
    if (yoffset) {
      const __m256i v_a = _mm256_loadu_si256((const __m256i *)src_ptr);
      v_prev =
          xoffset ? highbd_bil_step_avx2(
                        v_a, _mm256_loadu_si256((const __m256i *)(src_ptr + 1)),
                        v_x_off, v_round_const, xoffset)
                  : v_a;
      src_ptr += src_stride;
    }
    for (int r = 0; r < h; r += 4) {
      highbd_filter_row_bil_avx2(src_ptr, dst_ptr, sec_ptr, v_x_off, v_y_off,
                                 v_round_const, xoffset, yoffset, has_sec,
                                 &v_prev, &v_sum_16, &v_sse_32);
      highbd_filter_row_bil_avx2(src_ptr + src_stride, dst_ptr + dst_stride,
                                 has_sec ? sec_ptr + w : NULL, v_x_off, v_y_off,
                                 v_round_const, xoffset, yoffset, has_sec,
                                 &v_prev, &v_sum_16, &v_sse_32);
      highbd_filter_row_bil_avx2(
          src_ptr + 2 * src_stride, dst_ptr + 2 * dst_stride,
          has_sec ? sec_ptr + 2 * w : NULL, v_x_off, v_y_off, v_round_const,
          xoffset, yoffset, has_sec, &v_prev, &v_sum_16, &v_sse_32);
      highbd_filter_row_bil_avx2(
          src_ptr + 3 * src_stride, dst_ptr + 3 * dst_stride,
          has_sec ? sec_ptr + 3 * w : NULL, v_x_off, v_y_off, v_round_const,
          xoffset, yoffset, has_sec, &v_prev, &v_sum_16, &v_sse_32);
      src_ptr += 4 * src_stride;
      dst_ptr += 4 * dst_stride;
      if (has_sec) sec_ptr += 4 * w;
      num_rows_in_16bit += 4;
      if (num_rows_in_16bit == max_rows_to_sum_in_16bit) {
        num_rows_in_16bit = 0;
        // Upscale 16-bit sum lanes to 32-bit before 16-bit overflow.
        v_sum_32 =
            _mm256_add_epi32(v_sum_32, _mm256_madd_epi16(v_sum_16, v_ones));
        v_sum_16 = _mm256_setzero_si256();
        num_rows_in_32bit += max_rows_to_sum_in_16bit;
        if (num_rows_in_32bit == max_rows_to_sum_in_32bit) {
          num_rows_in_32bit = 0;
          // Upscale 32-bit SSE lanes to 64-bit before 32-bit overflow.
          v_sse_64 =
              highbd_add_sse32_to_sse64_avx2(v_sse_64, v_sse_32, v_zeros);
          v_sse_32 = _mm256_setzero_si256();
        }
      }
    }
  }

  // Upscale remaining 16-bit sum and 32-bit SSE lanes and do one final
  // horizontal reduction (signed 32-bit sum holds up to 256x256 across
  // 8/10/12-bit).
  v_sum_32 = _mm256_add_epi32(v_sum_32, _mm256_madd_epi16(v_sum_16, v_ones));
  v_sse_64 = highbd_add_sse32_to_sse64_avx2(v_sse_64, v_sse_32, v_zeros);
  *sse_out = highbd_reduce_sum32_sse64_avx2(v_sum_32, v_sse_64, sum_out);
}

static AVM_FORCE_INLINE void highbd_filter_block2d_bil_xy_avx2(
    const uint16_t *src, int src_stride, int w, int h, int xoffset, int yoffset,
    const uint16_t *dst, int dst_stride, const uint16_t *sec, int has_sec,
    int bd, uint64_t *sse_out, int64_t *sum_out) {
  if (yoffset == 0) {
    highbd_filter_block2d_bil_core_avx2(src, src_stride, w, h, xoffset, 0, dst,
                                        dst_stride, sec, has_sec, bd, sse_out,
                                        sum_out);
  } else if (yoffset == 4) {
    highbd_filter_block2d_bil_core_avx2(src, src_stride, w, h, xoffset, 4, dst,
                                        dst_stride, sec, has_sec, bd, sse_out,
                                        sum_out);
  } else {
    highbd_filter_block2d_bil_core_avx2(src, src_stride, w, h, xoffset, yoffset,
                                        dst, dst_stride, sec, has_sec, bd,
                                        sse_out, sum_out);
  }
}

static AVM_FORCE_INLINE void highbd_filter_block2d_bil_avx2(
    const uint16_t *src, int src_stride, int w, int h, int xoffset, int yoffset,
    const uint16_t *dst, int dst_stride, const uint16_t *sec, int has_sec,
    int bd, uint64_t *sse_out, int64_t *sum_out) {
  switch (xoffset) {
    case 0:
      highbd_filter_block2d_bil_xy_avx2(src, src_stride, w, h, 0, yoffset, dst,
                                        dst_stride, sec, has_sec, bd, sse_out,
                                        sum_out);
      break;
    case 4:
      highbd_filter_block2d_bil_xy_avx2(src, src_stride, w, h, 4, yoffset, dst,
                                        dst_stride, sec, has_sec, bd, sse_out,
                                        sum_out);
      break;
    default:
      highbd_filter_block2d_bil_xy_avx2(src, src_stride, w, h, xoffset, yoffset,
                                        dst, dst_stride, sec, has_sec, bd,
                                        sse_out, sum_out);
      break;
  }
}

static void highbd_var_filter_block2d_bil_avx2(
    const uint16_t *src, int src_stride, int w, int h, int xoffset, int yoffset,
    const uint16_t *dst, int dst_stride, const uint16_t *sec, int bd,
    uint64_t *sse_out, int64_t *sum_out) {
  if (sec != NULL) {
    highbd_filter_block2d_bil_avx2(src, src_stride, w, h, xoffset, yoffset, dst,
                                   dst_stride, sec, 1, bd, sse_out, sum_out);
  } else {
    highbd_filter_block2d_bil_avx2(src, src_stride, w, h, xoffset, yoffset, dst,
                                   dst_stride, NULL, 0, bd, sse_out, sum_out);
  }
}

#define HIGHBD_SUBPIX_VAR_BD(BD, W, H, rshift)                             \
  uint32_t avm_highbd_##BD##_sub_pixel_variance##W##x##H##_avx2(           \
      const uint16_t *src, int src_stride, int xoffset, int yoffset,       \
      const uint16_t *dst, int dst_stride, uint32_t *sse) {                \
    uint64_t sse_long;                                                     \
    int64_t sum;                                                           \
    highbd_var_filter_block2d_bil_avx2(src, src_stride, W, H, xoffset,     \
                                       yoffset, dst, dst_stride, NULL, BD, \
                                       &sse_long, &sum);                   \
    return get_variance(sse_long, sum, BD, rshift, sse);                   \
  }                                                                        \
  uint32_t avm_highbd_##BD##_sub_pixel_avg_variance##W##x##H##_avx2(       \
      const uint16_t *src, int src_stride, int xoffset, int yoffset,       \
      const uint16_t *dst, int dst_stride, uint32_t *sse,                  \
      const uint16_t *sec) {                                               \
    uint64_t sse_long;                                                     \
    int64_t sum;                                                           \
    highbd_var_filter_block2d_bil_avx2(src, src_stride, W, H, xoffset,     \
                                       yoffset, dst, dst_stride, sec, BD,  \
                                       &sse_long, &sum);                   \
    return get_variance(sse_long, sum, BD, rshift, sse);                   \
  }

#define HIGHBD_SUBPIX_VAR(W, H, rshift)  \
  HIGHBD_SUBPIX_VAR_BD(12, W, H, rshift) \
  HIGHBD_SUBPIX_VAR_BD(10, W, H, rshift) \
  HIGHBD_SUBPIX_VAR_BD(8, W, H, rshift)

HIGHBD_SUBPIX_VAR(256, 256, 16)
HIGHBD_SUBPIX_VAR(256, 128, 15)
HIGHBD_SUBPIX_VAR(128, 256, 15)
HIGHBD_SUBPIX_VAR(128, 128, 14)
HIGHBD_SUBPIX_VAR(128, 64, 13)
HIGHBD_SUBPIX_VAR(64, 128, 13)
HIGHBD_SUBPIX_VAR(64, 64, 12)
HIGHBD_SUBPIX_VAR(64, 32, 11)
HIGHBD_SUBPIX_VAR(32, 64, 11)
HIGHBD_SUBPIX_VAR(32, 32, 10)
HIGHBD_SUBPIX_VAR(32, 16, 9)
HIGHBD_SUBPIX_VAR(16, 32, 9)
HIGHBD_SUBPIX_VAR(16, 16, 8)
HIGHBD_SUBPIX_VAR(16, 8, 7)
HIGHBD_SUBPIX_VAR(64, 16, 10)
HIGHBD_SUBPIX_VAR(16, 64, 10)
HIGHBD_SUBPIX_VAR(32, 8, 8)
HIGHBD_SUBPIX_VAR(16, 4, 6)
HIGHBD_SUBPIX_VAR(32, 4, 7)
HIGHBD_SUBPIX_VAR(64, 8, 9)
HIGHBD_SUBPIX_VAR(64, 4, 8)
#undef HIGHBD_SUBPIX_VAR
#undef HIGHBD_SUBPIX_VAR_BD

uint64_t avm_mse_4xh_16bit_highbd_avx2(uint16_t *dst, int dstride,
                                       uint16_t *src, int sstride, int h) {
  uint64_t sum = 0;
  __m128i reg0_4x16, reg1_4x16, reg2_4x16, reg3_4x16;
  __m256i src0_8x16, src1_8x16, src_16x16;
  __m256i dst0_8x16, dst1_8x16, dst_16x16;
  __m256i res0_4x64, res1_4x64, res2_4x64, res3_4x64;
  __m256i sub_result;
  const __m256i zeros = _mm256_broadcastsi128_si256(_mm_setzero_si128());
  __m256i square_result = _mm256_broadcastsi128_si256(_mm_setzero_si128());
  for (int i = 0; i < h; i += 4) {
    reg0_4x16 = _mm_loadl_epi64((__m128i const *)(&dst[(i + 0) * dstride]));
    reg1_4x16 = _mm_loadl_epi64((__m128i const *)(&dst[(i + 1) * dstride]));
    reg2_4x16 = _mm_loadl_epi64((__m128i const *)(&dst[(i + 2) * dstride]));
    reg3_4x16 = _mm_loadl_epi64((__m128i const *)(&dst[(i + 3) * dstride]));
    dst0_8x16 =
        _mm256_castsi128_si256(_mm_unpacklo_epi64(reg0_4x16, reg1_4x16));
    dst1_8x16 =
        _mm256_castsi128_si256(_mm_unpacklo_epi64(reg2_4x16, reg3_4x16));
    dst_16x16 = _mm256_permute2x128_si256(dst0_8x16, dst1_8x16, 0x20);

    reg0_4x16 = _mm_loadl_epi64((__m128i const *)(&src[(i + 0) * sstride]));
    reg1_4x16 = _mm_loadl_epi64((__m128i const *)(&src[(i + 1) * sstride]));
    reg2_4x16 = _mm_loadl_epi64((__m128i const *)(&src[(i + 2) * sstride]));
    reg3_4x16 = _mm_loadl_epi64((__m128i const *)(&src[(i + 3) * sstride]));
    src0_8x16 =
        _mm256_castsi128_si256(_mm_unpacklo_epi64(reg0_4x16, reg1_4x16));
    src1_8x16 =
        _mm256_castsi128_si256(_mm_unpacklo_epi64(reg2_4x16, reg3_4x16));
    src_16x16 = _mm256_permute2x128_si256(src0_8x16, src1_8x16, 0x20);

    sub_result = _mm256_abs_epi16(_mm256_sub_epi16(src_16x16, dst_16x16));

    src_16x16 = _mm256_unpacklo_epi16(sub_result, zeros);
    dst_16x16 = _mm256_unpackhi_epi16(sub_result, zeros);

    src_16x16 = _mm256_madd_epi16(src_16x16, src_16x16);
    dst_16x16 = _mm256_madd_epi16(dst_16x16, dst_16x16);

    res0_4x64 = _mm256_unpacklo_epi32(src_16x16, zeros);
    res1_4x64 = _mm256_unpackhi_epi32(src_16x16, zeros);
    res2_4x64 = _mm256_unpacklo_epi32(dst_16x16, zeros);
    res3_4x64 = _mm256_unpackhi_epi32(dst_16x16, zeros);

    square_result = _mm256_add_epi64(
        square_result,
        _mm256_add_epi64(
            _mm256_add_epi64(_mm256_add_epi64(res0_4x64, res1_4x64), res2_4x64),
            res3_4x64));
  }
  const __m128i sum_2x64 =
      _mm_add_epi64(_mm256_castsi256_si128(square_result),
                    _mm256_extracti128_si256(square_result, 1));
  const __m128i sum_1x64 = _mm_add_epi64(sum_2x64, _mm_srli_si128(sum_2x64, 8));
  xx_storel_64(&sum, sum_1x64);
  return sum;
}

uint64_t avm_mse_8xh_16bit_highbd_avx2(uint16_t *dst, int dstride,
                                       uint16_t *src, int sstride, int h) {
  uint64_t sum = 0;
  __m256i src0_8x16, src1_8x16, src_16x16;
  __m256i dst0_8x16, dst1_8x16, dst_16x16;
  __m256i res0_4x64, res1_4x64, res2_4x64, res3_4x64;
  __m256i sub_result;
  const __m256i zeros = _mm256_broadcastsi128_si256(_mm_setzero_si128());
  __m256i square_result = _mm256_broadcastsi128_si256(_mm_setzero_si128());

  for (int i = 0; i < h; i += 2) {
    dst0_8x16 =
        _mm256_castsi128_si256(_mm_loadu_si128((__m128i *)&dst[i * dstride]));
    dst1_8x16 = _mm256_castsi128_si256(
        _mm_loadu_si128((__m128i *)&dst[(i + 1) * dstride]));
    dst_16x16 = _mm256_permute2x128_si256(dst0_8x16, dst1_8x16, 0x20);

    src0_8x16 =
        _mm256_castsi128_si256(_mm_loadu_si128((__m128i *)&src[i * sstride]));
    src1_8x16 = _mm256_castsi128_si256(
        _mm_loadu_si128((__m128i *)&src[(i + 1) * sstride]));
    src_16x16 = _mm256_permute2x128_si256(src0_8x16, src1_8x16, 0x20);

    sub_result = _mm256_abs_epi16(_mm256_sub_epi16(src_16x16, dst_16x16));

    src_16x16 = _mm256_unpacklo_epi16(sub_result, zeros);
    dst_16x16 = _mm256_unpackhi_epi16(sub_result, zeros);

    src_16x16 = _mm256_madd_epi16(src_16x16, src_16x16);
    dst_16x16 = _mm256_madd_epi16(dst_16x16, dst_16x16);

    res0_4x64 = _mm256_unpacklo_epi32(src_16x16, zeros);
    res1_4x64 = _mm256_unpackhi_epi32(src_16x16, zeros);
    res2_4x64 = _mm256_unpacklo_epi32(dst_16x16, zeros);
    res3_4x64 = _mm256_unpackhi_epi32(dst_16x16, zeros);

    square_result = _mm256_add_epi64(
        square_result,
        _mm256_add_epi64(
            _mm256_add_epi64(_mm256_add_epi64(res0_4x64, res1_4x64), res2_4x64),
            res3_4x64));
  }

  const __m128i sum_2x64 =
      _mm_add_epi64(_mm256_castsi256_si128(square_result),
                    _mm256_extracti128_si256(square_result, 1));
  const __m128i sum_1x64 = _mm_add_epi64(sum_2x64, _mm_srli_si128(sum_2x64, 8));
  xx_storel_64(&sum, sum_1x64);
  return sum;
}

uint64_t avm_mse_wxh_16bit_highbd_avx2(uint16_t *dst, int dstride,
                                       uint16_t *src, int sstride, int w,
                                       int h) {
  assert((w == 8 || w == 4) && (h == 8 || h == 4) &&
         "w=8/4 and h=8/4 must satisfy");
  switch (w) {
    case 4: return avm_mse_4xh_16bit_highbd_avx2(dst, dstride, src, sstride, h);
    case 8: return avm_mse_8xh_16bit_highbd_avx2(dst, dstride, src, sstride, h);
    default: assert(0 && "unsupported width"); return -1;
  }
}

static AVM_FORCE_INLINE void highbd_comp_avg_pred_64(const uint16_t *src,
                                                     uint16_t *dst) {
  __m256i pred0[4], pred1[4];
  pred0[0] = _mm256_loadu_si256((const __m256i *)(src + 0 * 16));
  pred0[1] = _mm256_loadu_si256((const __m256i *)(src + 1 * 16));
  pred0[2] = _mm256_loadu_si256((const __m256i *)(src + 2 * 16));
  pred0[3] = _mm256_loadu_si256((const __m256i *)(src + 3 * 16));

  pred1[0] = _mm256_loadu_si256((const __m256i *)(dst + 0 * 16));
  pred1[1] = _mm256_loadu_si256((const __m256i *)(dst + 1 * 16));
  pred1[2] = _mm256_loadu_si256((const __m256i *)(dst + 2 * 16));
  pred1[3] = _mm256_loadu_si256((const __m256i *)(dst + 3 * 16));

  _mm256_storeu_si256((__m256i *)(dst + 0 * 16),
                      _mm256_avg_epu16(pred0[0], pred1[0]));
  _mm256_storeu_si256((__m256i *)(dst + 1 * 16),
                      _mm256_avg_epu16(pred0[1], pred1[1]));
  _mm256_storeu_si256((__m256i *)(dst + 2 * 16),
                      _mm256_avg_epu16(pred0[2], pred1[2]));
  _mm256_storeu_si256((__m256i *)(dst + 3 * 16),
                      _mm256_avg_epu16(pred0[3], pred1[3]));
}

static AVM_FORCE_INLINE void highbd_comp_avg_pred_128(const uint16_t *src,
                                                      uint16_t *dst) {
  __m256i pred0[8], pred1[8];
  pred0[0] = _mm256_loadu_si256((const __m256i *)(src + 0 * 16));
  pred0[1] = _mm256_loadu_si256((const __m256i *)(src + 1 * 16));
  pred0[2] = _mm256_loadu_si256((const __m256i *)(src + 2 * 16));
  pred0[3] = _mm256_loadu_si256((const __m256i *)(src + 3 * 16));
  pred0[4] = _mm256_loadu_si256((const __m256i *)(src + 4 * 16));
  pred0[5] = _mm256_loadu_si256((const __m256i *)(src + 5 * 16));
  pred0[6] = _mm256_loadu_si256((const __m256i *)(src + 6 * 16));
  pred0[7] = _mm256_loadu_si256((const __m256i *)(src + 7 * 16));

  pred1[0] = _mm256_loadu_si256((const __m256i *)(dst + 0 * 16));
  pred1[1] = _mm256_loadu_si256((const __m256i *)(dst + 1 * 16));
  pred1[2] = _mm256_loadu_si256((const __m256i *)(dst + 2 * 16));
  pred1[3] = _mm256_loadu_si256((const __m256i *)(dst + 3 * 16));
  pred1[4] = _mm256_loadu_si256((const __m256i *)(dst + 4 * 16));
  pred1[5] = _mm256_loadu_si256((const __m256i *)(dst + 5 * 16));
  pred1[6] = _mm256_loadu_si256((const __m256i *)(dst + 6 * 16));
  pred1[7] = _mm256_loadu_si256((const __m256i *)(dst + 7 * 16));

  _mm256_storeu_si256((__m256i *)(dst + 0 * 16),
                      _mm256_avg_epu16(pred0[0], pred1[0]));
  _mm256_storeu_si256((__m256i *)(dst + 1 * 16),
                      _mm256_avg_epu16(pred0[1], pred1[1]));
  _mm256_storeu_si256((__m256i *)(dst + 2 * 16),
                      _mm256_avg_epu16(pred0[2], pred1[2]));
  _mm256_storeu_si256((__m256i *)(dst + 3 * 16),
                      _mm256_avg_epu16(pred0[3], pred1[3]));
  _mm256_storeu_si256((__m256i *)(dst + 4 * 16),
                      _mm256_avg_epu16(pred0[4], pred1[4]));
  _mm256_storeu_si256((__m256i *)(dst + 5 * 16),
                      _mm256_avg_epu16(pred0[5], pred1[5]));
  _mm256_storeu_si256((__m256i *)(dst + 6 * 16),
                      _mm256_avg_epu16(pred0[6], pred1[6]));
  _mm256_storeu_si256((__m256i *)(dst + 7 * 16),
                      _mm256_avg_epu16(pred0[7], pred1[7]));
}

static AVM_FORCE_INLINE void highbd_comp_avg_pred_avx2(uint16_t *comp_pred,
                                                       const uint16_t *pred,
                                                       int width, int height) {
  assert(!(width * height & 15));
  int h = height;
  if (width == 4) {
    do {
      const __m256i pred0 = _mm256_loadu_si256((const __m256i *)comp_pred);
      const __m256i pred1 = _mm256_loadu_si256((const __m256i *)pred);
      _mm256_storeu_si256((__m256i *)comp_pred, _mm256_avg_epu16(pred0, pred1));
      comp_pred += 16;
      pred += 16;
      h -= 4;
    } while (h);
  } else if (width == 8) {
    do {
      __m256i pred0[2], pred1[2];
      pred0[0] = _mm256_loadu_si256((const __m256i *)comp_pred);
      pred0[1] = _mm256_loadu_si256((const __m256i *)(comp_pred + 16));
      pred1[0] = _mm256_loadu_si256((const __m256i *)pred);
      pred1[1] = _mm256_loadu_si256((const __m256i *)(pred + 16));
      _mm256_storeu_si256((__m256i *)comp_pred,
                          _mm256_avg_epu16(pred0[0], pred1[0]));
      _mm256_storeu_si256((__m256i *)(comp_pred + 16),
                          _mm256_avg_epu16(pred0[1], pred1[1]));
      comp_pred += 32;
      pred += 32;
      h -= 4;
    } while (h);
  } else if (width == 16) {
    do {
      __m256i pred0[2], pred1[2];
      pred0[0] = _mm256_loadu_si256((const __m256i *)comp_pred);
      pred0[1] = _mm256_loadu_si256((const __m256i *)(comp_pred + 16));
      pred1[0] = _mm256_loadu_si256((const __m256i *)pred);
      pred1[1] = _mm256_loadu_si256((const __m256i *)(pred + 16));
      _mm256_storeu_si256((__m256i *)comp_pred,
                          _mm256_avg_epu16(pred0[0], pred1[0]));
      _mm256_storeu_si256((__m256i *)(comp_pred + 16),
                          _mm256_avg_epu16(pred0[1], pred1[1]));
      comp_pred += 32;
      pred += 32;
      h -= 2;
    } while (h);
  } else if (width == 32) {
    do {
      __m256i pred0[4], pred1[4];
      pred0[0] = _mm256_loadu_si256((const __m256i *)comp_pred);
      pred0[1] = _mm256_loadu_si256((const __m256i *)(comp_pred + 16));
      pred0[2] = _mm256_loadu_si256((const __m256i *)(comp_pred + 32));
      pred0[3] = _mm256_loadu_si256((const __m256i *)(comp_pred + 48));
      pred1[0] = _mm256_loadu_si256((const __m256i *)pred);
      pred1[1] = _mm256_loadu_si256((const __m256i *)(pred + 16));
      pred1[2] = _mm256_loadu_si256((const __m256i *)(pred + 32));
      pred1[3] = _mm256_loadu_si256((const __m256i *)(pred + 48));
      _mm256_storeu_si256((__m256i *)comp_pred,
                          _mm256_avg_epu16(pred0[0], pred1[0]));
      _mm256_storeu_si256((__m256i *)(comp_pred + 16),
                          _mm256_avg_epu16(pred0[1], pred1[1]));
      _mm256_storeu_si256((__m256i *)(comp_pred + 32),
                          _mm256_avg_epu16(pred0[2], pred1[2]));
      _mm256_storeu_si256((__m256i *)(comp_pred + 48),
                          _mm256_avg_epu16(pred0[3], pred1[3]));
      comp_pred += 64;
      pred += 64;
      h -= 2;
    } while (h);
  } else if (width == 64) {
    do {
      highbd_comp_avg_pred_64(pred, comp_pred);
      comp_pred += 64;
      pred += 64;
      highbd_comp_avg_pred_64(pred, comp_pred);
      comp_pred += 64;
      pred += 64;
      h -= 2;
    } while (h);
  } else if (width == 128) {
    do {
      highbd_comp_avg_pred_128(pred, comp_pred);
      comp_pred += 128;
      pred += 128;
      highbd_comp_avg_pred_128(pred, comp_pred);
      comp_pred += 128;
      pred += 128;
      h -= 2;
    } while (h);
  } else if (width == 256) {
    do {
      highbd_comp_avg_pred_128(pred, comp_pred);
      highbd_comp_avg_pred_128(pred + 128, comp_pred + 128);
      comp_pred += 256;
      pred += 256;
      highbd_comp_avg_pred_128(pred, comp_pred);
      highbd_comp_avg_pred_128(pred + 128, comp_pred + 128);
      comp_pred += 256;
      pred += 256;
      h -= 2;
    } while (h);
  }
}

void avm_highbd_comp_avg_upsampled_pred_avx2(
    MACROBLOCKD *xd, const struct AV2Common *const cm, int mi_row, int mi_col,
    const MV *const mv, uint16_t *comp_pred16, const uint16_t *pred, int width,
    int height, int subpel_x_q3, int subpel_y_q3, const uint16_t *ref,
    int ref_stride, int bd, int subpel_search, int is_scaled_ref) {
  avm_highbd_upsampled_pred(xd, cm, mi_row, mi_col, mv, comp_pred16, width,
                            height, subpel_x_q3, subpel_y_q3, ref, ref_stride,
                            bd, subpel_search, is_scaled_ref);
  highbd_comp_avg_pred_avx2(comp_pred16, pred, width, height);
}
