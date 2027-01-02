#include <stdint.h>
#include <string.h>
#include <moonbit.h>
#include "stub_abi.h"

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <cpuid.h>
#include <immintrin.h>
#include <stdatomic.h>

#define MBT_X86_CAP_SSE42 (1u << 0)
#define MBT_X86_CAP_AVX2  (1u << 1)
#define MBT_X86_CAP_FMA   (1u << 2)
#define MBT_X86_CAP_INIT  (1u << 31)

static _Atomic uint32_t g_mbt_x86_caps = 0u;

static inline uint32_t mbt_simd_x86_caps(void) {
  uint32_t cached = atomic_load_explicit(&g_mbt_x86_caps, memory_order_acquire);
  if (cached != 0u) return cached & ~MBT_X86_CAP_INIT;

  uint32_t caps = 0u;
  unsigned int max_leaf = __get_cpuid_max(0u, NULL);
  if (max_leaf >= 1u) {
    unsigned int eax = 0u, ebx = 0u, ecx = 0u, edx = 0u;
    __cpuid(1u, eax, ebx, ecx, edx);
    if ((ecx & (1u << 20)) != 0u) caps |= MBT_X86_CAP_SSE42;
    // Check OSXSAVE (ECX bit 27) and AVX (ECX bit 28) before executing XGETBV.
    if ((ecx & (1u << 27)) != 0u && (ecx & (1u << 28)) != 0u) {
      unsigned int xlo = 0u, xhi = 0u;
      __asm__ __volatile__("xgetbv" : "=a"(xlo), "=d"(xhi) : "c"(0u));
      if ((xlo & 0x6u) == 0x6u) {
        if ((ecx & (1u << 12)) != 0u) caps |= MBT_X86_CAP_FMA;
        if (max_leaf >= 7u) {
          unsigned int e7a = 0u, e7b = 0u, e7c = 0u, e7d = 0u;
          __cpuid_count(7u, 0u, e7a, e7b, e7c, e7d);
          if ((e7b & (1u << 5)) != 0u) caps |= MBT_X86_CAP_AVX2;
        }
      }
    }
  }
  atomic_store_explicit(&g_mbt_x86_caps, caps | MBT_X86_CAP_INIT, memory_order_release);
  return caps;
}

__attribute__((target("avx2")))
static void mbt_simd_avx2_swap_rb_kernel(uint8_t *dst, const uint8_t *src, int32_t n) {
  if (n <= 0) return;
  const __m256i idx = _mm256_setr_epi8(
    2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15,
    2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15
  );
  int32_t i = 0;
  for (; n - i >= 32; i += 32) {
    __m256i v = _mm256_loadu_si256((const __m256i *)(src + i));
    _mm256_storeu_si256((__m256i *)(dst + i), _mm256_shuffle_epi8(v, idx));
  }
  for (; n - i >= 4; i += 4) {
    uint8_t r = src[i], g = src[i + 1], b = src[i + 2], a = src[i + 3];
    dst[i] = b; dst[i + 1] = g; dst[i + 2] = r; dst[i + 3] = a;
  }
  for (; i < n; i++) dst[i] = src[i];
}

__attribute__((target("avx2")))
static void mbt_simd_avx2_lerp_u8_kernel(
  uint8_t *dst, const uint8_t *a, const uint8_t *b, int32_t n, uint8_t t_u8
) {
  if (n <= 0) return;
  int t = (int)t_u8;
  int inv = 255 - t;
  __m256i vt = _mm256_set1_epi16((int16_t)t);
  __m256i vinv = _mm256_set1_epi16((int16_t)inv);
  __m256i vhalf = _mm256_set1_epi16(128);
  __m256i zero = _mm256_setzero_si256();
  int32_t i = 0;
  for (; n - i >= 32; i += 32) {
    __m256i va = _mm256_loadu_si256((const __m256i *)(a + i));
    __m256i vb = _mm256_loadu_si256((const __m256i *)(b + i));
    __m256i alo = _mm256_unpacklo_epi8(va, zero);
    __m256i ahi = _mm256_unpackhi_epi8(va, zero);
    __m256i blo = _mm256_unpacklo_epi8(vb, zero);
    __m256i bhi = _mm256_unpackhi_epi8(vb, zero);
    __m256i lo = _mm256_srli_epi16(_mm256_add_epi16(_mm256_add_epi16(_mm256_mullo_epi16(alo, vinv), _mm256_mullo_epi16(blo, vt)), vhalf), 8);
    __m256i hi = _mm256_srli_epi16(_mm256_add_epi16(_mm256_add_epi16(_mm256_mullo_epi16(ahi, vinv), _mm256_mullo_epi16(bhi, vt)), vhalf), 8);
    _mm256_storeu_si256((__m256i *)(dst + i), _mm256_packus_epi16(lo, hi));
  }
  for (; i < n; i++) {
    dst[i] = (uint8_t)(((int)a[i] * inv + (int)b[i] * t + 128) >> 8);
  }
}

__attribute__((target("avx2,fma")))
static float mbt_simd_avx2_dot_f32_kernel(const uint8_t *a_bytes, const uint8_t *b_bytes, int32_t n) {
  if (n <= 0) return 0.0f;
  __m256 acc0 = _mm256_setzero_ps();
  __m256 acc1 = _mm256_setzero_ps();
  __m256 acc2 = _mm256_setzero_ps();
  __m256 acc3 = _mm256_setzero_ps();
  int32_t i = 0;
  for (; n - i >= 32; i += 32) {
    const float *ap = (const float *)(a_bytes + (size_t)i * 4);
    const float *bp = (const float *)(b_bytes + (size_t)i * 4);
    acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(ap), _mm256_loadu_ps(bp), acc0);
    acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(ap + 8), _mm256_loadu_ps(bp + 8), acc1);
    acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(ap + 16), _mm256_loadu_ps(bp + 16), acc2);
    acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(ap + 24), _mm256_loadu_ps(bp + 24), acc3);
  }
  __m256 acc = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
  for (; n - i >= 8; i += 8) {
    __m256 va = _mm256_loadu_ps((const float *)(a_bytes + (size_t)i * 4));
    __m256 vb = _mm256_loadu_ps((const float *)(b_bytes + (size_t)i * 4));
    acc = _mm256_fmadd_ps(va, vb, acc);
  }
  __m128 s = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
  for (; n - i >= 4; i += 4) {
    __m128 va = _mm_loadu_ps((const float *)(a_bytes + (size_t)i * 4));
    __m128 vb = _mm_loadu_ps((const float *)(b_bytes + (size_t)i * 4));
    s = _mm_fmadd_ps(va, vb, s);
  }
  s = _mm_add_ps(s, _mm_movehl_ps(s, s));
  s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
  float sum = _mm_cvtss_f32(s);
  for (; i < n; i++) {
    float fa, fb;
    memcpy(&fa, a_bytes + (size_t)i * 4, 4);
    memcpy(&fb, b_bytes + (size_t)i * 4, 4);
    sum += fa * fb;
  }
  return sum;
}

__attribute__((target("avx2,fma")))
static double mbt_simd_avx2_dot_f64_kernel(const uint8_t *a_bytes, const uint8_t *b_bytes, int32_t n) {
  if (n <= 0) return 0.0;
  __m256d acc0 = _mm256_setzero_pd();
  __m256d acc1 = _mm256_setzero_pd();
  int32_t i = 0;
  for (; n - i >= 8; i += 8) {
    const double *ap = (const double *)(a_bytes + (size_t)i * 8);
    const double *bp = (const double *)(b_bytes + (size_t)i * 8);
    acc0 = _mm256_fmadd_pd(_mm256_loadu_pd(ap), _mm256_loadu_pd(bp), acc0);
    acc1 = _mm256_fmadd_pd(_mm256_loadu_pd(ap + 4), _mm256_loadu_pd(bp + 4), acc1);
  }
  __m256d acc = _mm256_add_pd(acc0, acc1);
  for (; n - i >= 4; i += 4) {
    const double *ap = (const double *)(a_bytes + (size_t)i * 8);
    const double *bp = (const double *)(b_bytes + (size_t)i * 8);
    acc = _mm256_fmadd_pd(_mm256_loadu_pd(ap), _mm256_loadu_pd(bp), acc);
  }
  __m128d s = _mm_add_pd(_mm256_castpd256_pd128(acc), _mm256_extractf128_pd(acc, 1));
  s = _mm_add_sd(s, _mm_unpackhi_pd(s, s));
  double sum = _mm_cvtsd_f64(s);
  for (; i < n; i++) {
    double da, db;
    memcpy(&da, a_bytes + (size_t)i * 8, 8);
    memcpy(&db, b_bytes + (size_t)i * 8, 8);
    sum += da * db;
  }
  return sum;
}

__attribute__((target("avx2")))
static int32_t mbt_simd_avx2_find_byte_kernel(const uint8_t *data, int32_t start, int32_t end, uint8_t needle) {
  if (start < 0 || start >= end) return -1;
  __m256i target = _mm256_set1_epi8((char)needle);
  int32_t i = start;
  for (; end - i >= 32; i += 32) {
    __m256i v = _mm256_loadu_si256((const __m256i *)(data + i));
    uint32_t mask = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, target));
    if (mask != 0u) return i + (int32_t)__builtin_ctz(mask);
  }
  if (end - i >= 16) {
    __m128i v = _mm_loadu_si128((const __m128i *)(data + i));
    uint32_t mask = (uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(v, _mm256_castsi256_si128(target)));
    if (mask != 0u) return i + (int32_t)__builtin_ctz(mask);
    i += 16;
  }
  for (; i < end; i++) {
    if (data[i] == needle) return i;
  }
  return -1;
}

__attribute__((target("avx2")))
static int32_t mbt_simd_avx2_count_byte_kernel(const uint8_t *data, int32_t start, int32_t end, uint8_t needle) {
  if (start < 0 || start >= end) return 0;
  __m256i target = _mm256_set1_epi8((char)needle);
  int32_t count = 0;
  int32_t i = start;
  for (; end - i >= 32; i += 32) {
    __m256i v = _mm256_loadu_si256((const __m256i *)(data + i));
    uint32_t mask = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, target));
    count += __builtin_popcount(mask);
  }
  if (end - i >= 16) {
    __m128i v = _mm_loadu_si128((const __m128i *)(data + i));
    uint32_t mask = (uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(v, _mm256_castsi256_si128(target)));
    count += __builtin_popcount(mask);
    i += 16;
  }
  for (; i < end; i++) {
    if (data[i] == needle) count++;
  }
  return count;
}

__attribute__((target("avx2")))
static int32_t mbt_simd_avx2_is_ascii_kernel(const uint8_t *data, int32_t start, int32_t end) {
  if (start < 0 || start >= end) return 1;
  int32_t i = start;
  for (; end - i >= 32; i += 32) {
    __m256i v = _mm256_loadu_si256((const __m256i *)(data + i));
    if (_mm256_movemask_epi8(v) != 0) return 0;
  }
  if (end - i >= 16) {
    __m128i v = _mm_loadu_si128((const __m128i *)(data + i));
    if (_mm_movemask_epi8(v) != 0) return 0;
    i += 16;
  }
  for (; i < end; i++) {
    if ((data[i] & 0x80u) != 0u) return 0;
  }
  return 1;
}

__attribute__((target("avx2")))
static int32_t mbt_simd_avx2_memeq_kernel(const uint8_t *a, const uint8_t *b, int32_t n) {
  int32_t i = 0;
  for (; n - i >= 32; i += 32) {
    __m256i va = _mm256_loadu_si256((const __m256i *)(a + i));
    __m256i vb = _mm256_loadu_si256((const __m256i *)(b + i));
    if ((uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(va, vb)) != 0xFFFFFFFFu) return 0;
  }
  if (n - i >= 16) {
    __m128i va = _mm_loadu_si128((const __m128i *)(a + i));
    __m128i vb = _mm_loadu_si128((const __m128i *)(b + i));
    if ((uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(va, vb)) != 0xFFFFu) return 0;
    i += 16;
  }
  if (n - i > 0) return memcmp(a + i, b + i, (size_t)(n - i)) == 0 ? 1 : 0;
  return 1;
}

__attribute__((target("avx2")))
static void mbt_simd_avx2_xor_kernel(uint8_t *dst, const uint8_t *src, int32_t n) {
  int32_t i = 0;
  for (; n - i >= 32; i += 32) {
    __m256i va = _mm256_loadu_si256((const __m256i *)(dst + i));
    __m256i vb = _mm256_loadu_si256((const __m256i *)(src + i));
    _mm256_storeu_si256((__m256i *)(dst + i), _mm256_xor_si256(va, vb));
  }
  if (n - i >= 16) {
    __m128i va = _mm_loadu_si128((const __m128i *)(dst + i));
    __m128i vb = _mm_loadu_si128((const __m128i *)(src + i));
    _mm_storeu_si128((__m128i *)(dst + i), _mm_xor_si128(va, vb));
    i += 16;
  }
  for (; i < n; i++) dst[i] ^= src[i];
}

__attribute__((target("avx2")))
static void mbt_simd_avx2_blend_u8_256_kernel(
  uint8_t *dst, const uint8_t *a, const uint8_t *b, int32_t n, int32_t alpha_256
) {
  if (n <= 0) return;
  int32_t alpha = alpha_256 < 0 ? 0 : (alpha_256 > 256 ? 256 : alpha_256);
  if (alpha == 0) {
    memmove(dst, a, (size_t)n);
    return;
  }
  if (alpha == 256) {
    memmove(dst, b, (size_t)n);
    return;
  }
  int32_t inv = 256 - alpha;
  __m256i va = _mm256_set1_epi16((int16_t)alpha);
  __m256i vi = _mm256_set1_epi16((int16_t)inv);
  __m256i zero = _mm256_setzero_si256();
  int32_t i = 0;
  for (; n - i >= 32; i += 32) {
    __m256i pa = _mm256_loadu_si256((const __m256i *)(a + i));
    __m256i pb = _mm256_loadu_si256((const __m256i *)(b + i));
    __m256i alo = _mm256_unpacklo_epi8(pa, zero);
    __m256i ahi = _mm256_unpackhi_epi8(pa, zero);
    __m256i blo = _mm256_unpacklo_epi8(pb, zero);
    __m256i bhi = _mm256_unpackhi_epi8(pb, zero);
    __m256i lo = _mm256_srli_epi16(
      _mm256_add_epi16(_mm256_mullo_epi16(alo, vi), _mm256_mullo_epi16(blo, va)), 8
    );
    __m256i hi = _mm256_srli_epi16(
      _mm256_add_epi16(_mm256_mullo_epi16(ahi, vi), _mm256_mullo_epi16(bhi, va)), 8
    );
    _mm256_storeu_si256((__m256i *)(dst + i), _mm256_packus_epi16(lo, hi));
  }
  for (; i < n; i++) {
    dst[i] = (uint8_t)(((int)a[i] * inv + (int)b[i] * alpha) >> 8);
  }
}

__attribute__((target("avx2")))
static void mbt_simd_avx2_premul_src_over_kernel(
  uint8_t *dst, const uint8_t *src, int32_t n
) {
  if (n <= 0) return;
  const __m256i alpha_idx = _mm256_setr_epi8(
    3, 3, 3, 3, 7, 7, 7, 7, 11, 11, 11, 11, 15, 15, 15, 15,
    3, 3, 3, 3, 7, 7, 7, 7, 11, 11, 11, 11, 15, 15, 15, 15
  );
  const __m256i ff = _mm256_set1_epi8((char)0xFF);
  const __m256i half = _mm256_set1_epi16(128);
  const __m256i zero = _mm256_setzero_si256();
  int32_t i = 0;
  for (; n - i >= 32; i += 32) {
    __m256i d = _mm256_loadu_si256((const __m256i *)(dst + i));
    __m256i s = _mm256_loadu_si256((const __m256i *)(src + i));
    __m256i a = _mm256_shuffle_epi8(s, alpha_idx);
    __m256i inv = _mm256_sub_epi8(ff, a);
    __m256i d_lo = _mm256_unpacklo_epi8(d, zero);
    __m256i d_hi = _mm256_unpackhi_epi8(d, zero);
    __m256i inv_lo = _mm256_unpacklo_epi8(inv, zero);
    __m256i inv_hi = _mm256_unpackhi_epi8(inv, zero);
    __m256i t_lo = _mm256_add_epi16(_mm256_mullo_epi16(d_lo, inv_lo), half);
    __m256i t_hi = _mm256_add_epi16(_mm256_mullo_epi16(d_hi, inv_hi), half);
    __m256i sc_lo = _mm256_srli_epi16(_mm256_add_epi16(t_lo, _mm256_srli_epi16(t_lo, 8)), 8);
    __m256i sc_hi = _mm256_srli_epi16(_mm256_add_epi16(t_hi, _mm256_srli_epi16(t_hi, 8)), 8);
    __m256i out = _mm256_adds_epu8(s, _mm256_packus_epi16(sc_lo, sc_hi));
    _mm256_storeu_si256((__m256i *)(dst + i), out);
  }
  for (; n - i >= 4; i += 4) {
    int sai = (int)src[i + 3];
    if (sai == 0) continue;
    if (sai >= 255) {
      dst[i] = src[i];
      dst[i + 1] = src[i + 1];
      dst[i + 2] = src[i + 2];
      dst[i + 3] = src[i + 3];
    } else {
      int inv = 255 - sai;
      for (int c = 0; c < 4; c++) {
        int v = (int)src[i + c] + ((int)dst[i + c] * inv + 127) / 255;
        dst[i + c] = (uint8_t)(v > 255 ? 255 : v);
      }
    }
  }
}
#endif

MOONBIT_FFI_EXPORT int32_t mbt_simd_detect_level(void) {
#if defined(__aarch64__) || defined(__ARM_NEON)
  return 2; // Neon
#elif defined(__x86_64__) || defined(_M_X64)
#if defined(__GNUC__) || defined(__clang__)
  uint32_t caps = mbt_simd_x86_caps();
  if ((caps & MBT_X86_CAP_AVX2) != 0u) return 5; // Avx2
  if ((caps & MBT_X86_CAP_SSE42) != 0u) return 4; // Sse42
#endif
  return 3; // Sse2
#else
  return 0; // Scalar
#endif
}

MOONBIT_FFI_EXPORT int32_t mbt_simd_avx2_swap_rb_rgba8(uint8_t *dst, uint8_t *src, int32_t n) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
  if ((mbt_simd_x86_caps() & MBT_X86_CAP_AVX2) != 0u) {
    mbt_simd_avx2_swap_rb_kernel(dst, src, n);
    return 1;
  }
#else
  (void)dst; (void)src; (void)n;
#endif
  return 0;
}

MOONBIT_FFI_EXPORT int32_t mbt_simd_avx2_lerp_u8(
  uint8_t *dst, uint8_t *a, uint8_t *b, int32_t n, uint8_t t_u8
) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
  if ((mbt_simd_x86_caps() & MBT_X86_CAP_AVX2) != 0u) {
    mbt_simd_avx2_lerp_u8_kernel(dst, a, b, n, t_u8);
    return 1;
  }
#else
  (void)dst; (void)a; (void)b; (void)n; (void)t_u8;
#endif
  return 0;
}

MOONBIT_FFI_EXPORT int32_t mbt_simd_avx2_dot_f32_bytes(
  uint8_t *a, uint8_t *b, int32_t n, float *out
) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
  uint32_t caps = mbt_simd_x86_caps();
  if ((caps & (MBT_X86_CAP_AVX2 | MBT_X86_CAP_FMA)) == (MBT_X86_CAP_AVX2 | MBT_X86_CAP_FMA)) {
    *out = mbt_simd_avx2_dot_f32_kernel(a, b, n);
    return 1;
  }
#else
  (void)a; (void)b; (void)n; (void)out;
#endif
  return 0;
}

MOONBIT_FFI_EXPORT int32_t mbt_simd_avx2_blend_u8_256(
  uint8_t *dst, uint8_t *a, uint8_t *b, int32_t n, int32_t alpha_256
) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
  if ((mbt_simd_x86_caps() & MBT_X86_CAP_AVX2) != 0u) {
    mbt_simd_avx2_blend_u8_256_kernel(dst, a, b, n, alpha_256);
    return 1;
  }
#else
  (void)dst; (void)a; (void)b; (void)n; (void)alpha_256;
#endif
  return 0;
}

MOONBIT_FFI_EXPORT int32_t mbt_simd_avx2_premul_src_over_rgba8(
  uint8_t *dst, uint8_t *src, int32_t n
) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
  if ((mbt_simd_x86_caps() & MBT_X86_CAP_AVX2) != 0u) {
    mbt_simd_avx2_premul_src_over_kernel(dst, src, n);
    return 1;
  }
#else
  (void)dst; (void)src; (void)n;
#endif
  return 0;
}

MOONBIT_FFI_EXPORT int32_t mbt_simd_avx2_find_byte_bytes(
  mbt_borrowed_bytes_t data, int32_t start, int32_t end, uint8_t needle, int32_t *out
) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
  if ((mbt_simd_x86_caps() & MBT_X86_CAP_AVX2) != 0u) {
    *out = mbt_simd_avx2_find_byte_kernel(data, start, end, needle);
    return 1;
  }
#else
  (void)data; (void)start; (void)end; (void)needle; (void)out;
#endif
  return 0;
}

MOONBIT_FFI_EXPORT int32_t mbt_simd_avx2_count_byte_bytes(
  mbt_borrowed_bytes_t data, int32_t start, int32_t end, uint8_t needle, int32_t *out
) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
  if ((mbt_simd_x86_caps() & MBT_X86_CAP_AVX2) != 0u) {
    *out = mbt_simd_avx2_count_byte_kernel(data, start, end, needle);
    return 1;
  }
#else
  (void)data; (void)start; (void)end; (void)needle; (void)out;
#endif
  return 0;
}

MOONBIT_FFI_EXPORT int32_t mbt_simd_avx2_is_ascii_bytes(
  mbt_borrowed_bytes_t data, int32_t start, int32_t end, int32_t *out
) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
  if ((mbt_simd_x86_caps() & MBT_X86_CAP_AVX2) != 0u) {
    *out = mbt_simd_avx2_is_ascii_kernel(data, start, end);
    return 1;
  }
#else
  (void)data; (void)start; (void)end; (void)out;
#endif
  return 0;
}

MOONBIT_FFI_EXPORT int32_t mbt_simd_avx2_memeq_bytes(
  mbt_borrowed_bytes_t a, int32_t a_off, mbt_borrowed_bytes_t b, int32_t b_off, int32_t n, int32_t *out
) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
  if ((mbt_simd_x86_caps() & MBT_X86_CAP_AVX2) != 0u) {
    if (a_off < 0 || b_off < 0) return 0;
    *out = n <= 0 ? 1 : mbt_simd_avx2_memeq_kernel(a + a_off, b + b_off, n);
    return 1;
  }
#else
  (void)a; (void)a_off; (void)b; (void)b_off; (void)n; (void)out;
#endif
  return 0;
}

MOONBIT_FFI_EXPORT int32_t mbt_simd_avx2_xor_u8_in_place(
  uint8_t *dst, uint8_t *src, int32_t n
) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
  if ((mbt_simd_x86_caps() & MBT_X86_CAP_AVX2) != 0u) {
    if (n > 0) mbt_simd_avx2_xor_kernel(dst, src, n);
    return 1;
  }
#else
  (void)dst; (void)src; (void)n;
#endif
  return 0;
}

MOONBIT_FFI_EXPORT int32_t mbt_simd_avx2_dot_f64_bytes(
  uint8_t *a, uint8_t *b, int32_t n, double *out
) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
  uint32_t caps = mbt_simd_x86_caps();
  if ((caps & (MBT_X86_CAP_AVX2 | MBT_X86_CAP_FMA)) == (MBT_X86_CAP_AVX2 | MBT_X86_CAP_FMA)) {
    *out = mbt_simd_avx2_dot_f64_kernel(a, b, n);
    return 1;
  }
#else
  (void)a; (void)b; (void)n; (void)out;
#endif
  return 0;
}
