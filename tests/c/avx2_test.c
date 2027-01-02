#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <cpuid.h>
#endif

extern int32_t mbt_simd_detect_level(void);
extern int32_t mbt_simd_avx2_swap_rb_rgba8(uint8_t *dst, const uint8_t *src, int32_t n);
extern int32_t mbt_simd_avx2_lerp_u8(uint8_t *dst, const uint8_t *a, const uint8_t *b, int32_t n, uint8_t t_u8);
extern int32_t mbt_simd_avx2_dot_f32_bytes(const uint8_t *a, const uint8_t *b, int32_t n, float *out);
extern int32_t mbt_simd_avx2_blend_u8_256(uint8_t *dst, const uint8_t *a, const uint8_t *b, int32_t n, int32_t alpha_256);
extern int32_t mbt_simd_avx2_premul_src_over_rgba8(uint8_t *dst, const uint8_t *src, int32_t n);
extern int32_t mbt_simd_avx2_find_byte_bytes(const uint8_t *data, int32_t start, int32_t end, uint8_t needle, int32_t *out);
extern int32_t mbt_simd_avx2_count_byte_bytes(const uint8_t *data, int32_t start, int32_t end, uint8_t needle, int32_t *out);
extern int32_t mbt_simd_avx2_is_ascii_bytes(const uint8_t *data, int32_t start, int32_t end, int32_t *out);
extern int32_t mbt_simd_avx2_memeq_bytes(const uint8_t *a, int32_t a_off, const uint8_t *b, int32_t b_off, int32_t n, int32_t *out);
extern int32_t mbt_simd_avx2_xor_u8_in_place(uint8_t *dst, const uint8_t *src, int32_t n);
extern int32_t mbt_simd_avx2_dot_f64_bytes(const uint8_t *a, const uint8_t *b, int32_t n, double *out);

static void check(int cond, const char *msg) {
  if (!cond) {
    fprintf(stderr, "FAIL: %s\n", msg);
    exit(1);
  }
}

int main(void) {
  int32_t lvl = mbt_simd_detect_level();
  check(lvl >= 0 && lvl <= 5, "detect_level in [0, 5]");

  const int32_t lengths[] = { 0, 1, 3, 4, 15, 16, 31, 32, 33, 137 };
  const int n_lens = (int)(sizeof(lengths) / sizeof(lengths[0]));

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
  int has_avx2 = 0;
  int has_fma = 0;
  unsigned int max_leaf = __get_cpuid_max(0u, NULL);
  if (max_leaf >= 1u) {
    unsigned int eax = 0u, ebx = 0u, ecx = 0u, edx = 0u;
    __cpuid(1u, eax, ebx, ecx, edx);
    if ((ecx & (1u << 27)) != 0u && (ecx & (1u << 28)) != 0u) {
      unsigned int xlo = 0u, xhi = 0u;
      __asm__ __volatile__("xgetbv" : "=a"(xlo), "=d"(xhi) : "c"(0u));
      if ((xlo & 0x6u) == 0x6u) {
        has_fma = (ecx & (1u << 12)) != 0u;
        if (max_leaf >= 7u) {
          unsigned int e7a = 0u, e7b = 0u, e7c = 0u, e7d = 0u;
          __cpuid_count(7u, 0u, e7a, e7b, e7c, e7d);
          has_avx2 = (e7b & (1u << 5)) != 0u;
        }
      }
    }
  }
#else
  int has_avx2 = 0;
  int has_fma = 0;
#endif

  for (int li = 0; li < n_lens; li++) {
    int32_t n = lengths[li];
    size_t alloc_n = n > 0 ? (size_t)n : 1;
    uint8_t *a = (uint8_t *)malloc(alloc_n);
    uint8_t *b = (uint8_t *)malloc(alloc_n);
    uint8_t *dst = (uint8_t *)malloc(alloc_n);
    uint8_t *ref = (uint8_t *)malloc(alloc_n);
    check(a && b && dst && ref, "alloc");
    for (int32_t i = 0; i < n; i++) {
      a[i] = (uint8_t)((i * 3 + 7) & 0xFF);
      b[i] = (uint8_t)((i * 5 + 13) & 0xFF);
      dst[i] = a[i];
    }

    int32_t r_swap = mbt_simd_avx2_swap_rb_rgba8(dst, a, n);
    check(r_swap == (has_avx2 ? 1 : 0), "swap_rb dispatch");
    if (r_swap) {
      int32_t i = 0;
      for (; i + 4 <= n; i += 4) {
        check(dst[i] == a[i + 2] && dst[i + 1] == a[i + 1] && dst[i + 2] == a[i] && dst[i + 3] == a[i + 3], "swap_rb parity");
      }
      for (; i < n; i++) check(dst[i] == a[i], "swap_rb tail");
      // In-place swap twice restores original
      check(mbt_simd_avx2_swap_rb_rgba8(dst, dst, n) == 1, "swap_rb in-place");
      check(n == 0 || memcmp(dst, a, (size_t)n) == 0, "swap_rb roundtrip");
    }

    int32_t r_lerp = mbt_simd_avx2_lerp_u8(dst, a, b, n, 128);
    check(r_lerp == (has_avx2 ? 1 : 0), "lerp_u8 dispatch");
    if (r_lerp) {
      for (int32_t i = 0; i < n; i++) {
        uint8_t exp = (uint8_t)(((int)a[i] * 127 + (int)b[i] * 128 + 128) >> 8);
        check(dst[i] == exp, "lerp_u8 parity");
      }
    }

    const int32_t alphas[] = { -5, 0, 93, 256, 300 };
    for (int ai = 0; ai < 5; ai++) {
      int32_t al = alphas[ai];
      int32_t cl = al < 0 ? 0 : (al > 256 ? 256 : al);
      int32_t r_bl = mbt_simd_avx2_blend_u8_256(dst, a, b, n, al);
      check(r_bl == (has_avx2 ? 1 : 0), "blend_u8_256 dispatch");
      if (r_bl) {
        for (int32_t i = 0; i < n; i++) {
          uint8_t exp = (uint8_t)(((int)a[i] * (256 - cl) + (int)b[i] * cl) >> 8);
          check(dst[i] == exp, "blend_u8_256 parity");
        }
      }
    }

    if (n > 0) memcpy(dst, a, (size_t)n);
    int32_t r_pm = mbt_simd_avx2_premul_src_over_rgba8(dst, b, n);
    check(r_pm == (has_avx2 ? 1 : 0), "premul_src_over dispatch");
    if (r_pm) {
      for (int32_t i = 0; i + 4 <= n; i += 4) {
        int sai = (int)b[i + 3];
        int inv = 255 - sai;
        for (int c = 0; c < 4; c++) {
          int v = (int)b[i + c] + ((int)a[i + c] * inv + 127) / 255;
          uint8_t exp = (uint8_t)(v > 255 ? 255 : v);
          check(dst[i + c] == exp, "premul_src_over parity");
        }
      }
    }

    free(a); free(b); free(dst); free(ref);
  }

  // Dot product check across odd & unaligned lengths
  const int32_t flens[] = { 0, 1, 7, 8, 9, 37 };
  for (int li = 0; li < 6; li++) {
    int32_t n = flens[li];
    size_t bytes = n > 0 ? (size_t)n * 4 : 4;
    uint8_t *fa = (uint8_t *)malloc(bytes);
    uint8_t *fb = (uint8_t *)malloc(bytes);
    float expected = 0.0f;
    for (int32_t i = 0; i < n; i++) {
      float va = (float)(i + 1) * 0.25f;
      float vb = (float)(n - i) * 0.5f;
      memcpy(fa + (size_t)i * 4, &va, 4);
      memcpy(fb + (size_t)i * 4, &vb, 4);
      expected += va * vb;
    }
    float out = -1.0f;
    int32_t r_dot = mbt_simd_avx2_dot_f32_bytes(fa, fb, n, &out);
    check(r_dot == ((has_avx2 && has_fma) ? 1 : 0), "dot_f32 dispatch");
    if (r_dot) {
      check(fabsf(out - expected) < 1e-3f, "dot_f32 parity");
    }
    free(fa); free(fb);
  }

  // Exhaustive 256 x 256 premul_src_over_rgba8 parity on AVX2
  if (has_avx2) {
    uint8_t dst[4 * 256];
    uint8_t src[4 * 256];
    for (int sa = 0; sa < 256; sa++) {
      int inv = 255 - sa;
      for (int d = 0; d < 256; d++) {
        dst[d * 4 + 0] = (uint8_t)d;
        dst[d * 4 + 1] = (uint8_t)d;
        dst[d * 4 + 2] = (uint8_t)d;
        dst[d * 4 + 3] = (uint8_t)d;
        src[d * 4 + 0] = 17;
        src[d * 4 + 1] = 63;
        src[d * 4 + 2] = 129;
        src[d * 4 + 3] = (uint8_t)sa;
      }
      check(mbt_simd_avx2_premul_src_over_rgba8(dst, src, 4 * 256) == 1, "avx2 exhaustive");
      for (int d = 0; d < 256; d++) {
        for (int c = 0; c < 4; c++) {
          int v = (int)src[d * 4 + c] + (d * inv + 127) / 255;
          uint8_t exp = (uint8_t)(v > 255 ? 255 : v);
          check(dst[d * 4 + c] == exp, "avx2 exhaustive mismatch");
        }
      }
    }

    // Text/byte AVX2 kernel checks
    uint8_t hay[100];
    uint8_t hay2[100];
    for (int i = 0; i < 100; i++) { hay[i] = (uint8_t)('a' + (i % 26)); hay2[i] = hay[i]; }
    hay[73] = '!';
    int32_t idx = -99, cnt = -99, ascii = -99, eq = -99;
    check(mbt_simd_avx2_find_byte_bytes(hay, 0, 100, '!', &idx) == 1 && idx == 73, "avx2 find_byte");
    check(mbt_simd_avx2_count_byte_bytes(hay, 0, 100, 'a', &cnt) == 1 && cnt == 4, "avx2 count_byte");
    check(mbt_simd_avx2_is_ascii_bytes(hay, 0, 100, &ascii) == 1 && ascii == 1, "avx2 is_ascii true");
    hay[99] = 0x80;
    check(mbt_simd_avx2_is_ascii_bytes(hay, 0, 100, &ascii) == 1 && ascii == 0, "avx2 is_ascii false");
    hay[99] = 'z';
    check(mbt_simd_avx2_memeq_bytes(hay, 0, hay2, 0, 100, &eq) == 1 && eq == 0, "avx2 memeq false");
    hay2[73] = '!';
    hay2[99] = 'z';
    check(mbt_simd_avx2_memeq_bytes(hay, 0, hay2, 0, 100, &eq) == 1 && eq == 1, "avx2 memeq true");
    check(mbt_simd_avx2_xor_u8_in_place(hay, hay2, 100) == 1, "avx2 xor");
    for (int i = 0; i < 100; i++) check(hay[i] == 0, "avx2 xor zero");
    if (has_fma) {
      double da[19], db[19], exp_d = 0.0, got_d = -1.0;
      for (int i = 0; i < 19; i++) { da[i] = (double)(i + 1) * 0.5; db[i] = (double)(19 - i); exp_d += da[i] * db[i]; }
      check(mbt_simd_avx2_dot_f64_bytes((const uint8_t *)da, (const uint8_t *)db, 19, &got_d) == 1, "avx2 dot_f64 dispatch");
      check(fabs(got_d - exp_d) < 1e-9, "avx2 dot_f64 parity");
    }
  }

  printf("ALL SIMD C11 KERNEL TESTS PASSED (level=%d, avx2=%d, fma=%d)\n", lvl, has_avx2, has_fma);
  return 0;
}
