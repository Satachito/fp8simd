/* AVX2 + FMA + F16C backend.
 * Decode: FP8 -> FP16 by bit placement, then VCVTPH2PS (exact, incl. subnormals).
 *   E5M2 is literally the upper byte of FP16.  E4M3 is placed in the FP16 exponent
 *   field shifted by one bit and rescaled by 2^8; NaN (|v|=0x7F -> 480) fixed up.
 * Encode: integer RNE for the normal range, FP add-magic (hardware RNE) for subnormals.
 * GEMM: pack to FP32, 6x16 FMA micro-kernel. */
#include "fp8.h"
#include <immintrin.h>
#include <stdlib.h>
#include <string.h>

#define SET1(x) _mm256_set1_epi32((int)(x))

static inline void dec16(fp8_format f, __m128i v, __m256 *o0, __m256 *o1)
{
    __m256i w = _mm256_cvtepu8_epi16(v), h;
    if (f == FP8_E5M2) {
        h = _mm256_slli_epi16(w, 8);
        *o0 = _mm256_cvtph_ps(_mm256_castsi256_si128(h));
        *o1 = _mm256_cvtph_ps(_mm256_extracti128_si256(h, 1));
        return;
    }
    h = _mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(w, _mm256_set1_epi16(0x7F)), 7),
                        _mm256_slli_epi16(_mm256_and_si256(w, _mm256_set1_epi16(0x80)), 8));
    const __m256 k256 = _mm256_set1_ps(256.f), k480 = _mm256_set1_ps(480.f);
    const __m256 absm = _mm256_castsi256_ps(SET1(0x7fffffff));
    const __m256 qnan = _mm256_castsi256_ps(SET1(0x7fc00000));
    __m256 a = _mm256_mul_ps(_mm256_cvtph_ps(_mm256_castsi256_si128(h)), k256);
    __m256 b = _mm256_mul_ps(_mm256_cvtph_ps(_mm256_extracti128_si256(h, 1)), k256);
    __m256 na = _mm256_cmp_ps(_mm256_and_ps(a, absm), k480, _CMP_EQ_OQ);
    __m256 nb = _mm256_cmp_ps(_mm256_and_ps(b, absm), k480, _CMP_EQ_OQ);
    *o0 = _mm256_blendv_ps(a, _mm256_or_ps(_mm256_andnot_ps(absm, a), qnan), na);
    *o1 = _mm256_blendv_ps(b, _mm256_or_ps(_mm256_andnot_ps(absm, b), qnan), nb);
}

static void a2_to_f32(fp8_format f, const uint8_t *s, float *d, size_t n)
{
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m256 a, b;
        dec16(f, _mm_loadu_si128((const __m128i *)(s + i)), &a, &b);
        _mm256_storeu_ps(d + i, a);
        _mm256_storeu_ps(d + i + 8, b);
    }
    if (i < n) {
        uint8_t t[16] = {0}; float o[16];
        memcpy(t, s + i, n - i);
        __m256 a, b;
        dec16(f, _mm_loadu_si128((const __m128i *)t), &a, &b);
        _mm256_storeu_ps(o, a); _mm256_storeu_ps(o + 8, b);
        memcpy(d + i, o, (n - i) * 4);
    }
}

static inline __m256i f32x16_to_bf16(__m256 a, __m256 b)
{
    __m256i p = _mm256_packus_epi32(_mm256_srli_epi32(_mm256_castps_si256(a), 16),
                                    _mm256_srli_epi32(_mm256_castps_si256(b), 16));
    return _mm256_permute4x64_epi64(p, 0xD8);
}

static void a2_to_bf16(fp8_format f, const uint8_t *s, uint16_t *d, size_t n)
{
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m256 a, b;
        dec16(f, _mm_loadu_si128((const __m128i *)(s + i)), &a, &b);
        _mm256_storeu_si256((__m256i *)(d + i), f32x16_to_bf16(a, b));
    }
    if (i < n) {
        uint8_t t[16] = {0}; uint16_t o[16];
        memcpy(t, s + i, n - i);
        __m256 a, b;
        dec16(f, _mm_loadu_si128((const __m128i *)t), &a, &b);
        _mm256_storeu_si256((__m256i *)o, f32x16_to_bf16(a, b));
        memcpy(d + i, o, (n - i) * 2);
    }
}

/* 8 x FP32 -> 8 x FP8 (in low byte of each 32-bit lane) */
static inline __m256i enc8(fp8_format f, __m256 x, int sat)
{
    __m256i u = _mm256_castps_si256(x);
    __m256i s = _mm256_and_si256(_mm256_srli_epi32(u, 24), SET1(0x80));
    __m256i a = _mm256_and_si256(u, SET1(0x7fffffff));
    __m256i nrm, sub, r, maxc, ovf, thr;
    if (f == FP8_E4M3) {
        nrm = _mm256_add_epi32(_mm256_add_epi32(a, SET1(0x7FFFF)),
                               _mm256_and_si256(_mm256_srli_epi32(a, 20), SET1(1)));
        nrm = _mm256_sub_epi32(_mm256_srli_epi32(nrm, 20), SET1(960));
        sub = _mm256_sub_epi32(_mm256_castps_si256(_mm256_add_ps(_mm256_castsi256_ps(a),
                                                                 _mm256_set1_ps(16384.f))),
                               SET1(0x46800000));
        thr = SET1(0x3C7FFFFF); maxc = SET1(0x7E); ovf = SET1(sat ? 0x7E : 0x7F);
    } else {
        nrm = _mm256_add_epi32(_mm256_add_epi32(a, SET1(0xFFFFF)),
                               _mm256_and_si256(_mm256_srli_epi32(a, 21), SET1(1)));
        nrm = _mm256_sub_epi32(_mm256_srli_epi32(nrm, 21), SET1(448));
        sub = _mm256_sub_epi32(_mm256_castps_si256(_mm256_add_ps(_mm256_castsi256_ps(a),
                                                                 _mm256_set1_ps(128.f))),
                               SET1(0x43000000));
        thr = SET1(0x387FFFFF); maxc = SET1(0x7B); ovf = SET1(sat ? 0x7B : 0x7C);
    }
    r = _mm256_blendv_epi8(sub, nrm, _mm256_cmpgt_epi32(a, thr));
    r = _mm256_blendv_epi8(r, ovf, _mm256_cmpgt_epi32(r, maxc));
    r = _mm256_blendv_epi8(r, SET1(0x7F), _mm256_cmpgt_epi32(a, SET1(0x7f800000)));
    return _mm256_or_si256(r, s);
}

static inline __m256i pack32(__m256i r0, __m256i r1, __m256i r2, __m256i r3)
{
    __m256i p = _mm256_packus_epi16(_mm256_packs_epi32(r0, r1), _mm256_packs_epi32(r2, r3));
    return _mm256_permutevar8x32_epi32(p, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
}

static void a2_from_f32(fp8_format f, const float *s, uint8_t *d, size_t n, int sat)
{
    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        __m256i r0 = enc8(f, _mm256_loadu_ps(s + i), sat);
        __m256i r1 = enc8(f, _mm256_loadu_ps(s + i + 8), sat);
        __m256i r2 = enc8(f, _mm256_loadu_ps(s + i + 16), sat);
        __m256i r3 = enc8(f, _mm256_loadu_ps(s + i + 24), sat);
        _mm256_storeu_si256((__m256i *)(d + i), pack32(r0, r1, r2, r3));
    }
    if (i < n) {
        float t[32] = {0}; uint8_t o[32];
        memcpy(t, s + i, (n - i) * 4);
        __m256i r0 = enc8(f, _mm256_loadu_ps(t), sat), r1 = enc8(f, _mm256_loadu_ps(t + 8), sat);
        __m256i r2 = enc8(f, _mm256_loadu_ps(t + 16), sat), r3 = enc8(f, _mm256_loadu_ps(t + 24), sat);
        _mm256_storeu_si256((__m256i *)o, pack32(r0, r1, r2, r3));
        memcpy(d + i, o, n - i);
    }
}

static inline float hsum(__m256 v)
{
    __m128 x = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    x = _mm_add_ps(x, _mm_movehl_ps(x, x));
    x = _mm_add_ss(x, _mm_movehdup_ps(x));
    return _mm_cvtss_f32(x);
}

static float a2_dot(fp8_format fa, const uint8_t *a, fp8_format fb, const uint8_t *b, size_t n)
{
    __m256 c0 = _mm256_setzero_ps(), c1 = c0, c2 = c0, c3 = c0;
    __m256 a0, a1, b0, b1;
    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        dec16(fa, _mm_loadu_si128((const __m128i *)(a + i)), &a0, &a1);
        dec16(fb, _mm_loadu_si128((const __m128i *)(b + i)), &b0, &b1);
        c0 = _mm256_fmadd_ps(a0, b0, c0); c1 = _mm256_fmadd_ps(a1, b1, c1);
        dec16(fa, _mm_loadu_si128((const __m128i *)(a + i + 16)), &a0, &a1);
        dec16(fb, _mm_loadu_si128((const __m128i *)(b + i + 16)), &b0, &b1);
        c2 = _mm256_fmadd_ps(a0, b0, c2); c3 = _mm256_fmadd_ps(a1, b1, c3);
    }
    for (; i < n; i += 16) {
        uint8_t ta[16] = {0}, tb[16] = {0};
        size_t m = n - i < 16 ? n - i : 16;
        memcpy(ta, a + i, m); memcpy(tb, b + i, m);
        dec16(fa, _mm_loadu_si128((const __m128i *)ta), &a0, &a1);
        dec16(fb, _mm_loadu_si128((const __m128i *)tb), &b0, &b1);
        c0 = _mm256_fmadd_ps(a0, b0, c0); c1 = _mm256_fmadd_ps(a1, b1, c1);
    }
    return hsum(_mm256_add_ps(_mm256_add_ps(c0, c1), _mm256_add_ps(c2, c3)));
}

/* ---------------- GEMM: FP32 6x16 micro-kernel ---------------- */
#define MR 6
#define NR 16
#define KC 256

/* C[mr x nr] (=|+=) alpha * A[MR x kc] * Bp[kc x 16] */
static void kern6x16(size_t kc, const float *A, size_t lda, const float *Bp,
                     float *C, size_t ldc, float alpha, int accum, int mr, int nr)
{
    __m256 c00 = _mm256_setzero_ps(), c01 = c00, c10 = c00, c11 = c00, c20 = c00, c21 = c00,
           c30 = c00, c31 = c00, c40 = c00, c41 = c00, c50 = c00, c51 = c00;
    const float *a0 = A, *a1 = A + lda, *a2 = A + 2 * lda, *a3 = A + 3 * lda,
                *a4 = A + 4 * lda, *a5 = A + 5 * lda;
    for (size_t k = 0; k < kc; k++) {
        __m256 b0 = _mm256_load_ps(Bp + k * NR), b1 = _mm256_load_ps(Bp + k * NR + 8), x;
        x = _mm256_broadcast_ss(a0 + k); c00 = _mm256_fmadd_ps(x, b0, c00); c01 = _mm256_fmadd_ps(x, b1, c01);
        x = _mm256_broadcast_ss(a1 + k); c10 = _mm256_fmadd_ps(x, b0, c10); c11 = _mm256_fmadd_ps(x, b1, c11);
        x = _mm256_broadcast_ss(a2 + k); c20 = _mm256_fmadd_ps(x, b0, c20); c21 = _mm256_fmadd_ps(x, b1, c21);
        x = _mm256_broadcast_ss(a3 + k); c30 = _mm256_fmadd_ps(x, b0, c30); c31 = _mm256_fmadd_ps(x, b1, c31);
        x = _mm256_broadcast_ss(a4 + k); c40 = _mm256_fmadd_ps(x, b0, c40); c41 = _mm256_fmadd_ps(x, b1, c41);
        x = _mm256_broadcast_ss(a5 + k); c50 = _mm256_fmadd_ps(x, b0, c50); c51 = _mm256_fmadd_ps(x, b1, c51);
    }
    float t[MR][NR] __attribute__((aligned(32)));
    __m256 al = _mm256_set1_ps(alpha);
#define ST(i, x0, x1) _mm256_store_ps(t[i], _mm256_mul_ps(x0, al)); _mm256_store_ps(t[i] + 8, _mm256_mul_ps(x1, al));
    ST(0, c00, c01) ST(1, c10, c11) ST(2, c20, c21) ST(3, c30, c31) ST(4, c40, c41) ST(5, c50, c51)
#undef ST
    for (int i = 0; i < mr; i++)
        for (int j = 0; j < nr; j++)
            C[i * ldc + j] = accum ? C[i * ldc + j] + t[i][j] : t[i][j];
}

/* Small-M path (GEMV-like): decode B rows on the fly into an L1 buffer, no packing. */
#define SMALL_M 24
static void a2_gemm_smallm(fp8_format fa, fp8_format fb, size_t M, size_t N, size_t K, float alpha,
                           const uint8_t *A, size_t lda, const uint8_t *B, size_t ldb,
                           float *C, size_t ldc)
{
    size_t Kq = (K + 15) / 16 * 16, Mp = (M + 3) & ~(size_t)3;
    float *Af = aligned_alloc(64, Mp * Kq * 4), *bt = aligned_alloc(64, 2 * Kq * 4);
    memset(Af, 0, Mp * Kq * 4);
    memset(bt, 0, 2 * Kq * 4);
    for (size_t i = 0; i < M; i++) a2_to_f32(fa, A + i * lda, Af + i * Kq, K);
    for (size_t j = 0; j < N; j += 2) {
        int nb = N - j >= 2 ? 2 : 1;
        a2_to_f32(fb, B + j * ldb, bt, K);
        if (nb == 2) a2_to_f32(fb, B + (j + 1) * ldb, bt + Kq, K); else memset(bt + Kq, 0, Kq * 4);
        for (size_t i = 0; i < M; i += 4) {
            __m256 c[4][2];
            for (int r = 0; r < 4; r++) c[r][0] = c[r][1] = _mm256_setzero_ps();
            const float *a = Af + i * Kq;
            for (size_t k = 0; k < Kq; k += 8) {
                __m256 b0 = _mm256_load_ps(bt + k), b1 = _mm256_load_ps(bt + Kq + k);
                for (int r = 0; r < 4; r++) {
                    __m256 x = _mm256_load_ps(a + r * Kq + k);
                    c[r][0] = _mm256_fmadd_ps(x, b0, c[r][0]);
                    c[r][1] = _mm256_fmadd_ps(x, b1, c[r][1]);
                }
            }
            for (int r = 0; r < 4 && i + r < M; r++) {
                C[(i + r) * ldc + j] = alpha * hsum(c[r][0]);
                if (nb == 2) C[(i + r) * ldc + j + 1] = alpha * hsum(c[r][1]);
            }
        }
    }
    free(Af); free(bt);
}

static void a2_gemm_nt(fp8_format fa, fp8_format fb, size_t M, size_t N, size_t K, float alpha,
                       const uint8_t *A, size_t lda, const uint8_t *B, size_t ldb,
                       float *C, size_t ldc)
{
    if (M <= SMALL_M) { a2_gemm_smallm(fa, fb, M, N, K, alpha, A, lda, B, ldb, C, ldc); return; }
    size_t Mp = (M + MR - 1) / MR * MR, Np = (N + NR - 1) / NR * NR;
    float *Af = aligned_alloc(64, (Mp * K * 4 + 63) / 64 * 64 + 64);
    float *Bp = aligned_alloc(64, (Np * K * 4 + 63) / 64 * 64 + 64);
    float *row = malloc(K * 4 + 64);
    memset(Af, 0, Mp * K * 4);
    for (size_t i = 0; i < M; i++) a2_to_f32(fa, A + i * lda, Af + i * K, K);
    memset(Bp, 0, Np * K * 4);
    for (size_t j = 0; j < N; j++) {           /* panel layout: [j/16][k][j%16] */
        a2_to_f32(fb, B + j * ldb, row, K);
        float *P = Bp + (j / NR) * K * NR + (j % NR);
        for (size_t k = 0; k < K; k++) P[k * NR] = row[k];
    }
    for (size_t kb = 0; kb < K; kb += KC) {
        size_t kc = K - kb < KC ? K - kb : KC;
        for (size_t jb = 0; jb < N; jb += NR) {
            const float *P = Bp + (jb / NR) * K * NR + kb * NR;
            int nr = (int)(N - jb < NR ? N - jb : NR);
            for (size_t ib = 0; ib < M; ib += MR) {
                int mr = (int)(M - ib < MR ? M - ib : MR);
                kern6x16(kc, Af + ib * K + kb, K, P, C + ib * ldc + jb, ldc, alpha, kb > 0, mr, nr);
            }
        }
    }
    free(Af); free(Bp); free(row);
}

const fp8_backend fp8_avx2_be = {
    "avx2", a2_to_f32, a2_to_bf16, a2_from_f32, a2_dot, a2_gemm_nt
};
