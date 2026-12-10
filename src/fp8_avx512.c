/* AVX-512 backend (F/BW/VL + VBMI + BF16).
 * Decode: in-register table lookup.  The 7-bit magnitude indexes two 128-entry byte
 *   tables (low/high byte of the BF16 result) held in 4 zmm registers, using
 *   VPERMI2B (64 lookups per instruction).  Sign is OR-ed into the high byte.
 *   FP8 -> BF16 is exact for both formats; BF16 -> FP32 is a 16-bit shift.
 * Encode: integer RNE (normal range) + VADDPS{rn-sae} magic (subnormal range).
 * Dot/GEMM: FP8 -> BF16, VDPBF16PS (exact products, FP32 accumulate).
 *   GEMM packs B into 32-column K-pair-interleaved panels; 8x32 micro-kernel. */
#include "fp8.h"
#include <immintrin.h>
#include <stdlib.h>
#include <string.h>

static uint8_t tab[2][2][128] __attribute__((aligned(64))); /* [fmt][lo/hi][mag] */
static int tab_ready;
static void tab_init(void)
{
    if (tab_ready) return;
    for (int f = 0; f < 2; f++)
        for (int m = 0; m < 128; m++) {
            uint16_t b = fp8_ref_to_bf16((fp8_format)f, (uint8_t)m);
            tab[f][0][m] = (uint8_t)b;
            tab[f][1][m] = (uint8_t)(b >> 8);
        }
    tab_ready = 1;
}

typedef struct { __m512i l0, l1, h0, h1; } tabs_t;
static inline tabs_t load_tabs(fp8_format f)
{
    tabs_t t;
    t.l0 = _mm512_load_si512(tab[f][0]); t.l1 = _mm512_load_si512(tab[f][0] + 64);
    t.h0 = _mm512_load_si512(tab[f][1]); t.h1 = _mm512_load_si512(tab[f][1] + 64);
    return t;
}

/* lookup low/high BF16 byte for 64 FP8 values (element order preserved per byte) */
static inline void lut64(const tabs_t *t, __m512i v, __m512i *lo, __m512i *hi)
{
    *lo = _mm512_permutex2var_epi8(t->l0, v, t->l1);       /* bit 7 of index ignored */
    __m512i h = _mm512_permutex2var_epi8(t->h0, v, t->h1);
    *hi = _mm512_ternarylogic_epi32(h, v, _mm512_set1_epi8((char)0x80), 0xF8); /* h | (v & 0x80) */
}

/* 64 FP8 -> 64 BF16 (two zmm, in order) */
static inline void dec64_bf16(const tabs_t *t, __m512i v, __m512i *o0, __m512i *o1, int keep_order)
{
    if (keep_order) /* undo the in-lane behaviour of VPUNPCK{L,H}BW */
        v = _mm512_permutexvar_epi64(_mm512_setr_epi64(0, 4, 1, 5, 2, 6, 3, 7), v);
    __m512i lo, hi;
    lut64(t, v, &lo, &hi);
    *o0 = _mm512_unpacklo_epi8(lo, hi);
    *o1 = _mm512_unpackhi_epi8(lo, hi);
}

static void x5_to_bf16(fp8_format f, const uint8_t *s, uint16_t *d, size_t n)
{
    tabs_t t = load_tabs(f);
    size_t i = 0;
    __m512i o0, o1;
    for (; i + 64 <= n; i += 64) {
        dec64_bf16(&t, _mm512_loadu_si512(s + i), &o0, &o1, 1);
        _mm512_storeu_si512(d + i, o0);
        _mm512_storeu_si512(d + i + 32, o1);
    }
    if (i < n) {
        size_t r = n - i;
        dec64_bf16(&t, _mm512_maskz_loadu_epi8(_cvtu64_mask64(r >= 64 ? ~0ull : (1ull << r) - 1), s + i), &o0, &o1, 1);
        _mm512_mask_storeu_epi16(d + i, (__mmask32)(r >= 32 ? 0xFFFFFFFFu : (1u << r) - 1), o0);
        if (r > 32) _mm512_mask_storeu_epi16(d + i + 32, (__mmask32)((1u << (r - 32)) - 1), o1);
    }
}

static void x5_to_f32(fp8_format f, const uint8_t *s, float *d, size_t n)
{
    tabs_t t = load_tabs(f);
    /* lane L, dword k  <-  source dword 4k+L  (so that the in-lane unpacks emit in order) */
    const __m512i perm = _mm512_setr_epi32(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
    const __m512i z = _mm512_setzero_si512();
    size_t i = 0;
    for (; i < n; i += 64) {
        size_t r = n - i;
        __m512i v = r >= 64 ? _mm512_loadu_si512(s + i)
                            : _mm512_maskz_loadu_epi8(_cvtu64_mask64((1ull << r) - 1), s + i);
        v = _mm512_permutexvar_epi32(perm, v);
        __m512i lo, hi;
        lut64(&t, v, &lo, &hi);
        __m512i w0 = _mm512_unpacklo_epi8(lo, hi), w1 = _mm512_unpackhi_epi8(lo, hi);
        __m512i f0 = _mm512_unpacklo_epi16(z, w0), f1 = _mm512_unpackhi_epi16(z, w0);
        __m512i f2 = _mm512_unpacklo_epi16(z, w1), f3 = _mm512_unpackhi_epi16(z, w1);
        if (r >= 64) {
            _mm512_storeu_si512(d + i, f0);      _mm512_storeu_si512(d + i + 16, f1);
            _mm512_storeu_si512(d + i + 32, f2); _mm512_storeu_si512(d + i + 48, f3);
        } else {
            __m512i fs[4] = {f0, f1, f2, f3};
            for (int q = 0; q < 4 && (size_t)q * 16 < r; q++) {
                size_t m = r - q * 16;
                _mm512_mask_storeu_epi32(d + i + q * 16, (__mmask16)(m >= 16 ? 0xFFFF : (1u << m) - 1), fs[q]);
            }
        }
    }
}

static inline __m512i enc16(fp8_format f, __m512 x, int sat)
{
    const __m512i one = _mm512_set1_epi32(1);
    __m512i u = _mm512_castps_si512(x);
    __m512i s = _mm512_and_si512(_mm512_srli_epi32(u, 24), _mm512_set1_epi32(0x80));
    __m512i a = _mm512_and_si512(u, _mm512_set1_epi32(0x7fffffff));
    __m512i nrm, sub, r;
    int maxc, ovf, thr;
    if (f == FP8_E4M3) {
        nrm = _mm512_add_epi32(_mm512_add_epi32(a, _mm512_set1_epi32(0x7FFFF)),
                               _mm512_and_si512(_mm512_srli_epi32(a, 20), one));
        nrm = _mm512_sub_epi32(_mm512_srli_epi32(nrm, 20), _mm512_set1_epi32(960));
        sub = _mm512_castps_si512(_mm512_add_round_ps(_mm512_castsi512_ps(a), _mm512_set1_ps(16384.f),
                                                      _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        sub = _mm512_sub_epi32(sub, _mm512_set1_epi32(0x46800000));
        thr = 0x3C7FFFFF; maxc = 0x7E; ovf = sat ? 0x7E : 0x7F;
    } else {
        nrm = _mm512_add_epi32(_mm512_add_epi32(a, _mm512_set1_epi32(0xFFFFF)),
                               _mm512_and_si512(_mm512_srli_epi32(a, 21), one));
        nrm = _mm512_sub_epi32(_mm512_srli_epi32(nrm, 21), _mm512_set1_epi32(448));
        sub = _mm512_castps_si512(_mm512_add_round_ps(_mm512_castsi512_ps(a), _mm512_set1_ps(128.f),
                                                      _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        sub = _mm512_sub_epi32(sub, _mm512_set1_epi32(0x43000000));
        thr = 0x387FFFFF; maxc = 0x7B; ovf = sat ? 0x7B : 0x7C;
    }
    r = _mm512_mask_blend_epi32(_mm512_cmpgt_epi32_mask(a, _mm512_set1_epi32(thr)), sub, nrm);
    r = _mm512_mask_mov_epi32(r, _mm512_cmpgt_epi32_mask(r, _mm512_set1_epi32(maxc)), _mm512_set1_epi32(ovf));
    r = _mm512_mask_mov_epi32(r, _mm512_cmpgt_epi32_mask(a, _mm512_set1_epi32(0x7f800000)), _mm512_set1_epi32(0x7F));
    return _mm512_or_si512(r, s);
}

static void x5_from_f32(fp8_format f, const float *s, uint8_t *d, size_t n, int sat)
{
    size_t i = 0;
    for (; i + 64 <= n; i += 64) {
        __m128i r0 = _mm512_cvtepi32_epi8(enc16(f, _mm512_loadu_ps(s + i), sat));
        __m128i r1 = _mm512_cvtepi32_epi8(enc16(f, _mm512_loadu_ps(s + i + 16), sat));
        __m128i r2 = _mm512_cvtepi32_epi8(enc16(f, _mm512_loadu_ps(s + i + 32), sat));
        __m128i r3 = _mm512_cvtepi32_epi8(enc16(f, _mm512_loadu_ps(s + i + 48), sat));
        _mm_storeu_si128((__m128i *)(d + i), r0);      _mm_storeu_si128((__m128i *)(d + i + 16), r1);
        _mm_storeu_si128((__m128i *)(d + i + 32), r2); _mm_storeu_si128((__m128i *)(d + i + 48), r3);
    }
    for (; i < n; i += 16) {
        size_t m = n - i;
        __mmask16 k = (__mmask16)(m >= 16 ? 0xFFFF : (1u << m) - 1);
        _mm512_mask_cvtepi32_storeu_epi8(d + i, k, enc16(f, _mm512_maskz_loadu_ps(k, s + i), sat));
    }
}

#define DP(acc, x, y) _mm512_dpbf16_ps(acc, (__m512bh)(x), (__m512bh)(y))

static float x5_dot(fp8_format fa, const uint8_t *a, fp8_format fb, const uint8_t *b, size_t n)
{
    tabs_t ta = load_tabs(fa), tb = load_tabs(fb);
    __m512 c0 = _mm512_setzero_ps(), c1 = c0, c2 = c0, c3 = c0;
    __m512i a0, a1, b0, b1;
    size_t i = 0;
    /* element order does not matter for a dot product -> skip the reorder permute */
    for (; i + 128 <= n; i += 128) {
        dec64_bf16(&ta, _mm512_loadu_si512(a + i), &a0, &a1, 0);
        dec64_bf16(&tb, _mm512_loadu_si512(b + i), &b0, &b1, 0);
        c0 = DP(c0, a0, b0); c1 = DP(c1, a1, b1);
        dec64_bf16(&ta, _mm512_loadu_si512(a + i + 64), &a0, &a1, 0);
        dec64_bf16(&tb, _mm512_loadu_si512(b + i + 64), &b0, &b1, 0);
        c2 = DP(c2, a0, b0); c3 = DP(c3, a1, b1);
    }
    for (; i < n; i += 64) {
        size_t r = n - i;
        __mmask64 k = _cvtu64_mask64(r >= 64 ? ~0ull : (1ull << r) - 1);
        dec64_bf16(&ta, _mm512_maskz_loadu_epi8(k, a + i), &a0, &a1, 0);
        dec64_bf16(&tb, _mm512_maskz_loadu_epi8(k, b + i), &b0, &b1, 0);
        c0 = DP(c0, a0, b0); c1 = DP(c1, a1, b1);
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(c0, c1), _mm512_add_ps(c2, c3)));
}

/* ---------------- GEMM: BF16 8x32 micro-kernel ---------------- */
#define MR 8
#define NR 32
#define KC 256   /* in K elements (must be even) */

/* Ap: [kc/2][MR] BF16 pairs (packed A micro-panel). Bp: [kc/2][NR][2] BF16. */
static void kern8x32(size_t kc, const uint16_t *A, const uint16_t *Bp,
                     float *C, size_t ldc, float alpha, int accum, int mr, int nr)
{
    __m512 c[MR][2];
#pragma GCC unroll 8
    for (int i = 0; i < MR; i++) c[i][0] = c[i][1] = _mm512_setzero_ps();
    const uint32_t *A32 = (const uint32_t *)A;   /* BF16 pairs along K */
    for (size_t kk = 0; kk < kc / 2; kk++) {
        __m512i b0 = _mm512_load_si512(Bp + kk * 2 * NR), b1 = _mm512_load_si512(Bp + kk * 2 * NR + 32);
#pragma GCC unroll 8
        for (int i = 0; i < MR; i++) {
            __m512i x = _mm512_set1_epi32((int)A32[kk * MR + i]);
            c[i][0] = DP(c[i][0], x, b0);
            c[i][1] = DP(c[i][1], x, b1);
        }
    }
    __m512 al = _mm512_set1_ps(alpha);
    __mmask16 m0 = (__mmask16)(nr >= 16 ? 0xFFFF : (1u << nr) - 1);
    __mmask16 m1 = (__mmask16)(nr >= 32 ? 0xFFFF : nr > 16 ? (1u << (nr - 16)) - 1 : 0);
#pragma GCC unroll 8
    for (int i = 0; i < MR; i++) {
        if (i >= mr) break;
        float *ci = C + i * ldc;
        __m512 v0 = _mm512_mul_ps(c[i][0], al), v1 = _mm512_mul_ps(c[i][1], al);
        if (accum) {
            v0 = _mm512_add_ps(v0, _mm512_maskz_loadu_ps(m0, ci));
            v1 = _mm512_add_ps(v1, _mm512_maskz_loadu_ps(m1, ci + 16));
        }
        _mm512_mask_storeu_ps(ci, m0, v0);
        _mm512_mask_storeu_ps(ci + 16, m1, v1);
    }
}

/* Small-M path (GEMV-like, e.g. LLM token decode): no packing of B.  A rows are decoded
 * once to BF16 (L1-resident); B is decoded in registers (VPERMI2B) straight from FP8 and fed
 * to VDPBF16PS.  Element order inside a 64-block is permuted identically for A and B, so the
 * reorder permute is skipped.  Parallel over pairs of B rows. */
#ifndef SMALL_M
#define SMALL_M 8   /* M <= SMALL_M: GEMV-like path; above, tiles (crossover ~8-12 on Sapphire/Emerald Rapids) */
#endif
typedef struct {
    fp8_format fb; size_t M, N, K, Kq, ldb, ldc; float alpha;
    const uint16_t *Ab; const uint8_t *B; float *C;
} gemv_ctx;

static inline __attribute__((always_inline))
void gemv_blk(const int MB, const tabs_t *tb, const uint16_t *A, size_t Kq,
              const uint8_t *b0, const uint8_t *b1, size_t K, float out[4][2])
{
    __m512 c[4][2][2];
    for (int r = 0; r < MB; r++) for (int j = 0; j < 2; j++) c[r][j][0] = c[r][j][1] = _mm512_setzero_ps();
    for (size_t k = 0; k < K; k += 64) {
        size_t rem = K - k;
        __mmask64 m = _cvtu64_mask64(rem >= 64 ? ~0ull : (1ull << rem) - 1);
        __m512i p0, p1, q0, q1;
        dec64_bf16(tb, _mm512_maskz_loadu_epi8(m, b0 + k), &p0, &p1, 0);
        dec64_bf16(tb, _mm512_maskz_loadu_epi8(m, b1 + k), &q0, &q1, 0);
        for (int r = 0; r < MB; r++) {
            __m512i x0 = _mm512_load_si512(A + r * Kq + k), x1 = _mm512_load_si512(A + r * Kq + k + 32);
            c[r][0][0] = DP(c[r][0][0], x0, p0); c[r][0][1] = DP(c[r][0][1], x1, p1);
            c[r][1][0] = DP(c[r][1][0], x0, q0); c[r][1][1] = DP(c[r][1][1], x1, q1);
        }
    }
    for (int r = 0; r < MB; r++)
        for (int j = 0; j < 2; j++) out[r][j] = _mm512_reduce_add_ps(_mm512_add_ps(c[r][j][0], c[r][j][1]));
}

static void gemv_range(void *vp, size_t pb, size_t pe)
{
    const gemv_ctx *g = vp;
    tabs_t tb = load_tabs(g->fb);
    float out[4][2];
    for (size_t p = pb; p < pe; p++) {
        size_t j = 2 * p;
        int nb = j + 1 < g->N ? 2 : 1;
        const uint8_t *b0 = g->B + j * g->ldb, *b1 = nb == 2 ? b0 + g->ldb : b0;
        for (size_t i = 0; i < g->M; i += 4) {
            int mb = g->M - i < 4 ? (int)(g->M - i) : 4;
            const uint16_t *a = g->Ab + i * g->Kq;
            switch (mb) {
            case 1: gemv_blk(1, &tb, a, g->Kq, b0, b1, g->K, out); break;
            case 2: gemv_blk(2, &tb, a, g->Kq, b0, b1, g->K, out); break;
            case 3: gemv_blk(3, &tb, a, g->Kq, b0, b1, g->K, out); break;
            default: gemv_blk(4, &tb, a, g->Kq, b0, b1, g->K, out); break;
            }
            for (int r = 0; r < mb; r++) {
                float *c = g->C + (i + r) * g->ldc + j;
                c[0] = g->alpha * out[r][0];
                if (nb == 2) c[1] = g->alpha * out[r][1];
            }
        }
    }
}

static void x5_gemm_smallm(fp8_format fa, fp8_format fb, size_t M, size_t N, size_t K, float alpha,
                           const uint8_t *A, size_t lda, const uint8_t *B, size_t ldb,
                           float *C, size_t ldc)
{
    tabs_t ta = load_tabs(fa);
    size_t Kq = (K + 63) / 64 * 64;
    uint16_t *Ab = aligned_alloc(64, M * Kq * 2 + 64);
    for (size_t i = 0; i < M; i++)
        for (size_t k = 0; k < Kq; k += 64) {
            size_t r = k < K ? K - k : 0;
            __m512i o0, o1;
            dec64_bf16(&ta, _mm512_maskz_loadu_epi8(_cvtu64_mask64(r >= 64 ? ~0ull : (1ull << r) - 1), A + i * lda + k), &o0, &o1, 0);
            _mm512_store_si512(Ab + i * Kq + k, o0); _mm512_store_si512(Ab + i * Kq + k + 32, o1);
        }
    gemv_ctx g = {fb, M, N, K, Kq, ldb, ldc, alpha, Ab, B, C};
    fp8_parallel_for((N + 1) / 2, fp8_grain(2 * M * K, 16), gemv_range, &g);
    free(Ab);
}

/* Large M: pack A/B to BF16 pair panels (in parallel), then tiles in parallel over B panels. */
typedef struct { fp8_format f; const uint8_t *X; size_t ldx, K, Kp; uint16_t *P; int R; } pack_ctx;
static void pack_range(void *vp, size_t rb, size_t re)
{   /* layout [r/R][k/2][r%R][2] */
    const pack_ctx *c = vp;
    uint16_t *row = aligned_alloc(64, (c->Kp * 2 + 63) / 64 * 64 + 64);
    for (size_t r = rb; r < re; r++) {
        row[c->Kp - 1] = 0;
        x5_to_bf16(c->f, c->X + r * c->ldx, row, c->K);
        uint32_t *P = (uint32_t *)(c->P + (r / c->R) * c->Kp * c->R) + (r % c->R);
        const uint32_t *r32 = (const uint32_t *)row;
        for (size_t kk = 0; kk < c->Kp / 2; kk++) P[kk * c->R] = r32[kk];
    }
    free(row);
}
/* B is packed per 32-row x KC block right before use (GotoBLAS style) into a 16 KiB
 * L1-resident buffer: decode the 32 rows to BF16 into a scratch tile, then 16x16 dword
 * transposes write whole cache lines of the [kc/2][NR][2] layout.  The old way (pack all
 * of B up front, 4-byte scattered stores into a freshly allocated N*K*2 buffer) cost
 * ~30 ms per 4096x4096 call, which dominated 32 <= M <= ~128. */
static inline void tr16x16(__m512i r[16])
{
    __m512i u[16], v[16];
    for (int i = 0; i < 16; i += 2) {
        u[i] = _mm512_unpacklo_epi32(r[i], r[i + 1]);
        u[i + 1] = _mm512_unpackhi_epi32(r[i], r[i + 1]);
    }
    for (int i = 0; i < 16; i += 4) {
        v[i] = _mm512_unpacklo_epi64(u[i], u[i + 2]);
        v[i + 1] = _mm512_unpackhi_epi64(u[i], u[i + 2]);
        v[i + 2] = _mm512_unpacklo_epi64(u[i + 1], u[i + 3]);
        v[i + 3] = _mm512_unpackhi_epi64(u[i + 1], u[i + 3]);
    }
    /* v[4q+j], lane L = column 4L+j of rows 4q..4q+3 */
    for (int j = 0; j < 4; j++) {
        __m512i xa = _mm512_shuffle_i32x4(v[j], v[4 + j], 0x88), xb = _mm512_shuffle_i32x4(v[j], v[4 + j], 0xDD);
        __m512i ya = _mm512_shuffle_i32x4(v[8 + j], v[12 + j], 0x88), yb = _mm512_shuffle_i32x4(v[8 + j], v[12 + j], 0xDD);
        r[j] = _mm512_shuffle_i32x4(xa, ya, 0x88);
        r[8 + j] = _mm512_shuffle_i32x4(xa, ya, 0xDD);
        r[4 + j] = _mm512_shuffle_i32x4(xb, yb, 0x88);
        r[12 + j] = _mm512_shuffle_i32x4(xb, yb, 0xDD);
    }
}

/* rows [0,nr) of B (FP8, stride ldb), K columns [kb, kb+kc) -> dst [kc/2][NR][2] BF16.
 * kc even, <= KC; rows nr..NR-1 and columns >= K are zero.  tmp: NR*KC BF16, 64-aligned. */
static void pack_b_block(const tabs_t *t, const uint8_t *B, size_t ldb, int nr, size_t K,
                         size_t kb, size_t kc, uint16_t *tmp, uint16_t *dst)
{
    size_t kc64 = (kc + 63) & ~(size_t)63;
    for (int r = 0; r < NR; r++) {
        uint16_t *tr = tmp + (size_t)r * KC;
        for (size_t k = 0; k < kc64; k += 64) {
            __m512i o0, o1;
            size_t rem = r < nr && kb + k < K ? K - kb - k : 0;
            if (rem) {
                __mmask64 m = _cvtu64_mask64(rem >= 64 ? ~0ull : (1ull << rem) - 1);
                dec64_bf16(t, _mm512_maskz_loadu_epi8(m, B + r * ldb + kb + k), &o0, &o1, 1);
            } else o0 = o1 = _mm512_setzero_si512();
            _mm512_store_si512(tr + k, o0);
            _mm512_store_si512(tr + k + 32, o1);
        }
    }
    size_t np = kc / 2;   /* K pairs */
    for (size_t k0 = 0; k0 < np; k0 += 16) {
        int cnt = np - k0 < 16 ? (int)(np - k0) : 16;
        for (int h = 0; h < 2; h++) {
            __m512i r[16];
            for (int i = 0; i < 16; i++) r[i] = _mm512_load_si512(tmp + (size_t)(h * 16 + i) * KC + 2 * k0);
            tr16x16(r);
            for (int j = 0; j < cnt; j++) _mm512_store_si512(dst + (k0 + j) * 2 * NR + h * 32, r[j]);
        }
    }
}

typedef struct {
    size_t M, N, K, Kp; float alpha; const uint16_t *Ab, *Bp; /* Bp: pre-packed panels or NULL */
    fp8_format fb; const uint8_t *B; size_t ldb; float *C; size_t ldc;
} tile_ctx;
static void tiles_range(void *vp, size_t pb, size_t pe)
{
    const tile_ctx *t = vp;
    uint16_t *tmp = NULL, *buf = NULL;
    tabs_t tb;
    if (!t->Bp) {
        tmp = aligned_alloc(64, (size_t)NR * KC * 2 * 2);
        buf = tmp + NR * KC;
        tb = load_tabs(t->fb);
    }
    for (size_t p = pb; p < pe; p++) {
        size_t jb = p * NR;
        int nr = (int)(t->N - jb < NR ? t->N - jb : NR);
        for (size_t kb = 0; kb < t->Kp; kb += KC) {
            size_t kc = t->Kp - kb < KC ? t->Kp - kb : KC;
            const uint16_t *P;
            if (t->Bp) P = t->Bp + p * t->Kp * NR + kb * NR;
            else { pack_b_block(&tb, t->B + jb * t->ldb, t->ldb, nr, t->K, kb, kc, tmp, buf); P = buf; }
            for (size_t ib = 0; ib < t->M; ib += MR) {
                int mr = (int)(t->M - ib < MR ? t->M - ib : MR);
                kern8x32(kc, t->Ab + (ib / MR) * t->Kp * MR + kb * MR, P, t->C + ib * t->ldc + jb, t->ldc, t->alpha, kb > 0, mr, nr);
            }
        }
    }
    free(tmp);
}

static void tiles_gemm(fp8_format fa, size_t M, size_t N, size_t K, float alpha, const uint8_t *A, size_t lda,
                       const uint16_t *Bp, fp8_format fb, const uint8_t *B, size_t ldb, float *C, size_t ldc)
{
    size_t Kp = (K + 1) & ~(size_t)1, Mp = (M + MR - 1) / MR * MR, Np = (N + NR - 1) / NR * NR;
    uint16_t *Ab = aligned_alloc(64, (Mp * Kp * 2 + 63) / 64 * 64 + 64);
    memset(Ab, 0, Mp * Kp * 2);
    pack_ctx pa = {fa, A, lda, K, Kp, Ab, MR};
    fp8_parallel_for(M, fp8_grain(K * 16, 8), pack_range, &pa);
    tile_ctx t = {M, N, K, Kp, alpha, Ab, Bp, fb, B, ldb, C, ldc};
    fp8_parallel_for(Np / NR, fp8_grain(NR * M * Kp, 1), tiles_range, &t);
    free(Ab);
}

static void x5_gemm_nt(fp8_format fa, fp8_format fb, size_t M, size_t N, size_t K, float alpha,
                       const uint8_t *A, size_t lda, const uint8_t *B, size_t ldb,
                       float *C, size_t ldc)
{
    if (M <= SMALL_M) { x5_gemm_smallm(fa, fb, M, N, K, alpha, A, lda, B, ldb, C, ldc); return; }
    tiles_gemm(fa, M, N, K, alpha, A, lda, NULL, fb, B, ldb, C, ldc);
}

typedef struct { const fp8_packed_b *P; size_t Kp; uint16_t *dst; } panels_ctx;
static void panels_range(void *vp, size_t pb, size_t pe)
{
    const panels_ctx *c = vp;
    const fp8_packed_b *P = c->P;
    tabs_t tb = load_tabs(P->f);
    uint16_t *tmp = aligned_alloc(64, (size_t)NR * KC * 2);
    for (size_t p = pb; p < pe; p++) {
        size_t jb = p * NR;
        int nr = (int)(P->N - jb < NR ? P->N - jb : NR);
        for (size_t kb = 0; kb < c->Kp; kb += KC) {
            size_t kc = c->Kp - kb < KC ? c->Kp - kb : KC;
            pack_b_block(&tb, P->raw + jb * P->ldk, P->ldk, nr, P->K, kb, kc, tmp, c->dst + p * c->Kp * NR + kb * NR);
        }
    }
    free(tmp);
}

static void x5_pack_panels(fp8_packed_b *P)
{
    size_t Kp = (P->K + 1) & ~(size_t)1, Np = (P->N + NR - 1) / NR * NR;
    P->panel_bytes = (Np * Kp * 2 + 63) / 64 * 64 + 64;
    P->panels = aligned_alloc(64, P->panel_bytes);
    if (!P->panels) { P->panel_bytes = 0; return; }
    panels_ctx c = {P, Kp, P->panels};   /* every byte of the Np*Kp*2 panel area is written */
    fp8_parallel_for(Np / NR, fp8_grain(NR * P->K * 16, 1), panels_range, &c);
}
static void x5_gemm_packed(fp8_format fa, size_t M, const uint8_t *A, size_t lda,
                           const fp8_packed_b *P, float alpha, float *C, size_t ldc)
{
    if (M <= SMALL_M || !P->panels) { x5_gemm_nt(fa, P->f, M, P->N, P->K, alpha, A, lda, P->raw, P->ldk, C, ldc); return; }
    tiles_gemm(fa, M, P->N, P->K, alpha, A, lda, P->panels, P->f, NULL, 0, C, ldc);
}

const fp8_backend fp8_avx512_be = {
    "avx512", x5_to_f32, x5_to_bf16, x5_from_f32, x5_dot, x5_gemm_nt, x5_pack_panels, x5_gemm_packed
};
void fp8_avx512_init(void) { tab_init(); }
