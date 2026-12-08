/* AArch64 NEON backend.
 * Decode: 128-entry byte tables (low/high byte of BF16) via TBL/TBX on 4-register
 *   tables (64 entries each); ZIP gives BF16 in order; SHLL #16 gives FP32.
 * Encode: same integer-RNE + FADD-magic scheme as x86 (assumes FPCR.FZ=0, RN mode,
 *   the default on macOS/Linux).
 * Dot/GEMM: FP32 FMA (8x8 micro-kernel).  Next step on Apple M2+: BFDOT/BFMMLA,
 *   and on Armv9.5 FP8 hardware: FDOT/FMLALB (FP8) — plug in as another backend. */
#include "fp8.h"
#ifdef __aarch64__
#include <arm_neon.h>
#include <stdlib.h>
#include <string.h>

static uint8_t tab[2][2][128] __attribute__((aligned(16)));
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

typedef struct { uint8x16x4_t l0, l1, h0, h1; } tabs_t;
static inline tabs_t load_tabs(fp8_format f)
{
    tabs_t t;
    t.l0 = vld1q_u8_x4(tab[f][0]); t.l1 = vld1q_u8_x4(tab[f][0] + 64);
    t.h0 = vld1q_u8_x4(tab[f][1]); t.h1 = vld1q_u8_x4(tab[f][1] + 64);
    return t;
}

static inline void dec16_bf16(const tabs_t *t, uint8x16_t v, uint16x8_t *o0, uint16x8_t *o1)
{
    uint8x16_t mag = vandq_u8(v, vdupq_n_u8(0x7F));
    uint8x16_t m64 = vsubq_u8(mag, vdupq_n_u8(64)); /* <64 wraps to >=192: TBX leaves it */
    uint8x16_t lo = vqtbx4q_u8(vqtbl4q_u8(t->l0, mag), t->l1, m64);
    uint8x16_t hi = vqtbx4q_u8(vqtbl4q_u8(t->h0, mag), t->h1, m64);
    hi = vorrq_u8(hi, vandq_u8(v, vdupq_n_u8(0x80)));
    *o0 = vreinterpretq_u16_u8(vzip1q_u8(lo, hi));
    *o1 = vreinterpretq_u16_u8(vzip2q_u8(lo, hi));
}

static inline void dec16_f32(const tabs_t *t, uint8x16_t v, float32x4_t o[4])
{
    uint16x8_t w0, w1;
    dec16_bf16(t, v, &w0, &w1);
    o[0] = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(w0), 16));
    o[1] = vreinterpretq_f32_u32(vshll_high_n_u16(w0, 16));
    o[2] = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(w1), 16));
    o[3] = vreinterpretq_f32_u32(vshll_high_n_u16(w1, 16));
}

static void ne_to_f32(fp8_format f, const uint8_t *s, float *d, size_t n)
{
    tabs_t t = load_tabs(f);
    float32x4_t o[4];
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        dec16_f32(&t, vld1q_u8(s + i), o);
        vst1q_f32(d + i, o[0]); vst1q_f32(d + i + 4, o[1]);
        vst1q_f32(d + i + 8, o[2]); vst1q_f32(d + i + 12, o[3]);
    }
    if (i < n) {
        uint8_t tb[16] = {0}; float of[16];
        memcpy(tb, s + i, n - i);
        dec16_f32(&t, vld1q_u8(tb), o);
        for (int q = 0; q < 4; q++) vst1q_f32(of + 4 * q, o[q]);
        memcpy(d + i, of, (n - i) * 4);
    }
}

static void ne_to_bf16(fp8_format f, const uint8_t *s, uint16_t *d, size_t n)
{
    tabs_t t = load_tabs(f);
    uint16x8_t w0, w1;
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        dec16_bf16(&t, vld1q_u8(s + i), &w0, &w1);
        vst1q_u16(d + i, w0); vst1q_u16(d + i + 8, w1);
    }
    if (i < n) {
        uint8_t tb[16] = {0}; uint16_t ob[16];
        memcpy(tb, s + i, n - i);
        dec16_bf16(&t, vld1q_u8(tb), &w0, &w1);
        vst1q_u16(ob, w0); vst1q_u16(ob + 8, w1);
        memcpy(d + i, ob, (n - i) * 2);
    }
}

static inline uint32x4_t enc4(fp8_format f, float32x4_t x, int sat)
{
    uint32x4_t u = vreinterpretq_u32_f32(x);
    uint32x4_t s = vandq_u32(vshrq_n_u32(u, 24), vdupq_n_u32(0x80));
    uint32x4_t a = vandq_u32(u, vdupq_n_u32(0x7fffffff));
    uint32x4_t nrm, sub, r, maxc, ovf, thr;
    if (f == FP8_E4M3) {
        nrm = vaddq_u32(vaddq_u32(a, vdupq_n_u32(0x7FFFF)), vandq_u32(vshrq_n_u32(a, 20), vdupq_n_u32(1)));
        nrm = vsubq_u32(vshrq_n_u32(nrm, 20), vdupq_n_u32(960));
        sub = vsubq_u32(vreinterpretq_u32_f32(vaddq_f32(vreinterpretq_f32_u32(a), vdupq_n_f32(16384.f))),
                        vdupq_n_u32(0x46800000));
        thr = vdupq_n_u32(0x3C7FFFFF); maxc = vdupq_n_u32(0x7E); ovf = vdupq_n_u32(sat ? 0x7E : 0x7F);
    } else {
        nrm = vaddq_u32(vaddq_u32(a, vdupq_n_u32(0xFFFFF)), vandq_u32(vshrq_n_u32(a, 21), vdupq_n_u32(1)));
        nrm = vsubq_u32(vshrq_n_u32(nrm, 21), vdupq_n_u32(448));
        sub = vsubq_u32(vreinterpretq_u32_f32(vaddq_f32(vreinterpretq_f32_u32(a), vdupq_n_f32(128.f))),
                        vdupq_n_u32(0x43000000));
        thr = vdupq_n_u32(0x387FFFFF); maxc = vdupq_n_u32(0x7B); ovf = vdupq_n_u32(sat ? 0x7B : 0x7C);
    }
    r = vbslq_u32(vcgtq_u32(a, thr), nrm, sub);
    r = vbslq_u32(vcgtq_u32(r, maxc), ovf, r);
    r = vbslq_u32(vcgtq_u32(a, vdupq_n_u32(0x7f800000)), vdupq_n_u32(0x7F), r);
    return vorrq_u32(r, s);
}

static inline uint8x16_t enc16(fp8_format f, const float *s, int sat)
{
    uint16x8_t p0 = vcombine_u16(vmovn_u32(enc4(f, vld1q_f32(s), sat)), vmovn_u32(enc4(f, vld1q_f32(s + 4), sat)));
    uint16x8_t p1 = vcombine_u16(vmovn_u32(enc4(f, vld1q_f32(s + 8), sat)), vmovn_u32(enc4(f, vld1q_f32(s + 12), sat)));
    return vcombine_u8(vmovn_u16(p0), vmovn_u16(p1));
}

static void ne_from_f32(fp8_format f, const float *s, uint8_t *d, size_t n, int sat)
{
    size_t i = 0;
    for (; i + 16 <= n; i += 16) vst1q_u8(d + i, enc16(f, s + i, sat));
    if (i < n) {
        float t[16] = {0}; uint8_t o[16];
        memcpy(t, s + i, (n - i) * 4);
        vst1q_u8(o, enc16(f, t, sat));
        memcpy(d + i, o, n - i);
    }
}

static float ne_dot(fp8_format fa, const uint8_t *a, fp8_format fb, const uint8_t *b, size_t n)
{
    tabs_t ta = load_tabs(fa), tb = load_tabs(fb);
    float32x4_t c[4] = {vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0)};
    float32x4_t x[4], y[4];
    for (size_t i = 0; i < n; i += 16) {
        uint8x16_t va, vb;
        if (n - i >= 16) { va = vld1q_u8(a + i); vb = vld1q_u8(b + i); }
        else {
            uint8_t t1[16] = {0}, t2[16] = {0};
            memcpy(t1, a + i, n - i); memcpy(t2, b + i, n - i);
            va = vld1q_u8(t1); vb = vld1q_u8(t2);
        }
        dec16_f32(&ta, va, x); dec16_f32(&tb, vb, y);
        for (int q = 0; q < 4; q++) c[q] = vfmaq_f32(c[q], x[q], y[q]);
    }
    return vaddvq_f32(vaddq_f32(vaddq_f32(c[0], c[1]), vaddq_f32(c[2], c[3])));
}

#define MR 8
#define NR 8
#define KC 256
/* Ap: [kc][8] (A micro-panel, column-major), Bp: [kc][8] */
static void kern8x8(size_t kc, const float *Ap, const float *Bp, float *C, size_t ldc,
                    float alpha, int accum, int mr, int nr)
{
    float32x4_t c[MR][2];
    for (int i = 0; i < MR; i++) c[i][0] = c[i][1] = vdupq_n_f32(0);
    for (size_t k = 0; k < kc; k++) {
        float32x4_t a0 = vld1q_f32(Ap + k * MR), a1 = vld1q_f32(Ap + k * MR + 4);
        float32x4_t b0 = vld1q_f32(Bp + k * NR), b1 = vld1q_f32(Bp + k * NR + 4);
#define ROW(i, av, l) c[i][0] = vfmaq_laneq_f32(c[i][0], b0, av, l); c[i][1] = vfmaq_laneq_f32(c[i][1], b1, av, l);
        ROW(0, a0, 0) ROW(1, a0, 1) ROW(2, a0, 2) ROW(3, a0, 3)
        ROW(4, a1, 0) ROW(5, a1, 1) ROW(6, a1, 2) ROW(7, a1, 3)
#undef ROW
    }
    float t[MR][NR];
    for (int i = 0; i < MR; i++) {
        vst1q_f32(t[i], vmulq_n_f32(c[i][0], alpha));
        vst1q_f32(t[i] + 4, vmulq_n_f32(c[i][1], alpha));
    }
    for (int i = 0; i < mr; i++)
        for (int j = 0; j < nr; j++)
            C[i * ldc + j] = accum ? C[i * ldc + j] + t[i][j] : t[i][j];
}

/* Small-M path (GEMV-like): decode B rows on the fly into an L1 buffer, no packing. */
#define SMALL_M 24
static void ne_gemm_smallm(fp8_format fa, fp8_format fb, size_t M, size_t N, size_t K, float alpha,
                           const uint8_t *A, size_t lda, const uint8_t *B, size_t ldb,
                           float *C, size_t ldc)
{
    size_t Kq = (K + 15) / 16 * 16, Mp = (M + 3) & ~(size_t)3;
    float *Af = calloc(Mp * Kq, 4), *bt = calloc(2 * Kq, 4);
    for (size_t i = 0; i < M; i++) ne_to_f32(fa, A + i * lda, Af + i * Kq, K);
    for (size_t j = 0; j < N; j += 2) {
        int nb = N - j >= 2 ? 2 : 1;
        ne_to_f32(fb, B + j * ldb, bt, K);
        if (nb == 2) ne_to_f32(fb, B + (j + 1) * ldb, bt + Kq, K); else memset(bt + Kq, 0, Kq * 4);
        for (size_t i = 0; i < M; i += 4) {
            float32x4_t c[4][2];
            for (int r = 0; r < 4; r++) c[r][0] = c[r][1] = vdupq_n_f32(0);
            const float *a = Af + i * Kq;
            for (size_t k = 0; k < Kq; k += 4) {
                float32x4_t b0 = vld1q_f32(bt + k), b1 = vld1q_f32(bt + Kq + k);
                for (int r = 0; r < 4; r++) {
                    float32x4_t x = vld1q_f32(a + r * Kq + k);
                    c[r][0] = vfmaq_f32(c[r][0], x, b0);
                    c[r][1] = vfmaq_f32(c[r][1], x, b1);
                }
            }
            for (int r = 0; r < 4 && i + r < M; r++) {
                C[(i + r) * ldc + j] = alpha * vaddvq_f32(c[r][0]);
                if (nb == 2) C[(i + r) * ldc + j + 1] = alpha * vaddvq_f32(c[r][1]);
            }
        }
    }
    free(Af); free(bt);
}

static void ne_gemm_nt(fp8_format fa, fp8_format fb, size_t M, size_t N, size_t K, float alpha,
                       const uint8_t *A, size_t lda, const uint8_t *B, size_t ldb,
                       float *C, size_t ldc)
{
    if (M <= SMALL_M) { ne_gemm_smallm(fa, fb, M, N, K, alpha, A, lda, B, ldb, C, ldc); return; }
    size_t Mp = (M + MR - 1) / MR * MR, Np = (N + NR - 1) / NR * NR;
    float *Ap = calloc(Mp * K + 16, 4), *Bp = calloc(Np * K + 16, 4), *row = malloc(K * 4 + 64);
    for (size_t i = 0; i < M; i++) {
        ne_to_f32(fa, A + i * lda, row, K);
        float *P = Ap + (i / MR) * K * MR + (i % MR);
        for (size_t k = 0; k < K; k++) P[k * MR] = row[k];
    }
    for (size_t j = 0; j < N; j++) {
        ne_to_f32(fb, B + j * ldb, row, K);
        float *P = Bp + (j / NR) * K * NR + (j % NR);
        for (size_t k = 0; k < K; k++) P[k * NR] = row[k];
    }
    for (size_t kb = 0; kb < K; kb += KC) {
        size_t kc = K - kb < KC ? K - kb : KC;
        for (size_t jb = 0; jb < N; jb += NR) {
            int nr = (int)(N - jb < NR ? N - jb : NR);
            for (size_t ib = 0; ib < M; ib += MR) {
                int mr = (int)(M - ib < MR ? M - ib : MR);
                kern8x8(kc, Ap + (ib / MR) * K * MR + kb * MR, Bp + (jb / NR) * K * NR + kb * NR,
                        C + ib * ldc + jb, ldc, alpha, kb > 0, mr, nr);
            }
        }
    }
    free(Ap); free(Bp); free(row);
}

#ifndef FP8_NEON_BF16
#if defined(__linux__)
#include <sys/auxv.h>
#ifndef HWCAP2_BF16
#define HWCAP2_BF16 (1 << 14)
#endif
static int has_bf16(void) { return (getauxval(AT_HWCAP2) & HWCAP2_BF16) != 0; }
#elif defined(__APPLE__)
#include <sys/sysctl.h>
static int has_bf16(void) { int v = 0; size_t l = sizeof v;
    return sysctlbyname("hw.optional.arm.FEAT_BF16", &v, &l, NULL, 0) == 0 && v; }
#else
static int has_bf16(void) { return 0; }
#endif
const fp8_backend *fp8_neon_bf16_impl(void) __attribute__((weak));
const fp8_backend *fp8_backend_neon_bf16(void)
{
    return (fp8_neon_bf16_impl && has_bf16()) ? fp8_neon_bf16_impl() : NULL;
}
static const fp8_backend neon_be = {
    "neon", ne_to_f32, ne_to_bf16, ne_from_f32, ne_dot, ne_gemm_nt
};
const fp8_backend *fp8_backend_neon(void) { tab_init(); return &neon_be; }
#else
/* ======== BF16 variant (FEAT_BF16: BFDOT), compiled with +bf16, selected at runtime ========
 * FP8 -> BF16 (TBL) then BFDOT: 2-way BF16 dot with FP32 accumulate, the NEON analogue of
 * VDPBF16PS.  Available on Neoverse V1/V2 (e.g. GCP C4A Axion), Apple M2 and later. */
#define BF(x) vreinterpretq_bf16_u16(x)

static float nb_dot(fp8_format fa, const uint8_t *a, fp8_format fb, const uint8_t *b, size_t n)
{
    tabs_t ta = load_tabs(fa), tb = load_tabs(fb);
    float32x4_t c0 = vdupq_n_f32(0), c1 = c0, c2 = c0, c3 = c0;
    uint16x8_t a0, a1, b0, b1;
    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        dec16_bf16(&ta, vld1q_u8(a + i), &a0, &a1); dec16_bf16(&tb, vld1q_u8(b + i), &b0, &b1);
        c0 = vbfdotq_f32(c0, BF(a0), BF(b0)); c1 = vbfdotq_f32(c1, BF(a1), BF(b1));
        dec16_bf16(&ta, vld1q_u8(a + i + 16), &a0, &a1); dec16_bf16(&tb, vld1q_u8(b + i + 16), &b0, &b1);
        c2 = vbfdotq_f32(c2, BF(a0), BF(b0)); c3 = vbfdotq_f32(c3, BF(a1), BF(b1));
    }
    for (; i < n; i += 16) {
        uint8_t t1[16] = {0}, t2[16] = {0};
        size_t m = n - i < 16 ? n - i : 16;
        memcpy(t1, a + i, m); memcpy(t2, b + i, m);
        dec16_bf16(&ta, vld1q_u8(t1), &a0, &a1); dec16_bf16(&tb, vld1q_u8(t2), &b0, &b1);
        c0 = vbfdotq_f32(c0, BF(a0), BF(b0)); c1 = vbfdotq_f32(c1, BF(a1), BF(b1));
    }
    return vaddvq_f32(vaddq_f32(vaddq_f32(c0, c1), vaddq_f32(c2, c3)));
}

static void nb_gemm_smallm(fp8_format fa, fp8_format fb, size_t M, size_t N, size_t K, float alpha,
                           const uint8_t *A, size_t lda, const uint8_t *B, size_t ldb,
                           float *C, size_t ldc)
{
    size_t Kq = (K + 15) / 16 * 16, Mp = (M + 3) & ~(size_t)3;
    uint16_t *Ab = calloc(Mp * Kq, 2), *bt = calloc(2 * Kq, 2);
    for (size_t i = 0; i < M; i++) ne_to_bf16(fa, A + i * lda, Ab + i * Kq, K);
    for (size_t j = 0; j < N; j += 2) {
        int nb = N - j >= 2 ? 2 : 1;
        ne_to_bf16(fb, B + j * ldb, bt, K);
        if (nb == 2) ne_to_bf16(fb, B + (j + 1) * ldb, bt + Kq, K); else memset(bt + Kq, 0, Kq * 2);
        for (size_t i = 0; i < M; i += 4) {
            float32x4_t c[4][2];
            for (int r = 0; r < 4; r++) c[r][0] = c[r][1] = vdupq_n_f32(0);
            const uint16_t *a = Ab + i * Kq;
            for (size_t k = 0; k < Kq; k += 8) {
                bfloat16x8_t b0 = BF(vld1q_u16(bt + k)), b1 = BF(vld1q_u16(bt + Kq + k));
                for (int r = 0; r < 4; r++) {
                    bfloat16x8_t x = BF(vld1q_u16(a + r * Kq + k));
                    c[r][0] = vbfdotq_f32(c[r][0], x, b0);
                    c[r][1] = vbfdotq_f32(c[r][1], x, b1);
                }
            }
            for (int r = 0; r < 4 && i + r < M; r++) {
                C[(i + r) * ldc + j] = alpha * vaddvq_f32(c[r][0]);
                if (nb == 2) C[(i + r) * ldc + j + 1] = alpha * vaddvq_f32(c[r][1]);
            }
        }
    }
    free(Ab); free(bt);
}

/* Ap: [kc/2][8] BF16 pairs (rows), Bp: [kc/2][8] BF16 pairs (cols). 8x8 tile, 16 BFDOT per K-pair. */
static void nb_kern8x8(size_t kc, const uint16_t *Ap, const uint16_t *Bp, float *C, size_t ldc,
                       float alpha, int accum, int mr, int nr)
{
    float32x4_t c[8][2];
    for (int i = 0; i < 8; i++) c[i][0] = c[i][1] = vdupq_n_f32(0);
    for (size_t kk = 0; kk < kc / 2; kk++) {
        bfloat16x8_t a0 = BF(vld1q_u16(Ap + kk * 16)), a1 = BF(vld1q_u16(Ap + kk * 16 + 8));
        bfloat16x8_t b0 = BF(vld1q_u16(Bp + kk * 16)), b1 = BF(vld1q_u16(Bp + kk * 16 + 8));
#define ROW(i, av, l) c[i][0] = vbfdotq_laneq_f32(c[i][0], b0, av, l); c[i][1] = vbfdotq_laneq_f32(c[i][1], b1, av, l);
        ROW(0, a0, 0) ROW(1, a0, 1) ROW(2, a0, 2) ROW(3, a0, 3)
        ROW(4, a1, 0) ROW(5, a1, 1) ROW(6, a1, 2) ROW(7, a1, 3)
#undef ROW
    }
    float t[8][8];
    for (int i = 0; i < 8; i++) {
        vst1q_f32(t[i], vmulq_n_f32(c[i][0], alpha));
        vst1q_f32(t[i] + 4, vmulq_n_f32(c[i][1], alpha));
    }
    for (int i = 0; i < mr; i++)
        for (int j = 0; j < nr; j++)
            C[i * ldc + j] = accum ? C[i * ldc + j] + t[i][j] : t[i][j];
}

static void nb_pack(fp8_format f, const uint8_t *X, size_t ldx, size_t R, size_t K, size_t Kp,
                    uint16_t *P, uint16_t *row)
{   /* layout [r/8][k/2][r%8][2] */
    for (size_t r = 0; r < R; r++) {
        row[Kp - 1] = 0;
        ne_to_bf16(f, X + r * ldx, row, K);
        uint32_t *D = (uint32_t *)(P + (r / 8) * Kp * 8) + (r % 8);
        const uint32_t *s32 = (const uint32_t *)row;
        for (size_t kk = 0; kk < Kp / 2; kk++) D[kk * 8] = s32[kk];
    }
}

static void nb_gemm_nt(fp8_format fa, fp8_format fb, size_t M, size_t N, size_t K, float alpha,
                       const uint8_t *A, size_t lda, const uint8_t *B, size_t ldb,
                       float *C, size_t ldc)
{
    if (M <= SMALL_M) { nb_gemm_smallm(fa, fb, M, N, K, alpha, A, lda, B, ldb, C, ldc); return; }
    size_t Kp = (K + 1) & ~(size_t)1, Mp = (M + 7) / 8 * 8, Np = (N + 7) / 8 * 8;
    uint16_t *Ap = calloc(Mp * Kp + 16, 2), *Bp = calloc(Np * Kp + 16, 2), *row = calloc(Kp + 16, 2);
    nb_pack(fa, A, lda, M, K, Kp, Ap, row);
    nb_pack(fb, B, ldb, N, K, Kp, Bp, row);
    for (size_t kb = 0; kb < Kp; kb += KC) {
        size_t kc = Kp - kb < KC ? Kp - kb : KC;
        for (size_t jb = 0; jb < N; jb += 8) {
            int nr = (int)(N - jb < 8 ? N - jb : 8);
            for (size_t ib = 0; ib < M; ib += 8) {
                int mr = (int)(M - ib < 8 ? M - ib : 8);
                nb_kern8x8(kc, Ap + (ib / 8) * Kp * 8 + kb * 8, Bp + (jb / 8) * Kp * 8 + kb * 8,
                           C + ib * ldc + jb, ldc, alpha, kb > 0, mr, nr);
            }
        }
    }
    free(Ap); free(Bp); free(row);
}

static const fp8_backend neon_bf16_be = {
    "neon_bf16", ne_to_f32, ne_to_bf16, ne_from_f32, nb_dot, nb_gemm_nt
};
const fp8_backend *fp8_neon_bf16_impl(void) { tab_init(); return &neon_bf16_be; }
#endif
#endif
