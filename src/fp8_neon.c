/* AArch64 NEON backend.
 * Decode: 128-entry byte tables (low/high byte of BF16) via TBL/TBX on 4-register
 *   tables (64 entries each); ZIP gives BF16 in order; SHLL #16 gives FP32.
 * Encode: same integer-RNE + FADD-magic scheme as x86 (assumes FPCR.FZ=0, RN mode,
 *   the default on macOS/Linux).
 * Dot/GEMM: see the section below.  Future: Armv9.5 FP8 FDOT/FMLALB as another backend. */
#include "fp8.h"
#ifdef __aarch64__
#include <arm_neon.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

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

/* ===================== dot / GEMV / GEMM =====================
 * "Scaled FP16" decode: FP8 -> FP16 bit pattern with plain integer ops, no table.
 *   E5M2 : h = v << 8                  (E5M2 is exactly the top byte of FP16)
 *   E4M3 : h = s<<15 | (v&0x7F)<<7     (= value * 2^-8, exact incl. subnormals)
 * The 2^8 per E4M3 operand is folded into the final scale.  E4M3 NaN (S.1111.111) would
 * decode to a finite value, so rows containing it are detected with a byte scan and the
 * affected outputs are set to NaN.  E5M2 Inf/NaN decode natively.
 * Baseline : FP16 -> FP32 with FCVTL, FP32 FMA.
 * +FHM     : FMLAL/FMLAL2 (FP16 x FP16 -> FP32 exact products, FP32 accumulate), no FCVTL.
 * GEMM (large M) : packed panels; FP32 FMA 8x8 (baseline) or BFDOT 8x8 (+BF16). */
#if defined(FP8_NEON_BF16) && defined(__ARM_FEATURE_FP16_FML)
#define USE_FHM 1
#else
#define USE_FHM 0
#endif

static inline void dec16_h(fp8_format f, uint8x16_t v, uint16x8_t *h0, uint16x8_t *h1)
{
    if (f == FP8_E5M2) {   /* E5M2 is the top byte of FP16 */
        *h0 = vshll_n_u8(vget_low_u8(v), 8);
        *h1 = vshll_high_n_u8(v, 8);
        return;
    }
    /* E4M3: signed widen-shift puts sign in bits 15 and 14 (bit 14 = sign-extension), mag<<7 below;
     * clearing bit 14 gives s<<15 | mag<<7.  2 instructions per 8 elements. */
    int8x16_t sv = vreinterpretq_s8_u8(v);
    const uint16x8_t b14 = vdupq_n_u16(0x4000);
    *h0 = vbicq_u16(vreinterpretq_u16_s16(vshll_n_s8(vget_low_s8(sv), 7)), b14);
    *h1 = vbicq_u16(vreinterpretq_u16_s16(vshll_high_n_s8(sv, 7)), b14);
}
static inline void dec16_hf32(fp8_format f, uint8x16_t v, float32x4_t y[4])
{
    uint16x8_t h0, h1;
    dec16_h(f, v, &h0, &h1);
    float16x8_t a = vreinterpretq_f16_u16(h0), b = vreinterpretq_f16_u16(h1);
    y[0] = vcvt_f32_f16(vget_low_f16(a)); y[1] = vcvt_high_f32_f16(a);
    y[2] = vcvt_f32_f16(vget_low_f16(b)); y[3] = vcvt_high_f32_f16(b);
}
static inline uint8x16_t ld16z(const uint8_t *p, size_t n)  /* load up to 16, zero-fill */
{
    if (n >= 16) return vld1q_u8(p);
    uint8_t t[16] = {0}; memcpy(t, p, n); return vld1q_u8(t);
}
static int nan_e4m3(const uint8_t *p, size_t n)
{
    uint8x16_t m = vdupq_n_u8(0), hi = vdupq_n_u8(0x80);
    size_t i = 0;
    for (; i + 16 <= n; i += 16) m = vmaxq_u8(m, vorrq_u8(vld1q_u8(p + i), hi));
    int r = vmaxvq_u8(m) == 0xFF;
    for (; i < n; i++) r |= (p[i] & 0x7F) == 0x7F;
    return r;
}
static inline float fmt_scale(fp8_format fa, fp8_format fb)
{
    return (fa == FP8_E4M3 ? 256.f : 1.f) * (fb == FP8_E4M3 ? 256.f : 1.f);
}
static inline int has_nan(fp8_format f, const uint8_t *p, size_t n) { return f == FP8_E4M3 && nan_e4m3(p, n); }

static float ne_dot(fp8_format fa, const uint8_t *a, fp8_format fb, const uint8_t *b, size_t n)
{
    float32x4_t c[8];
    for (int q = 0; q < 8; q++) c[q] = vdupq_n_f32(0);
    size_t i = 0;
#if USE_FHM
    for (; i < n; i += 32) {
        uint16x8_t a0, a1, b0, b1;
        dec16_h(fa, ld16z(a + i, n - i), &a0, &a1); dec16_h(fb, ld16z(b + i, n - i), &b0, &b1);
        float16x8_t x0 = vreinterpretq_f16_u16(a0), x1 = vreinterpretq_f16_u16(a1);
        float16x8_t y0 = vreinterpretq_f16_u16(b0), y1 = vreinterpretq_f16_u16(b1);
        c[0] = vfmlalq_low_f16(c[0], x0, y0); c[1] = vfmlalq_high_f16(c[1], x0, y0);
        c[2] = vfmlalq_low_f16(c[2], x1, y1); c[3] = vfmlalq_high_f16(c[3], x1, y1);
        if (i + 16 >= n) break;
        dec16_h(fa, ld16z(a + i + 16, n - i - 16), &a0, &a1); dec16_h(fb, ld16z(b + i + 16, n - i - 16), &b0, &b1);
        x0 = vreinterpretq_f16_u16(a0); x1 = vreinterpretq_f16_u16(a1);
        y0 = vreinterpretq_f16_u16(b0); y1 = vreinterpretq_f16_u16(b1);
        c[4] = vfmlalq_low_f16(c[4], x0, y0); c[5] = vfmlalq_high_f16(c[5], x0, y0);
        c[6] = vfmlalq_low_f16(c[6], x1, y1); c[7] = vfmlalq_high_f16(c[7], x1, y1);
    }
#else
    for (; i < n; i += 32) {
        float32x4_t x[4], y[4];
        dec16_hf32(fa, ld16z(a + i, n - i), x); dec16_hf32(fb, ld16z(b + i, n - i), y);
        for (int q = 0; q < 4; q++) c[q] = vfmaq_f32(c[q], x[q], y[q]);
        if (i + 16 >= n) break;
        dec16_hf32(fa, ld16z(a + i + 16, n - i - 16), x); dec16_hf32(fb, ld16z(b + i + 16, n - i - 16), y);
        for (int q = 0; q < 4; q++) c[4 + q] = vfmaq_f32(c[4 + q], x[q], y[q]);
    }
#endif
    for (int q = 0; q < 4; q++) c[q] = vaddq_f32(c[q], c[q + 4]);
    float r = vaddvq_f32(vaddq_f32(vaddq_f32(c[0], c[1]), vaddq_f32(c[2], c[3]))) * fmt_scale(fa, fb);
    if (has_nan(fa, a, n) || has_nan(fb, b, n)) return NAN;
    return r;
}

/* ---- small-M (GEMV-like) ----
 * A rows are decoded once (scaled FP16 with FHM, scaled FP32 otherwise).  Two ways to feed B:
 *   reg : decode B in registers right before use (best when M <= 4: one A block, no store/load)
 *   buf : decode a K-chunk of a B row pair once into an L1 buffer and reuse it for all M rows
 *         (avoids re-decoding B for every 4-row block of A; matters when FCVTL is slow, e.g. N1)
 * Default: reg (GCP measurements, see CHANGELOG v0.3.1).  Env FP8_SMALLM_MODE=reg|buf forces one. */
#define SMALL_M 24
#define KCH 512
#if USE_FHM
typedef uint16_t adec_t;   /* scaled FP16 */
#define ADEC_PER_16 2      /* vectors per 16 elements */
static inline void dec_store16(fp8_format f, uint8x16_t v, adec_t *d)
{
    uint16x8_t h0, h1;
    dec16_h(f, v, &h0, &h1);
    vst1q_u16(d, h0); vst1q_u16(d + 8, h1);
}
#else
typedef float adec_t;      /* scaled FP32 */
static inline void dec_store16(fp8_format f, uint8x16_t v, adec_t *d)
{
    float32x4_t y[4];
    dec16_hf32(f, v, y);
    for (int q = 0; q < 4; q++) vst1q_f32(d + 4 * q, y[q]);
}
#endif
static void dec_row(fp8_format f, const uint8_t *s, adec_t *d, size_t K, size_t Kq)
{
    size_t k = 0;
    for (; k + 16 <= K; k += 16) dec_store16(f, vld1q_u8(s + k), d + k);
    for (; k < Kq; k += 16) dec_store16(f, ld16z(s + k, k < K ? K - k : 0), d + k);
}

/* one 16-element step for MB rows of A against two B vectors (already decoded) */
#if USE_FHM
typedef struct { float16x8_t v[2]; } bvec_t;
static inline bvec_t bvec_from_u8(fp8_format f, uint8x16_t v)
{
    uint16x8_t h0, h1; dec16_h(f, v, &h0, &h1);
    bvec_t r = {{vreinterpretq_f16_u16(h0), vreinterpretq_f16_u16(h1)}}; return r;
}
static inline bvec_t bvec_load(const adec_t *p)
{
    bvec_t r = {{vreinterpretq_f16_u16(vld1q_u16(p)), vreinterpretq_f16_u16(vld1q_u16(p + 8))}}; return r;
}
#define NACC(MB) ((MB) <= 2 ? 4 : 2)
static inline __attribute__((always_inline))
void step16(const int MB, float32x4_t c[4][2][4], const adec_t *A, size_t Kq, size_t k, bvec_t P, bvec_t Q)
{
    const int NA = NACC(MB);
    for (int r = 0; r < MB; r++) {
        float16x8_t x0 = vreinterpretq_f16_u16(vld1q_u16(A + r * Kq + k));
        float16x8_t x1 = vreinterpretq_f16_u16(vld1q_u16(A + r * Kq + k + 8));
        c[r][0][0] = vfmlalq_low_f16(c[r][0][0], x0, P.v[0]);
        c[r][0][1] = vfmlalq_high_f16(c[r][0][1], x0, P.v[0]);
        c[r][0][2 % NA] = vfmlalq_low_f16(c[r][0][2 % NA], x1, P.v[1]);
        c[r][0][3 % NA] = vfmlalq_high_f16(c[r][0][3 % NA], x1, P.v[1]);
        c[r][1][0] = vfmlalq_low_f16(c[r][1][0], x0, Q.v[0]);
        c[r][1][1] = vfmlalq_high_f16(c[r][1][1], x0, Q.v[0]);
        c[r][1][2 % NA] = vfmlalq_low_f16(c[r][1][2 % NA], x1, Q.v[1]);
        c[r][1][3 % NA] = vfmlalq_high_f16(c[r][1][3 % NA], x1, Q.v[1]);
    }
}
#else
typedef struct { float32x4_t v[4]; } bvec_t;
static inline bvec_t bvec_from_u8(fp8_format f, uint8x16_t v) { bvec_t r; dec16_hf32(f, v, r.v); return r; }
static inline bvec_t bvec_load(const adec_t *p)
{
    bvec_t r = {{vld1q_f32(p), vld1q_f32(p + 4), vld1q_f32(p + 8), vld1q_f32(p + 12)}}; return r;
}
#define NACC(MB) ((MB) <= 2 ? 4 : 2)
static inline __attribute__((always_inline))
void step16(const int MB, float32x4_t c[4][2][4], const adec_t *A, size_t Kq, size_t k, bvec_t P, bvec_t Q)
{
    const int NA = NACC(MB);
    for (int r = 0; r < MB; r++)
        for (int q = 0; q < 4; q++) {
            float32x4_t x = vld1q_f32(A + r * Kq + k + 4 * q);
            c[r][0][q % NA] = vfmaq_f32(c[r][0][q % NA], x, P.v[q]);
            c[r][1][q % NA] = vfmaq_f32(c[r][1][q % NA], x, Q.v[q]);
        }
}
#endif

static inline __attribute__((always_inline))
void acc_zero(const int MB, float32x4_t c[4][2][4])
{
    for (int r = 0; r < MB; r++) for (int j = 0; j < 2; j++) for (int q = 0; q < 4; q++) c[r][j][q] = vdupq_n_f32(0);
}
static inline __attribute__((always_inline))
void acc_reduce(const int MB, float32x4_t c[4][2][4], float out[4][2])
{
    const int NA = NACC(MB);
    for (int r = 0; r < MB; r++)
        for (int j = 0; j < 2; j++) {
            float32x4_t t = vaddq_f32(c[r][j][0], c[r][j][1]);
            if (NA == 4) t = vaddq_f32(t, vaddq_f32(c[r][j][2], c[r][j][3]));
            out[r][j] = vaddvq_f32(t);
        }
}

/* reg mode: B decoded in registers straight from FP8 */
static inline __attribute__((always_inline))
void blk_reg(const int MB, fp8_format fb, const adec_t *A, size_t Kq,
             const uint8_t *b0, const uint8_t *b1, size_t K, float out[4][2])
{
    float32x4_t c[4][2][4];
    acc_zero(MB, c);
    size_t k = 0, K16 = K & ~(size_t)15;
    for (; k < K16; k += 16)
        step16(MB, c, A, Kq, k, bvec_from_u8(fb, vld1q_u8(b0 + k)), bvec_from_u8(fb, vld1q_u8(b1 + k)));
    if (k < K)
        step16(MB, c, A, Kq, k, bvec_from_u8(fb, ld16z(b0 + k, K - k)), bvec_from_u8(fb, ld16z(b1 + k, K - k)));
    acc_reduce(MB, c, out);
}
/* buf mode: B chunk already decoded into bt0/bt1 (n16 elements, zero padded) */
static inline __attribute__((always_inline))
void blk_buf(const int MB, const adec_t *A, size_t Kq, const adec_t *bt0, const adec_t *bt1,
             size_t n16, float out[4][2])
{
    float32x4_t c[4][2][4];
    acc_zero(MB, c);
    for (size_t k = 0; k < n16; k += 16) step16(MB, c, A, Kq, k, bvec_load(bt0 + k), bvec_load(bt1 + k));
    acc_reduce(MB, c, out);
}

typedef struct {
    fp8_format fb; size_t M, N, K, Kq, ldb, ldc; float scale; int buf;
    const adec_t *Ad; const uint8_t *anan, *B; float *C;
    const uint8_t *bnan;     /* pre-computed per-row NaN flags (packed B) or NULL */
} gemv_ctx;

#define DISPATCH_MB(mb, CALL) switch (mb) { case 1: CALL(1); break; case 2: CALL(2); break; \
                                            case 3: CALL(3); break; default: CALL(4); break; }

static void gemv_range(void *vp, size_t pb, size_t pe)   /* units = pairs of B rows */
{
    const gemv_ctx *g = vp;
    float out[4][2];
    adec_t *bt = g->buf ? malloc(2 * KCH * sizeof(adec_t) + 64) : NULL;
    float *acc = g->buf ? malloc(g->M * 2 * sizeof(float)) : NULL;
    for (size_t p = pb; p < pe; p++) {
        size_t j = 2 * p;
        int nb = j + 1 < g->N ? 2 : 1;
        const uint8_t *b0 = g->B + j * g->ldb, *b1 = nb == 2 ? b0 + g->ldb : b0;
        int bn0, bn1;
        if (g->bnan) { bn0 = g->bnan[j]; bn1 = nb == 2 && g->bnan[j + 1]; }
        else { bn0 = has_nan(g->fb, b0, g->K); bn1 = nb == 2 && has_nan(g->fb, b1, g->K); }
        if (!g->buf) {
            for (size_t i = 0; i < g->M; i += 4) {
                int mb = g->M - i < 4 ? (int)(g->M - i) : 4;
                const adec_t *a = g->Ad + i * g->Kq;
#define CALL(MB) blk_reg(MB, g->fb, a, g->Kq, b0, b1, g->K, out)
                DISPATCH_MB(mb, CALL)
#undef CALL
                for (int r = 0; r < mb; r++) {
                    float *c = g->C + (i + r) * g->ldc + j;
                    int an = g->anan[i + r];
                    c[0] = (an || bn0) ? NAN : out[r][0] * g->scale;
                    if (nb == 2) c[1] = (an || bn1) ? NAN : out[r][1] * g->scale;
                }
            }
            continue;
        }
        memset(acc, 0, g->M * 2 * sizeof(float));
        for (size_t k0 = 0; k0 < g->K; k0 += KCH) {
            size_t kn = g->K - k0 < KCH ? g->K - k0 : KCH, n16 = (kn + 15) & ~(size_t)15;
            dec_row(g->fb, b0 + k0, bt, kn, n16);
            dec_row(g->fb, b1 + k0, bt + KCH, kn, n16);
            for (size_t i = 0; i < g->M; i += 4) {
                int mb = g->M - i < 4 ? (int)(g->M - i) : 4;
                const adec_t *a = g->Ad + i * g->Kq + k0;
#define CALL(MB) blk_buf(MB, a, g->Kq, bt, bt + KCH, n16, out)
                DISPATCH_MB(mb, CALL)
#undef CALL
                for (int r = 0; r < mb; r++) { acc[(i + r) * 2] += out[r][0]; acc[(i + r) * 2 + 1] += out[r][1]; }
            }
        }
        for (size_t i = 0; i < g->M; i++) {
            float *c = g->C + i * g->ldc + j;
            int an = g->anan[i];
            c[0] = (an || bn0) ? NAN : acc[i * 2] * g->scale;
            if (nb == 2) c[1] = (an || bn1) ? NAN : acc[i * 2 + 1] * g->scale;
        }
    }
    free(bt); free(acc);
}

/* Kl: elements to run over (== K, or the zero-padded row length for packed B); bnan: optional flags */
static void ne_gemm_smallm_ex(fp8_format fa, fp8_format fb, size_t M, size_t N, size_t K, size_t Kl,
                              float alpha, const uint8_t *A, size_t lda, const uint8_t *B, size_t ldb,
                              float *C, size_t ldc, const uint8_t *bnan)
{
    size_t Kq = (Kl + 15) / 16 * 16;
    const char *mode = getenv("FP8_SMALLM_MODE");
    /* GCP v0.3.0 / v0.3.1: reg is as fast or faster than buf for every M <= 24 on C4A and T2A
     * (buf only ties at M=24), so reg is the default; buf stays available for tuning. */
    int buf = (mode && *mode) ? !strcmp(mode, "buf") : 0;
    adec_t *Ad = malloc(M * Kq * sizeof(adec_t) + 64);
    uint8_t *anan = malloc(M + 1);
    for (size_t i = 0; i < M; i++) { dec_row(fa, A + i * lda, Ad + i * Kq, K, Kq); anan[i] = (uint8_t)has_nan(fa, A + i * lda, K); }
    gemv_ctx g = {fb, M, N, Kl, Kq, ldb, ldc, alpha * fmt_scale(fa, fb), buf, Ad, anan, B, C, bnan};
    fp8_parallel_for((N + 1) / 2, fp8_grain(2 * M * K, 16), gemv_range, &g);
    free(Ad); free(anan);
}
static void ne_gemm_smallm(fp8_format fa, fp8_format fb, size_t M, size_t N, size_t K, float alpha,
                           const uint8_t *A, size_t lda, const uint8_t *B, size_t ldb,
                           float *C, size_t ldc)
{
    ne_gemm_smallm_ex(fa, fb, M, N, K, K, alpha, A, lda, B, ldb, C, ldc, NULL);
}

/* ---- large M: packed panels, 8x8 tiles, parallel over B panels ---- */
#define MR 8
#define NR 8
#define KC 256

typedef struct {
    fp8_format f; const uint8_t *X; size_t ldx, K, Kp; void *P;
} pack_ctx;

typedef struct {
    size_t M, N, Kp; float alpha; const void *Ap, *Bp; float *C; size_t ldc;
} tile_ctx;

#ifndef FP8_NEON_BF16
/* FP32 panels: [r/8][k][r%8] */
static void pack_f32_range(void *vp, size_t rb, size_t re)
{
    const pack_ctx *c = vp;
    float *row = malloc(c->K * 4 + 64);
    for (size_t r = rb; r < re; r++) {
        ne_to_f32(c->f, c->X + r * c->ldx, row, c->K);
        float *P = (float *)c->P + (r / 8) * c->Kp * 8 + (r % 8);
        for (size_t k = 0; k < c->K; k++) P[k * 8] = row[k];
    }
    free(row);
}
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
static void tiles_range(void *vp, size_t pb, size_t pe)
{
    const tile_ctx *t = vp;
    const float *Ap = t->Ap, *Bp = t->Bp;
    size_t K = t->Kp;
    for (size_t p = pb; p < pe; p++) {
        size_t jb = p * NR;
        int nr = (int)(t->N - jb < NR ? t->N - jb : NR);
        for (size_t kb = 0; kb < K; kb += KC) {
            size_t kc = K - kb < KC ? K - kb : KC;
            for (size_t ib = 0; ib < t->M; ib += MR) {
                int mr = (int)(t->M - ib < MR ? t->M - ib : MR);
                kern8x8(kc, Ap + (ib / MR) * K * MR + kb * MR, Bp + p * K * NR + kb * NR,
                        t->C + ib * t->ldc + jb, t->ldc, t->alpha, kb > 0, mr, nr);
            }
        }
    }
}
#define ELEM_T float
#define PACK_RANGE pack_f32_range
#define KPAD(K) (K)
#else
/* BF16 pair panels: [r/8][k/2][r%8][2] */
#define BF(x) vreinterpretq_bf16_u16(x)
static void pack_bf16_range(void *vp, size_t rb, size_t re)
{
    const pack_ctx *c = vp;
    uint16_t *row = calloc(c->Kp + 16, 2);
    for (size_t r = rb; r < re; r++) {
        row[c->Kp - 1] = 0;
        ne_to_bf16(c->f, c->X + r * c->ldx, row, c->K);
        uint32_t *D = (uint32_t *)((uint16_t *)c->P + (r / 8) * c->Kp * 8) + (r % 8);
        const uint32_t *s32 = (const uint32_t *)row;
        for (size_t kk = 0; kk < c->Kp / 2; kk++) D[kk * 8] = s32[kk];
    }
    free(row);
}
static void kern8x8(size_t kc, const uint16_t *Ap, const uint16_t *Bp, float *C, size_t ldc,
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
static void tiles_range(void *vp, size_t pb, size_t pe)
{
    const tile_ctx *t = vp;
    const uint16_t *Ap = t->Ap, *Bp = t->Bp;
    size_t Kp = t->Kp;
    for (size_t p = pb; p < pe; p++) {
        size_t jb = p * 8;
        int nr = (int)(t->N - jb < 8 ? t->N - jb : 8);
        for (size_t kb = 0; kb < Kp; kb += KC) {
            size_t kc = Kp - kb < KC ? Kp - kb : KC;
            for (size_t ib = 0; ib < t->M; ib += 8) {
                int mr = (int)(t->M - ib < 8 ? t->M - ib : 8);
                kern8x8(kc, Ap + (ib / 8) * Kp * 8 + kb * 8, Bp + p * Kp * 8 + kb * 8,
                        t->C + ib * t->ldc + jb, t->ldc, t->alpha, kb > 0, mr, nr);
            }
        }
    }
}
#define ELEM_T uint16_t
#define PACK_RANGE pack_bf16_range
#define KPAD(K) (((K) + 1) & ~(size_t)1)
#endif

static void ne_gemm_nt(fp8_format fa, fp8_format fb, size_t M, size_t N, size_t K, float alpha,
                       const uint8_t *A, size_t lda, const uint8_t *B, size_t ldb,
                       float *C, size_t ldc)
{
    if (M <= SMALL_M) { ne_gemm_smallm(fa, fb, M, N, K, alpha, A, lda, B, ldb, C, ldc); return; }
    size_t Kp = KPAD(K), Mp = (M + 7) / 8 * 8, Np = (N + 7) / 8 * 8;
    ELEM_T *Ap = calloc(Mp * Kp + 16, sizeof(ELEM_T)), *Bp = calloc(Np * Kp + 16, sizeof(ELEM_T));
    pack_ctx pa = {fa, A, lda, K, Kp, Ap}, pb = {fb, B, ldb, K, Kp, Bp};
    fp8_parallel_for(M, fp8_grain(K * 16, 8), PACK_RANGE, &pa);
    fp8_parallel_for(N, fp8_grain(K * 16, 8), PACK_RANGE, &pb);
    tile_ctx t = {M, N, Kp, alpha, Ap, Bp, C, ldc};
    fp8_parallel_for(Np / 8, fp8_grain(8 * M * Kp, 1), tiles_range, &t);
    free(Ap); free(Bp);
}

static void ne_pack_panels(fp8_packed_b *P)
{
    size_t Kp = KPAD(P->K), Np = (P->N + 7) / 8 * 8;
    P->panel_bytes = (Np * Kp + 16) * sizeof(ELEM_T);
    P->panels = calloc(Np * Kp + 16, sizeof(ELEM_T));
    if (!P->panels) { P->panel_bytes = 0; return; }
    pack_ctx pb = {P->f, P->raw, P->ldk, P->K, Kp, P->panels};
    fp8_parallel_for(P->N, fp8_grain(P->K * 16, 8), PACK_RANGE, &pb);
}
static void ne_gemm_packed(fp8_format fa, size_t M, const uint8_t *A, size_t lda,
                           const fp8_packed_b *P, float alpha, float *C, size_t ldc)
{
    size_t N = P->N, K = P->K;
    if (M <= SMALL_M) {   /* zero-padded rows: no tails; NaN flags pre-computed */
        ne_gemm_smallm_ex(fa, P->f, M, N, K, P->ldk, alpha, A, lda, P->raw, P->ldk, C, ldc, P->nan);
        return;
    }
    if (!P->panels) { ne_gemm_nt(fa, P->f, M, N, K, alpha, A, lda, P->raw, P->ldk, C, ldc); return; }
    size_t Kp = KPAD(K), Mp = (M + 7) / 8 * 8, Np = (N + 7) / 8 * 8;
    ELEM_T *Ap = calloc(Mp * Kp + 16, sizeof(ELEM_T));
    pack_ctx pa = {fa, A, lda, K, Kp, Ap};
    fp8_parallel_for(M, fp8_grain(K * 16, 8), PACK_RANGE, &pa);
    tile_ctx t = {M, N, Kp, alpha, Ap, P->panels, C, ldc};
    fp8_parallel_for(Np / 8, fp8_grain(8 * M * Kp, 1), tiles_range, &t);
    free(Ap);
}

#ifndef FP8_NEON_BF16
#if defined(__linux__)
#include <sys/auxv.h>
#ifndef HWCAP2_BF16
#define HWCAP2_BF16 (1 << 14)
#endif
#ifndef HWCAP_ASIMDFHM
#define HWCAP_ASIMDFHM (1 << 23)
#endif
static int has_v86(void) { return (getauxval(AT_HWCAP2) & HWCAP2_BF16) && (getauxval(AT_HWCAP) & HWCAP_ASIMDFHM); }
#elif defined(__APPLE__)
#include <sys/sysctl.h>
static int sysflag(const char *n) { int v = 0; size_t l = sizeof v; return sysctlbyname(n, &v, &l, NULL, 0) == 0 && v; }
static int has_v86(void) { return sysflag("hw.optional.arm.FEAT_BF16") && sysflag("hw.optional.arm.FEAT_FHM"); }
#else
static int has_v86(void) { return 0; }
#endif
/* strong reference: fp8_neon_bf16.c is always linked (returns NULL if built without +bf16) */
const fp8_backend *fp8_neon_bf16_impl(void);
const fp8_backend *fp8_backend_neon_bf16(void)
{
    if (getenv("FP8_NO_BF16") || !has_v86()) return NULL;
    return fp8_neon_bf16_impl();
}
static const fp8_backend neon_be = {
    "neon", ne_to_f32, ne_to_bf16, ne_from_f32, ne_dot, ne_gemm_nt, ne_pack_panels, ne_gemm_packed
};
const fp8_backend *fp8_backend_neon(void) { tab_init(); return &neon_be; }
#else
static const fp8_backend neon_bf16_be = {
    "neon_bf16", ne_to_f32, ne_to_bf16, ne_from_f32, ne_dot, ne_gemm_nt, ne_pack_panels, ne_gemm_packed
};
const fp8_backend *fp8_neon_bf16_impl(void) { tab_init(); return &neon_bf16_be; }
#endif
#endif /* __aarch64__ */
