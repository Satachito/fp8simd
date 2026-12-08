/* Scalar reference implementation + scalar (LUT-based) backend + threading helper. */
#define _GNU_SOURCE
#include "fp8.h"
#include <pthread.h>
#include <unistd.h>
#include <math.h>
#include <string.h>
#include <stdlib.h>

static inline uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static inline float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

/* ---------------- reference decode (straight from the spec) ---------------- */
float fp8_ref_to_f32(fp8_format f, uint8_t v)
{
    int s = v >> 7;
    float r;
    if (f == FP8_E4M3) {
        int e = (v >> 3) & 15, m = v & 7;
        if (e == 15 && m == 7) r = NAN;
        else if (e == 0)       r = ldexpf((float)m, -9);          /* m/8 * 2^-6 */
        else                   r = ldexpf((float)(8 + m), e - 10); /* (1+m/8)*2^(e-7) */
    } else {
        int e = (v >> 2) & 31, m = v & 3;
        if (e == 31)     r = m ? NAN : INFINITY;
        else if (e == 0) r = ldexpf((float)m, -16);
        else             r = ldexpf((float)(4 + m), e - 17);
    }
    return s ? -r : r;
}

uint16_t fp8_ref_to_bf16(fp8_format f, uint8_t v)
{
    float x = fp8_ref_to_f32(f, v);
    uint32_t u = f2u(x);
    if (x != x) return (uint16_t)((u >> 16) | 0x0040); /* quiet NaN, keep sign */
    return (uint16_t)(u >> 16);                         /* exact: low 16 bits are 0 */
}

/* RNE of mant * 2^-shift (integer result) */
static uint32_t rne_shift(uint32_t mant, int shift)
{
    if (shift >= 32) return 0;
    uint32_t q = mant >> shift, rem = mant & ((1u << shift) - 1), half = 1u << (shift - 1);
    if (rem > half || (rem == half && (q & 1))) q++;
    return q;
}

/* ---------------- reference encode (integer arithmetic only) ----------------
 * Normal range: round FP32 mantissa to M bits with RNE (carry into exponent is
 * automatically correct).  Subnormal range: integer RNE of |x| / min_subnormal. */
uint8_t fp8_ref_from_f32(fp8_format f, float x, int sat)
{
    uint32_t u = f2u(x), a = u & 0x7fffffffu;
    uint8_t  s = (uint8_t)((u >> 24) & 0x80);
    int      e = (int)(a >> 23);
    uint32_t mant = (e ? ((a & 0x7fffffu) | 0x800000u) : (a & 0x7fffffu));
    int      ee = e ? e : 1;
    if (f == FP8_E4M3) {
        const uint8_t ovf = sat ? 0x7E : 0x7F;
        if (a > 0x7f800000u) return s | 0x7F;
        if (a == 0x7f800000u) return s | ovf;
        if (a >= 0x3C800000u) {                       /* |x| >= 2^-6 : normal */
            uint32_t r = (a + 0x7FFFFu + ((a >> 20) & 1)) >> 20;
            r -= (127 - 7) << 3;
            return r > 0x7E ? (s | ovf) : (uint8_t)(s | r);
        }
        /* subnormal: units of 2^-9; |x| = mant * 2^(ee-150) */
        return (uint8_t)(s | rne_shift(mant, 141 - ee));
    } else {
        const uint8_t ovf = sat ? 0x7B : 0x7C;
        if (a > 0x7f800000u) return s | 0x7F;
        if (a == 0x7f800000u) return s | ovf;
        if (a >= 0x38800000u) {                       /* |x| >= 2^-14 */
            uint32_t r = (a + 0xFFFFFu + ((a >> 21) & 1)) >> 21;
            r -= (127 - 15) << 2;
            return r > 0x7B ? (s | ovf) : (uint8_t)(s | r);
        }
        return (uint8_t)(s | rne_shift(mant, 134 - ee)); /* units of 2^-16 */
    }
}

/* ---------------- scalar backend: 256-entry LUT decode ---------------- */
static float lut_f32[2][256];
static uint16_t lut_bf16[2][256];
static int   lut_ready;
static void lut_init(void)
{
    if (lut_ready) return;
    for (int f = 0; f < 2; f++)
        for (int v = 0; v < 256; v++) {
            lut_f32[f][v] = fp8_ref_to_f32((fp8_format)f, (uint8_t)v);
            lut_bf16[f][v] = fp8_ref_to_bf16((fp8_format)f, (uint8_t)v);
        }
    lut_ready = 1;
}

static void sc_to_f32(fp8_format f, const uint8_t *s, float *d, size_t n)
{
    lut_init();
    const float *t = lut_f32[f];
    for (size_t i = 0; i < n; i++) d[i] = t[s[i]];
}
static void sc_to_bf16(fp8_format f, const uint8_t *s, uint16_t *d, size_t n)
{
    lut_init();
    const uint16_t *t = lut_bf16[f];
    for (size_t i = 0; i < n; i++) d[i] = t[s[i]];
}
static void sc_from_f32(fp8_format f, const float *s, uint8_t *d, size_t n, int sat)
{
    for (size_t i = 0; i < n; i++) d[i] = fp8_ref_from_f32(f, s[i], sat);
}
static float sc_dot(fp8_format fa, const uint8_t *a, fp8_format fb, const uint8_t *b, size_t n)
{
    lut_init();
    const float *ta = lut_f32[fa], *tb = lut_f32[fb];
    float acc = 0.f;
    for (size_t i = 0; i < n; i++) acc += ta[a[i]] * tb[b[i]];
    return acc;
}
/* naive scalar GEMM = the "pure software emulation" baseline */
static void sc_gemm_nt(fp8_format fa, fp8_format fb, size_t M, size_t N, size_t K, float alpha,
                       const uint8_t *A, size_t lda, const uint8_t *B, size_t ldb,
                       float *C, size_t ldc)
{
    for (size_t i = 0; i < M; i++)
        for (size_t j = 0; j < N; j++)
            C[i * ldc + j] = alpha * sc_dot(fa, A + i * lda, fb, B + j * ldb, K);
}

static const fp8_backend scalar_be = {
    "scalar", sc_to_f32, sc_to_bf16, sc_from_f32, sc_dot, sc_gemm_nt, NULL, NULL
};
const fp8_backend *fp8_backend_scalar(void) { lut_init(); return &scalar_be; }

/* ---------------- dispatch ---------------- */
#if !defined(FP8_HAVE_X86)
const fp8_backend *fp8_backend_avx2(void) { return NULL; }
const fp8_backend *fp8_backend_avx512(void) { return NULL; }
#endif
#if !defined(FP8_HAVE_NEON)
const fp8_backend *fp8_backend_neon(void) { return NULL; }
const fp8_backend *fp8_backend_neon_bf16(void) { return NULL; }
#endif

const fp8_backend *fp8_backend_best(void)
{
    const char *env = getenv("FP8_BACKEND");
    if (env) {
        const fp8_backend *b = NULL;
        if (!strcmp(env, "scalar")) b = fp8_backend_scalar();
        else if (!strcmp(env, "avx2")) b = fp8_backend_avx2();
        else if (!strcmp(env, "avx512")) b = fp8_backend_avx512();
        else if (!strcmp(env, "neon")) b = fp8_backend_neon();
        else if (!strcmp(env, "neon_bf16")) b = fp8_backend_neon_bf16();
        if (b) return b;
    }
    const fp8_backend *b;
    if ((b = fp8_backend_avx512())) return b;
    if ((b = fp8_backend_avx2())) return b;
    if ((b = fp8_backend_neon_bf16())) return b;
    if ((b = fp8_backend_neon())) return b;
    return fp8_backend_scalar();
}

/* ---------------- threading ---------------- */
static int g_threads;
int fp8_num_cpus(void) { long n = sysconf(_SC_NPROCESSORS_ONLN); return n > 0 ? (int)n : 1; }
int fp8_get_num_threads(void)
{
    if (!g_threads) {
        const char *e = getenv("FP8_THREADS");
        g_threads = e ? (strcmp(e, "all") ? atoi(e) : fp8_num_cpus()) : 1;
        if (g_threads < 1) g_threads = 1;
    }
    return g_threads;
}
void fp8_set_num_threads(int n) { g_threads = n < 1 ? 1 : n; }

typedef struct { fp8_range_fn fn; void *ctx; size_t b, e; } pf_job;
static void *pf_worker(void *p) { pf_job *j = p; if (j->b < j->e) j->fn(j->ctx, j->b, j->e); return NULL; }
void fp8_parallel_for(size_t n, size_t grain, fp8_range_fn fn, void *ctx)
{
    if (!n) return;
    if (grain < 1) grain = 1;
    size_t T = (size_t)fp8_get_num_threads(), maxT = (n + grain - 1) / grain;
    if (T > maxT) T = maxT;
    if (T > 256) T = 256;
    if (T <= 1) { fn(ctx, 0, n); return; }
    pthread_t th[256]; pf_job jobs[256];
    size_t chunk = (n + T - 1) / T;
    for (size_t t = 0; t < T; t++) {
        jobs[t].fn = fn; jobs[t].ctx = ctx;
        jobs[t].b = t * chunk < n ? t * chunk : n;
        jobs[t].e = (t + 1) * chunk < n ? (t + 1) * chunk : n;
    }
    size_t started = 1;
    for (size_t t = 1; t < T; t++, started++)
        if (pthread_create(&th[t], NULL, pf_worker, &jobs[t])) { started = t; break; }
    pf_worker(&jobs[0]);
    for (size_t t = started; t < T; t++) pf_worker(&jobs[t]);   /* thread creation failed: run inline */
    for (size_t t = 1; t < started; t++) pthread_join(th[t], NULL);
}

/* ---------------- pre-packed B (generic part) ---------------- */
fp8_packed_b *fp8_pack_b(const fp8_backend *be, fp8_format fb, size_t N, size_t K,
                         const uint8_t *B, size_t ldb, unsigned flags)
{
    fp8_packed_b *P = calloc(1, sizeof *P);
    if (!P) return NULL;
    P->be = be; P->f = fb; P->N = N; P->K = K; P->ldk = (K + 63) / 64 * 64;
    if (!P->ldk) P->ldk = 64;
    P->raw = aligned_alloc(64, N * P->ldk + 64);
    P->nan = malloc(N + 1);
    if (!P->raw || !P->nan) { fp8_packed_free(P); return NULL; }
    for (size_t j = 0; j < N; j++) {
        memcpy(P->raw + j * P->ldk, B + j * ldb, K);
        memset(P->raw + j * P->ldk + K, 0, P->ldk - K);
        int nan = 0;
        if (fb == FP8_E4M3) for (size_t k = 0; k < K; k++) nan |= (B[j * ldb + k] & 0x7F) == 0x7F;
        P->nan[j] = (uint8_t)nan;
    }
    if ((flags & FP8_PACK_GEMM) && be->pack_panels) be->pack_panels(P);
    return P;
}
void fp8_gemm_packed(fp8_format fa, size_t M, const uint8_t *A, size_t lda,
                     const fp8_packed_b *P, float alpha, float *C, size_t ldc)
{
    if (P->be->gemm_packed) P->be->gemm_packed(fa, M, A, lda, P, alpha, C, ldc);
    else P->be->gemm_nt(fa, P->f, M, P->N, P->K, alpha, A, lda, P->raw, P->ldk, C, ldc);
}
size_t fp8_packed_bytes(const fp8_packed_b *P)
{
    return P ? P->N * P->ldk + P->N + P->panel_bytes : 0;
}
void fp8_packed_free(fp8_packed_b *P)
{
    if (!P) return;
    free(P->raw); free(P->nan); free(P->panels); free(P);
}
