/* Correctness tests.
 *  1. Scalar reference encode vs an independent "nearest representable value" oracle,
 *     exhaustively over all 2^32 FP32 bit patterns, both formats, both saturate modes.
 *  2. Every SIMD backend vs the scalar reference:
 *     decode: all 256 codes (FP32 and BF16), many lengths/offsets (tail paths)
 *     encode: all 2^32 FP32 bit patterns, both formats, both saturate modes
 *  3. dot / GEMM vs a double-precision reference (random finite FP8 data, odd sizes).
 *  Env TEST_STRIDE=k tests every k-th FP32 pattern (useful under qemu). */
#include "../src/fp8.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#ifdef _OPENMP
#include <omp.h>
#endif

static int fails;
#define CHECK(c, ...) do { if (!(c)) { if (fails++ < 20) { printf("  FAIL: " __VA_ARGS__); printf("\n"); } } } while (0)
static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }
static uint64_t stride = 1;

/* ---------------- independent oracle ---------------- */
static double vals[2][130];
static const int maxcode[2] = {0x7E, 0x7B};
static void oracle_init(void)
{
    for (int f = 0; f < 2; f++) {
        for (int c = 0; c <= maxcode[f]; c++) {
            /* decode written independently of the library: value = sum of bit weights */
            int eb = f ? 5 : 4, mb = f ? 2 : 3, bias = f ? 15 : 7;
            int e = c >> mb, m = c & ((1 << mb) - 1);
            vals[f][c] = e ? ldexp(1.0 + m / (double)(1 << mb), e - bias)
                           : ldexp(m / (double)(1 << mb), 1 - bias);
            (void)eb;
        }
        vals[f][maxcode[f] + 1] = vals[f][maxcode[f]] + (vals[f][maxcode[f]] - vals[f][maxcode[f] - 1]);
    }
}
static uint8_t oracle(int f, float x, int sat)
{
    uint8_t s = signbit(x) ? 0x80 : 0;
    if (isnan(x)) return s | 0x7F;
    uint8_t ovf = f == 0 ? (sat ? 0x7E : 0x7F) : (sat ? 0x7B : 0x7C);
    double ax = fabs((double)x);
    if (isinf(x)) return s | ovf;
    int lo = 0, hi = maxcode[f] + 1;           /* vals[lo] <= ax < vals[hi] (or ax >= top) */
    if (ax >= vals[f][hi]) return s | ovf;
    while (hi - lo > 1) { int mid = (lo + hi) / 2; if (vals[f][mid] <= ax) lo = mid; else hi = mid; }
    double dl = ax - vals[f][lo], dh = vals[f][hi] - ax;
    int c = dl < dh ? lo : dh < dl ? hi : ((lo & 1) ? hi : lo);   /* ties -> even code */
    if (c > maxcode[f]) return s | ovf;
    return (uint8_t)(s | c);
}

static void test_reference(void)
{
    printf("[ref] spot values\n");
    CHECK(fp8_ref_to_f32(FP8_E4M3, 0x7E) == 448.f, "e4m3 max");
    CHECK(fp8_ref_to_f32(FP8_E4M3, 0x01) == ldexpf(1, -9), "e4m3 min sub");
    CHECK(isnan(fp8_ref_to_f32(FP8_E4M3, 0x7F)) && isnan(fp8_ref_to_f32(FP8_E4M3, 0xFF)), "e4m3 nan");
    CHECK(fp8_ref_to_f32(FP8_E4M3, 0x78) == 256.f, "e4m3 S.1111.000 = 256 (not inf)");
    CHECK(fp8_ref_to_f32(FP8_E5M2, 0x7B) == 57344.f, "e5m2 max");
    CHECK(isinf(fp8_ref_to_f32(FP8_E5M2, 0x7C)), "e5m2 inf");
    CHECK(fp8_ref_to_f32(FP8_E5M2, 0x01) == ldexpf(1, -16), "e5m2 min sub");
    for (int f = 0; f < 2; f++)
        for (int c = 0; c < 256; c++) {
            float v = fp8_ref_to_f32((fp8_format)f, (uint8_t)c);
            if (!isnan(v)) CHECK((double)fabsf(v) == vals[f][c & 0x7F] || isinf(v), "oracle decode f%d c%02x", f, c);
        }
    printf("[ref] encode vs oracle, exhaustive over 2^32/%llu patterns x 2 formats x 2 modes\n",
           (unsigned long long)stride);
    for (int f = 0; f < 2; f++)
        for (int sat = 0; sat < 2; sat++) {
            long bad = 0;
#pragma omp parallel for reduction(+:bad) schedule(dynamic, 64)
            for (int64_t hi = 0; hi < 65536; hi++)
                for (uint64_t lo = 0; lo < 65536; lo += stride) {
                    float x = u2f((uint32_t)((hi << 16) | lo));
                    uint8_t r = fp8_ref_from_f32((fp8_format)f, x, sat), o = oracle(f, x, sat);
                    if (r != o) { if (bad < 3) printf("  ref!=oracle f%d sat%d x=%a(%08x) ref=%02x oracle=%02x\n", f, sat, x, f2u(x), r, o); bad++; }
                }
            CHECK(bad == 0, "ref encode f%d sat%d: %ld mismatches", f, sat, bad);
        }
}

static int same_f32(float a, float b)
{
    if (isnan(a) || isnan(b)) return isnan(a) && isnan(b) && signbit(a) == signbit(b); /* payload free */
    return f2u(a) == f2u(b);
}
static int same_bf16(uint16_t a, uint16_t b)
{
    int na = (a & 0x7F80) == 0x7F80 && (a & 0x7F), nb = (b & 0x7F80) == 0x7F80 && (b & 0x7F);
    if (na || nb) return na && nb && (a >> 15) == (b >> 15);
    return a == b;
}

static void test_backend(const fp8_backend *be)
{
    printf("[%s] decode: all 256 codes, lengths 1..300, offsets 0..3\n", be->name);
    uint8_t src[600]; float df[600]; uint16_t db[600];
    for (int f = 0; f < 2; f++)
        for (int off = 0; off < 4; off++)
            for (int n = 1; n <= 300; n++) {
                for (int i = 0; i < n; i++) src[off + i] = (uint8_t)(i * 7 + n + off);
                for (int i = 0; i < 600; i++) df[i] = -12345.f, db[i] = 0xBEEF;
                be->to_f32((fp8_format)f, src + off, df + off, n);
                be->to_bf16((fp8_format)f, src + off, db + off, n);
                for (int i = 0; i < n; i++) {
                    uint8_t c = src[off + i];
                    CHECK(same_f32(df[off + i], fp8_ref_to_f32((fp8_format)f, c)), "%s to_f32 f%d c=%02x got %a", be->name, f, c, df[off + i]);
                    CHECK(same_bf16(db[off + i], fp8_ref_to_bf16((fp8_format)f, c)), "%s to_bf16 f%d c=%02x got %04x", be->name, f, c, db[off + i]);
                }
                CHECK(df[off + n] == -12345.f && db[off + n] == 0xBEEF, "%s decode overrun n=%d", be->name, n);
            }

    printf("[%s] encode: tails (lengths 1..300)\n", be->name);
    float fs[600]; uint8_t o8[600];
    srand(1);
    for (int f = 0; f < 2; f++)
        for (int n = 1; n <= 300; n++) {
            for (int i = 0; i < n + 1; i++) fs[i] = u2f(((uint32_t)rand() << 16) ^ (uint32_t)rand());
            memset(o8, 0xAA, sizeof o8);
            be->from_f32((fp8_format)f, fs + 1, o8 + 1, n, n & 1);
            for (int i = 0; i < n; i++)
                CHECK(o8[1 + i] == fp8_ref_from_f32((fp8_format)f, fs[1 + i], n & 1), "%s enc tail", be->name);
            CHECK(o8[0] == 0xAA && o8[n + 1] == 0xAA, "%s enc overrun n=%d", be->name, n);
        }

    printf("[%s] encode: exhaustive 2^32/%llu patterns x 2 formats x 2 modes\n", be->name, (unsigned long long)stride);
    for (int f = 0; f < 2; f++)
        for (int sat = 0; sat < 2; sat++) {
            long bad = 0;
#pragma omp parallel reduction(+:bad)
            {
                float *x = malloc(65536 * 4); uint8_t *o = malloc(65536);
#pragma omp for schedule(dynamic, 64)
                for (int64_t hi = 0; hi < 65536; hi++) {
                    size_t n = 0;
                    for (uint64_t lo = 0; lo < 65536; lo += stride) x[n++] = u2f((uint32_t)((hi << 16) | lo));
                    be->from_f32((fp8_format)f, x, o, n, sat);
                    for (size_t i = 0; i < n; i++) {
                        uint8_t r = fp8_ref_from_f32((fp8_format)f, x[i], sat);
                        if (o[i] != r) { if (bad < 3) printf("  %s f%d sat%d x=%a(%08x) got=%02x ref=%02x\n", be->name, f, sat, x[i], f2u(x[i]), o[i], r); bad++; }
                    }
                }
                free(x); free(o);
            }
            CHECK(bad == 0, "%s encode f%d sat%d: %ld mismatches", be->name, f, sat, bad);
        }

    printf("[%s] dot / gemm vs double reference\n", be->name);
    srand(2);
    double worst = 0;
    for (int trial = 0; trial < 60; trial++) {
        int fa = trial & 1, fb = (trial >> 1) & 1;
        size_t M = 1 + rand() % 37, N = 1 + rand() % 70, K = 1 + rand() % 700;
        if (trial == 0) { M = 64; N = 64; K = 512; }
        size_t lda = K + rand() % 5, ldb = K + rand() % 5, ldc = N + rand() % 5;
        uint8_t *A = malloc(M * lda), *B = malloc(N * ldb);
        float *C = malloc(M * ldc * 4), alpha = trial % 3 ? 1.0f : 0.37f;
        for (size_t i = 0; i < M * lda; i++) { uint8_t c; do c = rand(); while (isnan(fp8_ref_to_f32(fa, c)) || isinf(fp8_ref_to_f32(fa, c)) || fabsf(fp8_ref_to_f32(fa, c)) > 64); A[i] = c; }
        for (size_t i = 0; i < N * ldb; i++) { uint8_t c; do c = rand(); while (isnan(fp8_ref_to_f32(fb, c)) || isinf(fp8_ref_to_f32(fb, c)) || fabsf(fp8_ref_to_f32(fb, c)) > 64); B[i] = c; }
        be->gemm_nt(fa, fb, M, N, K, alpha, A, lda, B, ldb, C, ldc);
        float *C2 = malloc(M * ldc * 4);
        fp8_packed_b *PB = fp8_pack_b(be, fb, N, K, B, ldb, (trial & 4) ? FP8_PACK_GEMM : 0);
        fp8_gemm_packed(fa, M, A, lda, PB, alpha, C2, ldc);
        fp8_packed_free(PB);
        for (size_t i = 0; i < M; i++)
            for (size_t j = 0; j < N; j++) {
                double s = 0, sa = 0;
                for (size_t k = 0; k < K; k++) {
                    double p = (double)fp8_ref_to_f32(fa, A[i * lda + k]) * fp8_ref_to_f32(fb, B[j * ldb + k]);
                    s += p; sa += fabs(p);
                }
                double tol = 1e-6 * sa * (1 + log2((double)K)) + 1e-30;
                double e1 = fabs(C[i * ldc + j] - alpha * s) / (fabs(alpha) * sa + 1e-30);
                double e2 = fabs(be->dot(fa, A + i * lda, fb, B + j * ldb, K) - s) / (sa + 1e-30);
                if (e1 > worst) worst = e1;
                if (e2 > worst) worst = e2;
                CHECK(fabs(C[i * ldc + j] - alpha * s) <= fabs(alpha) * tol, "%s gemm M%zu N%zu K%zu (%zu,%zu) got %g want %g", be->name, M, N, K, i, j, C[i * ldc + j], alpha * s);
                CHECK(fabs(C2[i * ldc + j] - alpha * s) <= fabs(alpha) * tol, "%s gemm_packed M%zu N%zu K%zu (%zu,%zu) got %g want %g", be->name, M, N, K, i, j, C2[i * ldc + j], alpha * s);
                CHECK(fabs(be->dot(fa, A + i * lda, fb, B + j * ldb, K) - s) <= tol, "%s dot K%zu", be->name, K);
            }
        free(A); free(B); free(C); free(C2);
    }
    printf("  worst relative error (|err| / sum|a*b|): %.3g\n", worst);

    printf("[%s] NaN / Inf propagation in dot / gemm (small-M and packed paths)\n", be->name);
    for (int trial = 0; trial < 16; trial++) {
        int fa = trial & 1, fb = (trial >> 1) & 1;
        size_t M = (trial & 4) ? 40 : 5, N = 11, K = 77 + trial;
        uint8_t *A = malloc(M * K), *B = malloc(N * K);
        float *C = malloc(M * N * 4);
        for (size_t i = 0; i < M * K; i++) A[i] = (uint8_t)(rand() & 0x37);
        for (size_t i = 0; i < N * K; i++) B[i] = (uint8_t)(rand() & 0x37);
        /* specials: NaN in a row of A and of B; for E5M2 also +Inf (row 1) and Inf*0 (row 3) */
        A[2 * K + 5] = fa ? 0x7D : 0x7F;
        B[4 * K + 70] = fb ? 0xFE : 0xFF;
        if (fa) { A[1 * K + 9] = 0x7C; A[3 * K + 11] = 0xFC; }
        if (fb && (trial & 8)) for (size_t k = 0; k < K; k++) B[6 * K + k] = 0;  /* Inf * 0 = NaN in row 3 */
        be->gemm_nt(fa, fb, M, N, K, 1.0f, A, K, B, K, C, N);
        float *C2 = malloc(M * N * 4);
        fp8_packed_b *PB = fp8_pack_b(be, fb, N, K, B, K, FP8_PACK_GEMM);
        fp8_gemm_packed(fa, M, A, K, PB, 1.0f, C2, N);
        fp8_packed_free(PB);
        for (size_t i = 0; i < M; i++)
            for (size_t j = 0; j < N; j++) {
                double s = 0;
                for (size_t k = 0; k < K; k++)
                    s += (double)fp8_ref_to_f32(fa, A[i * K + k]) * fp8_ref_to_f32(fb, B[j * K + k]);
                float g = C[i * N + j], d = be->dot(fa, A + i * K, fb, B + j * K, K), g2 = C2[i * N + j];
                if (isnan(s)) CHECK(isnan(g2), "%s packed special: want NaN (%zu,%zu) got %g", be->name, i, j, g2);
                else if (isinf(s)) CHECK(g2 == (float)s, "%s packed special: want %g got %g", be->name, s, g2);
                else CHECK(fabs(g2 - s) <= 1e-5 * fabs(s) + 1e-3, "%s packed special finite (%zu,%zu)", be->name, i, j);
                if (isnan(s)) { CHECK(isnan(g) && isnan(d), "%s special: want NaN (%zu,%zu) got %g / %g", be->name, i, j, g, d); }
                else if (isinf(s)) { CHECK(g == (float)s && d == (float)s, "%s special: want %g (%zu,%zu) got %g / %g", be->name, s, i, j, g, d); }
                else { CHECK(fabs(g - s) <= 1e-5 * fabs(s) + 1e-3 && fabs(d - s) <= 1e-5 * fabs(s) + 1e-3, "%s special finite (%zu,%zu)", be->name, i, j); }
            }
        free(A); free(B); free(C); free(C2);
    }
}

int main(void)
{
    const char *st = getenv("TEST_STRIDE");
    if (st) stride = strtoull(st, 0, 10);
    if (!stride) stride = 1;
    oracle_init();
    if (!getenv("SKIP_REF")) test_reference();
    const fp8_backend *bes[] = {fp8_backend_scalar(), fp8_backend_avx2(), fp8_backend_avx512(), fp8_backend_neon(), fp8_backend_neon_bf16()};
    for (int i = 0; i < 5; i++) if (bes[i]) test_backend(bes[i]);
    printf(fails ? "FAILED (%d checks)\n" : "ALL PASSED\n", fails);
    return fails != 0;
}
