/* fp8.h - OCP OFP8 (E4M3 / E5M2) prototype library for CPU NN inference.
 *
 * Formats (OCP 8-bit Floating Point Specification v1.0):
 *   E4M3: bias 7,  no Inf, NaN = S.1111.111 only, max = 448,   min subnormal = 2^-9
 *   E5M2: bias 15, IEEE-like (Inf = S.11111.00, NaN = S.11111.{01,10,11}),
 *         max = 57344, min subnormal = 2^-16
 *
 * FP32 -> FP8 conversion: round-to-nearest-even.
 *   saturate = 0 : overflow / +-Inf -> E4M3: NaN (0x7F|s)   E5M2: Inf (0x7C|s)
 *   saturate = 1 : overflow / +-Inf -> +-max finite (E4M3 0x7E, E5M2 0x7B)
 *   NaN input always -> 0x7F|s (sign preserved).
 *   (saturate=1 matches the "satfinite" convention used by NVIDIA/PyTorch.)
 *
 * Backends are plain function tables so that a native FP8 backend
 * (Armv9.5 FP8 / AVX10.2) can be dropped in later without API changes.
 */
#ifndef FP8_H
#define FP8_H
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum { FP8_E4M3 = 0, FP8_E5M2 = 1 } fp8_format;

/* ---- scalar reference (bit-exact definition; slow, obviously-correct) ---- */
float   fp8_ref_to_f32(fp8_format f, uint8_t v);
uint8_t fp8_ref_from_f32(fp8_format f, float x, int saturate);
/* FP8 -> BF16 is always exact (both formats fit in BF16). */
uint16_t fp8_ref_to_bf16(fp8_format f, uint8_t v);

/* ---- backend interface ---- */
struct fp8_packed_b;
typedef struct fp8_backend {
    const char *name;
    void  (*to_f32)(fp8_format f, const uint8_t *src, float *dst, size_t n);
    void  (*to_bf16)(fp8_format f, const uint8_t *src, uint16_t *dst, size_t n);
    void  (*from_f32)(fp8_format f, const float *src, uint8_t *dst, size_t n, int saturate);
    /* sum_i a[i]*b[i], FP32 result (a in fa, b in fb) */
    float (*dot)(fp8_format fa, const uint8_t *a, fp8_format fb, const uint8_t *b, size_t n);
    /* C[MxN] = alpha * A[MxK] * B[NxK]^T  (both operands row-major along K, "NT").
     * alpha is where per-tensor FP8 scale factors go (scale_a*scale_b). */
    void  (*gemm_nt)(fp8_format fa, fp8_format fb, size_t M, size_t N, size_t K,
                     float alpha, const uint8_t *A, size_t lda,
                     const uint8_t *B, size_t ldb, float *C, size_t ldc);
    /* optional (NULL = generic fallback): build wide panels for large-M GEMM, and GEMM on packed B */
    void  (*pack_panels)(struct fp8_packed_b *P);
    void  (*gemm_packed)(fp8_format fa, size_t M, const uint8_t *A, size_t lda,
                         const struct fp8_packed_b *P, float alpha, float *C, size_t ldc);
} fp8_backend;

/* ---- pre-packed weights (B operand of gemm_nt) ----
 * Pack once, reuse for every call.  Always keeps B as FP8 (1 byte/weight): rows padded with zeros
 * to a multiple of 64 and per-row "contains E4M3 NaN" flags, so the small-M (GEMV) kernels have no
 * tail handling and no NaN scan.  With FP8_PACK_GEMM the backend also stores its wide panel format
 * (BF16 or FP32, 2-4 bytes/weight) so large-M GEMM skips packing B on every call. */
enum { FP8_PACK_GEMM = 1 };
typedef struct fp8_packed_b {
    const struct fp8_backend *be;
    fp8_format f;
    size_t N, K, ldk;        /* ldk = K rounded up to 64 */
    uint8_t *raw;            /* N x ldk FP8, zero padded */
    uint8_t *nan;            /* N flags */
    void   *panels;          /* backend-specific (optional) */
    size_t  panel_bytes;
} fp8_packed_b;
fp8_packed_b *fp8_pack_b(const struct fp8_backend *be, fp8_format fb, size_t N, size_t K,
                         const uint8_t *B, size_t ldb, unsigned flags);
/* C[MxN] = alpha * A[MxK] * B^T with B pre-packed */
void   fp8_gemm_packed(fp8_format fa, size_t M, const uint8_t *A, size_t lda,
                       const fp8_packed_b *P, float alpha, float *C, size_t ldc);
size_t fp8_packed_bytes(const fp8_packed_b *P);
void   fp8_packed_free(fp8_packed_b *P);

const fp8_backend *fp8_backend_scalar(void);
const fp8_backend *fp8_backend_avx2(void);    /* NULL if not compiled in / not supported */
const fp8_backend *fp8_backend_avx512(void);  /* needs AVX512F/BW/VL + VBMI + BF16 */
const fp8_backend *fp8_backend_neon(void);    /* AArch64 */
const fp8_backend *fp8_backend_neon_bf16(void); /* AArch64 + FEAT_BF16 (BFDOT), runtime-detected */
/* GEMM threading (default: env FP8_THREADS, else 1). Conversions/dot stay single-threaded. */
void fp8_set_num_threads(int n);
int  fp8_get_num_threads(void);
int  fp8_num_cpus(void);
typedef void (*fp8_range_fn)(void *ctx, size_t begin, size_t end);
/* run fn over [0,n) split into contiguous chunks of >= grain items on the GEMM threads */
void fp8_parallel_for(size_t n, size_t grain, fp8_range_fn fn, void *ctx);
/* grain so that each thread gets at least ~4M multiply-adds (thread start-up is ~10-50 us) */
static inline size_t fp8_grain(size_t macs_per_item, size_t min_grain)
{
    size_t g = macs_per_item ? (size_t)4000000 / macs_per_item : min_grain;
    return g > min_grain ? g : min_grain;
}

/* Best backend for the running CPU (env FP8_BACKEND=scalar|avx2|avx512|neon|neon_bf16 overrides). */
const fp8_backend *fp8_backend_best(void);

#ifdef __cplusplus
}
#endif
#endif
