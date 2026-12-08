/* NEON + BF16 (BFDOT) backend: same source as fp8_neon.c, built with +bf16.
 * Only called after a runtime FEAT_BF16 check (see fp8_backend_neon_bf16). */
#if defined(__aarch64__) && defined(__ARM_FEATURE_BF16_VECTOR_ARITHMETIC)
#define FP8_NEON_BF16 1
#pragma GCC diagnostic ignored "-Wunused-function"
#include "fp8_neon.c"
#endif
