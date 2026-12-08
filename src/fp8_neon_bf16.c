/* NEON + BF16 (BFDOT) + FP16FML (FMLAL) backend: same source as fp8_neon.c, built with
 * -march=armv8.2-a+bf16+fp16fml.  Only used after a runtime FEAT_BF16 && FEAT_FHM check
 * (fp8_backend_neon_bf16).  If the compiler cannot target those, the backend is absent. */
#include "fp8.h"
#if defined(__aarch64__) && defined(__ARM_FEATURE_BF16_VECTOR_ARITHMETIC) && defined(__ARM_FEATURE_FP16_FML)
#define FP8_NEON_BF16 1
#pragma GCC diagnostic ignored "-Wunused-function"
#include "fp8_neon.c"
#elif defined(__aarch64__)
const fp8_backend *fp8_neon_bf16_impl(void) { return 0; }
#endif
