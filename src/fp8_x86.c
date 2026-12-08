/* x86 runtime dispatch (compiled without ISA flags). */
#include "fp8.h"
extern const fp8_backend fp8_avx2_be, fp8_avx512_be;
void fp8_avx512_init(void);

const fp8_backend *fp8_backend_avx2(void)
{
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) return &fp8_avx2_be;
    return 0;
}
const fp8_backend *fp8_backend_avx512(void)
{
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
        __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512vbmi") &&
        __builtin_cpu_supports("avx512bf16")) {
        fp8_avx512_init();
        return &fp8_avx512_be;
    }
    return 0;
}
