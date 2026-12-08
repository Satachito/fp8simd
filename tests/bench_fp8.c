/* Throughput benchmark: every available backend vs the scalar (LUT) baseline. */
#define _POSIX_C_SOURCE 200112L
#include "../src/fp8.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>
#include <stdint.h>

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static volatile float sink;

#define TIME(best, reps, stmt) do { best = 1e30; for (int r_ = 0; r_ < 5; r_++) { double t0_ = now(); \
    for (int i_ = 0; i_ < (reps); i_++) { stmt; } double t_ = (now() - t0_) / (reps); if (t_ < best) best = t_; } } while (0)

int main(int argc, char **argv)
{
    const fp8_backend *bes[] = {fp8_backend_scalar(), fp8_backend_avx2(), fp8_backend_avx512(), fp8_backend_neon(), fp8_backend_neon_bf16()};
    const size_t n = 1 << 16;  /* conversion size: fits in L2 */
    uint8_t *q = malloc(n); float *f = malloc(n * 4); uint16_t *h = malloc(n * 2);
    srand(3);
    for (size_t i = 0; i < n; i++) { f[i] = (float)((rand() / (double)RAND_MAX - 0.5) * 100); q[i] = (uint8_t)(rand() & 0x77); }
    double base[8] = {0};
    printf("%-8s %12s %12s %12s %12s   (Gelem/s, n=%zu, E4M3)\n", "backend", "fp8->f32", "fp8->bf16", "f32->fp8", "dot", n);
    for (int b = 0; b < 5; b++) {
        const fp8_backend *be = bes[b]; if (!be) continue;
        double t1, t2, t3, t4;
        TIME(t1, 200, be->to_f32(FP8_E4M3, q, f + 0, n));
        TIME(t2, 200, be->to_bf16(FP8_E4M3, q, h, n));
        for (size_t i = 0; i < n; i++) f[i] = (float)((i * 2654435761u % 1000) / 10.0 - 50);
        TIME(t3, 200, be->from_f32(FP8_E4M3, f, q, n, 1));
        TIME(t4, 200, sink = be->dot(FP8_E4M3, q, FP8_E4M3, q + n / 2, n / 2));
        double g[4] = {n / t1 * 1e-9, n / t2 * 1e-9, n / t3 * 1e-9, n / 2 / t4 * 1e-9};
        if (b == 0) memcpy(base, g, sizeof g);
        printf("%-8s", be->name);
        for (int k = 0; k < 4; k++) printf(" %6.2f (x%3.0f)", g[k], g[k] / base[k]);
        printf("\n");
    }

    size_t shapes[][3] = {{256, 256, 256}, {512, 512, 512}, {1024, 1024, 1024}, {1, 4096, 4096}, {16, 4096, 4096}};
    int nshape = argc > 1 ? atoi(argv[1]) : 5;
    printf("\nGEMM C = A(MxK) * B(NxK)^T, E4M3 x E4M3 -> FP32, single thread, GFLOP/s (incl. packing)\n");
    printf("%-18s", "M x N x K");
    for (int b = 0; b < 5; b++) if (bes[b]) printf(" %16s", bes[b]->name);
    printf("\n");
    for (int s = 0; s < nshape; s++) {
        size_t M = shapes[s][0], N = shapes[s][1], K = shapes[s][2];
        uint8_t *A = malloc(M * K), *B = malloc(N * K); float *C = malloc(M * N * 4);
        for (size_t i = 0; i < M * K; i++) A[i] = (uint8_t)(rand() & 0x77);
        for (size_t i = 0; i < N * K; i++) B[i] = (uint8_t)(rand() & 0x77);
        char lbl[32]; snprintf(lbl, sizeof lbl, "%zux%zux%zu", M, N, K);
        printf("%-18s", lbl);
        double g0 = 0;
        for (int b = 0; b < 5; b++) {
            const fp8_backend *be = bes[b]; if (!be) continue;
            double flop = 2.0 * M * N * K, t;
            int reps = (int)fmax(1, 2e8 / flop / (b == 0 ? 20 : 1));
            if (b == 0 && flop > 1e9) { double t0 = now(); be->gemm_nt(FP8_E4M3, FP8_E4M3, M, N, K, 1, A, K, B, K, C, N); t = now() - t0; }
            else TIME(t, reps, be->gemm_nt(FP8_E4M3, FP8_E4M3, M, N, K, 1, A, K, B, K, C, N));
            double g = flop / t * 1e-9;
            if (b == 0) g0 = g;
            printf("   %6.1f (x%4.0f)", g, g / g0);
        }
        printf("\n");
        free(A); free(B); free(C);
    }
#ifdef __aarch64__
    {   /* small-M strategies (Arm): decode B in registers per A block vs. once per K-chunk into L1 */
        size_t sm[][3] = {{1, 4096, 4096}, {2, 4096, 4096}, {4, 4096, 4096}, {8, 4096, 4096}, {16, 4096, 4096}, {24, 4096, 4096}};
        printf("\nsmall-M strategies, single thread, GFLOP/s (default: reg)\n");
        printf("%-18s", "M x N x K");
        for (int b = 3; b < 5; b++) if (bes[b]) printf(" %9s:reg %9s:buf", bes[b]->name, bes[b]->name);
        printf("\n");
        for (int s = 0; s < 6; s++) {
            size_t M = sm[s][0], N = sm[s][1], K = sm[s][2];
            uint8_t *A = malloc(M * K), *B = malloc(N * K); float *C = malloc(M * N * 4);
            for (size_t i = 0; i < M * K; i++) A[i] = (uint8_t)(rand() & 0x77);
            for (size_t i = 0; i < N * K; i++) B[i] = (uint8_t)(rand() & 0x77);
            char lbl[32]; snprintf(lbl, sizeof lbl, "%zux%zux%zu", M, N, K);
            printf("%-18s", lbl);
            for (int b = 3; b < 5; b++) {
                if (!bes[b]) continue;
                for (int m = 0; m < 2; m++) {
                    setenv("FP8_SMALLM_MODE", m ? "buf" : "reg", 1);
                    double flop = 2.0 * M * N * K, t;
                    TIME(t, (int)fmax(1, 1e8 / flop), bes[b]->gemm_nt(FP8_E4M3, FP8_E4M3, M, N, K, 1, A, K, B, K, C, N));
                    printf(" %13.1f", flop / t * 1e-9);
                }
            }
            unsetenv("FP8_SMALLM_MODE");
            printf("\n");
            free(A); free(B); free(C);
        }
    }
#endif
    {   /* pre-packed weights vs. plain gemm_nt (best backend) */
        const fp8_backend *be = fp8_backend_best();
        size_t ps[][3] = {{1, 4096, 4096}, {4, 4096, 4096}, {16, 4096, 4096}, {64, 4096, 4096}, {256, 4096, 4096}};
        int Tn = fp8_num_cpus();
        printf("\npre-packed B (%s), GFLOP/s: gemm_nt | packed FP8 (1 B/w) | packed + panels (FP8_PACK_GEMM)\n", be->name);
        for (int th = 0; th < 2; th++) {
            if (th && Tn == 1) break;
            fp8_set_num_threads(th ? Tn : 1);
            printf("  %d thread(s)\n", th ? Tn : 1);
            for (int s = 0; s < 5; s++) {
                size_t M = ps[s][0], N = ps[s][1], K = ps[s][2];
                uint8_t *A = malloc(M * K), *B = malloc(N * K); float *C = malloc(M * N * 4);
                for (size_t i = 0; i < M * K; i++) A[i] = (uint8_t)(rand() & 0x77);
                for (size_t i = 0; i < N * K; i++) B[i] = (uint8_t)(rand() & 0x77);
                fp8_packed_b *P0 = fp8_pack_b(be, FP8_E4M3, N, K, B, K, 0);
                fp8_packed_b *P1 = fp8_pack_b(be, FP8_E4M3, N, K, B, K, FP8_PACK_GEMM);
                double flop = 2.0 * M * N * K, t0, t1, t2;
                int reps = (int)fmax(1, 2e8 / flop);
                TIME(t0, reps, be->gemm_nt(FP8_E4M3, FP8_E4M3, M, N, K, 1, A, K, B, K, C, N));
                TIME(t1, reps, fp8_gemm_packed(FP8_E4M3, M, A, K, P0, 1, C, N));
                TIME(t2, reps, fp8_gemm_packed(FP8_E4M3, M, A, K, P1, 1, C, N));
                char lbl[32]; snprintf(lbl, sizeof lbl, "%zux%zux%zu", M, N, K);
                printf("  %-16s %8.1f | %8.1f | %8.1f   (packed sizes %.0f / %.0f MiB)\n", lbl,
                       flop / t0 * 1e-9, flop / t1 * 1e-9, flop / t2 * 1e-9,
                       fp8_packed_bytes(P0) / 1048576.0, fp8_packed_bytes(P1) / 1048576.0);
                fp8_packed_free(P0); fp8_packed_free(P1);
                free(A); free(B); free(C);
            }
        }
        fp8_set_num_threads(1);
    }
    int T = fp8_num_cpus();
    if (T > 1) {
        const fp8_backend *be = fp8_backend_best();
        printf("\nGEMM multi-threaded (%s, %d threads vs 1 thread), GFLOP/s\n", be->name, T);
        for (int s = 0; s < nshape; s++) {
            size_t M = shapes[s][0], N = shapes[s][1], K = shapes[s][2];
            uint8_t *A = malloc(M * K), *B = malloc(N * K); float *C = malloc(M * N * 4);
            for (size_t i = 0; i < M * K; i++) A[i] = (uint8_t)(rand() & 0x77);
            for (size_t i = 0; i < N * K; i++) B[i] = (uint8_t)(rand() & 0x77);
            double flop = 2.0 * M * N * K, t1, tT;
            int reps = (int)fmax(1, 4e8 / flop);
            fp8_set_num_threads(1);
            TIME(t1, reps, be->gemm_nt(FP8_E4M3, FP8_E4M3, M, N, K, 1, A, K, B, K, C, N));
            fp8_set_num_threads(T);
            TIME(tT, reps, be->gemm_nt(FP8_E4M3, FP8_E4M3, M, N, K, 1, A, K, B, K, C, N));
            fp8_set_num_threads(1);
            char lbl[32]; snprintf(lbl, sizeof lbl, "%zux%zux%zu", M, N, K);
            printf("%-18s %8.1f -> %8.1f  (x%.1f)\n", lbl, flop / t1 * 1e-9, flop / tT * 1e-9, t1 / tT);
            free(A); free(B); free(C);
        }
    }
    return 0;
}
