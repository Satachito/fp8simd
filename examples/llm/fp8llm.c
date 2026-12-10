/* fp8llm.c - minimal FP8 LLM inference engine on top of fp8simd (llama2.c style).
 *
 * Runs Llama-3.x and Qwen3 checkpoints that were distributed in FP8 (OCP E4M3), after
 * conversion with convert_hf.py.  Every linear layer is W8A8: activations are quantized to
 * E4M3 on the fly with the same scheme as the reference implementation, then multiplied
 * with the FP8 weights by the fp8simd GEMV kernels (backend->gemm_nt with M = 1).
 *
 *   weight scales : per-tensor, per-output-channel, or block-wise (e.g. Qwen 128x128)
 *   activation    : dynamic per-token per-group (group = weight block width, Qwen),
 *                   dynamic per-token (channel / tensor formats),
 *                   or static per-tensor (compressed-tensors input_scale)
 *
 * Everything else (norms, RoPE, attention, KV cache, softmax) is FP32.
 *
 * build : make            (in examples/llm; builds ../../build/libfp8.a first)
 * run   : ./fp8llm model.fp8l -z model.tok -i "prompt" [-c] [-n 256] [-t 0.7] [-T 4]
 */
#define _GNU_SOURCE
#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <signal.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#ifdef __APPLE__
#include <sys/sysctl.h>
#endif

#include "../../src/fp8.h"

/* Default thread count. On Apple Silicon the efficiency cores are much slower and
 * become stragglers in every GEMV (M4 Pro, Qwen3-0.6B: 12 threads 69 tok/s vs 8
 * P-core threads 125 tok/s), so use only the performance cores there. */
static int default_threads(void) {
#ifdef __APPLE__
    int n = 0; size_t len = sizeof n;
    if (sysctlbyname("hw.perflevel0.physicalcpu", &n, &len, NULL, 0) == 0 && n > 0) return n;
#endif
    return fp8_num_cpus();
}

#define E4M3_MAX 448.0f

static void die(const char *m) { fprintf(stderr, "fp8llm: %s\n", m); exit(1); }
static void *xmalloc(size_t n)
{
    void *p = NULL;
    if (posix_memalign(&p, 64, n ? n : 64)) die("out of memory");
    return p;
}
static void *xcalloc(size_t n) { void *p = xmalloc(n); memset(p, 0, n); return p; }
static double now_s(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

/* ============================================================== thread pool
 * Persistent workers spinning on a generation counter: a GEMV per linear layer is far too
 * short (tens of microseconds) to pay for pthread_create each time. */
typedef void (*task_fn)(void *ctx, int tid, int nth);
static struct {
    int n;
    pthread_t th[64];
    task_fn fn;
    void *ctx;
    atomic_uint gen;
    atomic_int pending;
    atomic_int quit;
} pool;

static void *pool_worker(void *arg)
{
    int tid = (int)(intptr_t)arg;
    unsigned seen = 0;
    for (;;) {
        unsigned g;
        int spins = 0;
        while ((g = atomic_load_explicit(&pool.gen, memory_order_acquire)) == seen) {
            if (atomic_load_explicit(&pool.quit, memory_order_relaxed)) return NULL;
            if (++spins > 20000) { sched_yield(); spins = 0; }
        }
        seen = g;
        pool.fn(pool.ctx, tid, pool.n);
        atomic_fetch_sub_explicit(&pool.pending, 1, memory_order_release);
    }
}

static void pool_init(int n)
{
    if (n < 1) n = 1;
    if (n > 64) n = 64;
    pool.n = n;
    for (int i = 1; i < n; i++)
        if (pthread_create(&pool.th[i], NULL, pool_worker, (void *)(intptr_t)i)) die("pthread_create");
}

static void pool_run(task_fn fn, void *ctx)
{
    if (pool.n == 1) { fn(ctx, 0, 1); return; }
    pool.fn = fn;
    pool.ctx = ctx;
    atomic_store_explicit(&pool.pending, pool.n - 1, memory_order_relaxed);
    atomic_fetch_add_explicit(&pool.gen, 1, memory_order_release);
    fn(ctx, 0, pool.n);
    while (atomic_load_explicit(&pool.pending, memory_order_acquire) > 0) { }
}

static void pool_free(void)
{
    atomic_store(&pool.quit, 1);
    for (int i = 1; i < pool.n; i++) pthread_join(pool.th[i], NULL);
}

/* ============================================================== model file */
enum { T_F32 = 0, T_FP8 = 1, T_BF16 = 2 };

typedef struct {
    int kind, N, K, bn, bk;
    float in_scale;            /* > 0: static activation scale */
    int layout;                /* 0: row-major [N][K]; 1: K-block-major [nbk][N][bk] */
    int nbn, nbk;
    const float *scales;       /* [nbn][nbk] */
    const uint8_t *w8;         /* [N][K] E4M3 */
    const uint16_t *w16;       /* [N][K] BF16 */
    const float *v;            /* T_F32 vector */
} tensor;

typedef struct {
    tensor attn_norm, q_norm, k_norm, wq, wk, wv, wo, ffn_norm, wg, wu, wd;
} layer;

typedef struct {
    int arch, dim, hidden, n_layers, n_heads, n_kv, head_dim, vocab, max_pos, tied, qk_norm;
    float rope_theta, eps, rope_factor, rope_low, rope_high;
    int rope_orig;
} config;

typedef struct {
    config c;
    tensor embed, final_norm, lm_head;
    layer *layers;
    void *map;
    size_t map_len;
} model;

static const uint8_t *g_base;
static size_t g_off, g_len;

static const void *take(size_t n)
{
    if (g_off + n > g_len) die("model file truncated");
    const void *p = g_base + g_off;
    g_off += n;
    return p;
}
static void align64(void) { g_off = (g_off + 63) & ~(size_t)63; }

static tensor read_tensor(int want)
{
    align64();
    const int32_t *h = take(64);
    tensor t = {0};
    t.kind = h[0]; t.N = h[1]; t.K = h[2]; t.bn = h[3]; t.bk = h[4];
    memcpy(&t.in_scale, &h[5], 4);
    t.layout = h[6];
    if (want >= 0 && t.kind != want) die("unexpected tensor kind (converter / engine mismatch)");
    if (t.kind == T_F32) {
        t.v = take((size_t)t.N * 4);
    } else if (t.kind == T_FP8) {
        t.nbn = (t.N + t.bn - 1) / t.bn;
        t.nbk = (t.K + t.bk - 1) / t.bk;
        t.scales = take((size_t)t.nbn * t.nbk * 4);
        align64();
        t.w8 = take((size_t)t.N * t.K);
    } else if (t.kind == T_BF16) {
        t.w16 = take((size_t)t.N * t.K * 2);
    } else die("bad tensor kind");
    return t;
}

static void load_model(model *m, const char *path)
{
    int fd = open(path, O_RDONLY);
    if (fd < 0) { perror(path); exit(1); }
    struct stat st;
    fstat(fd, &st);
    m->map_len = st.st_size;
    m->map = mmap(NULL, m->map_len, PROT_READ, MAP_PRIVATE, fd, 0);
    if (m->map == MAP_FAILED) die("mmap failed");
    close(fd);
    g_base = m->map; g_len = m->map_len; g_off = 0;
    const uint8_t *h = take(256);
    if (memcmp(h, "FP8L", 4) || *(const int32_t *)(h + 4) != 1) die("not an fp8llm v1 model file");
    const int32_t *hi = (const int32_t *)(h + 8);
    config *c = &m->c;
    c->arch = hi[0]; c->dim = hi[1]; c->hidden = hi[2]; c->n_layers = hi[3]; c->n_heads = hi[4];
    c->n_kv = hi[5]; c->head_dim = hi[6]; c->vocab = hi[7]; c->max_pos = hi[8]; c->tied = hi[9];
    c->qk_norm = hi[10];
    const float *hf = (const float *)(hi + 11);
    c->rope_theta = hf[0]; c->eps = hf[1]; c->rope_factor = hf[2]; c->rope_low = hf[3];
    c->rope_high = hf[4];
    c->rope_orig = *(const int32_t *)(hf + 5);

    m->embed = read_tensor(-1);
    m->layers = xcalloc(sizeof(layer) * c->n_layers);
    for (int l = 0; l < c->n_layers; l++) {
        layer *L = &m->layers[l];
        L->attn_norm = read_tensor(T_F32);
        if (c->qk_norm) { L->q_norm = read_tensor(T_F32); L->k_norm = read_tensor(T_F32); }
        L->wq = read_tensor(T_FP8); L->wk = read_tensor(T_FP8);
        L->wv = read_tensor(T_FP8); L->wo = read_tensor(T_FP8);
        L->ffn_norm = read_tensor(T_F32);
        L->wg = read_tensor(T_FP8); L->wu = read_tensor(T_FP8); L->wd = read_tensor(T_FP8);
    }
    m->final_norm = read_tensor(T_F32);
    m->lm_head = c->tied ? m->embed : read_tensor(-1);
}

/* ============================================================== linear layers */
static const fp8_backend *BE;
/* FP8LLM_PROFILE=1: wall time per part of the forward pass */
static int g_prof;
static double g_pt[4];   /* fp8 linears, head, attention, total */

/* one linear layer applied to one activation vector */
typedef struct {
    const tensor *t;
    float *out;
    const float *x;            /* BF16 path */
    const uint8_t *xq;         /* FP8 path: quantized activation */
    const float *ascale;       /* [nbk] activation scale per K block (or [1]) */
    int tile, ntiles;
} lin_job;

typedef struct {
    lin_job job[4];
    int n, total_tiles;
} lin_batch;

static float *g_tmp[64];       /* per-thread partial-sum buffers */

/* quantize x[K] to E4M3 the way the reference does: x / s, saturate, RNE */
static void quant_act(const tensor *t, const float *x, uint8_t *xq, float *ascale, float *xs)
{
    int K = t->K;
    int gs = t->in_scale > 0 ? K : t->bk;      /* group size */
    for (int g0 = 0, gi = 0; g0 < K; g0 += gs, gi++) {
        int ge = g0 + gs < K ? g0 + gs : K;
        float s;
        if (t->in_scale > 0) {
            s = t->in_scale;
        } else {
            float amax = 0;
            for (int i = g0; i < ge; i++) amax = fmaxf(amax, fabsf(x[i]));
            s = amax > 0 ? amax / E4M3_MAX : 1.0f;
        }
        ascale[gi] = s;
        for (int i = g0; i < ge; i++) xs[i] = x[i] / s;
    }
    if (t->in_scale > 0)               /* same scale for every K block */
        for (int gi = 1; gi < t->nbk; gi++) ascale[gi] = ascale[0];
    BE->from_f32(FP8_E4M3, xs, xq, K, 1);
}

static void lin_rows_fp8(const lin_job *j, int r0, int r1, int tid)
{
    const tensor *t = j->t;
    int K = t->K, rows = r1 - r0;
    float *out = j->out + r0;
    const uint8_t *W = t->w8 + (size_t)r0 * K;
    if (t->nbk == 1) {
        BE->gemm_nt(FP8_E4M3, FP8_E4M3, 1, rows, K, j->ascale[0], j->xq, K, W, K, out, rows);
        if (t->nbn == 1) {
            float s = t->scales[0];
            for (int i = 0; i < rows; i++) out[i] *= s;
        } else {
            for (int i = 0; i < rows; i++) out[i] *= t->scales[(r0 + i) / t->bn];
        }
        return;
    }
    float *tmp = g_tmp[tid];
    memset(out, 0, rows * sizeof(float));
    for (int kb = 0; kb < t->nbk; kb++) {
        int k0 = kb * t->bk, kw = k0 + t->bk <= K ? t->bk : K - k0;
        if (t->layout == 1)
            BE->gemm_nt(FP8_E4M3, FP8_E4M3, 1, rows, kw, 1.0f, j->xq + k0, K,
                        t->w8 + (size_t)k0 * t->N + (size_t)r0 * kw, kw, tmp, rows);
        else
            BE->gemm_nt(FP8_E4M3, FP8_E4M3, 1, rows, kw, 1.0f, j->xq + k0, K, W + k0, K, tmp, rows);
        float as = j->ascale[kb];
        for (int i0 = 0; i0 < rows;) {          /* runs of rows sharing a weight scale */
            int nb = (r0 + i0) / t->bn;
            int i1 = (nb + 1) * t->bn - r0;
            if (i1 > rows) i1 = rows;
            float s = as * t->scales[(size_t)nb * t->nbk + kb];
            for (int i = i0; i < i1; i++) out[i] += tmp[i] * s;
            i0 = i1;
        }
    }
}

/* BF16 x FP32 dot product (BF16 -> FP32 is a 16-bit shift); vector extensions, compiled
 * for AVX-512 / AVX2 / baseline on x86 (picked at load time) and plain NEON on AArch64. */
typedef uint16_t u16x16 __attribute__((vector_size(32), aligned(2)));
typedef uint32_t u32x16 __attribute__((vector_size(64)));
typedef float f32x16 __attribute__((vector_size(64), aligned(4)));
#if defined(__x86_64__) && defined(__GNUC__) && !defined(__clang__)
__attribute__((target_clones("avx512f", "avx2", "default")))
#endif
static float dot_bf16(const uint16_t *w, const float *x, int K)
{
    f32x16 a0 = {0}, a1 = {0};
    int k = 0;
    for (; k + 32 <= K; k += 32) {
        u32x16 u0 = __builtin_convertvector(*(const u16x16 *)(w + k), u32x16) << 16;
        u32x16 u1 = __builtin_convertvector(*(const u16x16 *)(w + k + 16), u32x16) << 16;
        a0 += (f32x16)u0 * *(const f32x16 *)(x + k);
        a1 += (f32x16)u1 * *(const f32x16 *)(x + k + 16);
    }
    a0 += a1;
    float s = 0;
    for (int i = 0; i < 16; i++) s += a0[i];
    for (; k < K; k++) {
        uint32_t b = (uint32_t)w[k] << 16;
        float f;
        memcpy(&f, &b, 4);
        s += f * x[k];
    }
    return s;
}

static void lin_rows_bf16(const lin_job *j, int r0, int r1)
{
    const tensor *t = j->t;
    for (int r = r0; r < r1; r++) j->out[r] = dot_bf16(t->w16 + (size_t)r * t->K, j->x, t->K);
}

static void lin_task(void *vctx, int tid, int nth)
{
    lin_batch *b = vctx;
    int t0 = (int)((long)b->total_tiles * tid / nth), t1 = (int)((long)b->total_tiles * (tid + 1) / nth);
    int base = 0;
    for (int i = 0; i < b->n && t0 < t1; i++) {
        const lin_job *j = &b->job[i];
        int a = t0 - base, e = t1 - base;
        if (a < j->ntiles && e > 0) {
            if (a < 0) a = 0;
            if (e > j->ntiles) e = j->ntiles;
            int r0 = a * j->tile, r1 = e * j->tile;
            if (r1 > j->t->N) r1 = j->t->N;
            if (j->t->kind == T_FP8) lin_rows_fp8(j, r0, r1, tid);
            else lin_rows_bf16(j, r0, r1);
        }
        base += j->ntiles;
    }
}

/* scratch for activation quantization, one slot per job in a batch */
static uint8_t *g_xq[4];
static float *g_as[4], *g_xs;

static int tile_rows(const tensor *t)
{
    if (t->kind == T_FP8 && t->bn > 1 && t->bn < t->N) return t->bn;  /* one weight-scale block */
    return 64;
}

/* out_i = W_i x for up to 4 linears sharing the same input, in one parallel dispatch */
static void linears(int n, const tensor **ts, float **outs, const float *x)
{
    lin_batch b = {.n = n, .total_tiles = 0};
    for (int i = 0; i < n; i++) {
        lin_job *j = &b.job[i];
        j->t = ts[i];
        j->out = outs[i];
        j->x = x;
        if (ts[i]->kind == T_FP8) {
            quant_act(ts[i], x, g_xq[i], g_as[i], g_xs);
            j->xq = g_xq[i];
            j->ascale = g_as[i];
        }
        j->tile = tile_rows(ts[i]);
        j->ntiles = (ts[i]->N + j->tile - 1) / j->tile;
        b.total_tiles += j->ntiles;
    }
    double t0 = g_prof ? now_s() : 0;
    pool_run(lin_task, &b);
    if (g_prof) g_pt[ts[0]->kind == T_FP8 ? 0 : 1] += now_s() - t0;
}
static void linear1(const tensor *t, float *out, const float *x) { linears(1, &t, &out, x); }


/* ============================================================== transformer */
typedef struct {
    float *x, *xb, *xb2, *q, *k, *v, *att, *hb, *hb2, *logits;
    float *kc, *vc;            /* [layer][seq][n_kv*head_dim] */
    float *inv_freq;
    int seq;
} state;

static void rmsnorm(float *o, const float *x, const float *w, int n, float eps)
{
    float ss = 0;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    float r = 1.0f / sqrtf(ss / n + eps);
    for (int i = 0; i < n; i++) o[i] = x[i] * r * w[i];
}

static void init_state(state *s, const config *c, int seq)
{
    int kvd = c->n_kv * c->head_dim, qd = c->n_heads * c->head_dim;
    int mx = c->dim > qd ? c->dim : qd;
    if (c->hidden > mx) mx = c->hidden;
    s->seq = seq;
    s->x = xcalloc(c->dim * 4);
    s->xb = xcalloc(mx * 4);
    s->xb2 = xcalloc(c->dim * 4);
    s->q = xcalloc(qd * 4);
    s->k = xcalloc(kvd * 4);
    s->v = xcalloc(kvd * 4);
    s->att = xcalloc((size_t)c->n_heads * seq * 4);
    s->hb = xcalloc(c->hidden * 4);
    s->hb2 = xcalloc(c->hidden * 4);
    s->logits = xcalloc((size_t)c->vocab * 4);
    s->kc = xcalloc((size_t)c->n_layers * seq * kvd * 4);
    s->vc = xcalloc((size_t)c->n_layers * seq * kvd * 4);
    int half = c->head_dim / 2;
    s->inv_freq = xcalloc(half * 4);
    for (int i = 0; i < half; i++) {
        double f = 1.0 / pow(c->rope_theta, (2.0 * i) / c->head_dim);
        if (c->rope_factor > 0) {   /* Llama 3.1 / 3.2 frequency scaling */
            double lo_wl = c->rope_orig / c->rope_low, hi_wl = c->rope_orig / c->rope_high;
            double wl = 2 * M_PI / f;
            if (wl > lo_wl) f /= c->rope_factor;
            else if (wl >= hi_wl) {
                double sm = (c->rope_orig / wl - c->rope_low) / (c->rope_high - c->rope_low);
                f = (1 - sm) * f / c->rope_factor + sm * f;
            }
        }
        s->inv_freq[i] = (float)f;
    }
    int mk = c->hidden > mx ? c->hidden : mx;
    if (c->vocab > mk) mk = c->vocab;
    for (int i = 0; i < 4; i++) { g_xq[i] = xmalloc(mk + 64); g_as[i] = xmalloc((mk / 16 + 8) * 4); }
    g_xs = xmalloc(mk * 4);
    for (int i = 0; i < pool.n; i++) g_tmp[i] = xmalloc((size_t)mk * 4);
}

/* HF rotate_half convention: pairs (i, i + head_dim/2) */
static void rope(float *v, int nh, int hd, const float *cs, const float *sn)
{
    int half = hd / 2;
    for (int h = 0; h < nh; h++) {
        float *p = v + h * hd;
        for (int i = 0; i < half; i++) {
            float a = p[i], b = p[i + half];
            p[i] = a * cs[i] - b * sn[i];
            p[i + half] = b * cs[i] + a * sn[i];
        }
    }
}

typedef struct { const config *c; state *s; int l, pos; } attn_ctx;

static void attn_task(void *vctx, int tid, int nth)
{
    attn_ctx *a = vctx;
    const config *c = a->c;
    state *s = a->s;
    int hd = c->head_dim, kvd = c->n_kv * hd, grp = c->n_heads / c->n_kv;
    float scale = 1.0f / sqrtf((float)hd);
    const float *kc = s->kc + (size_t)a->l * s->seq * kvd, *vc = s->vc + (size_t)a->l * s->seq * kvd;
    for (int h = tid; h < c->n_heads; h += nth) {
        const float *q = s->q + h * hd;
        float *att = s->att + (size_t)h * s->seq;
        int kvh = h / grp;
        float mx = -INFINITY;
        for (int t = 0; t <= a->pos; t++) {
            const float *k = kc + (size_t)t * kvd + kvh * hd;
            float d = 0;
            for (int i = 0; i < hd; i++) d += q[i] * k[i];
            att[t] = d * scale;
            if (att[t] > mx) mx = att[t];
        }
        float sum = 0;
        for (int t = 0; t <= a->pos; t++) { att[t] = expf(att[t] - mx); sum += att[t]; }
        float *o = s->xb + h * hd;
        memset(o, 0, hd * 4);
        for (int t = 0; t <= a->pos; t++) {
            const float *v = vc + (size_t)t * kvd + kvh * hd;
            float w = att[t] / sum;
            for (int i = 0; i < hd; i++) o[i] += w * v[i];
        }
    }
}

static void embed_row(const tensor *e, int tok, float *out)
{
    if (e->kind == T_FP8 && e->layout != 0) die("K-block-major embedding is not supported");
    if (e->kind == T_FP8) {
        BE->to_f32(FP8_E4M3, e->w8 + (size_t)tok * e->K, out, e->K);
        if (e->nbk == 1) {
            float s = e->scales[(size_t)(tok / e->bn)];
            for (int i = 0; i < e->K; i++) out[i] *= s;
        } else {
            for (int i = 0; i < e->K; i++)
                out[i] *= e->scales[(size_t)(tok / e->bn) * e->nbk + i / e->bk];
        }
    } else {
        for (int i = 0; i < e->K; i++) {
            uint32_t b = (uint32_t)e->w16[(size_t)tok * e->K + i] << 16;
            memcpy(&out[i], &b, 4);
        }
    }
}

static FILE *g_dbg;   /* FP8LLM_DUMP_LAYERS=<file>: residual stream after every layer */

static float *forward(model *m, state *s, int tok, int pos, int want_logits)
{
    const config *c = &m->c;
    int dim = c->dim, hd = c->head_dim, kvd = c->n_kv * hd, half = hd / 2;
    float cs[256], sn[256];
    for (int i = 0; i < half; i++) {
        float a = pos * s->inv_freq[i];
        cs[i] = cosf(a);
        sn[i] = sinf(a);
    }
    embed_row(&m->embed, tok, s->x);
    for (int l = 0; l < c->n_layers; l++) {
        layer *L = &m->layers[l];
        rmsnorm(s->xb, s->x, L->attn_norm.v, dim, c->eps);
        float *kdst = s->kc + ((size_t)l * s->seq + pos) * kvd;
        float *vdst = s->vc + ((size_t)l * s->seq + pos) * kvd;
        const tensor *qkv[3] = {&L->wq, &L->wk, &L->wv};
        float *qkvo[3] = {s->q, kdst, vdst};
        linears(3, qkv, qkvo, s->xb);
        if (c->qk_norm) {
            for (int h = 0; h < c->n_heads; h++) rmsnorm(s->q + h * hd, s->q + h * hd, L->q_norm.v, hd, c->eps);
            for (int h = 0; h < c->n_kv; h++) rmsnorm(kdst + h * hd, kdst + h * hd, L->k_norm.v, hd, c->eps);
        }
        rope(s->q, c->n_heads, hd, cs, sn);
        rope(kdst, c->n_kv, hd, cs, sn);
        attn_ctx ac = {c, s, l, pos};
        double ta = g_prof ? now_s() : 0;
        pool_run(attn_task, &ac);
        if (g_prof) g_pt[2] += now_s() - ta;
        linear1(&L->wo, s->xb2, s->xb);
        for (int i = 0; i < dim; i++) s->x[i] += s->xb2[i];

        rmsnorm(s->xb, s->x, L->ffn_norm.v, dim, c->eps);
        const tensor *gu[2] = {&L->wg, &L->wu};
        float *guo[2] = {s->hb, s->hb2};
        linears(2, gu, guo, s->xb);
        for (int i = 0; i < c->hidden; i++) {
            float g = s->hb[i];
            s->hb[i] = g / (1.0f + expf(-g)) * s->hb2[i];
        }
        linear1(&L->wd, s->xb2, s->hb);
        for (int i = 0; i < dim; i++) s->x[i] += s->xb2[i];
        if (g_dbg) fwrite(s->x, 4, dim, g_dbg);
    }
    if (!want_logits) return NULL;
    rmsnorm(s->x, s->x, m->final_norm.v, dim, c->eps);
    linear1(&m->lm_head, s->logits, s->x);
    return s->logits;
}

/* ============================================================== tokenizer
 * Byte-level BPE (GPT-2 / tiktoken style) as used by Llama 3 and Qwen.  The pre-tokenizer
 * regex of both models is emulated by hand; the Unicode letter / number tables come from
 * the converter (Python's unicodedata). */
typedef struct { int a, b; } range;
typedef struct {
    int n, n_merges, ignore_merges, bos, add_bos, ndig, n_eos, eos[8];
    char **str;
    uint16_t *len;
    uint8_t *special;
    int byte_tok[256];
    /* hash tables */
    int *mh_key_a, *mh_key_b, *mh_rank, *mh_out, mh_cap;   /* merges */
    int *vh, vh_cap;                                       /* vocab: bytes -> id */
    range *L, *N;
    int nL, nN;
    int *specials, n_specials;
} tokenizer;

static uint32_t hash_bytes(const char *s, int n)
{
    uint32_t h = 2166136261u;
    for (int i = 0; i < n; i++) { h ^= (uint8_t)s[i]; h *= 16777619u; }
    return h;
}
static uint32_t hash_pair(int a, int b) { return (uint32_t)a * 2654435761u ^ (uint32_t)b * 40503u; }

static void load_tokenizer(tokenizer *t, const char *path)
{
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    char mg[4];
    int32_t h[8];
    if (fread(mg, 1, 4, f) != 4 || memcmp(mg, "FP8T", 4) || fread(h, 4, 8, f) != 8 || h[0] != 1)
        die("bad tokenizer file");
    t->n = h[1]; t->n_merges = h[2]; t->ignore_merges = h[3]; t->bos = h[4]; t->add_bos = h[5];
    t->ndig = h[6]; t->n_eos = h[7];
    if (t->n_eos > 8) die("too many eos ids");
    if (fread(t->eos, 4, t->n_eos, f) != (size_t)t->n_eos) die("bad tokenizer file");
    t->str = xmalloc(sizeof(char *) * t->n);
    t->len = xmalloc(2 * t->n);
    t->special = xmalloc(t->n);
    t->specials = xmalloc(4 * t->n);
    t->n_specials = 0;
    for (int i = 0; i < 256; i++) t->byte_tok[i] = -1;
    t->vh_cap = 1;
    while (t->vh_cap < 2 * t->n) t->vh_cap <<= 1;
    t->vh = xmalloc(4 * t->vh_cap);
    memset(t->vh, 0xff, 4 * t->vh_cap);
    for (int i = 0; i < t->n; i++) {
        uint8_t hb[3];
        if (fread(hb, 1, 3, f) != 3) die("bad tokenizer file");
        int n = hb[0] | hb[1] << 8;
        t->len[i] = n;
        t->special[i] = hb[2];
        t->str[i] = xmalloc(n + 1);
        if (fread(t->str[i], 1, n, f) != (size_t)n) die("bad tokenizer file");
        t->str[i][n] = 0;
        if (!n) continue;
        if (t->special[i]) { t->specials[t->n_specials++] = i; continue; }
        if (n == 1) t->byte_tok[(uint8_t)t->str[i][0]] = i;
        uint32_t k = hash_bytes(t->str[i], n) & (t->vh_cap - 1);
        while (t->vh[k] >= 0) k = (k + 1) & (t->vh_cap - 1);
        t->vh[k] = i;
    }
    t->mh_cap = 1;
    while (t->mh_cap < 2 * t->n_merges + 2) t->mh_cap <<= 1;
    t->mh_key_a = xmalloc(4 * t->mh_cap);
    t->mh_key_b = xmalloc(4 * t->mh_cap);
    t->mh_rank = xmalloc(4 * t->mh_cap);
    t->mh_out = xmalloc(4 * t->mh_cap);
    memset(t->mh_key_a, 0xff, 4 * t->mh_cap);
    for (int r = 0; r < t->n_merges; r++) {
        int32_t m[3];
        if (fread(m, 4, 3, f) != 3) die("bad tokenizer file");
        uint32_t k = hash_pair(m[0], m[1]) & (t->mh_cap - 1);
        while (t->mh_key_a[k] >= 0) {
            if (t->mh_key_a[k] == m[0] && t->mh_key_b[k] == m[1]) break;   /* keep first (lowest rank) */
            k = (k + 1) & (t->mh_cap - 1);
        }
        if (t->mh_key_a[k] >= 0) continue;
        t->mh_key_a[k] = m[0]; t->mh_key_b[k] = m[1]; t->mh_rank[k] = r; t->mh_out[k] = m[2];
    }
    for (int w = 0; w < 2; w++) {
        int32_t n;
        if (fread(&n, 4, 1, f) != 1) die("bad tokenizer file");
        range *r = xmalloc(sizeof(range) * (n + 1));
        if (fread(r, sizeof(range), n, f) != (size_t)n) die("bad tokenizer file");
        if (w == 0) { t->L = r; t->nL = n; } else { t->N = r; t->nN = n; }
    }
    fclose(f);
}

static int vocab_lookup(const tokenizer *t, const char *s, int n)
{
    uint32_t k = hash_bytes(s, n) & (t->vh_cap - 1);
    while (t->vh[k] >= 0) {
        int id = t->vh[k];
        if (t->len[id] == n && !memcmp(t->str[id], s, n)) return id;
        k = (k + 1) & (t->vh_cap - 1);
    }
    return -1;
}

static int merge_lookup(const tokenizer *t, int a, int b, int *out)
{
    uint32_t k = hash_pair(a, b) & (t->mh_cap - 1);
    while (t->mh_key_a[k] >= 0) {
        if (t->mh_key_a[k] == a && t->mh_key_b[k] == b) { *out = t->mh_out[k]; return t->mh_rank[k]; }
        k = (k + 1) & (t->mh_cap - 1);
    }
    return -1;
}

static int in_ranges(const range *r, int n, int cp)
{
    int lo = 0, hi = n - 1;
    while (lo <= hi) {
        int mid = (lo + hi) / 2;
        if (cp < r[mid].a) hi = mid - 1;
        else if (cp > r[mid].b) lo = mid + 1;
        else return 1;
    }
    return 0;
}

static int is_space(int c)
{
    return (c >= 9 && c <= 13) || c == 32 || c == 0x85 || c == 0xA0 || c == 0x1680 ||
           (c >= 0x2000 && c <= 0x200A) || c == 0x2028 || c == 0x2029 || c == 0x202F ||
           c == 0x205F || c == 0x3000;
}

/* decode UTF-8 into code points (+ byte offsets); invalid bytes become U+DC80+byte */
static int utf8_decode(const char *s, int n, int *cp, int *off)
{
    int m = 0;
    for (int i = 0; i < n;) {
        uint8_t b = s[i];
        int len = b < 0x80 ? 1 : (b >> 5) == 6 ? 2 : (b >> 4) == 14 ? 3 : (b >> 3) == 30 ? 4 : 0;
        int c = 0, ok = len && i + len <= n;
        if (ok) {
            c = len == 1 ? b : b & (0x7F >> len);
            for (int k = 1; k < len; k++) {
                uint8_t cc = s[i + k];
                if ((cc & 0xC0) != 0x80) { ok = 0; break; }
                c = c << 6 | (cc & 0x3F);
            }
        }
        if (!ok) { c = 0xDC80 + b; len = 1; }
        off[m] = i;
        cp[m++] = c;
        i += len;
    }
    off[m] = n;
    return m;
}

static void bpe_piece(const tokenizer *t, const char *s, int n, int *out, int *nout)
{
    if (t->ignore_merges) {
        int id = vocab_lookup(t, s, n);
        if (id >= 0) { out[(*nout)++] = id; return; }
    }
    int *sym = out + *nout, ns = 0;
    for (int i = 0; i < n; i++) {
        int id = t->byte_tok[(uint8_t)s[i]];
        if (id < 0) die("tokenizer has no token for a byte");
        sym[ns++] = id;
    }
    for (;;) {
        int best = -1, bi = -1, bo = 0;
        for (int i = 0; i + 1 < ns; i++) {
            int o, r = merge_lookup(t, sym[i], sym[i + 1], &o);
            if (r >= 0 && (best < 0 || r < best)) { best = r; bi = i; bo = o; }
        }
        if (bi < 0) break;
        sym[bi] = bo;
        memmove(sym + bi + 1, sym + bi + 2, (ns - bi - 2) * sizeof(int));
        ns--;
    }
    *nout += ns;
}

#define ISL(c) in_ranges(t->L, t->nL, c)
#define ISN(c) in_ranges(t->N, t->nN, c)
/* split a text segment (no special tokens) with the Llama-3 / Qwen pre-tokenizer regex:
 * (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,D}| ?[^\s\p{L}\p{N}]+[\r\n]*
 * |\s*[\r\n]+|\s+(?!\S)|\s+ */
static void encode_segment(const tokenizer *t, const char *s, int n, int *out, int *nout)
{
    int *cp = xmalloc(sizeof(int) * (n + 1)), *off = xmalloc(sizeof(int) * (n + 1));
    int m = utf8_decode(s, n, cp, off);
    for (int i = 0; i < m;) {
        int c = cp[i], e = i;
        int c1 = i + 1 < m ? cp[i + 1] : -1;
        if (c == '\'' && c1 >= 0) {
            int l1 = tolower(c1 < 128 ? c1 : 0), l2 = i + 2 < m && cp[i + 2] < 128 ? tolower(cp[i + 2]) : 0;
            if (l1 == 's' || l1 == 't' || l1 == 'm' || l1 == 'd') e = i + 2;
            else if ((l1 == 'r' && l2 == 'e') || (l1 == 'v' && l2 == 'e') || (l1 == 'l' && l2 == 'l')) e = i + 3;
        }
        if (e == i) {
            if (ISL(c) || (c != '\r' && c != '\n' && !ISN(c) && c1 >= 0 && ISL(c1))) {
                e = i + 1;
                while (e < m && ISL(cp[e])) e++;
            } else if (ISN(c)) {
                e = i + 1;
                while (e < m && e - i < t->ndig && ISN(cp[e])) e++;
            } else if (!is_space(c) || (c == ' ' && c1 >= 0 && !is_space(c1) && !ISL(c1) && !ISN(c1))) {
                e = c == ' ' ? i + 1 : i;
                while (e < m && !is_space(cp[e]) && !ISL(cp[e]) && !ISN(cp[e])) e++;
                while (e < m && (cp[e] == '\r' || cp[e] == '\n')) e++;
            } else {
                int j = i;
                while (j < m && is_space(cp[j])) j++;
                int last_nl = -1;
                for (int k = i; k < j; k++)
                    if (cp[k] == '\r' || cp[k] == '\n') last_nl = k;
                if (last_nl >= 0) e = last_nl + 1;          /* \s*[\r\n]+ */
                else if (j == m || j - i == 1) e = j;        /* \s+(?!\S) at end, or \s+ */
                else e = j - 1;                              /* \s+(?!\S): leave one space */
            }
        }
        bpe_piece(t, s + off[i], off[e] - off[i], out, nout);
        i = e;
    }
    free(cp);
    free(off);
}

/* encode text; special-token strings (e.g. <|im_start|>) are matched verbatim */
static int encode(const tokenizer *t, const char *text, int add_bos, int *out)
{
    int n = 0, len = (int)strlen(text), seg = 0;
    if (add_bos && t->bos >= 0) out[n++] = t->bos;
    for (int i = 0; i < len;) {
        int best = -1, bl = 0;
        if (text[i] == '<')
            for (int k = 0; k < t->n_specials; k++) {
                int id = t->specials[k], l = t->len[id];
                if (l > bl && i + l <= len && !memcmp(text + i, t->str[id], l)) { best = id; bl = l; }
            }
        if (best >= 0) {
            if (i > seg) encode_segment(t, text + seg, i - seg, out, &n);
            out[n++] = best;
            i += bl;
            seg = i;
        } else i++;
    }
    if (len > seg) encode_segment(t, text + seg, len - seg, out, &n);
    return n;
}

static int is_eos(const tokenizer *t, int id)
{
    for (int i = 0; i < t->n_eos; i++)
        if (t->eos[i] == id) return 1;
    return 0;
}

/* ============================================================== sampling */
static uint64_t rng_state;
static uint32_t rng_u32(void)
{
    rng_state ^= rng_state >> 12; rng_state ^= rng_state << 25; rng_state ^= rng_state >> 27;
    return (uint32_t)((rng_state * 0x2545F4914F6CDD1Dull) >> 32);
}
static float rng_f32(void) { return (rng_u32() >> 8) / 16777216.0f; }

typedef struct { float p; int i; } prob_idx;
static int cmp_prob(const void *a, const void *b)
{
    float x = ((const prob_idx *)a)->p, y = ((const prob_idx *)b)->p;
    return x < y ? 1 : x > y ? -1 : 0;
}

static int sample(float *logits, int n, float temp, float topp, prob_idx *buf)
{
    if (temp <= 0) {
        int b = 0;
        for (int i = 1; i < n; i++) if (logits[i] > logits[b]) b = i;
        return b;
    }
    float mx = logits[0];
    for (int i = 1; i < n; i++) if (logits[i] > mx) mx = logits[i];
    double sum = 0;
    for (int i = 0; i < n; i++) { logits[i] = expf((logits[i] - mx) / temp); sum += logits[i]; }
    for (int i = 0; i < n; i++) logits[i] /= sum;
    float r = rng_f32();
    if (topp <= 0 || topp >= 1) {
        float cdf = 0;
        for (int i = 0; i < n; i++) { cdf += logits[i]; if (r < cdf) return i; }
        return n - 1;
    }
    int m = 0;
    float cut = (1.0f - topp) / (n - 1);
    for (int i = 0; i < n; i++) if (logits[i] >= cut) { buf[m].p = logits[i]; buf[m].i = i; m++; }
    qsort(buf, m, sizeof(prob_idx), cmp_prob);
    float cum = 0;
    int last = m - 1;
    for (int i = 0; i < m; i++) { cum += buf[i].p; if (cum > topp) { last = i; break; } }
    r *= cum;
    float cdf = 0;
    for (int i = 0; i <= last; i++) { cdf += buf[i].p; if (r < cdf) return buf[i].i; }
    return buf[last].i;
}

/* ============================================================== main */
static char *chat_wrap(int arch, const char *user, const char *sys)
{
    size_t n = strlen(user) + (sys ? strlen(sys) : 0) + 512;
    char *o = xmalloc(n);
    if (arch == 1) {   /* Qwen3, thinking disabled (enable_thinking=False) */
        if (sys) snprintf(o, n, "<|im_start|>system\n%s<|im_end|>\n<|im_start|>user\n%s<|im_end|>\n"
                                "<|im_start|>assistant\n<think>\n\n</think>\n\n", sys, user);
        else snprintf(o, n, "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", user);
    } else {           /* Llama 3.x */
        snprintf(o, n, "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
                       "Cutting Knowledge Date: December 2023\nToday Date: 26 Jul 2024\n\n%s<|eot_id|>"
                       "<|start_header_id|>user<|end_header_id|>\n\n%s<|eot_id|>"
                       "<|start_header_id|>assistant<|end_header_id|>\n\n", sys ? sys : "", user);
    }
    return o;
}

/* ============================================================== REPL (-r) */
/* Interactive multi-turn chat.  The KV cache is kept across turns: each turn only
 * prefills the new user message (prefixed with the end-of-turn marker of the previous
 * assistant reply), so follow-up questions start answering immediately. */
static volatile sig_atomic_t g_generating, g_interrupt;

static void on_sigint(int sig)
{
    (void)sig;
    if (g_generating) g_interrupt = 1;
    else { static const char nl[] = "\n"; ssize_t r = write(2, nl, 1); (void)r; _exit(0); }
}

/* text to prefill for one user turn; first = start of conversation */
static char *chat_turn(int arch, const char *user, const char *sys, int first)
{
    if (first) return chat_wrap(arch, user, sys);
    size_t n = strlen(user) + 256;
    char *o = xmalloc(n);
    if (arch == 1)
        snprintf(o, n, "<|im_end|>\n<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", user);
    else
        snprintf(o, n, "<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n%s<|eot_id|>"
                       "<|start_header_id|>assistant<|end_header_id|>\n\n", user);
    return o;
}

static void repl(model *m, tokenizer *tk, state *s, const char *sys, int steps, float temp, float topp)
{
    const config *c = &m->c;
    prob_idx *pbuf = xmalloc(sizeof(prob_idx) * c->vocab);
    int tty = isatty(0), pos = 0;
    char *line = NULL, *msg = NULL;
    size_t cap = 0, mlen = 0;
    signal(SIGINT, on_sigint);
    fprintf(stderr, "[fp8llm] chat REPL: context %d tokens, up to %d tokens per reply. "
                    "/reset clears the conversation, /quit (or Ctrl-D) exits, Ctrl-C stops a reply.\n"
                    "         end a line with \\ to continue on the next line.\n", s->seq, steps);
    for (;;) {
        /* read one message (lines ending with a backslash continue) */
        mlen = 0;
        if (msg) msg[0] = 0;
        int eof = 0;
        for (;;) {
            if (tty) { fputs(mlen ? "... " : "> ", stdout); fflush(stdout); }
            ssize_t n = getline(&line, &cap, stdin);
            if (n < 0) { eof = 1; break; }
            while (n > 0 && (line[n - 1] == '\n' || line[n - 1] == '\r')) line[--n] = 0;
            int cont = n > 0 && line[n - 1] == '\\';
            if (cont) line[--n] = 0;
            msg = realloc(msg, mlen + n + 2);
            memcpy(msg + mlen, line, n);
            mlen += n;
            if (cont) msg[mlen++] = '\n';
            msg[mlen] = 0;
            if (!cont) break;
        }
        if (eof && !mlen) break;
        if (!mlen) continue;
        if (!strcmp(msg, "/quit") || !strcmp(msg, "/exit")) break;
        if (!strcmp(msg, "/reset")) { pos = 0; fprintf(stderr, "[fp8llm] conversation cleared\n"); continue; }
        if (!tty) printf("> %s\n", msg);

        char *w = chat_turn(c->arch, msg, sys, pos == 0);
        int *toks = xmalloc(sizeof(int) * (strlen(w) + 8));
        int nt = encode(tk, w, 0, toks);
        if (pos > 0 && pos + nt + 16 > s->seq) {   /* context full: start over with this message */
            fprintf(stderr, "[fp8llm] context full (%d tokens), starting a new conversation\n", pos);
            free(w); free(toks);
            w = chat_turn(c->arch, msg, sys, 1);
            toks = xmalloc(sizeof(int) * (strlen(w) + 8));
            nt = encode(tk, w, 0, toks);
            pos = 0;
        }
        free(w);
        if (nt + 16 > s->seq) { fprintf(stderr, "[fp8llm] message too long for the context\n"); free(toks); continue; }

        g_interrupt = 0;
        g_generating = 1;
        double t0 = now_s();
        for (int i = 0; i < nt; i++) forward(m, s, toks[i], pos++, i == nt - 1);
        double t1 = now_s();
        free(toks);
        int gen = 0, lim = steps < s->seq - pos ? steps : s->seq - pos;
        int next = sample(s->logits, c->vocab, temp, topp, pbuf);
        while (!g_interrupt && !is_eos(tk, next) && gen < lim) {
            fwrite(tk->str[next], 1, tk->len[next], stdout);
            fflush(stdout);
            float *lg = forward(m, s, next, pos++, 1);
            gen++;
            next = sample(lg, c->vocab, temp, topp, pbuf);
        }
        g_generating = 0;
        double t2 = now_s();
        printf("\n");
        fflush(stdout);
        fprintf(stderr, "[fp8llm] %d tok prefill %.0f tok/s, %d tok decode %.1f tok/s, context %d/%d%s\n",
                nt, nt / (t1 - t0), gen, gen ? gen / (t2 - t1) : 0.0, pos, s->seq,
                g_interrupt ? " (stopped)" : gen >= lim && !is_eos(tk, next) ? " (length limit)" : "");
    }
    free(line);
    free(msg);
    free(pbuf);
}

static void usage(void)
{
    fprintf(stderr,
            "usage: fp8llm <model.fp8l> [options]\n"
            "  -z <file>   tokenizer (default: model path with .tok)\n"
            "  -i <text>   prompt\n"
            "  -c          wrap the prompt in the model's chat template\n"
            "  -r          interactive multi-turn chat (REPL); -n is per reply (default 1024),\n"
            "              -l defaults to 4096, -t to 0.7\n"
            "  -y <text>   system prompt (with -c)\n"
            "  -I <ids>    prompt as comma-separated token ids (instead of -i)\n"
            "  -n <int>    max new tokens (default 256)\n"
            "  -l <int>    context length / KV cache size (default 2048)\n"
            "  -t <float>  temperature (default 0 = greedy; 0.7 with -r)\n"
            "  -p <float>  top-p (default 0.9, used when -t > 0)\n"
            "  -s <int>    random seed\n"
            "  -T <int>    threads (default: number of CPUs; performance cores on macOS)\n"
            "  -L <file>   dump FP32 logits of every position (for validation)\n"
            "  -q          print generated token ids instead of text\n");
    exit(1);
}

int main(int argc, char **argv)
{
    if (argc < 2) usage();
    const char *mpath = argv[1], *tpath = NULL, *prompt = NULL, *ids = NULL, *sys = NULL, *dump = NULL;
    int steps = 0, ctx = 0, threads = default_threads(), chat = 0, quiet = 0, interactive = 0;
    float temp = -1, topp = 0.9f;
    uint64_t seed = (uint64_t)time(NULL);
    for (int i = 2; i < argc; i++) {
        const char *a = argv[i];
        if (a[0] != '-' || !a[1] || a[2]) usage();
        if (a[1] == 'c') { chat = 1; continue; }
        if (a[1] == 'q') { quiet = 1; continue; }
        if (a[1] == 'r') { interactive = 1; continue; }
        if (i + 1 >= argc) usage();
        const char *v = argv[++i];
        switch (a[1]) {
        case 'z': tpath = v; break;
        case 'i': prompt = v; break;
        case 'y': sys = v; break;
        case 'I': ids = v; break;
        case 'n': steps = atoi(v); break;
        case 'l': ctx = atoi(v); break;
        case 't': temp = atof(v); break;
        case 'p': topp = atof(v); break;
        case 's': seed = strtoull(v, NULL, 10); break;
        case 'T': threads = atoi(v); break;
        case 'L': dump = v; break;
        default: usage();
        }
    }
    if (!steps) steps = interactive ? 1024 : 256;
    if (!ctx) ctx = interactive ? 4096 : 2048;
    if (temp < 0) temp = interactive ? 0.7f : 0;
    rng_state = seed ? seed : 1;
    BE = fp8_backend_best();
    fp8_set_num_threads(1);          /* parallelism is ours (persistent pool) */
    pool_init(threads);

    model m;
    load_model(&m, mpath);
    config *c = &m.c;
    if (ctx > c->max_pos) ctx = c->max_pos;
    char tdef[4096];
    if (!tpath) {
        snprintf(tdef, sizeof tdef, "%s", mpath);
        char *dot = strrchr(tdef, '.');
        if (dot) strcpy(dot, ".tok");
        tpath = tdef;
    }
    tokenizer tk;
    load_tokenizer(&tk, tpath);

    if (interactive) {
        fprintf(stderr, "[fp8llm] %s: %s dim=%d layers=%d heads=%d/%d vocab=%d | backend=%s threads=%d\n",
                mpath, c->arch == 1 ? "qwen3" : "llama", c->dim, c->n_layers, c->n_heads, c->n_kv, c->vocab,
                BE->name, pool.n);
        state s;
        init_state(&s, c, ctx);
        repl(&m, &tk, &s, sys, steps, temp, topp);
        pool_free();
        munmap(m.map, m.map_len);
        return 0;
    }

    int *toks = xmalloc(sizeof(int) * (ctx + 4096 + (prompt ? 4 * strlen(prompt) : 0)));
    int nt = 0;
    if (ids) {
        for (const char *p = ids; *p;) {
            toks[nt++] = (int)strtol(p, (char **)&p, 10);
            while (*p == ',' || *p == ' ') p++;
        }
    } else {
        if (!prompt) prompt = "";
        if (chat) {
            char *w = chat_wrap(c->arch, prompt, sys);
            nt = encode(&tk, w, 0, toks);
            free(w);
        } else nt = encode(&tk, prompt, tk.add_bos, toks);
    }
    if (nt < 1) die("empty prompt");
    if (nt >= ctx) die("prompt longer than context");
    if (nt + steps > ctx) steps = ctx - nt;

    fprintf(stderr, "[fp8llm] %s: %s dim=%d layers=%d heads=%d/%d vocab=%d | backend=%s threads=%d | "
                    "prompt %d tokens\n", mpath, c->arch == 1 ? "qwen3" : "llama", c->dim, c->n_layers,
            c->n_heads, c->n_kv, c->vocab, BE->name, pool.n, nt);

    state s;
    init_state(&s, c, ctx);
    prob_idx *pbuf = xmalloc(sizeof(prob_idx) * c->vocab);
    if (getenv("FP8LLM_DUMP_LAYERS")) g_dbg = fopen(getenv("FP8LLM_DUMP_LAYERS"), "wb");
    FILE *df = dump ? fopen(dump, "wb") : NULL;
    if (dump && !df) { perror(dump); exit(1); }

    if (!quiet && !chat && !ids)
        for (int i = 0; i < nt; i++) if (!tk.special[toks[i]]) fwrite(tk.str[toks[i]], 1, tk.len[toks[i]], stdout);
    fflush(stdout);

    g_prof = getenv("FP8LLM_PROFILE") != NULL;
    double t0 = now_s(), t1 = 0;
    int gen = 0, pos = 0;
    for (; pos < nt; pos++) {
        float *lg = forward(&m, &s, toks[pos], pos, pos == nt - 1 || df);
        if (df) fwrite(lg, 4, c->vocab, df);
    }
    t1 = now_s();
    int next = sample(s.logits, c->vocab, temp, topp, pbuf);
    while (gen < steps) {
        toks[pos] = next;
        gen++;
        if (quiet) printf("%d ", next);
        else if (!is_eos(&tk, next)) fwrite(tk.str[next], 1, tk.len[next], stdout);
        fflush(stdout);
        if (is_eos(&tk, next) || gen >= steps) break;
        float *lg = forward(&m, &s, next, pos, 1);
        if (df) fwrite(lg, 4, c->vocab, df);
        pos++;
        next = sample(lg, c->vocab, temp, topp, pbuf);
    }
    double t2 = now_s();
    printf("\n");
    fprintf(stderr, "[fp8llm] prefill: %d tok in %.2f s (%.2f tok/s) | decode: %d tok in %.2f s (%.2f tok/s)\n",
            nt, t1 - t0, nt / (t1 - t0), gen > 1 ? gen - 1 : 0, t2 - t1, gen > 1 ? (gen - 1) / (t2 - t1) : 0.0);
    if (g_prof) {
        double tot = t2 - t0;
        fprintf(stderr, "[fp8llm] profile (all tokens): fp8 linears %.2f s, head %.2f s, attention %.2f s, "
                        "rest %.2f s\n", g_pt[0], g_pt[1], g_pt[2], tot - g_pt[0] - g_pt[1] - g_pt[2]);
    }
    if (df) fclose(df);
    pool_free();
    munmap(m.map, m.map_len);
    return 0;
}
