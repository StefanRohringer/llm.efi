#include "tensor.h"
#include "cpu.h"
#include "memory.h"
#include "smp.h"
#include <immintrin.h>

static simd_backend_t g_backend = SIMD_BACKEND_SCALAR;

static inline float fast_fabsf(float x) {
    return x < 0.0f ? -x : x;
}

__attribute__((target("sse2")))
static inline float fast_sqrtf(float x) {
    if (x <= 0.0f) return 0.0f;
    __m128 v = _mm_set_ss(x);
    return _mm_cvtss_f32(_mm_sqrt_ss(v));
}

static inline float fast_expf(float x) {
    if (x < -80.0f) return 0.0f;
    if (x >  80.0f) x = 80.0f;
    const float inv_ln2 = 1.44269504089f;
    const float ln2     = 0.69314718056f;
    int k = (int)(x * inv_ln2 + (x >= 0.0f ? 0.5f : -0.5f));
    float r = x - (float)k * ln2;
    float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f +
              r * (0.041666668f + r * 0.0083333338f))));
    union { uint32_t u; float f; } scale;
    int exp_bits = k + 127;
    if (exp_bits <= 0) return 0.0f;
    if (exp_bits >= 255) exp_bits = 254;
    scale.u = (uint32_t)exp_bits << 23;
    return p * scale.f;
}

void tensor_simd_init(void) {
    const cpu_features_t *cpu = cpu_get_features();
    if (cpu->has_avx2 && cpu->has_fma && cpu->avx_os_enabled) {
        g_backend = SIMD_BACKEND_AVX2;
    } else if (cpu->has_sse2) {
        g_backend = SIMD_BACKEND_SSE2;
    } else {
        g_backend = SIMD_BACKEND_SCALAR;
    }
}

simd_backend_t tensor_get_active_backend(void) {
    return g_backend;
}

const char *tensor_get_backend_name(void) {
    switch (g_backend) {
        case SIMD_BACKEND_AVX2: return "AVX2 + FMA3 (256-bit YMM, 8x FP32/cycle)";
        case SIMD_BACKEND_SSE2: return "SSE2 (128-bit XMM, 4x FP32)";
        default:                return "Scalar x86_64";
    }
}

__attribute__((noinline, optimize("no-tree-vectorize")))
float dot_f32_scalar(const float *a, const float *b, size_t n) {
    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
    size_t n4 = n & ~3ULL;
    for (size_t i = 0; i < n4; i += 4) {
        sum0 += a[i + 0] * b[i + 0];
        sum1 += a[i + 1] * b[i + 1];
        sum2 += a[i + 2] * b[i + 2];
        sum3 += a[i + 3] * b[i + 3];
    }
    float total = (sum0 + sum1) + (sum2 + sum3);
    for (size_t i = n4; i < n; ++i) {
        total += a[i] * b[i];
    }
    return total;
}

__attribute__((noinline, target("sse2")))
float dot_f32_sse2(const float *a, const float *b, size_t n) {
    __m128 acc0 = _mm_setzero_ps();
    __m128 acc1 = _mm_setzero_ps();
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m128 va0 = _mm_loadu_ps(a + i);
        __m128 vb0 = _mm_loadu_ps(b + i);
        __m128 va1 = _mm_loadu_ps(a + i + 4);
        __m128 vb1 = _mm_loadu_ps(b + i + 4);
        acc0 = _mm_add_ps(acc0, _mm_mul_ps(va0, vb0));
        acc1 = _mm_add_ps(acc1, _mm_mul_ps(va1, vb1));
    }
    acc0 = _mm_add_ps(acc0, acc1);
    for (; i + 4 <= n; i += 4) {
        acc0 = _mm_add_ps(acc0, _mm_mul_ps(_mm_loadu_ps(a + i), _mm_loadu_ps(b + i)));
    }
    float tmp[4];
    _mm_storeu_ps(tmp, acc0);
    float sum = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);
    for (; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

__attribute__((target("avx2,fma")))
float dot_f32_avx2_fma(const float *a, const float *b, size_t n) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i +  0), _mm256_loadu_ps(b + i +  0), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i +  8), _mm256_loadu_ps(b + i +  8), acc1);
        acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16), acc2);
        acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24), acc3);
    }
    acc0 = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
    for (; i + 8 <= n; i += 8) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
    }
    __m128 lo = _mm256_castps256_ps128(acc0);
    __m128 hi = _mm256_extractf128_ps(acc0, 1);
    __m128 s4 = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(s4);
    __m128 sums = _mm_add_ps(s4, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    sums = _mm_add_ss(sums, shuf);
    float sum = _mm_cvtss_f32(sums);
    for (; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

float dot_f32_dispatch(const float *a, const float *b, size_t n) {
    if (g_backend == SIMD_BACKEND_AVX2) return dot_f32_avx2_fma(a, b, n);
    if (g_backend == SIMD_BACKEND_SSE2) return dot_f32_sse2(a, b, n);
    return dot_f32_scalar(a, b, n);
}

static void matvec_rows_range(float *out, const float *weights, const float *x,
                              size_t r_begin, size_t r_end, size_t cols) {
    if (g_backend == SIMD_BACKEND_AVX2) {
        for (size_t r = r_begin; r < r_end; ++r) {
            out[r] = dot_f32_avx2_fma(weights + r * cols, x, cols);
        }
    } else if (g_backend == SIMD_BACKEND_SSE2) {
        for (size_t r = r_begin; r < r_end; ++r) {
            out[r] = dot_f32_sse2(weights + r * cols, x, cols);
        }
    } else {
        for (size_t r = r_begin; r < r_end; ++r) {
            out[r] = dot_f32_scalar(weights + r * cols, x, cols);
        }
    }
}

void matvec_f32_dispatch(float *out, const float *weights, const float *x,
                         size_t rows, size_t cols) {
    matvec_rows_range(out, weights, x, 0, rows, cols);
}

typedef struct {
    float       *out;
    const float *weights;
    const float *x;
    size_t       cols;
} smp_matvec_ctx_t;

static void smp_matvec_worker(uint32_t cpu_idx, size_t begin, size_t end, void *vctx) {
    (void)cpu_idx;
    const smp_matvec_ctx_t *ctx = (const smp_matvec_ctx_t *)vctx;
    matvec_rows_range(ctx->out, ctx->weights, ctx->x, begin, end, ctx->cols);
}

void matvec_f32_smp(float *out, const float *weights, const float *x,
                    size_t rows, size_t cols) {
    if (smp_get_online_cpus() > 1 && rows >= 64 && (rows * cols) >= 16384) {
        smp_matvec_ctx_t ctx = { .out = out, .weights = weights, .x = x, .cols = cols };
        smp_parallel_for(rows, smp_matvec_worker, &ctx);
    } else {
        matvec_rows_range(out, weights, x, 0, rows, cols);
    }
}

void quantize_row_q8_0(const float *src, block_q8_0_t *dst, size_t k) {
    size_t nb = k / Q8_BLOCK_SIZE;
    for (size_t b = 0; b < nb; ++b) {
        const float *blk = src + b * Q8_BLOCK_SIZE;
        float amax = 0.0f;
        for (size_t i = 0; i < Q8_BLOCK_SIZE; ++i) {
            float v = fast_fabsf(blk[i]);
            if (v > amax) amax = v;
        }
        float d = amax / 127.0f;
        float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
        dst[b].scale = d;
        for (size_t i = 0; i < Q8_BLOCK_SIZE; ++i) {
            float scaled = blk[i] * id;
            int q = (int)(scaled + (scaled >= 0.0f ? 0.5f : -0.5f));
            if (q >  127) q =  127;
            if (q < -127) q = -127;
            dst[b].qs[i] = (int8_t)q;
        }
    }
}

__attribute__((target("avx2,fma")))
static float dot_q8_0_avx2(const block_q8_0_t *wq, const block_q8_0_t *xq, size_t num_blocks) {
    float total = 0.0f;
    for (size_t b = 0; b < num_blocks; ++b) {
        __m128i w_lo8 = _mm_loadu_si128((const __m128i *)(wq[b].qs + 0));
        __m128i w_hi8 = _mm_loadu_si128((const __m128i *)(wq[b].qs + 16));
        __m128i x_lo8 = _mm_loadu_si128((const __m128i *)(xq[b].qs + 0));
        __m128i x_hi8 = _mm_loadu_si128((const __m128i *)(xq[b].qs + 16));

        __m256i p0 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(w_lo8), _mm256_cvtepi8_epi16(x_lo8));
        __m256i p1 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(w_hi8), _mm256_cvtepi8_epi16(x_hi8));
        __m256i p  = _mm256_add_epi32(p0, p1);

        __m128i sum128 = _mm_add_epi32(_mm256_castsi256_si128(p),
                                       _mm256_extracti128_si256(p, 1));
        sum128 = _mm_add_epi32(sum128, _mm_shuffle_epi32(sum128, _MM_SHUFFLE(1, 0, 3, 2)));
        sum128 = _mm_add_epi32(sum128, _mm_shuffle_epi32(sum128, _MM_SHUFFLE(2, 3, 0, 1)));
        int32_t isum = _mm_cvtsi128_si32(sum128);

        total += (wq[b].scale * xq[b].scale) * (float)isum;
    }
    return total;
}

static float dot_q8_0_scalar(const block_q8_0_t *wq, const block_q8_0_t *xq, size_t num_blocks) {
    float total = 0.0f;
    for (size_t b = 0; b < num_blocks; ++b) {
        int32_t isum = 0;
        for (size_t i = 0; i < Q8_BLOCK_SIZE; ++i) {
            isum += (int32_t)wq[b].qs[i] * (int32_t)xq[b].qs[i];
        }
        total += (wq[b].scale * xq[b].scale) * (float)isum;
    }
    return total;
}

float dot_q8_0_f32(const block_q8_0_t *wq, const block_q8_0_t *xq, size_t num_blocks) {
    if (g_backend == SIMD_BACKEND_AVX2) return dot_q8_0_avx2(wq, xq, num_blocks);
    return dot_q8_0_scalar(wq, xq, num_blocks);
}

void matvec_q8_0_dispatch(float *out, const block_q8_0_t *w_blocks,
                          const block_q8_0_t *x_scratch, const float *x,
                          size_t rows, size_t cols) {
    size_t nb = cols / Q8_BLOCK_SIZE;
    block_q8_0_t *xq = (block_q8_0_t *)x_scratch;
    quantize_row_q8_0(x, xq, cols);
    for (size_t r = 0; r < rows; ++r) {
        out[r] = dot_q8_0_f32(w_blocks + r * nb, xq, nb);
    }
}

void rmsnorm_f32(float *out, const float *x, const float *weight, size_t size) {
    float ss = dot_f32_dispatch(x, x, size);
    ss = ss / (float)size + 1e-5f;
    float inv_rms = 1.0f / fast_sqrtf(ss);
    for (size_t i = 0; i < size; ++i) {
        out[i] = weight[i] * (inv_rms * x[i]);
    }
}

void softmax_f32(float *x, size_t size) {
    if (size == 0) return;
    float max_val = x[0];
    for (size_t i = 1; i < size; ++i) {
        if (x[i] > max_val) max_val = x[i];
    }
    float sum = 0.0f;
    for (size_t i = 0; i < size; ++i) {
        x[i] = fast_expf(x[i] - max_val);
        sum += x[i];
    }
    float inv_sum = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
    for (size_t i = 0; i < size; ++i) {
        x[i] *= inv_sum;
    }
}

typedef struct {
    float       *out;
    const float *w;
    const float *x;
    size_t       cols;
    size_t       iters;
} smp_bench_ctx_t;

static void smp_bench_worker(uint32_t cpu_idx, size_t begin, size_t end, void *vctx) {
    (void)cpu_idx;
    const smp_bench_ctx_t *ctx = (const smp_bench_ctx_t *)vctx;
    for (size_t it = 0; it < ctx->iters; ++it) {
        matvec_rows_range(ctx->out, ctx->w, ctx->x, begin, end, ctx->cols);
    }
}

/* Cycle-accurate Single-Core & Multi-Core SMP Tensor MatVec Benchmark (512 x 512 x 64 = 33.55M FLOPs) */
void tensor_run_benchmark(tensor_bench_result_t *res) {
    if (!res) return;
    kmemset(res, 0, sizeof(*res));

    const size_t rows  = 512;
    const size_t cols  = 512;
    const size_t iters = 64;
    const uint64_t total_flops = 2ULL * rows * cols * iters; /* 33,554,432 FLOPs */

    tensor_arena_t *arena = memory_get_tensor_arena();
    uint64_t mark = arena_mark(arena);

    float *W   = (float *)arena_alloc(arena, rows * cols * sizeof(float));
    float *X   = (float *)arena_alloc(arena, cols * sizeof(float));
    float *Out = (float *)arena_alloc(arena, rows * sizeof(float));
    size_t nb  = cols / Q8_BLOCK_SIZE;
    block_q8_0_t *WQ = (block_q8_0_t *)arena_alloc(arena, rows * nb * sizeof(block_q8_0_t));
    block_q8_0_t *XQ = (block_q8_0_t *)arena_alloc(arena, nb * sizeof(block_q8_0_t));

    if (!W || !X || !Out || !WQ || !XQ) {
        arena_reset_to(arena, mark);
        return;
    }

    for (size_t i = 0; i < rows * cols; ++i) {
        W[i] = (float)((int)(i % 31) - 15) * 0.03125f;
    }
    for (size_t i = 0; i < cols; ++i) {
        X[i] = (float)((int)(i % 17) - 8) * 0.0625f;
    }
    for (size_t r = 0; r < rows; ++r) {
        quantize_row_q8_0(W + r * cols, WQ + r * nb, cols);
    }

    float sink = 0.0f;

    /* 1. Scalar FP32 (1 Core) */
    uint64_t t0 = rdtsc_ordered();
    for (size_t it = 0; it < iters; ++it) {
        for (size_t r = 0; r < rows; ++r) {
            Out[r] = dot_f32_scalar(W + r * cols, X, cols);
        }
        sink += Out[it & (rows - 1)];
    }
    res->scalar_cycles = rdtsc_ordered() - t0;

    /* 2. SSE2 128-bit (1 Core) */
    t0 = rdtsc_ordered();
    for (size_t it = 0; it < iters; ++it) {
        for (size_t r = 0; r < rows; ++r) {
            Out[r] = dot_f32_sse2(W + r * cols, X, cols);
        }
        sink += Out[it & (rows - 1)];
    }
    res->sse2_cycles = rdtsc_ordered() - t0;

    /* 3. AVX2 + FMA3 256-bit (1 Core) */
    if (g_backend == SIMD_BACKEND_AVX2) {
        res->avx2_tested = true;
        t0 = rdtsc_ordered();
        for (size_t it = 0; it < iters; ++it) {
            for (size_t r = 0; r < rows; ++r) {
                Out[r] = dot_f32_avx2_fma(W + r * cols, X, cols);
            }
            sink += Out[it & (rows - 1)];
        }
        res->avx2_cycles = rdtsc_ordered() - t0;
    }

    /* 4. Q8_0 INT8 Quantized (1 Core) */
    t0 = rdtsc_ordered();
    for (size_t it = 0; it < iters; ++it) {
        quantize_row_q8_0(X, XQ, cols);
        for (size_t r = 0; r < rows; ++r) {
            Out[r] = dot_q8_0_f32(WQ + r * nb, XQ, nb);
        }
        sink += Out[it & (rows - 1)];
    }
    res->q8_cycles = rdtsc_ordered() - t0;

    /* 5. Multi-Core SMP Parallel SIMD (All Online Cores simultaneously) */
    res->smp_cores_used = smp_get_online_cpus();
    smp_bench_ctx_t bctx = { .out = Out, .w = W, .x = X, .cols = cols, .iters = iters };
    /* 4-pass warm-up wakes all cores out of idle/PLE & warms L1/L2 caches */
    for (int w = 0; w < 4; ++w) {
        smp_parallel_for(rows, smp_bench_worker, &bctx);
    }
    t0 = rdtsc_ordered();
    smp_parallel_for(rows, smp_bench_worker, &bctx);
    res->smp_cycles = rdtsc_ordered() - t0;
    sink += Out[0];

    res->checksum = sink;

    uint64_t tsc_khz = cpu_get_features()->tsc_khz;
    if (res->scalar_cycles > 0)
        res->scalar_gflops_x100 = (total_flops * tsc_khz * 100ULL) / (res->scalar_cycles * 1000000ULL);
    if (res->sse2_cycles > 0)
        res->sse2_gflops_x100   = (total_flops * tsc_khz * 100ULL) / (res->sse2_cycles * 1000000ULL);
    if (res->avx2_cycles > 0)
        res->avx2_gflops_x100   = (total_flops * tsc_khz * 100ULL) / (res->avx2_cycles * 1000000ULL);
    if (res->q8_cycles > 0)
        res->q8_gops_x100       = (total_flops * tsc_khz * 100ULL) / (res->q8_cycles * 1000000ULL);
    if (res->smp_cycles > 0)
        res->smp_gflops_x100    = (total_flops * tsc_khz * 100ULL) / (res->smp_cycles * 1000000ULL);

    arena_reset_to(arena, mark);
}
