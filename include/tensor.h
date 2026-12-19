#pragma once

#include "types.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    SIMD_BACKEND_SCALAR = 0,
    SIMD_BACKEND_SSE2   = 1,
    SIMD_BACKEND_AVX2   = 2
} simd_backend_t;

#define Q8_BLOCK_SIZE 32
typedef struct {
    float  scale;
    int8_t qs[Q8_BLOCK_SIZE];
} block_q8_0_t;

typedef struct {
    uint64_t scalar_cycles;
    uint64_t sse2_cycles;
    uint64_t avx2_cycles;
    uint64_t q8_cycles;
    uint64_t smp_cycles;
    uint64_t scalar_gflops_x100;
    uint64_t sse2_gflops_x100;
    uint64_t avx2_gflops_x100;
    uint64_t q8_gops_x100;
    uint64_t smp_gflops_x100;
    uint32_t smp_cores_used;
    float    checksum;
    bool     avx2_tested;
} tensor_bench_result_t;

typedef struct {
    const char *prompt;
    char       *output_buf;
    size_t      output_cap;
    uint32_t    max_tokens;
    float       temperature;
    bool        echo_prompt;
    uint64_t    prompt_tokens;
    uint64_t    tokens_generated;
    uint64_t    elapsed_cycles;
    bool        used_external_model;
} llm_gen_request_t;

void tensor_simd_init(void);
simd_backend_t tensor_get_active_backend(void);
const char *tensor_get_backend_name(void);

float dot_f32_scalar(const float *a, const float *b, size_t n);
float dot_f32_sse2(const float *a, const float *b, size_t n);
float dot_f32_avx2_fma(const float *a, const float *b, size_t n);
float dot_f32_dispatch(const float *a, const float *b, size_t n);

void matvec_f32_dispatch(float *out, const float *weights, const float *x,
                         size_t rows, size_t cols);
void matvec_f32_smp(float *out, const float *weights, const float *x,
                    size_t rows, size_t cols);

void quantize_row_q8_0(const float *src, block_q8_0_t *dst, size_t k);
float dot_q8_0_f32(const block_q8_0_t *wq, const block_q8_0_t *xq, size_t num_blocks);
void matvec_q8_0_dispatch(float *out, const block_q8_0_t *w_blocks,
                          const block_q8_0_t *x_scratch, const float *x,
                          size_t rows, size_t cols);

void rmsnorm_f32(float *out, const float *x, const float *weight, size_t size);
void softmax_f32(float *x, size_t size);

void transformer_service_init(void);
bool transformer_has_external_weights(void);
const char *transformer_model_summary(void);
void transformer_compute_embedding(const char *text, float *out_vec, size_t dim);
float transformer_cosine_similarity(const float *a, const float *b, size_t dim);
void transformer_generate(llm_gen_request_t *req);
void tensor_run_benchmark(tensor_bench_result_t *res);

/* Built-in 100% Standalone Bare-Metal Ring-0 GGUF Qwen/Llama Engine (8-Core AVX2+FMA3) */
typedef bool (*gguf_ple_row_fn)(uint64_t row_idx, void *out_72bytes);
void gguf_engine_set_ple_reader(gguf_ple_row_fn fn);
bool gguf_engine_has_ple_active(void);
bool gguf_engine_needs_ple(void);
uint32_t gguf_engine_stage_gddr6_weights(void);
bool gguf_engine_try_init(const void *module_data, size_t module_size);
bool gguf_engine_is_loaded(void);
const char *gguf_engine_model_name(void);
int  gguf_engine_stream_chat(const char *user_prompt, uint32_t max_tokens,
                             bool stream_console, bool stream_gui,
                             char *stats_out, size_t stats_cap);
int  gguf_engine_generate_capture(const char *system_prompt, const char *user_prompt,
                                  uint32_t max_tokens, float temp,
                                  bool stream_console, bool stream_gui,
                                  char *out_buf, size_t out_cap);
void gguf_engine_set_capture_editor_stream(bool enable);
void gguf_engine_reset_chat(void);
const char *gguf_engine_last_reply(void);
bool     gguf_engine_supports_scratch(void);
uint64_t gguf_engine_bench_decode_us(uint32_t n_tokens);
int      gguf_engine_choose(const char *question, const char *user_text,
                            const char *const *options, uint32_t n_opt, float *out_margin);
uint32_t gguf_engine_get_max_ctx(void);
uint32_t gguf_engine_get_kv_pos(void);
uint32_t gguf_engine_sgf_compact(void);
uint32_t gguf_engine_sgf_get_wells(void);
uint32_t gguf_engine_sgf_get_compactions(void);

/* Live Neural & Speculative Decoding HUD Telemetry (for bare-metal `nvtop` & GUI) */
#define TENSOR_HUD_HIST_LEN 24U
typedef struct {
    bool     loaded;
    bool     is_moe;
    bool     is_qwen4;
    uint32_t ctx_pos;
    uint32_t ctx_max;
    uint32_t cur_tps_x10;
    uint32_t peak_tps_x10;
    uint32_t total_gen_tokens;
    uint32_t total_turns;
    uint32_t spec_accepted_total;
    uint32_t spec_drafted_total;
    uint32_t last_batch_verify;
    uint32_t n_layers;
    uint32_t n_experts;
    uint32_t n_experts_used;
    uint32_t weights_mib;
    uint32_t kv_mib;
    uint16_t tps_hist_x10[TENSOR_HUD_HIST_LEN];
    uint32_t hist_count;
    char     model_name[64];
    char     arch_tag[24];
} tensor_hud_metrics_t;

void gguf_engine_get_hud_metrics(tensor_hud_metrics_t *out);

/* --- Q4_0/Q6_K kernel variant switch + numeric oracle check (used by the `rsi` demo) --- */
typedef struct {
    uint32_t level;
    uint32_t prefetch_bytes;
    bool     fused_smp;
    bool     oracle_passed;
    float    max_abs_err;
    uint64_t q4_gops_x100;
    uint64_t live_tps_x100;
    uint64_t token_us;
    char     kernel_name[64];
} gguf_rsi_probe_t;

int  gguf_engine_rsi_eval_and_patch(uint32_t level, uint32_t prefetch_bytes,
                                    bool fused_smp, bool commit_if_valid,
                                    gguf_rsi_probe_t *out_probe);
uint32_t    gguf_engine_rsi_get_level(void);
const char *gguf_engine_rsi_get_kernel_name(void);

#ifdef __cplusplus
}
#endif
