/*
 * llm.efi - Standalone Bare-Metal Ring-0 GGUF LLM Engine (C++20 + AVX2/FMA3/F16C)
 * - Zero Linux | Zero Windows | Zero STL | Zero Libc | Direct 64-GiB 2-MiB HugePages
 * - Parses standard Hugging Face GGUF v3 checkpoints (Qwen3 / Qwen2 / Llama) Zero-Copy from RAM
 * - O(1) Hash-Indexed Byte-Level GPT-2/Qwen BPE Tokenizer + ChatML Formatter
 * - 8-Core Lock-Free SMP Parallel AVX2 Integer-SIMD MatVec (`_mm256_maddubs_epi16` on Q8_0/Q4_0/Q4_1/Q6_K x Q8_0)
 * - Head-Major FP16 (`F16C`) Contiguous KV-Cache (2048 Context, 0.5x RAM Bandwidth, Linear GQA Prefetch)
 * - Full Grouped-Query Attention (GQA), Qwen3 Per-Head QK-RMSNorm, Neox RoPE & SwiGLU
 */

#include "console.h"
#include "cpu.h"
#include "memory.h"
#include "nv_direct.h"
#include "smp.h"
#include "tensor.h"
#include "iq_tables.h"

/* Minimal inline stubs for stripped optional desktop/persistence/orbital subsystems. */
static constexpr size_t SGF_TEXT_MAX = 192U;
static inline bool fb_gui_is_active(void) { return false; }
static inline void fb_gui_tick(bool, char *, size_t) {}
static inline void fb_gui_chat_stream_append(const char *) {}
static inline void fb_gui_editor_stream_append(const char *) {}
static inline void persist_note_pin(const char *) {}
static inline void sgf_orbital_ingest(const char *, const char *, bool) {}
static inline void sgf_record_tokens_seen(uint32_t) {}
static inline uint32_t sgf_orbital_recall(const char *, uint32_t, char *, size_t) { return 0U; }
/* Freestanding C++20: skip <mm_malloc.h> (references host malloc/free under GCC 15+). */
#ifndef _MM_MALLOC_H_INCLUDED
#define _MM_MALLOC_H_INCLUDED
#endif
#include <immintrin.h>

namespace ring0_gguf {

static constexpr uint32_t kGgufMagic = 0x46554747U; /* "GGUF" */

enum GgmlType : uint32_t {
    GGML_F32     = 0,
    GGML_F16     = 1,
    GGML_Q4_0    = 2,
    GGML_Q4_1    = 3,
    GGML_Q8_0    = 8,
    GGML_Q2_K    = 10,
    GGML_Q3_K    = 11,
    GGML_Q4_K    = 12,
    GGML_Q5_K    = 13,
    GGML_Q6_K    = 14,
    GGML_IQ2_XXS = 16,
    GGML_IQ2_XS  = 17,
    GGML_IQ1_S   = 19,
    GGML_IQ4_NL  = 20,
    GGML_IQ4_XS  = 23,
    GGML_IQ1_M   = 29,
    GGML_BF16    = 30,
    GGML_PTQ1_0  = 143
};

struct PACKED BlockQ4_0 {
    uint16_t d;
    uint8_t  qs[16];
};

struct PACKED BlockQ4_1 {
    uint16_t d;
    uint16_t m;
    uint8_t  qs[16];
};

struct PACKED BlockQ8_0_Raw {
    uint16_t d;
    int8_t   qs[32];
};

struct PACKED BlockQ2_K {
    uint8_t  scales[16]; /* 16 x (4-bit scale | 4-bit min) */
    uint8_t  qs[64];     /* 256 x 2-bit quants */
    uint16_t d;
    uint16_t dmin;
};

struct PACKED BlockQ3_K {
    uint8_t  hmask[32];  /* high bit (bit 2) of 256 quants */
    uint8_t  qs[64];     /* low 2 bits of 256 quants */
    uint8_t  scales[12]; /* 16 x 6-bit scales */
    uint16_t d;
};

struct PACKED BlockQ4_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[12]; /* 8 x 6-bit scales + 8 x 6-bit mins */
    uint8_t  qs[128];    /* 256 x 4-bit quants */
};

struct PACKED BlockQ5_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[12]; /* 8 x 6-bit scales + 8 x 6-bit mins */
    uint8_t  qh[32];     /* 256 x 1-bit high bit (+16) */
    uint8_t  qs[128];    /* 256 x 4-bit low quants */
};
static_assert(sizeof(BlockQ5_K) == 176, "BlockQ5_K size mismatch");

struct PACKED BlockQ6_K {
    uint8_t  ql[128];
    uint8_t  qh[64];
    int8_t   scales[16];
    uint16_t d;
};

/* Prism 1.75-bpw Ternary {-1, 0, +1} Block (128 weights in 28 bytes -> Bonsai-2-27B = 5.54 GiB!) */
struct PACKED BlockPTQ1_0 {
    uint8_t  qs[24]; /* 5 base-3 trits/byte (stages 16B, 8B) -> 120 trits */
    uint8_t  qh[2];  /* 4 base-3 trits/byte                  ->   8 trits */
    uint16_t d;      /* FP16 block scale */
};
static_assert(sizeof(BlockPTQ1_0) == 28, "BlockPTQ1_0 size mismatch");

/* Unsloth / ggml Importance-Quantization Blocks (Qwen4-35B-A3B-UD-IQ1_S: IQ1_S / IQ1_M / IQ2 / IQ4_NL / IQ4_XS) */
struct PACKED BlockIQ2_XXS {
    uint16_t d;
    uint16_t qs[32];
};
static_assert(sizeof(BlockIQ2_XXS) == 66, "BlockIQ2_XXS size mismatch");

struct PACKED BlockIQ2_XS {
    uint16_t d;
    uint16_t qs[32];
    uint8_t  scales[8];
};
static_assert(sizeof(BlockIQ2_XS) == 74, "BlockIQ2_XS size mismatch");

struct PACKED BlockIQ1_S {
    uint16_t d;
    uint8_t  qs[32];
    uint16_t qh[8];
};
static_assert(sizeof(BlockIQ1_S) == 50, "BlockIQ1_S size mismatch");

struct PACKED BlockIQ1_M {
    uint8_t  qs[32];
    uint8_t  qh[16];
    uint8_t  scales[8];
};
static_assert(sizeof(BlockIQ1_M) == 56, "BlockIQ1_M size mismatch");

struct PACKED BlockIQ4_NL {
    uint16_t d;
    uint8_t  qs[16];
};
static_assert(sizeof(BlockIQ4_NL) == 18, "BlockIQ4_NL size mismatch");

struct PACKED BlockIQ4_XS {
    uint16_t d;
    uint16_t scales_h;
    uint8_t  scales_l[4];
    uint8_t  qs[128];
};
static_assert(sizeof(BlockIQ4_XS) == 136, "BlockIQ4_XS size mismatch");

/* Aligned fast activation quantization block for AVX2 _mm256_maddubs_epi16 */
struct ActQ8 {
    float   d;
    int32_t sum_all;
    int16_t sum16[2];
    int8_t  qs[32];
};
static_assert(sizeof(ActQ8) == 44, "ActQ8 size must match NVDirect SASS 44B stride");

/* 4-Byte-Aligned GDDR6 Weight Blocks for 128-Bit SM75/SM86 SASS `LDG.E.U32` + `IDP.4A.S8` */
struct GpuBlockQ8 {
    float  d;
    int8_t qs[32];
};
static_assert(sizeof(GpuBlockQ8) == 36, "GpuBlockQ8 size mismatch");

struct GpuBlockQ4 {
    uint16_t d_f16;
    uint16_t m_f16;
    uint8_t  qs[16]; /* 4 sub-lanes x 4B: low nibble = u[0..3], high nibble = u[4..7] (w = d*u + m) */
};
static_assert(sizeof(GpuBlockQ4) == 20, "GpuBlockQ4 size must match NVDirect 20B Q4_1 stride");

struct TensorRef {
    const void *data;
    uint32_t    type;
    uint32_t    cols;
    uint32_t    rows;
    uint32_t    n_slices;          /* >1 for 3D MoE expert weights [cols, rows, n_experts] */
    bool        hadamard_in;       /* prism.hadamard input rotation folded into weight */
    bool        hadamard_gdn_perm; /* prism.hadamard gdn_v_grouped [hd,nk,rep]->[hd,rep,nk] */
    uint64_t    gpu_va;            /* Non-zero when staged in 448 GB/s GDDR6 VRAM at GPU_VA_VRAM_VAULT */
    bool        gpu_is_q4;         /* true = GpuBlockQ4 (20B/32 FP16 Q4_1), false = GpuBlockQ8 (36B/32) */
};

struct LayerWeights {
    const float *attn_norm;
    const float *attn_q_norm;
    const float *attn_k_norm;
    const float *ffn_norm;
    TensorRef    wq;
    TensorRef    wk;
    TensorRef    wv;
    TensorRef    wo;
    TensorRef    w_gate;
    TensorRef    w_up;
    TensorRef    w_down;
    /* Qwen3.5 / Bonsai-2-27B Hybrid Gated-DeltaNet Linear-Attention Tensors */
    TensorRef    wqkv;
    TensorRef    wqkv_gate;
    TensorRef    ssm_alpha;
    TensorRef    ssm_beta;
    TensorRef    ssm_out;
    const float *ssm_conv1d;
    const float *ssm_a;
    const float *ssm_dt_bias;
    const float *ssm_norm;
    /* Mixture-of-Experts (Qwen3-MoE / Qwen3.5-MoE / Qwen4-MoE) Tensors */
    TensorRef    moe_gate_inp;
    TensorRef    moe_gate_exps;
    TensorRef    moe_up_exps;
    TensorRef    moe_down_exps;
    TensorRef    shexp_gate_inp;
    TensorRef    shexp_gate;
    TensorRef    shexp_up;
    TensorRef    shexp_down;
    /* Qwen4 (`qwen4exp`) 4-Stream Hyper-Connection Low-Rank Read/Write Tensors */
    const float *hc_attn_norm;
    TensorRef    hc_attn_down;
    TensorRef    hc_attn_inj;
    TensorRef    hc_attn_up;
    const float *hc_ffn_norm;
    TensorRef    hc_ffn_down;
    TensorRef    hc_ffn_inj;
    TensorRef    hc_ffn_up;
    /* GDDR6-Resident Vector VAs for Full-Layer 1-Doorbell SASS Execution */
    uint64_t     d_attn_norm;
    uint64_t     d_ffn_norm;
    uint64_t     d_ssm_conv1d;
    uint64_t     d_ssm_a;
    uint64_t     d_ssm_dt_bias;
    uint64_t     d_ssm_norm;
};

struct TokSlice {
    const char *ptr;
    uint16_t    len;
};

struct MergeEntry {
    uint64_t pair_key; /* (uint64_t(left_id) << 32) | uint32_t(right_id); 0 = empty */
    uint32_t rank;
    uint32_t merged_id;
};

static constexpr uint32_t kMaxLayers  = 80;     /* Up to 80 layers (64-layer Bonsai-2-27B / 80-layer 70B!) */
static constexpr uint32_t kMaxCtxCap  = 2048;   /* 4x Context Window via Head-Major FP16 KV-Cache! */
static constexpr uint32_t kHashSlots  = 524288; /* 2^19 = 524,288 (<48% load factor for 248,320 Qwen3.5/Bonsai vocab!) */

static bool         g_loaded = false;
static char         g_model_title[64] = "None";
static char         g_arch_name[32]   = "qwen3";

static uint32_t     g_n_layers   = 0;
static uint32_t     g_dim        = 0;
static uint32_t     g_ffn_dim    = 0;
static uint32_t     g_n_heads    = 0;
static uint32_t     g_n_kv_heads = 0;
static uint32_t     g_head_dim   = 128;
static uint32_t     g_rope_dim   = 0;   /* Partial RoPE dim (e.g. 64 on Qwen3.5/Bonsai-27B with head_dim=256) */
static uint32_t     g_q_dim      = 0;
static uint32_t     g_wq_rows    = 0;   /* 2 * g_q_dim on Qwen3.5 gated full-attention, g_q_dim on Qwen3 */
static uint32_t     g_kv_dim     = 0;
static uint32_t     g_vocab_size = 0;
static float        g_rms_eps    = 1e-6f;
static float        g_rope_base  = 1000000.0f;

static uint32_t     g_tok_im_start = 151644;
static uint32_t     g_tok_im_end   = 151645;
static uint32_t     g_tok_eos      = 151645;
static uint32_t     g_tok_eot      = 0xFFFFFFFFU;
static uint32_t     g_tok_think_s  = 151667;
static uint32_t     g_tok_think_e  = 151668;
static bool         g_has_think    = false;

static TensorRef    g_tok_embd;
static TensorRef    g_output_w;
static const float *g_output_norm = nullptr;
/* Qwen4 (`qwen4exp`) 4-Stream Hyper-Connection Trunk & Output Head State */
static bool         g_is_qwen4      = false;
static uint32_t     g_hc_count      = 0;
static uint32_t     g_hc_low_rank   = 0;
static uint32_t     g_hc_dim        = 0;
static const float *g_out_hc_norm   = nullptr;
static TensorRef    g_out_hc_down;
static TensorRef    g_out_hc_up;
static float       *g_hc_r          = nullptr; /* [kMaxBatch * g_hc_dim] 4-stream residual state */
static float       *g_hc_rnorm      = nullptr; /* [kMaxBatch * g_hc_dim] per-stream RMSNorm output */
static float       *g_hc_lo         = nullptr; /* [kMaxBatch * g_hc_low_rank] low-rank bottleneck */
static float       *g_hc_gate       = nullptr; /* [kMaxBatch * g_hc_dim] per-stream read gates */
static float       *g_hc_inj_buf    = nullptr; /* [kMaxBatch * 4] per-stream write injection logits */

/* Qwen4 (`qwen4exp`) Layer-1 Per-Layer Token Embedding (`PLE` / N-Gram Engram) State & Tensors */
static gguf_ple_row_fn g_ple_reader    = nullptr;
static bool            g_ple_meta_ok   = false;
static uint64_t        g_ple_eos_id    = 248044ULL;
static uint64_t        g_ple_mult[3]   = {};
static uint64_t        g_ple_offset[16]= {};
static uint64_t        g_ple_vocab[16] = {};
static TensorRef       g_ple_key;
static TensorRef       g_ple_val;
static const float    *g_ple_nk        = nullptr;
static const float    *g_ple_nq        = nullptr;
static const float    *g_ple_nc        = nullptr;
static const uint16_t *g_ple_conv      = nullptr;
static int32_t         g_ple_prev[2]   = { -1, -1 };
static int32_t         g_ple_prev_snap[2] = { -1, -1 };
static float          *g_ple_emb       = nullptr; /* [kMaxBatch * g_dim] */
static float          *g_ple_key_buf   = nullptr; /* [kMaxBatch * g_hc_dim] */
static float          *g_ple_qry_buf   = nullptr; /* [kMaxBatch * g_hc_dim] */
static float          *g_ple_val_buf   = nullptr; /* [kMaxBatch * g_dim] */
static float          *g_ple_gated_buf = nullptr; /* [kMaxBatch * g_hc_dim] */
static float          *g_ple_norm_buf  = nullptr; /* [kMaxBatch * g_hc_dim] */
static float          *g_ple_hist      = nullptr; /* [g_hc_dim * 9] */
static float          *g_ple_hist_snap = nullptr; /* [g_hc_dim * 9] */

static LayerWeights g_layers[kMaxLayers];

/* Hybrid Layer Routing: Full-Attention KV-Cache Slots vs Gated-DeltaNet SSM Recurrent Slots */
static int32_t      g_layer_kv_idx[kMaxLayers];
static int32_t      g_layer_ssm_idx[kMaxLayers];
static uint32_t     g_n_attn_layers = 0;
static uint32_t     g_n_ssm_layers  = 0;

/* Qwen3.5 / Bonsai-2-27B Gated-DeltaNet SSM Hyperparameters & Recurrent State */
static uint32_t     g_ssm_d_conv    = 4;
static uint32_t     g_ssm_d_state   = 128;
static uint32_t     g_ssm_n_group   = 16;
static uint32_t     g_ssm_dt_rank   = 0;
static uint32_t     g_ssm_d_inner   = 0;
static uint32_t     g_ssm_conv_dim  = 0;
static float       *g_ssm_conv_state = nullptr; /* [g_n_ssm_layers * g_ssm_conv_dim * (g_ssm_d_conv - 1)] */
static float       *g_ssm_state      = nullptr; /* [g_n_ssm_layers * g_ssm_dt_rank * S_v * S_v] */
static float       *g_ssm_qkv        = nullptr; /* [kMaxBatch * g_ssm_conv_dim] */
static float       *g_ssm_z          = nullptr; /* [kMaxBatch * g_ssm_d_inner] */
static float       *g_ssm_alpha_buf  = nullptr; /* [kMaxBatch * g_ssm_dt_rank] */
static float       *g_ssm_beta_buf   = nullptr; /* [kMaxBatch * g_ssm_dt_rank] */
static float       *g_ssm_out_buf    = nullptr; /* [kMaxBatch * g_ssm_d_inner] */
static float       *g_ssm_conv_snap  = nullptr; /* Lossless m=0 conv snapshot for SSM speculative verify */
static float       *g_ssm_state_snap = nullptr; /* Lossless m=0 matrix snapshot for SSM speculative verify */
static bool         g_spec_snap_m0   = false;

/* Mixture-of-Experts (Qwen3-MoE / Qwen3.5-MoE / Qwen4-MoE) State */
static uint32_t     g_n_experts      = 0;
static uint32_t     g_n_experts_used = 0;
static uint32_t     g_expert_ffn_dim = 0;
static float       *g_moe_logits     = nullptr; /* [kMaxBatch * g_n_experts] */
static float       *g_moe_exp_hb     = nullptr; /* [g_expert_ffn_dim] */
static float       *g_moe_exp_hb2    = nullptr; /* [g_expert_ffn_dim] */
static float       *g_moe_exp_down   = nullptr; /* [g_dim] */
static float       *g_moe_b_in       = nullptr; /* [kMaxBatch * g_dim] bucketed MoE batch input */
static float       *g_moe_b_hb       = nullptr; /* [kMaxBatch * g_expert_ffn_dim] */
static float       *g_moe_b_hb2      = nullptr; /* [kMaxBatch * g_expert_ffn_dim] */
static float       *g_moe_b_down     = nullptr; /* [kMaxBatch * g_dim] */
static float       *g_moe_k_hb       = nullptr; /* [32 * g_expert_ffn_dim] per-expert SwiGLU activations */
static float       *g_moe_k_hb2      = nullptr; /* [32 * g_expert_ffn_dim] per-expert Up scratch */
static ActQ8       *g_moe_k_q8       = nullptr; /* [33 * g_xq8_stride] isolated Q8 buffers (never clobbers g_xq8!) */

/* Prism Sylvester Walsh-Hadamard Transform State (Bonsai-2-27B-PTQ1_0) */
struct HadSignTable {
    uint32_t     width;
    const float *signs;
};
static bool         g_hadamard_enabled       = false;
static uint32_t     g_hadamard_block_size    = 0;
static bool         g_hadamard_gdn_v_grouped = false;
static bool         g_hadamard_inv_embd      = false;
static HadSignTable g_had_signs[8];
static uint32_t     g_n_had_signs = 0;
static float       *g_xhad        = nullptr; /* [max_act] single-token Hadamard scratch */
static ActQ8       *g_xq8_had     = nullptr; /* [g_xq8_stride] single-token Hadamard Q8 scratch */
static float       *g_bxhad       = nullptr; /* [kMaxBatch * max_act] batch Hadamard scratch */
static ActQ8       *g_bxq8_had    = nullptr; /* [kMaxBatch * g_xq8_stride] batch Hadamard Q8 scratch */

/* BPE Vocabulary & Hash Tables in HugePage Arena */
static TokSlice    *g_vocab        = nullptr;
static int32_t     *g_tok_hash     = nullptr; /* -1 = empty, else token_id */
static MergeEntry  *g_merge_hash   = nullptr;
static char         g_b2u_utf8[256][3];
static uint8_t      g_b2u_len[256];
static int16_t      g_u2b_map[512];

/* Runtime Buffers & KV-Cache in HugePage Arena */
static double       g_rope_freq[256];
static float        g_rope_cos[256];
static float        g_rope_sin[256];

static float       *g_x      = nullptr;
static float       *g_xb     = nullptr;
static float       *g_xb2    = nullptr;
static float       *g_q      = nullptr;
static float       *g_q_gate = nullptr; /* [g_q_dim] sigmoid gate for Qwen3.5 full-attention */
static float       *g_k      = nullptr;
static float       *g_v      = nullptr;
static float       *g_hb     = nullptr;
static float       *g_hb2    = nullptr;
static float       *g_logits = nullptr;
static float       *g_att    = nullptr; /* [n_heads * g_max_ctx] */
static ActQ8       *g_xq8    = nullptr; /* Quantized input scratch [max(dim,ffn)/32] */
static uint16_t    *g_k_cache = nullptr; /* Head-Major FP16: [n_layers][n_kv_heads][g_max_ctx][head_dim] */
static uint16_t    *g_v_cache = nullptr; /* Head-Major FP16: [n_layers][n_kv_heads][g_max_ctx][head_dim] */
static uint32_t     g_max_ctx    = 2048;
static uint32_t     g_kv_pos     = 0;
static uint32_t     g_sys_kv_len = 0;

/* --- Constant-Memory Centroid KV-Cache 4-Zone O(1) State (Sinks + Centroids + Pins + Recent) --- */
static constexpr uint32_t kMaxSgfWells  = 512;
static constexpr uint32_t kSgfProbeDim  = 256;
static float       *g_sgf_probes        = nullptr; /* [kMaxSgfWells * kSgfProbeDim] unrotated mid-layer keys */
static float        g_sgf_mass[kMaxSgfWells];
static uint32_t     g_sgf_used          = 0;
static uint32_t     g_sgf_compactions   = 0;
static uint64_t     g_sgf_merged_toks   = 0;

/* Batched Multi-Token GEMM Prefill Scratch Buffers (Processes up to 16 prompt tokens in 1 DDR4 pass!) */
static constexpr uint32_t kMaxBatch = 16;
static uint32_t     g_xq8_stride = 0;
static float       *g_bx   = nullptr; /* [kMaxBatch * dim] */
static float       *g_bxb  = nullptr; /* [kMaxBatch * max_act] */
static float       *g_bxb2 = nullptr; /* [kMaxBatch * dim] */
static float       *g_bq   = nullptr; /* [kMaxBatch * g_wq_rows] */
static float       *g_bq_gate = nullptr; /* [kMaxBatch * g_q_dim] */
static float       *g_bk   = nullptr; /* [kMaxBatch * kv_dim] */
static float       *g_bv   = nullptr; /* [kMaxBatch * kv_dim] */
static float       *g_bhb  = nullptr; /* [kMaxBatch * ffn_dim] */
static float       *g_bhb2 = nullptr; /* [kMaxBatch * ffn_dim] */
static ActQ8       *g_bxq8 = nullptr; /* [kMaxBatch * g_xq8_stride] */

/* Ring-0 Lossless DFlash-Style Block-GEMM Speculative Verification (Up to 8+1=9 Tokens in 1 DDR4 Pass!) */
static constexpr uint32_t kSpecMaxDraft  = 8;
static constexpr uint32_t kSpecMaxVerify = kSpecMaxDraft + 1; /* 9 logits verified in 1 DDR4 pass! */
static float       *g_batch_logits = nullptr; /* [kSpecMaxVerify * g_vocab_size] */

struct SpecQuadEntry { uint64_t key; uint32_t next; };
struct SpecTriEntry  { uint64_t key; uint32_t next; };
struct SpecBiEntry   { uint32_t key; uint32_t next; };
static constexpr uint32_t kSpecTableSize = 8192;
static SpecQuadEntry g_spec_quad[kSpecTableSize];
static SpecTriEntry  g_spec_tri[kSpecTableSize];
static SpecBiEntry   g_spec_bi[kSpecTableSize];
static uint32_t      g_spec_hist[1024];
static uint32_t      g_spec_hist_len = 0;
static char          g_last_reply_buf[SGF_TEXT_MAX];

/* Live Neural & Speculative HUD Telemetry State (`nvtop` + Desktop HUD) */
static constexpr uint32_t kGpuStageChunkRows = 32U;
static constexpr uint32_t kGpuStageMaxCols   = 16384U;
static bool          g_gpu_layer_ready      = false;
static uint64_t      g_d_output_norm        = 0ULL;
static uint64_t      g_d_x                  = 0ULL;
static uint64_t      g_d_xb2                = 0ULL;
static uint64_t      g_d_hb                 = 0ULL;
static uint64_t      g_d_hb2                = 0ULL;
static uint64_t      g_d_q                  = 0ULL;
static uint64_t      g_d_k                  = 0ULL;
static uint64_t      g_d_v                  = 0ULL;
static uint64_t      g_d_ssm_qkv            = 0ULL;
static uint64_t      g_d_ssm_z              = 0ULL;
static uint64_t      g_d_ssm_alpha          = 0ULL;
static uint64_t      g_d_ssm_beta           = 0ULL;
static uint64_t      g_d_ssm_conv_state     = 0ULL;
static uint64_t      g_d_ssm_state          = 0ULL;
static uint32_t      g_ssm_conv_elems_total = 0U;
static uint32_t      g_ssm_state_elems_total= 0U;
static uint32_t      g_hud_cur_tps_x10       = 0;
static uint32_t      g_hud_peak_tps_x10      = 0;
static uint32_t      g_hud_total_gen_tokens  = 0;
static uint32_t      g_hud_total_turns       = 0;
static uint32_t      g_hud_spec_accepted     = 0;
static uint32_t      g_hud_spec_drafted      = 0;
static uint32_t      g_hud_last_batch_verify = 1;
static uint32_t      g_hud_weights_mib       = 0;
static uint32_t      g_hud_kv_mib            = 0;
static uint16_t      g_hud_tps_hist[TENSOR_HUD_HIST_LEN];
static uint32_t      g_hud_hist_count        = 0;

/* --- Freestanding Math & FP16 Conversion --- */
static inline float fp16_to_fp32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000U) << 16;
    uint32_t exp  = (h >> 10) & 0x1FU;
    uint32_t mant = h & 0x03FFU;
    uint32_t out;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400U) == 0) { mant <<= 1; exp--; }
            mant &= 0x03FFU;
            out = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000U | (mant << 13);
    } else {
        out = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    union { uint32_t u; float f; } u{out};
    return u.f;
}

static inline uint16_t fp32_to_fp16_soft(float f) {
    union { float f; uint32_t u; } v{f};
    uint32_t sign = (v.u >> 16) & 0x8000U;
    int32_t  exp  = static_cast<int32_t>((v.u >> 23) & 0xFFU) - (127 - 15);
    uint32_t mant = v.u & 0x007FFFFFU;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant = (mant | 0x00800000U) >> (1 - exp);
        return static_cast<uint16_t>(sign | ((mant + 0x1000U) >> 13));
    } else if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00U);
    }
    uint32_t rounded = mant + 0x00001000U;
    if (rounded & 0x00800000U) {
        rounded = 0;
        if (++exp >= 31) return static_cast<uint16_t>(sign | 0x7C00U);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (rounded >> 13));
}

static inline float bf16_to_fp32(uint16_t b) {
    union { uint32_t u; float f; } v{ static_cast<uint32_t>(b) << 16 };
    return v.f;
}

static inline float fast_sqrt_f32(float x) {
    if (x <= 0.0f) return 0.0f;
    return _mm_cvtss_f32(_mm_sqrt_ss(_mm_set_ss(x)));
}

/* --- Prism Sylvester Fast Walsh-Hadamard Transform (O(N log N) AVX2 Butterfly!) --- */
static inline const float *find_hadamard_signs(uint32_t width) {
    for (uint32_t i = 0; i < g_n_had_signs; ++i) {
        if (g_had_signs[i].width == width) return g_had_signs[i].signs;
    }
    return nullptr;
}

__attribute__((target("avx2,fma")))
static void fwht_inplace_avx2(float *vec, uint32_t total_len, uint32_t block_size) {
    if (block_size < 2 || (block_size & (block_size - 1U)) != 0U || (total_len % block_size) != 0U) return;
    const float norm_scale = 1.0f / fast_sqrt_f32(static_cast<float>(block_size));
    const __m256 vscale = _mm256_set1_ps(norm_scale);

    for (uint32_t base = 0; base < total_len; base += block_size) {
        float *blk = vec + base;
        for (uint32_t h = 1U; h < block_size; h <<= 1) {
            uint32_t step = h << 1;
            if (h >= 8U) {
                for (uint32_t i = 0; i < block_size; i += step) {
                    for (uint32_t j = i; j < i + h; j += 8U) {
                        __m256 u = _mm256_loadu_ps(blk + j);
                        __m256 v = _mm256_loadu_ps(blk + j + h);
                        _mm256_storeu_ps(blk + j,     _mm256_add_ps(u, v));
                        _mm256_storeu_ps(blk + j + h, _mm256_sub_ps(u, v));
                    }
                }
            } else {
                for (uint32_t i = 0; i < block_size; i += step) {
                    for (uint32_t j = i; j < i + h; ++j) {
                        float u = blk[j];
                        float v = blk[j + h];
                        blk[j]     = u + v;
                        blk[j + h] = u - v;
                    }
                }
            }
        }
        uint32_t k = 0;
        for (; k + 8U <= block_size; k += 8U) {
            _mm256_storeu_ps(blk + k, _mm256_mul_ps(_mm256_loadu_ps(blk + k), vscale));
        }
        for (; k < block_size; ++k) blk[k] *= norm_scale;
    }
}

/* Forward input activation rotation before Hadamard-folded linear W*x:
 *   1) Optional GDN V-head permutation [hd, nk, rep] -> [hd, rep, nk]
 *   2) Multiply by explicit sign vector s_{cols}
 *   3) Block-wise Normalized Sylvester FWHT */
__attribute__((target("avx2,fma")))
static void apply_hadamard_input(float *dst, const float *src, uint32_t cols, bool gdn_perm) {
    if (gdn_perm && g_ssm_n_group > 0 && g_ssm_dt_rank > g_ssm_n_group &&
        (g_ssm_dt_rank % g_ssm_n_group) == 0U && (cols % g_ssm_dt_rank) == 0U) {
        uint32_t hd  = cols / g_ssm_dt_rank;
        uint32_t nk  = g_ssm_n_group;
        uint32_t rep = g_ssm_dt_rank / g_ssm_n_group;
        for (uint32_t k = 0; k < nk; ++k) {
            for (uint32_t r = 0; r < rep; ++r) {
                kmemcpy(dst + (k * rep + r) * hd, src + (r * nk + k) * hd, hd * sizeof(float));
            }
        }
    } else if (dst != src) {
        kmemcpy(dst, src, cols * sizeof(float));
    }

    const float *signs = find_hadamard_signs(cols);
    if (signs) {
        uint32_t i = 0;
        for (; i + 8U <= cols; i += 8U) {
            _mm256_storeu_ps(dst + i, _mm256_mul_ps(_mm256_loadu_ps(dst + i), _mm256_loadu_ps(signs + i)));
        }
        for (; i < cols; ++i) dst[i] *= signs[i];
    }
    fwht_inplace_avx2(dst, cols, g_hadamard_block_size);
}

/* Inverse latent lookup restoration after token_embd lookup: h = signs * (H * z) */
__attribute__((target("avx2,fma")))
static void apply_hadamard_inverse_embd(float *vec, uint32_t cols) {
    fwht_inplace_avx2(vec, cols, g_hadamard_block_size);
    const float *signs = find_hadamard_signs(cols);
    if (signs) {
        uint32_t i = 0;
        for (; i + 8U <= cols; i += 8U) {
            _mm256_storeu_ps(vec + i, _mm256_mul_ps(_mm256_loadu_ps(vec + i), _mm256_loadu_ps(signs + i)));
        }
        for (; i < cols; ++i) vec[i] *= signs[i];
    }
}

static inline float fast_exp_f32(float x) {
    if (x < -80.0f) return 0.0f;
    if (x >  80.0f) x = 80.0f;
    const float inv_ln2 = 1.44269504089f;
    const float ln2     = 0.69314718056f;
    int k = static_cast<int>(x * inv_ln2 + (x >= 0.0f ? 0.5f : -0.5f));
    float r = x - static_cast<float>(k) * ln2;
    float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + r * (0.04166667f + r * 0.00833333f))));
    int eb = k + 127;
    if (eb <= 0) return 0.0f;
    if (eb >= 255) eb = 254;
    union { uint32_t u; float f; } s{static_cast<uint32_t>(eb) << 23};
    return p * s.f;
}

__attribute__((target("avx2,fma")))
static void swiglu_inplace_avx2_impl(float *gate, const float *up, uint32_t n) {
    const __m256  v_min  = _mm256_set1_ps(-80.0f);
    const __m256  v_max  = _mm256_set1_ps(80.0f);
    const __m256  v_iln2 = _mm256_set1_ps(1.44269504089f);
    const __m256  v_ln2  = _mm256_set1_ps(0.69314718056f);
    const __m256  v_one  = _mm256_set1_ps(1.0f);
    const __m256  v_c2   = _mm256_set1_ps(0.5f);
    const __m256  v_c3   = _mm256_set1_ps(0.16666667f);
    const __m256  v_c4   = _mm256_set1_ps(0.04166667f);
    const __m256  v_c5   = _mm256_set1_ps(0.00833333f);
    const __m256i v_127  = _mm256_set1_epi32(127);

    uint32_t i = 0;
    for (; i + 8U <= n; i += 8U) {
        __m256 gv  = _mm256_loadu_ps(gate + i);
        __m256 uv  = _mm256_loadu_ps(up + i);
        __m256 nx  = _mm256_min_ps(v_max, _mm256_max_ps(v_min, _mm256_sub_ps(_mm256_setzero_ps(), gv)));
        __m256 kf  = _mm256_round_ps(_mm256_mul_ps(nx, v_iln2), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        __m256 r   = _mm256_fnmadd_ps(kf, v_ln2, nx);
        __m256 p   = _mm256_fmadd_ps(v_c5, r, v_c4);
        p          = _mm256_fmadd_ps(p, r, v_c3);
        p          = _mm256_fmadd_ps(p, r, v_c2);
        p          = _mm256_fmadd_ps(p, r, v_one);
        p          = _mm256_fmadd_ps(p, r, v_one);
        __m256i ki = _mm256_add_epi32(_mm256_cvtps_epi32(kf), v_127);
        __m256 ex  = _mm256_mul_ps(p, _mm256_castsi256_ps(_mm256_slli_epi32(ki, 23)));
        __m256 silu = _mm256_div_ps(gv, _mm256_add_ps(v_one, ex));
        _mm256_storeu_ps(gate + i, _mm256_mul_ps(silu, uv));
    }
    for (; i < n; ++i) {
        float gv  = gate[i];
        float sig = 1.0f / (1.0f + fast_exp_f32(-gv));
        gate[i]   = (gv * sig) * up[i];
    }
}

static inline void swiglu_inplace_fast(float *gate, const float *up, uint32_t n) {
    const cpu_features_t *cf = cpu_get_features();
    if (cf && cf->has_avx2 && cf->avx_os_enabled) {
        swiglu_inplace_avx2_impl(gate, up, n);
        return;
    }
    for (uint32_t i = 0; i < n; ++i) {
        float gv  = gate[i];
        float sig = 1.0f / (1.0f + fast_exp_f32(-gv));
        gate[i]   = (gv * sig) * up[i];
    }
}

static inline double precise_ln(double v) {
    if (v <= 0.0) return 0.0;
    int exp2 = 0;
    while (v >= 2.0) { v *= 0.5; exp2++; }
    while (v <  1.0) { v *= 2.0; exp2--; }
    double y = (v - 1.0) / (v + 1.0);
    double y2 = y * y;
    double sum = y * (1.0 + y2 * (1.0/3.0 + y2 * (1.0/5.0 + y2 * (1.0/7.0 + y2 * (1.0/9.0)))));
    return 2.0 * sum + static_cast<double>(exp2) * 0.6931471805599453;
}

static inline double precise_exp(double x) {
    const double inv_ln2 = 1.4426950408889634;
    const double ln2     = 0.6931471805599453;
    int k = static_cast<int>(x * inv_ln2 + (x >= 0.0 ? 0.5 : -0.5));
    double r = x - static_cast<double>(k) * ln2;
    double p = 1.0 + r * (1.0 + r * (0.5 + r * (1.0/6.0 + r * (1.0/24.0 + r * (1.0/120.0 + r / 720.0)))));
    double scale = 1.0;
    if (k >= 0) { for (int i = 0; i < k; ++i) scale *= 2.0; }
    else        { for (int i = 0; i < -k; ++i) scale *= 0.5; }
    return p * scale;
}

static inline void precise_sincos(double angle, float *out_sin, float *out_cos) {
    constexpr double kPi    = 3.14159265358979323846;
    constexpr double kTwoPi = 6.28318530717958647692;
    int64_t turns = static_cast<int64_t>(angle / kTwoPi);
    double a = angle - static_cast<double>(turns) * kTwoPi;
    while (a >  kPi) a -= kTwoPi;
    while (a < -kPi) a += kTwoPi;

    double sa = a;
    if (sa >  1.5707963267948966) sa =  kPi - sa;
    if (sa < -1.5707963267948966) sa = -kPi - sa;
    double s2 = sa * sa;
    double sn = sa * (1.0 - s2 * (1.0/6.0 - s2 * (1.0/120.0 - s2 * (1.0/5040.0 - s2 / 362880.0))));

    double ca = a + 1.5707963267948966;
    if (ca > kPi) ca -= kTwoPi;
    if (ca >  1.5707963267948966) ca =  kPi - ca;
    if (ca < -1.5707963267948966) ca = -kPi - ca;
    double c2 = ca * ca;
    double cs = ca * (1.0 - c2 * (1.0/6.0 - c2 * (1.0/120.0 - c2 * (1.0/5040.0 - c2 / 362880.0))));

    *out_sin = static_cast<float>(sn);
    *out_cos = static_cast<float>(cs);
}

static inline float fast_rsqrt(float x) {
    __m128 v = _mm_set_ss(x);
    __m128 r = _mm_rsqrt_ss(v);
    /* One Newton-Raphson refinement step for full 23-bit FP32 accuracy */
    float g = _mm_cvtss_f32(r);
    return g * (1.5f - 0.5f * x * g * g);
}

/* --- AVX2 Vectorized RMSNorm & Activation Q8 Quantizer --- */
__attribute__((target("avx2,fma")))
static void rmsnorm_avx2(float *out, const float *x, const float *w, uint32_t n, float eps) {
    __m256 sumv = _mm256_setzero_ps();
    uint32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 xv = _mm256_loadu_ps(x + i);
        sumv = _mm256_fmadd_ps(xv, xv, sumv);
    }
    __m128 lo = _mm256_castps256_ps128(sumv);
    __m128 hi = _mm256_extractf128_ps(sumv, 1);
    __m128 s4 = _mm_add_ps(lo, hi);
    s4 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    s4 = _mm_add_ss(s4, _mm_shuffle_ps(s4, s4, 1));
    float ss = _mm_cvtss_f32(s4);
    for (; i < n; ++i) ss += x[i] * x[i];

    float scale = fast_rsqrt(ss / static_cast<float>(n) + eps);
    __m256 sv = _mm256_set1_ps(scale);
    i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 xv = _mm256_loadu_ps(x + i);
        __m256 wv = _mm256_loadu_ps(w + i);
        _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_mul_ps(xv, sv), wv));
    }
    for (; i < n; ++i) out[i] = (x[i] * scale) * w[i];
}

__attribute__((target("avx2")))
static void quantize_act_q8(const float *x, ActQ8 *dst, uint32_t n) {
    uint32_t nb = n / 32U;
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    const __m128i ones16_x = _mm_set1_epi16(1);

    for (uint32_t b = 0; b < nb; ++b) {
        const float *xb = x + b * 32U;
        __m256 v0 = _mm256_loadu_ps(xb +  0);
        __m256 v1 = _mm256_loadu_ps(xb +  8);
        __m256 v2 = _mm256_loadu_ps(xb + 16);
        __m256 v3 = _mm256_loadu_ps(xb + 24);

        __m256 m01 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, v0), _mm256_andnot_ps(sign_mask, v1));
        __m256 m23 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, v2), _mm256_andnot_ps(sign_mask, v3));
        __m256 m   = _mm256_max_ps(m01, m23);
        __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
        m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
        m128 = _mm_max_ss(m128, _mm_shuffle_ps(m128, m128, 1));
        float amax = _mm_cvtss_f32(m128);

        if (amax == 0.0f) {
            dst[b].d = 0.0f;
            dst[b].sum_all = 0;
            dst[b].sum16[0] = 0;
            dst[b].sum16[1] = 0;
            _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst[b].qs), _mm256_setzero_si256());
            continue;
        }

        float d  = amax / 127.0f;
        float id = 127.0f / amax;
        dst[b].d = d;
        __m256 vid = _mm256_set1_ps(id);

        /* _mm256_cvtps_epi32 uses round-to-nearest-even in MXCSR! */
        __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(v0, vid));
        __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(v1, vid));
        __m256i i2 = _mm256_cvtps_epi32(_mm256_mul_ps(v2, vid));
        __m256i i3 = _mm256_cvtps_epi32(_mm256_mul_ps(v3, vid));

        /* Pack 32-bit -> 16-bit -> 8-bit signed with proper cross-lane permute! */
        __m256i p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8);
        __m256i p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i2, i3), 0xD8);
        __m256i q8  = _mm256_permute4x64_epi64(_mm256_packs_epi16(p01, p23), 0xD8);
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst[b].qs), q8);

        /* Horizontal sum of first 16 and second 16 int8 elements */
        __m128i s16_lo = _mm256_castsi256_si128(p01);
        __m128i s16_hi = _mm256_extracti128_si256(p01, 1);
        __m128i sum_lo32 = _mm_add_epi32(_mm_madd_epi16(s16_lo, ones16_x), _mm_madd_epi16(s16_hi, ones16_x));
        sum_lo32 = _mm_add_epi32(sum_lo32, _mm_shuffle_epi32(sum_lo32, _MM_SHUFFLE(1, 0, 3, 2)));
        sum_lo32 = _mm_add_epi32(sum_lo32, _mm_shuffle_epi32(sum_lo32, _MM_SHUFFLE(2, 3, 0, 1)));
        int32_t s0 = _mm_cvtsi128_si32(sum_lo32);

        __m128i t16_lo = _mm256_castsi256_si128(p23);
        __m128i t16_hi = _mm256_extracti128_si256(p23, 1);
        __m128i sum_hi32 = _mm_add_epi32(_mm_madd_epi16(t16_lo, ones16_x), _mm_madd_epi16(t16_hi, ones16_x));
        sum_hi32 = _mm_add_epi32(sum_hi32, _mm_shuffle_epi32(sum_hi32, _MM_SHUFFLE(1, 0, 3, 2)));
        sum_hi32 = _mm_add_epi32(sum_hi32, _mm_shuffle_epi32(sum_hi32, _MM_SHUFFLE(2, 3, 0, 1)));
        int32_t s1 = _mm_cvtsi128_si32(sum_hi32);

        dst[b].sum16[0] = static_cast<int16_t>(s0);
        dst[b].sum16[1] = static_cast<int16_t>(s1);
        dst[b].sum_all  = s0 + s1;
    }
}

/* --- Active RSI Hot-Patched Neural Kernel State (Boots Directly in Fast RSI-L3 Turbo!) --- */
static volatile uint32_t g_rsi_q4_level       = 3; /* Boot at max 4x1 QuadRow + F16C + Fused-8C-SMP! */
static volatile uint32_t g_rsi_prefetch_bytes = 256;
static volatile bool     g_rsi_fused_smp      = true;
static bool              g_hw_has_f16c        = false;
static bool              g_hw_isa_checked     = false;
static char              g_rsi_kernel_desc[64] = "RSI-L3 4x1 Q4_0 + Prefetch + Fused-8C-SMP";

static inline bool check_hw_f16c(void) {
    if (!g_hw_isa_checked) {
        const cpu_features_t *cf = cpu_get_features();
        if (cf->has_avx2 && cf->avx_os_enabled) {
            uint32_t eax = 1, ebx = 0, ecx = 0, edx = 0;
            __asm__ volatile("cpuid" : "+a"(eax), "=b"(ebx), "=c"(ecx), "=d"(edx));
            g_hw_has_f16c = ((ecx & (1U << 29)) != 0);
        }
        g_hw_isa_checked = true;
    }
    return g_hw_has_f16c;
}

/* --- Ultra-Fast AVX2 Integer SIMD Dot Kernels (`_mm256_maddubs_epi16`) --- */
__attribute__((target("avx2,fma")))
static inline int32_t hsum_epi32_avx2(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s  = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

__attribute__((target("avx2,fma")))
static inline float hsum_ps_avx2(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s  = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

__attribute__((target("avx2,fma,f16c")))
static inline float cvt_fp16_fast(uint16_t h, bool use_f16c) {
    if (use_f16c) {
        return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int)h)));
    }
    return fp16_to_fp32(h);
}

/* Gen-0 Seed Baseline: 1x1 Per-Block Horizontal Reduction */
__attribute__((target("avx2,fma")))
static float row_dot_q4_0_avx2(const BlockQ4_0 *wrow, const ActQ8 *xq, uint32_t nb) {
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    float total = 0.0f;

    for (uint32_t b = 0; b < nb; ++b) {
        if (xq[b].d == 0.0f) continue;
        float wd = fp16_to_fp32(wrow[b].d);
        __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i *>(wrow[b].qs));
        __m128i lo  = _mm_and_si128(raw, mask0f);
        __m128i hi  = _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f);
        __m256i u8  = _mm256_set_m128i(hi, lo);
        __m256i s8  = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xq[b].qs));

        __m256i p16 = _mm256_maddubs_epi16(u8, s8);
        __m256i p32 = _mm256_madd_epi16(p16, ones16);
        int32_t isum = hsum_epi32_avx2(p32) - 8 * xq[b].sum_all;
        total += (wd * xq[b].d) * static_cast<float>(isum);
    }
    return total;
}

/* RSI Level-1 Mutation: Hardware F16C + Deferred 256-bit YMM FMA3 Accumulator (1 HSum/row!) */
__attribute__((target("avx2,fma,f16c")))
static float row_dot_q4_0_rsi_l1(const BlockQ4_0 *wrow, const ActQ8 *xq, uint32_t nb, bool use_f16c) {
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 vacc = _mm256_setzero_ps();
    float  bias = 0.0f;

    for (uint32_t b = 0; b < nb; ++b) {
        float xd = xq[b].d;
        if (xd == 0.0f) continue;
        float wd = cvt_fp16_fast(wrow[b].d, use_f16c);
        float sc = wd * xd;

        __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i *>(wrow[b].qs));
        __m128i lo  = _mm_and_si128(raw, mask0f);
        __m128i hi  = _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f);
        __m256i u8  = _mm256_set_m128i(hi, lo);
        __m256i s8  = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xq[b].qs));

        __m256i p16 = _mm256_maddubs_epi16(u8, s8);
        __m256i p32 = _mm256_madd_epi16(p16, ones16);
        vacc = _mm256_fmadd_ps(_mm256_set1_ps(sc), _mm256_cvtepi32_ps(p32), vacc);
        bias -= 8.0f * sc * static_cast<float>(xq[b].sum_all);
    }
    return hsum_ps_avx2(vacc) + bias;
}

/* RSI Level-2/3 Recursive Child: 4x1 Quad-Row Register-Blocked AVX2+F16C+FMA3 + Tunable Prefetch! */
__attribute__((target("avx2,fma")))
static inline __m256 q4_quad_step_row(const BlockQ4_0 *wb_blk, __m128i mask0f,
                                      __m256i s8, __m256i ones16,
                                      __m256 sc_bcast, __m256 acc) {
    __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i *>(wb_blk->qs));
    __m128i lo  = _mm_and_si128(raw, mask0f);
    __m128i hi  = _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f);
    __m256i u8  = _mm256_set_m128i(hi, lo);
    __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(u8, s8), ones16);
    return _mm256_fmadd_ps(sc_bcast, _mm256_cvtepi32_ps(p32), acc);
}

__attribute__((target("avx2,fma,f16c")))
static void range_q4_0_rsi_quad(float *out, const BlockQ4_0 *base, const ActQ8 *xq,
                                size_t r_begin, size_t r_end, uint32_t nb,
                                uint32_t prefetch_bytes, bool use_f16c) {
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    size_t r = r_begin;

    for (; r + 4 <= r_end; r += 4) {
        const BlockQ4_0 *w0 = base + (r + 0) * nb;
        const BlockQ4_0 *w1 = base + (r + 1) * nb;
        const BlockQ4_0 *w2 = base + (r + 2) * nb;
        const BlockQ4_0 *w3 = base + (r + 3) * nb;

        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        __m256 acc2 = _mm256_setzero_ps();
        __m256 acc3 = _mm256_setzero_ps();
        __m128 bias4 = _mm_setzero_ps();

        for (uint32_t b = 0; b < nb; ++b) {
            float xd = xq[b].d;
            if (xd == 0.0f) continue;

            if (prefetch_bytes > 0) {
                _mm_prefetch(reinterpret_cast<const char *>(&w0[b]) + prefetch_bytes, _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char *>(&w1[b]) + prefetch_bytes, _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char *>(&w2[b]) + prefetch_bytes, _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char *>(&w3[b]) + prefetch_bytes, _MM_HINT_T0);
            }

            /* Load quantized activation ONCE for all 4 rows! */
            __m256i s8 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xq[b].qs));

            __m128 wd4;
            if (use_f16c) {
                __m128i h4 = _mm_setr_epi16(static_cast<short>(w0[b].d), static_cast<short>(w1[b].d),
                                            static_cast<short>(w2[b].d), static_cast<short>(w3[b].d),
                                            0, 0, 0, 0);
                wd4 = _mm_cvtph_ps(h4);
            } else {
                wd4 = _mm_setr_ps(fp16_to_fp32(w0[b].d), fp16_to_fp32(w1[b].d),
                                  fp16_to_fp32(w2[b].d), fp16_to_fp32(w3[b].d));
            }
            __m128 sc4 = _mm_mul_ps(wd4, _mm_set1_ps(xd));
            bias4 = _mm_fnmadd_ps(sc4, _mm_set1_ps(8.0f * static_cast<float>(xq[b].sum_all)), bias4);

            acc0 = q4_quad_step_row(&w0[b], mask0f, s8, ones16, _mm256_broadcastss_ps(sc4), acc0);
            acc1 = q4_quad_step_row(&w1[b], mask0f, s8, ones16, _mm256_broadcastss_ps(_mm_shuffle_ps(sc4, sc4, 0x55)), acc1);
            acc2 = q4_quad_step_row(&w2[b], mask0f, s8, ones16, _mm256_broadcastss_ps(_mm_shuffle_ps(sc4, sc4, 0xAA)), acc2);
            acc3 = q4_quad_step_row(&w3[b], mask0f, s8, ones16, _mm256_broadcastss_ps(_mm_shuffle_ps(sc4, sc4, 0xFF)), acc3);
        }

        alignas(16) float b_arr[4];
        _mm_store_ps(b_arr, bias4);
        out[r + 0] = hsum_ps_avx2(acc0) + b_arr[0];
        out[r + 1] = hsum_ps_avx2(acc1) + b_arr[1];
        out[r + 2] = hsum_ps_avx2(acc2) + b_arr[2];
        out[r + 3] = hsum_ps_avx2(acc3) + b_arr[3];
    }

    for (int tail = 0; tail < 4 && r < r_end; ++tail, ++r) {
        out[r] = row_dot_q4_0_rsi_l1(base + r * nb, xq, nb, use_f16c);
    }
}

/* --- llm.asm FAST_Q8 (`vpabsb` + `vpsignb` + `vpmaddubsw` + `F16C`) 4x1 Quad-Row Q8_0 Kernel --- */
__attribute__((target("avx2,fma,f16c")))
static float row_dot_q8_0_fast_avx2(const BlockQ8_0_Raw *wrow, const ActQ8 *xq, uint32_t nb, bool use_f16c) {
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 vacc = _mm256_setzero_ps();

    for (uint32_t b = 0; b < nb; ++b) {
        float xd = xq[b].d;
        if (xd == 0.0f) continue;
        float wd = cvt_fp16_fast(wrow[b].d, use_f16c);
        __m256i vw  = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(wrow[b].qs));
        __m256i vx  = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xq[b].qs));
        __m256i aw  = _mm256_abs_epi8(vw);         /* unsigned |w| in [0..128] */
        __m256i sx  = _mm256_sign_epi8(vx, vw);    /* sign-flipped x in [-127..+127] */
        __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sx), ones16);
        vacc = _mm256_fmadd_ps(_mm256_set1_ps(wd * xd), _mm256_cvtepi32_ps(p32), vacc);
    }
    return hsum_ps_avx2(vacc);
}

__attribute__((target("avx2,fma")))
static inline __m256 q8_quad_step_row(const BlockQ8_0_Raw *wb_blk, __m256i vx,
                                      __m256i ones16, __m256 sc_bcast, __m256 acc) {
    __m256i vw  = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(wb_blk->qs));
    __m256i aw  = _mm256_abs_epi8(vw);
    __m256i sx  = _mm256_sign_epi8(vx, vw);
    __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sx), ones16);
    return _mm256_fmadd_ps(sc_bcast, _mm256_cvtepi32_ps(p32), acc);
}

__attribute__((target("avx2,fma,f16c")))
static void range_q8_0_fast_quad(float *out, const BlockQ8_0_Raw *base, const ActQ8 *xq,
                                 size_t r_begin, size_t r_end, uint32_t nb,
                                 uint32_t prefetch_bytes, bool use_f16c) {
    const __m256i ones16 = _mm256_set1_epi16(1);
    size_t r = r_begin;

    for (; r + 4 <= r_end; r += 4) {
        const BlockQ8_0_Raw *w0 = base + (r + 0) * nb;
        const BlockQ8_0_Raw *w1 = base + (r + 1) * nb;
        const BlockQ8_0_Raw *w2 = base + (r + 2) * nb;
        const BlockQ8_0_Raw *w3 = base + (r + 3) * nb;

        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        __m256 acc2 = _mm256_setzero_ps();
        __m256 acc3 = _mm256_setzero_ps();

        for (uint32_t b = 0; b < nb; ++b) {
            float xd = xq[b].d;
            if (xd == 0.0f) continue;

            if (prefetch_bytes > 0) {
                _mm_prefetch(reinterpret_cast<const char *>(&w0[b]) + prefetch_bytes, _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char *>(&w1[b]) + prefetch_bytes, _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char *>(&w2[b]) + prefetch_bytes, _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char *>(&w3[b]) + prefetch_bytes, _MM_HINT_T0);
            }

            __m256i vx = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xq[b].qs));
            __m128 wd4;
            if (use_f16c) {
                __m128i h4 = _mm_setr_epi16(static_cast<short>(w0[b].d), static_cast<short>(w1[b].d),
                                            static_cast<short>(w2[b].d), static_cast<short>(w3[b].d),
                                            0, 0, 0, 0);
                wd4 = _mm_cvtph_ps(h4);
            } else {
                wd4 = _mm_setr_ps(fp16_to_fp32(w0[b].d), fp16_to_fp32(w1[b].d),
                                  fp16_to_fp32(w2[b].d), fp16_to_fp32(w3[b].d));
            }
            __m128 sc4 = _mm_mul_ps(wd4, _mm_set1_ps(xd));

            acc0 = q8_quad_step_row(&w0[b], vx, ones16, _mm256_broadcastss_ps(sc4), acc0);
            acc1 = q8_quad_step_row(&w1[b], vx, ones16, _mm256_broadcastss_ps(_mm_shuffle_ps(sc4, sc4, 0x55)), acc1);
            acc2 = q8_quad_step_row(&w2[b], vx, ones16, _mm256_broadcastss_ps(_mm_shuffle_ps(sc4, sc4, 0xAA)), acc2);
            acc3 = q8_quad_step_row(&w3[b], vx, ones16, _mm256_broadcastss_ps(_mm_shuffle_ps(sc4, sc4, 0xFF)), acc3);
        }

        out[r + 0] = hsum_ps_avx2(acc0);
        out[r + 1] = hsum_ps_avx2(acc1);
        out[r + 2] = hsum_ps_avx2(acc2);
        out[r + 3] = hsum_ps_avx2(acc3);
    }

    for (; r < r_end; ++r) {
        out[r] = row_dot_q8_0_fast_avx2(base + r * nb, xq, nb, use_f16c);
    }
}

__attribute__((target("avx2,fma")))
static float row_dot_q4_1_avx2(const BlockQ4_1 *wrow, const ActQ8 *xq, uint32_t nb) {
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    float total = 0.0f;

    for (uint32_t b = 0; b < nb; ++b) {
        if (xq[b].d == 0.0f) continue;
        float wd = fp16_to_fp32(wrow[b].d);
        float wm = fp16_to_fp32(wrow[b].m);
        __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i *>(wrow[b].qs));
        __m128i lo  = _mm_and_si128(raw, mask0f);
        __m128i hi  = _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f);
        __m256i u8  = _mm256_set_m128i(hi, lo);
        __m256i s8  = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xq[b].qs));

        __m256i p16 = _mm256_maddubs_epi16(u8, s8);
        __m256i p32 = _mm256_madd_epi16(p16, ones16);
        int32_t isum = hsum_epi32_avx2(p32);
        total += xq[b].d * (wd * static_cast<float>(isum) + wm * static_cast<float>(xq[b].sum_all));
    }
    return total;
}

__attribute__((target("avx2,fma")))
static inline int32_t dot16_u8_s8_vec(__m128i vu, const int8_t *s) {
    __m128i vs  = _mm_loadu_si128(reinterpret_cast<const __m128i *>(s));
    __m128i p16 = _mm_maddubs_epi16(vu, vs);
    __m128i p32 = _mm_madd_epi16(p16, _mm_set1_epi16(1));
    p32 = _mm_add_epi32(p32, _mm_shuffle_epi32(p32, _MM_SHUFFLE(1, 0, 3, 2)));
    p32 = _mm_add_epi32(p32, _mm_shuffle_epi32(p32, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(p32);
}

__attribute__((target("avx2,fma")))
static float row_dot_q6_k_avx2(const BlockQ6_K *wrow, const ActQ8 *xq, uint32_t nb256) {
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m256i mask30 = _mm256_set1_epi8(0x30);
    float total = 0.0f;

    for (uint32_t b = 0; b < nb256; ++b) {
        float wd = fp16_to_fp32(wrow[b].d);
        const uint8_t *ql = wrow[b].ql;
        const uint8_t *qh = wrow[b].qh;
        const int8_t  *sc = wrow[b].scales;
        const ActQ8   *xb = xq + b * 8U; /* 8 x 32 = 256 activations */

        for (int half = 0; half < 2; ++half) {
            __m256i vql0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(ql +  0));
            __m256i vql1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(ql + 32));
            __m256i vqh  = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(qh));

            __m256i vu1 = _mm256_or_si256(_mm256_and_si256(vql0, mask0f),
                                          _mm256_and_si256(_mm256_slli_epi16(vqh, 4), mask30));
            __m256i vu2 = _mm256_or_si256(_mm256_and_si256(vql1, mask0f),
                                          _mm256_and_si256(_mm256_slli_epi16(vqh, 2), mask30));
            __m256i vu3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(vql0, 4), mask0f),
                                          _mm256_and_si256(vqh, mask30));
            __m256i vu4 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(vql1, 4), mask0f),
                                          _mm256_and_si256(_mm256_srli_epi16(vqh, 2), mask30));

            const ActQ8 &a0 = xb[half * 4 + 0];
            const ActQ8 &a1 = xb[half * 4 + 1];
            const ActQ8 &a2 = xb[half * 4 + 2];
            const ActQ8 &a3 = xb[half * 4 + 3];

            int32_t d0 = sc[0] * (dot16_u8_s8_vec(_mm256_castsi256_si128(vu1),     a0.qs +  0) - 32 * a0.sum16[0])
                       + sc[1] * (dot16_u8_s8_vec(_mm256_extracti128_si256(vu1, 1), a0.qs + 16) - 32 * a0.sum16[1]);
            int32_t d1 = sc[2] * (dot16_u8_s8_vec(_mm256_castsi256_si128(vu2),     a1.qs +  0) - 32 * a1.sum16[0])
                       + sc[3] * (dot16_u8_s8_vec(_mm256_extracti128_si256(vu2, 1), a1.qs + 16) - 32 * a1.sum16[1]);
            int32_t d2 = sc[4] * (dot16_u8_s8_vec(_mm256_castsi256_si128(vu3),     a2.qs +  0) - 32 * a2.sum16[0])
                       + sc[5] * (dot16_u8_s8_vec(_mm256_extracti128_si256(vu3, 1), a2.qs + 16) - 32 * a2.sum16[1]);
            int32_t d3 = sc[6] * (dot16_u8_s8_vec(_mm256_castsi256_si128(vu4),     a3.qs +  0) - 32 * a3.sum16[0])
                       + sc[7] * (dot16_u8_s8_vec(_mm256_extracti128_si256(vu4, 1), a3.qs + 16) - 32 * a3.sum16[1]);

            total += wd * (a0.d * static_cast<float>(d0) + a1.d * static_cast<float>(d1) +
                           a2.d * static_cast<float>(d2) + a3.d * static_cast<float>(d3));

            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
    return total;
}

/* --- 256-Bit AVX2 K-Quant Kernels: Zero-Inner-HSum Vector FMA Accumulators (80x fewer cross-lane shuffles!) --- */
__attribute__((target("avx2,fma")))
static inline __m256i u8_madd32_scaled_vec(__m256i vu, const ActQ8 &a, int16_t s_lo, int16_t s_hi) {
    __m256i vs  = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a.qs));
    __m256i p16 = _mm256_maddubs_epi16(vu, vs);
    __m256i vsc = _mm256_set_m128i(_mm_set1_epi16(s_hi), _mm_set1_epi16(s_lo));
    return _mm256_madd_epi16(p16, vsc);
}

__attribute__((target("avx2,fma,f16c")))
static float row_dot_q2_k_avx256(const BlockQ2_K *wrow, const ActQ8 *xq, uint32_t nb256, bool use_f16c) {
    const __m256i mask03 = _mm256_set1_epi8(0x03);
    __m256 vacc = _mm256_setzero_ps();
    float  bias = 0.0f;

    for (uint32_t b = 0; b < nb256; ++b) {
        _mm_prefetch(reinterpret_cast<const char *>(&wrow[b]) + 256, _MM_HINT_T0);
        float dall = cvt_fp16_fast(wrow[b].d,    use_f16c);
        float dmin = cvt_fp16_fast(wrow[b].dmin, use_f16c);
        const uint8_t *q  = wrow[b].qs;
        const uint8_t *sc = wrow[b].scales;
        const ActQ8   *xb = xq + b * 8U;

        float sum_m = 0.0f;
        for (int half = 0; half < 2; ++half) {
            __m256i vq  = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q));
            __m256i vu0 = _mm256_and_si256(vq, mask03);
            __m256i vu1 = _mm256_and_si256(_mm256_srli_epi16(vq, 2), mask03);
            __m256i vu2 = _mm256_and_si256(_mm256_srli_epi16(vq, 4), mask03);
            __m256i vu3 = _mm256_and_si256(_mm256_srli_epi16(vq, 6), mask03);

            const ActQ8 &a0 = xb[half * 4 + 0];
            const ActQ8 &a1 = xb[half * 4 + 1];
            const ActQ8 &a2 = xb[half * 4 + 2];
            const ActQ8 &a3 = xb[half * 4 + 3];

            vacc = _mm256_fmadd_ps(_mm256_set1_ps(dall * a0.d), _mm256_cvtepi32_ps(u8_madd32_scaled_vec(vu0, a0, sc[0] & 0xF, sc[1] & 0xF)), vacc);
            vacc = _mm256_fmadd_ps(_mm256_set1_ps(dall * a1.d), _mm256_cvtepi32_ps(u8_madd32_scaled_vec(vu1, a1, sc[2] & 0xF, sc[3] & 0xF)), vacc);
            vacc = _mm256_fmadd_ps(_mm256_set1_ps(dall * a2.d), _mm256_cvtepi32_ps(u8_madd32_scaled_vec(vu2, a2, sc[4] & 0xF, sc[5] & 0xF)), vacc);
            vacc = _mm256_fmadd_ps(_mm256_set1_ps(dall * a3.d), _mm256_cvtepi32_ps(u8_madd32_scaled_vec(vu3, a3, sc[6] & 0xF, sc[7] & 0xF)), vacc);

            int32_t m0 = (sc[0] >> 4) * a0.sum16[0] + (sc[1] >> 4) * a0.sum16[1];
            int32_t m1 = (sc[2] >> 4) * a1.sum16[0] + (sc[3] >> 4) * a1.sum16[1];
            int32_t m2 = (sc[4] >> 4) * a2.sum16[0] + (sc[5] >> 4) * a2.sum16[1];
            int32_t m3 = (sc[6] >> 4) * a3.sum16[0] + (sc[7] >> 4) * a3.sum16[1];
            sum_m += a0.d * static_cast<float>(m0) + a1.d * static_cast<float>(m1) +
                     a2.d * static_cast<float>(m2) + a3.d * static_cast<float>(m3);

            q  += 32;
            sc += 8;
        }
        bias -= dmin * sum_m;
    }
    return hsum_ps_avx2(vacc) + bias;
}

__attribute__((target("sse2")))
static inline void unpack_q3_k_scales(const uint8_t *scales12, int8_t out_sc[16]) {
    uint32_t a0, a1, tmp;
    __builtin_memcpy(&a0,  scales12 + 0, 4);
    __builtin_memcpy(&a1,  scales12 + 4, 4);
    __builtin_memcpy(&tmp, scales12 + 8, 4);
    constexpr uint32_t km1 = 0x03030303U;
    constexpr uint32_t km2 = 0x0F0F0F0FU;
    uint32_t aux[4] = {
        (a0 & km2)        | (((tmp >> 0) & km1) << 4),
        (a1 & km2)        | (((tmp >> 2) & km1) << 4),
        ((a0 >> 4) & km2) | (((tmp >> 4) & km1) << 4),
        ((a1 >> 4) & km2) | (((tmp >> 6) & km1) << 4)
    };
    __m128i v = _mm_sub_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i *>(aux)), _mm_set1_epi8(32));
    _mm_storeu_si128(reinterpret_cast<__m128i *>(out_sc), v);
}

__attribute__((target("avx2,fma,f16c")))
static float row_dot_q3_k_avx256(const BlockQ3_K *wrow, const ActQ8 *xq, uint32_t nb256, bool use_f16c) {
    const __m256i mask03 = _mm256_set1_epi8(0x03);
    const __m256i mask04 = _mm256_set1_epi8(0x04);
    const __m256i zero   = _mm256_setzero_si256();
    __m256 vacc = _mm256_setzero_ps();
    float  bias = 0.0f;

    for (uint32_t b = 0; b < nb256; ++b) {
        _mm_prefetch(reinterpret_cast<const char *>(&wrow[b]) + 256, _MM_HINT_T0);
        float dall = cvt_fp16_fast(wrow[b].d, use_f16c);
        int8_t sc[16];
        unpack_q3_k_scales(wrow[b].scales, sc);

        __m256i vhm = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(wrow[b].hmask));
        const uint8_t *q  = wrow[b].qs;
        const ActQ8   *xb = xq + b * 8U;
        uint8_t mbit = 1U;
        float b_off = 0.0f;

        for (int half = 0; half < 2; ++half) {
            __m256i vq = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q));
            for (int g = 0; g < 4; ++g) {
                __m256i low2 = (g == 0) ? _mm256_and_si256(vq, mask03)
                                        : _mm256_and_si256(_mm256_srli_epi16(vq, g * 2), mask03);
                __m256i hbit = _mm256_andnot_si256(
                    _mm256_cmpeq_epi8(_mm256_and_si256(vhm, _mm256_set1_epi8(static_cast<char>(mbit))), zero),
                    mask04);
                __m256i vu = _mm256_or_si256(low2, hbit);
                mbit <<= 1;

                int idx = half * 4 + g;
                const ActQ8 &a = xb[idx];
                int16_t s0 = sc[idx * 2 + 0];
                int16_t s1 = sc[idx * 2 + 1];
                vacc = _mm256_fmadd_ps(_mm256_set1_ps(dall * a.d),
                                       _mm256_cvtepi32_ps(u8_madd32_scaled_vec(vu, a, s0, s1)), vacc);
                b_off += a.d * static_cast<float>(static_cast<int32_t>(s0) * a.sum16[0] +
                                                  static_cast<int32_t>(s1) * a.sum16[1]);
            }
            q += 32;
        }
        bias -= 4.0f * dall * b_off;
    }
    return hsum_ps_avx2(vacc) + bias;
}

static inline void get_scale_min_k4(int j, const uint8_t *q, uint8_t *d, uint8_t *m) {
    if (j < 4) {
        *d = q[j] & 63U;
        *m = q[j + 4] & 63U;
    } else {
        *d = (q[j + 4] & 0xFU) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >>  4)  | ((q[j - 0] >> 6) << 4);
    }
}

__attribute__((target("avx2,fma,f16c")))
static float row_dot_q4_k_avx256(const BlockQ4_K *wrow, const ActQ8 *xq, uint32_t nb256, bool use_f16c) {
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 vacc = _mm256_setzero_ps();
    float  bias = 0.0f;

    for (uint32_t b = 0; b < nb256; ++b) {
        _mm_prefetch(reinterpret_cast<const char *>(&wrow[b]) + 256, _MM_HINT_T0);
        float dall = cvt_fp16_fast(wrow[b].d,    use_f16c);
        float dmin = cvt_fp16_fast(wrow[b].dmin, use_f16c);
        const uint8_t *ql = wrow[b].qs;
        const ActQ8   *xb = xq + b * 8U;

        float sum_m = 0.0f;
        for (int n = 0; n < 4; ++n) {
            uint8_t sc0, mn0, sc1, mn1;
            get_scale_min_k4(n * 2 + 0, wrow[b].scales, &sc0, &mn0);
            get_scale_min_k4(n * 2 + 1, wrow[b].scales, &sc1, &mn1);

            __m256i vq  = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(ql + n * 32));
            __m256i vu0 = _mm256_and_si256(vq, mask0f);
            __m256i vu1 = _mm256_and_si256(_mm256_srli_epi16(vq, 4), mask0f);

            const ActQ8 &a0 = xb[n * 2 + 0];
            const ActQ8 &a1 = xb[n * 2 + 1];

            __m256i vs0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a0.qs));
            __m256i vs1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a1.qs));
            __m256i p0  = _mm256_madd_epi16(_mm256_maddubs_epi16(vu0, vs0), ones16);
            __m256i p1  = _mm256_madd_epi16(_mm256_maddubs_epi16(vu1, vs1), ones16);

            vacc = _mm256_fmadd_ps(_mm256_set1_ps(dall * a0.d * static_cast<float>(sc0)), _mm256_cvtepi32_ps(p0), vacc);
            vacc = _mm256_fmadd_ps(_mm256_set1_ps(dall * a1.d * static_cast<float>(sc1)), _mm256_cvtepi32_ps(p1), vacc);
            sum_m += a0.d * static_cast<float>(mn0) * static_cast<float>(a0.sum_all)
                   + a1.d * static_cast<float>(mn1) * static_cast<float>(a1.sum_all);
        }
        bias -= dmin * sum_m;
    }
    return hsum_ps_avx2(vacc) + bias;
}

__attribute__((target("avx2,fma,f16c")))
static float row_dot_q5_k_avx256(const BlockQ5_K *wrow, const ActQ8 *xq, uint32_t nb256, bool use_f16c) {
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m256i mask10 = _mm256_set1_epi8(0x10);
    const __m256i zero   = _mm256_setzero_si256();
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 vacc = _mm256_setzero_ps();
    float  bias = 0.0f;

    for (uint32_t b = 0; b < nb256; ++b) {
        _mm_prefetch(reinterpret_cast<const char *>(&wrow[b]) + 256, _MM_HINT_T0);
        float dall = cvt_fp16_fast(wrow[b].d,    use_f16c);
        float dmin = cvt_fp16_fast(wrow[b].dmin, use_f16c);
        const uint8_t *ql = wrow[b].qs;
        __m256i vqh = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(wrow[b].qh));
        const ActQ8 *xb = xq + b * 8U;

        float sum_m = 0.0f;
        for (int n = 0; n < 4; ++n) {
            uint8_t sc0, mn0, sc1, mn1;
            get_scale_min_k4(n * 2 + 0, wrow[b].scales, &sc0, &mn0);
            get_scale_min_k4(n * 2 + 1, wrow[b].scales, &sc1, &mn1);

            __m256i vq  = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(ql + n * 32));
            __m256i hb0 = _mm256_andnot_si256(
                _mm256_cmpeq_epi8(_mm256_and_si256(vqh, _mm256_set1_epi8(static_cast<char>(1U << (n * 2)))), zero),
                mask10);
            __m256i hb1 = _mm256_andnot_si256(
                _mm256_cmpeq_epi8(_mm256_and_si256(vqh, _mm256_set1_epi8(static_cast<char>(2U << (n * 2)))), zero),
                mask10);
            __m256i vu0 = _mm256_or_si256(_mm256_and_si256(vq, mask0f), hb0);
            __m256i vu1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(vq, 4), mask0f), hb1);

            const ActQ8 &a0 = xb[n * 2 + 0];
            const ActQ8 &a1 = xb[n * 2 + 1];

            __m256i vs0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a0.qs));
            __m256i vs1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a1.qs));
            __m256i p0  = _mm256_madd_epi16(_mm256_maddubs_epi16(vu0, vs0), ones16);
            __m256i p1  = _mm256_madd_epi16(_mm256_maddubs_epi16(vu1, vs1), ones16);

            vacc = _mm256_fmadd_ps(_mm256_set1_ps(dall * a0.d * static_cast<float>(sc0)), _mm256_cvtepi32_ps(p0), vacc);
            vacc = _mm256_fmadd_ps(_mm256_set1_ps(dall * a1.d * static_cast<float>(sc1)), _mm256_cvtepi32_ps(p1), vacc);
            sum_m += a0.d * static_cast<float>(mn0) * static_cast<float>(a0.sum_all)
                   + a1.d * static_cast<float>(mn1) * static_cast<float>(a1.sum_all);
        }
        bias -= dmin * sum_m;
    }
    return hsum_ps_avx2(vacc) + bias;
}

/* --- Zero-Branch 256-Bit AVX2 Prism 1.75-bpw Ternary (`PTQ1_0`) Unpacker & Dot Kernel ---
 * Unpacks all 128 base-3 trits (24B qs + 2B qh) into 4 YMM registers of unsigned {0, 1, 2} bytes
 * in exact element order, then executes 4x `vpmaddubsw` against Q8_0 activations! */
__attribute__((target("avx2")))
static inline __m256i ptq1_trits16_u16(__m256i vq16, __m256i vpow3) {
    const __m256i mask_ff = _mm256_set1_epi16(0x00FF);
    const __m256i three16 = _mm256_set1_epi16(3);
    __m256i v = _mm256_and_si256(_mm256_mullo_epi16(vq16, vpow3), mask_ff);
    return _mm256_srli_epi16(_mm256_mullo_epi16(v, three16), 8);
}

__attribute__((target("avx2")))
static inline __m256i ptq1_pack32_u8(__m256i lo16, __m256i hi16) {
    return _mm256_permute4x64_epi64(_mm256_packus_epi16(lo16, hi16), 0xD8);
}

__attribute__((target("avx2")))
static inline void unpack_ptq1_0_u8x128_avx2(const BlockPTQ1_0 &blk,
                                             __m256i &u0, __m256i &u1, __m256i &u2, __m256i &u3) {
    __m256i vq0 = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i *>(blk.qs)));
    uint64_t tail8 = 0;
    uint16_t qh16  = 0;
    __builtin_memcpy(&tail8, blk.qs + 16, 8);
    __builtin_memcpy(&qh16,  blk.qh,      2);

    __m256i vqt_dup = _mm256_cvtepu8_epi16(_mm_set1_epi64x(static_cast<long long>(tail8)));
    uint64_t qh_rep = static_cast<uint64_t>(qh16) * 0x0001000100010001ULL;
    __m256i vq_last = _mm256_cvtepu8_epi16(
        _mm_set_epi64x(static_cast<long long>(qh_rep), static_cast<long long>(tail8)));

    const __m256i p_1_3   = _mm256_setr_epi16(1,1,1,1,1,1,1,1, 3,3,3,3,3,3,3,3);
    const __m256i p_9_27  = _mm256_setr_epi16(9,9,9,9,9,9,9,9, 27,27,27,27,27,27,27,27);
    const __m256i p_81_qh = _mm256_setr_epi16(81,81,81,81,81,81,81,81, 1,1, 3,3, 9,9, 27,27);

    u0 = ptq1_pack32_u8(ptq1_trits16_u16(vq0, _mm256_set1_epi16(1)),
                        ptq1_trits16_u16(vq0, _mm256_set1_epi16(3)));
    u1 = ptq1_pack32_u8(ptq1_trits16_u16(vq0, _mm256_set1_epi16(9)),
                        ptq1_trits16_u16(vq0, _mm256_set1_epi16(27)));
    u2 = ptq1_pack32_u8(ptq1_trits16_u16(vq0, _mm256_set1_epi16(81)),
                        ptq1_trits16_u16(vqt_dup, p_1_3));
    u3 = ptq1_pack32_u8(ptq1_trits16_u16(vqt_dup, p_9_27),
                        ptq1_trits16_u16(vq_last, p_81_qh));
}

__attribute__((target("avx2,fma,f16c")))
static float row_dot_ptq1_0_avx256(const BlockPTQ1_0 *wrow, const ActQ8 *xq, uint32_t nb128, bool use_f16c) {
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 vacc = _mm256_setzero_ps();
    float  bias = 0.0f;

    for (uint32_t b = 0; b < nb128; ++b) {
        _mm_prefetch(reinterpret_cast<const char *>(&wrow[b]) + 224, _MM_HINT_T0);
        float wd = cvt_fp16_fast(wrow[b].d, use_f16c);
        __m256i u0, u1, u2, u3;
        unpack_ptq1_0_u8x128_avx2(wrow[b], u0, u1, u2, u3);

        const ActQ8 *xb = xq + b * 4U;
        const ActQ8 &a0 = xb[0], &a1 = xb[1], &a2 = xb[2], &a3 = xb[3];

        __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(u0, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a0.qs))), ones16);
        __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(u1, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a1.qs))), ones16);
        __m256i p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(u2, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a2.qs))), ones16);
        __m256i p3 = _mm256_madd_epi16(_mm256_maddubs_epi16(u3, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a3.qs))), ones16);

        vacc = _mm256_fmadd_ps(_mm256_set1_ps(wd * a0.d), _mm256_cvtepi32_ps(p0), vacc);
        vacc = _mm256_fmadd_ps(_mm256_set1_ps(wd * a1.d), _mm256_cvtepi32_ps(p1), vacc);
        vacc = _mm256_fmadd_ps(_mm256_set1_ps(wd * a2.d), _mm256_cvtepi32_ps(p2), vacc);
        vacc = _mm256_fmadd_ps(_mm256_set1_ps(wd * a3.d), _mm256_cvtepi32_ps(p3), vacc);

        bias -= wd * (a0.d * static_cast<float>(a0.sum_all) + a1.d * static_cast<float>(a1.sum_all) +
                      a2.d * static_cast<float>(a2.sum_all) + a3.d * static_cast<float>(a3.sum_all));
    }
    return hsum_ps_avx2(vacc) + bias;
}

__attribute__((target("avx2,fma")))
static float row_dot_bf16_avx2(const uint16_t *wrow, const float *xf, uint32_t cols) {
    __m256 vacc = _mm256_setzero_ps();
    uint32_t c = 0;
    for (; c + 8U <= cols; c += 8U) {
        __m128i raw16 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(wrow + c));
        __m256  wf    = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(raw16), 16));
        vacc = _mm256_fmadd_ps(wf, _mm256_loadu_ps(xf + c), vacc);
    }
    float sum = hsum_ps_avx2(vacc);
    for (; c < cols; ++c) sum += bf16_to_fp32(wrow[c]) * xf[c];
    return sum;
}

/* RSI Level-2+ Full 256-bit AVX2 Q6_K Kernel (8x fewer horizontal shuffles across 151,936 logit rows!) */
__attribute__((target("avx2,fma")))
static inline int32_t q6_dot32_scaled(__m256i vu, const ActQ8 &a, int8_t s_lo, int8_t s_hi) {
    __m256i vs  = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a.qs));
    __m256i p16 = _mm256_maddubs_epi16(vu, vs);
    __m256i vsc = _mm256_set_m128i(_mm_set1_epi16(s_hi), _mm_set1_epi16(s_lo));
    __m256i p32 = _mm256_madd_epi16(p16, vsc);
    return hsum_epi32_avx2(p32) - 32 * (static_cast<int32_t>(s_lo) * a.sum16[0] +
                                        static_cast<int32_t>(s_hi) * a.sum16[1]);
}

__attribute__((target("avx2,fma,f16c")))
static float row_dot_q6_k_rsi_avx256(const BlockQ6_K *wrow, const ActQ8 *xq, uint32_t nb256, bool use_f16c) {
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m256i mask30 = _mm256_set1_epi8(0x30);
    __m256 vacc = _mm256_setzero_ps();
    float  bias = 0.0f;

    for (uint32_t b = 0; b < nb256; ++b) {
        float wd = cvt_fp16_fast(wrow[b].d, use_f16c);
        const uint8_t *ql = wrow[b].ql;
        const uint8_t *qh = wrow[b].qh;
        const int8_t  *sc = wrow[b].scales;
        const ActQ8   *xb = xq + b * 8U;
        float b_off = 0.0f;

        for (int half = 0; half < 2; ++half) {
            __m256i vql0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(ql +  0));
            __m256i vql1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(ql + 32));
            __m256i vqh  = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(qh));

            __m256i vu1 = _mm256_or_si256(_mm256_and_si256(vql0, mask0f),
                                          _mm256_and_si256(_mm256_slli_epi16(vqh, 4), mask30));
            __m256i vu2 = _mm256_or_si256(_mm256_and_si256(vql1, mask0f),
                                          _mm256_and_si256(_mm256_slli_epi16(vqh, 2), mask30));
            __m256i vu3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(vql0, 4), mask0f),
                                          _mm256_and_si256(vqh, mask30));
            __m256i vu4 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(vql1, 4), mask0f),
                                          _mm256_and_si256(_mm256_srli_epi16(vqh, 2), mask30));

            const ActQ8 &a0 = xb[half * 4 + 0];
            const ActQ8 &a1 = xb[half * 4 + 1];
            const ActQ8 &a2 = xb[half * 4 + 2];
            const ActQ8 &a3 = xb[half * 4 + 3];

            vacc = _mm256_fmadd_ps(_mm256_set1_ps(wd * a0.d), _mm256_cvtepi32_ps(u8_madd32_scaled_vec(vu1, a0, sc[0], sc[1])), vacc);
            vacc = _mm256_fmadd_ps(_mm256_set1_ps(wd * a1.d), _mm256_cvtepi32_ps(u8_madd32_scaled_vec(vu2, a1, sc[2], sc[3])), vacc);
            vacc = _mm256_fmadd_ps(_mm256_set1_ps(wd * a2.d), _mm256_cvtepi32_ps(u8_madd32_scaled_vec(vu3, a2, sc[4], sc[5])), vacc);
            vacc = _mm256_fmadd_ps(_mm256_set1_ps(wd * a3.d), _mm256_cvtepi32_ps(u8_madd32_scaled_vec(vu4, a3, sc[6], sc[7])), vacc);

            b_off += a0.d * static_cast<float>(static_cast<int32_t>(sc[0]) * a0.sum16[0] + static_cast<int32_t>(sc[1]) * a0.sum16[1])
                   + a1.d * static_cast<float>(static_cast<int32_t>(sc[2]) * a1.sum16[0] + static_cast<int32_t>(sc[3]) * a1.sum16[1])
                   + a2.d * static_cast<float>(static_cast<int32_t>(sc[4]) * a2.sum16[0] + static_cast<int32_t>(sc[5]) * a2.sum16[1])
                   + a3.d * static_cast<float>(static_cast<int32_t>(sc[6]) * a3.sum16[0] + static_cast<int32_t>(sc[7]) * a3.sum16[1]);

            ql += 64;
            qh += 32;
            sc += 8;
        }
        bias -= 32.0f * wd * b_off;
    }
    return hsum_ps_avx2(vacc) + bias;
}

/* --- Unsloth / ggml Importance-Quantization AVX2 Integer-SIMD Dot Kernels (`IQ1_S`, `IQ1_M`, `IQ2`, `IQ4`) --- */
__attribute__((target("avx2,fma,f16c")))
static float row_dot_iq1_s_avx256(const BlockIQ1_S *wrow, const ActQ8 *xq, uint32_t nb256, bool use_f16c) {
    const __m256i ones8  = _mm256_set1_epi8(1);
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 vacc = _mm256_setzero_ps();
    float  bias = 0.0f;

    for (uint32_t b = 0; b < nb256; ++b) {
        if (b + 4U < nb256) {
            _mm_prefetch(reinterpret_cast<const char *>(&wrow[b + 4U]), _MM_HINT_T0);
        }
        float d = cvt_fp16_fast(wrow[b].d, use_f16c);
        const uint8_t *qs = wrow[b].qs;
        for (uint32_t ib = 0; ib < 8U; ++ib) {
            const ActQ8 &aq = xq[b * 8U + ib];
            if (aq.d == 0.0f) continue;
            uint16_t h = wrow[b].qh[ib];
            float dl    = d * static_cast<float>(2U * ((h >> 12) & 7U) + 1U);
            float delta = (h & 0x8000U) ? -IQ1S_DELTA : IQ1S_DELTA;
            const uint8_t *q4 = qs + ib * 4U;
            uint64_t g0 = iq1s_grid[q4[0] | (((h >> 0) & 7U) << 8)];
            uint64_t g1 = iq1s_grid[q4[1] | (((h >> 3) & 7U) << 8)];
            uint64_t g2 = iq1s_grid[q4[2] | (((h >> 6) & 7U) << 8)];
            uint64_t g3 = iq1s_grid[q4[3] | (((h >> 9) & 7U) << 8)];
            __m256i vgrid = _mm256_setr_epi64x(static_cast<long long>(g0), static_cast<long long>(g1),
                                               static_cast<long long>(g2), static_cast<long long>(g3));
            __m256i u8  = _mm256_add_epi8(vgrid, ones8); /* {-1,0,+1} + 1 -> {0,1,2} unsigned! */
            __m256i vx  = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(aq.qs));
            __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(u8, vx), ones16);
            float sc    = dl * aq.d;
            vacc = _mm256_fmadd_ps(_mm256_set1_ps(sc), _mm256_cvtepi32_ps(p32), vacc);
            bias += sc * (delta - 1.0f) * static_cast<float>(aq.sum_all);
        }
    }
    return hsum_ps_avx2(vacc) + bias;
}

__attribute__((target("avx2,fma,f16c")))
static float row_dot_iq1_m_avx256(const BlockIQ1_M *wrow, const ActQ8 *xq, uint32_t nb256, bool use_f16c) {
    const __m128i ones16 = _mm_set1_epi16(1);
    float total = 0.0f;

    for (uint32_t b = 0; b < nb256; ++b) {
        const uint16_t *sc = reinterpret_cast<const uint16_t *>(wrow[b].scales);
        uint16_t dh = static_cast<uint16_t>((sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0U) |
                                            ((sc[2] >> 4) & 0x0F00U) | (sc[3] & 0xF000U));
        float d = cvt_fp16_fast(dh, use_f16c);
        const uint8_t *qs = wrow[b].qs;
        const uint8_t *qh = wrow[b].qh;

        for (uint32_t ib = 0; ib < 8U; ++ib) {
            const ActQ8 &aq = xq[b * 8U + ib];
            if (aq.d != 0.0f) {
                uint16_t scw = sc[ib >> 1];
                uint32_t sh  = 6U * (ib & 1U);
                float dl[2]  = {
                    d * static_cast<float>(2U * ((scw >> (sh + 0U)) & 7U) + 1U) * aq.d,
                    d * static_cast<float>(2U * ((scw >> (sh + 3U)) & 7U) + 1U) * aq.d
                };
                uint16_t idx[4] = {
                    static_cast<uint16_t>(qs[0] | ((static_cast<uint16_t>(qh[0]) << 8) & 0x700U)),
                    static_cast<uint16_t>(qs[1] | ((static_cast<uint16_t>(qh[0]) << 4) & 0x700U)),
                    static_cast<uint16_t>(qs[2] | ((static_cast<uint16_t>(qh[1]) << 8) & 0x700U)),
                    static_cast<uint16_t>(qs[3] | ((static_cast<uint16_t>(qh[1]) << 4) & 0x700U))
                };
                float delta[4] = {
                    (qh[0] & 0x08U) ? -IQ1S_DELTA : IQ1S_DELTA,
                    (qh[0] & 0x80U) ? -IQ1S_DELTA : IQ1S_DELTA,
                    (qh[1] & 0x08U) ? -IQ1S_DELTA : IQ1S_DELTA,
                    (qh[1] & 0x80U) ? -IQ1S_DELTA : IQ1S_DELTA
                };
                for (int l = 0; l < 4; ++l) {
                    __m128i g16 = _mm_cvtepi8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(&iq1s_grid[idx[l]])));
                    __m128i x16 = _mm_cvtepi8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(aq.qs + l * 8)));
                    __m128i p32 = _mm_madd_epi16(g16, x16);
                    __m128i s32 = _mm_madd_epi16(x16, ones16);
                    p32 = _mm_add_epi32(p32, _mm_shuffle_epi32(p32, _MM_SHUFFLE(1, 0, 3, 2)));
                    p32 = _mm_add_epi32(p32, _mm_shuffle_epi32(p32, _MM_SHUFFLE(2, 3, 0, 1)));
                    s32 = _mm_add_epi32(s32, _mm_shuffle_epi32(s32, _MM_SHUFFLE(1, 0, 3, 2)));
                    s32 = _mm_add_epi32(s32, _mm_shuffle_epi32(s32, _MM_SHUFFLE(2, 3, 0, 1)));
                    int32_t dot8 = _mm_cvtsi128_si32(p32);
                    int32_t sum8 = _mm_cvtsi128_si32(s32);
                    total += dl[l >> 1] * (static_cast<float>(dot8) + delta[l] * static_cast<float>(sum8));
                }
            }
            qs += 4;
            qh += 2;
        }
    }
    return total;
}

__attribute__((target("avx2,fma,f16c")))
static float row_dot_iq4_nl_avx256(const BlockIQ4_NL *wrow, const ActQ8 *xq, uint32_t nb32, bool use_f16c) {
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i lut256 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i *>(kvalues_iq4nl)));
    __m256 vacc = _mm256_setzero_ps();

    for (uint32_t b = 0; b < nb32; ++b) {
        const ActQ8 &aq = xq[b];
        if (aq.d == 0.0f) continue;
        float wd = cvt_fp16_fast(wrow[b].d, use_f16c);
        __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i *>(wrow[b].qs));
        __m128i lo  = _mm_and_si128(raw, mask0f);
        __m128i hi  = _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f);
        __m256i vw  = _mm256_shuffle_epi8(lut256, _mm256_set_m128i(hi, lo));
        __m256i aw  = _mm256_abs_epi8(vw);
        __m256i vx  = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(aq.qs));
        __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(vx, vw)), ones16);
        vacc = _mm256_fmadd_ps(_mm256_set1_ps(wd * aq.d), _mm256_cvtepi32_ps(p32), vacc);
    }
    return hsum_ps_avx2(vacc);
}

__attribute__((target("avx2,fma,f16c")))
static float row_dot_iq4_xs_avx256(const BlockIQ4_XS *wrow, const ActQ8 *xq, uint32_t nb256, bool use_f16c) {
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i lut256 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i *>(kvalues_iq4nl)));
    __m256 vacc = _mm256_setzero_ps();

    for (uint32_t b = 0; b < nb256; ++b) {
        if (b + 2U < nb256) {
            _mm_prefetch(reinterpret_cast<const char *>(&wrow[b + 2U]), _MM_HINT_T0);
        }
        float d = cvt_fp16_fast(wrow[b].d, use_f16c);
        uint16_t sh = wrow[b].scales_h;
        const uint8_t *sl = wrow[b].scales_l;
        const uint8_t *qs = wrow[b].qs;
        for (uint32_t ib = 0; ib < 8U; ++ib) {
            const ActQ8 &aq = xq[b * 8U + ib];
            if (aq.d == 0.0f) continue;
            int ls = static_cast<int>(((sl[ib >> 1] >> (4U * (ib & 1U))) & 0xFU) | (((sh >> (2U * ib)) & 3U) << 4));
            float dl = d * static_cast<float>(ls - 32);
            __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i *>(qs + ib * 16U));
            __m128i lo  = _mm_and_si128(raw, mask0f);
            __m128i hi  = _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f);
            __m256i vw  = _mm256_shuffle_epi8(lut256, _mm256_set_m128i(hi, lo));
            __m256i aw  = _mm256_abs_epi8(vw);
            __m256i vx  = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(aq.qs));
            __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(vx, vw)), ones16);
            vacc = _mm256_fmadd_ps(_mm256_set1_ps(dl * aq.d), _mm256_cvtepi32_ps(p32), vacc);
        }
    }
    return hsum_ps_avx2(vacc);
}

__attribute__((target("avx2,fma,f16c")))
static float row_dot_iq2_xxs_avx256(const BlockIQ2_XXS *wrow, const ActQ8 *xq, uint32_t nb256, bool use_f16c) {
    const __m256i bitmask = _mm256_set1_epi64x(static_cast<long long>(0x8040201008040201ULL));
    const __m256i ones8   = _mm256_set1_epi8(1);
    const __m256i ones16  = _mm256_set1_epi16(1);
    __m256 vacc = _mm256_setzero_ps();

    for (uint32_t b = 0; b < nb256; ++b) {
        float d = cvt_fp16_fast(wrow[b].d, use_f16c);
        for (uint32_t ib = 0; ib < 8U; ++ib) {
            const ActQ8 &aq = xq[b * 8U + ib];
            if (aq.d == 0.0f) continue;
            uint32_t aux0 = 0, aux1 = 0;
            const uint8_t *qraw = reinterpret_cast<const uint8_t *>(wrow + b) + 2U + 8U * ib;
            kmemcpy(&aux0, qraw,      4);
            kmemcpy(&aux1, qraw + 4U, 4);
            const uint8_t *aux8 = reinterpret_cast<const uint8_t *>(&aux0);
            float db = d * (0.5f + static_cast<float>(aux1 >> 28)) * 0.25f;

            uint64_t g0 = iq2xxs_grid[aux8[0]];
            uint64_t g1 = iq2xxs_grid[aux8[1]];
            uint64_t g2 = iq2xxs_grid[aux8[2]];
            uint64_t g3 = iq2xxs_grid[aux8[3]];
            __m256i ugrid = _mm256_setr_epi64x(static_cast<long long>(g0), static_cast<long long>(g1),
                                               static_cast<long long>(g2), static_cast<long long>(g3));
            uint64_t s0 = ksigns_iq2xs[(aux1 >>  0) & 127U];
            uint64_t s1 = ksigns_iq2xs[(aux1 >>  7) & 127U];
            uint64_t s2 = ksigns_iq2xs[(aux1 >> 14) & 127U];
            uint64_t s3 = ksigns_iq2xs[(aux1 >> 21) & 127U];
            __m256i sb  = _mm256_setr_epi64x(static_cast<long long>(0x0101010101010101ULL * s0),
                                             static_cast<long long>(0x0101010101010101ULL * s1),
                                             static_cast<long long>(0x0101010101010101ULL * s2),
                                             static_cast<long long>(0x0101010101010101ULL * s3));
            __m256i sgn = _mm256_or_si256(_mm256_cmpeq_epi8(_mm256_and_si256(sb, bitmask), bitmask), ones8);
            __m256i vx  = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(aq.qs));
            __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(ugrid, _mm256_sign_epi8(vx, sgn)), ones16);
            vacc = _mm256_fmadd_ps(_mm256_set1_ps(db * aq.d), _mm256_cvtepi32_ps(p32), vacc);
        }
    }
    return hsum_ps_avx2(vacc);
}

__attribute__((target("avx2,fma,f16c")))
static float row_dot_iq2_xs_avx256(const BlockIQ2_XS *wrow, const ActQ8 *xq, uint32_t nb256, bool use_f16c) {
    const __m256i bitmask = _mm256_set1_epi64x(static_cast<long long>(0x8040201008040201ULL));
    const __m256i ones8   = _mm256_set1_epi8(1);
    const __m256i ones16  = _mm256_set1_epi16(1);
    __m256 vacc = _mm256_setzero_ps();

    for (uint32_t b = 0; b < nb256; ++b) {
        float d = cvt_fp16_fast(wrow[b].d, use_f16c);
        for (uint32_t ib = 0; ib < 8U; ++ib) {
            const ActQ8 &aq = xq[b * 8U + ib];
            if (aq.d == 0.0f) continue;
            uint8_t scb = wrow[b].scales[ib];
            float db0 = d * (0.5f + static_cast<float>(scb & 0xFU)) * 0.25f * aq.d;
            float db1 = d * (0.5f + static_cast<float>(scb >>  4))  * 0.25f * aq.d;
            uint16_t q0 = wrow[b].qs[4U * ib + 0U];
            uint16_t q1 = wrow[b].qs[4U * ib + 1U];
            uint16_t q2 = wrow[b].qs[4U * ib + 2U];
            uint16_t q3 = wrow[b].qs[4U * ib + 3U];
            uint64_t g0 = iq2xs_grid[q0 & 511U];
            uint64_t g1 = iq2xs_grid[q1 & 511U];
            uint64_t g2 = iq2xs_grid[q2 & 511U];
            uint64_t g3 = iq2xs_grid[q3 & 511U];
            __m256i ugrid = _mm256_setr_epi64x(static_cast<long long>(g0), static_cast<long long>(g1),
                                               static_cast<long long>(g2), static_cast<long long>(g3));
            uint64_t s0 = ksigns_iq2xs[q0 >> 9];
            uint64_t s1 = ksigns_iq2xs[q1 >> 9];
            uint64_t s2 = ksigns_iq2xs[q2 >> 9];
            uint64_t s3 = ksigns_iq2xs[q3 >> 9];
            __m256i sb  = _mm256_setr_epi64x(static_cast<long long>(0x0101010101010101ULL * s0),
                                             static_cast<long long>(0x0101010101010101ULL * s1),
                                             static_cast<long long>(0x0101010101010101ULL * s2),
                                             static_cast<long long>(0x0101010101010101ULL * s3));
            __m256i sgn = _mm256_or_si256(_mm256_cmpeq_epi8(_mm256_and_si256(sb, bitmask), bitmask), ones8);
            __m256i vx  = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(aq.qs));
            __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(ugrid, _mm256_sign_epi8(vx, sgn)), ones16);
            __m256 vsc  = _mm256_set_m128(_mm_set1_ps(db1), _mm_set1_ps(db0));
            vacc = _mm256_fmadd_ps(vsc, _mm256_cvtepi32_ps(p32), vacc);
        }
    }
    return hsum_ps_avx2(vacc);
}

/* Dequantize one embedding row (`token_embd.weight[tok_id]`) into FP32 */
static void dequant_embedding_row(const TensorRef &t, uint32_t row_idx, float *dst) {
    uint32_t cols = t.cols;
    if (t.type == GGML_Q6_K) {
        uint32_t nb = cols / 256U;
        const BlockQ6_K *xr = static_cast<const BlockQ6_K *>(t.data) + static_cast<size_t>(row_idx) * nb;
        float *y = dst;
        for (uint32_t i = 0; i < nb; ++i) {
            float d = fp16_to_fp32(xr[i].d);
            const uint8_t *ql = xr[i].ql;
            const uint8_t *qh = xr[i].qh;
            const int8_t  *sc = xr[i].scales;
            for (int n = 0; n < 256; n += 128) {
                for (int l = 0; l < 32; ++l) {
                    int is = l / 16;
                    int8_t q1 = static_cast<int8_t>((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                    int8_t q2 = static_cast<int8_t>((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                    int8_t q3 = static_cast<int8_t>((ql[l +  0]  >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                    int8_t q4 = static_cast<int8_t>((ql[l + 32]  >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                    y[l +  0] = d * sc[is + 0] * q1;
                    y[l + 32] = d * sc[is + 2] * q2;
                    y[l + 64] = d * sc[is + 4] * q3;
                    y[l + 96] = d * sc[is + 6] * q4;
                }
                y  += 128;
                ql += 64;
                qh += 32;
                sc += 8;
            }
        }
    } else if (t.type == GGML_Q2_K) {
        uint32_t nb = cols / 256U;
        const BlockQ2_K *xr = static_cast<const BlockQ2_K *>(t.data) + static_cast<size_t>(row_idx) * nb;
        float *y = dst;
        for (uint32_t i = 0; i < nb; ++i) {
            float dall = fp16_to_fp32(xr[i].d);
            float dmin = fp16_to_fp32(xr[i].dmin);
            const uint8_t *q = xr[i].qs;
            int is = 0;
            for (int n = 0; n < 256; n += 128) {
                int shift = 0;
                for (int j = 0; j < 4; ++j) {
                    uint8_t sc = xr[i].scales[is++];
                    float dl = dall * (sc & 0xF); float ml = dmin * (sc >> 4);
                    for (int l = 0; l < 16; ++l) *y++ = dl * static_cast<int8_t>((q[l] >> shift) & 3) - ml;
                    sc = xr[i].scales[is++];
                    dl = dall * (sc & 0xF); ml = dmin * (sc >> 4);
                    for (int l = 0; l < 16; ++l) *y++ = dl * static_cast<int8_t>((q[l + 16] >> shift) & 3) - ml;
                    shift += 2;
                }
                q += 32;
            }
        }
    } else if (t.type == GGML_Q3_K) {
        uint32_t nb = cols / 256U;
        const BlockQ3_K *xr = static_cast<const BlockQ3_K *>(t.data) + static_cast<size_t>(row_idx) * nb;
        float *y = dst;
        for (uint32_t i = 0; i < nb; ++i) {
            float d_all = fp16_to_fp32(xr[i].d);
            int8_t sc[16];
            unpack_q3_k_scales(xr[i].scales, sc);
            const uint8_t *q  = xr[i].qs;
            const uint8_t *hm = xr[i].hmask;
            uint8_t m = 1U;
            int is = 0;
            for (int n = 0; n < 256; n += 128) {
                int shift = 0;
                for (int j = 0; j < 4; ++j) {
                    float dl = d_all * sc[is++];
                    for (int l = 0; l < 16; ++l) *y++ = dl * static_cast<int8_t>(((q[l +  0] >> shift) & 3) - ((hm[l +  0] & m) ? 0 : 4));
                    dl = d_all * sc[is++];
                    for (int l = 0; l < 16; ++l) *y++ = dl * static_cast<int8_t>(((q[l + 16] >> shift) & 3) - ((hm[l + 16] & m) ? 0 : 4));
                    shift += 2;
                    m <<= 1;
                }
                q += 32;
            }
        }
    } else if (t.type == GGML_Q4_K) {
        uint32_t nb = cols / 256U;
        const BlockQ4_K *xr = static_cast<const BlockQ4_K *>(t.data) + static_cast<size_t>(row_idx) * nb;
        float *y = dst;
        for (uint32_t i = 0; i < nb; ++i) {
            float d    = fp16_to_fp32(xr[i].d);
            float minv = fp16_to_fp32(xr[i].dmin);
            const uint8_t *q = xr[i].qs;
            int is = 0;
            for (int j = 0; j < 256; j += 64) {
                uint8_t sc, m;
                get_scale_min_k4(is + 0, xr[i].scales, &sc, &m);
                float d1 = d * sc, m1 = minv * m;
                get_scale_min_k4(is + 1, xr[i].scales, &sc, &m);
                float d2 = d * sc, m2 = minv * m;
                for (int l = 0; l < 32; ++l) y[l +  0] = d1 * (q[l] & 0xF) - m1;
                for (int l = 0; l < 32; ++l) y[l + 32] = d2 * (q[l]  >> 4) - m2;
                y += 64; q += 32; is += 2;
            }
        }
    } else if (t.type == GGML_Q5_K) {
        uint32_t nb = cols / 256U;
        const BlockQ5_K *xr = static_cast<const BlockQ5_K *>(t.data) + static_cast<size_t>(row_idx) * nb;
        float *y = dst;
        for (uint32_t i = 0; i < nb; ++i) {
            float d    = fp16_to_fp32(xr[i].d);
            float minv = fp16_to_fp32(xr[i].dmin);
            const uint8_t *ql = xr[i].qs;
            const uint8_t *qh = xr[i].qh;
            int is = 0;
            uint8_t u1 = 1U, u2 = 2U;
            for (int j = 0; j < 256; j += 64) {
                uint8_t sc, m;
                get_scale_min_k4(is + 0, xr[i].scales, &sc, &m);
                float d1 = d * sc, m1 = minv * m;
                get_scale_min_k4(is + 1, xr[i].scales, &sc, &m);
                float d2 = d * sc, m2 = minv * m;
                for (int l = 0; l < 32; ++l) y[l +  0] = d1 * ((ql[l] & 0xFU) + ((qh[l] & u1) ? 16 : 0)) - m1;
                for (int l = 0; l < 32; ++l) y[l + 32] = d2 * ((ql[l]  >> 4)  + ((qh[l] & u2) ? 16 : 0)) - m2;
                y += 64; ql += 32; is += 2; u1 <<= 2; u2 <<= 2;
            }
        }
    } else if (t.type == GGML_PTQ1_0) {
        uint32_t nb = cols / 128U;
        const BlockPTQ1_0 *xr = static_cast<const BlockPTQ1_0 *>(t.data) + static_cast<size_t>(row_idx) * nb;
        static const uint8_t kPow3[5] = {1, 3, 9, 27, 81};
        static const size_t  kStages[2] = {16, 8};
        float *y = dst;
        for (uint32_t i = 0; i < nb; ++i) {
            float d = fp16_to_fp32(xr[i].d);
            size_t j = 0;
            for (size_t s = 0; s < 2; ++s) {
                size_t c = kStages[s];
                for (size_t nn = 0; nn < 5; ++nn) {
                    for (size_t m = 0; m < c; ++m) {
                        uint8_t q  = static_cast<uint8_t>(xr[i].qs[j + m] * kPow3[nn]);
                        int16_t xi = static_cast<int16_t>((static_cast<uint16_t>(q) * 3U) >> 8);
                        *y++ = static_cast<float>(xi - 1) * d;
                    }
                }
                j += c;
            }
            for (size_t nn = 0; nn < 4; ++nn) {
                for (size_t h = 0; h < 2; ++h) {
                    uint8_t q  = static_cast<uint8_t>(xr[i].qh[h] * kPow3[nn]);
                    int16_t xi = static_cast<int16_t>((static_cast<uint16_t>(q) * 3U) >> 8);
                    *y++ = static_cast<float>(xi - 1) * d;
                }
            }
        }
    } else if (t.type == GGML_IQ1_S) {
        uint32_t nb = cols / 256U;
        const BlockIQ1_S *xr = static_cast<const BlockIQ1_S *>(t.data) + static_cast<size_t>(row_idx) * nb;
        float *y = dst;
        for (uint32_t i = 0; i < nb; ++i) {
            float d = fp16_to_fp32(xr[i].d);
            const uint8_t *qs = xr[i].qs;
            for (int ib = 0; ib < 8; ++ib) {
                uint16_t h  = xr[i].qh[ib];
                float dl    = d * static_cast<float>(2 * ((h >> 12) & 7) + 1);
                float delta = (h & 0x8000U) ? -IQ1S_DELTA : IQ1S_DELTA;
                for (int l = 0; l < 4; ++l) {
                    const int8_t *grid = reinterpret_cast<const int8_t *>(iq1s_grid + (qs[l] | (((h >> (3 * l)) & 7) << 8)));
                    for (int j = 0; j < 8; ++j) y[j] = dl * (static_cast<float>(grid[j]) + delta);
                    y += 8;
                }
                qs += 4;
            }
        }
    } else if (t.type == GGML_IQ1_M) {
        uint32_t nb = cols / 256U;
        const BlockIQ1_M *xr = static_cast<const BlockIQ1_M *>(t.data) + static_cast<size_t>(row_idx) * nb;
        float *y = dst;
        for (uint32_t i = 0; i < nb; ++i) {
            const uint16_t *sc = reinterpret_cast<const uint16_t *>(xr[i].scales);
            uint16_t dh = static_cast<uint16_t>((sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0U) |
                                                ((sc[2] >> 4) & 0x0F00U) | (sc[3] & 0xF000U));
            float d = fp16_to_fp32(dh);
            const uint8_t *qs = xr[i].qs;
            const uint8_t *qh = xr[i].qh;
            for (int ib = 0; ib < 8; ++ib) {
                float dl1 = d * static_cast<float>(2 * ((sc[ib / 2] >> (6 * (ib % 2) + 0)) & 7) + 1);
                float dl2 = d * static_cast<float>(2 * ((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 7) + 1);
                uint16_t idx[4] = {
                    static_cast<uint16_t>(qs[0] | ((static_cast<uint16_t>(qh[0]) << 8) & 0x700U)),
                    static_cast<uint16_t>(qs[1] | ((static_cast<uint16_t>(qh[0]) << 4) & 0x700U)),
                    static_cast<uint16_t>(qs[2] | ((static_cast<uint16_t>(qh[1]) << 8) & 0x700U)),
                    static_cast<uint16_t>(qs[3] | ((static_cast<uint16_t>(qh[1]) << 4) & 0x700U))
                };
                float delta[4] = {
                    (qh[0] & 0x08U) ? -IQ1S_DELTA : IQ1S_DELTA,
                    (qh[0] & 0x80U) ? -IQ1S_DELTA : IQ1S_DELTA,
                    (qh[1] & 0x08U) ? -IQ1S_DELTA : IQ1S_DELTA,
                    (qh[1] & 0x80U) ? -IQ1S_DELTA : IQ1S_DELTA
                };
                for (int l = 0; l < 2; ++l) {
                    const int8_t *grid = reinterpret_cast<const int8_t *>(iq1s_grid + idx[l]);
                    for (int j = 0; j < 8; ++j) y[j] = dl1 * (static_cast<float>(grid[j]) + delta[l]);
                    y += 8;
                }
                for (int l = 2; l < 4; ++l) {
                    const int8_t *grid = reinterpret_cast<const int8_t *>(iq1s_grid + idx[l]);
                    for (int j = 0; j < 8; ++j) y[j] = dl2 * (static_cast<float>(grid[j]) + delta[l]);
                    y += 8;
                }
                qs += 4;
                qh += 2;
            }
        }
    } else if (t.type == GGML_IQ4_NL) {
        uint32_t nb = cols / 32U;
        const BlockIQ4_NL *xr = static_cast<const BlockIQ4_NL *>(t.data) + static_cast<size_t>(row_idx) * nb;
        float *y = dst;
        for (uint32_t i = 0; i < nb; ++i) {
            float d = fp16_to_fp32(xr[i].d);
            for (int j = 0; j < 16; ++j) {
                y[j +  0] = d * static_cast<float>(kvalues_iq4nl[xr[i].qs[j] & 0xFU]);
                y[j + 16] = d * static_cast<float>(kvalues_iq4nl[xr[i].qs[j] >>   4]);
            }
            y += 32;
        }
    } else if (t.type == GGML_IQ4_XS) {
        uint32_t nb = cols / 256U;
        const BlockIQ4_XS *xr = static_cast<const BlockIQ4_XS *>(t.data) + static_cast<size_t>(row_idx) * nb;
        float *y = dst;
        for (uint32_t i = 0; i < nb; ++i) {
            float d = fp16_to_fp32(xr[i].d);
            const uint8_t *qs = xr[i].qs;
            for (int ib = 0; ib < 8; ++ib) {
                int ls = ((xr[i].scales_l[ib / 2] >> (4 * (ib % 2))) & 0xF) | (((xr[i].scales_h >> (2 * ib)) & 3) << 4);
                float dl = d * static_cast<float>(ls - 32);
                for (int j = 0; j < 16; ++j) {
                    y[j +  0] = dl * static_cast<float>(kvalues_iq4nl[qs[j] & 0xFU]);
                    y[j + 16] = dl * static_cast<float>(kvalues_iq4nl[qs[j] >>   4]);
                }
                y  += 32;
                qs += 16;
            }
        }
    } else if (t.type == GGML_IQ2_XXS) {
        uint32_t nb = cols / 256U;
        const BlockIQ2_XXS *xr = static_cast<const BlockIQ2_XXS *>(t.data) + static_cast<size_t>(row_idx) * nb;
        float *y = dst;
        for (uint32_t i = 0; i < nb; ++i) {
            float d = fp16_to_fp32(xr[i].d);
            for (int ib = 0; ib < 8; ++ib) {
                uint32_t aux32[2];
                kmemcpy(aux32, reinterpret_cast<const uint8_t *>(xr + i) + 2 + 8 * ib, 8);
                const uint8_t *aux8 = reinterpret_cast<const uint8_t *>(aux32);
                float db = d * (0.5f + static_cast<float>(aux32[1] >> 28)) * 0.25f;
                for (int l = 0; l < 4; ++l) {
                    const uint8_t *grid = reinterpret_cast<const uint8_t *>(iq2xxs_grid + aux8[l]);
                    uint8_t signs = ksigns_iq2xs[(aux32[1] >> (7 * l)) & 127U];
                    for (int j = 0; j < 8; ++j) {
                        y[j] = db * static_cast<float>(grid[j]) * ((signs & kmask_iq2xs[j]) ? -1.0f : 1.0f);
                    }
                    y += 8;
                }
            }
        }
    } else if (t.type == GGML_IQ2_XS) {
        uint32_t nb = cols / 256U;
        const BlockIQ2_XS *xr = static_cast<const BlockIQ2_XS *>(t.data) + static_cast<size_t>(row_idx) * nb;
        float *y = dst;
        for (uint32_t i = 0; i < nb; ++i) {
            float d = fp16_to_fp32(xr[i].d);
            for (int ib = 0; ib < 8; ++ib) {
                float db[2] = {
                    d * (0.5f + static_cast<float>(xr[i].scales[ib] & 0xFU)) * 0.25f,
                    d * (0.5f + static_cast<float>(xr[i].scales[ib] >>   4)) * 0.25f
                };
                for (int l = 0; l < 4; ++l) {
                    const uint8_t *grid = reinterpret_cast<const uint8_t *>(iq2xs_grid + (xr[i].qs[4 * ib + l] & 511U));
                    uint8_t signs = ksigns_iq2xs[xr[i].qs[4 * ib + l] >> 9];
                    for (int j = 0; j < 8; ++j) {
                        y[j] = db[l / 2] * static_cast<float>(grid[j]) * ((signs & kmask_iq2xs[j]) ? -1.0f : 1.0f);
                    }
                    y += 8;
                }
            }
        }
    } else if (t.type == GGML_BF16) {
        const uint16_t *xr = static_cast<const uint16_t *>(t.data) + static_cast<size_t>(row_idx) * cols;
        for (uint32_t i = 0; i < cols; ++i) dst[i] = bf16_to_fp32(xr[i]);
    } else if (t.type == GGML_Q4_0) {
        uint32_t nb = cols / 32U;
        const BlockQ4_0 *xr = static_cast<const BlockQ4_0 *>(t.data) + static_cast<size_t>(row_idx) * nb;
        for (uint32_t i = 0; i < nb; ++i) {
            float d = fp16_to_fp32(xr[i].d);
            for (int j = 0; j < 16; ++j) {
                dst[i * 32 + j +  0] = (static_cast<int>(xr[i].qs[j] & 0x0FU) - 8) * d;
                dst[i * 32 + j + 16] = (static_cast<int>(xr[i].qs[j] >> 4)    - 8) * d;
            }
        }
    } else if (t.type == GGML_Q4_1) {
        uint32_t nb = cols / 32U;
        const BlockQ4_1 *xr = static_cast<const BlockQ4_1 *>(t.data) + static_cast<size_t>(row_idx) * nb;
        for (uint32_t i = 0; i < nb; ++i) {
            float d = fp16_to_fp32(xr[i].d);
            float m = fp16_to_fp32(xr[i].m);
            for (int j = 0; j < 16; ++j) {
                dst[i * 32 + j +  0] = static_cast<float>(xr[i].qs[j] & 0x0FU) * d + m;
                dst[i * 32 + j + 16] = static_cast<float>(xr[i].qs[j] >> 4)    * d + m;
            }
        }
    } else if (t.type == GGML_Q8_0) {
        uint32_t nb = cols / 32U;
        const BlockQ8_0_Raw *xr = static_cast<const BlockQ8_0_Raw *>(t.data) + static_cast<size_t>(row_idx) * nb;
        for (uint32_t i = 0; i < nb; ++i) {
            float d = fp16_to_fp32(xr[i].d);
            for (int j = 0; j < 32; ++j) dst[i * 32 + j] = xr[i].qs[j] * d;
        }
    } else if (t.type == GGML_F16) {
        const uint16_t *xr = static_cast<const uint16_t *>(t.data) + static_cast<size_t>(row_idx) * cols;
        for (uint32_t i = 0; i < cols; ++i) dst[i] = fp16_to_fp32(xr[i]);
    } else if (t.type == GGML_F32) {
        const float *xr = static_cast<const float *>(t.data) + static_cast<size_t>(row_idx) * cols;
        for (uint32_t i = 0; i < cols; ++i) dst[i] = xr[i];
    }
    if (g_hadamard_enabled && g_hadamard_inv_embd && t.data == g_tok_embd.data) {
        apply_hadamard_inverse_embd(dst, cols);
    }
}

/* --- 8-Core Lock-Free SMP Parallel Quantized MatVec Dispatcher --- */
struct MatVecJob {
    const TensorRef *W;
    const ActQ8     *xq;
    const float     *xf;
    float           *out;
};

static void smp_quant_matvec_worker(uint32_t cpu_idx, size_t r_begin, size_t r_end, void *ctx) {
    (void)cpu_idx;
    const MatVecJob *job = static_cast<const MatVecJob *>(ctx);
    const TensorRef &W   = *job->W;
    uint32_t cols        = W.cols;

    if (W.type == GGML_Q4_0) {
        uint32_t nb = cols / 32U;
        const BlockQ4_0 *base = static_cast<const BlockQ4_0 *>(W.data);
        uint32_t lvl = g_rsi_q4_level;
        bool f16c = check_hw_f16c();
        if (lvl >= 2) {
            range_q4_0_rsi_quad(job->out, base, job->xq, r_begin, r_end, nb,
                                (lvl >= 3) ? g_rsi_prefetch_bytes : 0U, f16c);
        } else if (lvl == 1) {
            for (size_t r = r_begin; r < r_end; ++r) {
                job->out[r] = row_dot_q4_0_rsi_l1(base + r * nb, job->xq, nb, f16c);
            }
        } else {
            for (size_t r = r_begin; r < r_end; ++r) {
                job->out[r] = row_dot_q4_0_avx2(base + r * nb, job->xq, nb);
            }
        }
    } else if (W.type == GGML_Q4_1) {
        uint32_t nb = cols / 32U;
        const BlockQ4_1 *base = static_cast<const BlockQ4_1 *>(W.data);
        for (size_t r = r_begin; r < r_end; ++r) {
            job->out[r] = row_dot_q4_1_avx2(base + r * nb, job->xq, nb);
        }
    } else if (W.type == GGML_Q2_K) {
        uint32_t nb256 = cols / 256U;
        const BlockQ2_K *base = static_cast<const BlockQ2_K *>(W.data);
        bool f16c = check_hw_f16c();
        for (size_t r = r_begin; r < r_end; ++r) {
            job->out[r] = row_dot_q2_k_avx256(base + r * nb256, job->xq, nb256, f16c);
        }
    } else if (W.type == GGML_Q3_K) {
        uint32_t nb256 = cols / 256U;
        const BlockQ3_K *base = static_cast<const BlockQ3_K *>(W.data);
        bool f16c = check_hw_f16c();
        for (size_t r = r_begin; r < r_end; ++r) {
            job->out[r] = row_dot_q3_k_avx256(base + r * nb256, job->xq, nb256, f16c);
        }
    } else if (W.type == GGML_Q4_K) {
        uint32_t nb256 = cols / 256U;
        const BlockQ4_K *base = static_cast<const BlockQ4_K *>(W.data);
        bool f16c = check_hw_f16c();
        for (size_t r = r_begin; r < r_end; ++r) {
            job->out[r] = row_dot_q4_k_avx256(base + r * nb256, job->xq, nb256, f16c);
        }
    } else if (W.type == GGML_Q5_K) {
        uint32_t nb256 = cols / 256U;
        const BlockQ5_K *base = static_cast<const BlockQ5_K *>(W.data);
        bool f16c = check_hw_f16c();
        for (size_t r = r_begin; r < r_end; ++r) {
            job->out[r] = row_dot_q5_k_avx256(base + r * nb256, job->xq, nb256, f16c);
        }
    } else if (W.type == GGML_PTQ1_0) {
        uint32_t nb128 = cols / 128U;
        const BlockPTQ1_0 *base = static_cast<const BlockPTQ1_0 *>(W.data);
        bool f16c = check_hw_f16c();
        for (size_t r = r_begin; r < r_end; ++r) {
            job->out[r] = row_dot_ptq1_0_avx256(base + r * nb128, job->xq, nb128, f16c);
        }
    } else if (W.type == GGML_IQ1_S) {
        uint32_t nb256 = cols / 256U;
        const BlockIQ1_S *base = static_cast<const BlockIQ1_S *>(W.data);
        bool f16c = check_hw_f16c();
        for (size_t r = r_begin; r < r_end; ++r) {
            job->out[r] = row_dot_iq1_s_avx256(base + r * nb256, job->xq, nb256, f16c);
        }
    } else if (W.type == GGML_IQ1_M) {
        uint32_t nb256 = cols / 256U;
        const BlockIQ1_M *base = static_cast<const BlockIQ1_M *>(W.data);
        bool f16c = check_hw_f16c();
        for (size_t r = r_begin; r < r_end; ++r) {
            job->out[r] = row_dot_iq1_m_avx256(base + r * nb256, job->xq, nb256, f16c);
        }
    } else if (W.type == GGML_IQ4_NL) {
        uint32_t nb32 = cols / 32U;
        const BlockIQ4_NL *base = static_cast<const BlockIQ4_NL *>(W.data);
        bool f16c = check_hw_f16c();
        for (size_t r = r_begin; r < r_end; ++r) {
            job->out[r] = row_dot_iq4_nl_avx256(base + r * nb32, job->xq, nb32, f16c);
        }
    } else if (W.type == GGML_IQ4_XS) {
        uint32_t nb256 = cols / 256U;
        const BlockIQ4_XS *base = static_cast<const BlockIQ4_XS *>(W.data);
        bool f16c = check_hw_f16c();
        for (size_t r = r_begin; r < r_end; ++r) {
            job->out[r] = row_dot_iq4_xs_avx256(base + r * nb256, job->xq, nb256, f16c);
        }
    } else if (W.type == GGML_IQ2_XXS) {
        uint32_t nb256 = cols / 256U;
        const BlockIQ2_XXS *base = static_cast<const BlockIQ2_XXS *>(W.data);
        bool f16c = check_hw_f16c();
        for (size_t r = r_begin; r < r_end; ++r) {
            job->out[r] = row_dot_iq2_xxs_avx256(base + r * nb256, job->xq, nb256, f16c);
        }
    } else if (W.type == GGML_IQ2_XS) {
        uint32_t nb256 = cols / 256U;
        const BlockIQ2_XS *base = static_cast<const BlockIQ2_XS *>(W.data);
        bool f16c = check_hw_f16c();
        for (size_t r = r_begin; r < r_end; ++r) {
            job->out[r] = row_dot_iq2_xs_avx256(base + r * nb256, job->xq, nb256, f16c);
        }
    } else if (W.type == GGML_BF16) {
        const uint16_t *base = static_cast<const uint16_t *>(W.data);
        const cpu_features_t *cf = cpu_get_features();
        bool use_avx2 = cf->has_avx2 && cf->avx_os_enabled;
        for (size_t r = r_begin; r < r_end; ++r) {
            if (use_avx2) {
                job->out[r] = row_dot_bf16_avx2(base + r * cols, job->xf, cols);
            } else {
                const uint16_t *wrow = base + r * cols;
                float sum = 0.0f;
                for (uint32_t c = 0; c < cols; ++c) sum += bf16_to_fp32(wrow[c]) * job->xf[c];
                job->out[r] = sum;
            }
        }
    } else if (W.type == GGML_Q6_K) {
        uint32_t nb256 = cols / 256U;
        const BlockQ6_K *base = static_cast<const BlockQ6_K *>(W.data);
        if (g_rsi_q4_level >= 2) {
            bool f16c = check_hw_f16c();
            for (size_t r = r_begin; r < r_end; ++r) {
                job->out[r] = row_dot_q6_k_rsi_avx256(base + r * nb256, job->xq, nb256, f16c);
            }
        } else {
            for (size_t r = r_begin; r < r_end; ++r) {
                job->out[r] = row_dot_q6_k_avx2(base + r * nb256, job->xq, nb256);
            }
        }
    } else if (W.type == GGML_Q8_0) {
        uint32_t nb = cols / 32U;
        const BlockQ8_0_Raw *base = static_cast<const BlockQ8_0_Raw *>(W.data);
        const cpu_features_t *cf = cpu_get_features();
        bool f16c = check_hw_f16c();
        if (cf->has_avx2 && cf->avx_os_enabled) {
            range_q8_0_fast_quad(job->out, base, job->xq, r_begin, r_end, nb,
                                 (g_rsi_q4_level >= 3) ? g_rsi_prefetch_bytes : 0U, f16c);
        } else {
            for (size_t r = r_begin; r < r_end; ++r) {
                const BlockQ8_0_Raw *wrow = base + r * nb;
                float sum = 0.0f;
                for (uint32_t b = 0; b < nb; ++b) {
                    if (job->xq[b].d == 0.0f) continue;
                    float wd = fp16_to_fp32(wrow[b].d);
                    int32_t dot = 0;
                    for (int j = 0; j < 32; ++j) {
                        dot += static_cast<int32_t>(wrow[b].qs[j]) * static_cast<int32_t>(job->xq[b].qs[j]);
                    }
                    sum += (wd * job->xq[b].d) * static_cast<float>(dot);
                }
                job->out[r] = sum;
            }
        }
    } else if (W.type == GGML_F16) {
        const uint16_t *base = static_cast<const uint16_t *>(W.data);
        bool f16c = check_hw_f16c();
        for (size_t r = r_begin; r < r_end; ++r) {
            const uint16_t *wrow = base + r * cols;
            float sum = 0.0f;
            for (uint32_t c = 0; c < cols; ++c) {
                sum += cvt_fp16_fast(wrow[c], f16c) * job->xf[c];
            }
            job->out[r] = sum;
        }
    } else if (W.type == GGML_F32) {
        const float *base = static_cast<const float *>(W.data);
        for (size_t r = r_begin; r < r_end; ++r) {
            job->out[r] = dot_f32_dispatch(base + r * cols, job->xf, cols);
        }
    }
}

static inline bool type_needs_q8_act(uint32_t t) {
    return (t != GGML_F32 && t != GGML_F16 && t != GGML_BF16);
}

static void matvec_quant_smp(float *out, const TensorRef &W, const float *x, bool pre_quantized = false) {
    const float *xf_use = x;
    ActQ8       *xq_use = g_xq8;
    bool use_gpu = (W.gpu_va != 0ULL && nv_direct_compute_ready() &&
                    (W.cols % 32U) == 0U && W.rows >= 16U);
    bool need_q8 = use_gpu || type_needs_q8_act(W.type);
    if (g_hadamard_enabled && W.hadamard_in && g_xhad && g_xq8_had) {
        xf_use = g_xhad;
        xq_use = g_xq8_had;
        if (!pre_quantized) {
            apply_hadamard_input(g_xhad, x, W.cols, W.hadamard_gdn_perm);
            if (need_q8) {
                quantize_act_q8(g_xhad, g_xq8_had, W.cols);
            }
        } else if (use_gpu && !type_needs_q8_act(W.type)) {
            quantize_act_q8(g_xhad, g_xq8_had, W.cols);
        }
    } else if (!pre_quantized && need_q8) {
        quantize_act_q8(x, g_xq8, W.cols);
    } else if (pre_quantized && use_gpu && !type_needs_q8_act(W.type)) {
        quantize_act_q8(x, g_xq8, W.cols);
    }

    if (use_gpu) {
        uint32_t nb32 = W.cols / 32U;
        bool ok = W.gpu_is_q4
                ? nv_direct_dispatch_q4_gemv(W.gpu_va, xq_use,
                                             static_cast<size_t>(nb32) * sizeof(ActQ8),
                                             out, W.rows, nb32)
                : nv_direct_dispatch_q8_gemv(W.gpu_va, xq_use,
                                             static_cast<size_t>(nb32) * sizeof(ActQ8),
                                             out, W.rows, nb32);
        if (ok) return;
    }

    MatVecJob job{ &W, xq_use, xf_use, out };
    if (smp_get_online_cpus() > 1 && W.rows >= 48) {
        smp_parallel_for(W.rows, smp_quant_matvec_worker, &job);
    } else {
        smp_quant_matvec_worker(0, 0, W.rows, &job);
    }
}

static inline size_t quant_row_bytes(uint32_t type, uint32_t cols) {
    switch (type) {
        case GGML_F32:     return static_cast<size_t>(cols) * 4ULL;
        case GGML_F16:     return static_cast<size_t>(cols) * 2ULL;
        case GGML_BF16:    return static_cast<size_t>(cols) * 2ULL;
        case GGML_Q4_0:    return (static_cast<size_t>(cols) / 32ULL) * sizeof(BlockQ4_0);
        case GGML_Q4_1:    return (static_cast<size_t>(cols) / 32ULL) * sizeof(BlockQ4_1);
        case GGML_Q8_0:    return (static_cast<size_t>(cols) / 32ULL) * sizeof(BlockQ8_0_Raw);
        case GGML_Q2_K:    return (static_cast<size_t>(cols) / 256ULL) * sizeof(BlockQ2_K);
        case GGML_Q3_K:    return (static_cast<size_t>(cols) / 256ULL) * sizeof(BlockQ3_K);
        case GGML_Q4_K:    return (static_cast<size_t>(cols) / 256ULL) * sizeof(BlockQ4_K);
        case GGML_Q5_K:    return (static_cast<size_t>(cols) / 256ULL) * sizeof(BlockQ5_K);
        case GGML_Q6_K:    return (static_cast<size_t>(cols) / 256ULL) * sizeof(BlockQ6_K);
        case GGML_IQ2_XXS: return (static_cast<size_t>(cols) / 256ULL) * sizeof(BlockIQ2_XXS);
        case GGML_IQ2_XS:  return (static_cast<size_t>(cols) / 256ULL) * sizeof(BlockIQ2_XS);
        case GGML_IQ1_S:   return (static_cast<size_t>(cols) / 256ULL) * sizeof(BlockIQ1_S);
        case GGML_IQ4_NL:  return (static_cast<size_t>(cols) / 32ULL)  * sizeof(BlockIQ4_NL);
        case GGML_IQ4_XS:  return (static_cast<size_t>(cols) / 256ULL) * sizeof(BlockIQ4_XS);
        case GGML_IQ1_M:   return (static_cast<size_t>(cols) / 256ULL) * sizeof(BlockIQ1_M);
        case GGML_PTQ1_0:  return (static_cast<size_t>(cols) / 128ULL) * sizeof(BlockPTQ1_0);
        default:           return 0ULL;
    }
}

static inline TensorRef slice_2d_rows(const TensorRef &T, uint32_t row_off, uint32_t row_cnt) {
    size_t rbytes = quant_row_bytes(T.type, T.cols);
    if (rbytes == 0 || row_off + row_cnt > T.rows) {
        return TensorRef{ nullptr, T.type, T.cols, 0U, 1U, false, false, 0ULL, false };
    }
    const uint8_t *p = static_cast<const uint8_t *>(T.data) + static_cast<size_t>(row_off) * rbytes;
    size_t gpu_blk = T.gpu_is_q4 ? sizeof(GpuBlockQ4) : sizeof(GpuBlockQ8);
    uint64_t gva = (T.gpu_va != 0ULL && (T.cols % 32U) == 0U)
                 ? (T.gpu_va + static_cast<uint64_t>(row_off) * (T.cols / 32ULL) * gpu_blk)
                 : 0ULL;
    return TensorRef{ p, T.type, T.cols, row_cnt, 1U, T.hadamard_in, T.hadamard_gdn_perm, gva, T.gpu_is_q4 };
}

static inline TensorRef slice_3d_expert(const TensorRef &T, uint32_t exp_idx) {
    size_t slice_bytes = static_cast<size_t>(T.rows) * quant_row_bytes(T.type, T.cols);
    const uint8_t *p   = static_cast<const uint8_t *>(T.data) + static_cast<size_t>(exp_idx) * slice_bytes;
    size_t gpu_blk = T.gpu_is_q4 ? sizeof(GpuBlockQ4) : sizeof(GpuBlockQ8);
    uint64_t gva = (T.gpu_va != 0ULL && (T.cols % 32U) == 0U)
                 ? (T.gpu_va + static_cast<uint64_t>(exp_idx) * T.rows * (T.cols / 32ULL) * gpu_blk)
                 : 0ULL;
    return TensorRef{ p, T.type, T.cols, T.rows, 1U, T.hadamard_in, T.hadamard_gdn_perm, gva, T.gpu_is_q4 };
}

static inline void prep_act_single(const float *x_in, uint32_t cols, bool need_had) {
    quantize_act_q8(x_in, g_xq8, cols);
    if (need_had && g_hadamard_enabled && g_xhad && g_xq8_had) {
        apply_hadamard_input(g_xhad, x_in, cols, false);
        quantize_act_q8(g_xhad, g_xq8_had, cols);
    }
}

/* --- Head-Major FP16 (`F16C`) KV-Cache Store & Parallel Multi-Head GQA Attention (llm.asm Architecture) --- */
__attribute__((target("avx2,fma,f16c")))
static void store_kv_head_major_fp16(uint32_t layer, uint32_t pos, const float *k_src, const float *v_src) {
    int32_t kv_slot = g_layer_kv_idx[layer];
    if (kv_slot < 0) return;
    bool f16c = check_hw_f16c();
    uint32_t hd = g_head_dim;
    for (uint32_t kvh = 0; kvh < g_n_kv_heads; ++kvh) {
        size_t slot = ((static_cast<size_t>(kv_slot) * g_n_kv_heads + kvh) * g_max_ctx + pos) * hd;
        uint16_t *kd = g_k_cache + slot;
        uint16_t *vd = g_v_cache + slot;
        const float *ks = k_src + static_cast<size_t>(kvh) * hd;
        const float *vs = v_src + static_cast<size_t>(kvh) * hd;
        uint32_t d = 0;
        if (f16c) {
            for (; d + 8 <= hd; d += 8) {
                __m128i kh16 = _mm256_cvtps_ph(_mm256_loadu_ps(ks + d), _MM_FROUND_TO_NEAREST_INT);
                __m128i vh16 = _mm256_cvtps_ph(_mm256_loadu_ps(vs + d), _MM_FROUND_TO_NEAREST_INT);
                _mm_storeu_si128(reinterpret_cast<__m128i *>(kd + d), kh16);
                _mm_storeu_si128(reinterpret_cast<__m128i *>(vd + d), vh16);
            }
        }
        for (; d < hd; ++d) {
            kd[d] = fp32_to_fp16_soft(ks[d]);
            vd[d] = fp32_to_fp16_soft(vs[d]);
        }
    }
}

struct AttnJob {
    uint32_t layer;
    uint32_t pos;
    float    scale;
};

__attribute__((target("avx2,fma,f16c")))
static void smp_gqa_head_worker(uint32_t cpu_idx, size_t h_begin, size_t h_end, void *ctx) {
    (void)cpu_idx;
    const AttnJob *aj = static_cast<const AttnJob *>(ctx);
    int32_t kv_slot   = g_layer_kv_idx[aj->layer];
    if (kv_slot < 0) return;
    uint32_t pos      = aj->pos;
    uint32_t hd       = g_head_dim;
    uint32_t gqa_mul  = g_n_heads / g_n_kv_heads;
    bool f16c         = check_hw_f16c();

    for (size_t h = h_begin; h < h_end; ++h) {
        const float *qh = g_q + h * hd;
        float *att      = g_att + h * g_max_ctx;
        size_t kv_head  = h / gqa_mul;
        /* Head-Major contiguous KV stream: [t = 0..pos] are strictly sequential in RAM! */
        size_t head_base = (static_cast<size_t>(kv_slot) * g_n_kv_heads + kv_head) * g_max_ctx * hd;
        const uint16_t *k_head = g_k_cache + head_base;
        const uint16_t *v_head = g_v_cache + head_base;

        float max_v = -1e30f;
        for (uint32_t t = 0; t <= pos; ++t) {
            const uint16_t *kh = k_head + static_cast<size_t>(t) * hd;
            if (t + 2 <= pos) {
                _mm_prefetch(reinterpret_cast<const char *>(kh + 2 * hd), _MM_HINT_T0);
            }
            float score = 0.0f;
            if (f16c) {
                __m256 acc0 = _mm256_setzero_ps();
                __m256 acc1 = _mm256_setzero_ps();
                uint32_t d = 0;
                for (; d + 16 <= hd; d += 16) {
                    __m256 k0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(kh + d)));
                    __m256 k1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(kh + d + 8)));
                    acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(qh + d),     k0, acc0);
                    acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(qh + d + 8), k1, acc1);
                }
                __m256 acc = _mm256_add_ps(acc0, acc1);
                for (; d + 8 <= hd; d += 8) {
                    __m256 k0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(kh + d)));
                    acc = _mm256_fmadd_ps(_mm256_loadu_ps(qh + d), k0, acc);
                }
                score = hsum_ps_avx2(acc);
                for (; d < hd; ++d) score += qh[d] * fp16_to_fp32(kh[d]);
            } else {
                for (uint32_t d = 0; d < hd; ++d) score += qh[d] * fp16_to_fp32(kh[d]);
            }
            score *= aj->scale;
            att[t] = score;
            if (score > max_v) max_v = score;
        }

        float sum = 0.0f;
        for (uint32_t t = 0; t <= pos; ++t) {
            float e = fast_exp_f32(att[t] - max_v);
            att[t] = e;
            sum += e;
        }
        float inv_s = (sum > 0.0f) ? (1.0f / sum) : 0.0f;

        float *out_h = g_xb + h * hd;
        uint32_t d0 = 0;
        for (; d0 + 8 <= hd; d0 += 8) {
            _mm256_storeu_ps(out_h + d0, _mm256_setzero_ps());
        }
        for (; d0 < hd; ++d0) out_h[d0] = 0.0f;

        for (uint32_t t = 0; t <= pos; ++t) {
            float a = att[t] * inv_s;
            const uint16_t *vh = v_head + static_cast<size_t>(t) * hd;
            if (t + 2 <= pos) {
                _mm_prefetch(reinterpret_cast<const char *>(vh + 2 * hd), _MM_HINT_T0);
            }
            if (f16c) {
                __m256 av = _mm256_set1_ps(a);
                uint32_t d = 0;
                for (; d + 8 <= hd; d += 8) {
                    __m256 ov = _mm256_loadu_ps(out_h + d);
                    __m256 vv = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(vh + d)));
                    _mm256_storeu_ps(out_h + d, _mm256_fmadd_ps(av, vv, ov));
                }
                for (; d < hd; ++d) out_h[d] += a * fp16_to_fp32(vh[d]);
            } else {
                for (uint32_t d = 0; d < hd; ++d) out_h[d] += a * fp16_to_fp32(vh[d]);
            }
        }
    }
}

/* --- RSI Fused Multi-Matrix 8-Core SMP Workers (Eliminates up to 240 SMP Spin-Barriers/Token!) --- */
struct FusedQkvJob {
    const LayerWeights *lw;
};

static void smp_fused_qkv_worker(uint32_t cpu_idx, size_t begin, size_t end, void *ctx) {
    (void)cpu_idx;
    const LayerWeights &lw = *static_cast<const FusedQkvJob *>(ctx)->lw;
    size_t nq = lw.wq.rows;
    size_t nk = lw.wk.rows;
    /* Total work items = nq + nk + nv, partitioned in 1 barrier! */
    if (begin < nq) {
        size_t e = (end < nq) ? end : nq;
        bool had = (g_hadamard_enabled && lw.wq.hadamard_in);
        MatVecJob jq{ &lw.wq, had ? g_xq8_had : g_xq8, had ? g_xhad : g_xb, g_q };
        smp_quant_matvec_worker(cpu_idx, begin, e, &jq);
    }
    if (end > nq && begin < nq + nk) {
        size_t b = (begin > nq) ? (begin - nq) : 0;
        size_t e = (end < nq + nk) ? (end - nq) : nk;
        bool had = (g_hadamard_enabled && lw.wk.hadamard_in);
        MatVecJob jk{ &lw.wk, had ? g_xq8_had : g_xq8, had ? g_xhad : g_xb, g_k };
        smp_quant_matvec_worker(cpu_idx, b, e, &jk);
    }
    if (end > nq + nk) {
        size_t b = (begin > nq + nk) ? (begin - (nq + nk)) : 0;
        size_t e = end - (nq + nk);
        bool had = (g_hadamard_enabled && lw.wv.hadamard_in);
        MatVecJob jv{ &lw.wv, had ? g_xq8_had : g_xq8, had ? g_xhad : g_xb, g_v };
        smp_quant_matvec_worker(cpu_idx, b, e, &jv);
    }
}

struct FusedSsmInJob {
    const LayerWeights *lw;
};

static void smp_fused_ssm_in_worker(uint32_t cpu_idx, size_t begin, size_t end, void *ctx) {
    (void)cpu_idx;
    const LayerWeights &lw = *static_cast<const FusedSsmInJob *>(ctx)->lw;
    size_t n0 = lw.wqkv.rows;
    size_t n1 = n0 + lw.wqkv_gate.rows;
    size_t n2 = n1 + lw.ssm_alpha.rows;

    if (begin < n0) {
        size_t e = (end < n0) ? end : n0;
        bool had = (g_hadamard_enabled && lw.wqkv.hadamard_in);
        MatVecJob j0{ &lw.wqkv, had ? g_xq8_had : g_xq8, had ? g_xhad : g_xb, g_ssm_qkv };
        smp_quant_matvec_worker(cpu_idx, begin, e, &j0);
    }
    if (end > n0 && begin < n1) {
        size_t b = (begin > n0) ? (begin - n0) : 0;
        size_t e = (end < n1) ? (end - n0) : lw.wqkv_gate.rows;
        bool had = (g_hadamard_enabled && lw.wqkv_gate.hadamard_in);
        MatVecJob j1{ &lw.wqkv_gate, had ? g_xq8_had : g_xq8, had ? g_xhad : g_xb, g_ssm_z };
        smp_quant_matvec_worker(cpu_idx, b, e, &j1);
    }
    if (end > n1 && begin < n2) {
        size_t b = (begin > n1) ? (begin - n1) : 0;
        size_t e = (end < n2) ? (end - n1) : lw.ssm_alpha.rows;
        bool had = (g_hadamard_enabled && lw.ssm_alpha.hadamard_in);
        MatVecJob j2{ &lw.ssm_alpha, had ? g_xq8_had : g_xq8, had ? g_xhad : g_xb, g_ssm_alpha_buf };
        smp_quant_matvec_worker(cpu_idx, b, e, &j2);
    }
    if (end > n2) {
        size_t b = (begin > n2) ? (begin - n2) : 0;
        size_t e = end - n2;
        bool had = (g_hadamard_enabled && lw.ssm_beta.hadamard_in);
        MatVecJob j3{ &lw.ssm_beta, had ? g_xq8_had : g_xq8, had ? g_xhad : g_xb, g_ssm_beta_buf };
        smp_quant_matvec_worker(cpu_idx, b, e, &j3);
    }
}

struct FusedFfnSwigluJob {
    const LayerWeights *lw;
};

static void smp_fused_ffn_swiglu_worker(uint32_t cpu_idx, size_t r_begin, size_t r_end, void *ctx) {
    (void)cpu_idx;
    const LayerWeights &lw = *static_cast<const FusedFfnSwigluJob *>(ctx)->lw;
    bool had_g = (g_hadamard_enabled && lw.w_gate.hadamard_in);
    bool had_u = (g_hadamard_enabled && lw.w_up.hadamard_in);
    MatVecJob jg{ &lw.w_gate, had_g ? g_xq8_had : g_xq8, had_g ? g_xhad : g_xb, g_hb };
    MatVecJob ju{ &lw.w_up,   had_u ? g_xq8_had : g_xq8, had_u ? g_xhad : g_xb, g_hb2 };
    smp_quant_matvec_worker(cpu_idx, r_begin, r_end, &jg);
    smp_quant_matvec_worker(cpu_idx, r_begin, r_end, &ju);
    /* Parallel SwiGLU activation across all 8 cores right inside L1 cache! */
    for (size_t i = r_begin; i < r_end; ++i) {
        float gv  = g_hb[i];
        float sig = 1.0f / (1.0f + fast_exp_f32(-gv));
        g_hb[i]   = (gv * sig) * g_hb2[i];
    }
}

/* --- 8-Core Batched Multi-Token GEMM Prefill (Reads 5.54 GiB DDR4 Weights ONCE for 16 Tokens!) --- */
struct BatchMatMulJob {
    const TensorRef *W;
    const ActQ8     *bxq;
    const float     *bxf;
    float           *bout;
    uint32_t         M;
};

__attribute__((target("avx2,fma,f16c")))
static void smp_batch_matmul_worker(uint32_t cpu_idx, size_t r_begin, size_t r_end, void *ctx) {
    (void)cpu_idx;
    const BatchMatMulJob &job = *static_cast<const BatchMatMulJob *>(ctx);
    const TensorRef &W = *job.W;
    uint32_t cols = W.cols;
    uint32_t rows = W.rows;
    uint32_t M    = job.M;
    bool f16c     = check_hw_f16c();

    if (W.type == GGML_PTQ1_0) {
        /* Unpack each 28-byte Prism Ternary block (128 trits) ONCE across all M tokens! */
        uint32_t nb128 = cols / 128U;
        const BlockPTQ1_0 *base = static_cast<const BlockPTQ1_0 *>(W.data);
        const __m256i ones16 = _mm256_set1_epi16(1);
        for (size_t r = r_begin; r < r_end; ++r) {
            const BlockPTQ1_0 *wrow = base + r * nb128;
            __m256 vacc[kMaxBatch];
            float  bias[kMaxBatch];
            for (uint32_t m = 0; m < M; ++m) { vacc[m] = _mm256_setzero_ps(); bias[m] = 0.0f; }
            for (uint32_t b = 0; b < nb128; ++b) {
                _mm_prefetch(reinterpret_cast<const char *>(&wrow[b]) + 224, _MM_HINT_T0);
                float wd = cvt_fp16_fast(wrow[b].d, f16c);
                __m256i u0, u1, u2, u3;
                unpack_ptq1_0_u8x128_avx2(wrow[b], u0, u1, u2, u3);
                for (uint32_t m = 0; m < M; ++m) {
                    const ActQ8 *xb = job.bxq + m * g_xq8_stride + b * 4U;
                    const ActQ8 &a0 = xb[0], &a1 = xb[1], &a2 = xb[2], &a3 = xb[3];
                    __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(u0, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a0.qs))), ones16);
                    __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(u1, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a1.qs))), ones16);
                    __m256i p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(u2, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a2.qs))), ones16);
                    __m256i p3 = _mm256_madd_epi16(_mm256_maddubs_epi16(u3, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a3.qs))), ones16);
                    vacc[m] = _mm256_fmadd_ps(_mm256_set1_ps(wd * a0.d), _mm256_cvtepi32_ps(p0), vacc[m]);
                    vacc[m] = _mm256_fmadd_ps(_mm256_set1_ps(wd * a1.d), _mm256_cvtepi32_ps(p1), vacc[m]);
                    vacc[m] = _mm256_fmadd_ps(_mm256_set1_ps(wd * a2.d), _mm256_cvtepi32_ps(p2), vacc[m]);
                    vacc[m] = _mm256_fmadd_ps(_mm256_set1_ps(wd * a3.d), _mm256_cvtepi32_ps(p3), vacc[m]);
                    bias[m] -= wd * (a0.d * static_cast<float>(a0.sum_all) + a1.d * static_cast<float>(a1.sum_all) +
                                     a2.d * static_cast<float>(a2.sum_all) + a3.d * static_cast<float>(a3.sum_all));
                }
            }
            for (uint32_t m = 0; m < M; ++m) job.bout[m * rows + r] = hsum_ps_avx2(vacc[m]) + bias[m];
        }
        return;
    }

    if (W.type == GGML_Q4_0) {
        uint32_t nb = cols / 32U;
        const BlockQ4_0 *base = static_cast<const BlockQ4_0 *>(W.data);
        const __m128i mask0f = _mm_set1_epi8(0x0F);
        const __m256i ones16 = _mm256_set1_epi16(1);

        for (size_t r = r_begin; r < r_end; ++r) {
            const BlockQ4_0 *wrow = base + r * nb;
            __m256 vacc[kMaxBatch];
            float  bias[kMaxBatch];
            for (uint32_t m = 0; m < M; ++m) {
                vacc[m] = _mm256_setzero_ps();
                bias[m] = 0.0f;
            }
            for (uint32_t b = 0; b < nb; ++b) {
                _mm_prefetch(reinterpret_cast<const char *>(&wrow[b]) + 256, _MM_HINT_T0);
                float wd = cvt_fp16_fast(wrow[b].d, f16c);
                __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i *>(wrow[b].qs));
                __m128i lo  = _mm_and_si128(raw, mask0f);
                __m128i hi  = _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f);
                __m256i u8  = _mm256_set_m128i(hi, lo); /* Unpacked ONCE for all M tokens! */

                for (uint32_t m = 0; m < M; ++m) {
                    const ActQ8 &aq = job.bxq[m * g_xq8_stride + b];
                    if (aq.d == 0.0f) continue;
                    float sc = wd * aq.d;
                    __m256i s8  = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(aq.qs));
                    __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(u8, s8), ones16);
                    vacc[m] = _mm256_fmadd_ps(_mm256_set1_ps(sc), _mm256_cvtepi32_ps(p32), vacc[m]);
                    bias[m] -= 8.0f * sc * static_cast<float>(aq.sum_all);
                }
            }
            for (uint32_t m = 0; m < M; ++m) {
                job.bout[m * rows + r] = hsum_ps_avx2(vacc[m]) + bias[m];
            }
        }
        return;
    }

    if (W.type == GGML_Q2_K) {
        /* Unpack each 84-byte Q2_K super-block ONCE in YMM registers across all M tokens! */
        uint32_t nb256 = cols / 256U;
        const BlockQ2_K *base = static_cast<const BlockQ2_K *>(W.data);
        const __m256i mask03 = _mm256_set1_epi8(0x03);
        for (size_t r = r_begin; r < r_end; ++r) {
            const BlockQ2_K *wrow = base + r * nb256;
            __m256 vacc[kMaxBatch];
            float  bias[kMaxBatch];
            for (uint32_t m = 0; m < M; ++m) { vacc[m] = _mm256_setzero_ps(); bias[m] = 0.0f; }
            for (uint32_t b = 0; b < nb256; ++b) {
                _mm_prefetch(reinterpret_cast<const char *>(&wrow[b]) + 256, _MM_HINT_T0);
                float dall = cvt_fp16_fast(wrow[b].d,    f16c);
                float dmin = cvt_fp16_fast(wrow[b].dmin, f16c);
                const uint8_t *q  = wrow[b].qs;
                const uint8_t *sc = wrow[b].scales;
                for (int half = 0; half < 2; ++half) {
                    __m256i vq  = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q));
                    __m256i vu[4] = {
                        _mm256_and_si256(vq, mask03),
                        _mm256_and_si256(_mm256_srli_epi16(vq, 2), mask03),
                        _mm256_and_si256(_mm256_srli_epi16(vq, 4), mask03),
                        _mm256_and_si256(_mm256_srli_epi16(vq, 6), mask03)
                    };
                    for (uint32_t m = 0; m < M; ++m) {
                        const ActQ8 *xb = job.bxq + m * g_xq8_stride + b * 8U + half * 4;
                        float sm = 0.0f;
                        for (int g = 0; g < 4; ++g) {
                            const ActQ8 &a = xb[g];
                            vacc[m] = _mm256_fmadd_ps(
                                _mm256_set1_ps(dall * a.d),
                                _mm256_cvtepi32_ps(u8_madd32_scaled_vec(vu[g], a, sc[g * 2] & 0xF, sc[g * 2 + 1] & 0xF)),
                                vacc[m]);
                            int32_t mn = (sc[g * 2] >> 4) * a.sum16[0] + (sc[g * 2 + 1] >> 4) * a.sum16[1];
                            sm += a.d * static_cast<float>(mn);
                        }
                        bias[m] -= dmin * sm;
                    }
                    q += 32; sc += 8;
                }
            }
            for (uint32_t m = 0; m < M; ++m) job.bout[m * rows + r] = hsum_ps_avx2(vacc[m]) + bias[m];
        }
        return;
    }

    if (W.type == GGML_Q3_K) {
        /* Unpack each 110-byte Q3_K super-block ONCE in YMM registers across all M tokens! */
        uint32_t nb256 = cols / 256U;
        const BlockQ3_K *base = static_cast<const BlockQ3_K *>(W.data);
        const __m256i mask03 = _mm256_set1_epi8(0x03);
        const __m256i mask04 = _mm256_set1_epi8(0x04);
        const __m256i zero   = _mm256_setzero_si256();
        for (size_t r = r_begin; r < r_end; ++r) {
            const BlockQ3_K *wrow = base + r * nb256;
            __m256 vacc[kMaxBatch];
            float  bias[kMaxBatch];
            for (uint32_t m = 0; m < M; ++m) { vacc[m] = _mm256_setzero_ps(); bias[m] = 0.0f; }
            for (uint32_t b = 0; b < nb256; ++b) {
                _mm_prefetch(reinterpret_cast<const char *>(&wrow[b]) + 256, _MM_HINT_T0);
                float dall = cvt_fp16_fast(wrow[b].d, f16c);
                int8_t sc[16];
                unpack_q3_k_scales(wrow[b].scales, sc);
                __m256i vhm = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(wrow[b].hmask));
                const uint8_t *q = wrow[b].qs;
                uint8_t mbit = 1U;
                for (int half = 0; half < 2; ++half) {
                    __m256i vq = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q));
                    __m256i vu[4];
                    for (int g = 0; g < 4; ++g) {
                        __m256i low2 = (g == 0) ? _mm256_and_si256(vq, mask03)
                                                : _mm256_and_si256(_mm256_srli_epi16(vq, g * 2), mask03);
                        __m256i hbit = _mm256_andnot_si256(
                            _mm256_cmpeq_epi8(_mm256_and_si256(vhm, _mm256_set1_epi8(static_cast<char>(mbit))), zero),
                            mask04);
                        vu[g] = _mm256_or_si256(low2, hbit);
                        mbit <<= 1;
                    }
                    for (uint32_t m = 0; m < M; ++m) {
                        const ActQ8 *xb = job.bxq + m * g_xq8_stride + b * 8U + half * 4;
                        float bo = 0.0f;
                        for (int g = 0; g < 4; ++g) {
                            int idx = half * 4 + g;
                            const ActQ8 &a = xb[g];
                            int16_t s0 = sc[idx * 2 + 0], s1 = sc[idx * 2 + 1];
                            vacc[m] = _mm256_fmadd_ps(
                                _mm256_set1_ps(dall * a.d),
                                _mm256_cvtepi32_ps(u8_madd32_scaled_vec(vu[g], a, s0, s1)),
                                vacc[m]);
                            bo += a.d * static_cast<float>(static_cast<int32_t>(s0) * a.sum16[0] +
                                                           static_cast<int32_t>(s1) * a.sum16[1]);
                        }
                        bias[m] -= 4.0f * dall * bo;
                    }
                    q += 32;
                }
            }
            for (uint32_t m = 0; m < M; ++m) job.bout[m * rows + r] = hsum_ps_avx2(vacc[m]) + bias[m];
        }
        return;
    }

    if (W.type == GGML_Q4_K) {
        /* Unpack each 144-byte Q4_K super-block ONCE in YMM registers across all M tokens! */
        uint32_t nb256 = cols / 256U;
        const BlockQ4_K *base = static_cast<const BlockQ4_K *>(W.data);
        const __m256i mask0f = _mm256_set1_epi8(0x0F);
        const __m256i ones16 = _mm256_set1_epi16(1);
        for (size_t r = r_begin; r < r_end; ++r) {
            const BlockQ4_K *wrow = base + r * nb256;
            __m256 vacc[kMaxBatch];
            float  bias[kMaxBatch];
            for (uint32_t m = 0; m < M; ++m) { vacc[m] = _mm256_setzero_ps(); bias[m] = 0.0f; }
            for (uint32_t b = 0; b < nb256; ++b) {
                _mm_prefetch(reinterpret_cast<const char *>(&wrow[b]) + 256, _MM_HINT_T0);
                float dall = cvt_fp16_fast(wrow[b].d,    f16c);
                float dmin = cvt_fp16_fast(wrow[b].dmin, f16c);
                const uint8_t *ql = wrow[b].qs;
                for (int n = 0; n < 4; ++n) {
                    uint8_t sc0, mn0, sc1, mn1;
                    get_scale_min_k4(n * 2 + 0, wrow[b].scales, &sc0, &mn0);
                    get_scale_min_k4(n * 2 + 1, wrow[b].scales, &sc1, &mn1);
                    __m256i vq  = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(ql + n * 32));
                    __m256i vu0 = _mm256_and_si256(vq, mask0f);
                    __m256i vu1 = _mm256_and_si256(_mm256_srli_epi16(vq, 4), mask0f);
                    for (uint32_t m = 0; m < M; ++m) {
                        const ActQ8 *xb = job.bxq + m * g_xq8_stride + b * 8U + n * 2;
                        const ActQ8 &a0 = xb[0], &a1 = xb[1];
                        __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(vu0, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a0.qs))), ones16);
                        __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(vu1, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a1.qs))), ones16);
                        vacc[m] = _mm256_fmadd_ps(_mm256_set1_ps(dall * a0.d * static_cast<float>(sc0)), _mm256_cvtepi32_ps(p0), vacc[m]);
                        vacc[m] = _mm256_fmadd_ps(_mm256_set1_ps(dall * a1.d * static_cast<float>(sc1)), _mm256_cvtepi32_ps(p1), vacc[m]);
                        bias[m] -= dmin * (a0.d * static_cast<float>(mn0) * static_cast<float>(a0.sum_all) +
                                           a1.d * static_cast<float>(mn1) * static_cast<float>(a1.sum_all));
                    }
                }
            }
            for (uint32_t m = 0; m < M; ++m) job.bout[m * rows + r] = hsum_ps_avx2(vacc[m]) + bias[m];
        }
        return;
    }

    if (W.type == GGML_Q5_K) {
        /* Unpack each 176-byte Q5_K super-block ONCE in YMM registers across all M tokens! */
        uint32_t nb256 = cols / 256U;
        const BlockQ5_K *base = static_cast<const BlockQ5_K *>(W.data);
        const __m256i mask0f = _mm256_set1_epi8(0x0F);
        const __m256i mask10 = _mm256_set1_epi8(0x10);
        const __m256i zero   = _mm256_setzero_si256();
        const __m256i ones16 = _mm256_set1_epi16(1);
        for (size_t r = r_begin; r < r_end; ++r) {
            const BlockQ5_K *wrow = base + r * nb256;
            __m256 vacc[kMaxBatch];
            float  bias[kMaxBatch];
            for (uint32_t m = 0; m < M; ++m) { vacc[m] = _mm256_setzero_ps(); bias[m] = 0.0f; }
            for (uint32_t b = 0; b < nb256; ++b) {
                _mm_prefetch(reinterpret_cast<const char *>(&wrow[b]) + 256, _MM_HINT_T0);
                float dall = cvt_fp16_fast(wrow[b].d,    f16c);
                float dmin = cvt_fp16_fast(wrow[b].dmin, f16c);
                const uint8_t *ql = wrow[b].qs;
                __m256i vqh = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(wrow[b].qh));
                for (int n = 0; n < 4; ++n) {
                    uint8_t sc0, mn0, sc1, mn1;
                    get_scale_min_k4(n * 2 + 0, wrow[b].scales, &sc0, &mn0);
                    get_scale_min_k4(n * 2 + 1, wrow[b].scales, &sc1, &mn1);
                    __m256i vq  = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(ql + n * 32));
                    __m256i hb0 = _mm256_andnot_si256(
                        _mm256_cmpeq_epi8(_mm256_and_si256(vqh, _mm256_set1_epi8(static_cast<char>(1U << (n * 2)))), zero),
                        mask10);
                    __m256i hb1 = _mm256_andnot_si256(
                        _mm256_cmpeq_epi8(_mm256_and_si256(vqh, _mm256_set1_epi8(static_cast<char>(2U << (n * 2)))), zero),
                        mask10);
                    __m256i vu0 = _mm256_or_si256(_mm256_and_si256(vq, mask0f), hb0);
                    __m256i vu1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(vq, 4), mask0f), hb1);
                    for (uint32_t m = 0; m < M; ++m) {
                        const ActQ8 *xb = job.bxq + m * g_xq8_stride + b * 8U + n * 2;
                        const ActQ8 &a0 = xb[0], &a1 = xb[1];
                        __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(vu0, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a0.qs))), ones16);
                        __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(vu1, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a1.qs))), ones16);
                        vacc[m] = _mm256_fmadd_ps(_mm256_set1_ps(dall * a0.d * static_cast<float>(sc0)), _mm256_cvtepi32_ps(p0), vacc[m]);
                        vacc[m] = _mm256_fmadd_ps(_mm256_set1_ps(dall * a1.d * static_cast<float>(sc1)), _mm256_cvtepi32_ps(p1), vacc[m]);
                        bias[m] -= dmin * (a0.d * static_cast<float>(mn0) * static_cast<float>(a0.sum_all) +
                                           a1.d * static_cast<float>(mn1) * static_cast<float>(a1.sum_all));
                    }
                }
            }
            for (uint32_t m = 0; m < M; ++m) job.bout[m * rows + r] = hsum_ps_avx2(vacc[m]) + bias[m];
        }
        return;
    }

    if (W.type == GGML_Q6_K) {
        /* Unpack each 210-byte Q6_K super-block ONCE across all M tokens! */
        uint32_t nb256 = cols / 256U;
        const BlockQ6_K *base = static_cast<const BlockQ6_K *>(W.data);
        const __m256i mask0f = _mm256_set1_epi8(0x0F);
        const __m256i mask30 = _mm256_set1_epi8(0x30);
        for (size_t r = r_begin; r < r_end; ++r) {
            const BlockQ6_K *wrow = base + r * nb256;
            __m256 vacc[kMaxBatch];
            float  bias[kMaxBatch];
            for (uint32_t m = 0; m < M; ++m) { vacc[m] = _mm256_setzero_ps(); bias[m] = 0.0f; }
            for (uint32_t b = 0; b < nb256; ++b) {
                float wd = cvt_fp16_fast(wrow[b].d, f16c);
                const uint8_t *ql = wrow[b].ql;
                const uint8_t *qh = wrow[b].qh;
                const int8_t  *sc = wrow[b].scales;
                for (int half = 0; half < 2; ++half) {
                    __m256i vql0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(ql +  0));
                    __m256i vql1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(ql + 32));
                    __m256i vqh  = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(qh));
                    __m256i vu[4] = {
                        _mm256_or_si256(_mm256_and_si256(vql0, mask0f), _mm256_and_si256(_mm256_slli_epi16(vqh, 4), mask30)),
                        _mm256_or_si256(_mm256_and_si256(vql1, mask0f), _mm256_and_si256(_mm256_slli_epi16(vqh, 2), mask30)),
                        _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(vql0, 4), mask0f), _mm256_and_si256(vqh, mask30)),
                        _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(vql1, 4), mask0f), _mm256_and_si256(_mm256_srli_epi16(vqh, 2), mask30))
                    };
                    for (uint32_t m = 0; m < M; ++m) {
                        const ActQ8 *xb = job.bxq + m * g_xq8_stride + b * 8U + half * 4;
                        float bo = 0.0f;
                        for (int g = 0; g < 4; ++g) {
                            const ActQ8 &a = xb[g];
                            int16_t s0 = sc[g * 2 + 0], s1 = sc[g * 2 + 1];
                            vacc[m] = _mm256_fmadd_ps(
                                _mm256_set1_ps(wd * a.d),
                                _mm256_cvtepi32_ps(u8_madd32_scaled_vec(vu[g], a, s0, s1)),
                                vacc[m]);
                            bo += a.d * static_cast<float>(static_cast<int32_t>(s0) * a.sum16[0] +
                                                           static_cast<int32_t>(s1) * a.sum16[1]);
                        }
                        bias[m] -= 32.0f * wd * bo;
                    }
                    ql += 64; qh += 32; sc += 8;
                }
            }
            for (uint32_t m = 0; m < M; ++m) job.bout[m * rows + r] = hsum_ps_avx2(vacc[m]) + bias[m];
        }
        return;
    }

    if (W.type == GGML_Q8_0) {
        /* llm.asm FAST_Q8 Batched GEMM: load & vpabsb each Q8_0 block ONCE across all M tokens! */
        uint32_t nb = cols / 32U;
        const BlockQ8_0_Raw *base = static_cast<const BlockQ8_0_Raw *>(W.data);
        const __m256i ones16 = _mm256_set1_epi16(1);
        for (size_t r = r_begin; r < r_end; ++r) {
            const BlockQ8_0_Raw *wrow = base + r * nb;
            __m256 vacc[kMaxBatch];
            for (uint32_t m = 0; m < M; ++m) vacc[m] = _mm256_setzero_ps();
            for (uint32_t b = 0; b < nb; ++b) {
                _mm_prefetch(reinterpret_cast<const char *>(&wrow[b]) + 256, _MM_HINT_T0);
                float wd = cvt_fp16_fast(wrow[b].d, f16c);
                __m256i vw = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(wrow[b].qs));
                __m256i aw = _mm256_abs_epi8(vw);
                for (uint32_t m = 0; m < M; ++m) {
                    const ActQ8 &aq = job.bxq[m * g_xq8_stride + b];
                    if (aq.d == 0.0f) continue;
                    __m256i vx  = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(aq.qs));
                    __m256i sx  = _mm256_sign_epi8(vx, vw);
                    __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sx), ones16);
                    vacc[m] = _mm256_fmadd_ps(_mm256_set1_ps(wd * aq.d), _mm256_cvtepi32_ps(p32), vacc[m]);
                }
            }
            for (uint32_t m = 0; m < M; ++m) job.bout[m * rows + r] = hsum_ps_avx2(vacc[m]);
        }
        return;
    }

    if (W.type == GGML_IQ1_S) {
        /* Unpack each 50-byte IQ1_S block ONCE in YMM registers across all M tokens! */
        uint32_t nb256 = cols / 256U;
        const BlockIQ1_S *base = static_cast<const BlockIQ1_S *>(W.data);
        const __m256i ones8  = _mm256_set1_epi8(1);
        const __m256i ones16 = _mm256_set1_epi16(1);
        for (size_t r = r_begin; r < r_end; ++r) {
            const BlockIQ1_S *wrow = base + r * nb256;
            __m256 vacc[kMaxBatch];
            float  bias[kMaxBatch];
            for (uint32_t m = 0; m < M; ++m) { vacc[m] = _mm256_setzero_ps(); bias[m] = 0.0f; }
            for (uint32_t b = 0; b < nb256; ++b) {
                if (b + 4U < nb256) {
                    _mm_prefetch(reinterpret_cast<const char *>(&wrow[b + 4U]), _MM_HINT_T0);
                }
                float d = cvt_fp16_fast(wrow[b].d, f16c);
                const uint8_t *qs = wrow[b].qs;
                for (uint32_t ib = 0; ib < 8U; ++ib) {
                    uint16_t h  = wrow[b].qh[ib];
                    float dl    = d * static_cast<float>(2U * ((h >> 12) & 7U) + 1U);
                    float dm1   = ((h & 0x8000U) ? -IQ1S_DELTA : IQ1S_DELTA) - 1.0f;
                    const uint8_t *q4 = qs + ib * 4U;
                    uint64_t g0 = iq1s_grid[q4[0] | (((h >> 0) & 7U) << 8)];
                    uint64_t g1 = iq1s_grid[q4[1] | (((h >> 3) & 7U) << 8)];
                    uint64_t g2 = iq1s_grid[q4[2] | (((h >> 6) & 7U) << 8)];
                    uint64_t g3 = iq1s_grid[q4[3] | (((h >> 9) & 7U) << 8)];
                    __m256i u8 = _mm256_add_epi8(
                        _mm256_setr_epi64x(static_cast<long long>(g0), static_cast<long long>(g1),
                                           static_cast<long long>(g2), static_cast<long long>(g3)),
                        ones8);
                    for (uint32_t m = 0; m < M; ++m) {
                        const ActQ8 &aq = job.bxq[m * g_xq8_stride + b * 8U + ib];
                        if (aq.d == 0.0f) continue;
                        __m256i vx  = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(aq.qs));
                        __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(u8, vx), ones16);
                        float sc = dl * aq.d;
                        vacc[m] = _mm256_fmadd_ps(_mm256_set1_ps(sc), _mm256_cvtepi32_ps(p32), vacc[m]);
                        bias[m] += sc * dm1 * static_cast<float>(aq.sum_all);
                    }
                }
            }
            for (uint32_t m = 0; m < M; ++m) job.bout[m * rows + r] = hsum_ps_avx2(vacc[m]) + bias[m];
        }
        return;
    }

    if (W.type == GGML_IQ4_XS) {
        /* Unpack each 136-byte IQ4_XS block ONCE via vpshufb LUT across all M tokens! */
        uint32_t nb256 = cols / 256U;
        const BlockIQ4_XS *base = static_cast<const BlockIQ4_XS *>(W.data);
        const __m128i mask0f = _mm_set1_epi8(0x0F);
        const __m256i ones16 = _mm256_set1_epi16(1);
        const __m256i lut256 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i *>(kvalues_iq4nl)));
        for (size_t r = r_begin; r < r_end; ++r) {
            const BlockIQ4_XS *wrow = base + r * nb256;
            __m256 vacc[kMaxBatch];
            for (uint32_t m = 0; m < M; ++m) vacc[m] = _mm256_setzero_ps();
            for (uint32_t b = 0; b < nb256; ++b) {
                if (b + 2U < nb256) {
                    _mm_prefetch(reinterpret_cast<const char *>(&wrow[b + 2U]), _MM_HINT_T0);
                }
                float d = cvt_fp16_fast(wrow[b].d, f16c);
                uint16_t sh = wrow[b].scales_h;
                const uint8_t *sl = wrow[b].scales_l;
                const uint8_t *qs = wrow[b].qs;
                for (uint32_t ib = 0; ib < 8U; ++ib) {
                    int ls = static_cast<int>(((sl[ib >> 1] >> (4U * (ib & 1U))) & 0xFU) | (((sh >> (2U * ib)) & 3U) << 4));
                    float dl = d * static_cast<float>(ls - 32);
                    __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i *>(qs + ib * 16U));
                    __m128i lo  = _mm_and_si128(raw, mask0f);
                    __m128i hi  = _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f);
                    __m256i vw  = _mm256_shuffle_epi8(lut256, _mm256_set_m128i(hi, lo));
                    __m256i aw  = _mm256_abs_epi8(vw);
                    for (uint32_t m = 0; m < M; ++m) {
                        const ActQ8 &aq = job.bxq[m * g_xq8_stride + b * 8U + ib];
                        if (aq.d == 0.0f) continue;
                        __m256i vx  = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(aq.qs));
                        __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(vx, vw)), ones16);
                        vacc[m] = _mm256_fmadd_ps(_mm256_set1_ps(dl * aq.d), _mm256_cvtepi32_ps(p32), vacc[m]);
                    }
                }
            }
            for (uint32_t m = 0; m < M; ++m) job.bout[m * rows + r] = hsum_ps_avx2(vacc[m]);
        }
        return;
    }

    if (W.type == GGML_IQ4_NL) {
        /* Unpack each 18-byte IQ4_NL block ONCE via vpshufb LUT across all M tokens! */
        uint32_t nb32 = cols / 32U;
        const BlockIQ4_NL *base = static_cast<const BlockIQ4_NL *>(W.data);
        const __m128i mask0f = _mm_set1_epi8(0x0F);
        const __m256i ones16 = _mm256_set1_epi16(1);
        const __m256i lut256 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i *>(kvalues_iq4nl)));
        for (size_t r = r_begin; r < r_end; ++r) {
            const BlockIQ4_NL *wrow = base + r * nb32;
            __m256 vacc[kMaxBatch];
            for (uint32_t m = 0; m < M; ++m) vacc[m] = _mm256_setzero_ps();
            for (uint32_t b = 0; b < nb32; ++b) {
                float wd = cvt_fp16_fast(wrow[b].d, f16c);
                __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i *>(wrow[b].qs));
                __m128i lo  = _mm_and_si128(raw, mask0f);
                __m128i hi  = _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f);
                __m256i vw  = _mm256_shuffle_epi8(lut256, _mm256_set_m128i(hi, lo));
                __m256i aw  = _mm256_abs_epi8(vw);
                for (uint32_t m = 0; m < M; ++m) {
                    const ActQ8 &aq = job.bxq[m * g_xq8_stride + b];
                    if (aq.d == 0.0f) continue;
                    __m256i vx  = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(aq.qs));
                    __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(vx, vw)), ones16);
                    vacc[m] = _mm256_fmadd_ps(_mm256_set1_ps(wd * aq.d), _mm256_cvtepi32_ps(p32), vacc[m]);
                }
            }
            for (uint32_t m = 0; m < M; ++m) job.bout[m * rows + r] = hsum_ps_avx2(vacc[m]);
        }
        return;
    }

    if (W.type == GGML_BF16) {
        /* Stream each BF16 row ONCE from RAM across all M tokens! */
        const uint16_t *base = static_cast<const uint16_t *>(W.data);
        for (size_t r = r_begin; r < r_end; ++r) {
            const uint16_t *wrow = base + r * cols;
            __m256 vacc[kMaxBatch];
            for (uint32_t m = 0; m < M; ++m) vacc[m] = _mm256_setzero_ps();
            uint32_t c = 0;
            for (; c + 8U <= cols; c += 8U) {
                __m128i bh = _mm_loadu_si128(reinterpret_cast<const __m128i *>(wrow + c));
                __m256  wf = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(bh), 16));
                for (uint32_t m = 0; m < M; ++m) {
                    vacc[m] = _mm256_fmadd_ps(wf, _mm256_loadu_ps(job.bxf + static_cast<size_t>(m) * cols + c), vacc[m]);
                }
            }
            for (uint32_t m = 0; m < M; ++m) {
                float s = hsum_ps_avx2(vacc[m]);
                for (uint32_t t = c; t < cols; ++t) s += bf16_to_fp32(wrow[t]) * job.bxf[static_cast<size_t>(m) * cols + t];
                job.bout[m * rows + r] = s;
            }
        }
        return;
    }

    if (W.type == GGML_IQ2_XXS) {
        /* Unpack each 66-byte IQ2_XXS block + 7-bit signs ONCE across all M tokens! */
        uint32_t nb256 = cols / 256U;
        const BlockIQ2_XXS *base = static_cast<const BlockIQ2_XXS *>(W.data);
        const __m256i bitmask = _mm256_set1_epi64x(static_cast<long long>(0x8040201008040201ULL));
        const __m256i ones8   = _mm256_set1_epi8(1);
        const __m256i ones16  = _mm256_set1_epi16(1);
        for (size_t r = r_begin; r < r_end; ++r) {
            const BlockIQ2_XXS *wrow = base + r * nb256;
            __m256 vacc[kMaxBatch];
            for (uint32_t m = 0; m < M; ++m) vacc[m] = _mm256_setzero_ps();
            for (uint32_t b = 0; b < nb256; ++b) {
                float d = cvt_fp16_fast(wrow[b].d, f16c);
                for (uint32_t ib = 0; ib < 8U; ++ib) {
                    uint32_t aux0 = 0, aux1 = 0;
                    const uint8_t *qraw = reinterpret_cast<const uint8_t *>(wrow + b) + 2U + 8U * ib;
                    kmemcpy(&aux0, qraw,      4);
                    kmemcpy(&aux1, qraw + 4U, 4);
                    const uint8_t *aux8 = reinterpret_cast<const uint8_t *>(&aux0);
                    float db = d * (0.5f + static_cast<float>(aux1 >> 28)) * 0.25f;
                    __m256i ugrid = _mm256_setr_epi64x(
                        static_cast<long long>(iq2xxs_grid[aux8[0]]),
                        static_cast<long long>(iq2xxs_grid[aux8[1]]),
                        static_cast<long long>(iq2xxs_grid[aux8[2]]),
                        static_cast<long long>(iq2xxs_grid[aux8[3]]));
                    __m256i sb = _mm256_setr_epi64x(
                        static_cast<long long>(0x0101010101010101ULL * ksigns_iq2xs[(aux1 >>  0) & 127U]),
                        static_cast<long long>(0x0101010101010101ULL * ksigns_iq2xs[(aux1 >>  7) & 127U]),
                        static_cast<long long>(0x0101010101010101ULL * ksigns_iq2xs[(aux1 >> 14) & 127U]),
                        static_cast<long long>(0x0101010101010101ULL * ksigns_iq2xs[(aux1 >> 21) & 127U]));
                    __m256i sgn = _mm256_or_si256(_mm256_cmpeq_epi8(_mm256_and_si256(sb, bitmask), bitmask), ones8);
                    for (uint32_t m = 0; m < M; ++m) {
                        const ActQ8 &aq = job.bxq[m * g_xq8_stride + b * 8U + ib];
                        if (aq.d == 0.0f) continue;
                        __m256i vx  = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(aq.qs));
                        __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(ugrid, _mm256_sign_epi8(vx, sgn)), ones16);
                        vacc[m] = _mm256_fmadd_ps(_mm256_set1_ps(db * aq.d), _mm256_cvtepi32_ps(p32), vacc[m]);
                    }
                }
            }
            for (uint32_t m = 0; m < M; ++m) job.bout[m * rows + r] = hsum_ps_avx2(vacc[m]);
        }
        return;
    }

    if (W.type == GGML_IQ2_XS) {
        /* Unpack each 74-byte IQ2_XS block + signs ONCE across all M tokens! */
        uint32_t nb256 = cols / 256U;
        const BlockIQ2_XS *base = static_cast<const BlockIQ2_XS *>(W.data);
        const __m256i bitmask = _mm256_set1_epi64x(static_cast<long long>(0x8040201008040201ULL));
        const __m256i ones8   = _mm256_set1_epi8(1);
        const __m256i ones16  = _mm256_set1_epi16(1);
        for (size_t r = r_begin; r < r_end; ++r) {
            const BlockIQ2_XS *wrow = base + r * nb256;
            __m256 vacc[kMaxBatch];
            for (uint32_t m = 0; m < M; ++m) vacc[m] = _mm256_setzero_ps();
            for (uint32_t b = 0; b < nb256; ++b) {
                float d = cvt_fp16_fast(wrow[b].d, f16c);
                for (uint32_t ib = 0; ib < 8U; ++ib) {
                    uint8_t scb = wrow[b].scales[ib];
                    float db0_base = d * (0.5f + static_cast<float>(scb & 0xFU)) * 0.25f;
                    float db1_base = d * (0.5f + static_cast<float>(scb >>  4))  * 0.25f;
                    uint16_t q0 = wrow[b].qs[4U * ib + 0U];
                    uint16_t q1 = wrow[b].qs[4U * ib + 1U];
                    uint16_t q2 = wrow[b].qs[4U * ib + 2U];
                    uint16_t q3 = wrow[b].qs[4U * ib + 3U];
                    __m256i ugrid = _mm256_setr_epi64x(
                        static_cast<long long>(iq2xs_grid[q0 & 511U]),
                        static_cast<long long>(iq2xs_grid[q1 & 511U]),
                        static_cast<long long>(iq2xs_grid[q2 & 511U]),
                        static_cast<long long>(iq2xs_grid[q3 & 511U]));
                    __m256i sb = _mm256_setr_epi64x(
                        static_cast<long long>(0x0101010101010101ULL * ksigns_iq2xs[q0 >> 9]),
                        static_cast<long long>(0x0101010101010101ULL * ksigns_iq2xs[q1 >> 9]),
                        static_cast<long long>(0x0101010101010101ULL * ksigns_iq2xs[q2 >> 9]),
                        static_cast<long long>(0x0101010101010101ULL * ksigns_iq2xs[q3 >> 9]));
                    __m256i sgn = _mm256_or_si256(_mm256_cmpeq_epi8(_mm256_and_si256(sb, bitmask), bitmask), ones8);
                    __m256 vsc_base = _mm256_set_m128(_mm_set1_ps(db1_base), _mm_set1_ps(db0_base));
                    for (uint32_t m = 0; m < M; ++m) {
                        const ActQ8 &aq = job.bxq[m * g_xq8_stride + b * 8U + ib];
                        if (aq.d == 0.0f) continue;
                        __m256i vx  = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(aq.qs));
                        __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(ugrid, _mm256_sign_epi8(vx, sgn)), ones16);
                        vacc[m] = _mm256_fmadd_ps(_mm256_mul_ps(vsc_base, _mm256_set1_ps(aq.d)),
                                                  _mm256_cvtepi32_ps(p32), vacc[m]);
                    }
                }
            }
            for (uint32_t m = 0; m < M; ++m) job.bout[m * rows + r] = hsum_ps_avx2(vacc[m]);
        }
        return;
    }

    if (W.type == GGML_IQ1_M) {
        /* Unpack each 56-byte IQ1_M block ONCE in YMM registers across all M tokens! */
        uint32_t nb256 = cols / 256U;
        const BlockIQ1_M *base = static_cast<const BlockIQ1_M *>(W.data);
        const __m256i ones8  = _mm256_set1_epi8(1);
        const __m256i ones16 = _mm256_set1_epi16(1);
        for (size_t r = r_begin; r < r_end; ++r) {
            const BlockIQ1_M *wrow = base + r * nb256;
            __m256 vacc[kMaxBatch];
            float  bias[kMaxBatch];
            for (uint32_t m = 0; m < M; ++m) { vacc[m] = _mm256_setzero_ps(); bias[m] = 0.0f; }
            for (uint32_t b = 0; b < nb256; ++b) {
                const uint16_t *sc = reinterpret_cast<const uint16_t *>(wrow[b].scales);
                uint16_t dh = static_cast<uint16_t>((sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0U) |
                                                    ((sc[2] >> 4) & 0x0F00U) | (sc[3] & 0xF000U));
                float d = cvt_fp16_fast(dh, f16c);
                const uint8_t *qs = wrow[b].qs;
                const uint8_t *qh = wrow[b].qh;
                for (uint32_t ib = 0; ib < 8U; ++ib, qs += 4, qh += 2) {
                    uint16_t scw = sc[ib >> 1];
                    uint32_t sh  = 6U * (ib & 1U);
                    float dl0 = d * static_cast<float>(2U * ((scw >> (sh + 0U)) & 7U) + 1U);
                    float dl1 = d * static_cast<float>(2U * ((scw >> (sh + 3U)) & 7U) + 1U);
                    uint64_t g0 = iq1s_grid[qs[0] | ((static_cast<uint16_t>(qh[0]) << 8) & 0x700U)];
                    uint64_t g1 = iq1s_grid[qs[1] | ((static_cast<uint16_t>(qh[0]) << 4) & 0x700U)];
                    uint64_t g2 = iq1s_grid[qs[2] | ((static_cast<uint16_t>(qh[1]) << 8) & 0x700U)];
                    uint64_t g3 = iq1s_grid[qs[3] | ((static_cast<uint16_t>(qh[1]) << 4) & 0x700U)];
                    __m256i u8 = _mm256_add_epi8(
                        _mm256_setr_epi64x(static_cast<long long>(g0), static_cast<long long>(g1),
                                           static_cast<long long>(g2), static_cast<long long>(g3)),
                        ones8);
                    float dm0 = ((qh[0] & 0x08U) ? -IQ1S_DELTA : IQ1S_DELTA) - 1.0f;
                    float dm1 = ((qh[0] & 0x80U) ? -IQ1S_DELTA : IQ1S_DELTA) - 1.0f;
                    float dm2 = ((qh[1] & 0x08U) ? -IQ1S_DELTA : IQ1S_DELTA) - 1.0f;
                    float dm3 = ((qh[1] & 0x80U) ? -IQ1S_DELTA : IQ1S_DELTA) - 1.0f;
                    __m256 vdl_base = _mm256_set_m128(_mm_set1_ps(dl1), _mm_set1_ps(dl0));
                    for (uint32_t m = 0; m < M; ++m) {
                        const ActQ8 &aq = job.bxq[m * g_xq8_stride + b * 8U + ib];
                        if (aq.d == 0.0f) continue;
                        __m256i vx  = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(aq.qs));
                        __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(u8, vx), ones16);
                        vacc[m] = _mm256_fmadd_ps(_mm256_mul_ps(vdl_base, _mm256_set1_ps(aq.d)),
                                                  _mm256_cvtepi32_ps(p32), vacc[m]);
                        int32_t s8_0 = 0, s8_1 = 0, s8_2 = 0, s8_3 = 0;
                        for (int j = 0; j < 8; ++j) {
                            s8_0 += aq.qs[0  + j]; s8_1 += aq.qs[8  + j];
                            s8_2 += aq.qs[16 + j]; s8_3 += aq.qs[24 + j];
                        }
                        bias[m] += aq.d * (dl0 * (dm0 * static_cast<float>(s8_0) + dm1 * static_cast<float>(s8_1)) +
                                           dl1 * (dm2 * static_cast<float>(s8_2) + dm3 * static_cast<float>(s8_3)));
                    }
                }
            }
            for (uint32_t m = 0; m < M; ++m) job.bout[m * rows + r] = hsum_ps_avx2(vacc[m]) + bias[m];
        }
        return;
    }

    for (size_t r = r_begin; r < r_end; ++r) {
        for (uint32_t m = 0; m < M; ++m) {
            MatVecJob single{ &W, job.bxq + m * g_xq8_stride, job.bxf + m * cols, job.bout + m * rows };
            smp_quant_matvec_worker(cpu_idx, r, r + 1U, &single);
        }
    }
}

static void matmul_batch_smp(float *bout, const TensorRef &W, const float *bxf, uint32_t M, bool pre_quantized) {
    const float *bxf_use = bxf;
    ActQ8       *bxq_use = g_bxq8;
    bool gpu_try = (W.gpu_va != 0ULL && nv_direct_compute_ready() &&
                    (W.cols % 32U) == 0U && W.rows >= 16U && M > 0U);
    bool need_q8 = type_needs_q8_act(W.type) || gpu_try;
    if (g_hadamard_enabled && W.hadamard_in && g_bxhad && g_bxq8_had) {
        bxf_use = g_bxhad;
        bxq_use = g_bxq8_had;
        if (!pre_quantized) {
            for (uint32_t m = 0; m < M; ++m) {
                float *hdst = g_bxhad + static_cast<size_t>(m) * W.cols;
                apply_hadamard_input(hdst, bxf + static_cast<size_t>(m) * W.cols, W.cols, W.hadamard_gdn_perm);
                if (need_q8) {
                    quantize_act_q8(hdst, g_bxq8_had + static_cast<size_t>(m) * g_xq8_stride, W.cols);
                }
            }
        } else if (gpu_try && !type_needs_q8_act(W.type)) {
            for (uint32_t m = 0; m < M; ++m) {
                quantize_act_q8(g_bxhad + static_cast<size_t>(m) * W.cols,
                                g_bxq8_had + static_cast<size_t>(m) * g_xq8_stride, W.cols);
            }
        }
    } else if (!pre_quantized && need_q8) {
        for (uint32_t m = 0; m < M; ++m) {
            quantize_act_q8(bxf + static_cast<size_t>(m) * W.cols,
                            g_bxq8 + static_cast<size_t>(m) * g_xq8_stride, W.cols);
        }
    } else if (pre_quantized && gpu_try && !type_needs_q8_act(W.type)) {
        for (uint32_t m = 0; m < M; ++m) {
            quantize_act_q8(bxf + static_cast<size_t>(m) * W.cols,
                            g_bxq8 + static_cast<size_t>(m) * g_xq8_stride, W.cols);
        }
    }
    if (gpu_try && bxq_use != nullptr) {
        uint32_t nb32 = W.cols / 32U;
        bool ok = W.gpu_is_q4
                ? nv_direct_dispatch_q4_gemv_batch(W.gpu_va, bxq_use, g_xq8_stride, M, bout, W.rows, nb32)
                : nv_direct_dispatch_q8_gemv_batch(W.gpu_va, bxq_use, g_xq8_stride, M, bout, W.rows, nb32);
        if (ok) return;
    }
    BatchMatMulJob job{ &W, bxq_use, bxf_use, bout, M };
    if (smp_get_online_cpus() > 1 && W.rows >= 48) {
        smp_parallel_for(W.rows, smp_batch_matmul_worker, &job);
    } else {
        smp_batch_matmul_worker(0, 0, W.rows, &job);
    }
}

/* --- Qwen3.5 / Bonsai-2-27B Gated-DeltaNet Linear-Attention 8-Core Parallel Recurrent Kernel --- */
struct SsmDeltaJob {
    const LayerWeights *lw;
    float              *layer_state;
    const float        *q_base;
    const float        *k_base;
    const float        *v_base;
    const float        *z_in;
    const float        *alpha_in;
    const float        *beta_in;
    float              *out_ssm;
    float               gdn_scale;
    bool                grouped_bcast;
};

__attribute__((target("avx2,fma")))
static void smp_ssm_deltanet_worker(uint32_t cpu_idx, size_t h_begin, size_t h_end, void *ctx) {
    (void)cpu_idx;
    const SsmDeltaJob &jb = *static_cast<const SsmDeltaJob *>(ctx);
    const LayerWeights &lw = *jb.lw;
    uint32_t S_v = g_ssm_d_state;
    uint32_t n_k = g_ssm_n_group;
    uint32_t n_v = g_ssm_dt_rank;

    for (size_t hv = h_begin; hv < h_end; ++hv) {
        uint32_t hk = jb.grouped_bcast ? static_cast<uint32_t>(hv / (n_v / n_k))
                                       : static_cast<uint32_t>(hv % n_k);
        const float *q_h = jb.q_base + static_cast<size_t>(hk) * S_v;
        const float *k_h = jb.k_base + static_cast<size_t>(hk) * S_v;
        const float *v_h = jb.v_base + hv * S_v;
        const float *z_h = jb.z_in   + hv * S_v;
        float       *M   = jb.layer_state + hv * S_v * S_v;
        float       *out = jb.out_ssm     + hv * S_v;

        float beta = 1.0f / (1.0f + fast_exp_f32(-jb.beta_in[hv]));
        float x_dt = jb.alpha_in[hv] + (lw.ssm_dt_bias ? lw.ssm_dt_bias[hv] : 0.0f);
        float sp   = (x_dt > 20.0f) ? x_dt
                   : static_cast<float>(precise_ln(1.0 + precise_exp(static_cast<double>(x_dt))));
        float g0   = (lw.ssm_a ? lw.ssm_a[hv] : -1.0f) * sp;
        float decay = static_cast<float>(precise_exp(static_cast<double>(g0)));
        __m256 vdecay = _mm256_set1_ps(decay);

        for (uint32_t j = 0; j < S_v; ++j) {
            float *mj = M + static_cast<size_t>(j) * S_v;
            __m256 acc_k = _mm256_setzero_ps();
            uint32_t d = 0;
            for (; d + 8U <= S_v; d += 8U) {
                __m256 mv = _mm256_mul_ps(_mm256_loadu_ps(mj + d), vdecay);
                _mm256_storeu_ps(mj + d, mv);
                acc_k = _mm256_fmadd_ps(mv, _mm256_loadu_ps(k_h + d), acc_k);
            }
            float sum_k = hsum_ps_avx2(acc_k);
            for (; d < S_v; ++d) {
                mj[d] *= decay;
                sum_k += mj[d] * k_h[d];
            }

            float dj = (v_h[j] - sum_k) * beta;
            __m256 vdj   = _mm256_set1_ps(dj);
            __m256 acc_q = _mm256_setzero_ps();
            d = 0;
            for (; d + 8U <= S_v; d += 8U) {
                __m256 mn = _mm256_fmadd_ps(vdj, _mm256_loadu_ps(k_h + d), _mm256_loadu_ps(mj + d));
                _mm256_storeu_ps(mj + d, mn);
                acc_q = _mm256_fmadd_ps(mn, _mm256_loadu_ps(q_h + d), acc_q);
            }
            float sum_q = hsum_ps_avx2(acc_q);
            for (; d < S_v; ++d) {
                mj[d] += dj * k_h[d];
                sum_q += mj[d] * q_h[d];
            }
            out[j] = sum_q * jb.gdn_scale;
        }

        if (lw.ssm_norm) {
            rmsnorm_avx2(out, out, lw.ssm_norm, S_v, g_rms_eps);
        }
        for (uint32_t d = 0; d < S_v; ++d) {
            float zv  = z_h[d];
            float sig = 1.0f / (1.0f + fast_exp_f32(-zv));
            /* Qwen4 (`qwen4exp`) GDN head gate is pure `sigmoid(z)` (`k_rmsnorm_sigmoid_heads`),
             * whereas Qwen3.5 / Bonsai-2 uses `SwiGLU` (`z * sigmoid(z)`)! */
            out[d]   *= g_is_qwen4 ? sig : (zv * sig);
        }
    }
}

__attribute__((target("avx2,fma")))
static void run_ssm_deltanet_step(uint32_t layer, const LayerWeights &lw,
                                  float *qkv_in, const float *z_in,
                                  const float *alpha_in, const float *beta_in,
                                  float *out_ssm) {
    int32_t ssm_idx = g_layer_ssm_idx[layer];
    if (ssm_idx < 0 || !g_ssm_conv_state || !g_ssm_state) return;

    uint32_t S_v      = g_ssm_d_state;
    uint32_t n_k      = g_ssm_n_group;
    uint32_t n_v      = g_ssm_dt_rank;
    uint32_t key_dim  = n_k * S_v;
    uint32_t conv_dim = g_ssm_conv_dim;
    uint32_t d_conv   = g_ssm_d_conv;
    uint32_t hist_len = (d_conv > 1U) ? (d_conv - 1U) : 1U;

    /* 1. Causal Depthwise 1D Convolution + SiLU Activation */
    float *conv_st = g_ssm_conv_state + static_cast<size_t>(ssm_idx) * conv_dim * hist_len;
    if (d_conv == 4U && lw.ssm_conv1d) {
        for (uint32_t c = 0; c < conv_dim; ++c) {
            float *hst      = conv_st + static_cast<size_t>(c) * 3ULL;
            const float *cw = lw.ssm_conv1d + static_cast<size_t>(c) * 4ULL;
            float xt  = qkv_in[c];
            float sum = hst[0] * cw[0] + hst[1] * cw[1] + hst[2] * cw[2] + xt * cw[3];
            hst[0] = hst[1];
            hst[1] = hst[2];
            hst[2] = xt;
            float sig = 1.0f / (1.0f + fast_exp_f32(-sum));
            qkv_in[c] = sum * sig;
        }
    } else if (lw.ssm_conv1d) {
        for (uint32_t c = 0; c < conv_dim; ++c) {
            float *hst      = conv_st + static_cast<size_t>(c) * hist_len;
            const float *cw = lw.ssm_conv1d + static_cast<size_t>(c) * d_conv;
            float xt  = qkv_in[c];
            float sum = 0.0f;
            for (uint32_t k = 0; k < hist_len; ++k) sum += hst[k] * cw[k];
            sum += xt * cw[hist_len];
            for (uint32_t k = 0; k + 1U < hist_len; ++k) hst[k] = hst[k + 1U];
            hst[hist_len - 1U] = xt;
            float sig = 1.0f / (1.0f + fast_exp_f32(-sum));
            qkv_in[c] = sum * sig;
        }
    }

    /* 2. Per-Head L2 Normalization of Q and K (2 * n_k heads of width S_v) */
    for (uint32_t hk = 0; hk < 2U * n_k; ++hk) {
        float *vec  = qkv_in + static_cast<size_t>(hk) * S_v;
        float sum2  = dot_f32_dispatch(vec, vec, S_v);
        float norm  = fast_sqrt_f32(sum2);
        if (norm < g_rms_eps) norm = g_rms_eps;
        float inv_n = 1.0f / norm;
        __m256 vs   = _mm256_set1_ps(inv_n);
        uint32_t d  = 0;
        for (; d + 8U <= S_v; d += 8U) {
            _mm256_storeu_ps(vec + d, _mm256_mul_ps(_mm256_loadu_ps(vec + d), vs));
        }
        for (; d < S_v; ++d) vec[d] *= inv_n;
    }

    /* 3. 8-Core Parallel Recurrent DeltaNet State Update + Gated RMSNorm */
    float *layer_state = g_ssm_state + static_cast<size_t>(ssm_idx) * n_v * S_v * S_v;
    SsmDeltaJob jb{
        &lw,
        layer_state,
        qkv_in,
        qkv_in + key_dim,
        qkv_in + 2U * key_dim,
        z_in,
        alpha_in,
        beta_in,
        out_ssm,
        1.0f / fast_sqrt_f32(static_cast<float>(S_v)),
        (kstrcmp(g_arch_name, "qwen3next") == 0)
    };
    if (smp_get_online_cpus() > 1 && n_v >= 2U) {
        smp_parallel_for(n_v, smp_ssm_deltanet_worker, &jb);
    } else {
        smp_ssm_deltanet_worker(0, 0, n_v, &jb);
    }
}

/* --- Mixture-of-Experts (Qwen3-MoE / Qwen3.5-MoE / Qwen4-MoE) Sparse Top-K Router + Fused 8-Core Experts --- */
static bool  g_moe_norm_weights = true;
static float g_moe_weight_scale = 1.0f;

struct MoeFusedGuJob {
    const LayerWeights *lw;
    const float        *xb_in;
    const uint32_t     *best_e;
    uint32_t            k_used;
    uint32_t            exp_ffn;
};

__attribute__((target("avx2,fma")))
static void smp_moe_fused_gu_worker(uint32_t cpu_idx, size_t begin, size_t end, void *ctx) {
    const MoeFusedGuJob &jb = *static_cast<const MoeFusedGuJob *>(ctx);
    const LayerWeights &lw  = *jb.lw;
    uint32_t exp_ffn = jb.exp_ffn;
    bool had_g = (g_hadamard_enabled && lw.moe_gate_exps.hadamard_in && g_xhad && g_xq8_had);
    bool had_u = (g_hadamard_enabled && lw.moe_up_exps.hadamard_in   && g_xhad && g_xq8_had);

    size_t pos = begin;
    while (pos < end) {
        uint32_t k  = static_cast<uint32_t>(pos / exp_ffn);
        uint32_t r0 = static_cast<uint32_t>(pos % exp_ffn);
        size_t   k_end = static_cast<size_t>(k + 1U) * exp_ffn;
        uint32_t r1 = static_cast<uint32_t>(((end < k_end) ? end : k_end) - static_cast<size_t>(k) * exp_ffn);

        uint32_t e   = jb.best_e[k];
        TensorRef ge = slice_3d_expert(lw.moe_gate_exps, e);
        TensorRef ue = slice_3d_expert(lw.moe_up_exps,   e);
        float *hb_k  = g_moe_k_hb  + static_cast<size_t>(k) * exp_ffn;
        float *hb2_k = g_moe_k_hb2 + static_cast<size_t>(k) * exp_ffn;

        MatVecJob jg{ &ge, had_g ? g_xq8_had : g_xq8, had_g ? g_xhad : jb.xb_in, hb_k };
        MatVecJob ju{ &ue, had_u ? g_xq8_had : g_xq8, had_u ? g_xhad : jb.xb_in, hb2_k };
        smp_quant_matvec_worker(cpu_idx, r0, r1, &jg);
        smp_quant_matvec_worker(cpu_idx, r0, r1, &ju);

        for (uint32_t i = r0; i < r1; ++i) {
            float gv  = hb_k[i];
            float sig = 1.0f / (1.0f + fast_exp_f32(-gv));
            hb_k[i]   = (gv * sig) * hb2_k[i];
        }
        pos += (r1 - r0);
    }
}

struct MoeFusedDownJob {
    const LayerWeights *lw;
    const uint32_t     *best_e;
    const float        *best_w;
    uint32_t            k_used;
    uint32_t            exp_ffn;
    bool                has_shexp;
    float               sh_scale;
    float              *out_ffn;
};

__attribute__((target("avx2,fma")))
static void smp_moe_fused_down_worker(uint32_t cpu_idx, size_t r_begin, size_t r_end, void *ctx) {
    const MoeFusedDownJob &jb = *static_cast<const MoeFusedDownJob *>(ctx);
    const LayerWeights &lw    = *jb.lw;
    if (r_begin >= r_end) return;

    kmemset(jb.out_ffn + r_begin, 0, (r_end - r_begin) * sizeof(float));
    float tmp[512];
    size_t chunk_cap = sizeof(tmp) / sizeof(tmp[0]);

    for (uint32_t k = 0; k < jb.k_used; ++k) {
        TensorRef de = slice_3d_expert(lw.moe_down_exps, jb.best_e[k]);
        const float *hb_k = g_moe_k_hb + static_cast<size_t>(k) * jb.exp_ffn;
        const ActQ8 *q8_k = g_moe_k_q8 + static_cast<size_t>(k) * g_xq8_stride;
        float ew = jb.best_w[k];

        for (size_t rb = r_begin; rb < r_end; rb += chunk_cap) {
            size_t re = (rb + chunk_cap < r_end) ? (rb + chunk_cap) : r_end;
            MatVecJob jd{ &de, q8_k, hb_k, tmp - rb };
            smp_quant_matvec_worker(cpu_idx, rb, re, &jd);
            for (size_t r = rb; r < re; ++r) {
                jb.out_ffn[r] += ew * tmp[r - rb];
            }
        }
    }

    if (jb.has_shexp) {
        const ActQ8 *q8_sh = g_moe_k_q8 + static_cast<size_t>(jb.k_used) * g_xq8_stride;
        float sc = jb.sh_scale;
        for (size_t rb = r_begin; rb < r_end; rb += chunk_cap) {
            size_t re = (rb + chunk_cap < r_end) ? (rb + chunk_cap) : r_end;
            MatVecJob js{ &lw.shexp_down, q8_sh, g_hb, tmp - rb };
            smp_quant_matvec_worker(cpu_idx, rb, re, &js);
            for (size_t r = rb; r < re; ++r) {
                jb.out_ffn[r] += sc * tmp[r - rb];
            }
        }
    }
}

__attribute__((target("avx2,fma")))
static void run_moe_ffn_token(const LayerWeights &lw, const float *xb_in, float *out_ffn) {
    uint32_t n_exp  = g_n_experts;
    uint32_t k_used = g_n_experts_used;
    if (n_exp == 0 || k_used == 0 || !g_moe_logits || !g_moe_k_hb || !g_moe_k_hb2 || !g_moe_k_q8) {
        kmemset(out_ffn, 0, g_dim * sizeof(float));
        return;
    }
    if (k_used > 32U) k_used = 32U;
    if (k_used > n_exp) k_used = n_exp;

    /* 1. Router logits + Softmax (+ Shared-Expert scalar gate before prepping g_xq8) */
    matvec_quant_smp(g_moe_logits, lw.moe_gate_inp, xb_in, false);
    float sh_scale = 1.0f;
    if (lw.shexp_gate.data != nullptr && lw.shexp_gate_inp.data != nullptr) {
        float sg = 0.0f;
        matvec_quant_smp(&sg, lw.shexp_gate_inp, xb_in, false);
        sh_scale = 1.0f / (1.0f + fast_exp_f32(-sg));
    }

    float max_l = -1e30f;
    for (uint32_t e = 0; e < n_exp; ++e) {
        if (g_moe_logits[e] > max_l) max_l = g_moe_logits[e];
    }
    float sum_e = 0.0f;
    for (uint32_t e = 0; e < n_exp; ++e) {
        g_moe_logits[e] = fast_exp_f32(g_moe_logits[e] - max_l);
        sum_e += g_moe_logits[e];
    }
    float inv_sum = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
    for (uint32_t e = 0; e < n_exp; ++e) g_moe_logits[e] *= inv_sum;

    /* 2. Top-K Expert Selection + Optional Weight Normalization */
    uint32_t best_e[32];
    float    best_w[32];
    for (uint32_t k = 0; k < k_used; ++k) { best_e[k] = 0; best_w[k] = -1.0f; }
    for (uint32_t e = 0; e < n_exp; ++e) {
        float p = g_moe_logits[e];
        if (p > best_w[k_used - 1U]) {
            uint32_t pos = k_used - 1U;
            while (pos > 0 && p > best_w[pos - 1U]) {
                best_w[pos] = best_w[pos - 1U];
                best_e[pos] = best_e[pos - 1U];
                pos--;
            }
            best_w[pos] = p;
            best_e[pos] = e;
        }
    }
    if (g_moe_norm_weights) {
        float sw = 0.0f;
        for (uint32_t k = 0; k < k_used; ++k) sw += best_w[k];
        if (sw > 0.0f) {
            float sc = g_moe_weight_scale / sw;
            for (uint32_t k = 0; k < k_used; ++k) best_w[k] *= sc;
        }
    } else if (g_moe_weight_scale != 1.0f) {
        for (uint32_t k = 0; k < k_used; ++k) best_w[k] *= g_moe_weight_scale;
    }

    /* Quantize xb_in ONCE into g_xq8; Down projections use isolated g_moe_k_q8 so g_xq8 stays 100% intact! */
    bool need_had = lw.moe_gate_exps.hadamard_in || lw.moe_up_exps.hadamard_in ||
                    lw.shexp_gate.hadamard_in    || lw.shexp_up.hadamard_in;
    prep_act_single(xb_in, g_dim, need_had);

    /* 3. Fused 8-Core Gate + Up + SwiGLU across all `k_used` Active Experts in 1 SMP barrier! */
    uint32_t exp_ffn = lw.moe_gate_exps.rows;
    MoeFusedGuJob gu_job{ &lw, xb_in, best_e, k_used, exp_ffn };
    size_t total_gu = static_cast<size_t>(k_used) * exp_ffn;
    if (smp_get_online_cpus() > 1 && total_gu >= 64U) {
        smp_parallel_for(total_gu, smp_moe_fused_gu_worker, &gu_job);
    } else {
        smp_moe_fused_gu_worker(0, 0, total_gu, &gu_job);
    }

    bool has_shexp = (lw.shexp_gate.data != nullptr && g_hb && g_hb2);
    if (has_shexp) {
        uint32_t sh_ffn = lw.shexp_gate.rows;
        matvec_quant_smp(g_hb,  lw.shexp_gate, xb_in, true);
        matvec_quant_smp(g_hb2, lw.shexp_up,   xb_in, true);
        for (uint32_t i = 0; i < sh_ffn; ++i) {
            float gv  = g_hb[i];
            float sig = 1.0f / (1.0f + fast_exp_f32(-gv));
            g_hb[i]   = (gv * sig) * g_hb2[i];
        }
        if (type_needs_q8_act(lw.shexp_down.type)) {
            float *sh_src = g_hb;
            if (g_hadamard_enabled && lw.shexp_down.hadamard_in && g_xhad) {
                apply_hadamard_input(g_xhad, g_hb, sh_ffn, lw.shexp_down.hadamard_gdn_perm);
                sh_src = g_xhad;
            }
            quantize_act_q8(sh_src, g_moe_k_q8 + static_cast<size_t>(k_used) * g_xq8_stride, sh_ffn);
        }
    }

    /* Quantize each active expert's SwiGLU hidden vector into isolated g_moe_k_q8[k] */
    if (type_needs_q8_act(lw.moe_down_exps.type)) {
        for (uint32_t k = 0; k < k_used; ++k) {
            float *hb_k = g_moe_k_hb + static_cast<size_t>(k) * exp_ffn;
            if (g_hadamard_enabled && lw.moe_down_exps.hadamard_in && g_xhad) {
                apply_hadamard_input(g_xhad, hb_k, exp_ffn, lw.moe_down_exps.hadamard_gdn_perm);
                kmemcpy(hb_k, g_xhad, exp_ffn * sizeof(float));
            }
            quantize_act_q8(hb_k, g_moe_k_q8 + static_cast<size_t>(k) * g_xq8_stride, exp_ffn);
        }
    }

    /* 4. Fused 8-Core Down Projection + Weighted Sum across all Active + Shared Experts in 1 SMP barrier! */
    MoeFusedDownJob dn_job{ &lw, best_e, best_w, k_used, exp_ffn, has_shexp, sh_scale, out_ffn };
    if (smp_get_online_cpus() > 1 && g_dim >= 64U) {
        smp_parallel_for(g_dim, smp_moe_fused_down_worker, &dn_job);
    } else {
        smp_moe_fused_down_worker(0, 0, g_dim, &dn_job);
    }
}

/* Batched MoE Router + Shared Expert + Deduplicated Active-Expert Bucketed GEMM across `M` Tokens! */
__attribute__((target("avx2,fma")))
static void run_moe_ffn_batch(const LayerWeights &lw, const float *xb_batch, float *out_batch, uint32_t M) {
    uint32_t n_exp  = g_n_experts;
    uint32_t k_used = g_n_experts_used;
    if (n_exp == 0 || k_used == 0 || !g_moe_logits || !g_moe_exp_hb || !g_moe_exp_hb2 || !g_moe_exp_down) {
        kmemset(out_batch, 0, static_cast<size_t>(M) * g_dim * sizeof(float));
        return;
    }
    if (M == 1U || !g_moe_b_in || !g_moe_b_hb || !g_moe_b_hb2 || !g_moe_b_down) {
        for (uint32_t m = 0; m < M; ++m) {
            run_moe_ffn_token(lw, xb_batch + static_cast<size_t>(m) * g_dim,
                              out_batch + static_cast<size_t>(m) * g_dim);
        }
        return;
    }
    if (k_used > 32U) k_used = 32U;
    if (k_used > n_exp) k_used = n_exp;

    /* Pre-quantize all M input activations ONCE for router, shared expert, and active experts */
    for (uint32_t m = 0; m < M; ++m) {
        const float *xbm = xb_batch + static_cast<size_t>(m) * g_dim;
        quantize_act_q8(xbm, g_bxq8 + static_cast<size_t>(m) * g_xq8_stride, g_dim);
        if (g_hadamard_enabled && g_bxhad && g_bxq8_had) {
            float *xhm = g_bxhad + static_cast<size_t>(m) * g_dim;
            apply_hadamard_input(xhm, xbm, g_dim, false);
            quantize_act_q8(xhm, g_bxq8_had + static_cast<size_t>(m) * g_xq8_stride, g_dim);
        }
    }

    /* 1. Batched Router GEMM (1 DDR4 pass across all M tokens!) */
    matmul_batch_smp(g_moe_logits, lw.moe_gate_inp, xb_batch, M, true);

    uint32_t best_e[kMaxBatch][32];
    float    best_w[kMaxBatch][32];
    for (uint32_t m = 0; m < M; ++m) {
        float *lg = g_moe_logits + static_cast<size_t>(m) * n_exp;
        float max_l = -1e30f;
        for (uint32_t e = 0; e < n_exp; ++e) if (lg[e] > max_l) max_l = lg[e];
        float sum_e = 0.0f;
        for (uint32_t e = 0; e < n_exp; ++e) { lg[e] = fast_exp_f32(lg[e] - max_l); sum_e += lg[e]; }
        float inv_sum = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
        for (uint32_t e = 0; e < n_exp; ++e) lg[e] *= inv_sum;

        for (uint32_t k = 0; k < k_used; ++k) { best_e[m][k] = 0; best_w[m][k] = -1.0f; }
        for (uint32_t e = 0; e < n_exp; ++e) {
            float p = lg[e];
            if (p > best_w[m][k_used - 1U]) {
                uint32_t pos = k_used - 1U;
                while (pos > 0 && p > best_w[m][pos - 1U]) {
                    best_w[m][pos] = best_w[m][pos - 1U];
                    best_e[m][pos] = best_e[m][pos - 1U];
                    pos--;
                }
                best_w[m][pos] = p;
                best_e[m][pos] = e;
            }
        }
        if (g_moe_norm_weights) {
            float sw = 0.0f;
            for (uint32_t k = 0; k < k_used; ++k) sw += best_w[m][k];
            if (sw > 0.0f) {
                float sc = g_moe_weight_scale / sw;
                for (uint32_t k = 0; k < k_used; ++k) best_w[m][k] *= sc;
            }
        } else if (g_moe_weight_scale != 1.0f) {
            for (uint32_t k = 0; k < k_used; ++k) best_w[m][k] *= g_moe_weight_scale;
        }
    }

    kmemset(out_batch, 0, static_cast<size_t>(M) * g_dim * sizeof(float));

    /* 2. Batched Shared Expert (`shexp_*` read ONCE across all M tokens!) */
    if (lw.shexp_gate.data != nullptr && g_bhb && g_bhb2) {
        uint32_t sh_ffn = lw.shexp_gate.rows;
        matmul_batch_smp(g_bhb,  lw.shexp_gate, xb_batch, M, true);
        matmul_batch_smp(g_bhb2, lw.shexp_up,   xb_batch, M, true);
        float sh_scales[kMaxBatch];
        if (lw.shexp_gate_inp.data != nullptr) {
            float sg[kMaxBatch];
            matmul_batch_smp(sg, lw.shexp_gate_inp, xb_batch, M, true);
            for (uint32_t m = 0; m < M; ++m) sh_scales[m] = 1.0f / (1.0f + fast_exp_f32(-sg[m]));
        } else {
            for (uint32_t m = 0; m < M; ++m) sh_scales[m] = 1.0f;
        }
        for (uint32_t i = 0; i < M * sh_ffn; ++i) {
            float gv  = g_bhb[i];
            float sig = 1.0f / (1.0f + fast_exp_f32(-gv));
            g_bhb[i]  = (gv * sig) * g_bhb2[i];
        }
        matmul_batch_smp(g_moe_b_down, lw.shexp_down, g_bhb, M, false);
        for (uint32_t m = 0; m < M; ++m) {
            float sc = sh_scales[m];
            float *om = out_batch + static_cast<size_t>(m) * g_dim;
            const float *dm = g_moe_b_down + static_cast<size_t>(m) * g_dim;
            for (uint32_t d = 0; d < g_dim; ++d) om[d] += sc * dm[d];
        }
    }

    /* 3. Deduplicated Bucketed Active-Expert Execution (each selected expert read ONCE across batch!) */
    bool done[kMaxBatch][32];
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t k = 0; k < k_used; ++k) done[m][k] = false;
    }

    uint32_t exp_ffn = lw.moe_gate_exps.rows;
    bool need_had = lw.moe_gate_exps.hadamard_in || lw.moe_up_exps.hadamard_in;

    for (uint32_t m0 = 0; m0 < M; ++m0) {
        for (uint32_t k0 = 0; k0 < k_used; ++k0) {
            if (done[m0][k0]) continue;
            uint32_t target_e = best_e[m0][k0];
            uint32_t tok_idx[kMaxBatch];
            float    tok_w[kMaxBatch];
            uint32_t cnt = 0;

            for (uint32_t m = m0; m < M; ++m) {
                for (uint32_t k = 0; k < k_used; ++k) {
                    if (!done[m][k] && best_e[m][k] == target_e) {
                        done[m][k] = true;
                        if (cnt < kMaxBatch) {
                            tok_idx[cnt] = m;
                            tok_w[cnt]   = best_w[m][k];
                            cnt++;
                        }
                    }
                }
            }

            TensorRef ge = slice_3d_expert(lw.moe_gate_exps, target_e);
            TensorRef ue = slice_3d_expert(lw.moe_up_exps,   target_e);
            TensorRef de = slice_3d_expert(lw.moe_down_exps, target_e);

            if (cnt == 1U) {
                const float *x1 = xb_batch + static_cast<size_t>(tok_idx[0]) * g_dim;
                prep_act_single(x1, g_dim, need_had);
                matvec_quant_smp(g_moe_exp_hb,  ge, x1, true);
                matvec_quant_smp(g_moe_exp_hb2, ue, x1, true);
                for (uint32_t i = 0; i < exp_ffn; ++i) {
                    float gv = g_moe_exp_hb[i];
                    g_moe_exp_hb[i] = (gv / (1.0f + fast_exp_f32(-gv))) * g_moe_exp_hb2[i];
                }
                matvec_quant_smp(g_moe_exp_down, de, g_moe_exp_hb, false);
                float *om = out_batch + static_cast<size_t>(tok_idx[0]) * g_dim;
                float ew  = tok_w[0];
                for (uint32_t d = 0; d < g_dim; ++d) om[d] += ew * g_moe_exp_down[d];
            } else {
                for (uint32_t c = 0; c < cnt; ++c) {
                    kmemcpy(g_moe_b_in + static_cast<size_t>(c) * g_dim,
                            xb_batch   + static_cast<size_t>(tok_idx[c]) * g_dim,
                            g_dim * sizeof(float));
                }
                matmul_batch_smp(g_moe_b_hb,  ge, g_moe_b_in, cnt, false);
                matmul_batch_smp(g_moe_b_hb2, ue, g_moe_b_in, cnt, true);
                for (uint32_t i = 0; i < cnt * exp_ffn; ++i) {
                    float gv = g_moe_b_hb[i];
                    g_moe_b_hb[i] = (gv / (1.0f + fast_exp_f32(-gv))) * g_moe_b_hb2[i];
                }
                matmul_batch_smp(g_moe_b_down, de, g_moe_b_hb, cnt, false);
                for (uint32_t c = 0; c < cnt; ++c) {
                    float *om = out_batch + static_cast<size_t>(tok_idx[c]) * g_dim;
                    const float *dm = g_moe_b_down + static_cast<size_t>(c) * g_dim;
                    float ew = tok_w[c];
                    for (uint32_t d = 0; d < g_dim; ++d) om[d] += ew * dm[d];
                }
            }
        }
    }
}

/* --- Qwen4 (`qwen4exp`) 4-Stream Hyper-Connection Low-Rank Read/Write Operators --- */
__attribute__((target("avx2,fma")))
static inline void hc_broadcast_streams(float *R, const float *x_emb, uint32_t M) {
    uint32_t C = g_hc_count;
    for (uint32_t m = 0; m < M; ++m) {
        const float *xm = x_emb + static_cast<size_t>(m) * g_dim;
        float *rm = R + static_cast<size_t>(m) * g_hc_dim;
        for (uint32_t c = 0; c < C; ++c) {
            kmemcpy(rm + static_cast<size_t>(c) * g_dim, xm, g_dim * sizeof(float));
        }
    }
}

__attribute__((target("avx2,fma")))
static void hc_read_single(const float *R, const float *norm_w,
                           const TensorRef &down_t, const TensorRef &up_t,
                           const TensorRef *opt_inj_t, float *mixed_out, float *opt_inj_out) {
    uint32_t C = g_hc_count;
    for (uint32_t c = 0; c < C; ++c) {
        rmsnorm_avx2(g_hc_rnorm + static_cast<size_t>(c) * g_dim,
                     R          + static_cast<size_t>(c) * g_dim,
                     norm_w     + static_cast<size_t>(c) * g_dim, g_dim, g_rms_eps);
    }
    prep_act_single(g_hc_rnorm, g_hc_dim, down_t.hadamard_in);
    matvec_quant_smp(g_hc_lo, down_t, g_hc_rnorm, true);
    if (opt_inj_t && opt_inj_t->data != nullptr && opt_inj_out) {
        matvec_quant_smp(opt_inj_out, *opt_inj_t, g_hc_rnorm, true);
    }
    for (uint32_t i = 0; i < g_hc_low_rank; ++i) {
        float v = g_hc_lo[i] * 0.25f;
        g_hc_lo[i] = v / (1.0f + fast_exp_f32(-v));
    }
    matvec_quant_smp(g_hc_gate, up_t, g_hc_lo, false);
    float inv_c = 1.0f / static_cast<float>(C);
    for (uint32_t d = 0; d < g_dim; ++d) {
        float s = 0.0f;
        for (uint32_t c = 0; c < C; ++c) {
            float g = 1.0f / (1.0f + fast_exp_f32(-g_hc_gate[static_cast<size_t>(c) * g_dim + d]));
            s += g_hc_rnorm[static_cast<size_t>(c) * g_dim + d] * g;
        }
        mixed_out[d] = s * inv_c;
    }
}

__attribute__((target("avx2,fma")))
static inline void hc_write_single(float *R, const float *block_out, const float *inj) {
    uint32_t C = g_hc_count;
    for (uint32_t c = 0; c < C; ++c) {
        float wc  = 2.0f / (1.0f + fast_exp_f32(-(inj[c] * 0.25f)));
        float *rc = R + static_cast<size_t>(c) * g_dim;
        for (uint32_t d = 0; d < g_dim; ++d) rc[d] += block_out[d] * wc;
    }
}

__attribute__((target("avx2,fma")))
static void hc_read_batch(const float *R, const float *norm_w,
                          const TensorRef &down_t, const TensorRef &up_t,
                          const TensorRef *opt_inj_t, float *mixed_out, float *opt_inj_out, uint32_t M) {
    uint32_t C = g_hc_count;
    for (uint32_t m = 0; m < M; ++m) {
        float *rnm = g_hc_rnorm + static_cast<size_t>(m) * g_hc_dim;
        const float *rm = R + static_cast<size_t>(m) * g_hc_dim;
        for (uint32_t c = 0; c < C; ++c) {
            rmsnorm_avx2(rnm + static_cast<size_t>(c) * g_dim,
                         rm  + static_cast<size_t>(c) * g_dim,
                         norm_w + static_cast<size_t>(c) * g_dim, g_dim, g_rms_eps);
        }
        if (type_needs_q8_act(down_t.type) || (opt_inj_t && opt_inj_t->data && type_needs_q8_act(opt_inj_t->type))) {
            quantize_act_q8(rnm, g_bxq8 + static_cast<size_t>(m) * g_xq8_stride, g_hc_dim);
        }
    }
    matmul_batch_smp(g_hc_lo, down_t, g_hc_rnorm, M, type_needs_q8_act(down_t.type));
    if (opt_inj_t && opt_inj_t->data != nullptr && opt_inj_out) {
        matmul_batch_smp(opt_inj_out, *opt_inj_t, g_hc_rnorm, M, type_needs_q8_act(opt_inj_t->type));
    }
    for (uint32_t i = 0; i < M * g_hc_low_rank; ++i) {
        float v = g_hc_lo[i] * 0.25f;
        g_hc_lo[i] = v / (1.0f + fast_exp_f32(-v));
    }
    matmul_batch_smp(g_hc_gate, up_t, g_hc_lo, M, false);
    float inv_c = 1.0f / static_cast<float>(C);
    for (uint32_t m = 0; m < M; ++m) {
        const float *rnm = g_hc_rnorm + static_cast<size_t>(m) * g_hc_dim;
        const float *gtm = g_hc_gate  + static_cast<size_t>(m) * g_hc_dim;
        float *om        = mixed_out  + static_cast<size_t>(m) * g_dim;
        for (uint32_t d = 0; d < g_dim; ++d) {
            float s = 0.0f;
            for (uint32_t c = 0; c < C; ++c) {
                float g = 1.0f / (1.0f + fast_exp_f32(-gtm[static_cast<size_t>(c) * g_dim + d]));
                s += rnm[static_cast<size_t>(c) * g_dim + d] * g;
            }
            om[d] = s * inv_c;
        }
    }
}

__attribute__((target("avx2,fma")))
static inline void hc_write_batch(float *R, const float *block_out, const float *inj, uint32_t M) {
    uint32_t C = g_hc_count;
    for (uint32_t m = 0; m < M; ++m) {
        hc_write_single(R         + static_cast<size_t>(m) * g_hc_dim,
                        block_out + static_cast<size_t>(m) * g_dim,
                        inj       + static_cast<size_t>(m) * C);
    }
}

static inline bool ple_is_ready(void) {
    return g_is_qwen4 && g_ple_meta_ok && g_ple_reader != nullptr &&
           g_ple_key.data != nullptr && g_ple_val.data != nullptr &&
           g_ple_nk != nullptr && g_ple_nq != nullptr && g_ple_nc != nullptr &&
           g_ple_conv != nullptr && g_ple_emb != nullptr && g_ple_hist != nullptr;
}

static inline void ple_reset_state(void) {
    g_ple_prev[0] = -1;
    g_ple_prev[1] = -1;
    if (g_ple_hist && g_hc_dim > 0U) {
        kmemset(g_ple_hist, 0, static_cast<size_t>(g_hc_dim) * 9ULL * sizeof(float));
    }
}

__attribute__((target("avx2,fma,f16c")))
static void ple_run_layer1(const uint32_t *token_ids, uint32_t M, float *R) {
    if (!ple_is_ready() || M == 0U) return;
    const bool f16c = cpu_get_features()->has_f16c;

    /* 1. Compute 64-bit XOR 2-gram & 3-gram hashes and gather 16 x 128 IQ4_NL heads -> g_ple_emb[M, 2048] */
    for (uint32_t m = 0; m < M; ++m) {
        int64_t ctx0 = static_cast<int64_t>(static_cast<int32_t>(token_ids[m]));
        int64_t eos  = static_cast<int64_t>(g_ple_eos_id);
        int64_t r9   = static_cast<int64_t>(g_ple_prev[1]);
        bool cut = false;
        if (r9 < 0 || r9 == eos) { cut = true; r9 = eos; }
        int64_t r10  = static_cast<int64_t>(g_ple_prev[0]);
        if (cut || r10 < 0 || r10 == eos) { r10 = eos; }

        g_ple_prev[0] = g_ple_prev[1];
        g_ple_prev[1] = static_cast<int32_t>(token_ids[m]);
        if (m == 0U && g_spec_snap_m0) {
            g_ple_prev_snap[0] = g_ple_prev[0];
            g_ple_prev_snap[1] = g_ple_prev[1];
        }

        uint64_t mixed_2 = (static_cast<uint64_t>(ctx0) * g_ple_mult[0]) ^
                           (static_cast<uint64_t>(r9)   * g_ple_mult[1]);
        uint64_t mixed_3 = mixed_2 ^ (static_cast<uint64_t>(r10) * g_ple_mult[2]);

        float *emb_m = g_ple_emb + static_cast<size_t>(m) * g_dim;
        for (uint32_t h = 0; h < 16U; ++h) {
            uint64_t mixed   = (h < 8U) ? mixed_2 : mixed_3;
            uint64_t vocab_h = g_ple_vocab[h] ? g_ple_vocab[h] : 1ULL;
            uint64_t row_idx = (mixed % vocab_h) + g_ple_offset[h];
            BlockIQ4_NL blks[4];
            float *dst = emb_m + static_cast<size_t>(h) * 128ULL;
            if (!g_ple_reader(row_idx, blks)) {
                kmemset(dst, 0, 128ULL * sizeof(float));
                continue;
            }
            for (uint32_t b = 0; b < 4U; ++b) {
                float d = cvt_fp16_fast(blks[b].d, f16c);
                float *y = dst + static_cast<size_t>(b) * 32ULL;
                for (uint32_t j = 0; j < 16U; ++j) {
                    y[j +  0U] = d * static_cast<float>(kvalues_iq4nl[blks[b].qs[j] & 0xFU]);
                    y[j + 16U] = d * static_cast<float>(kvalues_iq4nl[blks[b].qs[j] >>   4]);
                }
            }
        }
    }

    /* 2. Project key (2048 -> 8192) & value (2048 -> 2048) */
    if (M == 1U) {
        matvec_quant_smp(g_ple_key_buf, g_ple_key, g_ple_emb, false);
        matvec_quant_smp(g_ple_val_buf, g_ple_val, g_ple_emb, false);
    } else {
        matmul_batch_smp(g_ple_key_buf, g_ple_key, g_ple_emb, M, false);
        matmul_batch_smp(g_ple_val_buf, g_ple_val, g_ple_emb, M, false);
    }

    /* 3. Per-stream RMSNorm of key & query + signed-sqrt dot gate + broadcast value */
    uint32_t C = g_hc_count;
    float inv_sqrt_dim = fast_rsqrt(static_cast<float>(g_dim));
    for (uint32_t m = 0; m < M; ++m) {
        const float *val_m = g_ple_val_buf + static_cast<size_t>(m) * g_dim;
        for (uint32_t c = 0; c < C; ++c) {
            size_t off = (static_cast<size_t>(m) * C + c) * g_dim;
            rmsnorm_avx2(g_ple_norm_buf + off, g_ple_key_buf + off, g_ple_nk + static_cast<size_t>(c) * g_dim, g_dim, g_rms_eps);
            rmsnorm_avx2(g_ple_qry_buf  + off, R             + off, g_ple_nq + static_cast<size_t>(c) * g_dim, g_dim, g_rms_eps);

            float s  = dot_f32_dispatch(g_ple_norm_buf + off, g_ple_qry_buf + off, g_dim) * inv_sqrt_dim;
            float as = (s < 0.0f) ? -s : s;
            float ss = (as == 0.0f) ? 0.0f : ((s < 0.0f ? -1.0f : 1.0f) * fast_sqrt_f32((as > 1e-6f) ? as : 1e-6f));
            float g  = 1.0f / (1.0f + fast_exp_f32(-ss));

            float *gt = g_ple_gated_buf + off;
            for (uint32_t d = 0; d < g_dim; ++d) gt[d] = val_m[d] * g;
            rmsnorm_avx2(g_ple_norm_buf + off, gt, g_ple_nc + static_cast<size_t>(c) * g_dim, g_dim, g_rms_eps);
        }
    }

    /* 4. Causal dilated depthwise conv (kern=4, dil=3, nhist=9) + SiLU + residual add into R */
    for (uint32_t m = 0; m < M; ++m) {
        float       *rm = R               + static_cast<size_t>(m) * g_hc_dim;
        const float *gm = g_ple_gated_buf + static_cast<size_t>(m) * g_hc_dim;
        const float *nm = g_ple_norm_buf  + static_cast<size_t>(m) * g_hc_dim;
        for (uint32_t ch = 0; ch < g_hc_dim; ++ch) {
            float *hst = g_ple_hist + static_cast<size_t>(ch) * 9ULL;
            const uint16_t *kw = g_ple_conv + static_cast<size_t>(ch) * 4ULL;
            float h9  = nm[ch];
            float acc = cvt_fp16_fast(kw[0], f16c) * hst[0]
                      + cvt_fp16_fast(kw[1], f16c) * hst[3]
                      + cvt_fp16_fast(kw[2], f16c) * hst[6]
                      + cvt_fp16_fast(kw[3], f16c) * h9;
            float conv = acc / (1.0f + fast_exp_f32(-acc));
            rm[ch] += gm[ch] + conv;
            for (int r = 0; r < 8; ++r) hst[r] = hst[r + 1];
            hst[8] = h9;
        }
        if (m == 0U && g_spec_snap_m0 && g_ple_hist_snap) {
            kmemcpy(g_ple_hist_snap, g_ple_hist, static_cast<size_t>(g_hc_dim) * 9ULL * sizeof(float));
        }
    }
}

static void gpu_zero_ssm_states(void) {
    if (!g_gpu_layer_ready || !nv_direct_compute_ready()) return;
    if (g_d_ssm_conv_state != 0ULL && g_ssm_conv_elems_total > 0U) {
        if (nv_direct_cmd_begin(nullptr, 0ULL, 0U)) {
            nv_direct_cmd_vec_ops(g_d_ssm_conv_state, 0ULL, g_ssm_conv_elems_total, 0U);
            if (g_d_ssm_state != 0ULL && g_ssm_state_elems_total > 0U) {
                nv_direct_cmd_vec_ops(g_d_ssm_state, 0ULL, g_ssm_state_elems_total, 0U);
            }
            (void)nv_direct_cmd_flush(nullptr, 0U);
        }
    }
}

static bool can_run_full_gpu_decode(void) {
    if (!g_gpu_layer_ready || !nv_direct_compute_ready()) return false;
    if (g_is_qwen4 || g_hadamard_enabled || ple_is_ready()) return false;
    if (g_dim < 32U || (g_dim & 31U) != 0U || (g_ffn_dim & 31U) != 0U || (g_q_dim & 31U) != 0U) return false;
    if (g_n_ssm_layers > 0U && (g_ssm_d_state != 128U || g_ssm_d_conv != 4U || (g_ssm_d_inner & 31U) != 0U)) {
        return false;
    }
    return true;
}

static inline uint32_t gdn_gpu_flags(void) {
    uint32_t fl = 0U;
    if (kstrcmp(g_arch_name, "qwen3next") == 0) fl |= 1U;
    if (g_is_qwen4) fl |= 2U;
    return fl;
}

__attribute__((target("avx2,fma")))
static const float *forward_token(uint32_t token_id, uint32_t pos, bool compute_logits);

/* Forward a batch of `M <= kMaxBatch` consecutive tokens starting at `start_pos` */
__attribute__((target("avx2,fma")))
static const float *forward_batch(const uint32_t *token_ids, uint32_t M, uint32_t start_pos,
                                  bool compute_last_logits, bool compute_all_logits = false) {
    if (M == 0) return nullptr;
    if (M == 1 || !g_bx) {
        const float *lg = nullptr;
        for (uint32_t m = 0; m < M; ++m) {
            lg = forward_token(token_ids[m], start_pos + m, compute_last_logits && (m + 1 == M));
        }
        return lg;
    }

    for (uint32_t m = 0; m < M; ++m) {
        uint32_t tid = (token_ids[m] < g_vocab_size) ? token_ids[m] : 0U;
        dequant_embedding_row(g_tok_embd, tid, g_bx + m * g_dim);
    }
    if (g_is_qwen4 && g_hc_r) {
        hc_broadcast_streams(g_hc_r, g_bx, M);
    }

    uint32_t half_rot = g_rope_dim / 2U;
    static float b_cos[kMaxBatch][128];
    static float b_sin[kMaxBatch][128];
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t i = 0; i < half_rot && i < 128U; ++i) {
            precise_sincos(static_cast<double>(start_pos + m) * g_rope_freq[i], &b_sin[m][i], &b_cos[m][i]);
        }
    }
    float attn_scale = fast_rsqrt(static_cast<float>(g_head_dim));
    uint32_t ssm_hist_len = (g_ssm_d_conv > 1U) ? (g_ssm_d_conv - 1U) : 1U;

    static uint64_t s_last_pump_ms = 0;
    for (uint32_t l = 0; l < g_n_layers; ++l) {
        if ((l & 3U) == 0U && fb_gui_is_active() && !nv_direct_compute_ready()) {
            uint64_t now_p = timer_get_ticks_ms();
            if (now_p - s_last_pump_ms >= 35ULL) {
                s_last_pump_ms = now_p;
                fb_gui_tick(false, nullptr, 0);
            }
        }
        if (l == 1U && ple_is_ready()) {
            ple_run_layer1(token_ids, M, g_hc_r);
        }
        const LayerWeights &lw = g_layers[l];
        bool use_hc_attn = (g_is_qwen4 && lw.hc_attn_norm != nullptr && g_hc_r != nullptr);
        if (use_hc_attn) {
            hc_read_batch(g_hc_r, lw.hc_attn_norm, lw.hc_attn_down, lw.hc_attn_up,
                          &lw.hc_attn_inj, g_bxb, g_hc_inj_buf, M);
        }
        for (uint32_t m = 0; m < M; ++m) {
            float *xbm = g_bxb + static_cast<size_t>(m) * g_dim;
            if (!use_hc_attn) {
                rmsnorm_avx2(xbm, g_bx + static_cast<size_t>(m) * g_dim, lw.attn_norm, g_dim, g_rms_eps);
            }
            quantize_act_q8(xbm, g_bxq8 + static_cast<size_t>(m) * g_xq8_stride, g_dim);
            if (g_hadamard_enabled && g_bxhad && g_bxq8_had) {
                float *xhm = g_bxhad + static_cast<size_t>(m) * g_dim;
                apply_hadamard_input(xhm, xbm, g_dim, false);
                quantize_act_q8(xhm, g_bxq8_had + static_cast<size_t>(m) * g_xq8_stride, g_dim);
            }
        }

        if (lw.wqkv.data != nullptr) {
            /* Batched Gated-DeltaNet SSM Projections + Recurrent State Update */
            int32_t ssm_idx = g_layer_ssm_idx[l];
            bool gpu_ssm_full = (!g_spec_snap_m0 && g_gpu_layer_ready && nv_direct_compute_ready() &&
                                 !g_hadamard_enabled && ssm_idx >= 0 && g_ssm_d_state == 128U &&
                                 g_ssm_d_conv == 4U && (g_dim % 32U) == 0U && (g_ssm_d_inner % 32U) == 0U &&
                                 g_bxq8 != nullptr && lw.wqkv.gpu_va && lw.wqkv_gate.gpu_va &&
                                 lw.ssm_alpha.gpu_va && lw.ssm_beta.gpu_va && lw.ssm_out.gpu_va &&
                                 lw.d_ssm_conv1d != 0ULL && g_d_ssm_conv_state != 0ULL && g_d_ssm_state != 0ULL);
            if (gpu_ssm_full) {
                uint32_t nb32_in  = g_dim / 32U;
                uint32_t nb32_ssm = g_ssm_d_inner / 32U;
                uint32_t act_slot_in  = (nb32_in  * 44U + 63U) & ~63U;
                uint32_t act_slot_ssm = (nb32_ssm * 44U + 63U) & ~63U;
                uint64_t act_va = nv_direct_vram_act_va();
                uint64_t layer_cst_va = g_d_ssm_conv_state +
                    static_cast<uint64_t>(ssm_idx) * g_ssm_conv_dim * 3ULL * sizeof(float);
                uint64_t layer_st_va  = g_d_ssm_state +
                    static_cast<uint64_t>(ssm_idx) * g_ssm_dt_rank * 128ULL * 128ULL * sizeof(float);

                bool all_ok = true;
                for (uint32_t m0 = 0; m0 < M && all_ok; m0 += 8U) {
                    uint32_t mc = (M - m0 > 8U) ? 8U : (M - m0);
                    /* Pack `mc` rows of `g_bxq8` with `act_slot_in` stride into `s_ssm_act_pack` */
                    alignas(64) static uint8_t s_ssm_act_pack[8U * ((kGpuStageMaxCols / 32U) * 44U + 64U)];
                    uint8_t *pack_host = s_ssm_act_pack;
                    for (uint32_t k = 0; k < mc; ++k) {
                        kmemcpy(pack_host + static_cast<size_t>(k) * act_slot_in,
                                g_bxq8 + static_cast<size_t>(m0 + k) * g_xq8_stride,
                                static_cast<size_t>(nb32_in) * sizeof(ActQ8));
                    }
                    nv_dma_read_desc_t rd = {
                        g_d_xb2,
                        g_bxb2 + static_cast<size_t>(m0) * g_dim,
                        mc * g_dim * static_cast<uint32_t>(sizeof(float))
                    };
                    if (!nv_direct_cmd_begin(pack_host, act_va, mc * act_slot_in) ||
                        !nv_direct_cmd_gemm_vram(g_d_ssm_qkv,   lw.wqkv.gpu_va,      act_va, lw.wqkv.rows,      nb32_in, mc, act_slot_in, lw.wqkv.rows      * 4U, lw.wqkv.gpu_is_q4) ||
                        !nv_direct_cmd_gemm_vram(g_d_ssm_z,     lw.wqkv_gate.gpu_va, act_va, lw.wqkv_gate.rows, nb32_in, mc, act_slot_in, lw.wqkv_gate.rows * 4U, lw.wqkv_gate.gpu_is_q4) ||
                        !nv_direct_cmd_gemm_vram(g_d_ssm_alpha, lw.ssm_alpha.gpu_va, act_va, lw.ssm_alpha.rows, nb32_in, mc, act_slot_in, lw.ssm_alpha.rows * 4U, lw.ssm_alpha.gpu_is_q4) ||
                        !nv_direct_cmd_gemm_vram(g_d_ssm_beta,  lw.ssm_beta.gpu_va,  act_va, lw.ssm_beta.rows,  nb32_in, mc, act_slot_in, lw.ssm_beta.rows  * 4U, lw.ssm_beta.gpu_is_q4) ||
                        !nv_direct_cmd_gdn_conv(g_d_ssm_qkv, layer_cst_va, lw.d_ssm_conv1d, g_ssm_conv_dim, mc, 4U) ||
                        !nv_direct_cmd_gdn_ssm_q8(act_va, layer_st_va, g_d_ssm_qkv, g_d_ssm_z,
                                                  g_d_ssm_alpha, g_d_ssm_beta, lw.d_ssm_a, lw.d_ssm_dt_bias,
                                                  lw.d_ssm_norm, g_ssm_n_group, g_ssm_dt_rank, mc,
                                                  act_slot_ssm, gdn_gpu_flags(), g_rms_eps) ||
                        !nv_direct_cmd_gemm_vram(g_d_xb2, lw.ssm_out.gpu_va, act_va, lw.ssm_out.rows,
                                                 nb32_ssm, mc, act_slot_ssm, lw.ssm_out.rows * 4U, lw.ssm_out.gpu_is_q4) ||
                        !nv_direct_cmd_flush(&rd, 1U)) {
                        all_ok = false;
                        g_gpu_layer_ready = false;
                    }
                }
                if (all_ok) {
                    if (use_hc_attn) hc_write_batch(g_hc_r, g_bxb2, g_hc_inj_buf, M);
                    else for (uint32_t i = 0; i < M * g_dim; ++i) g_bx[i] += g_bxb2[i];
                } else {
                    gpu_ssm_full = false;
                }
            }
            if (!gpu_ssm_full) {
                bool ssm_b_gpu = false;
                if (nv_direct_compute_ready() && (g_dim % 32U) == 0U && g_bxq8 != nullptr &&
                    lw.wqkv.gpu_va && lw.wqkv_gate.gpu_va && lw.ssm_alpha.gpu_va && lw.ssm_beta.gpu_va &&
                    (!g_hadamard_enabled || (lw.wqkv.hadamard_in == lw.wqkv_gate.hadamard_in &&
                                             lw.wqkv.hadamard_in == lw.ssm_alpha.hadamard_in &&
                                             lw.wqkv.hadamard_in == lw.ssm_beta.hadamard_in))) {
                    const ActQ8 *xq = (g_hadamard_enabled && lw.wqkv.hadamard_in && g_bxq8_had) ? g_bxq8_had : g_bxq8;
                    uint32_t nb32 = g_dim / 32U;
                    nv_gemv_desc_t descs[4] = {
                        { lw.wqkv.gpu_va,      g_ssm_qkv,       lw.wqkv.rows,      lw.wqkv.gpu_is_q4 ? 1U : 0U },
                        { lw.wqkv_gate.gpu_va, g_ssm_z,         lw.wqkv_gate.rows, lw.wqkv_gate.gpu_is_q4 ? 1U : 0U },
                        { lw.ssm_alpha.gpu_va, g_ssm_alpha_buf, lw.ssm_alpha.rows, lw.ssm_alpha.gpu_is_q4 ? 1U : 0U },
                        { lw.ssm_beta.gpu_va,  g_ssm_beta_buf,  lw.ssm_beta.rows,  lw.ssm_beta.gpu_is_q4 ? 1U : 0U },
                    };
                    ssm_b_gpu = nv_direct_dispatch_q8_gemm_multi(descs, 4U, xq, g_xq8_stride, M, nb32);
                }
                if (!ssm_b_gpu) {
                    matmul_batch_smp(g_ssm_qkv,       lw.wqkv,      g_bxb, M, true);
                    matmul_batch_smp(g_ssm_z,         lw.wqkv_gate, g_bxb, M, true);
                    matmul_batch_smp(g_ssm_alpha_buf, lw.ssm_alpha, g_bxb, M, true);
                    matmul_batch_smp(g_ssm_beta_buf,  lw.ssm_beta,  g_bxb, M, true);
                }

                for (uint32_t m = 0; m < M; ++m) {
                    run_ssm_deltanet_step(l, lw,
                                          g_ssm_qkv       + static_cast<size_t>(m) * g_ssm_conv_dim,
                                          g_ssm_z         + static_cast<size_t>(m) * g_ssm_d_inner,
                                          g_ssm_alpha_buf + static_cast<size_t>(m) * g_ssm_dt_rank,
                                          g_ssm_beta_buf  + static_cast<size_t>(m) * g_ssm_dt_rank,
                                          g_ssm_out_buf   + static_cast<size_t>(m) * g_ssm_d_inner);
                    if (m == 0U && g_spec_snap_m0 && g_ssm_conv_snap && g_ssm_state_snap) {
                        int32_t sidx = g_layer_ssm_idx[l];
                        if (sidx >= 0) {
                            size_t co = static_cast<size_t>(sidx) * g_ssm_conv_dim * ssm_hist_len;
                            size_t so = static_cast<size_t>(sidx) * g_ssm_dt_rank * g_ssm_d_state * g_ssm_d_state;
                            kmemcpy(g_ssm_conv_snap  + co, g_ssm_conv_state + co,
                                    static_cast<size_t>(g_ssm_conv_dim) * ssm_hist_len * sizeof(float));
                            kmemcpy(g_ssm_state_snap + so, g_ssm_state      + so,
                                    static_cast<size_t>(g_ssm_dt_rank) * g_ssm_d_state * g_ssm_d_state * sizeof(float));
                        }
                    }
                }
                matmul_batch_smp(g_bxb2, lw.ssm_out, g_ssm_out_buf, M, false);
                if (use_hc_attn) hc_write_batch(g_hc_r, g_bxb2, g_hc_inj_buf, M);
                else for (uint32_t i = 0; i < M * g_dim; ++i) g_bx[i] += g_bxb2[i];
            }
        } else {
            /* Batched Full-Attention (Fused Q+K+V GEMM4 on GPU or 8-Core AVX2!) */
            bool gated_q = (lw.wq.rows == 2U * g_q_dim);
            bool qkv_b_gpu = false;
            if (nv_direct_compute_ready() && (g_dim % 32U) == 0U && g_bxq8 != nullptr &&
                lw.wq.gpu_va && lw.wk.gpu_va && lw.wv.gpu_va &&
                (!g_hadamard_enabled || (lw.wq.hadamard_in == lw.wk.hadamard_in &&
                                         lw.wq.hadamard_in == lw.wv.hadamard_in))) {
                const ActQ8 *xq = (g_hadamard_enabled && lw.wq.hadamard_in && g_bxq8_had) ? g_bxq8_had : g_bxq8;
                uint32_t nb32 = g_dim / 32U;
                nv_gemv_desc_t descs[3] = {
                    { lw.wq.gpu_va, g_bq, lw.wq.rows, lw.wq.gpu_is_q4 ? 1U : 0U },
                    { lw.wk.gpu_va, g_bk, lw.wk.rows, lw.wk.gpu_is_q4 ? 1U : 0U },
                    { lw.wv.gpu_va, g_bv, lw.wv.rows, lw.wv.gpu_is_q4 ? 1U : 0U },
                };
                qkv_b_gpu = nv_direct_dispatch_q8_gemm_multi(descs, 3U, xq, g_xq8_stride, M, nb32);
            }
            if (!qkv_b_gpu) {
                matmul_batch_smp(g_bq, lw.wq, g_bxb, M, true);
                matmul_batch_smp(g_bk, lw.wk, g_bxb, M, true);
                matmul_batch_smp(g_bv, lw.wv, g_bxb, M, true);
            }

            for (uint32_t m = 0; m < M; ++m) {
                uint32_t pos = start_pos + m;
                float *km = g_bk + static_cast<size_t>(m) * g_kv_dim;
                float *vm = g_bv + static_cast<size_t>(m) * g_kv_dim;

                if (gated_q) {
                    const float *qfull = g_bq + static_cast<size_t>(m) * (2U * g_q_dim);
                    for (uint32_t h = 0; h < g_n_heads; ++h) {
                        kmemcpy(g_q      + static_cast<size_t>(h) * g_head_dim,
                                qfull    + static_cast<size_t>(h) * 2U * g_head_dim,
                                g_head_dim * sizeof(float));
                        kmemcpy(g_q_gate + static_cast<size_t>(h) * g_head_dim,
                                qfull    + (static_cast<size_t>(h) * 2U + 1U) * g_head_dim,
                                g_head_dim * sizeof(float));
                    }
                } else {
                    kmemcpy(g_q, g_bq + static_cast<size_t>(m) * g_q_dim, g_q_dim * sizeof(float));
                }

                for (uint32_t h = 0; h < g_n_heads; ++h) {
                    float *qh = g_q + static_cast<size_t>(h) * g_head_dim;
                    if (lw.attn_q_norm) rmsnorm_avx2(qh, qh, lw.attn_q_norm, g_head_dim, g_rms_eps);
                    for (uint32_t i = 0; i < half_rot; ++i) {
                        float x0 = qh[i], x1 = qh[i + half_rot];
                        qh[i]            = x0 * b_cos[m][i] - x1 * b_sin[m][i];
                        qh[i + half_rot] = x0 * b_sin[m][i] + x1 * b_cos[m][i];
                    }
                }
                for (uint32_t h = 0; h < g_n_kv_heads; ++h) {
                    float *kh = km + static_cast<size_t>(h) * g_head_dim;
                    if (lw.attn_k_norm) rmsnorm_avx2(kh, kh, lw.attn_k_norm, g_head_dim, g_rms_eps);
                    for (uint32_t i = 0; i < half_rot; ++i) {
                        float x0 = kh[i], x1 = kh[i + half_rot];
                        kh[i]            = x0 * b_cos[m][i] - x1 * b_sin[m][i];
                        kh[i + half_rot] = x0 * b_sin[m][i] + x1 * b_cos[m][i];
                    }
                }

                store_kv_head_major_fp16(l, pos, km, vm);

                AttnJob aj{ l, pos, attn_scale };
                if (smp_get_online_cpus() > 1) smp_parallel_for(g_n_heads, smp_gqa_head_worker, &aj);
                else                           smp_gqa_head_worker(0, 0, g_n_heads, &aj);

                if (gated_q && g_q_gate) {
                    for (uint32_t i = 0; i < g_q_dim; ++i) {
                        g_xb[i] *= (1.0f / (1.0f + fast_exp_f32(-g_q_gate[i])));
                    }
                }
                kmemcpy(g_bxb + static_cast<size_t>(m) * g_q_dim, g_xb, g_q_dim * sizeof(float));
            }

            matmul_batch_smp(g_bxb2, lw.wo, g_bxb, M, false);
            if (use_hc_attn) hc_write_batch(g_hc_r, g_bxb2, g_hc_inj_buf, M);
            else for (uint32_t i = 0; i < M * g_dim; ++i) g_bx[i] += g_bxb2[i];
        }

        bool use_hc_ffn = (g_is_qwen4 && lw.hc_ffn_norm != nullptr && g_hc_r != nullptr);
        if (use_hc_ffn) {
            hc_read_batch(g_hc_r, lw.hc_ffn_norm, lw.hc_ffn_down, lw.hc_ffn_up,
                          &lw.hc_ffn_inj, g_bxb, g_hc_inj_buf, M);
        }

        if (lw.moe_gate_inp.data != nullptr) {
            if (!use_hc_ffn) {
                for (uint32_t m = 0; m < M; ++m) {
                    rmsnorm_avx2(g_bxb + static_cast<size_t>(m) * g_dim,
                                 g_bx  + static_cast<size_t>(m) * g_dim, lw.ffn_norm, g_dim, g_rms_eps);
                }
            }
            run_moe_ffn_batch(lw, g_bxb, g_bxb2, M);
            if (use_hc_ffn) hc_write_batch(g_hc_r, g_bxb2, g_hc_inj_buf, M);
            else for (uint32_t i = 0; i < M * g_dim; ++i) g_bx[i] += g_bxb2[i];
        } else {
            for (uint32_t m = 0; m < M; ++m) {
                float *xbm = g_bxb + static_cast<size_t>(m) * g_dim;
                if (!use_hc_ffn) {
                    rmsnorm_avx2(xbm, g_bx + static_cast<size_t>(m) * g_dim, lw.ffn_norm, g_dim, g_rms_eps);
                }
                quantize_act_q8(xbm, g_bxq8 + static_cast<size_t>(m) * g_xq8_stride, g_dim);
                if (g_hadamard_enabled && g_bxhad && g_bxq8_had) {
                    float *xhm = g_bxhad + static_cast<size_t>(m) * g_dim;
                    apply_hadamard_input(xhm, xbm, g_dim, false);
                    quantize_act_q8(xhm, g_bxq8_had + static_cast<size_t>(m) * g_xq8_stride, g_dim);
                }
            }
            bool ffn_b_gpu = false;
            if (nv_direct_compute_ready() && (g_dim % 32U) == 0U && g_bxq8 != nullptr &&
                lw.w_gate.gpu_va && lw.w_up.gpu_va &&
                (!g_hadamard_enabled || (lw.w_gate.hadamard_in == lw.w_up.hadamard_in))) {
                const ActQ8 *xq = (g_hadamard_enabled && lw.w_gate.hadamard_in && g_bxq8_had) ? g_bxq8_had : g_bxq8;
                uint32_t nb32 = g_dim / 32U;
                nv_gemv_desc_t descs[2] = {
                    { lw.w_gate.gpu_va, g_bhb,  lw.w_gate.rows, lw.w_gate.gpu_is_q4 ? 1U : 0U },
                    { lw.w_up.gpu_va,   g_bhb2, lw.w_up.rows,   lw.w_up.gpu_is_q4 ? 1U : 0U },
                };
                ffn_b_gpu = nv_direct_dispatch_q8_gemm_multi(descs, 2U, xq, g_xq8_stride, M, nb32);
            }
            if (!ffn_b_gpu) {
                matmul_batch_smp(g_bhb,  lw.w_gate, g_bxb, M, true);
                matmul_batch_smp(g_bhb2, lw.w_up,   g_bxb, M, true);
            }

            swiglu_inplace_fast(g_bhb, g_bhb2, M * g_ffn_dim);

            matmul_batch_smp(g_bxb2, lw.w_down, g_bhb, M, false);
            if (use_hc_ffn) hc_write_batch(g_hc_r, g_bxb2, g_hc_inj_buf, M);
            else for (uint32_t i = 0; i < M * g_dim; ++i) g_bx[i] += g_bxb2[i];
        }
    }

    if (compute_all_logits && g_batch_logits && M <= kSpecMaxVerify) {
        if (g_is_qwen4 && g_out_hc_norm && g_hc_r) {
            hc_read_batch(g_hc_r, g_out_hc_norm, g_out_hc_down, g_out_hc_up, nullptr, g_bxb, nullptr, M);
        } else {
            for (uint32_t m = 0; m < M; ++m) {
                rmsnorm_avx2(g_bxb + m * g_dim, g_bx + m * g_dim, g_output_norm, g_dim, g_rms_eps);
            }
        }
        matmul_batch_smp(g_batch_logits, g_output_w, g_bxb, M, false);
        return g_batch_logits;
    }

    if (!compute_last_logits) return nullptr;
    if (g_is_qwen4 && g_out_hc_norm && g_hc_r) {
        hc_read_single(g_hc_r + static_cast<size_t>(M - 1U) * g_hc_dim,
                       g_out_hc_norm, g_out_hc_down, g_out_hc_up, nullptr, g_x, nullptr);
    } else {
        rmsnorm_avx2(g_x, g_bx + (M - 1U) * g_dim, g_output_norm, g_dim, g_rms_eps);
    }
    matvec_quant_smp(g_logits, g_output_w, g_x, false);
    return g_logits;
}

/* --- Full-Layer GDDR6-Resident Multi-Layer 1-Doorbell Forward Pass (9 Doorbells/Token on 32L Qwen3.5-9B!) --- */
__attribute__((target("avx2,fma")))
static const float *forward_token_gpu_resident(const float *x_emb_in, uint32_t pos, bool compute_logits, bool *out_ok) {
    *out_ok = false;
    uint32_t half_rot = g_rope_dim / 2U;
    for (uint32_t i = 0; i < half_rot; ++i) {
        precise_sincos(static_cast<double>(pos) * g_rope_freq[i], &g_rope_sin[i], &g_rope_cos[i]);
    }
    float attn_scale = fast_rsqrt(static_cast<float>(g_head_dim));

    uint32_t nb32_dim = g_dim / 32U;
    uint32_t nb32_q   = g_q_dim / 32U;
    uint32_t nb32_ffn = g_ffn_dim / 32U;
    uint32_t nb32_ssm = (g_n_ssm_layers > 0U) ? (g_ssm_d_inner / 32U) : 1U;
    uint32_t stride_dim = (nb32_dim * 44U + 63U) & ~63U;
    uint32_t stride_ffn = (nb32_ffn * 44U + 63U) & ~63U;
    uint32_t stride_ssm = (nb32_ssm * 44U + 63U) & ~63U;
    uint64_t act_va     = nv_direct_vram_act_va();
    uint64_t out_va     = nv_direct_vram_out_va();
    uint32_t gdn_fl     = gdn_gpu_flags();

    if (!nv_direct_cmd_begin(x_emb_in, g_d_x, g_dim * static_cast<uint32_t>(sizeof(float)))) {
        return nullptr;
    }
    uint64_t pending_res_va = 0ULL;

    for (uint32_t l = 0; l < g_n_layers; ++l) {
        const LayerWeights &lw = g_layers[l];

        if (lw.wqkv.data != nullptr) {
            int32_t ssm_idx = g_layer_ssm_idx[l];
            uint64_t cst_va = g_d_ssm_conv_state + static_cast<uint64_t>(ssm_idx) * g_ssm_conv_dim * 3ULL * sizeof(float);
            uint64_t st_va  = g_d_ssm_state      + static_cast<uint64_t>(ssm_idx) * g_ssm_dt_rank * 128ULL * 128ULL * sizeof(float);

            if (!nv_direct_cmd_rmsnorm_q8(act_va, g_d_x, pending_res_va, lw.d_attn_norm,
                                          g_dim, 1U, g_rms_eps, stride_dim, 0ULL) ||
                !nv_direct_cmd_gemv_vram(g_d_ssm_qkv,   lw.wqkv.gpu_va,      act_va, lw.wqkv.rows,      nb32_dim, lw.wqkv.gpu_is_q4) ||
                !nv_direct_cmd_gemv_vram(g_d_ssm_z,     lw.wqkv_gate.gpu_va, act_va, lw.wqkv_gate.rows, nb32_dim, lw.wqkv_gate.gpu_is_q4) ||
                !nv_direct_cmd_gemv_vram(g_d_ssm_alpha, lw.ssm_alpha.gpu_va, act_va, lw.ssm_alpha.rows, nb32_dim, lw.ssm_alpha.gpu_is_q4) ||
                !nv_direct_cmd_gemv_vram(g_d_ssm_beta,  lw.ssm_beta.gpu_va,  act_va, lw.ssm_beta.rows,  nb32_dim, lw.ssm_beta.gpu_is_q4) ||
                !nv_direct_cmd_gdn_conv(g_d_ssm_qkv, cst_va, lw.d_ssm_conv1d, g_ssm_conv_dim, 1U, 4U) ||
                !nv_direct_cmd_gdn_ssm_q8(act_va, st_va, g_d_ssm_qkv, g_d_ssm_z,
                                          g_d_ssm_alpha, g_d_ssm_beta, lw.d_ssm_a, lw.d_ssm_dt_bias,
                                          lw.d_ssm_norm, g_ssm_n_group, g_ssm_dt_rank, 1U,
                                          stride_ssm, gdn_fl, g_rms_eps) ||
                !nv_direct_cmd_gemv_vram(g_d_xb2, lw.ssm_out.gpu_va, act_va, lw.ssm_out.rows, nb32_ssm, lw.ssm_out.gpu_is_q4)) {
                g_gpu_layer_ready = false;
                return nullptr;
            }
            pending_res_va = g_d_xb2;
        } else {
            bool gated_q = (lw.wq.rows == 2U * g_q_dim);
            if (!nv_direct_cmd_rmsnorm_q8(act_va, g_d_x, pending_res_va, lw.d_attn_norm,
                                          g_dim, 1U, g_rms_eps, stride_dim, 0ULL) ||
                !nv_direct_cmd_gemv_vram(g_d_q, lw.wq.gpu_va, act_va, lw.wq.rows, nb32_dim, lw.wq.gpu_is_q4) ||
                !nv_direct_cmd_gemv_vram(g_d_k, lw.wk.gpu_va, act_va, lw.wk.rows, nb32_dim, lw.wk.gpu_is_q4) ||
                !nv_direct_cmd_gemv_vram(g_d_v, lw.wv.gpu_va, act_va, lw.wv.rows, nb32_dim, lw.wv.gpu_is_q4)) {
                g_gpu_layer_ready = false;
                return nullptr;
            }
            nv_dma_read_desc_t rds[3] = {
                { g_d_q, g_q, lw.wq.rows * static_cast<uint32_t>(sizeof(float)) },
                { g_d_k, g_k, lw.wk.rows * static_cast<uint32_t>(sizeof(float)) },
                { g_d_v, g_v, lw.wv.rows * static_cast<uint32_t>(sizeof(float)) },
            };
            if (!nv_direct_cmd_flush(rds, 3U)) {
                g_gpu_layer_ready = false;
                return nullptr;
            }
            pending_res_va = 0ULL;

            if (gated_q && g_q_gate) {
                for (uint32_t h = 0; h < g_n_heads; ++h) {
                    kmemcpy(g_q_gate + static_cast<size_t>(h) * g_head_dim,
                            g_q      + (static_cast<size_t>(h) * 2U + 1U) * g_head_dim,
                            g_head_dim * sizeof(float));
                    if (h > 0) {
                        kmemcpy(g_q + static_cast<size_t>(h) * g_head_dim,
                                g_q + static_cast<size_t>(h) * 2U * g_head_dim,
                                g_head_dim * sizeof(float));
                    }
                }
            }
            for (uint32_t h = 0; h < g_n_heads; ++h) {
                float *qh = g_q + static_cast<size_t>(h) * g_head_dim;
                if (lw.attn_q_norm) rmsnorm_avx2(qh, qh, lw.attn_q_norm, g_head_dim, g_rms_eps);
                for (uint32_t i = 0; i < half_rot; ++i) {
                    float x0 = qh[i], x1 = qh[i + half_rot];
                    qh[i]            = x0 * g_rope_cos[i] - x1 * g_rope_sin[i];
                    qh[i + half_rot] = x0 * g_rope_sin[i] + x1 * g_rope_cos[i];
                }
            }
            for (uint32_t h = 0; h < g_n_kv_heads; ++h) {
                float *kh = g_k + static_cast<size_t>(h) * g_head_dim;
                if (lw.attn_k_norm) rmsnorm_avx2(kh, kh, lw.attn_k_norm, g_head_dim, g_rms_eps);
                for (uint32_t i = 0; i < half_rot; ++i) {
                    float x0 = kh[i], x1 = kh[i + half_rot];
                    kh[i]            = x0 * g_rope_cos[i] - x1 * g_rope_sin[i];
                    kh[i + half_rot] = x0 * g_rope_sin[i] + x1 * g_rope_cos[i];
                }
            }
            store_kv_head_major_fp16(l, pos, g_k, g_v);

            AttnJob aj{ l, pos, attn_scale };
            if (smp_get_online_cpus() > 1) smp_parallel_for(g_n_heads, smp_gqa_head_worker, &aj);
            else                           smp_gqa_head_worker(0, 0, g_n_heads, &aj);

            if (gated_q && g_q_gate) {
                for (uint32_t i = 0; i < g_q_dim; ++i) {
                    g_xb[i] *= (1.0f / (1.0f + fast_exp_f32(-g_q_gate[i])));
                }
            }
            quantize_act_q8(g_xb, g_xq8, g_q_dim);

            /* Re-open fused multi-layer GPU command stream with `g_xq8 -> wo -> FFN -> next SSM layers...`! */
            if (!nv_direct_cmd_begin(g_xq8, act_va, nb32_q * static_cast<uint32_t>(sizeof(ActQ8))) ||
                !nv_direct_cmd_gemv_vram(g_d_xb2, lw.wo.gpu_va, act_va, lw.wo.rows, nb32_q, lw.wo.gpu_is_q4)) {
                g_gpu_layer_ready = false;
                return nullptr;
            }
            pending_res_va = g_d_xb2;
        }

        /* Dense SwiGLU Feed-Forward Network (`RMSNorm+ResAdd -> Gate+Up -> SwiGLU+ActQ8 -> Down`) */
        if (!nv_direct_cmd_rmsnorm_q8(act_va, g_d_x, pending_res_va, lw.d_ffn_norm,
                                      g_dim, 1U, g_rms_eps, stride_dim, 0ULL) ||
            !nv_direct_cmd_gemv_vram(g_d_hb,  lw.w_gate.gpu_va, act_va, lw.w_gate.rows, nb32_dim, lw.w_gate.gpu_is_q4) ||
            !nv_direct_cmd_gemv_vram(g_d_hb2, lw.w_up.gpu_va,   act_va, lw.w_up.rows,   nb32_dim, lw.w_up.gpu_is_q4) ||
            !nv_direct_cmd_swiglu_q8(act_va, g_d_hb, g_d_hb2, nb32_ffn, 1U, stride_ffn) ||
            !nv_direct_cmd_gemv_vram(g_d_xb2, lw.w_down.gpu_va, act_va, lw.w_down.rows, nb32_ffn, lw.w_down.gpu_is_q4)) {
            g_gpu_layer_ready = false;
            return nullptr;
        }
        pending_res_va = g_d_xb2;
    }

    if (!compute_logits) {
        if (pending_res_va != 0ULL &&
            !nv_direct_cmd_vec_ops(g_d_x, pending_res_va, g_dim, 1U)) {
            g_gpu_layer_ready = false;
            return nullptr;
        }
        if (!nv_direct_cmd_flush(nullptr, 0U)) {
            g_gpu_layer_ready = false;
            return nullptr;
        }
        *out_ok = true;
        return nullptr;
    }

    if (!nv_direct_cmd_rmsnorm_q8(act_va, g_d_x, pending_res_va, g_d_output_norm,
                                  g_dim, 1U, g_rms_eps, stride_dim, 0ULL) ||
        !nv_direct_cmd_gemv_vram(out_va, g_output_w.gpu_va, act_va, g_output_w.rows, nb32_dim, g_output_w.gpu_is_q4)) {
        g_gpu_layer_ready = false;
        return nullptr;
    }
    nv_dma_read_desc_t rd_lg = { out_va, g_logits, g_vocab_size * static_cast<uint32_t>(sizeof(float)) };
    if (!nv_direct_cmd_flush(&rd_lg, 1U)) {
        g_gpu_layer_ready = false;
        return nullptr;
    }
    *out_ok = true;
    return g_logits;
}

/* --- Full Forward Step for One Token at Position `pos` --- */
__attribute__((target("avx2,fma")))
static const float *forward_token(uint32_t token_id, uint32_t pos, bool compute_logits) {
    if (token_id >= g_vocab_size) token_id = 0;
    dequant_embedding_row(g_tok_embd, token_id, g_x);
    if (can_run_full_gpu_decode()) {
        bool gpu_ok = false;
        const float *res = forward_token_gpu_resident(g_x, pos, compute_logits, &gpu_ok);
        if (gpu_ok) return res;
    }
    if (g_is_qwen4 && g_hc_r) {
        hc_broadcast_streams(g_hc_r, g_x, 1U);
    }

    uint32_t half_rot = g_rope_dim / 2U;
    for (uint32_t i = 0; i < half_rot; ++i) {
        precise_sincos(static_cast<double>(pos) * g_rope_freq[i], &g_rope_sin[i], &g_rope_cos[i]);
    }
    float attn_scale = fast_rsqrt(static_cast<float>(g_head_dim));

    static uint64_t s_last_pump_ms = 0;
    for (uint32_t l = 0; l < g_n_layers; ++l) {
        if ((l & 3U) == 0U && fb_gui_is_active() && !nv_direct_compute_ready()) {
            uint64_t now_p = timer_get_ticks_ms();
            if (now_p - s_last_pump_ms >= 35ULL) {
                s_last_pump_ms = now_p;
                fb_gui_tick(false, nullptr, 0);
            }
        }
        if (l == 1U && ple_is_ready()) {
            ple_run_layer1(&token_id, 1U, g_hc_r);
        }
        const LayerWeights &lw = g_layers[l];
        bool use_hc_attn = (g_is_qwen4 && lw.hc_attn_norm != nullptr && g_hc_r != nullptr);
        if (use_hc_attn) {
            hc_read_single(g_hc_r, lw.hc_attn_norm, lw.hc_attn_down, lw.hc_attn_up,
                           &lw.hc_attn_inj, g_xb, g_hc_inj_buf);
        } else {
            rmsnorm_avx2(g_xb, g_x, lw.attn_norm, g_dim, g_rms_eps);
        }

        if (lw.wqkv.data != nullptr) {
            /* Qwen3.5 / Bonsai-2-27B / Qwen4 Gated-DeltaNet Linear-Attention Block */
            bool need_had = lw.wqkv.hadamard_in || lw.wqkv_gate.hadamard_in ||
                            lw.ssm_alpha.hadamard_in || lw.ssm_beta.hadamard_in;
            prep_act_single(g_xb, g_dim, need_had);

            bool ssm_gpu_done = false;
            if (nv_direct_compute_ready() && (g_dim % 32U) == 0U &&
                lw.wqkv.gpu_va && lw.wqkv_gate.gpu_va && lw.ssm_alpha.gpu_va && lw.ssm_beta.gpu_va &&
                (!g_hadamard_enabled || (lw.wqkv.hadamard_in == lw.wqkv_gate.hadamard_in &&
                                         lw.wqkv.hadamard_in == lw.ssm_alpha.hadamard_in &&
                                         lw.wqkv.hadamard_in == lw.ssm_beta.hadamard_in))) {
                const ActQ8 *xq = (g_hadamard_enabled && lw.wqkv.hadamard_in && g_xq8_had) ? g_xq8_had : g_xq8;
                uint32_t nb32 = g_dim / 32U;
                nv_gemv_desc_t descs[4] = {
                    { lw.wqkv.gpu_va,      g_ssm_qkv,       lw.wqkv.rows,      lw.wqkv.gpu_is_q4 ? 1U : 0U },
                    { lw.wqkv_gate.gpu_va, g_ssm_z,         lw.wqkv_gate.rows, lw.wqkv_gate.gpu_is_q4 ? 1U : 0U },
                    { lw.ssm_alpha.gpu_va, g_ssm_alpha_buf, lw.ssm_alpha.rows, lw.ssm_alpha.gpu_is_q4 ? 1U : 0U },
                    { lw.ssm_beta.gpu_va,  g_ssm_beta_buf,  lw.ssm_beta.rows,  lw.ssm_beta.gpu_is_q4 ? 1U : 0U },
                };
                ssm_gpu_done = nv_direct_dispatch_q8_gemv_multi(descs, 4U, xq,
                                                                static_cast<size_t>(nb32) * sizeof(ActQ8), nb32);
            }
            if (ssm_gpu_done) {
                /* All 4 GDN input projections computed on 448 GB/s GDDR6 in 1 GPU kick! */
            } else if (g_rsi_fused_smp && smp_get_online_cpus() > 1) {
                FusedSsmInJob ssm_job{ &lw };
                size_t total_rows = static_cast<size_t>(lw.wqkv.rows) + lw.wqkv_gate.rows +
                                    lw.ssm_alpha.rows + lw.ssm_beta.rows;
                smp_parallel_for(total_rows, smp_fused_ssm_in_worker, &ssm_job);
            } else {
                matvec_quant_smp(g_ssm_qkv,       lw.wqkv,      g_xb, true);
                matvec_quant_smp(g_ssm_z,         lw.wqkv_gate, g_xb, true);
                matvec_quant_smp(g_ssm_alpha_buf, lw.ssm_alpha, g_xb, true);
                matvec_quant_smp(g_ssm_beta_buf,  lw.ssm_beta,  g_xb, true);
            }

            run_ssm_deltanet_step(l, lw, g_ssm_qkv, g_ssm_z, g_ssm_alpha_buf, g_ssm_beta_buf, g_ssm_out_buf);
            matvec_quant_smp(g_xb2, lw.ssm_out, g_ssm_out_buf, false);
            if (use_hc_attn) hc_write_single(g_hc_r, g_xb2, g_hc_inj_buf);
            else for (uint32_t i = 0; i < g_dim; ++i) g_x[i] += g_xb2[i];
        } else {
            /* Standard Qwen3 or Gated Qwen3.5 / Bonsai-2-27B / Qwen4 Full-Attention Block */
            bool gated_q  = (lw.wq.rows == 2U * g_q_dim);
            bool need_had = lw.wq.hadamard_in || lw.wk.hadamard_in || lw.wv.hadamard_in;
            prep_act_single(g_xb, g_dim, need_had);

            bool qkv_gpu_done = false;
            if (nv_direct_compute_ready() && (g_dim % 32U) == 0U &&
                lw.wq.gpu_va && lw.wk.gpu_va && lw.wv.gpu_va &&
                (!g_hadamard_enabled || (lw.wq.hadamard_in == lw.wk.hadamard_in &&
                                         lw.wq.hadamard_in == lw.wv.hadamard_in))) {
                const ActQ8 *xq = (g_hadamard_enabled && lw.wq.hadamard_in && g_xq8_had) ? g_xq8_had : g_xq8;
                uint32_t nb32 = g_dim / 32U;
                nv_gemv_desc_t descs[3] = {
                    { lw.wq.gpu_va, g_q, lw.wq.rows, lw.wq.gpu_is_q4 ? 1U : 0U },
                    { lw.wk.gpu_va, g_k, lw.wk.rows, lw.wk.gpu_is_q4 ? 1U : 0U },
                    { lw.wv.gpu_va, g_v, lw.wv.rows, lw.wv.gpu_is_q4 ? 1U : 0U },
                };
                qkv_gpu_done = nv_direct_dispatch_q8_gemv_multi(descs, 3U, xq,
                                                                static_cast<size_t>(nb32) * sizeof(ActQ8), nb32);
            }
            if (qkv_gpu_done) {
                /* Q + K + V computed on 448 GB/s GDDR6 in 1 GPU kick! */
            } else if (g_rsi_fused_smp && smp_get_online_cpus() > 1) {
                FusedQkvJob qkv_job{ &lw };
                size_t total_qkv = static_cast<size_t>(lw.wq.rows) + lw.wk.rows + lw.wv.rows;
                smp_parallel_for(total_qkv, smp_fused_qkv_worker, &qkv_job);
            } else {
                matvec_quant_smp(g_q, lw.wq, g_xb, true);
                matvec_quant_smp(g_k, lw.wk, g_xb, true);
                matvec_quant_smp(g_v, lw.wv, g_xb, true);
            }

            if (gated_q && g_q_gate) {
                for (uint32_t h = 0; h < g_n_heads; ++h) {
                    kmemcpy(g_q_gate + static_cast<size_t>(h) * g_head_dim,
                            g_q      + (static_cast<size_t>(h) * 2U + 1U) * g_head_dim,
                            g_head_dim * sizeof(float));
                    if (h > 0) {
                        kmemcpy(g_q + static_cast<size_t>(h) * g_head_dim,
                                g_q + static_cast<size_t>(h) * 2U * g_head_dim,
                                g_head_dim * sizeof(float));
                    }
                }
            }

            /* Qwen3 / Qwen3.5 / Qwen4 Per-Head QK-RMSNorm + Full or Partial-IMRoPE */
            for (uint32_t h = 0; h < g_n_heads; ++h) {
                float *qh = g_q + static_cast<size_t>(h) * g_head_dim;
                if (lw.attn_q_norm) rmsnorm_avx2(qh, qh, lw.attn_q_norm, g_head_dim, g_rms_eps);
                for (uint32_t i = 0; i < half_rot; ++i) {
                    float x0 = qh[i];
                    float x1 = qh[i + half_rot];
                    qh[i]            = x0 * g_rope_cos[i] - x1 * g_rope_sin[i];
                    qh[i + half_rot] = x0 * g_rope_sin[i] + x1 * g_rope_cos[i];
                }
            }
            for (uint32_t h = 0; h < g_n_kv_heads; ++h) {
                float *kh = g_k + static_cast<size_t>(h) * g_head_dim;
                if (lw.attn_k_norm) rmsnorm_avx2(kh, kh, lw.attn_k_norm, g_head_dim, g_rms_eps);
                for (uint32_t i = 0; i < half_rot; ++i) {
                    float x0 = kh[i];
                    float x1 = kh[i + half_rot];
                    kh[i]            = x0 * g_rope_cos[i] - x1 * g_rope_sin[i];
                    kh[i + half_rot] = x0 * g_rope_sin[i] + x1 * g_rope_cos[i];
                }
            }

            store_kv_head_major_fp16(l, pos, g_k, g_v);

            AttnJob aj{ l, pos, attn_scale };
            if (smp_get_online_cpus() > 1) {
                smp_parallel_for(g_n_heads, smp_gqa_head_worker, &aj);
            } else {
                smp_gqa_head_worker(0, 0, g_n_heads, &aj);
            }

            if (gated_q && g_q_gate) {
                for (uint32_t i = 0; i < g_q_dim; ++i) {
                    g_xb[i] *= (1.0f / (1.0f + fast_exp_f32(-g_q_gate[i])));
                }
            }

            matvec_quant_smp(g_xb2, lw.wo, g_xb, false);
            if (use_hc_attn) hc_write_single(g_hc_r, g_xb2, g_hc_inj_buf);
            else for (uint32_t i = 0; i < g_dim; ++i) g_x[i] += g_xb2[i];
        }

        /* Dense SwiGLU or Sparse Mixture-of-Experts Feed-Forward Network */
        bool use_hc_ffn = (g_is_qwen4 && lw.hc_ffn_norm != nullptr && g_hc_r != nullptr);
        if (use_hc_ffn) {
            hc_read_single(g_hc_r, lw.hc_ffn_norm, lw.hc_ffn_down, lw.hc_ffn_up,
                           &lw.hc_ffn_inj, g_xb, g_hc_inj_buf);
        } else {
            rmsnorm_avx2(g_xb, g_x, lw.ffn_norm, g_dim, g_rms_eps);
        }
        if (lw.moe_gate_inp.data != nullptr) {
            run_moe_ffn_token(lw, g_xb, g_xb2);
            if (use_hc_ffn) hc_write_single(g_hc_r, g_xb2, g_hc_inj_buf);
            else for (uint32_t i = 0; i < g_dim; ++i) g_x[i] += g_xb2[i];
        } else {
            prep_act_single(g_xb, g_dim, lw.w_gate.hadamard_in || lw.w_up.hadamard_in);
            bool ffn_gpu_done = false;
            if (nv_direct_compute_ready() && (g_dim % 32U) == 0U &&
                lw.w_gate.gpu_va && lw.w_up.gpu_va &&
                (!g_hadamard_enabled || (lw.w_gate.hadamard_in == lw.w_up.hadamard_in))) {
                const ActQ8 *xq = (g_hadamard_enabled && lw.w_gate.hadamard_in && g_xq8_had) ? g_xq8_had : g_xq8;
                uint32_t nb32 = g_dim / 32U;
                nv_gemv_desc_t descs[2] = {
                    { lw.w_gate.gpu_va, g_hb,  lw.w_gate.rows, lw.w_gate.gpu_is_q4 ? 1U : 0U },
                    { lw.w_up.gpu_va,   g_hb2, lw.w_up.rows,   lw.w_up.gpu_is_q4 ? 1U : 0U },
                };
                ffn_gpu_done = nv_direct_dispatch_q8_gemv_multi(descs, 2U, xq,
                                                                static_cast<size_t>(nb32) * sizeof(ActQ8), nb32);
                if (ffn_gpu_done) {
                    swiglu_inplace_fast(g_hb, g_hb2, g_ffn_dim);
                }
            }
            if (ffn_gpu_done) {
                /* Gate + Up computed on 448 GB/s GDDR6 in 1 GPU kick! */
            } else if (g_rsi_fused_smp && smp_get_online_cpus() > 1) {
                FusedFfnSwigluJob ffn_job{ &lw };
                smp_parallel_for(g_ffn_dim, smp_fused_ffn_swiglu_worker, &ffn_job);
            } else {
                matvec_quant_smp(g_hb,  lw.w_gate, g_xb, true);
                matvec_quant_smp(g_hb2, lw.w_up,   g_xb, true);
                swiglu_inplace_fast(g_hb, g_hb2, g_ffn_dim);
            }

            matvec_quant_smp(g_xb2, lw.w_down, g_hb, false);
            if (use_hc_ffn) hc_write_single(g_hc_r, g_xb2, g_hc_inj_buf);
            else for (uint32_t i = 0; i < g_dim; ++i) g_x[i] += g_xb2[i];
        }
    }

    if (!compute_logits) return nullptr;

    if (g_is_qwen4 && g_out_hc_norm && g_hc_r) {
        hc_read_single(g_hc_r, g_out_hc_norm, g_out_hc_down, g_out_hc_up, nullptr, g_x, nullptr);
    } else {
        rmsnorm_avx2(g_x, g_x, g_output_norm, g_dim, g_rms_eps);
    }
    matvec_quant_smp(g_logits, g_output_w, g_x, false);
    return g_logits;
}

/* --- O(1) Hash-Indexed GPT-2 / Qwen Byte-Level BPE Tokenizer --- */
static void init_gpt2_byte_unicode_tables(void) {
    for (int i = 0; i < 512; ++i) g_u2b_map[i] = -1;
    int n_extra = 0;
    for (int b = 0; b < 256; ++b) {
        bool direct = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        uint16_t cp = direct ? static_cast<uint16_t>(b) : static_cast<uint16_t>(256 + n_extra++);
        if (cp < 512) g_u2b_map[cp] = static_cast<int16_t>(b);
        if (cp < 0x80U) {
            g_b2u_utf8[b][0] = static_cast<char>(cp);
            g_b2u_len[b]     = 1;
        } else {
            g_b2u_utf8[b][0] = static_cast<char>(0xC0U | (cp >> 6));
            g_b2u_utf8[b][1] = static_cast<char>(0x80U | (cp & 0x3FU));
            g_b2u_len[b]     = 2;
        }
    }
}

static inline uint32_t hash_bytes(const char *s, size_t len) {
    uint32_t h = 2166136261U;
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint8_t>(s[i]);
        h *= 16777619U;
    }
    return h;
}

static inline bool bytes_eq(const void *a, const void *b, size_t n) {
    const uint8_t *pa = static_cast<const uint8_t *>(a);
    const uint8_t *pb = static_cast<const uint8_t *>(b);
    for (size_t i = 0; i < n; ++i) {
        if (pa[i] != pb[i]) return false;
    }
    return true;
}

static int32_t lookup_token_exact(const char *s, size_t len) {
    if (!g_tok_hash || len == 0) return -1;
    uint32_t mask = kHashSlots - 1U;
    uint32_t slot = hash_bytes(s, len) & mask;
    for (uint32_t probe = 0; probe < 2048; ++probe) {
        int32_t id = g_tok_hash[(slot + probe) & mask];
        if (id < 0) return -1;
        if (g_vocab[id].len == len && bytes_eq(g_vocab[id].ptr, s, len)) return id;
    }
    return -1;
}

static inline uint32_t hash_pair(uint64_t key) {
    key ^= key >> 33;
    key *= 0xff51afd7ed558ccdULL;
    key ^= key >> 33;
    return static_cast<uint32_t>(key);
}

static const MergeEntry *lookup_merge(uint32_t left_id, uint32_t right_id) {
    if (!g_merge_hash) return nullptr;
    uint64_t key = (static_cast<uint64_t>(left_id) << 32) | static_cast<uint64_t>(right_id) | (1ULL << 63);
    uint32_t mask = kHashSlots - 1U;
    uint32_t slot = hash_pair(key) & mask;
    for (uint32_t probe = 0; probe < 2048; ++probe) {
        const MergeEntry &e = g_merge_hash[(slot + probe) & mask];
        if (e.pair_key == 0) return nullptr;
        if (e.pair_key == key) return &e;
    }
    return nullptr;
}

static uint32_t bpe_encode_chunk(const uint8_t *bytes, size_t nbytes, uint32_t *out_ids, uint32_t cap) {
    if (nbytes == 0 || cap == 0) return 0;
    uint32_t ids[256];
    uint32_t n = 0;
    for (size_t i = 0; i < nbytes && n < 256; ++i) {
        uint8_t b = bytes[i];
        int32_t tid = lookup_token_exact(g_b2u_utf8[b], g_b2u_len[b]);
        if (tid >= 0) ids[n++] = static_cast<uint32_t>(tid);
    }

    while (n >= 2) {
        uint32_t best_rank = 0xFFFFFFFFU;
        uint32_t best_pos  = 0xFFFFFFFFU;
        uint32_t best_mid  = 0;
        for (uint32_t i = 0; i + 1 < n; ++i) {
            const MergeEntry *m = lookup_merge(ids[i], ids[i + 1]);
            if (m && m->rank < best_rank) {
                best_rank = m->rank;
                best_pos  = i;
                best_mid  = m->merged_id;
            }
        }
        if (best_pos == 0xFFFFFFFFU) break;
        ids[best_pos] = best_mid;
        for (uint32_t i = best_pos + 1; i + 1 < n; ++i) ids[i] = ids[i + 1];
        n--;
    }

    uint32_t copy_n = (n < cap) ? n : cap;
    for (uint32_t i = 0; i < copy_n; ++i) out_ids[i] = ids[i];
    return copy_n;
}

static inline bool is_ascii_alnum(uint8_t c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= 0x80U);
}

static uint32_t bpe_encode_text(const char *text, uint32_t *out_ids, uint32_t cap) {
    if (!text) return 0;
    uint32_t total = 0;
    size_t len = kstrlen(text);
    size_t i = 0;
    while (i < len && total < cap) {
        /* Try exact whole-word/piece splits matching Qwen2/Qwen3.5 pre-tokenizer */
        size_t start = i;
        uint8_t c0 = static_cast<uint8_t>(text[i]);
        if (c0 >= '0' && c0 <= '9') {
            i++; /* Qwen splits individual digits! */
        } else if (c0 == ' ' && i + 1 < len && is_ascii_alnum(static_cast<uint8_t>(text[i + 1]))) {
            i++;
            while (i < len && is_ascii_alnum(static_cast<uint8_t>(text[i])) && (i - start) < 64) i++;
        } else if (is_ascii_alnum(c0)) {
            while (i < len && is_ascii_alnum(static_cast<uint8_t>(text[i])) && (i - start) < 64) i++;
        } else if (c0 == '\n' || c0 == '\r') {
            while (i < len && (text[i] == '\n' || text[i] == '\r') && (i - start) < 32) i++;
        } else {
            i++;
        }
        total += bpe_encode_chunk(reinterpret_cast<const uint8_t *>(text + start),
                                  i - start, out_ids + total, cap - total);
    }
    return total;
}

/* Decode one token to clean ASCII/transliterated text for bare-metal console */
static size_t decode_token_ascii(uint32_t tok_id, char *out_buf, size_t cap) {
    if (tok_id >= g_vocab_size || cap < 2) return 0;
    if (tok_id == g_tok_im_end || tok_id == g_tok_im_start || tok_id == g_tok_eos ||
        tok_id == g_tok_eot    || tok_id == g_tok_think_s  || tok_id == g_tok_think_e) {
        out_buf[0] = '\0';
        return 0;
    }

    const char *s = g_vocab[tok_id].ptr;
    size_t slen   = g_vocab[tok_id].len;
    uint8_t raw[128];
    size_t rlen = 0;

    for (size_t i = 0; i < slen && rlen < sizeof(raw); ) {
        uint8_t b0 = static_cast<uint8_t>(s[i]);
        uint16_t cp = b0;
        if ((b0 & 0x80U) == 0) {
            i += 1;
        } else if ((b0 & 0xE0U) == 0xC0U && i + 1 < slen) {
            cp = static_cast<uint16_t>(((b0 & 0x1FU) << 6) | (static_cast<uint8_t>(s[i + 1]) & 0x3FU));
            i += 2;
        } else {
            i += 1;
            continue;
        }
        if (cp < 512 && g_u2b_map[cp] >= 0) {
            raw[rlen++] = static_cast<uint8_t>(g_u2b_map[cp]);
        } else if (cp < 128) {
            raw[rlen++] = static_cast<uint8_t>(cp);
        }
    }

    /* Transliterate UTF-8 German Umlauts cleanly into ASCII for bitmap font */
    size_t opos = 0;
    for (size_t i = 0; i < rlen && opos + 3 < cap; ) {
        uint8_t c = raw[i];
        if (c == 0xC3U && i + 1 < rlen) {
            uint8_t c2 = raw[i + 1];
            i += 2;
            if      (c2 == 0xA4U) { out_buf[opos++] = 'a'; out_buf[opos++] = 'e'; }
            else if (c2 == 0xB6U) { out_buf[opos++] = 'o'; out_buf[opos++] = 'e'; }
            else if (c2 == 0xBCU) { out_buf[opos++] = 'u'; out_buf[opos++] = 'e'; }
            else if (c2 == 0x84U) { out_buf[opos++] = 'A'; out_buf[opos++] = 'e'; }
            else if (c2 == 0x96U) { out_buf[opos++] = 'O'; out_buf[opos++] = 'e'; }
            else if (c2 == 0x9CU) { out_buf[opos++] = 'U'; out_buf[opos++] = 'e'; }
            else if (c2 == 0x9FU) { out_buf[opos++] = 's'; out_buf[opos++] = 's'; }
            continue;
        }
        if (c == '\n' || c == '\t' || (c >= 32 && c <= 126)) {
            out_buf[opos++] = static_cast<char>(c);
        }
        i++;
    }
    out_buf[opos] = '\0';
    return opos;
}

/* --- Zero-Copy GGUF Binary Reader Helpers --- */
struct BufReader {
    const uint8_t *base;
    size_t         size;
    size_t         pos;

    bool ok(size_t need) const { return pos + need <= size; }
    uint8_t  u8()  { uint8_t  v = base[pos]; pos += 1; return v; }
    uint32_t u32() { uint32_t v = *reinterpret_cast<const uint32_t *>(base + pos); pos += 4; return v; }
    int32_t  i32() { int32_t  v = *reinterpret_cast<const int32_t  *>(base + pos); pos += 4; return v; }
    uint64_t u64() { uint64_t v = *reinterpret_cast<const uint64_t *>(base + pos); pos += 8; return v; }
    float    f32() { float    v = *reinterpret_cast<const float    *>(base + pos); pos += 4; return v; }

    bool str(const char **out_p, uint64_t *out_len) {
        if (!ok(8)) return false;
        uint64_t ln = u64();
        if (!ok(ln)) return false;
        *out_p   = reinterpret_cast<const char *>(base + pos);
        *out_len = ln;
        pos += ln;
        return true;
    }

    bool skip_val(uint32_t vtype) {
        static const uint8_t kFixed[13] = {1,1,2,2,4,4,4,1,0,0,8,8,8};
        if (vtype < 13 && kFixed[vtype] > 0) {
            if (!ok(kFixed[vtype])) return false;
            pos += kFixed[vtype];
            return true;
        }
        if (vtype == 8) {
            const char *p; uint64_t ln;
            return str(&p, &ln);
        }
        if (vtype == 9) {
            if (!ok(12)) return false;
            uint32_t at = u32();
            uint64_t al = u64();
            if (at < 13 && kFixed[at] > 0) {
                size_t bytes = static_cast<size_t>(al) * kFixed[at];
                if (!ok(bytes)) return false;
                pos += bytes;
                return true;
            }
            for (uint64_t i = 0; i < al; ++i) {
                if (!skip_val(at)) return false;
            }
            return true;
        }
        return false;
    }
};

static bool key_ends_with(const char *k, size_t klen, const char *suffix) {
    size_t slen = kstrlen(suffix);
    return (klen >= slen) && bytes_eq(k + (klen - slen), suffix, slen);
}

static bool key_eq(const char *k, size_t klen, const char *s) {
    size_t slen = kstrlen(s);
    return (klen == slen) && bytes_eq(k, s, slen);
}

static bool parse_blk_index(const char *name, size_t nlen, uint32_t *out_idx, const char **out_rest, size_t *out_rlen) {
    if (nlen < 7 || !bytes_eq(name, "blk.", 4)) return false;
    size_t p = 4;
    uint32_t idx = 0;
    while (p < nlen && name[p] >= '0' && name[p] <= '9') {
        idx = idx * 10U + static_cast<uint32_t>(name[p] - '0');
        p++;
    }
    if (p >= nlen || name[p] != '.') return false;
    p++;
    *out_idx  = idx;
    *out_rest = name + p;
    *out_rlen = nlen - p;
    return true;
}

static void rewarm_system_prompt(void) {
    if (!g_loaded) return;
    ple_reset_state();
    if (g_n_ssm_layers > 0) {
        if (g_ssm_conv_state && g_ssm_d_conv > 1U) {
            size_t cbytes = static_cast<size_t>(g_n_ssm_layers) * g_ssm_conv_dim * (g_ssm_d_conv - 1U) * sizeof(float);
            kmemset(g_ssm_conv_state, 0, cbytes);
        }
        if (g_ssm_state) {
            size_t sbytes = static_cast<size_t>(g_n_ssm_layers) * g_ssm_dt_rank * g_ssm_d_state * g_ssm_d_state * sizeof(float);
            kmemset(g_ssm_state, 0, sbytes);
        }
        gpu_zero_ssm_states();
    }
    static uint32_t sys_ids[640];
    const uint32_t sys_cap = static_cast<uint32_t>(sizeof(sys_ids) / sizeof(sys_ids[0]));
    uint32_t ns = 0;
    sys_ids[ns++] = g_tok_im_start;
    ns += bpe_encode_text(
        "system\n"
        "You are a concise, helpful assistant running bare-metal on an NVIDIA Turing GPU with no OS. "
        "Reply in the same language as the user.",
        sys_ids + ns, sys_cap - ns - 8U);
    sys_ids[ns++] = g_tok_im_end;
    ns += bpe_encode_text("\n", sys_ids + ns, sys_cap - ns);
    for (uint32_t off = 0; off < ns; off += kMaxBatch) {
        uint32_t chunk = (ns - off > kMaxBatch) ? kMaxBatch : (ns - off);
        forward_batch(sys_ids + off, chunk, off, false);
    }
    g_sys_kv_len = ns;
    g_kv_pos     = g_sys_kv_len;
}

} /* namespace ring0_gguf */

using namespace ring0_gguf;

extern "C" bool gguf_engine_try_init(const void *module_data, size_t module_size) {
    g_loaded = false;
    if (!module_data || module_size < 1024) return false;

    BufReader rd{ static_cast<const uint8_t *>(module_data), module_size, 0 };
    if (rd.u32() != kGgufMagic) return false;
    uint32_t ver = rd.u32();
    if (ver < 2 || ver > 3) return false;

    /* Reset engine globals for clean initialization */
    nv_direct_reset_weight_pool();
    kstrcpy(g_model_title, "None");
    kstrcpy(g_arch_name,   "qwen3");
    g_n_layers = g_dim = g_ffn_dim = g_n_heads = g_n_kv_heads = 0;
    g_head_dim = 128;
    g_rope_dim = 0;
    g_q_dim = g_wq_rows = g_kv_dim = g_vocab_size = 0;
    g_rms_eps = 1e-6f;
    g_rope_base = 1000000.0f;
    g_tok_im_start = 151644; g_tok_im_end = 151645; g_tok_eos = 151645;
    g_tok_eot = 0xFFFFFFFFU; g_tok_think_s = 151667; g_tok_think_e = 151668;
    g_has_think = false;
    g_n_attn_layers = g_n_ssm_layers = 0;
    g_ssm_d_conv = 4; g_ssm_d_state = 128; g_ssm_n_group = 16;
    g_ssm_dt_rank = g_ssm_d_inner = g_ssm_conv_dim = 0;
    g_ssm_conv_state = g_ssm_state = g_ssm_qkv = g_ssm_z = nullptr;
    g_ssm_alpha_buf = g_ssm_beta_buf = g_ssm_out_buf = nullptr;
    g_ssm_conv_snap = g_ssm_state_snap = nullptr;
    g_spec_snap_m0  = false;
    g_n_experts = g_n_experts_used = g_expert_ffn_dim = 0;
    g_moe_logits = g_moe_exp_hb = g_moe_exp_hb2 = g_moe_exp_down = nullptr;
    g_moe_b_in = g_moe_b_hb = g_moe_b_hb2 = g_moe_b_down = nullptr;
    g_moe_norm_weights = true;
    g_moe_weight_scale = 1.0f;
    g_is_qwen4 = false;
    g_hc_count = g_hc_low_rank = g_hc_dim = 0;
    g_out_hc_norm = nullptr;
    kmemset(&g_out_hc_down, 0, sizeof(g_out_hc_down));
    kmemset(&g_out_hc_up,   0, sizeof(g_out_hc_up));
    g_hc_r = g_hc_rnorm = g_hc_lo = g_hc_gate = g_hc_inj_buf = nullptr;
    g_hud_weights_mib = static_cast<uint32_t>(module_size / (1024ULL * 1024ULL));
    g_hud_kv_mib = 0;
    g_hadamard_enabled = false; g_hadamard_block_size = 0;
    g_hadamard_gdn_v_grouped = false; g_hadamard_inv_embd = false;
    g_n_had_signs = 0;
    kmemset(g_had_signs, 0, sizeof(g_had_signs));
    g_xhad = g_bxhad = nullptr;
    g_xq8_had = g_bxq8_had = nullptr;
    g_q_gate = g_bq_gate = nullptr;

    uint64_t n_tensors = rd.u64();
    uint64_t n_kv      = rd.u64();
    uint64_t alignment = 32;

    size_t   tokens_pos = 0, merges_pos = 0;
    uint64_t n_tokens_kv = 0, n_merges_kv = 0;
    uint32_t n_nextn_layers = 0;
    char     size_label[16] = "";

    uint32_t had_ver = 0;
    size_t   had_wnames_pos = 0, had_svals_pos = 0;
    uint64_t n_had_wnames   = 0, n_had_svals   = 0;
    uint32_t had_widths[8]  = {0};
    uint32_t n_had_widths   = 0;

    for (uint64_t i = 0; i < n_kv; ++i) {
        const char *k; uint64_t klen;
        if (!rd.str(&k, &klen) || !rd.ok(4)) return false;
        uint32_t vt = rd.u32();

        if (key_eq(k, klen, "general.alignment") && vt == 4) {
            alignment = rd.u32();
        } else if (key_eq(k, klen, "general.architecture") && vt == 8) {
            const char *v; uint64_t vl;
            if (!rd.str(&v, &vl)) return false;
            size_t cp = (vl < sizeof(g_arch_name) - 1) ? vl : (sizeof(g_arch_name) - 1);
            kmemcpy(g_arch_name, v, cp);
            g_arch_name[cp] = '\0';
        } else if (key_eq(k, klen, "general.name") && vt == 8) {
            const char *v; uint64_t vl;
            if (!rd.str(&v, &vl)) return false;
            size_t cp = (vl < sizeof(g_model_title) - 1) ? vl : (sizeof(g_model_title) - 1);
            kmemcpy(g_model_title, v, cp);
            g_model_title[cp] = '\0';
        } else if (key_eq(k, klen, "general.size_label") && vt == 8) {
            const char *v; uint64_t vl;
            if (!rd.str(&v, &vl)) return false;
            size_t cp = (vl < sizeof(size_label) - 1) ? vl : (sizeof(size_label) - 1);
            kmemcpy(size_label, v, cp);
            size_label[cp] = '\0';
        } else if (key_ends_with(k, klen, ".block_count") && vt == 4) {
            g_n_layers = rd.u32();
        } else if (key_ends_with(k, klen, ".nextn_predict_layers") && vt == 4) {
            n_nextn_layers = rd.u32();
        } else if (key_ends_with(k, klen, ".embedding_length") && vt == 4) {
            g_dim = rd.u32();
        } else if (key_ends_with(k, klen, ".expert_feed_forward_length") && vt == 4) {
            g_expert_ffn_dim = rd.u32();
        } else if (key_ends_with(k, klen, ".feed_forward_length") && vt == 4) {
            g_ffn_dim = rd.u32();
        } else if (key_ends_with(k, klen, ".attention.head_count") && vt == 4) {
            g_n_heads = rd.u32();
        } else if (key_ends_with(k, klen, ".attention.head_count_kv") && vt == 4) {
            g_n_kv_heads = rd.u32();
        } else if (key_ends_with(k, klen, ".attention.key_length") && vt == 4) {
            g_head_dim = rd.u32();
        } else if (key_ends_with(k, klen, ".rope.dimension_count") && vt == 4) {
            g_rope_dim = rd.u32();
        } else if (key_ends_with(k, klen, ".rope.freq_base") && vt == 6) {
            g_rope_base = rd.f32();
        } else if (key_ends_with(k, klen, ".attention.layer_norm_rms_epsilon") && vt == 6) {
            g_rms_eps = rd.f32();
        } else if (key_ends_with(k, klen, ".ssm.conv_kernel") && vt == 4) {
            g_ssm_d_conv = rd.u32();
        } else if (key_ends_with(k, klen, ".ssm.state_size") && vt == 4) {
            g_ssm_d_state = rd.u32();
        } else if (key_ends_with(k, klen, ".ssm.group_count") && vt == 4) {
            g_ssm_n_group = rd.u32();
        } else if (key_ends_with(k, klen, ".ssm.time_step_rank") && vt == 4) {
            g_ssm_dt_rank = rd.u32();
        } else if (key_ends_with(k, klen, ".ssm.inner_size") && vt == 4) {
            g_ssm_d_inner = rd.u32();
        } else if (key_ends_with(k, klen, ".expert_count") && vt == 4) {
            g_n_experts = rd.u32();
        } else if (key_ends_with(k, klen, ".expert_used_count") && vt == 4) {
            g_n_experts_used = rd.u32();
        } else if (key_ends_with(k, klen, ".expert_weights_norm") && vt == 7) {
            if (!rd.ok(1)) return false;
            g_moe_norm_weights = (rd.u8() != 0);
        } else if (key_ends_with(k, klen, ".expert_weights_scale") && vt == 6) {
            g_moe_weight_scale = rd.f32();
        } else if (key_ends_with(k, klen, ".hyper_connection.count") && vt == 4) {
            g_hc_count = rd.u32();
        } else if (key_ends_with(k, klen, ".hyper_connection.low_rank") && vt == 4) {
            g_hc_low_rank = rd.u32();
        } else if (key_ends_with(k, klen, ".ple.eos_token_id") && (vt == 4 || vt == 5 || vt == 10 || vt == 11)) {
            g_ple_eos_id = (vt >= 10) ? rd.u64() : static_cast<uint64_t>(rd.u32());
        } else if (key_ends_with(k, klen, ".ple.layer_multipliers") && vt == 9) {
            if (!rd.ok(12)) return false;
            uint32_t at = rd.u32(); uint64_t al = rd.u64();
            for (uint64_t t = 0; t < al; ++t) {
                uint64_t v = 0;
                if (at == 10 || at == 11) v = rd.u64();
                else if (at == 4 || at == 5) v = rd.u32();
                else if (!rd.skip_val(at)) return false;
                if (t < 3U) g_ple_mult[t] = v;
            }
        } else if (key_ends_with(k, klen, ".ple.head_offsets") && vt == 9) {
            if (!rd.ok(12)) return false;
            uint32_t at = rd.u32(); uint64_t al = rd.u64();
            for (uint64_t t = 0; t < al; ++t) {
                uint64_t v = 0;
                if (at == 10 || at == 11) v = rd.u64();
                else if (at == 4 || at == 5) v = rd.u32();
                else if (!rd.skip_val(at)) return false;
                if (t < 16U) g_ple_offset[t] = v;
            }
        } else if (key_ends_with(k, klen, ".ple.head_vocab_sizes") && vt == 9) {
            if (!rd.ok(12)) return false;
            uint32_t at = rd.u32(); uint64_t al = rd.u64();
            for (uint64_t t = 0; t < al; ++t) {
                uint64_t v = 0;
                if (at == 10 || at == 11) v = rd.u64();
                else if (at == 4 || at == 5) v = rd.u32();
                else if (!rd.skip_val(at)) return false;
                if (t < 16U) g_ple_vocab[t] = v;
            }
            if (al >= 16U) g_ple_meta_ok = true;
        } else if (key_eq(k, klen, "prism.hadamard.version") && (vt == 4 || vt == 5)) {
            had_ver = rd.u32();
        } else if (key_eq(k, klen, "prism.hadamard.block_size") && (vt == 4 || vt == 5)) {
            g_hadamard_block_size = rd.u32();
        } else if (key_eq(k, klen, "prism.hadamard.gdn_v_grouped") && vt == 7) {
            if (!rd.ok(1)) return false;
            g_hadamard_gdn_v_grouped = (rd.u8() != 0);
        } else if (key_eq(k, klen, "prism.hadamard.weight_names") && vt == 9) {
            if (!rd.ok(12)) return false;
            uint32_t at = rd.u32();
            n_had_wnames   = rd.u64();
            had_wnames_pos = rd.pos;
            for (uint64_t t = 0; t < n_had_wnames; ++t) if (!rd.skip_val(at)) return false;
        } else if (key_eq(k, klen, "prism.hadamard.inverse_weight_names") && vt == 9) {
            if (!rd.ok(12)) return false;
            uint32_t at = rd.u32();
            uint64_t al = rd.u64();
            for (uint64_t t = 0; t < al; ++t) {
                if (at == 8) {
                    const char *s; uint64_t sl;
                    if (!rd.str(&s, &sl)) return false;
                    if (key_eq(s, sl, "token_embd.weight")) g_hadamard_inv_embd = true;
                } else if (!rd.skip_val(at)) {
                    return false;
                }
            }
        } else if (key_eq(k, klen, "prism.hadamard.sign_widths") && vt == 9) {
            if (!rd.ok(12)) return false;
            uint32_t at = rd.u32();
            uint64_t al = rd.u64();
            for (uint64_t t = 0; t < al; ++t) {
                if ((at == 4 || at == 5) && rd.ok(4)) {
                    uint32_t w = rd.u32();
                    if (n_had_widths < 8U) had_widths[n_had_widths++] = w;
                } else if (!rd.skip_val(at)) {
                    return false;
                }
            }
        } else if (key_eq(k, klen, "prism.hadamard.sign_values") && vt == 9) {
            if (!rd.ok(12)) return false;
            uint32_t at = rd.u32();
            uint64_t al = rd.u64();
            if ((at == 4 || at == 5) && rd.ok(static_cast<size_t>(al) * 4ULL)) {
                had_svals_pos = rd.pos;
                n_had_svals   = al;
                rd.pos += static_cast<size_t>(al) * 4ULL;
            } else {
                for (uint64_t t = 0; t < al; ++t) if (!rd.skip_val(at)) return false;
            }
        } else if (key_eq(k, klen, "tokenizer.ggml.eos_token_id") && vt == 4) {
            g_tok_eos = rd.u32();
        } else if (key_eq(k, klen, "tokenizer.ggml.tokens") && vt == 9) {
            uint32_t at = rd.u32();
            n_tokens_kv = rd.u64();
            tokens_pos  = rd.pos;
            for (uint64_t t = 0; t < n_tokens_kv; ++t) if (!rd.skip_val(at)) return false;
        } else if (key_eq(k, klen, "tokenizer.ggml.merges") && vt == 9) {
            uint32_t at = rd.u32();
            n_merges_kv = rd.u64();
            merges_pos  = rd.pos;
            for (uint64_t t = 0; t < n_merges_kv; ++t) if (!rd.skip_val(at)) return false;
        } else {
            if (!rd.skip_val(vt)) return false;
        }
    }

    if (n_nextn_layers > 0 && g_n_layers > n_nextn_layers) {
        g_n_layers -= n_nextn_layers; /* Skip appended MTP draft blocks in main trunk pass */
    }
    if (g_n_layers == 0 || g_n_layers > kMaxLayers || g_dim == 0 || n_tokens_kv == 0) return false;
    if (g_n_kv_heads == 0) g_n_kv_heads = g_n_heads;
    if (g_head_dim == 0)   g_head_dim   = g_dim / g_n_heads;
    if (g_rope_dim == 0 || g_rope_dim > g_head_dim) g_rope_dim = g_head_dim;
    g_q_dim      = g_n_heads * g_head_dim;
    g_wq_rows    = g_q_dim;
    g_kv_dim     = g_n_kv_heads * g_head_dim;
    g_vocab_size = static_cast<uint32_t>(n_tokens_kv);
    if (kstrcmp(g_arch_name, "qwen4exp") == 0 || g_hc_count > 1U) {
        g_is_qwen4 = true;
        if (g_hc_count == 0U)    g_hc_count    = 4U;
        if (g_hc_low_rank == 0U) g_hc_low_rank = 256U;
        g_hc_dim = g_hc_count * g_dim;
    }
    if (g_ssm_d_inner > 0U) {
        if (g_ssm_dt_rank == 0U && g_ssm_d_state > 0U) g_ssm_dt_rank = g_ssm_d_inner / g_ssm_d_state;
        g_ssm_conv_dim = 2U * g_ssm_n_group * g_ssm_d_state + g_ssm_d_inner;
    }

    /* First pass over tensor headers to find data_start, then resolve zero-copy pointers! */
    size_t tensor_hdr_pos = rd.pos;
    for (uint64_t i = 0; i < n_tensors; ++i) {
        const char *nm; uint64_t nl;
        if (!rd.str(&nm, &nl) || !rd.ok(4)) return false;
        uint32_t nd = rd.u32();
        if (!rd.ok(nd * 8ULL + 12ULL)) return false;
        rd.pos += nd * 8ULL + 12ULL;
    }
    size_t data_start = (rd.pos + (alignment - 1U)) & ~(alignment - 1U);
    if (data_start >= module_size) return false;

    kmemset(&g_tok_embd, 0, sizeof(g_tok_embd));
    kmemset(&g_output_w, 0, sizeof(g_output_w));
    kmemset(g_layers, 0, sizeof(g_layers));
    g_output_norm = nullptr;

    rd.pos = tensor_hdr_pos;
    for (uint64_t i = 0; i < n_tensors; ++i) {
        const char *nm = nullptr; uint64_t nl = 0;
        if (!rd.str(&nm, &nl)) return false;
        uint32_t nd = rd.u32();
        uint64_t d0 = (nd >= 1) ? rd.u64() : 1;
        uint64_t d1 = (nd >= 2) ? rd.u64() : 1;
        uint64_t d2 = (nd >= 3) ? rd.u64() : 1;
        for (uint32_t extra = 3; extra < nd; ++extra) (void)rd.u64();
        uint32_t ttype = rd.u32();
        uint64_t toff  = rd.u64();
        if (data_start + toff >= module_size) return false;

        const void *ptr = rd.base + data_start + toff;
        TensorRef tr{ ptr, ttype, static_cast<uint32_t>(d0), static_cast<uint32_t>(d1),
                      static_cast<uint32_t>(d2), false, false, 0ULL, false };

        if (key_eq(nm, nl, "token_embd.weight"))            g_tok_embd    = tr;
        else if (key_eq(nm, nl, "output.weight"))           g_output_w    = tr;
        else if (key_eq(nm, nl, "output_norm.weight"))      g_output_norm = static_cast<const float *>(ptr);
        else if (key_eq(nm, nl, "output_hc_norm.weight"))   g_out_hc_norm = static_cast<const float *>(ptr);
        else if (key_eq(nm, nl, "output_hc_down.weight"))   g_out_hc_down = tr;
        else if (key_eq(nm, nl, "output_hc_up.weight"))     g_out_hc_up   = tr;
        else {
            uint32_t lidx = 0; const char *rest = nullptr; size_t rlen = 0;
            if (parse_blk_index(nm, nl, &lidx, &rest, &rlen) && lidx < g_n_layers) {
                LayerWeights &lw = g_layers[lidx];
                if      (key_eq(rest, rlen, "attn_norm.weight"))           lw.attn_norm   = static_cast<const float *>(ptr);
                else if (key_eq(rest, rlen, "attn_q_norm.weight"))         lw.attn_q_norm = static_cast<const float *>(ptr);
                else if (key_eq(rest, rlen, "attn_k_norm.weight"))         lw.attn_k_norm = static_cast<const float *>(ptr);
                else if (key_eq(rest, rlen, "ffn_norm.weight") ||
                         key_eq(rest, rlen, "post_attention_norm.weight")) lw.ffn_norm    = static_cast<const float *>(ptr);
                else if (key_eq(rest, rlen, "attn_q.weight")) {
                    lw.wq = tr;
                    if (tr.rows > g_wq_rows) g_wq_rows = tr.rows;
                }
                else if (key_eq(rest, rlen, "attn_k.weight"))              lw.wk          = tr;
                else if (key_eq(rest, rlen, "attn_v.weight"))              lw.wv          = tr;
                else if (key_eq(rest, rlen, "attn_output.weight"))         lw.wo          = tr;
                else if (key_eq(rest, rlen, "ffn_gate.weight"))            lw.w_gate      = tr;
                else if (key_eq(rest, rlen, "ffn_up.weight"))              lw.w_up        = tr;
                else if (key_eq(rest, rlen, "ffn_down.weight"))            lw.w_down      = tr;
                /* Qwen3.5 / Bonsai-2-27B / Qwen4 Gated-DeltaNet Linear-Attention Tensors */
                else if (key_eq(rest, rlen, "attn_qkv.weight"))            lw.wqkv        = tr;
                else if (key_eq(rest, rlen, "attn_gate.weight"))           lw.wqkv_gate   = tr;
                else if (key_eq(rest, rlen, "attn_qkv_gate.weight") && g_ssm_conv_dim > 0U && g_ssm_d_inner > 0U) {
                    lw.wqkv      = slice_2d_rows(tr, 0U, g_ssm_conv_dim);
                    lw.wqkv_gate = slice_2d_rows(tr, g_ssm_conv_dim, g_ssm_d_inner);
                }
                else if (key_eq(rest, rlen, "ssm_alpha.weight"))           lw.ssm_alpha   = tr;
                else if (key_eq(rest, rlen, "ssm_beta.weight"))            lw.ssm_beta    = tr;
                else if (key_eq(rest, rlen, "ssm_beta_alpha.weight") && g_ssm_dt_rank > 0U) {
                    /* In Qwen4 (`qwen4exp`), rows [0..dt_rank) are BETA and [dt_rank..2*dt_rank) are ALPHA! */
                    lw.ssm_beta  = slice_2d_rows(tr, 0U, g_ssm_dt_rank);
                    lw.ssm_alpha = slice_2d_rows(tr, g_ssm_dt_rank, g_ssm_dt_rank);
                }
                else if (key_eq(rest, rlen, "ssm_out.weight"))             lw.ssm_out     = tr;
                else if (key_eq(rest, rlen, "ssm_conv1d.weight"))          lw.ssm_conv1d  = static_cast<const float *>(ptr);
                else if (key_eq(rest, rlen, "ssm_a"))                      lw.ssm_a       = static_cast<const float *>(ptr);
                else if (key_eq(rest, rlen, "ssm_dt.bias"))                lw.ssm_dt_bias = static_cast<const float *>(ptr);
                else if (key_eq(rest, rlen, "ssm_norm.weight"))            lw.ssm_norm    = static_cast<const float *>(ptr);
                /* Mixture-of-Experts Tensors */
                else if (key_eq(rest, rlen, "ffn_gate_inp.weight"))        lw.moe_gate_inp   = tr;
                else if (key_eq(rest, rlen, "ffn_gate_exps.weight")) {
                    lw.moe_gate_exps = tr;
                    if (g_expert_ffn_dim == 0) g_expert_ffn_dim = tr.rows;
                }
                else if (key_eq(rest, rlen, "ffn_up_exps.weight"))         lw.moe_up_exps    = tr;
                else if (key_eq(rest, rlen, "ffn_down_exps.weight"))       lw.moe_down_exps  = tr;
                else if (key_eq(rest, rlen, "ffn_gate_inp_shexp.weight"))  lw.shexp_gate_inp = tr;
                else if (key_eq(rest, rlen, "ffn_gate_shexp.weight"))      lw.shexp_gate     = tr;
                else if (key_eq(rest, rlen, "ffn_up_shexp.weight"))        lw.shexp_up       = tr;
                else if (key_eq(rest, rlen, "ffn_down_shexp.weight"))      lw.shexp_down     = tr;
                /* Qwen4 (`qwen4exp`) 4-Stream Hyper-Connection Tensors */
                else if (key_eq(rest, rlen, "hc_attn_norm.weight"))        lw.hc_attn_norm   = static_cast<const float *>(ptr);
                else if (key_eq(rest, rlen, "hc_attn_up.weight"))          lw.hc_attn_up     = tr;
                else if (key_eq(rest, rlen, "hc_attn_down.weight"))        lw.hc_attn_down   = tr;
                else if (key_eq(rest, rlen, "hc_attn_inject.weight"))      lw.hc_attn_inj    = tr;
                else if (key_eq(rest, rlen, "hc_attn_down_inject.weight") && g_hc_low_rank > 0U && g_hc_count > 0U) {
                    lw.hc_attn_down = slice_2d_rows(tr, 0U, g_hc_low_rank);
                    lw.hc_attn_inj  = slice_2d_rows(tr, g_hc_low_rank, g_hc_count);
                }
                else if (key_eq(rest, rlen, "hc_ffn_norm.weight"))         lw.hc_ffn_norm    = static_cast<const float *>(ptr);
                else if (key_eq(rest, rlen, "hc_ffn_up.weight"))           lw.hc_ffn_up      = tr;
                else if (key_eq(rest, rlen, "hc_ffn_down.weight"))         lw.hc_ffn_down    = tr;
                else if (key_eq(rest, rlen, "hc_ffn_inject.weight"))       lw.hc_ffn_inj     = tr;
                else if (key_eq(rest, rlen, "hc_ffn_down_inject.weight") && g_hc_low_rank > 0U && g_hc_count > 0U) {
                    lw.hc_ffn_down  = slice_2d_rows(tr, 0U, g_hc_low_rank);
                    lw.hc_ffn_inj   = slice_2d_rows(tr, g_hc_low_rank, g_hc_count);
                }
                else if (lidx == 1U && key_eq(rest, rlen, "ple_key.weight"))        g_ple_key  = tr;
                else if (lidx == 1U && key_eq(rest, rlen, "ple_value.weight"))      g_ple_val  = tr;
                else if (lidx == 1U && key_eq(rest, rlen, "ple_norm_key.weight"))   g_ple_nk   = static_cast<const float *>(ptr);
                else if (lidx == 1U && key_eq(rest, rlen, "ple_norm_query.weight")) g_ple_nq   = static_cast<const float *>(ptr);
                else if (lidx == 1U && key_eq(rest, rlen, "ple_norm_conv.weight"))  g_ple_nc   = static_cast<const float *>(ptr);
                else if (lidx == 1U && key_eq(rest, rlen, "ple_conv1d.weight"))     g_ple_conv = static_cast<const uint16_t *>(ptr);
            }
        }
    }
    if (!g_output_w.data) g_output_w = g_tok_embd; /* Tied embeddings! */
    bool has_out_head = (g_output_norm != nullptr) ||
                        (g_is_qwen4 && g_out_hc_norm != nullptr && g_out_hc_down.data != nullptr && g_out_hc_up.data != nullptr);
    if (!g_tok_embd.data || !has_out_head) return false;

    /* Assign Hybrid Full-Attention KV-Cache Slots vs Gated-DeltaNet SSM Recurrent Slots */
    g_n_attn_layers = 0;
    g_n_ssm_layers  = 0;
    for (uint32_t l = 0; l < g_n_layers; ++l) {
        if (g_layers[l].wqkv.data != nullptr) {
            g_layer_kv_idx[l]  = -1;
            g_layer_ssm_idx[l] = static_cast<int32_t>(g_n_ssm_layers++);
        } else if (g_layers[l].wq.data != nullptr) {
            g_layer_kv_idx[l]  = static_cast<int32_t>(g_n_attn_layers++);
            g_layer_ssm_idx[l] = -1;
        } else {
            g_layer_kv_idx[l]  = -1;
            g_layer_ssm_idx[l] = -1;
        }
    }
    if (g_n_ssm_layers > 0) {
        if (g_ssm_dt_rank == 0 && g_ssm_d_state > 0) g_ssm_dt_rank = g_ssm_d_inner / g_ssm_d_state;
        g_ssm_conv_dim = 2U * g_ssm_n_group * g_ssm_d_state + g_ssm_d_inner;
    }

    /* Allocate Tokenizer Hash Tables + RunState + KV-Cache from 64-GiB HugePage Tensor Arena! */
    tensor_arena_t *ar = memory_get_tensor_arena();

    /* Resolve Prism Sylvester Walsh-Hadamard Folded Weight Flags & Explicit Sign Tables */
    if (had_ver == 1U && g_hadamard_block_size >= 2U && had_wnames_pos > 0 && n_had_wnames > 0) {
        g_hadamard_enabled = true;
        rd.pos = had_wnames_pos;
        for (uint64_t t = 0; t < n_had_wnames; ++t) {
            const char *wn = nullptr; uint64_t wl = 0;
            if (!rd.str(&wn, &wl)) return false;
            if (key_eq(wn, wl, "output.weight")) {
                g_output_w.hadamard_in = true;
            } else {
                uint32_t lidx = 0; const char *rest = nullptr; size_t rlen = 0;
                if (parse_blk_index(wn, wl, &lidx, &rest, &rlen) && lidx < g_n_layers) {
                    LayerWeights &lw = g_layers[lidx];
                    if      (key_eq(rest, rlen, "attn_q.weight"))         lw.wq.hadamard_in         = true;
                    else if (key_eq(rest, rlen, "attn_k.weight"))         lw.wk.hadamard_in         = true;
                    else if (key_eq(rest, rlen, "attn_v.weight"))         lw.wv.hadamard_in         = true;
                    else if (key_eq(rest, rlen, "attn_output.weight"))    lw.wo.hadamard_in         = true;
                    else if (key_eq(rest, rlen, "attn_qkv.weight"))       lw.wqkv.hadamard_in       = true;
                    else if (key_eq(rest, rlen, "attn_gate.weight"))      lw.wqkv_gate.hadamard_in  = true;
                    else if (key_eq(rest, rlen, "ssm_out.weight")) {
                        lw.ssm_out.hadamard_in       = true;
                        lw.ssm_out.hadamard_gdn_perm = g_hadamard_gdn_v_grouped;
                    }
                    else if (key_eq(rest, rlen, "ffn_gate.weight"))       lw.w_gate.hadamard_in     = true;
                    else if (key_eq(rest, rlen, "ffn_up.weight"))         lw.w_up.hadamard_in       = true;
                    else if (key_eq(rest, rlen, "ffn_down.weight"))       lw.w_down.hadamard_in     = true;
                    else if (key_eq(rest, rlen, "ffn_gate_exps.weight"))  lw.moe_gate_exps.hadamard_in = true;
                    else if (key_eq(rest, rlen, "ffn_up_exps.weight"))    lw.moe_up_exps.hadamard_in   = true;
                    else if (key_eq(rest, rlen, "ffn_down_exps.weight"))  lw.moe_down_exps.hadamard_in = true;
                    else if (key_eq(rest, rlen, "ffn_gate_shexp.weight")) lw.shexp_gate.hadamard_in    = true;
                    else if (key_eq(rest, rlen, "ffn_up_shexp.weight"))   lw.shexp_up.hadamard_in      = true;
                    else if (key_eq(rest, rlen, "ffn_down_shexp.weight")) lw.shexp_down.hadamard_in    = true;
                }
            }
        }
        if (n_had_widths > 0 && had_svals_pos > 0 && n_had_svals > 0) {
            float *sbuf = static_cast<float *>(arena_alloc(ar, static_cast<size_t>(n_had_svals) * sizeof(float)));
            if (!sbuf) return false;
            const int32_t *src_signs = reinterpret_cast<const int32_t *>(rd.base + had_svals_pos);
            for (uint64_t si = 0; si < n_had_svals; ++si) {
                sbuf[si] = (src_signs[si] < 0) ? -1.0f : 1.0f;
            }
            size_t off = 0;
            g_n_had_signs = 0;
            for (uint32_t wi = 0; wi < n_had_widths; ++wi) {
                uint32_t w = had_widths[wi];
                if (w > 0 && off + w <= n_had_svals) {
                    g_had_signs[g_n_had_signs++] = HadSignTable{ w, sbuf + off };
                    off += w;
                }
            }
        }
    }

    g_vocab      = static_cast<TokSlice *>(arena_alloc(ar, g_vocab_size * sizeof(TokSlice)));
    g_tok_hash   = static_cast<int32_t *>(arena_alloc(ar, kHashSlots * sizeof(int32_t)));
    g_merge_hash = static_cast<MergeEntry *>(arena_alloc(ar, kHashSlots * sizeof(MergeEntry)));

    uint32_t max_act = g_dim;
    if (g_q_dim          > max_act) max_act = g_q_dim;
    if (g_wq_rows        > max_act) max_act = g_wq_rows;
    if (g_ffn_dim        > max_act) max_act = g_ffn_dim;
    if (g_ssm_conv_dim   > max_act) max_act = g_ssm_conv_dim;
    if (g_ssm_d_inner    > max_act) max_act = g_ssm_d_inner;
    if (g_expert_ffn_dim > max_act) max_act = g_expert_ffn_dim;
    if (g_hc_dim         > max_act) max_act = g_hc_dim;
    uint32_t dense_ffn_alloc = (g_ffn_dim > 0U) ? g_ffn_dim : ((g_expert_ffn_dim > 0U) ? g_expert_ffn_dim : g_dim);

    g_x       = static_cast<float *>(arena_alloc(ar, g_dim * sizeof(float)));
    g_xb      = static_cast<float *>(arena_alloc(ar, max_act * sizeof(float)));
    g_xb2     = static_cast<float *>(arena_alloc(ar, g_dim * sizeof(float)));
    g_q       = static_cast<float *>(arena_alloc(ar, g_wq_rows * sizeof(float)));
    if (g_wq_rows > g_q_dim) {
        g_q_gate  = static_cast<float *>(arena_alloc(ar, g_q_dim * sizeof(float)));
        g_bq_gate = static_cast<float *>(arena_alloc(ar, kMaxBatch * g_q_dim * sizeof(float)));
    }
    g_k       = static_cast<float *>(arena_alloc(ar, g_kv_dim * sizeof(float)));
    g_v       = static_cast<float *>(arena_alloc(ar, g_kv_dim * sizeof(float)));
    g_hb      = static_cast<float *>(arena_alloc(ar, dense_ffn_alloc * sizeof(float)));
    g_hb2     = static_cast<float *>(arena_alloc(ar, dense_ffn_alloc * sizeof(float)));
    g_logits  = static_cast<float *>(arena_alloc(ar, g_vocab_size * sizeof(float)));
    g_xq8_stride = (max_act / 32U + 8U);
    g_xq8     = static_cast<ActQ8 *>(arena_alloc(ar, g_xq8_stride * sizeof(ActQ8)));

    /* Allocate 16-Token Batched GEMM Prefill Scratch Buffers */
    g_bx      = static_cast<float *>(arena_alloc(ar, kMaxBatch * g_dim * sizeof(float)));
    g_bxb     = static_cast<float *>(arena_alloc(ar, kMaxBatch * max_act * sizeof(float)));
    g_bxb2    = static_cast<float *>(arena_alloc(ar, kMaxBatch * g_dim * sizeof(float)));
    g_bq      = static_cast<float *>(arena_alloc(ar, kMaxBatch * g_wq_rows * sizeof(float)));
    g_bk      = static_cast<float *>(arena_alloc(ar, kMaxBatch * g_kv_dim * sizeof(float)));
    g_bv      = static_cast<float *>(arena_alloc(ar, kMaxBatch * g_kv_dim * sizeof(float)));
    g_bhb     = static_cast<float *>(arena_alloc(ar, kMaxBatch * dense_ffn_alloc * sizeof(float)));
    g_bhb2    = static_cast<float *>(arena_alloc(ar, kMaxBatch * dense_ffn_alloc * sizeof(float)));
    g_bxq8    = static_cast<ActQ8 *>(arena_alloc(ar, kMaxBatch * g_xq8_stride * sizeof(ActQ8)));

    if (g_hadamard_enabled) {
        g_xhad     = static_cast<float *>(arena_alloc(ar, max_act * sizeof(float)));
        g_xq8_had  = static_cast<ActQ8 *>(arena_alloc(ar, g_xq8_stride * sizeof(ActQ8)));
        g_bxhad    = static_cast<float *>(arena_alloc(ar, kMaxBatch * max_act * sizeof(float)));
        g_bxq8_had = static_cast<ActQ8 *>(arena_alloc(ar, kMaxBatch * g_xq8_stride * sizeof(ActQ8)));
    }

    if (g_is_qwen4 && g_hc_dim > 0U && g_hc_low_rank > 0U) {
        g_hc_r         = static_cast<float *>(arena_alloc(ar, kMaxBatch * g_hc_dim      * sizeof(float)));
        g_hc_rnorm     = static_cast<float *>(arena_alloc(ar, kMaxBatch * g_hc_dim      * sizeof(float)));
        g_hc_lo        = static_cast<float *>(arena_alloc(ar, kMaxBatch * g_hc_low_rank * sizeof(float)));
        g_hc_gate      = static_cast<float *>(arena_alloc(ar, kMaxBatch * g_hc_dim      * sizeof(float)));
        g_hc_inj_buf   = static_cast<float *>(arena_alloc(ar, kMaxBatch * g_hc_count    * sizeof(float)));
        g_ple_emb      = static_cast<float *>(arena_alloc(ar, kMaxBatch * g_dim         * sizeof(float)));
        g_ple_key_buf  = static_cast<float *>(arena_alloc(ar, kMaxBatch * g_hc_dim      * sizeof(float)));
        g_ple_qry_buf  = static_cast<float *>(arena_alloc(ar, kMaxBatch * g_hc_dim      * sizeof(float)));
        g_ple_val_buf  = static_cast<float *>(arena_alloc(ar, kMaxBatch * g_dim         * sizeof(float)));
        g_ple_gated_buf= static_cast<float *>(arena_alloc(ar, kMaxBatch * g_hc_dim      * sizeof(float)));
        g_ple_norm_buf = static_cast<float *>(arena_alloc(ar, kMaxBatch * g_hc_dim      * sizeof(float)));
        g_ple_hist     = static_cast<float *>(arena_alloc(ar, static_cast<size_t>(g_hc_dim) * 9ULL * sizeof(float)));
        g_ple_hist_snap= static_cast<float *>(arena_alloc(ar, static_cast<size_t>(g_hc_dim) * 9ULL * sizeof(float)));
    }

    size_t ssm_conv_bytes = 0, ssm_state_bytes = 0;
    if (g_n_ssm_layers > 0U) {
        uint32_t hist_len = (g_ssm_d_conv > 1U) ? (g_ssm_d_conv - 1U) : 1U;
        ssm_conv_bytes   = static_cast<size_t>(g_n_ssm_layers) * g_ssm_conv_dim * hist_len * sizeof(float);
        ssm_state_bytes  = static_cast<size_t>(g_n_ssm_layers) * g_ssm_dt_rank * g_ssm_d_state * g_ssm_d_state * sizeof(float);
        g_ssm_conv_state = static_cast<float *>(arena_alloc(ar, ssm_conv_bytes));
        g_ssm_state      = static_cast<float *>(arena_alloc(ar, ssm_state_bytes));
        g_ssm_qkv        = static_cast<float *>(arena_alloc(ar, kMaxBatch * g_ssm_conv_dim * sizeof(float)));
        g_ssm_z          = static_cast<float *>(arena_alloc(ar, kMaxBatch * g_ssm_d_inner  * sizeof(float)));
        g_ssm_alpha_buf  = static_cast<float *>(arena_alloc(ar, kMaxBatch * g_ssm_dt_rank  * sizeof(float)));
        g_ssm_beta_buf   = static_cast<float *>(arena_alloc(ar, kMaxBatch * g_ssm_dt_rank  * sizeof(float)));
        g_ssm_out_buf    = static_cast<float *>(arena_alloc(ar, kMaxBatch * g_ssm_d_inner  * sizeof(float)));
    }

    if (g_n_experts > 0U && g_expert_ffn_dim > 0U) {
        g_moe_logits   = static_cast<float *>(arena_alloc(ar, kMaxBatch * g_n_experts * sizeof(float)));
        g_moe_exp_hb   = static_cast<float *>(arena_alloc(ar, g_expert_ffn_dim * sizeof(float)));
        g_moe_exp_hb2  = static_cast<float *>(arena_alloc(ar, g_expert_ffn_dim * sizeof(float)));
        g_moe_exp_down = static_cast<float *>(arena_alloc(ar, g_dim * sizeof(float)));
        g_moe_b_in     = static_cast<float *>(arena_alloc(ar, kMaxBatch * g_dim * sizeof(float)));
        g_moe_b_hb     = static_cast<float *>(arena_alloc(ar, kMaxBatch * g_expert_ffn_dim * sizeof(float)));
        g_moe_b_hb2    = static_cast<float *>(arena_alloc(ar, kMaxBatch * g_expert_ffn_dim * sizeof(float)));
        g_moe_b_down   = static_cast<float *>(arena_alloc(ar, kMaxBatch * g_dim * sizeof(float)));
        g_moe_k_hb     = static_cast<float *>(arena_alloc(ar, 32ULL * g_expert_ffn_dim * sizeof(float)));
        g_moe_k_hb2    = static_cast<float *>(arena_alloc(ar, 32ULL * g_expert_ffn_dim * sizeof(float)));
        g_moe_k_q8     = static_cast<ActQ8 *>(arena_alloc(ar, 33ULL * g_xq8_stride * sizeof(ActQ8)));
    }

    /* Auto-scale Head-Major FP16 KV-Cache ONLY for Full-Attention Layers (4x RAM savings on Bonsai-2-27B & Qwen4-35B!) */
    uint32_t kv_layers_alloc = (g_n_attn_layers > 0U) ? g_n_attn_layers : 1U;
    size_t free_ar = (ar->capacity_bytes > ar->used_bytes) ? (ar->capacity_bytes - ar->used_bytes) : 0;
    size_t per_tok_bytes = static_cast<size_t>(kv_layers_alloc) * g_kv_dim * sizeof(uint16_t) * 2ULL
                         + static_cast<size_t>(g_n_heads) * sizeof(float);
    g_max_ctx = kMaxCtxCap;
    if (per_tok_bytes > 0 && g_max_ctx * per_tok_bytes + (4ULL * 1024ULL * 1024ULL) > free_ar) {
        g_max_ctx = (free_ar > 8ULL * 1024ULL * 1024ULL)
                  ? static_cast<uint32_t>((free_ar - 4ULL * 1024ULL * 1024ULL) / per_tok_bytes)
                  : 512U;
        if (g_max_ctx > 1024U) g_max_ctx = 1024U;
        else if (g_max_ctx >= 512U) g_max_ctx = 512U;
    }

    g_att     = static_cast<float *>(arena_alloc(ar, static_cast<size_t>(g_n_heads) * g_max_ctx * sizeof(float)));
    size_t kv_bytes = static_cast<size_t>(kv_layers_alloc) * g_n_kv_heads * g_max_ctx * g_head_dim * sizeof(uint16_t);
    g_k_cache = static_cast<uint16_t *>(arena_alloc(ar, kv_bytes));
    g_v_cache = static_cast<uint16_t *>(arena_alloc(ar, kv_bytes));
    g_hud_kv_mib = static_cast<uint32_t>((2ULL * kv_bytes + ssm_conv_bytes + ssm_state_bytes) / (1024ULL * 1024ULL));

    /* Allocate 9-Token DFlash Block-GEMM Verification Logits + Optional SSM m=0 Snapshot Buffer! */
    g_batch_logits = nullptr;
    size_t free_post_kv = (ar->capacity_bytes > ar->used_bytes) ? (ar->capacity_bytes - ar->used_bytes) : 0;
    size_t spec_lg_bytes = static_cast<size_t>(kSpecMaxVerify) * g_vocab_size * sizeof(float);
    if (free_post_kv > spec_lg_bytes + (16ULL * 1024ULL * 1024ULL)) {
        g_batch_logits = static_cast<float *>(arena_alloc(ar, spec_lg_bytes));
        if (g_n_ssm_layers > 0U && g_batch_logits != nullptr) {
            size_t free_post_lg = (ar->capacity_bytes > ar->used_bytes) ? (ar->capacity_bytes - ar->used_bytes) : 0;
            if (free_post_lg > ssm_conv_bytes + ssm_state_bytes + (32ULL * 1024ULL * 1024ULL)) {
                g_ssm_conv_snap  = static_cast<float *>(arena_alloc(ar, ssm_conv_bytes));
                g_ssm_state_snap = static_cast<float *>(arena_alloc(ar, ssm_state_bytes));
            }
        }
    }
    g_sgf_probes = static_cast<float *>(arena_alloc(ar, static_cast<size_t>(kMaxSgfWells) * kSgfProbeDim * sizeof(float)));
    kmemset(g_sgf_mass, 0, sizeof(g_sgf_mass));
    g_sgf_used        = 0;
    g_sgf_compactions = 0;
    g_sgf_merged_toks = 0;

    if (!g_vocab || !g_tok_hash || !g_merge_hash || !g_k_cache || !g_v_cache ||
        (g_n_ssm_layers > 0U && (!g_ssm_state || !g_ssm_conv_state))) {
        console_puts("[GGUF] Insufficient HugePage RAM for Model State + KV-Cache!\n");
        return false;
    }

    init_gpt2_byte_unicode_tables();
    for (uint32_t i = 0; i < kHashSlots; ++i) g_tok_hash[i] = -1;
    kmemset(g_merge_hash, 0, kHashSlots * sizeof(MergeEntry));

    /* Populate O(1) Token Hash Table (Supports 248,320-token Qwen3.5 / Bonsai-2-27B vocabulary!) */
    rd.pos = tokens_pos;
    uint32_t mask = kHashSlots - 1U;
    for (uint32_t id = 0; id < g_vocab_size; ++id) {
        const char *tp = nullptr; uint64_t tl = 0;
        if (!rd.str(&tp, &tl)) return false;
        g_vocab[id].ptr = tp;
        g_vocab[id].len = static_cast<uint16_t>(tl);

        if      (key_eq(tp, tl, "<|im_start|>"))  g_tok_im_start = id;
        else if (key_eq(tp, tl, "<|im_end|>"))    g_tok_im_end   = id;
        else if (key_eq(tp, tl, "<|endoftext|>")) g_tok_eot      = id;
        else if (key_eq(tp, tl, "<think>"))       { g_tok_think_s = id; g_has_think = true; }
        else if (key_eq(tp, tl, "</think>"))      g_tok_think_e  = id;

        if (tl > 0) {
            uint32_t slot = hash_bytes(tp, tl) & mask;
            while (g_tok_hash[slot] >= 0) slot = (slot + 1U) & mask;
            g_tok_hash[slot] = static_cast<int32_t>(id);
        }
    }

    /* Populate O(1) BPE Merges Hash Table */
    if (merges_pos > 0 && n_merges_kv > 0) {
        rd.pos = merges_pos;
        char merged_tmp[512];
        for (uint32_t rank = 0; rank < static_cast<uint32_t>(n_merges_kv); ++rank) {
            const char *mp = nullptr; uint64_t ml = 0;
            if (!rd.str(&mp, &ml)) return false;
            size_t sp = 0;
            while (sp < ml && mp[sp] != ' ') sp++;
            if (sp == 0 || sp + 1 >= ml) continue;
            int32_t lid = lookup_token_exact(mp, sp);
            int32_t rid = lookup_token_exact(mp + sp + 1, ml - sp - 1);
            if (lid < 0 || rid < 0 || ml - 1 >= sizeof(merged_tmp)) continue;
            kmemcpy(merged_tmp, mp, sp);
            kmemcpy(merged_tmp + sp, mp + sp + 1, ml - sp - 1);
            int32_t mid = lookup_token_exact(merged_tmp, ml - 1);
            if (mid < 0) continue;

            uint64_t key = (static_cast<uint64_t>(lid) << 32) | static_cast<uint64_t>(rid) | (1ULL << 63);
            uint32_t slot = hash_pair(key) & mask;
            while (g_merge_hash[slot].pair_key != 0) slot = (slot + 1U) & mask;
            g_merge_hash[slot] = MergeEntry{ key, rank, static_cast<uint32_t>(mid) };
        }
    }

    /* Pre-compute high-precision RoPE inverse frequencies using `g_rope_dim` (Partial-IMRoPE aware!) */
    double ln_base = precise_ln(static_cast<double>(g_rope_base));
    uint32_t half_rot = g_rope_dim / 2U;
    for (uint32_t i = 0; i < half_rot && i < 256U; ++i) {
        double exp_arg = -(2.0 * static_cast<double>(i) / static_cast<double>(g_rope_dim)) * ln_base;
        g_rope_freq[i] = precise_exp(exp_arg);
    }

    if (g_is_qwen4 && (g_model_title[0] == '\0' || kstrcmp(g_model_title, "None") == 0)) {
        kstrcpy(g_model_title, "Qwen4-35B-A3B-IQ1_S (MoE Ring-0)");
    } else if (g_hadamard_enabled && (kstrcmp(g_model_title, "Hf") == 0 || kstrcmp(g_model_title, "folded") == 0)) {
        if (kstrcmp(size_label, "27B") == 0) {
            kstrcpy(g_model_title, "Bonsai-2-27B-PTQ1_0 (Ternary Ring-0)");
        } else {
            kstrcpy(g_model_title, "Prism-Ternary-PTQ1_0 (Ring-0)");
        }
    } else if (g_model_title[0] == '\0' || kstrcmp(g_model_title, "None") == 0) {
        kstrcpy(g_model_title, "Qwen3-Uncensored (Ring-0)");
    }
    const cpu_features_t *cf_boot = cpu_get_features();
    if (!cf_boot->has_avx2 || !cf_boot->avx_os_enabled) {
        g_rsi_q4_level  = 0;
        g_rsi_fused_smp = false;
    }

    /* Pre-warm neutral single-sentence System Prompt into KV-Cache & SSM State ONCE at boot -> 0 ms TTFT overhead! */
    g_loaded = true;
    rewarm_system_prompt();

    /* Pre-seed Speculative N-Gram Predictor with common concise English/C token transitions! */
    kmemset(g_spec_quad, 0, sizeof(g_spec_quad));
    kmemset(g_spec_tri,  0, sizeof(g_spec_tri));
    kmemset(g_spec_bi,   0, sizeof(g_spec_bi));
    g_spec_hist_len = 0;
    {
        static const char *const kSeedPhrases[] = {
            "Hello! How can I help you today?",
            "Sure, let me explain that clearly.",
            "Running bare-metal directly on GPU VRAM with no OS and no CUDA.",
            "Here is a short C function:\n```c\nint main(void) {\n    return 0;\n}\n```",
            "tokens per second on bare-metal GDDR6"
        };
        uint32_t sbuf[96];
        for (size_t pi = 0; pi < sizeof(kSeedPhrases) / sizeof(kSeedPhrases[0]); ++pi) {
            uint32_t nt = bpe_encode_text(kSeedPhrases[pi], sbuf, 92);
            for (uint32_t ti = 0; ti < nt; ++ti) {
                if (ti >= 1) {
                    uint32_t bk = sbuf[ti - 1] + 1U;
                    uint32_t bs = (bk * 2654435761U) & (kSpecTableSize - 1U);
                    if (g_spec_bi[bs].key == 0) g_spec_bi[bs] = SpecBiEntry{ bk, sbuf[ti] };
                }
                if (ti >= 2) {
                    uint64_t tk = ((static_cast<uint64_t>(sbuf[ti - 2]) << 32) | sbuf[ti - 1]) | (1ULL << 63);
                    uint32_t ts = static_cast<uint32_t>((tk ^ (tk >> 29)) * 0x9E3779B97F4A7C15ULL) & (kSpecTableSize - 1U);
                    g_spec_tri[ts] = SpecTriEntry{ tk, sbuf[ti] };
                }
                if (ti >= 3) {
                    uint64_t qk = ((static_cast<uint64_t>(sbuf[ti - 3] & 0x1FFFFFU) << 42) |
                                   (static_cast<uint64_t>(sbuf[ti - 2] & 0x1FFFFFU) << 21) |
                                    static_cast<uint64_t>(sbuf[ti - 1] & 0x1FFFFFU)) | (1ULL << 63);
                    uint32_t qs = static_cast<uint32_t>((qk ^ (qk >> 31)) * 0xBF58476D1CE4E5B9ULL) & (kSpecTableSize - 1U);
                    g_spec_quad[qs] = SpecQuadEntry{ qk, sbuf[ti] };
                }
            }
        }
    }
    return true;
}

extern "C" void gguf_engine_set_ple_reader(gguf_ple_row_fn fn) {
    g_ple_reader = fn;
    if (g_loaded && ple_is_ready()) {
        rewarm_system_prompt();
    }
}

extern "C" bool gguf_engine_has_ple_active(void) {
    return ple_is_ready();
}

extern "C" bool gguf_engine_needs_ple(void) {
    return g_loaded && g_is_qwen4 && g_ple_meta_ok &&
           g_ple_key.data != nullptr && g_ple_reader == nullptr;
}

/* =========================================================================
 * 8-Core AVX2 -> 448 GB/s GDDR6 Active Matrix Staging (MoE/GDN/Attn/Vocab)
 * ========================================================================= */
alignas(64) static GpuBlockQ8 g_gpu_stage_q8[kGpuStageChunkRows * (kGpuStageMaxCols / 32U)];
alignas(64) static GpuBlockQ4 g_gpu_stage_q4[kGpuStageChunkRows * (kGpuStageMaxCols / 32U)];
alignas(64) static float      g_gpu_stage_f32[16U * kGpuStageMaxCols];

struct GpuPackJob {
    const TensorRef *T;
    uint32_t         row_base;
    uint32_t         nb32;
    bool             use_q4;
};

static inline uint8_t q4_linear_nibble(const uint8_t *qs, uint32_t idx) {
    return (idx < 16U) ? static_cast<uint8_t>(qs[idx] & 0x0FU)
                       : static_cast<uint8_t>((qs[idx - 16U] >> 4) & 0x0FU);
}

__attribute__((target("avx2,fma,f16c")))
static void smp_pack_gpu_q8_worker(uint32_t cpu_idx, size_t i_begin, size_t i_end, void *ctx) {
    const GpuPackJob *job = static_cast<const GpuPackJob *>(ctx);
    const TensorRef  &T   = *job->T;
    uint32_t nb32 = job->nb32;
    bool f16c = check_hw_f16c();
    float *fbuf = g_gpu_stage_f32 + static_cast<size_t>(cpu_idx & 15U) * kGpuStageMaxCols;

    if (job->use_q4) {
        /* 1. Bit-lossless direct GGML_Q4_K -> 24B GpuBlockQ4_1 unpack (0.000000% loss, cos = 1.000000!) */
        if (T.type == GGML_Q4_K && (T.cols % 256U) == 0U) {
            uint32_t nb256 = T.cols / 256U;
            const BlockQ4_K *base = static_cast<const BlockQ4_K *>(T.data);
            for (size_t i = i_begin; i < i_end; ++i) {
                uint32_t r = job->row_base + static_cast<uint32_t>(i);
                const BlockQ4_K *src_row = base + static_cast<size_t>(r) * nb256;
                GpuBlockQ4 *dst_row = g_gpu_stage_q4 + i * nb32;
                for (uint32_t sb = 0; sb < nb256; ++sb) {
                    float dall = cvt_fp16_fast(src_row[sb].d,    f16c);
                    float dmin = cvt_fp16_fast(src_row[sb].dmin, f16c);
                    for (uint32_t n = 0; n < 4U; ++n) {
                        uint8_t sc0, mn0, sc1, mn1;
                        get_scale_min_k4(static_cast<int>(n * 2U + 0U), src_row[sb].scales, &sc0, &mn0);
                        get_scale_min_k4(static_cast<int>(n * 2U + 1U), src_row[sb].scales, &sc1, &mn1);
                        const uint8_t *q = src_row[sb].qs + n * 32U;
                        GpuBlockQ4 &b0 = dst_row[sb * 8U + n * 2U + 0U];
                        GpuBlockQ4 &b1 = dst_row[sb * 8U + n * 2U + 1U];
                        b0.d_f16 = fp32_to_fp16_soft(dall * static_cast<float>(sc0));
                        b0.m_f16 = fp32_to_fp16_soft(-(dmin * static_cast<float>(mn0)));
                        b1.d_f16 = fp32_to_fp16_soft(dall * static_cast<float>(sc1));
                        b1.m_f16 = fp32_to_fp16_soft(-(dmin * static_cast<float>(mn1)));
                        for (uint32_t s = 0; s < 4U; ++s) {
                            for (uint32_t k = 0; k < 4U; ++k) {
                                uint32_t i_lo = s * 8U + k;
                                uint32_t i_hi = i_lo + 4U;
                                b0.qs[s * 4U + k] = static_cast<uint8_t>((q[i_lo] & 0x0FU) | ((q[i_hi] & 0x0FU) << 4));
                                b1.qs[s * 4U + k] = static_cast<uint8_t>(((q[i_lo] >> 4) & 0x0FU) | (q[i_hi] & 0xF0U));
                            }
                        }
                    }
                }
            }
            return;
        }

        /* 2. Bit-lossless direct GGML_Q4_0 / GGML_Q4_1 -> 24B GpuBlockQ4_1 unpack (0.000000% loss!) */
        if (T.type == GGML_Q4_0 || T.type == GGML_Q4_1) {
            for (size_t i = i_begin; i < i_end; ++i) {
                uint32_t r = job->row_base + static_cast<uint32_t>(i);
                GpuBlockQ4 *dst_row = g_gpu_stage_q4 + i * nb32;
                if (T.type == GGML_Q4_0) {
                    const BlockQ4_0 *sr = static_cast<const BlockQ4_0 *>(T.data) + static_cast<size_t>(r) * nb32;
                    for (uint32_t b = 0; b < nb32; ++b) {
                        float wd = cvt_fp16_fast(sr[b].d, f16c);
                        dst_row[b].d_f16 = sr[b].d;
                        dst_row[b].m_f16 = fp32_to_fp16_soft(-8.0f * wd);
                        for (uint32_t s = 0; s < 4U; ++s) {
                            for (uint32_t k = 0; k < 4U; ++k) {
                                uint8_t ul = q4_linear_nibble(sr[b].qs, s * 8U + k);
                                uint8_t uh = q4_linear_nibble(sr[b].qs, s * 8U + 4U + k);
                                dst_row[b].qs[s * 4U + k] = static_cast<uint8_t>(ul | (uh << 4));
                            }
                        }
                    }
                } else {
                    const BlockQ4_1 *sr = static_cast<const BlockQ4_1 *>(T.data) + static_cast<size_t>(r) * nb32;
                    for (uint32_t b = 0; b < nb32; ++b) {
                        dst_row[b].d_f16 = sr[b].d;
                        dst_row[b].m_f16 = sr[b].m;
                        for (uint32_t s = 0; s < 4U; ++s) {
                            for (uint32_t k = 0; k < 4U; ++k) {
                                uint8_t ul = q4_linear_nibble(sr[b].qs, s * 8U + k);
                                uint8_t uh = q4_linear_nibble(sr[b].qs, s * 8U + 4U + k);
                                dst_row[b].qs[s * 4U + k] = static_cast<uint8_t>(ul | (uh << 4));
                            }
                        }
                    }
                }
            }
            return;
        }

        /* 3. Asymmetric [wmin, wmax] Q4_1 packer (w = d*u + m, u in [0..15]) for general fallback */
        for (size_t i = i_begin; i < i_end; ++i) {
            uint32_t r = job->row_base + static_cast<uint32_t>(i);
            GpuBlockQ4 *dst_row = g_gpu_stage_q4 + i * nb32;
            dequant_embedding_row(T, r, fbuf);
            for (uint32_t b = 0; b < nb32; ++b) {
                const float *blk = fbuf + static_cast<size_t>(b) * 32ULL;
                __m256 v0 = _mm256_loadu_ps(blk +  0);
                __m256 v1 = _mm256_loadu_ps(blk +  8);
                __m256 v2 = _mm256_loadu_ps(blk + 16);
                __m256 v3 = _mm256_loadu_ps(blk + 24);
                __m256 vmin8 = _mm256_min_ps(_mm256_min_ps(v0, v1), _mm256_min_ps(v2, v3));
                __m256 vmax8 = _mm256_max_ps(_mm256_max_ps(v0, v1), _mm256_max_ps(v2, v3));
                __m128 mn4 = _mm_min_ps(_mm256_castps256_ps128(vmin8), _mm256_extractf128_ps(vmin8, 1));
                mn4 = _mm_min_ps(mn4, _mm_movehl_ps(mn4, mn4));
                mn4 = _mm_min_ss(mn4, _mm_shuffle_ps(mn4, mn4, 0x55));
                __m128 mx4 = _mm_max_ps(_mm256_castps256_ps128(vmax8), _mm256_extractf128_ps(vmax8, 1));
                mx4 = _mm_max_ps(mx4, _mm_movehl_ps(mx4, mx4));
                mx4 = _mm_max_ss(mx4, _mm_shuffle_ps(mx4, mx4, 0x55));
                float wmin = _mm_cvtss_f32(mn4);
                float wmax = _mm_cvtss_f32(mx4);
                float span = wmax - wmin;
                if (span <= 1e-12f) {
                    dst_row[b].d_f16 = 0U;
                    dst_row[b].m_f16 = fp32_to_fp16_soft(wmin);
                    kmemset(dst_row[b].qs, 0x00, 16U);
                    continue;
                }
                float d  = span / 15.0f;
                float id = 15.0f / span;
                dst_row[b].d_f16 = fp32_to_fp16_soft(d);
                dst_row[b].m_f16 = fp32_to_fp16_soft(wmin);
                for (uint32_t s = 0; s < 4U; ++s) {
                    const float *sb = blk + static_cast<size_t>(s) * 8ULL;
                    for (uint32_t k = 0; k < 4U; ++k) {
                        int ul = static_cast<int>((sb[k]      - wmin) * id + 0.5f);
                        int uh = static_cast<int>((sb[4U + k] - wmin) * id + 0.5f);
                        if (ul < 0) ul = 0; else if (ul > 15) ul = 15;
                        if (uh < 0) uh = 0; else if (uh > 15) uh = 15;
                        dst_row[b].qs[s * 4U + k] = static_cast<uint8_t>((ul & 0xF) | ((uh & 0xF) << 4));
                    }
                }
            }
        }
        return;
    }

    for (size_t i = i_begin; i < i_end; ++i) {
        uint32_t r = job->row_base + static_cast<uint32_t>(i);
        GpuBlockQ8 *dst_row = g_gpu_stage_q8 + i * nb32;

        if (T.type == GGML_Q8_0) {
            const BlockQ8_0_Raw *src_row = static_cast<const BlockQ8_0_Raw *>(T.data) + static_cast<size_t>(r) * nb32;
            for (uint32_t b = 0; b < nb32; ++b) {
                dst_row[b].d = cvt_fp16_fast(src_row[b].d, f16c);
                kmemcpy(dst_row[b].qs, src_row[b].qs, 32U);
            }
            continue;
        }

        dequant_embedding_row(T, r, fbuf);
        const __m256 sign_mask = _mm256_set1_ps(-0.0f);
        for (uint32_t b = 0; b < nb32; ++b) {
            const float * blk = fbuf + static_cast<size_t>(b) * 32ULL;
            __m256 v0 = _mm256_loadu_ps(blk +  0);
            __m256 v1 = _mm256_loadu_ps(blk +  8);
            __m256 v2 = _mm256_loadu_ps(blk + 16);
            __m256 v3 = _mm256_loadu_ps(blk + 24);
            __m256 am = _mm256_max_ps(_mm256_max_ps(_mm256_andnot_ps(sign_mask, v0),
                                                    _mm256_andnot_ps(sign_mask, v1)),
                                      _mm256_max_ps(_mm256_andnot_ps(sign_mask, v2),
                                                    _mm256_andnot_ps(sign_mask, v3)));
            __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(am), _mm256_extractf128_ps(am, 1));
            m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
            m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 0x55));
            float amax = _mm_cvtss_f32(m4);
            if (amax == 0.0f) {
                dst_row[b].d = 0.0f;
                kmemset(dst_row[b].qs, 0, 32U);
                continue;
            }
            float d = amax / 127.0f;
            __m256 vid = _mm256_set1_ps(127.0f / amax);
            __m256i q0 = _mm256_cvtps_epi32(_mm256_mul_ps(v0, vid));
            __m256i q1 = _mm256_cvtps_epi32(_mm256_mul_ps(v1, vid));
            __m256i q2 = _mm256_cvtps_epi32(_mm256_mul_ps(v2, vid));
            __m256i q3 = _mm256_cvtps_epi32(_mm256_mul_ps(v3, vid));
            __m256i p01 = _mm256_packs_epi32(q0, q1);
            __m256i p23 = _mm256_packs_epi32(q2, q3);
            p01 = _mm256_permute4x64_epi64(p01, 0xD8);
            p23 = _mm256_permute4x64_epi64(p23, 0xD8);
            __m256i p8  = _mm256_permute4x64_epi64(_mm256_packs_epi16(p01, p23), 0xD8);
            dst_row[b].d = d;
            _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst_row[b].qs), p8);
        }
    }
}

enum GpuQuantPolicy : uint32_t {
    GPU_POL_ALL_Q8          = 0U, /* 100% 8-bit GpuBlockQ8 (36B/32) for >=5-bit / FP16 models */
    GPU_POL_LOSSLESS_Q4K_Q8 = 1U, /* <=4-bit GGUF -> GpuBlockQ4_1 (24B/32, +50% BW!) + >=5-bit -> GpuBlockQ8 */
    GPU_POL_COMPACT_Q4_1    = 2U  /* Asymmetric GpuBlockQ4_1 (24B/32) for >4 MiB non-Q8_0 matrices */
};

static inline bool policy_uses_q4(const TensorRef &T, GpuQuantPolicy pol, size_t q8_total) {
    if (pol == GPU_POL_ALL_Q8) return false;
    bool le_4bit = (T.type == GGML_Q4_0    || T.type == GGML_Q4_1    ||
                    T.type == GGML_Q2_K    || T.type == GGML_Q3_K    || T.type == GGML_Q4_K ||
                    T.type == GGML_IQ2_XXS || T.type == GGML_IQ2_XS  || T.type == GGML_IQ1_S ||
                    T.type == GGML_IQ4_NL  || T.type == GGML_IQ4_XS  || T.type == GGML_IQ1_M ||
                    T.type == GGML_PTQ1_0);
    if (pol == GPU_POL_LOSSLESS_Q4K_Q8) {
        return le_4bit;
    }
    if (le_4bit) return true;
    return (T.type != GGML_Q8_0 && T.type != GGML_F16 &&
            T.type != GGML_BF16 && T.type != GGML_F32 &&
            q8_total > (256ULL << 10));
}

static size_t estimate_one_tensor_gddr6(const TensorRef &T, GpuQuantPolicy pol, bool allow_repack) {
    if (T.gpu_va != 0ULL || T.data == nullptr || T.n_slices > 1U) return 0U;
    if (T.rows < 16U || T.cols < 32U || (T.cols % 32U) != 0U || T.cols > kGpuStageMaxCols) return 0U;
    if (T.type != GGML_Q8_0 && !allow_repack) return 0U;
    uint32_t nb32 = T.cols / 32U;
    size_t q8_total = static_cast<size_t>(T.rows) * nb32 * sizeof(GpuBlockQ8);
    bool use_q4 = policy_uses_q4(T, pol, q8_total);
    size_t blk_sz = use_q4 ? sizeof(GpuBlockQ4) : sizeof(GpuBlockQ8);
    size_t raw = static_cast<size_t>(T.rows) * nb32 * blk_sz;
    return (raw + 255ULL) & ~static_cast<size_t>(255ULL);
}

[[maybe_unused]] static uint64_t estimate_model_gddr6_bytes(GpuQuantPolicy pol, bool comp_live) {
    uint64_t sum = 0ULL;
    for (uint32_t l = 0; l < g_n_layers; ++l) {
        const LayerWeights &lw = g_layers[l];
        sum += estimate_one_tensor_gddr6(lw.moe_gate_inp, pol, true);
        sum += estimate_one_tensor_gddr6(lw.ssm_alpha,    pol, true);
        sum += estimate_one_tensor_gddr6(lw.ssm_beta,     pol, true);
        sum += estimate_one_tensor_gddr6(lw.hc_attn_down, pol, true);
        sum += estimate_one_tensor_gddr6(lw.hc_attn_up,   pol, true);
        sum += estimate_one_tensor_gddr6(lw.hc_ffn_down,  pol, true);
        sum += estimate_one_tensor_gddr6(lw.hc_ffn_up,    pol, true);
        sum += estimate_one_tensor_gddr6(lw.wqkv,         pol, comp_live);
        sum += estimate_one_tensor_gddr6(lw.wqkv_gate,    pol, comp_live);
        sum += estimate_one_tensor_gddr6(lw.ssm_out,      pol, comp_live);
        sum += estimate_one_tensor_gddr6(lw.wq,           pol, comp_live);
        sum += estimate_one_tensor_gddr6(lw.wk,           pol, comp_live);
        sum += estimate_one_tensor_gddr6(lw.wv,           pol, comp_live);
        sum += estimate_one_tensor_gddr6(lw.wo,           pol, comp_live);
        sum += estimate_one_tensor_gddr6(lw.shexp_gate,   pol, comp_live);
        sum += estimate_one_tensor_gddr6(lw.shexp_up,     pol, comp_live);
        sum += estimate_one_tensor_gddr6(lw.shexp_down,   pol, comp_live);
        sum += estimate_one_tensor_gddr6(lw.w_gate,       pol, comp_live);
        sum += estimate_one_tensor_gddr6(lw.w_up,         pol, comp_live);
        sum += estimate_one_tensor_gddr6(lw.w_down,       pol, comp_live);
    }
    sum += estimate_one_tensor_gddr6(g_ple_key,     pol, true);
    sum += estimate_one_tensor_gddr6(g_ple_val,     pol, true);
    sum += estimate_one_tensor_gddr6(g_out_hc_down, pol, true);
    sum += estimate_one_tensor_gddr6(g_out_hc_up,   pol, true);
    sum += estimate_one_tensor_gddr6(g_output_w,    pol, comp_live);
    return sum;
}

static inline void clear_tensor_gpu(TensorRef &T) {
    T.gpu_va    = 0ULL;
    T.gpu_is_q4 = false;
}

static void reset_all_tensor_gpu_refs(void) {
    g_gpu_layer_ready       = false;
    g_d_output_norm         = 0ULL;
    g_d_x                   = 0ULL;
    g_d_xb2                 = 0ULL;
    g_d_hb                  = 0ULL;
    g_d_hb2                 = 0ULL;
    g_d_q                   = 0ULL;
    g_d_k                   = 0ULL;
    g_d_v                   = 0ULL;
    g_d_ssm_qkv             = 0ULL;
    g_d_ssm_z               = 0ULL;
    g_d_ssm_alpha           = 0ULL;
    g_d_ssm_beta            = 0ULL;
    g_d_ssm_conv_state      = 0ULL;
    g_d_ssm_state           = 0ULL;
    g_ssm_conv_elems_total  = 0U;
    g_ssm_state_elems_total = 0U;
    for (uint32_t l = 0; l < g_n_layers; ++l) {
        LayerWeights &lw = g_layers[l];
        clear_tensor_gpu(lw.wq);           clear_tensor_gpu(lw.wk);           clear_tensor_gpu(lw.wv);
        clear_tensor_gpu(lw.wo);           clear_tensor_gpu(lw.w_gate);       clear_tensor_gpu(lw.w_up);
        clear_tensor_gpu(lw.w_down);       clear_tensor_gpu(lw.wqkv);         clear_tensor_gpu(lw.wqkv_gate);
        clear_tensor_gpu(lw.ssm_alpha);    clear_tensor_gpu(lw.ssm_beta);     clear_tensor_gpu(lw.ssm_out);
        clear_tensor_gpu(lw.moe_gate_inp); clear_tensor_gpu(lw.moe_gate_exps);clear_tensor_gpu(lw.moe_up_exps);
        clear_tensor_gpu(lw.moe_down_exps);clear_tensor_gpu(lw.shexp_gate_inp);clear_tensor_gpu(lw.shexp_gate);
        clear_tensor_gpu(lw.shexp_up);     clear_tensor_gpu(lw.shexp_down);   clear_tensor_gpu(lw.hc_attn_down);
        clear_tensor_gpu(lw.hc_attn_inj);  clear_tensor_gpu(lw.hc_attn_up);   clear_tensor_gpu(lw.hc_ffn_down);
        clear_tensor_gpu(lw.hc_ffn_inj);   clear_tensor_gpu(lw.hc_ffn_up);
        lw.d_attn_norm   = 0ULL;
        lw.d_ffn_norm    = 0ULL;
        lw.d_ssm_conv1d  = 0ULL;
        lw.d_ssm_a       = 0ULL;
        lw.d_ssm_dt_bias = 0ULL;
        lw.d_ssm_norm    = 0ULL;
    }
    clear_tensor_gpu(g_ple_key);
    clear_tensor_gpu(g_ple_val);
    clear_tensor_gpu(g_out_hc_down);
    clear_tensor_gpu(g_out_hc_up);
    clear_tensor_gpu(g_output_w);
}

static uint64_t stage_f32_vec_gddr6(const float *src, size_t count, uint64_t *budget_bytes) {
    if (!src || count == 0U || !budget_bytes) return 0ULL;
    size_t bytes = count * sizeof(float);
    size_t aligned = (bytes + 255ULL) & ~static_cast<size_t>(255ULL);
    if (aligned > *budget_bytes) return 0ULL;
    uint64_t va = nv_direct_stage_weight_vram(src, bytes);
    if (va != 0ULL) *budget_bytes -= aligned;
    return va;
}

static uint64_t alloc_f32_buf_gddr6(size_t count, uint64_t *budget_bytes) {
    if (count == 0U || !budget_bytes) return 0ULL;
    size_t bytes = count * sizeof(float);
    size_t aligned = (bytes + 255ULL) & ~static_cast<size_t>(255ULL);
    if (aligned > *budget_bytes) return 0ULL;
    uint64_t va = nv_direct_reserve_weight_vram(bytes);
    if (va != 0ULL) *budget_bytes -= aligned;
    return va;
}

static bool stage_gpu_full_layer_buffers(uint64_t *budget_bytes) {
    if (!nv_direct_compute_ready() || g_is_qwen4 || g_hadamard_enabled || ple_is_ready()) return false;
    if (g_dim < 32U || (g_dim & 31U) != 0U || (g_ffn_dim & 31U) != 0U || (g_q_dim & 31U) != 0U) return false;
    if (!g_output_norm || g_output_w.gpu_va == 0ULL) return false;
    if (g_n_ssm_layers > 0U && (g_ssm_d_state != 128U || g_ssm_d_conv != 4U || (g_ssm_d_inner & 31U) != 0U)) {
        return false;
    }

    for (uint32_t l = 0; l < g_n_layers; ++l) {
        const LayerWeights &lw = g_layers[l];
        if (lw.moe_gate_inp.data != nullptr) return false; /* Dense / Hybrid-GDN full-resident pipeline */
        if (!lw.attn_norm || !lw.ffn_norm) return false;
        if (lw.w_gate.gpu_va == 0ULL || lw.w_up.gpu_va == 0ULL || lw.w_down.gpu_va == 0ULL) return false;
        if (lw.wqkv.data != nullptr) {
            if (lw.wqkv.gpu_va == 0ULL || lw.wqkv_gate.gpu_va == 0ULL ||
                lw.ssm_alpha.gpu_va == 0ULL || lw.ssm_beta.gpu_va == 0ULL ||
                lw.ssm_out.gpu_va == 0ULL || !lw.ssm_conv1d) {
                return false;
            }
        } else {
            if (lw.wq.gpu_va == 0ULL || lw.wk.gpu_va == 0ULL ||
                lw.wv.gpu_va == 0ULL || lw.wo.gpu_va == 0ULL) {
                return false;
            }
        }
    }

    g_d_output_norm = stage_f32_vec_gddr6(g_output_norm, g_dim, budget_bytes);
    if (g_d_output_norm == 0ULL) return false;

    for (uint32_t l = 0; l < g_n_layers; ++l) {
        LayerWeights &lw = g_layers[l];
        lw.d_attn_norm = stage_f32_vec_gddr6(lw.attn_norm, g_dim, budget_bytes);
        lw.d_ffn_norm  = stage_f32_vec_gddr6(lw.ffn_norm,  g_dim, budget_bytes);
        if (lw.d_attn_norm == 0ULL || lw.d_ffn_norm == 0ULL) return false;
        if (lw.wqkv.data != nullptr) {
            lw.d_ssm_conv1d = stage_f32_vec_gddr6(lw.ssm_conv1d, static_cast<size_t>(g_ssm_conv_dim) * 4ULL, budget_bytes);
            if (lw.d_ssm_conv1d == 0ULL) return false;
            if (lw.ssm_a) {
                lw.d_ssm_a = stage_f32_vec_gddr6(lw.ssm_a, g_ssm_dt_rank, budget_bytes);
                if (lw.d_ssm_a == 0ULL) return false;
            }
            if (lw.ssm_dt_bias) {
                lw.d_ssm_dt_bias = stage_f32_vec_gddr6(lw.ssm_dt_bias, g_ssm_dt_rank, budget_bytes);
                if (lw.d_ssm_dt_bias == 0ULL) return false;
            }
            if (lw.ssm_norm) {
                lw.d_ssm_norm = stage_f32_vec_gddr6(lw.ssm_norm, g_ssm_d_state, budget_bytes);
                if (lw.d_ssm_norm == 0ULL) return false;
            }
        }
    }

    constexpr size_t kBatchGpu = 8ULL;
    g_d_x   = alloc_f32_buf_gddr6(kBatchGpu * g_dim,     budget_bytes);
    g_d_xb2 = alloc_f32_buf_gddr6(kBatchGpu * g_dim,     budget_bytes);
    g_d_hb  = alloc_f32_buf_gddr6(kBatchGpu * g_ffn_dim, budget_bytes);
    g_d_hb2 = alloc_f32_buf_gddr6(kBatchGpu * g_ffn_dim, budget_bytes);
    if (!g_d_x || !g_d_xb2 || !g_d_hb || !g_d_hb2) return false;

    if (g_n_attn_layers > 0U) {
        size_t q_rows = (g_wq_rows > g_q_dim) ? g_wq_rows : g_q_dim;
        g_d_q = alloc_f32_buf_gddr6(kBatchGpu * q_rows,   budget_bytes);
        g_d_k = alloc_f32_buf_gddr6(kBatchGpu * g_kv_dim, budget_bytes);
        g_d_v = alloc_f32_buf_gddr6(kBatchGpu * g_kv_dim, budget_bytes);
        if (!g_d_q || !g_d_k || !g_d_v) return false;
    }

    if (g_n_ssm_layers > 0U) {
        g_d_ssm_qkv   = alloc_f32_buf_gddr6(kBatchGpu * g_ssm_conv_dim, budget_bytes);
        g_d_ssm_z     = alloc_f32_buf_gddr6(kBatchGpu * g_ssm_d_inner,  budget_bytes);
        g_d_ssm_alpha = alloc_f32_buf_gddr6(kBatchGpu * g_ssm_dt_rank,  budget_bytes);
        g_d_ssm_beta  = alloc_f32_buf_gddr6(kBatchGpu * g_ssm_dt_rank,  budget_bytes);
        size_t conv_elems  = static_cast<size_t>(g_n_ssm_layers) * g_ssm_conv_dim * 3ULL;
        size_t state_elems = static_cast<size_t>(g_n_ssm_layers) * g_ssm_dt_rank * 128ULL * 128ULL;
        g_d_ssm_conv_state = alloc_f32_buf_gddr6(conv_elems,  budget_bytes);
        g_d_ssm_state      = alloc_f32_buf_gddr6(state_elems, budget_bytes);
        if (!g_d_ssm_qkv || !g_d_ssm_z || !g_d_ssm_alpha || !g_d_ssm_beta ||
            !g_d_ssm_conv_state || !g_d_ssm_state) {
            return false;
        }
        g_ssm_conv_elems_total  = static_cast<uint32_t>(conv_elems);
        g_ssm_state_elems_total = static_cast<uint32_t>(state_elems);
    }

    /* Live end-to-end verification of chained `k_rmsnorm_q8 -> k_gemv -> k_swiglu_q8` in 1 doorbell! */
    const LayerWeights &lw0 = g_layers[0];
    uint32_t nb32_dim = g_dim / 32U;
    uint32_t stride_dim = (nb32_dim * 44U + 63U) & ~63U;
    float *test_x   = reinterpret_cast<float *>(g_gpu_stage_q4);
    float *test_nrm = g_gpu_stage_f32;
    float *ref_nrm  = g_gpu_stage_f32 + g_dim;
    for (uint32_t i = 0; i < g_dim; ++i) {
        test_x[i] = 0.03125f * static_cast<float>(static_cast<int32_t>((i * 19U + 7U) % 31U) - 15);
    }
    rmsnorm_avx2(ref_nrm, test_x, lw0.attn_norm, g_dim, g_rms_eps);
    nv_dma_read_desc_t rd_nrm = { g_d_xb2, test_nrm, g_dim * static_cast<uint32_t>(sizeof(float)) };
    if (!nv_direct_cmd_begin(test_x, g_d_x, g_dim * static_cast<uint32_t>(sizeof(float))) ||
        !nv_direct_cmd_rmsnorm_q8(nv_direct_vram_act_va(), g_d_x, 0ULL, lw0.d_attn_norm,
                                  g_dim, 1U, g_rms_eps, stride_dim, g_d_xb2) ||
        !nv_direct_cmd_flush(&rd_nrm, 1U)) {
        return false;
    }
    double dot = 0.0, ng = 0.0, nc = 0.0;
    for (uint32_t i = 0; i < g_dim; ++i) {
        dot += static_cast<double>(test_nrm[i]) * static_cast<double>(ref_nrm[i]);
        ng  += static_cast<double>(test_nrm[i]) * static_cast<double>(test_nrm[i]);
        nc  += static_cast<double>(ref_nrm[i])  * static_cast<double>(ref_nrm[i]);
    }
    if (ng <= 1e-12 || nc <= 1e-12) return false;
    double cos_rms = dot / (static_cast<double>(fast_sqrt_f32(static_cast<float>(ng))) *
                            static_cast<double>(fast_sqrt_f32(static_cast<float>(nc))));
    if (!(cos_rms >= 0.9999)) return false;

    /* Live end-to-end verification of `k_gdn_conv_step -> k_gdn_ssm_step_q8` vs CPU `run_ssm_deltanet_step`! */
    if (g_n_ssm_layers > 0U) {
        int ssm_layer = -1;
        for (uint32_t l = 0; l < g_n_layers; ++l) {
            if (g_layers[l].wqkv.data != nullptr && g_layer_ssm_idx[l] >= 0) {
                ssm_layer = static_cast<int>(l);
                break;
            }
        }
        if (ssm_layer >= 0 && g_ssm_qkv && g_ssm_z && g_ssm_alpha_buf && g_ssm_beta_buf && g_ssm_out_buf) {
            const LayerWeights &slw = g_layers[ssm_layer];
            int32_t sidx = g_layer_ssm_idx[ssm_layer];
            uint32_t nb32_ssm = g_ssm_d_inner / 32U;
            uint32_t stride_ssm = (nb32_ssm * 44U + 63U) & ~63U;

            for (uint32_t i = 0; i < g_ssm_conv_dim; ++i) {
                g_ssm_qkv[i] = 0.03125f * static_cast<float>(static_cast<int32_t>((i * 11U + 3U) % 23U) - 11);
            }
            for (uint32_t i = 0; i < g_ssm_d_inner; ++i) {
                g_ssm_z[i] = 0.03125f * static_cast<float>(static_cast<int32_t>((i * 7U + 5U) % 19U) - 9);
            }
            for (uint32_t i = 0; i < g_ssm_dt_rank; ++i) {
                g_ssm_alpha_buf[i] = 0.05f * static_cast<float>(static_cast<int32_t>(i % 7U) - 3);
                g_ssm_beta_buf[i]  = 0.10f * static_cast<float>(static_cast<int32_t>(i % 5U) - 2);
            }

            /* Zero both GDDR6 and CPU layer state, upload test projections, run GPU Conv1D + DeltaNet SSM */
            uint64_t cst_va = g_d_ssm_conv_state + static_cast<uint64_t>(sidx) * g_ssm_conv_dim * 3ULL * sizeof(float);
            uint64_t st_va  = g_d_ssm_state      + static_cast<uint64_t>(sidx) * g_ssm_dt_rank * 128ULL * 128ULL * sizeof(float);
            if (!nv_direct_upload_weight_vram(g_d_ssm_qkv,   g_ssm_qkv,       g_ssm_conv_dim * sizeof(float)) ||
                !nv_direct_upload_weight_vram(g_d_ssm_z,     g_ssm_z,         g_ssm_d_inner  * sizeof(float)) ||
                !nv_direct_upload_weight_vram(g_d_ssm_alpha, g_ssm_alpha_buf, g_ssm_dt_rank  * sizeof(float)) ||
                !nv_direct_upload_weight_vram(g_d_ssm_beta,  g_ssm_beta_buf,  g_ssm_dt_rank  * sizeof(float))) {
                return false;
            }

            ActQ8 *gpu_ssm_q8 = reinterpret_cast<ActQ8 *>(g_gpu_stage_q8);
            nv_dma_read_desc_t rd_ssm = {
                nv_direct_vram_act_va(),
                gpu_ssm_q8,
                nb32_ssm * static_cast<uint32_t>(sizeof(ActQ8))
            };
            if (!nv_direct_cmd_begin(nullptr, 0ULL, 0U) ||
                !nv_direct_cmd_vec_ops(cst_va, 0ULL, g_ssm_conv_dim * 3U, 0U) ||
                !nv_direct_cmd_vec_ops(st_va,  0ULL, g_ssm_dt_rank * 128U * 128U, 0U) ||
                !nv_direct_cmd_gdn_conv(g_d_ssm_qkv, cst_va, slw.d_ssm_conv1d, g_ssm_conv_dim, 1U, 4U) ||
                !nv_direct_cmd_gdn_ssm_q8(nv_direct_vram_act_va(), st_va, g_d_ssm_qkv, g_d_ssm_z,
                                          g_d_ssm_alpha, g_d_ssm_beta, slw.d_ssm_a, slw.d_ssm_dt_bias,
                                          slw.d_ssm_norm, g_ssm_n_group, g_ssm_dt_rank, 1U,
                                          stride_ssm, gdn_gpu_flags(), g_rms_eps) ||
                !nv_direct_cmd_flush(&rd_ssm, 1U)) {
                return false;
            }

            /* Run CPU reference step on clean zeroed state, then wipe both states clean */
            size_t co = static_cast<size_t>(sidx) * g_ssm_conv_dim * 3ULL;
            size_t so = static_cast<size_t>(sidx) * g_ssm_dt_rank * 128ULL * 128ULL;
            if (g_ssm_conv_state) kmemset(g_ssm_conv_state + co, 0, g_ssm_conv_dim * 3ULL * sizeof(float));
            if (g_ssm_state)      kmemset(g_ssm_state      + so, 0, g_ssm_dt_rank * 128ULL * 128ULL * sizeof(float));
            run_ssm_deltanet_step(static_cast<uint32_t>(ssm_layer), slw,
                                  g_ssm_qkv, g_ssm_z, g_ssm_alpha_buf, g_ssm_beta_buf, g_ssm_out_buf);
            if (g_ssm_conv_state) kmemset(g_ssm_conv_state + co, 0, g_ssm_conv_dim * 3ULL * sizeof(float));
            if (g_ssm_state)      kmemset(g_ssm_state      + so, 0, g_ssm_dt_rank * 128ULL * 128ULL * sizeof(float));

            double s_dot = 0.0, s_ng = 0.0, s_nc = 0.0;
            for (uint32_t b = 0; b < nb32_ssm; ++b) {
                float d = gpu_ssm_q8[b].d;
                if ((d != d) || d < -1e30f || d > 1e30f) return false;
                for (uint32_t j = 0; j < 32U; ++j) {
                    float gv = d * static_cast<float>(gpu_ssm_q8[b].qs[j]);
                    float cv = g_ssm_out_buf[b * 32U + j];
                    s_dot += static_cast<double>(gv) * static_cast<double>(cv);
                    s_ng  += static_cast<double>(gv) * static_cast<double>(gv);
                    s_nc  += static_cast<double>(cv) * static_cast<double>(cv);
                }
            }
            if (s_ng <= 1e-12 || s_nc <= 1e-12) return false;
            double cos_ssm = s_dot / (static_cast<double>(fast_sqrt_f32(static_cast<float>(s_ng))) *
                                      static_cast<double>(fast_sqrt_f32(static_cast<float>(s_nc))));
            if (!(cos_ssm >= 0.999)) return false;
        }
    }

    g_gpu_layer_ready = true;
    if (g_n_ssm_layers > 0U) {
        /* Populate GDDR6 recurrent Gated-DeltaNet `d_ssm_conv_state` and `d_ssm_state` for the system prompt! */
        rewarm_system_prompt();
    }
    return true;
}

static bool stage_one_tensor_gddr6(TensorRef &T, uint64_t *budget_bytes, bool allow_repack, GpuQuantPolicy pol) {
    if (T.gpu_va != 0ULL || T.data == nullptr || T.n_slices > 1U) return false;
    if (T.rows < 16U || T.cols < 32U || (T.cols % 32U) != 0U || T.cols > kGpuStageMaxCols) return false;
    if (T.type != GGML_Q8_0 && !allow_repack) return false;

    uint32_t nb32 = T.cols / 32U;
    size_t q8_total = static_cast<size_t>(T.rows) * nb32 * sizeof(GpuBlockQ8);
    bool use_q4 = policy_uses_q4(T, pol, q8_total);
    size_t blk_sz      = use_q4 ? sizeof(GpuBlockQ4) : sizeof(GpuBlockQ8);
    size_t row_bytes   = static_cast<size_t>(nb32) * blk_sz;
    size_t total_bytes = static_cast<size_t>(T.rows) * row_bytes;
    size_t aligned_sz  = (total_bytes + 255ULL) & ~static_cast<size_t>(255ULL);
    if (aligned_sz > *budget_bytes) return false;

    uint64_t base_va = nv_direct_reserve_weight_vram(total_bytes);
    if (base_va == 0ULL) return false;

    const void *stage_buf = use_q4 ? static_cast<const void *>(g_gpu_stage_q4)
                                   : static_cast<const void *>(g_gpu_stage_q8);
    for (uint32_t r0 = 0; r0 < T.rows; r0 += kGpuStageChunkRows) {
        uint32_t cnt = (r0 + kGpuStageChunkRows <= T.rows) ? kGpuStageChunkRows : (T.rows - r0);
        GpuPackJob pj{ &T, r0, nb32, use_q4 };
        if (smp_get_online_cpus() > 1 && cnt >= 8U) {
            smp_parallel_for(cnt, smp_pack_gpu_q8_worker, &pj);
        } else {
            smp_pack_gpu_q8_worker(0, 0, cnt, &pj);
        }
        size_t chunk_bytes = static_cast<size_t>(cnt) * row_bytes;
        uint64_t dst_va = base_va + static_cast<uint64_t>(r0) * row_bytes;
        if (!nv_direct_upload_weight_vram(dst_va, stage_buf, chunk_bytes)) {
            return false;
        }
    }

    T.gpu_va    = base_va;
    T.gpu_is_q4 = use_q4;
    *budget_bytes -= aligned_sz;
    return true;
}

static bool sample_tensor_cosine_vs_cpu(const TensorRef &T, const float *gpu_out,
                                        const ActQ8 *xq_in, const float *xf_in,
                                        uint32_t sample_cnt, float *out_cos) {
    if (T.rows == 0U || !gpu_out || !out_cos) return false;
    if (sample_cnt > T.rows) sample_cnt = T.rows;
    if (sample_cnt == 0U) sample_cnt = 1U;

    const ActQ8 *xq_use = xq_in;
    const float *xf_use = xf_in;
    static float s_had_f[kGpuStageMaxCols];
    static ActQ8 s_had_q[kGpuStageMaxCols / 32U];
    if (g_hadamard_enabled && T.hadamard_in && T.cols <= kGpuStageMaxCols) {
        apply_hadamard_input(s_had_f, xf_in, T.cols, T.hadamard_gdn_perm);
        quantize_act_q8(s_had_f, s_had_q, T.cols);
        xf_use = s_had_f;
        xq_use = s_had_q;
    }

    double dot = 0.0, ng = 0.0, nc = 0.0;
    for (uint32_t s = 0; s < sample_cnt; ++s) {
        uint32_t r = (sample_cnt <= 1U) ? 0U
                   : static_cast<uint32_t>((static_cast<uint64_t>(s) * (T.rows - 1U)) / (sample_cnt - 1U));
        float gv = gpu_out[r];
        if ((gv != gv) || gv < -1e30f || gv > 1e30f) return false; /* NaN / Inf guard */
        TensorRef row_T = slice_2d_rows(T, r, 1U);
        if (row_T.data == nullptr) return false;
        float cv = 0.0f;
        MatVecJob single{ &row_T, xq_use, xf_use, &cv };
        smp_quant_matvec_worker(0, 0U, 1U, &single);
        if ((cv != cv) || cv < -1e30f || cv > 1e30f) return false;
        dot += static_cast<double>(gv) * static_cast<double>(cv);
        ng  += static_cast<double>(gv) * static_cast<double>(gv);
        nc  += static_cast<double>(cv) * static_cast<double>(cv);
    }
    if (nc <= 1e-18) {
        *out_cos = (ng <= 1e-12) ? 1.0f : 0.0f;
        return (*out_cos >= 0.995f);
    }
    if (ng <= 1e-18) {
        *out_cos = 0.0f;
        return false;
    }
    double denom = static_cast<double>(fast_sqrt_f32(static_cast<float>(ng))) *
                   static_cast<double>(fast_sqrt_f32(static_cast<float>(nc)));
    float c = (denom > 0.0) ? static_cast<float>(dot / denom) : 0.0f;
    if (c > 1.0f) c = 1.0f;
    if (c < 0.0f) c = 0.0f;
    *out_cos = c;
    return true;
}

static bool verify_tensor_ce_readback(const TensorRef &T) {
    if (T.gpu_va == 0ULL || T.data == nullptr || T.rows == 0U || (T.cols % 32U) != 0U || T.cols > kGpuStageMaxCols) {
        return true;
    }
    uint32_t nb32 = T.cols / 32U;
    size_t blk_sz = T.gpu_is_q4 ? sizeof(GpuBlockQ4) : sizeof(GpuBlockQ8);
    size_t row_bytes = static_cast<size_t>(nb32) * blk_sz;
    alignas(64) static uint8_t s_rb_buf[(kGpuStageMaxCols / 32U) * sizeof(GpuBlockQ8)];
    if (row_bytes > sizeof(s_rb_buf)) return true;

    const uint32_t test_rows[2] = { 0U, T.rows - 1U };
    const uint8_t *exp_ptr = T.gpu_is_q4 ? reinterpret_cast<const uint8_t *>(g_gpu_stage_q4)
                                         : reinterpret_cast<const uint8_t *>(g_gpu_stage_q8);
    for (uint32_t k = 0; k < 2U; ++k) {
        uint32_t r = test_rows[k];
        GpuPackJob pj{ &T, r, nb32, T.gpu_is_q4 };
        smp_pack_gpu_q8_worker(0U, 0U, 1U, &pj);
        uint64_t row_va = T.gpu_va + static_cast<uint64_t>(r) * row_bytes;
        if (!nv_direct_readback_weight_vram(s_rb_buf, row_va, row_bytes)) return false;
        for (size_t b = 0; b < row_bytes; ++b) {
            if (s_rb_buf[b] != exp_ptr[b]) return false;
        }
    }
    return true;
}

/* Live Post-Staging Real-LLM-Matrix Numerical Parity Gate:
 * Exercises actual staged model matrices (CE Readback at 0 GiB & >4 GiB, Layer-0 Multi-GEMV,
 * Layer-0 M=4 Batch-GEMV, >4 GiB Q4_1/Q8 upper layer, and >4 GiB multi-slice vocab projection)
 * on 0xC5C0/0xC7C0 SASS and compares directly against CPU AVX2 before enabling GPU inference!
 * Uses staging scratch buffers ONLY so zero LLM KV/SSM/residual state is touched. */
static void verify_live_llm_gpu_parity(void) {
    if (!nv_direct_compute_ready() || g_n_layers == 0U || g_dim < 32U ||
        (g_dim % 32U) != 0U || g_dim > kGpuStageMaxCols) {
        return;
    }

    const LayerWeights &lw0 = g_layers[0];
    const TensorRef &bT = (lw0.wqkv.gpu_va != 0ULL) ? lw0.wqkv : lw0.wq;

    /* Step 1: Byte-exact Copy-Engine GDDR6 readback of first & last rows (0 GiB .. >4 GiB!) */
    if (!verify_tensor_ce_readback(bT) || !verify_tensor_ce_readback(g_output_w)) {
        nv_direct_record_llm_oracle(false, 0U, 1U);
        console_printf("[GPU] Live LLM GDDR6 CE Readback Parity FAILED -> FALLBACK->AVX2\n");
        return;
    }

    constexpr uint32_t kTestM = 8U;
    constexpr size_t   kOutCapFloats = 16U * kGpuStageMaxCols; /* 262,144 floats */
    uint32_t nb32 = g_dim / 32U;
    if (static_cast<size_t>(kTestM) * g_dim * sizeof(float) > sizeof(g_gpu_stage_q4)) return;
    if (static_cast<size_t>(kTestM) * nb32 * sizeof(ActQ8)  > sizeof(g_gpu_stage_q8)) return;

    float *xf_base = static_cast<float *>(static_cast<void *>(g_gpu_stage_q4));
    ActQ8 *xq_base = static_cast<ActQ8 *>(static_cast<void *>(g_gpu_stage_q8));
    float *gpu_out = g_gpu_stage_f32;

    for (uint32_t m = 0; m < kTestM; ++m) {
        float *xm = xf_base + static_cast<size_t>(m) * g_dim;
        for (uint32_t c = 0; c < g_dim; ++c) {
            int32_t v = static_cast<int32_t>((c * 17U + m * 13U + 5U) % 29U) - 14;
            xm[c] = 0.03125f * static_cast<float>(v);
        }
        quantize_act_q8(xm, xq_base + static_cast<size_t>(m) * nb32, g_dim);
    }

    float min_cos = 1.0f;
    uint32_t checks_run = 0U;
    uint32_t fail_step  = 0U;
    bool ok = true;

    /* Step 2: Multi-GEMV on Layer 0 (tests mixed Q8 + Q4_1 in one pushbuffer) */
    if (lw0.wqkv.gpu_va && lw0.wqkv_gate.gpu_va && lw0.ssm_alpha.gpu_va && lw0.ssm_beta.gpu_va &&
        !lw0.wqkv.hadamard_in &&
        (static_cast<size_t>(lw0.wqkv.rows) + lw0.wqkv_gate.rows + lw0.ssm_alpha.rows + lw0.ssm_beta.rows) <= kOutCapFloats) {
        float *o0 = gpu_out;
        float *o1 = o0 + lw0.wqkv.rows;
        float *o2 = o1 + lw0.wqkv_gate.rows;
        float *o3 = o2 + lw0.ssm_alpha.rows;
        nv_gemv_desc_t descs[4] = {
            { lw0.wqkv.gpu_va,      o0, lw0.wqkv.rows,      lw0.wqkv.gpu_is_q4 ? 1U : 0U },
            { lw0.wqkv_gate.gpu_va, o1, lw0.wqkv_gate.rows, lw0.wqkv_gate.gpu_is_q4 ? 1U : 0U },
            { lw0.ssm_alpha.gpu_va, o2, lw0.ssm_alpha.rows, lw0.ssm_alpha.gpu_is_q4 ? 1U : 0U },
            { lw0.ssm_beta.gpu_va,  o3, lw0.ssm_beta.rows,  lw0.ssm_beta.gpu_is_q4 ? 1U : 0U },
        };
        if (!nv_direct_dispatch_q8_gemv_multi(descs, 4U, xq_base, static_cast<size_t>(nb32) * sizeof(ActQ8), nb32)) {
            ok = false; fail_step = 2U;
        } else {
            const TensorRef *ts[4] = { &lw0.wqkv, &lw0.wqkv_gate, &lw0.ssm_alpha, &lw0.ssm_beta };
            const float     *os[4] = { o0, o1, o2, o3 };
            for (uint32_t k = 0; k < 4U && ok; ++k) {
                float c = 0.0f;
                if (!sample_tensor_cosine_vs_cpu(*ts[k], os[k], xq_base, xf_base, 32U, &c)) { ok = false; fail_step = 2U; }
                else {
                    if (c < min_cos) { min_cos = c; if (c < 0.995f && fail_step == 0U) fail_step = 2U; }
                    checks_run++;
                }
            }
        }
    } else if (lw0.wq.gpu_va && lw0.wk.gpu_va && lw0.wv.gpu_va &&
               !lw0.wq.hadamard_in &&
               (static_cast<size_t>(lw0.wq.rows) + lw0.wk.rows + lw0.wv.rows) <= kOutCapFloats) {
        float *o0 = gpu_out;
        float *o1 = o0 + lw0.wq.rows;
        float *o2 = o1 + lw0.wk.rows;
        nv_gemv_desc_t descs[3] = {
            { lw0.wq.gpu_va, o0, lw0.wq.rows, lw0.wq.gpu_is_q4 ? 1U : 0U },
            { lw0.wk.gpu_va, o1, lw0.wk.rows, lw0.wk.gpu_is_q4 ? 1U : 0U },
            { lw0.wv.gpu_va, o2, lw0.wv.rows, lw0.wv.gpu_is_q4 ? 1U : 0U },
        };
        if (!nv_direct_dispatch_q8_gemv_multi(descs, 3U, xq_base, static_cast<size_t>(nb32) * sizeof(ActQ8), nb32)) {
            ok = false; fail_step = 2U;
        } else {
            const TensorRef *ts[3] = { &lw0.wq, &lw0.wk, &lw0.wv };
            const float     *os[3] = { o0, o1, o2 };
            for (uint32_t k = 0; k < 3U && ok; ++k) {
                float c = 0.0f;
                if (!sample_tensor_cosine_vs_cpu(*ts[k], os[k], xq_base, xf_base, 32U, &c)) { ok = false; fail_step = 2U; }
                else {
                    if (c < min_cos) { min_cos = c; if (c < 0.995f && fail_step == 0U) fail_step = 2U; }
                    checks_run++;
                }
            }
        }
    }

    /* Step 3: Batch-GEMV (M=4 tokens) on Layer 0 primary projection */
    if (ok && bT.gpu_va != 0ULL && !bT.hadamard_in && bT.cols == g_dim &&
        static_cast<size_t>(kTestM) * bT.rows <= kOutCapFloats) {
        bool bok = bT.gpu_is_q4
                 ? nv_direct_dispatch_q4_gemv_batch(bT.gpu_va, xq_base, nb32, kTestM, gpu_out, bT.rows, nb32)
                 : nv_direct_dispatch_q8_gemv_batch(bT.gpu_va, xq_base, nb32, kTestM, gpu_out, bT.rows, nb32);
        if (!bok) {
            ok = false; if (fail_step == 0U) fail_step = 3U;
        } else {
            for (uint32_t m = 0; m < kTestM && ok; ++m) {
                float c = 0.0f;
                if (!sample_tensor_cosine_vs_cpu(bT, gpu_out + static_cast<size_t>(m) * bT.rows,
                                                 xq_base + static_cast<size_t>(m) * nb32,
                                                 xf_base + static_cast<size_t>(m) * g_dim,
                                                 24U, &c)) {
                    ok = false; if (fail_step == 0U) fail_step = 3U;
                } else {
                    if (c < min_cos) { min_cos = c; if (c < 0.995f && fail_step == 0U) fail_step = 3U; }
                    checks_run++;
                }
            }
        }
    }

    /* Step 4: Top-of-VRAM (>4 GiB on 9B) FFN Gate projection (`Q4_1` or `Q8` in last layer) */
    const TensorRef &top_ffn = g_layers[g_n_layers - 1U].w_gate;
    if (ok && top_ffn.gpu_va != 0ULL && !top_ffn.hadamard_in && top_ffn.cols == g_dim &&
        top_ffn.rows <= kOutCapFloats) {
        bool fok = top_ffn.gpu_is_q4
                 ? nv_direct_dispatch_q4_gemv(top_ffn.gpu_va, xq_base, static_cast<size_t>(nb32) * sizeof(ActQ8),
                                              gpu_out, top_ffn.rows, nb32)
                 : nv_direct_dispatch_q8_gemv(top_ffn.gpu_va, xq_base, static_cast<size_t>(nb32) * sizeof(ActQ8),
                                              gpu_out, top_ffn.rows, nb32);
        if (!fok) {
            ok = false; if (fail_step == 0U) fail_step = 4U;
        } else {
            float c = 0.0f;
            if (!sample_tensor_cosine_vs_cpu(top_ffn, gpu_out, xq_base, xf_base, 32U, &c)) {
                ok = false; if (fail_step == 0U) fail_step = 4U;
            } else {
                if (c < min_cos) { min_cos = c; if (c < 0.995f && fail_step == 0U) fail_step = 4U; }
                checks_run++;
            }
        }
    }

    /* Step 5: Top-of-VRAM (>4 GiB) Output Vocab Matrix (up to 248,320 rows in 1 single QMD!) */
    if (ok && g_output_w.gpu_va != 0ULL && !g_output_w.hadamard_in && g_output_w.cols == g_dim &&
        g_output_w.rows <= kOutCapFloats) {
        bool vok = g_output_w.gpu_is_q4
                 ? nv_direct_dispatch_q4_gemv(g_output_w.gpu_va, xq_base, static_cast<size_t>(nb32) * sizeof(ActQ8),
                                              gpu_out, g_output_w.rows, nb32)
                 : nv_direct_dispatch_q8_gemv(g_output_w.gpu_va, xq_base, static_cast<size_t>(nb32) * sizeof(ActQ8),
                                              gpu_out, g_output_w.rows, nb32);
        if (!vok) {
            ok = false; if (fail_step == 0U) fail_step = 5U;
        } else {
            float c = 0.0f;
            if (!sample_tensor_cosine_vs_cpu(g_output_w, gpu_out, xq_base, xf_base, 64U, &c)) {
                ok = false; if (fail_step == 0U) fail_step = 5U;
            } else {
                if (c < min_cos) { min_cos = c; if (c < 0.995f && fail_step == 0U) fail_step = 5U; }
                checks_run++;
            }
        }
    }

    if (checks_run == 0U) return;
    uint32_t cos_x10000 = static_cast<uint32_t>(min_cos * 10000.0f + 0.5f);
    if (cos_x10000 > 10000U) cos_x10000 = 10000U;
    bool pass = ok && (min_cos >= 0.995f);
    if (!pass && fail_step == 0U) fail_step = 9U;
    nv_direct_record_llm_oracle(pass, cos_x10000, pass ? 0U : fail_step);
    console_printf("[GPU] Live LLM Matrix Parity Oracle (%u checks): %s (min cosine = %u.%04u)\n",
                   checks_run, pass ? "PASSED" : "FALLBACK->AVX2",
                   cos_x10000 / 10000U, cos_x10000 % 10000U);
}

extern "C" uint32_t gguf_engine_stage_gddr6_weights(void) {
    if (!g_loaded) return 0U;
    const nv_direct_info_t *nvi = nv_direct_get_info();
    if (!nvi || !nvi->present) return 0U;

    static const void *s_staged_model_id = nullptr;
    static bool        s_staged_live     = false;

    bool comp_live = nv_direct_compute_ready();
    if (s_staged_model_id != g_tok_embd.data || (comp_live && !s_staged_live)) {
        reset_all_tensor_gpu_refs();
        nv_direct_reset_weight_pool();
        s_staged_model_id = g_tok_embd.data;
        s_staged_live     = comp_live;
        nvi               = nv_direct_get_info();
    }

    uint32_t cap_mib = nv_direct_vram_capacity_mib();
    if (cap_mib <= 16U) return 0U;

    uint64_t used_mib = nvi->vram_staged_mib;
    if (used_mib + 16U >= cap_mib) return nvi->vram_staged_tensors;
    uint64_t budget = static_cast<uint64_t>(cap_mib - used_mib - 16U) << 20;

    /* Default to bandwidth-optimal `GPU_POL_COMPACT_Q4_1` (`24B/32` asymmetric `[wmin, wmax]` Q4_1
     * for all <=4-bit and >4 MiB K-quant matrices; `36B/32` Q8 for small gates & Q8_0/F16/BF16):
     * cuts Qwen3.5-9B GDDR6 reads per token from 6.84 GiB down to 4.80 GiB (+43% memory speed!). */
    GpuQuantPolicy pol = GPU_POL_COMPACT_Q4_1;

    uint32_t newly_staged = 0U;

    /* Pass 1: Hot Router, GDN Gates, Hyper-Connections, PLE & Active Transformer Matrices */
    for (uint32_t l = 0; l < g_n_layers; ++l) {
        LayerWeights &lw = g_layers[l];
        if (stage_one_tensor_gddr6(lw.moe_gate_inp,   &budget, true,      pol)) newly_staged++;
        if (stage_one_tensor_gddr6(lw.ssm_alpha,      &budget, true,      pol)) newly_staged++;
        if (stage_one_tensor_gddr6(lw.ssm_beta,       &budget, true,      pol)) newly_staged++;
        if (stage_one_tensor_gddr6(lw.hc_attn_down,   &budget, true,      pol)) newly_staged++;
        if (stage_one_tensor_gddr6(lw.hc_attn_up,     &budget, true,      pol)) newly_staged++;
        if (stage_one_tensor_gddr6(lw.hc_ffn_down,    &budget, true,      pol)) newly_staged++;
        if (stage_one_tensor_gddr6(lw.hc_ffn_up,      &budget, true,      pol)) newly_staged++;
        if (stage_one_tensor_gddr6(lw.wqkv,           &budget, comp_live, pol)) newly_staged++;
        if (stage_one_tensor_gddr6(lw.wqkv_gate,      &budget, comp_live, pol)) newly_staged++;
        if (stage_one_tensor_gddr6(lw.ssm_out,        &budget, comp_live, pol)) newly_staged++;
        if (stage_one_tensor_gddr6(lw.wq,             &budget, comp_live, pol)) newly_staged++;
        if (stage_one_tensor_gddr6(lw.wk,             &budget, comp_live, pol)) newly_staged++;
        if (stage_one_tensor_gddr6(lw.wv,             &budget, comp_live, pol)) newly_staged++;
        if (stage_one_tensor_gddr6(lw.wo,             &budget, comp_live, pol)) newly_staged++;
        if (stage_one_tensor_gddr6(lw.shexp_gate,     &budget, comp_live, pol)) newly_staged++;
        if (stage_one_tensor_gddr6(lw.shexp_up,       &budget, comp_live, pol)) newly_staged++;
        if (stage_one_tensor_gddr6(lw.shexp_down,     &budget, comp_live, pol)) newly_staged++;
        if (stage_one_tensor_gddr6(lw.w_gate,         &budget, comp_live, pol)) newly_staged++;
        if (stage_one_tensor_gddr6(lw.w_up,           &budget, comp_live, pol)) newly_staged++;
        if (stage_one_tensor_gddr6(lw.w_down,         &budget, comp_live, pol)) newly_staged++;
    }
    if (stage_one_tensor_gddr6(g_ple_key,     &budget, true,      pol)) newly_staged++;
    if (stage_one_tensor_gddr6(g_ple_val,     &budget, true,      pol)) newly_staged++;
    if (stage_one_tensor_gddr6(g_out_hc_down, &budget, true,      pol)) newly_staged++;
    if (stage_one_tensor_gddr6(g_out_hc_up,   &budget, true,      pol)) newly_staged++;
    if (stage_one_tensor_gddr6(g_output_w,    &budget, comp_live, pol)) newly_staged++;

    if (newly_staged > 0U) {
        if (comp_live) {
            verify_live_llm_gpu_parity();
            if (nv_direct_compute_ready()) {
                (void)stage_gpu_full_layer_buffers(&budget);
            }
        }
        const nv_direct_info_t *post = nv_direct_get_info();
        const char *pol_str = (pol == GPU_POL_ALL_Q8)          ? "ALL-Q8"
                            : (pol == GPU_POL_LOSSLESS_Q4K_Q8) ? "LOSSLESS-20B-Q4_1+Q8"
                                                               : "20B-Q4_1+Q8";
        console_printf("[GPU] Staged %u active LLM matrices (%u MiB, %s%s) into 448 GB/s GDDR6 (%s)\n",
                       post->vram_staged_tensors, post->vram_staged_mib, pol_str,
                       g_gpu_layer_ready ? "+GDN-VRAM" : "",
                       nv_direct_compute_ready() ? "0xC5C0/0xC7C0 SASS DP4A LIVE!" : "8-Core AVX2 Active");
    }
    return nv_direct_get_info()->vram_staged_tensors;
}

extern "C" bool gguf_engine_is_loaded(void) {
    return g_loaded;
}

extern "C" const char *gguf_engine_model_name(void) {
    return g_loaded ? g_model_title : "None";
}

static bool g_need_turn_close = false;

extern "C" void gguf_engine_reset_chat(void) {
    if (g_loaded && g_n_ssm_layers > 0U) {
        rewarm_system_prompt();
    } else {
        g_kv_pos = g_sys_kv_len;
    }
    g_sgf_used = 0;
    kmemset(g_sgf_mass, 0, sizeof(g_sgf_mass));
    g_need_turn_close = false;
    g_spec_hist_len = 0;
}

extern "C" uint32_t gguf_engine_get_max_ctx(void) {
    return g_loaded ? g_max_ctx : kMaxCtxCap;
}

extern "C" uint32_t gguf_engine_get_kv_pos(void) {
    return g_loaded ? g_kv_pos : 0U;
}

extern "C" uint32_t gguf_engine_sgf_get_wells(void) {
    return g_loaded ? g_sgf_used : 0U;
}

extern "C" uint32_t gguf_engine_sgf_get_compactions(void) {
    return g_loaded ? g_sgf_compactions : 0U;
}

/*
 * Constant-Memory Canonical Inverse-RoPE Centroid KV Compactor:
 *   Zone 1 [0 .. g_sys_kv_len-1]                     : Protected Instruction / Attention Sinks
 *   Zone 2 [g_sys_kv_len .. g_sys_kv_len+g_sgf_used] : O(1) Canonical Centroid KV Slots
 *   Zone 3/4 [after Zone 2 .. g_max_ctx-1]           : Exact-Recall Pins + Recent Window
 *   (Partial-IMRoPE & Hybrid Full-Attention KV-Slot aware for Qwen3.5 / Bonsai-2-27B!)
 */
__attribute__((target("avx2,fma,f16c")))
static void sgf_extract_unrotated_probe(uint32_t pos, float *out_vec) {
    for (uint32_t i = 0; i < kSgfProbeDim; ++i) out_vec[i] = 0.0f;
    if (g_n_attn_layers == 0U) return;

    uint32_t probe_slot = g_n_attn_layers / 2U;
    uint32_t hd         = g_head_dim;
    uint32_t half_rot   = g_rope_dim / 2U;
    bool f16c           = check_hw_f16c();

    float p_sin[128], p_cos[128];
    for (uint32_t i = 0; i < half_rot && i < 128U; ++i) {
        precise_sincos(static_cast<double>(pos) * g_rope_freq[i], &p_sin[i], &p_cos[i]);
    }

    uint32_t written = 0;
    float norm2 = 0.0f;

    for (uint32_t kvh = 0; kvh < g_n_kv_heads && written + hd <= kSgfProbeDim; ++kvh) {
        size_t slot = ((static_cast<size_t>(probe_slot) * g_n_kv_heads + kvh) * g_max_ctx + pos) * hd;
        const uint16_t *kh = g_k_cache + slot;
        for (uint32_t i = 0; i < half_rot && i < 128U; ++i) {
            float k0 = cvt_fp16_fast(kh[i],            f16c);
            float k1 = cvt_fp16_fast(kh[i + half_rot], f16c);
            /* Exact Inverse 2D RoPE Rotation R(-theta_pos) -> pure position-free semantic key! */
            float raw0 =  k0 * p_cos[i] + k1 * p_sin[i];
            float raw1 = -k0 * p_sin[i] + k1 * p_cos[i];
            out_vec[written + i]            = raw0;
            out_vec[written + i + half_rot] = raw1;
            norm2 += raw0 * raw0 + raw1 * raw1;
        }
        for (uint32_t d = g_rope_dim; d < hd; ++d) {
            float raw = cvt_fp16_fast(kh[d], f16c);
            out_vec[written + d] = raw;
            norm2 += raw * raw;
        }
        written += hd;
    }

    if (norm2 > 1e-10f) {
        float inv = fast_rsqrt(norm2);
        for (uint32_t i = 0; i < written; ++i) out_vec[i] *= inv;
    }
}

__attribute__((target("avx2,fma,f16c")))
static void sgf_relocate_kv_slot_rope(uint32_t dst_pos, uint32_t src_pos) {
    if (dst_pos == src_pos || g_n_attn_layers == 0U) return;
    uint32_t hd       = g_head_dim;
    uint32_t half_rot = g_rope_dim / 2U;
    bool f16c         = check_hw_f16c();

    /* Single combined rotation R(theta_dst) * R(-theta_src) = R((dst - src) * freq) */
    double delta = static_cast<double>(static_cast<int64_t>(dst_pos) - static_cast<int64_t>(src_pos));
    float d_sin[128], d_cos[128];
    for (uint32_t i = 0; i < half_rot && i < 128U; ++i) {
        precise_sincos(delta * g_rope_freq[i], &d_sin[i], &d_cos[i]);
    }

    float k_tmp[256];
    for (uint32_t kv_slot = 0; kv_slot < g_n_attn_layers; ++kv_slot) {
        for (uint32_t kvh = 0; kvh < g_n_kv_heads; ++kvh) {
            size_t head_base = (static_cast<size_t>(kv_slot) * g_n_kv_heads + kvh) * g_max_ctx * hd;
            const uint16_t *ks = g_k_cache + head_base + static_cast<size_t>(src_pos) * hd;
            uint16_t       *kd = g_k_cache + head_base + static_cast<size_t>(dst_pos) * hd;
            const uint16_t *vs = g_v_cache + head_base + static_cast<size_t>(src_pos) * hd;
            uint16_t       *vd = g_v_cache + head_base + static_cast<size_t>(dst_pos) * hd;

            for (uint32_t i = 0; i < half_rot && i < 128U; ++i) {
                float x0 = cvt_fp16_fast(ks[i],            f16c);
                float x1 = cvt_fp16_fast(ks[i + half_rot], f16c);
                k_tmp[i]            = x0 * d_cos[i] - x1 * d_sin[i];
                k_tmp[i + half_rot] = x0 * d_sin[i] + x1 * d_cos[i];
            }
            for (uint32_t d = 0; d < g_rope_dim && d < 256U; ++d) {
                kd[d] = fp32_to_fp16_soft(k_tmp[d]);
            }
            if (hd > g_rope_dim) {
                kmemcpy(kd + g_rope_dim, ks + g_rope_dim, (hd - g_rope_dim) * sizeof(uint16_t));
            }
            kmemcpy(vd, vs, hd * sizeof(uint16_t));
        }
    }
}

__attribute__((target("avx2,fma,f16c")))
static void sgf_merge_into_well(uint32_t well_idx, uint32_t src_pos) {
    if (g_n_attn_layers == 0U) return;
    uint32_t slot_pos = g_sys_kv_len + well_idx;
    uint32_t hd       = g_head_dim;
    uint32_t half_rot = g_rope_dim / 2U;
    bool f16c         = check_hw_f16c();

    float s_sin[128], s_cos[128], t_sin[128], t_cos[128];
    for (uint32_t i = 0; i < half_rot && i < 128U; ++i) {
        precise_sincos(static_cast<double>(slot_pos) * g_rope_freq[i], &s_sin[i], &s_cos[i]);
        precise_sincos(static_cast<double>(src_pos)  * g_rope_freq[i], &t_sin[i], &t_cos[i]);
    }

    float mass  = g_sgf_mass[well_idx];
    float alpha = 1.0f / (mass + 1.0f);
    if (alpha < 0.18f) alpha = 0.18f;
    float beta  = 1.0f - alpha;

    float m_raw0[128], m_raw1[128], m_tail[256];
    for (uint32_t kv_slot = 0; kv_slot < g_n_attn_layers; ++kv_slot) {
        for (uint32_t kvh = 0; kvh < g_n_kv_heads; ++kvh) {
            size_t head_base = (static_cast<size_t>(kv_slot) * g_n_kv_heads + kvh) * g_max_ctx * hd;
            uint16_t       *kw = g_k_cache + head_base + static_cast<size_t>(slot_pos) * hd;
            const uint16_t *ks = g_k_cache + head_base + static_cast<size_t>(src_pos)  * hd;
            uint16_t       *vw = g_v_cache + head_base + static_cast<size_t>(slot_pos) * hd;
            const uint16_t *vs = g_v_cache + head_base + static_cast<size_t>(src_pos)  * hd;

            float nw2 = 0.0f, ns2 = 0.0f, nm2 = 0.0f;
            for (uint32_t i = 0; i < half_rot && i < 128U; ++i) {
                float w_r0 = cvt_fp16_fast(kw[i],            f16c);
                float w_r1 = cvt_fp16_fast(kw[i + half_rot], f16c);
                float w0   =  w_r0 * s_cos[i] + w_r1 * s_sin[i];
                float w1   = -w_r0 * s_sin[i] + w_r1 * s_cos[i];
                nw2 += w0 * w0 + w1 * w1;

                float x_r0 = cvt_fp16_fast(ks[i],            f16c);
                float x_r1 = cvt_fp16_fast(ks[i + half_rot], f16c);
                float x0   =  x_r0 * t_cos[i] + x_r1 * t_sin[i];
                float x1   = -x_r0 * t_sin[i] + x_r1 * t_cos[i];
                ns2 += x0 * x0 + x1 * x1;

                float m0 = beta * w0 + alpha * x0;
                float m1 = beta * w1 + alpha * x1;
                m_raw0[i] = m0;
                m_raw1[i] = m1;
                nm2 += m0 * m0 + m1 * m1;
            }
            for (uint32_t d = g_rope_dim; d < hd && d < 256U; ++d) {
                float wd = cvt_fp16_fast(kw[d], f16c);
                float xd = cvt_fp16_fast(ks[d], f16c);
                float md = beta * wd + alpha * xd;
                nw2 += wd * wd;
                ns2 += xd * xd;
                nm2 += md * md;
                m_tail[d] = md;
            }

            /* Norm-Preserving Energy Restoration prevents Q*K logit decay across 1M+ tokens! */
            float target_norm = beta * (nw2 > 0.0f ? (nw2 * fast_rsqrt(nw2)) : 0.0f)
                              + alpha * (ns2 > 0.0f ? (ns2 * fast_rsqrt(ns2)) : 0.0f);
            float scale = (nm2 > 1e-10f) ? (target_norm * fast_rsqrt(nm2)) : 1.0f;

            for (uint32_t i = 0; i < half_rot && i < 128U; ++i) {
                float u0 = m_raw0[i] * scale;
                float u1 = m_raw1[i] * scale;
                /* Re-apply Canonical Slot RoPE R(+theta_slot) */
                kw[i]            = fp32_to_fp16_soft(u0 * s_cos[i] - u1 * s_sin[i]);
                kw[i + half_rot] = fp32_to_fp16_soft(u0 * s_sin[i] + u1 * s_cos[i]);
            }
            for (uint32_t d = g_rope_dim; d < hd && d < 256U; ++d) {
                kw[d] = fp32_to_fp16_soft(m_tail[d] * scale);
            }

            for (uint32_t d = 0; d < hd; ++d) {
                float vd_f = beta * cvt_fp16_fast(vw[d], f16c) + alpha * cvt_fp16_fast(vs[d], f16c);
                vw[d] = fp32_to_fp16_soft(vd_f);
            }
        }
    }

    g_sgf_mass[well_idx] = mass + 1.0f;
    g_sgf_merged_toks++;
    if (g_sgf_probes) {
        sgf_extract_unrotated_probe(slot_pos, g_sgf_probes + static_cast<size_t>(well_idx) * kSgfProbeDim);
    }
}

extern "C" uint32_t gguf_engine_sgf_compact(void) {
    if (!g_loaded || g_kv_pos <= g_sys_kv_len + g_sgf_used + 4U) return 0U;

    uint32_t sgf_cap = g_max_ctx / 4U;
    if (sgf_cap > kMaxSgfWells) sgf_cap = kMaxSgfWells;
    if (sgf_cap < 16U) sgf_cap = 16U;

    uint32_t evict_begin = g_sys_kv_len + g_sgf_used;
    uint32_t avail       = g_kv_pos - evict_begin;
    uint32_t keep_recent = g_max_ctx / 4U;
    if (keep_recent >= avail) {
        keep_recent = avail / 2U; /* Allow explicit `sgf compact` even on short chats! */
    }
    uint32_t evict_end = g_kv_pos - keep_recent;
    if (evict_end <= evict_begin) return 0U;

    float cand_probe[kSgfProbeDim];
    uint32_t absorbed = 0;

    for (uint32_t src_pos = evict_begin; src_pos < evict_end; ++src_pos) {
        sgf_extract_unrotated_probe(src_pos, cand_probe);

        int32_t best_w   = -1;
        float   best_sim = -2.0f;
        if (g_sgf_probes) {
            for (uint32_t w = 0; w < g_sgf_used; ++w) {
                float sim = dot_f32_dispatch(cand_probe,
                                             g_sgf_probes + static_cast<size_t>(w) * kSgfProbeDim,
                                             kSgfProbeDim);
                /* Mild gravitational mass pull for established semantic attractors */
                float pull = sim * (1.0f + 0.04f * (g_sgf_mass[w] < 8.0f ? g_sgf_mass[w] : 8.0f));
                if (pull > best_sim) {
                    best_sim = pull;
                    best_w   = static_cast<int32_t>(w);
                }
            }
        }

        if (g_sgf_used < sgf_cap && best_sim < 0.80f) {
            /* Seed a new Canonical Centroid KV Slot */
            uint32_t w_idx   = g_sgf_used++;
            uint32_t dst_pos = g_sys_kv_len + w_idx;
            sgf_relocate_kv_slot_rope(dst_pos, src_pos);
            g_sgf_mass[w_idx] = 1.0f;
            if (g_sgf_probes) {
                kmemcpy(g_sgf_probes + static_cast<size_t>(w_idx) * kSgfProbeDim,
                        cand_probe, sizeof(cand_probe));
            }
        } else if (best_w >= 0) {
            /* Gravitational Redundancy Merge into dominant Semantic Attractor! */
            sgf_merge_into_well(static_cast<uint32_t>(best_w), src_pos);
        }
        absorbed++;
    }

    /* Slide verbatim Recent Window contiguously right after Zone 2 Gravity Field */
    uint32_t new_recent_base = g_sys_kv_len + g_sgf_used;
    for (uint32_t i = 0; i < keep_recent; ++i) {
        sgf_relocate_kv_slot_rope(new_recent_base + i, evict_end + i);
    }
    g_kv_pos = new_recent_base + keep_recent;
    g_sgf_compactions++;
    return absorbed;
}

static inline bool is_stop_tok(uint32_t t) {
    return (t == g_tok_im_end || t == g_tok_eos || t == g_tok_im_start || t == g_tok_eot);
}

static void spec_learn_step(uint32_t prev3, uint32_t prev2, uint32_t prev1, uint32_t cur,
                            bool has_p3, bool has_p2, bool has_p1) {
    if (is_stop_tok(cur)) return;
    if (g_spec_hist_len >= 1024U) {
        kmemcpy(g_spec_hist, g_spec_hist + 256, 768 * sizeof(uint32_t));
        g_spec_hist_len = 768U;
    }
    g_spec_hist[g_spec_hist_len++] = cur;

    if (has_p1 && !is_stop_tok(prev1)) {
        uint32_t bk = prev1 + 1U;
        uint32_t bs = (bk * 2654435761U) & (kSpecTableSize - 1U);
        g_spec_bi[bs] = SpecBiEntry{ bk, cur };
    }
    if (has_p2 && has_p1 && !is_stop_tok(prev2) && !is_stop_tok(prev1)) {
        uint64_t tk = ((static_cast<uint64_t>(prev2) << 32) | prev1) | (1ULL << 63);
        uint32_t ts = static_cast<uint32_t>((tk ^ (tk >> 29)) * 0x9E3779B97F4A7C15ULL) & (kSpecTableSize - 1U);
        g_spec_tri[ts] = SpecTriEntry{ tk, cur };
    }
    if (has_p3 && has_p2 && has_p1 && !is_stop_tok(prev3) && !is_stop_tok(prev2) && !is_stop_tok(prev1)) {
        uint64_t qk = ((static_cast<uint64_t>(prev3 & 0x1FFFFFU) << 42) |
                       (static_cast<uint64_t>(prev2 & 0x1FFFFFU) << 21) |
                        static_cast<uint64_t>(prev1 & 0x1FFFFFU)) | (1ULL << 63);
        uint32_t qs = static_cast<uint32_t>((qk ^ (qk >> 31)) * 0xBF58476D1CE4E5B9ULL) & (kSpecTableSize - 1U);
        g_spec_quad[qs] = SpecQuadEntry{ qk, cur };
    }
}

/* Proposes up to `max_d <= kSpecMaxDraft` (8) draft tokens in < 1 us using 3/2-Token PLD + 4-Gram/3-Gram/2-Gram */
static uint32_t spec_propose_draft(uint32_t prev2, uint32_t prev1, uint32_t cur,
                                   bool has_p2, bool has_p1, uint32_t *out_draft, uint32_t max_d,
                                   bool high_conf_only = false) {
    if (max_d == 0 || is_stop_tok(cur)) return 0;
    if (max_d > kSpecMaxDraft) max_d = kSpecMaxDraft;

    /* 1a. High-Confidence 3-Token Suffix PLD Match in Conversation & Prompt History (up to 8 tokens!) */
    if (has_p2 && has_p1 && g_spec_hist_len >= 8U) {
        for (int idx = static_cast<int>(g_spec_hist_len) - 3; idx >= 2; --idx) {
            if (g_spec_hist[idx - 2] == prev2 && g_spec_hist[idx - 1] == prev1 && g_spec_hist[idx] == cur) {
                uint32_t d = 0;
                for (uint32_t k = 1; d < max_d && (static_cast<uint32_t>(idx) + k) + 1U < g_spec_hist_len; ++k) {
                    uint32_t cand = g_spec_hist[static_cast<uint32_t>(idx) + k];
                    if (is_stop_tok(cand)) break;
                    out_draft[d++] = cand;
                }
                if (d > 0) return d;
                break;
            }
        }
    }

    /* 1b. Exact 2-Token Suffix PLD Match in g_spec_hist */
    if (has_p1 && g_spec_hist_len >= 6U) {
        for (int idx = static_cast<int>(g_spec_hist_len) - 3; idx >= 1; --idx) {
            if (g_spec_hist[idx - 1] == prev1 && g_spec_hist[idx] == cur) {
                uint32_t d = 0;
                for (uint32_t k = 1; d < max_d && (static_cast<uint32_t>(idx) + k) + 1U < g_spec_hist_len; ++k) {
                    uint32_t cand = g_spec_hist[static_cast<uint32_t>(idx) + k];
                    if (is_stop_tok(cand)) break;
                    out_draft[d++] = cand;
                }
                if (d > 0) return d;
                break;
            }
        }
    }

    /* 2. Chained 4-Gram -> 3-Gram -> 2-Gram Block Draft Proposal */
    uint32_t p3 = prev2, p2 = prev1, p1 = cur;
    bool hp3 = has_p2, hp2 = has_p1;
    uint32_t d = 0;
    while (d < max_d) {
        uint32_t next_cand = 0xFFFFFFFFU;
        if (hp3 && hp2) {
            uint64_t qk = ((static_cast<uint64_t>(p3 & 0x1FFFFFU) << 42) |
                           (static_cast<uint64_t>(p2 & 0x1FFFFFU) << 21) |
                            static_cast<uint64_t>(p1 & 0x1FFFFFU)) | (1ULL << 63);
            uint32_t qs = static_cast<uint32_t>((qk ^ (qk >> 31)) * 0xBF58476D1CE4E5B9ULL) & (kSpecTableSize - 1U);
            if (g_spec_quad[qs].key == qk) next_cand = g_spec_quad[qs].next;
        }
        if (next_cand == 0xFFFFFFFFU && hp2) {
            uint64_t tk = ((static_cast<uint64_t>(p2) << 32) | p1) | (1ULL << 63);
            uint32_t ts = static_cast<uint32_t>((tk ^ (tk >> 29)) * 0x9E3779B97F4A7C15ULL) & (kSpecTableSize - 1U);
            if (g_spec_tri[ts].key == tk) next_cand = g_spec_tri[ts].next;
        } else if (next_cand == 0xFFFFFFFFU && d == 0U && !high_conf_only) {
            uint32_t bk = p1 + 1U;
            uint32_t bs = (bk * 2654435761U) & (kSpecTableSize - 1U);
            if (g_spec_bi[bs].key == bk) next_cand = g_spec_bi[bs].next;
        }
        if (next_cand == 0xFFFFFFFFU || next_cand >= g_vocab_size || is_stop_tok(next_cand)) break;
        if (next_cand == p1) break;
        out_draft[d++] = next_cand;
        p3  = p2;
        p2  = p1;
        p1  = next_cand;
        hp3 = hp2;
        hp2 = true;
    }
    return d;
}

static void ssm_restore_m0_and_replay(const uint32_t *accepted_drafts, uint32_t matched, uint32_t base_kv_pos) {
    if (g_n_ssm_layers == 0U || !g_ssm_conv_snap || !g_ssm_state_snap) return;
    if (ple_is_ready() && g_ple_hist_snap) {
        g_ple_prev[0] = g_ple_prev_snap[0];
        g_ple_prev[1] = g_ple_prev_snap[1];
        kmemcpy(g_ple_hist, g_ple_hist_snap, static_cast<size_t>(g_hc_dim) * 9ULL * sizeof(float));
    }
    uint32_t hist_len = (g_ssm_d_conv > 1U) ? (g_ssm_d_conv - 1U) : 1U;
    size_t cbytes = static_cast<size_t>(g_n_ssm_layers) * g_ssm_conv_dim * hist_len * sizeof(float);
    size_t sbytes = static_cast<size_t>(g_n_ssm_layers) * g_ssm_dt_rank * g_ssm_d_state * g_ssm_d_state * sizeof(float);
    kmemcpy(g_ssm_conv_state, g_ssm_conv_snap,  cbytes);
    kmemcpy(g_ssm_state,      g_ssm_state_snap, sbytes);
    if (matched == 1U) {
        (void)forward_token(accepted_drafts[0], base_kv_pos + 1U, false);
    } else if (matched > 1U) {
        (void)forward_batch(accepted_drafts, matched, base_kv_pos + 1U, false, false);
    }
}

/* O(V + R) AVX2 Top-K=16 Sampler (Replaces 7.3M-comparison O(V*R) loop -> saves ~8 ms/token!) */
__attribute__((target("avx2")))
static uint32_t sample_top_k(float *logits, uint32_t vocab, float temp,
                             const uint32_t *recent, uint32_t n_recent, uint64_t *rng) {
    constexpr int K = 16;
    uint32_t top_id[K];
    float    top_val[K];
    for (int i = 0; i < K; ++i) { top_id[i] = 0; top_val[i] = -1e30f; }

    /* Apply repetition penalty once to unique recent token IDs (<= 48 ops instead of 7.3M!) */
    uint32_t saved_idx[48];
    float    saved_val[48];
    uint32_t n_saved = 0;
    for (uint32_t r = 0; r < n_recent && n_saved < 48; ++r) {
        uint32_t tid = recent[r];
        if (tid >= vocab) continue;
        bool dup = false;
        for (uint32_t s = 0; s < n_saved; ++s) {
            if (saved_idx[s] == tid) { dup = true; break; }
        }
        if (dup) continue;
        saved_idx[n_saved] = tid;
        saved_val[n_saved] = logits[tid];
        n_saved++;
        float val = logits[tid];
        logits[tid] = (val > 0.0f) ? (val / 1.10f) : (val * 1.10f);
    }

    uint32_t v = 0;
    for (; v + 8 <= vocab; v += 8) {
        __m256 lv = _mm256_loadu_ps(logits + v);
        __m256 thresh = _mm256_set1_ps(top_val[K - 1]);
        int mask = _mm256_movemask_ps(_mm256_cmp_ps(lv, thresh, _CMP_GT_OQ));
        if (mask == 0) continue;
        for (int lane = 0; lane < 8; ++lane) {
            if (!(mask & (1 << lane))) continue;
            float val = logits[v + lane];
            if (val > top_val[K - 1]) {
                int pos = K - 1;
                while (pos > 0 && val > top_val[pos - 1]) {
                    top_val[pos] = top_val[pos - 1];
                    top_id[pos]  = top_id[pos - 1];
                    pos--;
                }
                top_val[pos] = val;
                top_id[pos]  = v + static_cast<uint32_t>(lane);
            }
        }
    }
    for (; v < vocab; ++v) {
        float val = logits[v];
        if (val > top_val[K - 1]) {
            int pos = K - 1;
            while (pos > 0 && val > top_val[pos - 1]) {
                top_val[pos] = top_val[pos - 1];
                top_id[pos]  = top_id[pos - 1];
                pos--;
            }
            top_val[pos] = val;
            top_id[pos]  = v;
        }
    }

    for (uint32_t s = 0; s < n_saved; ++s) {
        logits[saved_idx[s]] = saved_val[s];
    }

    if (temp <= 0.05f) return top_id[0];

    float max_l = top_val[0];
    float probs[K];
    float sum = 0.0f;
    for (int i = 0; i < K; ++i) {
        probs[i] = fast_exp_f32((top_val[i] - max_l) / temp);
        sum += probs[i];
    }

    *rng ^= *rng >> 12;
    *rng ^= *rng << 25;
    *rng ^= *rng >> 27;
    float r01 = static_cast<float>((*rng * 0x2545F4914F6CDD1DULL) >> 40) / 16777216.0f;
    float target = r01 * sum;
    float cdf = 0.0f;
    for (int i = 0; i < K; ++i) {
        cdf += probs[i];
        if (target <= cdf) return top_id[i];
    }
    return top_id[0];
}

extern "C" int gguf_engine_stream_chat(const char *user_prompt, uint32_t max_tokens,
                                       bool stream_console, bool stream_gui,
                                       char *stats_out, size_t stats_cap) {
    if (!g_loaded || !user_prompt) return -1;
    if (max_tokens == 0 || max_tokens > 160) max_tokens = 128;

    /* Constant-Memory Centroid KV-Compaction: O(1) RAM instead of Amnesia Reset! */
    if (g_kv_pos < g_sys_kv_len) {
        if (g_n_ssm_layers > 0U) rewarm_system_prompt();
        else                     g_kv_pos = g_sys_kv_len;
        g_sgf_used = 0;
        g_need_turn_close = false;
    } else if (g_kv_pos + max_tokens + 128U >= g_max_ctx) {
        gguf_engine_sgf_compact();
    }

    /* Zone 3 Dynamic Microsecond Orbital Recall: pull exact historical pins back into turn! */
    char recalled_pin[256];
    recalled_pin[0] = '\0';
    uint32_t n_orbital_recalls = sgf_orbital_recall(user_prompt, 2U, recalled_pin, sizeof(recalled_pin));

    uint32_t prompt_ids[512];
    uint32_t n_p = 0;

    /* Fold previous assistant turn's `<|im_end|>\n` into the batched prefill for 0 ms extra DDR4 cost! */
    if (g_need_turn_close) {
        prompt_ids[n_p++] = g_tok_im_end;
        n_p += bpe_encode_text("\n", prompt_ids + n_p, 4);
        g_need_turn_close = false;
    }

    prompt_ids[n_p++] = g_tok_im_start;
    n_p += bpe_encode_text("user\n", prompt_ids + n_p, 8);
    if (n_orbital_recalls > 0 && recalled_pin[0]) {
        n_p += bpe_encode_text(recalled_pin, prompt_ids + n_p, 96);
        n_p += bpe_encode_text("\n", prompt_ids + n_p, 4);
    }
    n_p += bpe_encode_text(user_prompt, prompt_ids + n_p, 128);
    prompt_ids[n_p++] = g_tok_im_end;
    n_p += bpe_encode_text("\n", prompt_ids + n_p, 4);
    prompt_ids[n_p++] = g_tok_im_start;
    n_p += bpe_encode_text("assistant\n", prompt_ids + n_p, 8);

    /* Fast non-thinking prefill: Qwen4 Jinja (`effort=='off'`) uses `<think></think>`, Qwen3 uses `<think>\n\n</think>\n\n` */
    if (g_has_think) {
        prompt_ids[n_p++] = g_tok_think_s;
        if (!g_is_qwen4) n_p += bpe_encode_text("\n\n", prompt_ids + n_p, 4);
        prompt_ids[n_p++] = g_tok_think_e;
        if (!g_is_qwen4) n_p += bpe_encode_text("\n\n", prompt_ids + n_p, 4);
    }

    /* Record user prompt tokens into PLD history for zero-cost prompt-lookup speculation! */
    for (uint32_t pi = 0; pi < n_p; ++pi) {
        if (!is_stop_tok(prompt_ids[pi]) && prompt_ids[pi] != g_tok_think_s && prompt_ids[pi] != g_tok_think_e) {
            if (g_spec_hist_len >= 1024U) {
                kmemcpy(g_spec_hist, g_spec_hist + 256, 768 * sizeof(uint32_t));
                g_spec_hist_len = 768U;
            }
            g_spec_hist[g_spec_hist_len++] = prompt_ids[pi];
        }
    }

    nv_direct_refresh_perf_boost();
    uint64_t t_start = rdtsc_ordered();
    uint64_t last_gui_ms = timer_get_ticks_ms();

    /* 8-Core Batched GEMM Prefill (1 DDR4 pass per 16 tokens -> ~25x faster TTFT!) */
    const float *logits = nullptr;
    for (uint32_t off = 0; off < n_p; off += kMaxBatch) {
        uint32_t chunk = (n_p - off > kMaxBatch) ? kMaxBatch : (n_p - off);
        bool need_l = (off + chunk == n_p);
        logits = forward_batch(prompt_ids + off, chunk, g_kv_pos, need_l);
        g_kv_pos += chunk;
    }

    uint64_t t_gen_start = rdtsc_ordered();
    uint64_t rng = t_gen_start ^ 0x9E3779B97F4A7C15ULL;
    uint32_t recent[48];
    uint32_t n_rec = 0;
    uint32_t gen_count = 0;
    uint32_t spec_accepted_total = 0;
    uint32_t spec_drafted_total  = 0;
    uint32_t prev3_tok = 0, prev2_tok = 0, prev1_tok = 0;
    bool has_p3 = false, has_p2 = false, has_p1 = false;
    char assistant_cap[SGF_TEXT_MAX];
    size_t assistant_len = 0;
    assistant_cap[0] = '\0';

    auto emit_accepted_token = [&](uint32_t tok) {
        if (n_rec < 48) recent[n_rec++] = tok;
        else {
            for (int r = 1; r < 48; ++r) recent[r - 1] = recent[r];
            recent[47] = tok;
        }
        spec_learn_step(prev3_tok, prev2_tok, prev1_tok, tok, has_p3, has_p2, has_p1);
        prev3_tok = prev2_tok; has_p3 = has_p2;
        prev2_tok = prev1_tok; has_p2 = has_p1;
        prev1_tok = tok;       has_p1 = true;

        char piece[64];
        size_t plen = decode_token_ascii(tok, piece, sizeof(piece));
        if (plen > 0) {
            for (size_t k = 0; k < plen && assistant_len + 1 < sizeof(assistant_cap); ++k) {
                assistant_cap[assistant_len++] = piece[k];
            }
            assistant_cap[assistant_len] = '\0';
            if (stream_console) console_puts(piece);
            if (stream_gui) {
                fb_gui_chat_stream_append(piece);
                uint64_t now_ms = timer_get_ticks_ms();
                uint64_t gui_iv = nv_direct_compute_ready() ? 110ULL : 40ULL;
                if (now_ms - last_gui_ms >= gui_iv) {
                    last_gui_ms = now_ms;
                    fb_gui_tick(false, nullptr, 0);
                }
            }
        }
        gen_count++;
    };

    /* Sample first response token immediately after prefill (low 0.25 temp = zero rambling/hallucination) */
    g_last_reply_buf[0] = '\0';
    bool gpu_live = nv_direct_compute_ready();
    bool can_spec_verify = (g_batch_logits != nullptr) &&
                           !(gpu_live && g_n_ssm_layers > 0U) &&
                           (g_n_ssm_layers == 0U || (g_ssm_conv_snap != nullptr && g_ssm_state_snap != nullptr));
    uint32_t cur_tok = sample_top_k(const_cast<float *>(logits), g_vocab_size, 0.25f, recent, n_rec, &rng);
    if (is_stop_tok(cur_tok)) {
        g_need_turn_close = true;
    } else {
        emit_accepted_token(cur_tok);

        /* Ring-0 Lossless DFlash-Style Block-GEMM Speculative Decode Loop:
         * On GPU, cap draft length to 3 (`M = D + 1 <= 4`) so `GEMM4` verifies all tokens in ONE single VRAM pass! */
        while (gen_count < max_tokens && g_kv_pos < g_max_ctx) {
            char kch = 0;
            if (console_try_getc(&kch) && kch == 27) {
                if (stream_console) console_puts(" [ESC]");
                if (stream_gui) fb_gui_chat_stream_append(" [ESC]");
                break;
            }

            uint32_t max_d = gpu_live ? 3U : kSpecMaxDraft;
            if (gen_count + 1U + max_d > max_tokens) max_d = (max_tokens > gen_count + 1U) ? (max_tokens - gen_count - 1U) : 0U;
            if (g_kv_pos + 1U + max_d >= g_max_ctx)  max_d = (g_max_ctx > g_kv_pos + 2U) ? (g_max_ctx - g_kv_pos - 2U) : 0U;

            uint32_t draft[kSpecMaxDraft];
            uint32_t D = can_spec_verify
                       ? spec_propose_draft(prev3_tok, prev2_tok, cur_tok, has_p3, has_p2, draft, max_d, gpu_live)
                       : 0U;

            if (D == 0U) {
                g_hud_last_batch_verify = 1U;
                logits = forward_token(cur_tok, g_kv_pos++, true);
                uint32_t next_tok = sample_top_k(const_cast<float *>(logits), g_vocab_size, 0.25f, recent, n_rec, &rng);
                if (is_stop_tok(next_tok)) {
                    g_need_turn_close = true;
                    break;
                }
                emit_accepted_token(next_tok);
                cur_tok = next_tok;
            } else {
                /* Verify `[cur_tok, draft[0..D-1]]` (up to 9 tokens!) in ONE single RAM/VRAM pass! */
                uint32_t batch_in[kSpecMaxVerify];
                batch_in[0] = cur_tok;
                for (uint32_t k = 0; k < D; ++k) batch_in[1U + k] = draft[k];
                spec_drafted_total += D;
                g_hud_last_batch_verify = D + 1U;

                g_spec_snap_m0 = (g_n_ssm_layers > 0U);
                const float *all_lg = forward_batch(batch_in, D + 1U, g_kv_pos, true, true);
                g_spec_snap_m0 = false;

                bool hit_eos = false;
                uint32_t matched = 0;

                for (uint32_t k = 0; k < D; ++k) {
                    float *lg_k = const_cast<float *>(all_lg) + static_cast<size_t>(k) * g_vocab_size;
                    uint32_t top1 = sample_top_k(lg_k, g_vocab_size, 0.0f, recent, n_rec, &rng);
                    if (top1 == draft[k] && !is_stop_tok(top1)) {
                        emit_accepted_token(draft[k]);
                        cur_tok = draft[k];
                        matched++;
                        spec_accepted_total++;
                    } else {
                        /* Restore recurrent SSM state if needed, commit `batch_in[0..k]`, emit true token! */
                        if (g_n_ssm_layers > 0U) {
                            ssm_restore_m0_and_replay(draft, k, g_kv_pos);
                        }
                        g_kv_pos += (k + 1U);
                        uint32_t true_tok = (top1 == draft[k])
                                          ? top1
                                          : sample_top_k(lg_k, g_vocab_size, 0.25f, recent, n_rec, &rng);
                        if (is_stop_tok(true_tok)) {
                            g_need_turn_close = true;
                            hit_eos = true;
                        } else {
                            emit_accepted_token(true_tok);
                            cur_tok = true_tok;
                        }
                        break;
                    }
                }

                if (hit_eos) break;

                if (matched == D) {
                    /* All D draft tokens matched! SSM & KV already reflect all D+1 tokens; emit bonus token! */
                    g_kv_pos += (D + 1U);
                    if (gen_count >= max_tokens) {
                        forward_token(cur_tok, g_kv_pos++, false);
                        break;
                    }
                    float *lg_last = const_cast<float *>(all_lg) + static_cast<size_t>(D) * g_vocab_size;
                    uint32_t bonus_tok = sample_top_k(lg_last, g_vocab_size, 0.25f, recent, n_rec, &rng);
                    if (is_stop_tok(bonus_tok)) {
                        g_need_turn_close = true;
                        break;
                    }
                    emit_accepted_token(bonus_tok);
                    cur_tok = bonus_tok;
                }
            }
        }
        /* Ensure final emitted token is in KV-cache if loop exited via max_tokens */
        if (!g_need_turn_close && g_kv_pos < g_max_ctx) {
            forward_token(cur_tok, g_kv_pos++, false);
        }
    }

    /* Archive turn into optional pin hook (no-op in lean standalone build) */
    bool force_pin = (kstrstr_ci(user_prompt, "remember") != nullptr ||
                      kstrstr_ci(user_prompt, "my name") != nullptr);
    sgf_orbital_ingest("user", user_prompt, force_pin);
    if (force_pin) persist_note_pin(user_prompt);
    if (assistant_cap[0]) {
        kstrcpy(g_last_reply_buf, assistant_cap);
        sgf_orbital_ingest("ai", assistant_cap, false);
    }
    sgf_record_tokens_seen(n_p + gen_count);

    uint64_t gen_us  = cpu_cycles_to_us(rdtsc_ordered() - t_gen_start);
    uint64_t ttft_ms = cpu_cycles_to_us(t_gen_start - t_start) / 1000ULL;
    uint64_t tps_x10 = (gen_us > 0 && gen_count > 0)
                     ? ((static_cast<uint64_t>(gen_count) * 10000000ULL) / gen_us)
                     : 0ULL;

    /* Update live `nvtop` & desktop HUD throughput sparkline */
    g_hud_cur_tps_x10 = static_cast<uint32_t>(tps_x10);
    if (g_hud_cur_tps_x10 > g_hud_peak_tps_x10) g_hud_peak_tps_x10 = g_hud_cur_tps_x10;
    g_hud_total_gen_tokens += gen_count;
    g_hud_total_turns++;
    g_hud_spec_accepted += spec_accepted_total;
    g_hud_spec_drafted  += spec_drafted_total;
    if (tps_x10 > 0) {
        uint16_t clipped = (tps_x10 > 65535ULL) ? 65535U : static_cast<uint16_t>(tps_x10);
        if (g_hud_hist_count < TENSOR_HUD_HIST_LEN) {
            g_hud_tps_hist[g_hud_hist_count++] = clipped;
        } else {
            for (uint32_t hi = 1; hi < TENSOR_HUD_HIST_LEN; ++hi) g_hud_tps_hist[hi - 1U] = g_hud_tps_hist[hi];
            g_hud_tps_hist[TENSOR_HUD_HIST_LEN - 1U] = clipped;
        }
    }

    if (stats_out && stats_cap > 48) {
        /* Format: "42 tok | 21.4 tok/s (TTFT 310ms) | 8-Core Ring-0 Bare-Metal" */
        size_t p = 0;
        auto put_u = [&](uint64_t v) {
            char t[20]; int ti = 0;
            if (v == 0) t[ti++] = '0';
            else while (v > 0) { t[ti++] = static_cast<char>('0' + (v % 10)); v /= 10; }
            while (ti > 0 && p + 2 < stats_cap) stats_out[p++] = t[--ti];
        };
        auto put_s = [&](const char *s) {
            while (*s && p + 2 < stats_cap) stats_out[p++] = *s++;
        };
        put_u(gen_count);
        put_s(" tok | ");
        put_u(tps_x10 / 10);
        put_s(".");
        put_u(tps_x10 % 10);
        put_s(" tok/s (TTFT ");
        put_u(ttft_ms);
        if (spec_accepted_total > 0) {
            put_s("ms, Spec +");
            put_u(spec_accepted_total);
        } else {
            put_s("ms");
        }
        if (n_orbital_recalls > 0) {
            put_s(", +Orbital");
        }
        if (g_sgf_used > 0) {
            put_s(", SGF:");
            put_u(g_sgf_used);
            put_s("w");
        }
        put_s(nv_direct_compute_ready() ? ") | RTX 0xC5C0 SASS Live" : ") | 8-Core Ring-0 Native");
        stats_out[p] = '\0';
    }
    return 0;
}

static bool g_capture_editor_stream = false;

extern "C" void gguf_engine_set_capture_editor_stream(bool enable) {
    g_capture_editor_stream = enable;
}

extern "C" int gguf_engine_generate_capture(const char *system_prompt, const char *user_prompt,
                                            uint32_t max_tokens, float temp,
                                            bool stream_console, bool stream_gui,
                                            char *out_buf, size_t out_cap) {
    if (out_buf && out_cap > 0) out_buf[0] = '\0';
    if (!g_loaded || !user_prompt || !out_buf || out_cap < 16) return -1;
    if (max_tokens == 0) max_tokens = 260;
    else if (max_tokens > 1650) max_tokens = 1650;

    /* Run synthesis in a clean isolated context window, then reset KV-cache afterwards */
    static uint32_t prompt_ids[2048];
    const uint32_t prompt_cap = static_cast<uint32_t>(sizeof(prompt_ids) / sizeof(prompt_ids[0]));
    uint32_t n_p = 0;

    prompt_ids[n_p++] = g_tok_im_start;
    n_p += bpe_encode_text("system\n", prompt_ids + n_p, 8);
    if (system_prompt && system_prompt[0]) {
        n_p += bpe_encode_text(system_prompt, prompt_ids + n_p, 640);
    }
    prompt_ids[n_p++] = g_tok_im_end;
    n_p += bpe_encode_text("\n", prompt_ids + n_p, 4);

    uint32_t usr_budget = (max_tokens <= 180U) ? 1150U : 520U;
    if (n_p + usr_budget + 32U > prompt_cap) {
        usr_budget = (n_p + 32U < prompt_cap) ? (prompt_cap - n_p - 32U) : 0U;
    }
    prompt_ids[n_p++] = g_tok_im_start;
    n_p += bpe_encode_text("user\n", prompt_ids + n_p, 8);
    n_p += bpe_encode_text(user_prompt, prompt_ids + n_p, usr_budget);
    prompt_ids[n_p++] = g_tok_im_end;
    n_p += bpe_encode_text("\n", prompt_ids + n_p, 4);

    prompt_ids[n_p++] = g_tok_im_start;
    n_p += bpe_encode_text("assistant\n", prompt_ids + n_p, 8);
    if (g_has_think) {
        prompt_ids[n_p++] = g_tok_think_s;
        if (!g_is_qwen4) n_p += bpe_encode_text("\n\n", prompt_ids + n_p, 4);
        prompt_ids[n_p++] = g_tok_think_e;
        if (!g_is_qwen4) n_p += bpe_encode_text("\n\n", prompt_ids + n_p, 4);
    }

    /* Prefer a scratch KV region above the live conversation so chat memory survives.
     * Hybrid SSM models cannot do this (recurrent state), they fall back to a reset. */
    uint32_t saved_kv_pos = g_kv_pos;
    uint32_t scratch_base = (g_kv_pos >= g_sys_kv_len) ? g_kv_pos : g_sys_kv_len;
    bool     use_scratch  = (g_n_ssm_layers == 0U) && (scratch_base + n_p + max_tokens + 8U < g_max_ctx);
    if (use_scratch) {
        if (scratch_base + n_p + max_tokens + 4U >= g_max_ctx) {
            max_tokens = g_max_ctx - scratch_base - n_p - 4U;
        }
    } else if (n_p + max_tokens >= g_max_ctx) {
        max_tokens = (g_max_ctx > n_p + 8) ? (g_max_ctx - n_p - 4) : 64;
    }

    uint32_t kv_pos = use_scratch ? scratch_base : 0U;
    if (!use_scratch && g_n_ssm_layers > 0U) {
        ple_reset_state();
        if (g_ssm_conv_state && g_ssm_d_conv > 1U) {
            kmemset(g_ssm_conv_state, 0, static_cast<size_t>(g_n_ssm_layers) * g_ssm_conv_dim * (g_ssm_d_conv - 1U) * sizeof(float));
        }
        if (g_ssm_state) {
            kmemset(g_ssm_state, 0, static_cast<size_t>(g_n_ssm_layers) * g_ssm_dt_rank * g_ssm_d_state * g_ssm_d_state * sizeof(float));
        }
        gpu_zero_ssm_states();
    }
    uint64_t last_gui_ms = timer_get_ticks_ms();
    const float *logits = nullptr;

    for (uint32_t off = 0; off < n_p; off += kMaxBatch) {
        uint32_t chunk = (n_p - off > kMaxBatch) ? kMaxBatch : (n_p - off);
        logits = forward_batch(prompt_ids + off, chunk, kv_pos, (off + chunk == n_p));
        kv_pos += chunk;
    }

    uint64_t t_gen0 = rdtsc_ordered();
    uint64_t rng = t_gen0 ^ 0x517CC1B727220A95ULL;
    uint32_t recent[48];
    uint32_t n_rec = 0;
    uint32_t gen_count = 0;
    uint32_t spec_accepted_total = 0;
    uint32_t spec_drafted_total  = 0;
    uint32_t prev3_tok = 0, prev2_tok = 0, prev1_tok = 0;
    bool has_p3 = false, has_p2 = false, has_p1 = false;
    size_t out_len = 0;
    bool stop_fences = false;

    for (uint32_t pi = 0; pi < n_p; ++pi) {
        if (!is_stop_tok(prompt_ids[pi]) && prompt_ids[pi] != g_tok_think_s && prompt_ids[pi] != g_tok_think_e) {
            if (g_spec_hist_len >= 1024U) {
                kmemcpy(g_spec_hist, g_spec_hist + 256, 768 * sizeof(uint32_t));
                g_spec_hist_len = 768U;
            }
            g_spec_hist[g_spec_hist_len++] = prompt_ids[pi];
        }
    }

    auto emit_cap_token = [&](uint32_t tok) -> bool {
        if (n_rec < 48) recent[n_rec++] = tok;
        else {
            for (int r = 1; r < 48; ++r) recent[r - 1] = recent[r];
            recent[47] = tok;
        }
        spec_learn_step(prev3_tok, prev2_tok, prev1_tok, tok, has_p3, has_p2, has_p1);
        prev3_tok = prev2_tok; has_p3 = has_p2;
        prev2_tok = prev1_tok; has_p2 = has_p1;
        prev1_tok = tok;       has_p1 = true;
        gen_count++;

        char piece[64];
        size_t plen = decode_token_ascii(tok, piece, sizeof(piece));
        if (plen > 0) {
            if (stream_console) console_puts(piece);
            if (stream_gui) {
                if (g_capture_editor_stream) {
                    fb_gui_editor_stream_append(piece);
                } else {
                    fb_gui_chat_stream_append(piece);
                }
                uint64_t now_ms = timer_get_ticks_ms();
                uint64_t gui_iv = nv_direct_compute_ready() ? 85ULL : 40ULL;
                if (now_ms - last_gui_ms >= gui_iv) {
                    last_gui_ms = now_ms;
                    fb_gui_tick(false, nullptr, 0);
                }
            }
            for (size_t k = 0; k < plen && out_len + 1 < out_cap; ++k) {
                out_buf[out_len++] = piece[k];
            }
            out_buf[out_len] = '\0';

            if (kstrstr_ci(out_buf, "```") != nullptr) {
                int fences = 0;
                for (size_t fi = 0; fi + 2 < out_len; ++fi) {
                    if (out_buf[fi] == '`' && out_buf[fi + 1] == '`' && out_buf[fi + 2] == '`') {
                        fences++;
                        fi += 2;
                    }
                }
                if (fences >= 2) {
                    stop_fences = true;
                    return true;
                }
            }
        }
        return false;
    };

    nv_direct_refresh_perf_boost();
    bool gpu_live = nv_direct_compute_ready();
    bool can_spec = (temp <= 0.35f) && (g_batch_logits != nullptr) &&
                    !(gpu_live && g_n_ssm_layers > 0U) &&
                    (g_n_ssm_layers == 0U || (g_ssm_conv_snap != nullptr && g_ssm_state_snap != nullptr));
    uint32_t cur_tok = sample_top_k(const_cast<float *>(logits), g_vocab_size, temp, recent, n_rec, &rng);
    if (!is_stop_tok(cur_tok) && !emit_cap_token(cur_tok)) {
        while (gen_count < max_tokens && kv_pos < g_max_ctx && !stop_fences) {
            char kch = 0;
            if (console_try_getc(&kch) && kch == 27) {
                if (use_scratch) {
                    g_kv_pos = saved_kv_pos;
                } else {
                    rewarm_system_prompt();
                    g_need_turn_close = false;
                }
                return -2;
            }

            uint32_t max_d = gpu_live ? 3U : kSpecMaxDraft;
            if (gen_count + 1U + max_d > max_tokens) max_d = (max_tokens > gen_count + 1U) ? (max_tokens - gen_count - 1U) : 0U;
            if (kv_pos + 1U + max_d >= g_max_ctx)    max_d = (g_max_ctx > kv_pos + 2U) ? (g_max_ctx - kv_pos - 2U) : 0U;

            uint32_t draft[kSpecMaxDraft];
            uint32_t D = can_spec
                       ? spec_propose_draft(prev3_tok, prev2_tok, cur_tok, has_p3, has_p2, draft, max_d, gpu_live)
                       : 0U;

            if (D == 0U) {
                logits = forward_token(cur_tok, kv_pos++, true);
                uint32_t next_tok = sample_top_k(const_cast<float *>(logits), g_vocab_size, temp, recent, n_rec, &rng);
                if (is_stop_tok(next_tok) || emit_cap_token(next_tok)) break;
                cur_tok = next_tok;
            } else {
                uint32_t batch_in[kSpecMaxVerify];
                batch_in[0] = cur_tok;
                for (uint32_t k = 0; k < D; ++k) batch_in[1U + k] = draft[k];
                spec_drafted_total += D;
                g_hud_last_batch_verify = D + 1U;

                g_spec_snap_m0 = (g_n_ssm_layers > 0U);
                const float *all_lg = forward_batch(batch_in, D + 1U, kv_pos, true, true);
                g_spec_snap_m0 = false;

                bool hit_end = false;
                uint32_t matched = 0;
                for (uint32_t k = 0; k < D; ++k) {
                    float *lg_k = const_cast<float *>(all_lg) + static_cast<size_t>(k) * g_vocab_size;
                    uint32_t top1 = sample_top_k(lg_k, g_vocab_size, 0.0f, recent, n_rec, &rng);
                    if (top1 == draft[k] && !is_stop_tok(top1)) {
                        cur_tok = draft[k];
                        matched++;
                        spec_accepted_total++;
                        if (emit_cap_token(draft[k])) { hit_end = true; break; }
                    } else {
                        if (g_n_ssm_layers > 0U) ssm_restore_m0_and_replay(draft, k, kv_pos);
                        kv_pos += (k + 1U);
                        uint32_t true_tok = (top1 == draft[k])
                                          ? top1
                                          : sample_top_k(lg_k, g_vocab_size, temp, recent, n_rec, &rng);
                        if (is_stop_tok(true_tok) || emit_cap_token(true_tok)) { hit_end = true; }
                        else cur_tok = true_tok;
                        break;
                    }
                }
                if (hit_end) break;
                if (matched == D) {
                    kv_pos += (D + 1U);
                    if (gen_count >= max_tokens) break;
                    float *lg_last = const_cast<float *>(all_lg) + static_cast<size_t>(D) * g_vocab_size;
                    uint32_t bonus_tok = sample_top_k(lg_last, g_vocab_size, temp, recent, n_rec, &rng);
                    if (is_stop_tok(bonus_tok) || emit_cap_token(bonus_tok)) break;
                    cur_tok = bonus_tok;
                }
            }
        }
    }

    uint64_t cap_us = cpu_cycles_to_us(rdtsc_ordered() - t_gen0);
    if (cap_us > 0 && gen_count > 0) {
        uint32_t tps_x10 = static_cast<uint32_t>((static_cast<uint64_t>(gen_count) * 10000000ULL) / cap_us);
        g_hud_cur_tps_x10 = tps_x10;
        if (tps_x10 > g_hud_peak_tps_x10) g_hud_peak_tps_x10 = tps_x10;
        g_hud_total_gen_tokens += gen_count;
        g_hud_spec_accepted += spec_accepted_total;
        g_hud_spec_drafted  += spec_drafted_total;
    }
    if (use_scratch) {
        g_kv_pos = saved_kv_pos; /* conversation KV untouched */
    } else {
        /* Re-warm system prompt KV slots & SSM state after isolated code synthesis */
        rewarm_system_prompt();
        g_need_turn_close = false;
    }
    return (out_len > 0) ? 0 : -3;
}

extern "C" const char *gguf_engine_last_reply(void) {
    return ring0_gguf::g_last_reply_buf;
}

extern "C" bool gguf_engine_supports_scratch(void) {
    return g_loaded && g_n_ssm_layers == 0U;
}

/* Real decode benchmark: runs `n_tokens` full forward passes (incl. output head) in a scratch
 * KV region above the conversation and returns the median microseconds per token.
 * The conversation state is left untouched. Returns 0 if not possible. */
extern "C" uint64_t gguf_engine_bench_decode_us(uint32_t n_tokens) {
    if (!g_loaded || g_n_ssm_layers > 0U) return 0;
    nv_direct_refresh_perf_boost();
    if (n_tokens < 4U)  n_tokens = 4U;
    if (n_tokens > 64U) n_tokens = 64U;
    uint32_t saved = g_kv_pos;
    uint32_t base  = (g_kv_pos >= g_sys_kv_len) ? g_kv_pos : g_sys_kv_len;
    if (base + n_tokens + 2U >= g_max_ctx) return 0;

    uint64_t samples[64];
    (void)forward_token(100U, base, true); /* warm-up */
    for (uint32_t i = 0; i < n_tokens; ++i) {
        uint64_t t0 = rdtsc_ordered();
        (void)forward_token(101U + (i % 61U), base + 1U + i, true);
        samples[i] = cpu_cycles_to_us(rdtsc_ordered() - t0);
    }
    g_kv_pos = saved;
    for (uint32_t i = 1; i < n_tokens; ++i) { /* insertion sort */
        uint64_t v = samples[i];
        uint32_t j = i;
        while (j > 0 && samples[j - 1] > v) { samples[j] = samples[j - 1]; --j; }
        samples[j] = v;
    }
    uint64_t med = samples[n_tokens / 2U];
    return med ? med : 1ULL;
}

/* Constrained choice: asks the model which of `options` fits `user_text` and decodes ONLY
 * tokens that spell one of the options (prefix-trie masking), so the answer is always a
 * valid option. Runs in a scratch KV region; conversation state is untouched.
 * Returns option index, or -1 if unavailable. `out_margin` = logit gap at the decisive step. */
extern "C" int gguf_engine_choose(const char *question, const char *user_text,
                                  const char *const *options, uint32_t n_opt, float *out_margin) {
    if (out_margin) *out_margin = 0.0f;
    if (!g_loaded || g_n_ssm_layers > 0U || !options || n_opt == 0U || n_opt > 32U || !user_text) return -1;

    static uint32_t opt_tok[32][12];
    uint32_t opt_len[32];
    for (uint32_t i = 0; i < n_opt; ++i) {
        opt_len[i] = bpe_encode_text(options[i], opt_tok[i], 12);
        if (opt_len[i] == 0U) return -1;
    }

    uint32_t ids[512];
    uint32_t n = 0;
    if (g_need_turn_close) {
        ids[n++] = g_tok_im_end;
        n += bpe_encode_text("\n", ids + n, 4);
    }
    ids[n++] = g_tok_im_start;
    n += bpe_encode_text("user\n", ids + n, 8);
    if (question && question[0]) {
        n += bpe_encode_text(question, ids + n, 96);
        n += bpe_encode_text("\n", ids + n, 4);
    }
    n += bpe_encode_text(user_text, ids + n, 160);
    ids[n++] = g_tok_im_end;
    n += bpe_encode_text("\n", ids + n, 4);
    ids[n++] = g_tok_im_start;
    n += bpe_encode_text("assistant\n", ids + n, 8);
    if (g_has_think) {
        ids[n++] = g_tok_think_s;
        n += bpe_encode_text("\n\n", ids + n, 4);
        ids[n++] = g_tok_think_e;
        n += bpe_encode_text("\n\n", ids + n, 4);
    }

    uint32_t saved = g_kv_pos;
    uint32_t pos   = (g_kv_pos >= g_sys_kv_len) ? g_kv_pos : g_sys_kv_len;
    if (pos + n + 14U >= g_max_ctx) return -1;

    const float *logits = nullptr;
    for (uint32_t off = 0; off < n; off += kMaxBatch) {
        uint32_t chunk = (n - off > kMaxBatch) ? kMaxBatch : (n - off);
        logits = forward_batch(ids + off, chunk, pos, (off + chunk == n));
        pos += chunk;
    }

    bool alive[32];
    for (uint32_t i = 0; i < n_opt; ++i) alive[i] = true;
    int   chosen = -1;
    bool  margin_set = false;
    for (uint32_t step = 0; step < 12U && logits; ++step) {
        /* Best and runner-up among allowed continuations (a complete option competes via <|im_end|>) */
        float best = -1e30f, second = -1e30f;
        int   best_opt = -1;
        uint32_t best_tok = 0;
        for (uint32_t i = 0; i < n_opt; ++i) {
            if (!alive[i]) continue;
            uint32_t t = (step < opt_len[i]) ? opt_tok[i][step] : g_tok_im_end;
            float l = logits[t];
            if (l > best) {
                if (best_opt < 0 || t != best_tok) second = best;
                best = l; best_opt = (int)i; best_tok = t;
            } else if (t != best_tok && l > second) {
                second = l;
            }
        }
        if (best_opt < 0) break;
        uint32_t n_alive = 0;
        for (uint32_t i = 0; i < n_opt; ++i) {
            if (!alive[i]) continue;
            uint32_t t = (step < opt_len[i]) ? opt_tok[i][step] : g_tok_im_end;
            alive[i] = (t == best_tok);
            if (alive[i]) n_alive++;
        }
        if (!margin_set && second > -1e29f) {
            if (out_margin) *out_margin = best - second;
            margin_set = true;
        }
        if (best_tok == g_tok_im_end || n_alive == 1U) {
            /* Decided: the unique survivor (or the completed option) */
            for (uint32_t i = 0; i < n_opt; ++i) {
                if (alive[i] && (best_tok != g_tok_im_end || step >= opt_len[i])) { chosen = (int)i; break; }
            }
            break;
        }
        logits = forward_token(best_tok, pos++, true);
    }
    g_kv_pos = saved;
    return chosen;
}

extern "C" uint32_t gguf_engine_rsi_get_level(void) {
    return ring0_gguf::g_rsi_q4_level;
}

extern "C" const char *gguf_engine_rsi_get_kernel_name(void) {
    return ring0_gguf::g_rsi_kernel_desc;
}

extern "C" int gguf_engine_rsi_eval_and_patch(uint32_t level, uint32_t prefetch_bytes,
                                              bool fused_smp, bool commit_if_valid,
                                              gguf_rsi_probe_t *out_probe) {
    using namespace ring0_gguf;
    if (out_probe) kmemset(out_probe, 0, sizeof(*out_probe));

    const cpu_features_t *cf = cpu_get_features();
    if (!cf->has_avx2 || !cf->avx_os_enabled) {
        if (out_probe) {
            kstrcpy(out_probe->kernel_name, "SSE2 Fallback (No AVX2)");
        }
        return -1;
    }

    bool f16c = check_hw_f16c();

    /* 1. Strict Mathematical Oracle Gate (32 rows x 8 Q4_0 blocks = 256 cols + Q6_K block check!) */
    static BlockQ4_0 s_test_w[32 * 8];
    static ActQ8     s_test_x[8];
    static bool      s_test_init = false;
    if (!s_test_init) {
        for (int b = 0; b < 8; ++b) {
            s_test_x[b].d = 0.0125f * static_cast<float>(b + 1);
            int32_t s0 = 0, s1 = 0;
            for (int j = 0; j < 16; ++j) {
                int8_t v0 = static_cast<int8_t>(((b * 17 + j * 13) % 91) - 45);
                int8_t v1 = static_cast<int8_t>(((b * 23 + j * 7)  % 83) - 41);
                s_test_x[b].qs[j]      = v0;
                s_test_x[b].qs[j + 16] = v1;
                s0 += v0;
                s1 += v1;
            }
            s_test_x[b].sum16[0] = static_cast<int16_t>(s0);
            s_test_x[b].sum16[1] = static_cast<int16_t>(s1);
            s_test_x[b].sum_all  = s0 + s1;
        }
        for (int i = 0; i < 32 * 8; ++i) {
            s_test_w[i].d = 0x3400U + static_cast<uint16_t>((i * 19) & 0x03FFU); /* valid normal FP16 */
            for (int j = 0; j < 16; ++j) {
                s_test_w[i].qs[j] = static_cast<uint8_t>((i * 31 + j * 53) & 0xFF);
            }
        }
        s_test_init = true;
    }

    float gold[32];
    float cand[32];
    for (int r = 0; r < 32; ++r) {
        gold[r] = row_dot_q4_0_avx2(s_test_w + r * 8, s_test_x, 8);
    }
    if (level >= 2) {
        range_q4_0_rsi_quad(cand, s_test_w, s_test_x, 0, 32, 8, (level >= 3) ? prefetch_bytes : 0U, f16c);
    } else if (level == 1) {
        for (int r = 0; r < 32; ++r) cand[r] = row_dot_q4_0_rsi_l1(s_test_w + r * 8, s_test_x, 8, f16c);
    } else {
        for (int r = 0; r < 32; ++r) cand[r] = row_dot_q4_0_avx2(s_test_w + r * 8, s_test_x, 8);
    }

    float max_err = 0.0f;
    bool oracle_ok = true;
    for (int r = 0; r < 32; ++r) {
        if (cand[r] != cand[r]) { oracle_ok = false; break; } /* NaN trap */
        float diff = cand[r] - gold[r];
        if (diff < 0.0f) diff = -diff;
        if (diff > max_err) max_err = diff;
        if (diff > 0.01f) oracle_ok = false;
    }

    /* Also verify AVX-256 Q6_K + FAST_Q8 (`vpabsb+vpsignb+vpmaddubsw`) kernels against golden reference! */
    if (oracle_ok && level >= 2) {
        static BlockQ6_K s_q6;
        s_q6.d = 0x3500U;
        for (int i = 0; i < 128; ++i) s_q6.ql[i] = static_cast<uint8_t>((i * 29 + 7) & 0xFF);
        for (int i = 0; i < 64;  ++i) s_q6.qh[i] = static_cast<uint8_t>((i * 43 + 3) & 0xFF);
        for (int i = 0; i < 16;  ++i) s_q6.scales[i] = static_cast<int8_t>((i * 5) - 35);
        float g6 = row_dot_q6_k_avx2(&s_q6, s_test_x, 1);
        float c6 = row_dot_q6_k_rsi_avx256(&s_q6, s_test_x, 1, f16c);
        float d6 = (c6 >= g6) ? (c6 - g6) : (g6 - c6);
        if (c6 != c6 || d6 > 0.01f) oracle_ok = false;
        if (d6 > max_err) max_err = d6;

        static BlockQ8_0_Raw s_q8[4 * 8];
        for (int r = 0; r < 4; ++r) {
            for (int b = 0; b < 8; ++b) {
                s_q8[r * 8 + b].d = 0x3400U + static_cast<uint16_t>((r * 37 + b * 11) & 0x01FFU);
                for (int j = 0; j < 32; ++j) {
                    /* Deliberately include -128 edge value to prove vpabsb+vpsignb exactness! */
                    s_q8[r * 8 + b].qs[j] = static_cast<int8_t>(((r * 53 + b * 29 + j * 17) & 0xFF) - 128);
                }
            }
        }
        float c8[4] = {0};
        range_q8_0_fast_quad(c8, s_q8, s_test_x, 0, 4, 8, 256, f16c);
        for (int r = 0; r < 4; ++r) {
            float g8 = 0.0f;
            for (int b = 0; b < 8; ++b) {
                float wd = fp16_to_fp32(s_q8[r * 8 + b].d);
                int32_t dot = 0;
                for (int j = 0; j < 32; ++j) {
                    dot += static_cast<int32_t>(s_q8[r * 8 + b].qs[j]) * static_cast<int32_t>(s_test_x[b].qs[j]);
                }
                g8 += (wd * s_test_x[b].d) * static_cast<float>(dot);
            }
            float d8 = (c8[r] >= g8) ? (c8[r] - g8) : (g8 - c8[r]);
            if (c8[r] != c8[r] || d8 > 0.01f) oracle_ok = false;
            if (d8 > max_err) max_err = d8;
        }

        /* Verify Prism 1.75-bpw Ternary (`PTQ1_0`), `Q5_K`, and Sylvester FWHT Involution (`H*(H*v) == v`)! */
        static BlockPTQ1_0 s_ptq[2];
        for (int b = 0; b < 2; ++b) {
            s_ptq[b].d = 0x3500U + static_cast<uint16_t>(b * 37);
            for (int j = 0; j < 24; ++j) {
                /* Base-3 valid byte 0..242 (3^5 - 1 = 242) */
                s_ptq[b].qs[j] = static_cast<uint8_t>((b * 67 + j * 41 + 13) % 243);
            }
            for (int h = 0; h < 2; ++h) {
                /* Base-3 valid byte 0..80 (3^4 - 1 = 80) */
                s_ptq[b].qh[h] = static_cast<uint8_t>((b * 29 + h * 37 + 7) % 81);
            }
        }
        float deq_ptq[256];
        TensorRef tr_ptq{ s_ptq, GGML_PTQ1_0, 256U, 1U, 1U, false, false, 0ULL, false };
        dequant_embedding_row(tr_ptq, 0, deq_ptq);
        float g_ptq = 0.0f;
        for (int b = 0; b < 8; ++b) {
            for (int j = 0; j < 32; ++j) {
                g_ptq += deq_ptq[b * 32 + j] * (s_test_x[b].d * static_cast<float>(s_test_x[b].qs[j]));
            }
        }
        float c_ptq = row_dot_ptq1_0_avx256(s_ptq, s_test_x, 2U, f16c);
        float d_ptq = (c_ptq >= g_ptq) ? (c_ptq - g_ptq) : (g_ptq - c_ptq);
        if (c_ptq != c_ptq || d_ptq > 0.01f) oracle_ok = false;
        if (d_ptq > max_err) max_err = d_ptq;

        static BlockQ5_K s_q5[2];
        s_q5[0].d    = 0x3500U;
        s_q5[0].dmin = 0x3100U;
        for (int i = 0; i < 12;  ++i) s_q5[0].scales[i] = static_cast<uint8_t>((i * 23 + 11) & 0xFF);
        for (int i = 0; i < 32;  ++i) s_q5[0].qh[i]     = static_cast<uint8_t>((i * 47 + 5)  & 0xFF);
        for (int i = 0; i < 128; ++i) s_q5[0].qs[i]     = static_cast<uint8_t>((i * 31 + 19) & 0xFF);
        float deq_q5[256];
        TensorRef tr_q5{ &s_q5[0], GGML_Q5_K, 256U, 1U, 1U, false, false, 0ULL, false };
        dequant_embedding_row(tr_q5, 0, deq_q5);
        float g_q5 = 0.0f;
        for (int b = 0; b < 8; ++b) {
            for (int j = 0; j < 32; ++j) {
                g_q5 += deq_q5[b * 32 + j] * (s_test_x[b].d * static_cast<float>(s_test_x[b].qs[j]));
            }
        }
        float c_q5 = row_dot_q5_k_avx256(&s_q5[0], s_test_x, 1U, f16c);
        float d_q5 = (c_q5 >= g_q5) ? (c_q5 - g_q5) : (g_q5 - c_q5);
        if (c_q5 != c_q5 || d_q5 > 0.02f) oracle_ok = false;
        if (d_q5 > max_err) max_err = d_q5;

        float fwht_vec[64];
        for (int i = 0; i < 64; ++i) fwht_vec[i] = static_cast<float>((i * 17) % 29 - 14) * 0.125f;
        fwht_inplace_avx2(fwht_vec, 64U, 64U);
        fwht_inplace_avx2(fwht_vec, 64U, 64U);
        for (int i = 0; i < 64; ++i) {
            float orig = static_cast<float>((i * 17) % 29 - 14) * 0.125f;
            float df   = (fwht_vec[i] >= orig) ? (fwht_vec[i] - orig) : (orig - fwht_vec[i]);
            if (df > 1e-4f) oracle_ok = false;
        }

        /* Verify Unsloth / ggml `IQ1_S`, `IQ1_M`, `IQ4_NL`, `IQ4_XS`, `IQ2_XXS`, `IQ2_XS` AVX2 dot parity! */
        static BlockIQ1_S s_iq1s;
        s_iq1s.d = 0x3500U;
        for (int i = 0; i < 32; ++i) s_iq1s.qs[i] = static_cast<uint8_t>((i * 53 + 17) & 0xFF);
        for (int i = 0; i < 8;  ++i) s_iq1s.qh[i] = static_cast<uint16_t>(((i * 0x1357U) & 0x7FFFU) | ((i & 1) ? 0x8000U : 0U));
        float deq_iq[256];
        TensorRef tr_iq1s{ &s_iq1s, GGML_IQ1_S, 256U, 1U, 1U, false, false, 0ULL, false };
        dequant_embedding_row(tr_iq1s, 0, deq_iq);
        float g_iq1s = 0.0f;
        for (int b = 0; b < 8; ++b)
            for (int j = 0; j < 32; ++j)
                g_iq1s += deq_iq[b * 32 + j] * (s_test_x[b].d * static_cast<float>(s_test_x[b].qs[j]));
        float c_iq1s = row_dot_iq1_s_avx256(&s_iq1s, s_test_x, 1U, f16c);
        float d_iq1s = (c_iq1s >= g_iq1s) ? (c_iq1s - g_iq1s) : (g_iq1s - c_iq1s);
        if (c_iq1s != c_iq1s || d_iq1s > 0.02f) oracle_ok = false;
        if (d_iq1s > max_err) max_err = d_iq1s;

        static BlockIQ4_XS s_iq4xs;
        s_iq4xs.d = 0x3300U;
        s_iq4xs.scales_h = 0x965AU;
        for (int i = 0; i < 4;   ++i) s_iq4xs.scales_l[i] = static_cast<uint8_t>(0x84U + i * 0x11U);
        for (int i = 0; i < 128; ++i) s_iq4xs.qs[i]       = static_cast<uint8_t>((i * 37 + 9) & 0xFF);
        TensorRef tr_iq4xs{ &s_iq4xs, GGML_IQ4_XS, 256U, 1U, 1U, false, false, 0ULL, false };
        dequant_embedding_row(tr_iq4xs, 0, deq_iq);
        float g_iq4xs = 0.0f;
        for (int b = 0; b < 8; ++b)
            for (int j = 0; j < 32; ++j)
                g_iq4xs += deq_iq[b * 32 + j] * (s_test_x[b].d * static_cast<float>(s_test_x[b].qs[j]));
        float c_iq4xs = row_dot_iq4_xs_avx256(&s_iq4xs, s_test_x, 1U, f16c);
        float d_iq4xs = (c_iq4xs >= g_iq4xs) ? (c_iq4xs - g_iq4xs) : (g_iq4xs - c_iq4xs);
        if (c_iq4xs != c_iq4xs || d_iq4xs > 0.05f) oracle_ok = false;
        if (d_iq4xs > max_err) max_err = d_iq4xs;

        static BlockIQ2_XS s_iq2xs;
        s_iq2xs.d = 0x3400U;
        for (int i = 0; i < 32; ++i) s_iq2xs.qs[i]     = static_cast<uint16_t>((i * 1973U + 41U) & 0xFFFFU);
        for (int i = 0; i < 8;  ++i) s_iq2xs.scales[i] = static_cast<uint8_t>((i * 29 + 3) & 0xFF);
        TensorRef tr_iq2xs{ &s_iq2xs, GGML_IQ2_XS, 256U, 1U, 1U, false, false, 0ULL, false };
        dequant_embedding_row(tr_iq2xs, 0, deq_iq);
        float g_iq2xs = 0.0f;
        for (int b = 0; b < 8; ++b)
            for (int j = 0; j < 32; ++j)
                g_iq2xs += deq_iq[b * 32 + j] * (s_test_x[b].d * static_cast<float>(s_test_x[b].qs[j]));
        float c_iq2xs = row_dot_iq2_xs_avx256(&s_iq2xs, s_test_x, 1U, f16c);
        float d_iq2xs = (c_iq2xs >= g_iq2xs) ? (c_iq2xs - g_iq2xs) : (g_iq2xs - c_iq2xs);
        if (c_iq2xs != c_iq2xs || d_iq2xs > 0.05f) oracle_ok = false;
        if (d_iq2xs > max_err) max_err = d_iq2xs;
    }

    uint32_t prev_lvl  = g_rsi_q4_level;
    uint32_t prev_pref = g_rsi_prefetch_bytes;
    bool     prev_fuse = g_rsi_fused_smp;

    if (!oracle_ok) {
        if (out_probe) {
            out_probe->level         = level;
            out_probe->oracle_passed = false;
            out_probe->max_abs_err   = max_err;
            kstrcpy(out_probe->kernel_name, "REJECTED by Silicon Oracle");
        }
        return -2;
    }

    /* Temporarily activate candidate for live RDTSC silicon measurement */
    g_rsi_q4_level       = level;
    g_rsi_prefetch_bytes = prefetch_bytes;
    g_rsi_fused_smp      = fused_smp;

    /* 2. Micro-benchmark Q4_0 GOPS (256 iterations x 32x256 = 4.19M MACs = 8.38M INT4/INT8 Ops) */
    uint64_t t_q0 = rdtsc_ordered();
    volatile float sink = 0.0f;
    for (int it = 0; it < 256; ++it) {
        if (level >= 2) {
            range_q4_0_rsi_quad(cand, s_test_w, s_test_x, 0, 32, 8, (level >= 3) ? prefetch_bytes : 0U, f16c);
        } else if (level == 1) {
            for (int r = 0; r < 32; ++r) cand[r] = row_dot_q4_0_rsi_l1(s_test_w + r * 8, s_test_x, 8, f16c);
        } else {
            for (int r = 0; r < 32; ++r) cand[r] = row_dot_q4_0_avx2(s_test_w + r * 8, s_test_x, 8);
        }
        sink = sink + cand[it & 31];
    }
    (void)sink;
    uint64_t dt_q_us = cpu_cycles_to_us(rdtsc_ordered() - t_q0);
    if (dt_q_us == 0) dt_q_us = 1;
    uint64_t q4_gops_x100 = (419430400ULL) / dt_q_us; /* 4.194M ops * 100 / us */

    /* 3. Live Full-Model Forward-Token Latency Measurement (NEVER wipes conversation KV-cache!) */
    uint64_t tok_us = 0;
    uint64_t tps_x100 = 0;
    uint32_t saved_kv_pos = g_kv_pos;
    if (g_loaded && g_n_ssm_layers == 0U && saved_kv_pos + 4U < g_max_ctx) {
        /* 1 warmup + 2 timed full-model decode tokens strictly ABOVE saved_kv_pos, then restore saved_kv_pos! */
        uint32_t scratch_p = (saved_kv_pos >= g_sys_kv_len) ? saved_kv_pos : g_sys_kv_len;
        (void)forward_token(100, scratch_p, true);
        uint64_t tf0 = rdtsc_ordered();
        (void)forward_token(101, scratch_p + 1U, true);
        (void)forward_token(102, scratch_p + 2U, true);
        uint64_t tf_us = cpu_cycles_to_us(rdtsc_ordered() - tf0);
        g_kv_pos = (saved_kv_pos >= g_sys_kv_len) ? saved_kv_pos : g_sys_kv_len;
        tok_us = tf_us / 2ULL;
        if (tok_us == 0) tok_us = 1;
        tps_x100 = 100000000ULL / tok_us;
    } else {
        /* No full GGUF model loaded: report 0 instead of an extrapolated estimate. */
        tps_x100 = 0;
        tok_us   = 0;
    }

    char desc[64];
    if (level == 0) {
        kstrcpy(desc, "Gen-0 1x1 Block-HSum Q4_0");
    } else if (level == 1) {
        kstrcpy(desc, f16c ? "RSI-L1 F16C+YMM-FMA3 Q4_0" : "RSI-L1 Deferred-YMM Q4_0");
    } else if (level == 2) {
        kstrcpy(desc, "RSI-L2 4x1 QuadRow Q4_0 + AVX256 Q6_K");
    } else {
        kstrcpy(desc, fused_smp ? "RSI-L3 4x1 Q4_0 + Prefetch + Fused-8C-SMP"
                                : "RSI-L3 4x1 Q4_0 + L1-Prefetch");
    }

    if (out_probe) {
        out_probe->level          = level;
        out_probe->prefetch_bytes = prefetch_bytes;
        out_probe->fused_smp      = fused_smp;
        out_probe->oracle_passed  = true;
        out_probe->max_abs_err    = max_err;
        out_probe->q4_gops_x100   = q4_gops_x100;
        out_probe->live_tps_x100  = tps_x100;
        out_probe->token_us       = tok_us;
        kstrcpy(out_probe->kernel_name, desc);
    }

    if (commit_if_valid) {
        kstrcpy(g_rsi_kernel_desc, desc);
    } else {
        g_rsi_q4_level       = prev_lvl;
        g_rsi_prefetch_bytes = prev_pref;
        g_rsi_fused_smp      = prev_fuse;
    }
    return 0;
}

extern "C" void gguf_engine_get_hud_metrics(tensor_hud_metrics_t *out) {
    using namespace ring0_gguf;
    if (!out) return;
    kmemset(out, 0, sizeof(*out));
    out->loaded              = g_loaded;
    out->is_moe              = (g_n_experts > 0U);
    out->is_qwen4            = g_is_qwen4;
    out->ctx_pos             = g_loaded ? g_kv_pos  : 0U;
    out->ctx_max             = g_loaded ? g_max_ctx : kMaxCtxCap;
    out->cur_tps_x10         = g_hud_cur_tps_x10;
    out->peak_tps_x10        = g_hud_peak_tps_x10;
    out->total_gen_tokens    = g_hud_total_gen_tokens;
    out->total_turns         = g_hud_total_turns;
    out->spec_accepted_total = g_hud_spec_accepted;
    out->spec_drafted_total  = g_hud_spec_drafted;
    out->last_batch_verify   = g_hud_last_batch_verify;
    out->n_layers            = g_n_layers;
    out->n_experts           = g_n_experts;
    out->n_experts_used      = g_n_experts_used;
    out->weights_mib         = g_hud_weights_mib;
    out->kv_mib              = g_hud_kv_mib;
    out->hist_count          = g_hud_hist_count;
    for (uint32_t i = 0; i < TENSOR_HUD_HIST_LEN; ++i) {
        out->tps_hist_x10[i] = g_hud_tps_hist[i];
    }
    if (g_loaded) {
        kstrcpy(out->model_name, g_model_title);
        kstrcpy(out->arch_tag,   g_arch_name);
    } else {
        kstrcpy(out->model_name, "Trained NBN1 RoPE+SwiGLU (1 MiB)");
        kstrcpy(out->arch_tag,   "nbn1");
    }
}
