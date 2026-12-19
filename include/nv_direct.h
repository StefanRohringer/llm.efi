#pragma once

#include "types.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct PACKED {
    uint64_t lo; /* [11:0]=Opcode, [15:12]=Pred, [23:16]=Rd, [31:24]=Ra, [63:32]=Sb/Imm */
    uint64_t hi; /* [40:0]=SrcC/Modifiers, [44:41]=Stall, [45]=Yield, [48:46]=WrBar, [51:49]=RdBar, [57:52]=WaitMask */
} nv_sass_inst128_t;

/* 5-Level NVIDIA Turing/Ampere/Ada GMMU v2 Virtual Memory Context (PD3 -> PD2 -> PD1 -> Dual-PD0 -> PTE) */
typedef struct {
    uint8_t *cpu_base;         /* 4K-aligned Ring-0 page-table arena */
    uint64_t dma_base;         /* Physical/FB base address of PD3 (page 0) */
    uint64_t page_capacity;    /* Total 4K pages in arena */
    uint64_t allocated_pages;  /* Allocated 4K pages (page 0 = PD3 root) */
    uint32_t table_aperture;   /* 1 = VIDMEM (FB), 2 = COHERENT_SYSMEM */
    uint32_t pointer_policy;   /* 0 = NO_ATS (bit 5), 1 = UVM volatile (bit 3) */
} nv_gmmu_v2_ctx_t;

typedef struct {
    uint64_t phys_addr;
    uint32_t aperture;         /* 0 = VIDMEM, 2 = COHERENT_SYSMEM */
    uint32_t leaf_bytes;       /* 4096 or 2097152 */
} nv_gmmu_walk_t;

typedef struct {
    bool     present;
    bool     mmio_ready;
    bool     vram_vault_ready;
    bool     falcon_rsa_locked;
    bool     vbios_bit_found;
    bool     vbios_fwsec_found;
    bool     wpr2_active;
    bool     sass_staged_vram;
    uint8_t  pci_bus;
    uint8_t  pci_slot;
    uint8_t  pci_func;
    uint8_t  pcie_gen;            /* PCIe Link Generation (1..5) */
    uint8_t  pcie_width;          /* Negotiated PCIe Link Width (x1..x16) */
    uint16_t pcie_gt_x10;         /* Link Speed in GT/s * 10 (e.g. 80 = 8.0 GT/s, 160 = 16.0 GT/s) */
    uint16_t vendor_id;
    uint16_t device_id;
    uint16_t subsys_vendor_id;
    uint16_t subsys_device_id;
    uint32_t pmc_boot0;
    uint32_t chip_arch_id;
    uint32_t gsp_cpuctl;
    uint32_t gsp_riscv_cpuctl;
    uint32_t gsp_mailbox0;
    uint32_t gsp_mailbox1;
    uint32_t sec2_cpuctl;
    uint32_t pgraph_status;       /* BAR0 + 0x400700 (bit 0 = engine busy) */
    bool     pgraph_busy;
    uint64_t wpr2_lo;
    uint64_t wpr2_hi;
    uint64_t bar0_phys;
    uint64_t bar1_phys;
    uint64_t bar3_phys;
    uint32_t vram_total_mib;
    uint32_t vram_vault_mib;      /* Direct BAR1 Write-Combining GDDR6 Tensor Vault (safe above GOP FB) */
    uint64_t vram_vault_phys;
    uint32_t die_temp_c;
    uint64_t pcie_vram_gbps_x100; /* Measured Ring-0 AVX2 -> GDDR6 PCIe streaming bandwidth (GB/s * 100) */
    uint32_t sass_insn_count;
    uint64_t sass_vram_offset;
    uint64_t qmd_vram_offset;
    uint64_t gpfifo_vram_offset;

    /* Signed NVIDIA GSP-RM RPC + Heavy-Secure SEC2 + GMMU v2 + Compute/DMA Channel State */
    bool     fw_bundle_present;
    bool     fw_sig_verified;
    bool     fw_radix3_ready;
    bool     fw_boot_attempted;
    bool     fw_frts_executed;
    bool     fw_wpr2_unlocked;
    bool     gsp_rpc_queues_ready;
    bool     gsp_init_done;
    bool     gmmu_v2_ready;
    bool     rm_compute_ready;
    bool     sass_smoke_verified;
    uint32_t fw_blob_count;
    uint32_t fw_matched_arch;     /* 1=TU10x, 2=TU11x, 4=GA100, 8=GA10x, 16=AD10x */
    uint64_t fw_bundle_bytes;
    uint64_t fw_gsp_image_bytes;
    uint32_t fw_gsp_sig_bytes;
    uint32_t fw_booter_bytes;
    uint32_t fw_booter_hs_off;
    uint32_t fw_booter_hs_size;
    uint32_t fw_booter_sig_patch;
    uint32_t fw_bootldr_bytes;
    uint32_t fw_fecs_bytes;
    uint32_t fw_gpccs_bytes;
    uint64_t fw_radix3_root_phys;
    uint32_t fw_radix3_pages;
    uint64_t gmmu_pd3_phys;
    uint32_t gmmu_mapped_pages;
    uint32_t rm_gpfifo_class;     /* 0xC46F (Turing) or 0xC56F (Ampere/Ada) */
    uint32_t rm_compute_class;    /* 0xC5C0 (Turing), 0xC7C0 (Ampere), 0xC9C0 (Ada) */
    uint32_t rm_copy_class;       /* 0xC5B5 (Turing) or 0xC7B5 (Ampere/Ada) */
    uint32_t rm_work_token;
    uint32_t doorbell_bar0_off;
    uint32_t vram_pool_total_mib; /* Mapped GDDR6 Tensor Pool (up to 7 GiB via GMMU v2 + CE DMA / BAR1 WC) */
    uint32_t vram_staged_mib;     /* Active MoE/GDN/Attention weights staged in GDDR6 */
    uint32_t vram_staged_tensors;
    uint64_t gpu_gemv_calls;      /* Live SASS IDP.4A.S8.S8 QMD kernel dispatches */
    uint64_t gpu_gemv_rows;
    uint32_t gsp_rpc_tx_count;
    uint32_t gsp_rpc_rx_count;
    uint32_t gsp_last_event;
    uint32_t frts_err_code;
    uint32_t fwsec_mailbox0;
    uint64_t wpr_meta_phys;
    uint32_t sec2_mailbox0;
    uint32_t sec2_mailbox1;
    char     fw_version[24];
    char     fw_sha_hex[17];
    char     fw_status_msg[96];

    char     gpu_model[64];
    char     arch_name[32];
} nv_direct_info_t;

/* Probe physical NVIDIA PCIe GPU, map BAR0 (UC) & BAR1 GDDR6 Vault (WC), parse NVFW.BIN & stage SASS */
void nv_direct_init(uint64_t active_gop_fb_phys);

/* Refresh live silicon die temperature, PGRAPH activity, PCIe link & Falcon/GSP status from BAR0 */
const nv_direct_info_t *nv_direct_get_info(void);

/* 5-Level GMMU v2 GPU Virtual Memory API + Deterministic Hardware-Layout Self-Test */
bool nv_gmmu_v2_init(nv_gmmu_v2_ctx_t *ctx, void *arena_4k, uint64_t dma_base,
                     uint64_t cap_pages, uint32_t table_aperture, uint32_t pointer_policy);
bool nv_gmmu_v2_map(nv_gmmu_v2_ctx_t *ctx, uint64_t gpu_va, uint64_t phys_addr,
                    uint32_t leaf_shift, uint32_t leaf_aperture, uint32_t is_volatile);
bool nv_gmmu_v2_walk(const nv_gmmu_v2_ctx_t *ctx, uint64_t gpu_va, nv_gmmu_walk_t *out);
int  nv_direct_gmmu_self_test(char *out_report, size_t report_cap);

/* Stream tensor data into/from RTX GDDR6 VRAM Vault via 256-bit AVX2 Write-Combining */
int  nv_direct_vram_write(uint64_t vault_offset, const void *src, size_t bytes);
int  nv_direct_vram_read(uint64_t vault_offset, void *dst, size_t bytes);

/* Assemble 128-bit SM75/SM86 SASS DP4A GEMV Kernel + 256B QMD v02.03/v03.00 + GPFIFO Pushbuffer & verify */
int  nv_direct_compile_sass_pipeline(uint32_t grid_rows, uint32_t k_blocks,
                                     char *out_report, size_t report_cap);

/* Execute Signed NVIDIA VBIOS FWSEC-FRTS + SEC2 Heavy-Secure Booter + GSP-RM M1/M2 RPC + GMMU v2 + Compute Channel */
int  nv_direct_boot_signed_firmware(char *out_report, size_t report_cap);
void nv_direct_format_firmware_report(char *out_buf, size_t cap);

/* Live Ring-0 AVX2 -> GDDR6 VRAM PCIe Bandwidth & Integrity Benchmark */
void nv_direct_format_status(char *out_buf, size_t cap, bool run_vram_bench);

/* Format live bare-metal nvtop GPU & Neural Telemetry HUD report (CLI & GUI) */
void nv_direct_format_nvtop(char *out_buf, size_t cap);

/* Live GDDR6 Tensor Vault Staging & 128-Bit SM75/SM86 SASS IDP.4A.S8.S8 GEMV Compute Dispatch */
bool     nv_direct_compute_ready(void);
uint32_t nv_direct_vram_capacity_mib(void);
void     nv_direct_reset_weight_pool(void);
uint64_t nv_direct_reserve_weight_vram(size_t total_bytes);
bool     nv_direct_upload_weight_vram(uint64_t dst_gpu_va, const void *src, size_t bytes);
bool     nv_direct_readback_weight_vram(void *dst, uint64_t src_gpu_va, size_t bytes);
uint64_t nv_direct_stage_weight_vram(const void *src, size_t bytes);
typedef struct {
    uint64_t w_gpu_va;
    float   *out_f32;
    uint32_t rows;
    uint32_t is_q4;   /* 0 = GpuBlockQ8 (36B/32), 1 = GpuBlockQ4_1 (20B/32 FP16 d,m asymmetric d*u + m) */
} nv_gemv_desc_t;

void     nv_direct_record_llm_oracle(bool passed, uint32_t cos_x10000, uint32_t fail_step);
void     nv_direct_refresh_perf_boost(void);

bool     nv_direct_dispatch_q8_gemv(uint64_t w_gpu_va, const void *xq_host, size_t xq_bytes,
                                    float *out_host, uint32_t rows, uint32_t nb32);
bool     nv_direct_dispatch_q4_gemv(uint64_t w_gpu_va, const void *xq_host, size_t xq_bytes,
                                    float *out_host, uint32_t rows, uint32_t nb32);
bool     nv_direct_dispatch_q8_gemv_multi(const nv_gemv_desc_t *descs, uint32_t count,
                                          const void *xq_host, size_t xq_bytes, uint32_t nb32);
bool     nv_direct_dispatch_q8_gemm_multi(const nv_gemv_desc_t *descs, uint32_t count,
                                          const void *xq_batch_host, uint32_t xq_stride_blocks,
                                          uint32_t M, uint32_t nb32);
bool     nv_direct_dispatch_q8_gemv_batch(uint64_t w_gpu_va, const void *xq_batch_host,
                                          uint32_t xq_stride_blocks, uint32_t M,
                                          float *out_batch_host, uint32_t rows, uint32_t nb32);
bool     nv_direct_dispatch_q4_gemv_batch(uint64_t w_gpu_va, const void *xq_batch_host,
                                          uint32_t xq_stride_blocks, uint32_t M,
                                          float *out_batch_host, uint32_t rows, uint32_t nb32);

/* Multi-Layer 1-Doorbell GDDR6-Resident Command Recorder (Zero CPU/PCIe Sync Across Layers!) */
typedef struct {
    uint64_t src_gpu_va;
    void    *dst_host;
    uint32_t bytes;
} nv_dma_read_desc_t;

bool     nv_direct_cmd_begin(const void *opt_upload_host, uint64_t opt_upload_dst_va, uint32_t upload_bytes);
bool     nv_direct_cmd_rmsnorm_q8(uint64_t act_out_va, uint64_t x_inout_va, uint64_t opt_res_va,
                                  uint64_t norm_w_va, uint32_t dim, uint32_t m_cols,
                                  float eps, uint32_t act_stride_bytes, uint64_t opt_f32_out_va);
bool     nv_direct_cmd_gemv_vram(uint64_t y_va, uint64_t w_va, uint64_t x_act_va,
                                 uint32_t rows, uint32_t nb32, bool is_q4);
bool     nv_direct_cmd_gemm_vram(uint64_t y_va, uint64_t w_va, uint64_t x_act_va,
                                 uint32_t rows, uint32_t nb32, uint32_t m_cols,
                                 uint32_t x_stride_bytes, uint32_t y_stride_bytes, bool is_q4);
bool     nv_direct_cmd_swiglu_q8(uint64_t act_out_va, uint64_t gate_va, uint64_t up_va,
                                 uint32_t nb32, uint32_t m_cols, uint32_t act_stride_bytes);
bool     nv_direct_cmd_gdn_conv(uint64_t qkv_inout_va, uint64_t conv_state_va, uint64_t conv_w_va,
                                uint32_t conv_dim, uint32_t m_cols, uint32_t d_conv);
bool     nv_direct_cmd_gdn_ssm_q8(uint64_t act_out_va, uint64_t state_va, uint64_t qkv_va,
                                  uint64_t z_va, uint64_t alpha_va, uint64_t beta_va,
                                  uint64_t ssm_a_va, uint64_t dt_bias_va, uint64_t ssm_norm_va,
                                  uint32_t n_k, uint32_t n_v, uint32_t m_cols,
                                  uint32_t act_stride_bytes, uint32_t flags, float eps);
bool     nv_direct_cmd_vec_ops(uint64_t dst_va, uint64_t opt_src_va, uint32_t count_elems, uint32_t mode);
bool     nv_direct_cmd_flush(const nv_dma_read_desc_t *reads, uint32_t n_reads);
uint64_t nv_direct_vram_act_va(void);
uint64_t nv_direct_vram_out_va(void);

#ifdef __cplusplus
}
#endif
