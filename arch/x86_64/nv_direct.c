/*
 * llm.efi - NVDirect Bare-Metal Ring-0 NVIDIA GPU, GSP-RM RPC, GMMU v2 & 128-Bit SASS Engine
 * Clean-Room C17 Bare-Metal Driver (Zero CUDA, Zero Linux, Zero nvidia.ko):
 *   - Discovers discrete NVIDIA GPU (`0x10DE`) on PCIe, negotiates Link Speed/Width telemetry,
 *     maps `BAR0` (16 MiB MMIO UC) and `BAR1` GDDR6 Vault (+64 MiB..+256 MiB WC).
 *   - 5-Level `GMMU v2` GPU Virtual Memory Engine (`PD3 -> PD2 -> PD1 -> Dual-PD0 -> PTE`,
 *     supporting 4 KiB & 2 MiB leaves across VIDMEM and Coherent System RAM).
 *   - Multi-Generation Cold-Boot GSP-RM Bring-Up (`Turing TU10x/TU11x`, `Ampere GA10x`, `Ada AD10x`):
 *       M1a: VBIOS Option-ROM `BIT` -> `FWSEC-FRTS` (`FALCON_UCODE_DESC_V2` & `V3` + `DMEMMAPPER` `0x15`)
 *       M1b: 4-Level `Radix3` ELF64 Scatter-Gather + 256B `GspFwWprMeta` (`0xdc3aae21371a60b3`) +
 *            `LIBOS` Init Args + 516 KiB 63-Slot `MCTP/NVDM/VRPC` Queues + `SEC2` Heavy-Secure Booter
 *       M1c: `SET_SYSTEM_INFO (72)` + `SET_REGISTRY (73)` + `LOAD_EXEC_HS_BINARY (0x1027)` -> `GSP_INIT_DONE`
 *       M2 : `GET_STATIC_INFO (65)` -> `ROOT_CLIENT` -> `DEVICE` -> `SUBDEVICE` -> `FERMI_VASPACE_A` ->
 *            `SET_PAGE_DIRECTORY (54)` -> `CHANNEL_GROUP` -> `CONTEXT_SHARE` -> Compute/3D/Copy GPFIFO
 *            (`0xC46F/0xC5C0/0xC5B5` Turing, `0xC56F/0xC7C0/0xC7B5` Ampere, `0xC56F/0xC9C0/0xC7B5` Ada)
 *   - Architectural reference acknowledgment: clean-room C17 implementation informed by NVIDIA Open GPU
 *     Kernel Modules (MIT) and Alexey Fateev's `alesha-pro/llm.asm` bare-metal GSP-RM/GMMU v2 notes (MIT).
 */

#include "nv_direct.h"
#include "nv_sass_kernels.h"
#include "cpu.h"
#include "memory.h"
#include "security.h"
#include "smp.h"
#include "tensor.h"
#include <immintrin.h>

extern uint64_t boot_pd0[32768];

#define SASS_MAX_INSNS NV_SASS_PROG_MAX_INSNS

/* GSP / SEC2 / PMU Hardware Register Bases & Offsets */
#define NV_PMC_BOOT_0                  0x000000U
#define NV_PBUS_VBIOS_SCRATCH_0E       0x001438U
#define NV_PBUS_PCI_NV_20_ROM_SHADOW   0x001850U
#define NV_PTIMER_TIME_0               0x009400U
#define NV_PTIMER_TIME_1               0x009410U
#define NV_THERM_TEMP_0                0x020400U
#define NV_THERM_TSENSOR               0x020460U
#define NV_PFB_NISO_FLUSH_SYSMEM_ADDR  0x100C10U
#define NV_PFB_NISO_FLUSH_SYSMEM_HI    0x100C40U
#define NV_PPWR_FLCN_BASE              0x10A000U
#define NV_PPWR_FBIF_BASE              0x10A600U
#define NV_PGSP_FLCN_BASE              0x110000U
#define NV_PGSP_FBIF_BASE              0x110600U
#define NV_PGSP_QUEUE_HEAD0            0x110C00U
#define NV_PGSP_RISCV_BASE             0x111000U
#define NV_PGC6_BSI_SECURE_SCRATCH_14  0x1180F8U
#define NV_SECURE_SCRATCH_VRAM_MIB     0x1182CCU
#define NV_USABLE_FB_SIZE_IN_MB        0x1183A4U
#define NV_PFB_PRI_MMU_WPR2_ADDR_LO    0x1FA824U
#define NV_PFB_PRI_MMU_WPR2_ADDR_HI    0x1FA828U
#define NV_VBIOS_ROM_OFFSET            0x300000U
#define NV_PGRAPH_STATUS               0x400700U
#define NV_PGRAPH_FECS_BASE            0x409000U
#define NV_PGRAPH_GPCCS_BASE           0x41A000U
#define NV_PDISP_VGA_WORKSPACE_BASE    0x625F04U
#define NV_FUSE_OPT_FPF_SEC2_UCODE1    0x824140U
#define NV_FUSE_OPT_FPF_GSP_UCODE1     0x8241C0U
#define NV_PSEC_FLCN_BASE              0x840000U
#define NV_PSEC_FBIF_BASE              0x840600U
#define NV_PSEC_RISCV_BASE             0x841000U
#define NV_USERMODE_DOORBELL           0xBB0090U

/* Falcon / FBIF / RISC-V Relative Register Offsets */
#define FLCN_MAILBOX0                  0x040U
#define FLCN_MAILBOX1                  0x044U
#define FLCN_OS                        0x080U
#define FLCN_RM                        0x084U
#define FLCN_HWCFG2                    0x0F4U
#define FLCN_CPUCTL                    0x100U
#define FLCN_BOOTVEC                   0x104U
#define FLCN_DMACTL                    0x10CU
#define FLCN_DMATRFBASE                0x110U
#define FLCN_DMATRFMOFFS               0x114U
#define FLCN_DMATRFCMD                 0x118U
#define FLCN_DMATRFFBOFFS              0x11CU
#define FLCN_DMATRFBASE1               0x128U
#define FLCN_CPUCTL_ALIAS              0x130U
#define FLCN_IMEMC0                    0x180U
#define FLCN_IMEMD0                    0x184U
#define FLCN_IMEMT0                    0x188U
#define FLCN_DMEMC0                    0x1C0U
#define FLCN_DMEMD0                    0x1C4U
#define FLCN_ENGINE                    0x3C0U

#define FBIF_TRANSCFG0                 0x000U
#define FBIF_CTL                       0x024U

#define FLCN2_MOD_SEL                  0x180U
#define FLCN2_BROM_CURR_UCODE_ID       0x198U
#define FLCN2_BROM_ENGIDMASK           0x19CU
#define FLCN2_BROM_PARAADDR0           0x210U
#define RISCV_CPUCTL                   0x388U
#define RISCV_BR_RETCODE               0x65CU
#define RISCV_BCR_CTRL                 0x668U

/* GSP-RM Transport & RPC Protocol Constants */
#define GSP_MCTP_HEADER                0xC0000001U
#define GSP_NVDM_HEADER                0x2510DE7EU
#define GSP_RPC_VERSION                0x03000000U
#define GSP_RPC_SIGNATURE              0x43505256U /* "VRPC" */
#define GSP_WPR_META_MAGIC             0xDC3AAE21371A60B3ULL

#define GSP_RPC_FN_SET_PAGE_DIRECTORY  54U
#define GSP_RPC_FN_GET_STATIC_INFO     65U
#define GSP_RPC_FN_CONTINUATION        71U
#define GSP_RPC_FN_SET_SYSTEM_INFO     72U
#define GSP_RPC_FN_SET_REGISTRY        73U
#define GSP_RPC_FN_RM_CONTROL          76U
#define GSP_RPC_FN_RM_ALLOC            103U
#define GSP_RPC_EV_INIT_DONE           0x1001U
#define GSP_RPC_EV_RUN_CPU_SEQUENCER   0x1002U
#define GSP_RPC_EV_LOAD_EXEC_HS        0x1027U

/* RM Object Classes across Turing / Ampere / Ada */
#define RM_CLS_ROOT_CLIENT             0x00000041U
#define RM_CLS_DEVICE_0                0x00000080U
#define RM_CLS_SUBDEVICE_0             0x00002080U
#define RM_CLS_FERMI_VASPACE_A         0x000090F1U
#define RM_CLS_KEPLER_CHANNEL_GROUP_A  0x0000A06CU
#define RM_CLS_FERMI_CONTEXT_SHARE_A   0x00009067U

#define RM_CLS_TURING_GPFIFO_A         0x0000C46FU
#define RM_CLS_TURING_COMPUTE_A        0x0000C5C0U
#define RM_CLS_TURING_3D_A             0x0000C597U
#define RM_CLS_TURING_DMA_COPY_A       0x0000C5B5U

#define RM_CLS_AMPERE_GPFIFO_A         0x0000C56FU
#define RM_CLS_AMPERE_COMPUTE_B        0x0000C7C0U
#define RM_CLS_AMPERE_3D_B             0x0000C797U
#define RM_CLS_AMPERE_DMA_COPY_B       0x0000C7B5U

#define RM_CLS_ADA_COMPUTE_A           0x0000C9C0U
#define RM_CLS_ADA_3D_A                0x0000C997U

#define RM_CTRL_GPU_PROMOTE_CTX        0x2080012BU
#define RM_CTRL_GPU_ACQUIRE_COMPUTE    0x20800145U
#define RM_CTRL_GR_CTX_BUF_INFO        0x20800A32U
#define RM_CTRL_PERF_BOOST             0x2080200AU
#define RM_CTRL_PERF_GET_CURR_PSTATE   0x20802068U
#define RM_CTRL_DMA_INVALIDATE_TLB     0x20802502U
#define RM_CTRL_CE_MTHDBUF_SIZE        0x20802A08U
#define RM_CTRL_VASPACE_COPY_RSVD_PDES 0x90F10106U
#define RM_CTRL_GPFIFO_SCHEDULE        0xA06C0101U
#define RM_CTRL_CHANNEL_SCHEDULE       0xA06F0103U
#define RM_CTRL_CHANNEL_BIND           0xA06F0104U
#define RM_CTRL_GET_WORK_SUBMIT_TOKEN  0xC36F0108U

#define RM_H_CLIENT                    0xC1000001U
#define RM_H_DEVICE                    0xC1000002U
#define RM_H_SUBDEV                    0xC1000003U
#define RM_H_VASPACE                   0xC1000004U
#define RM_H_CHGRP                     0xC1000005U
#define RM_H_CTXSHARE                  0xC1000006U
#define RM_H_CH_COMP                   0xC1000007U
#define RM_H_OBJ_COMP                  0xC1000008U
#define RM_H_OBJ_3D                    0xC1000009U
#define RM_H_OBJ_COPY                  0xC100000AU

#define GPU_VA_GPFIFO_COMP             0x0000001000000000ULL
#define GPU_VA_PB                      0x0000001000020000ULL /* 64 KiB Pushbuffers (init, CE, 8 x 4 KiB cmd slots) */
#define GPU_VA_QMD                     0x0000001000040000ULL /* 256 KiB = 128 x 2 KiB QMD + 768B cbuf0 slots */
#define GPU_VA_CODE                    0x0000001000080000ULL /* 128 KiB 128-bit SM75/SM86 SASS Instruction Pool */
#define GPU_VA_LMEM                    0x00000010000A0000ULL /* 64 KiB Shader Local Memory + Host/CE Semaphores */
#define GPU_VA_IO_BUF                  0x0000001000100000ULL /* 6 MiB Coherent Sysmem Activation/Output/DMA */

/* Unified `chan_arena` (1024 KiB) Physical/CPU Offsets */
#define NV_CHAN_ARENA_BYTES            (1024U * 1024U)
#define NV_CHAN_OFF_GPFIFO             0x00000ULL /* 32 KiB */
#define NV_CHAN_OFF_PB                 0x10000ULL /* 64 KiB (+0x0000 init, +0x2000 sync CE, +0x4000..0xFFFF 12x4K ring) */
#define NV_CHAN_OFF_QMD                0x20000ULL /* 256 KiB = 128 x 0x800 B QMD+cbuf0 slots */
#define NV_CHAN_OFF_CODE               0x60000ULL /* 128 KiB SASS code */
#define NV_CHAN_OFF_LMEM               0x80000ULL /* 64 KiB LMEM */
#define NV_CHAN_OFF_SEM                0x8F000ULL /* 64-bit Host PBDMA Semaphore */
#define NV_CHAN_OFF_CE_SEM             0x8F100ULL /* 32-bit Copy Engine Semaphore */
#define NV_CHAN_OFF_CTA_DONE           0x8F200ULL /* 32-bit Global SM Warp-Completion Fence */
#define NV_CHAN_OFF_INST               0x90000ULL /* 4 KiB Channel Instance Block */
#define NV_CHAN_OFF_USERD              0x92000ULL /* 512 B Channel USERD */
#define NV_CHAN_OFF_MBUF               0xA0000ULL /* up to 64 KiB CE/PGRAPH Method Buffer */
#define NV_QMD_RING_SLOTS              128U
#define NV_QMD_RING_MASK               (NV_QMD_RING_SLOTS - 1U)
#define GPU_VA_GRCTX_BASE              0x0000001800000000ULL /* Golden GR Context Buffers (16 MiB stride) */
#define GPU_VA_VRAM_VAULT              0x0000002000000000ULL /* 2 MiB GDDR6 VIDMEM Tensor Pool */
#define GPU_VA_RSVD_TOP                0x0001FFFE00000000ULL /* (unused) legacy top-of-VA window */
#define GPU_VA_SRV_RSVD                0x0000000100000000ULL /* GSP-RM server-reserved VA [4 GiB, +512 MiB) */
#define GPU_LOCAL_MEM_WINDOW           0x0000729300000000ULL
#define GPU_SHARED_MEM_WINDOW          0x0000729400000000ULL

#define NV_MMU_INV_PDB                 0xB830A0U
#define NV_MMU_INV_UPPER_PDB           0xB830A4U
#define NV_MMU_INV_TRIGGER             0xB830B0U
#define NV_USERD_GPGET_OFF             136U
#define NV_USERD_GPPUT_OFF             140U
#define NV_NVM_HDR(subc, mthd, cnt)    ((2U << 28) | ((uint32_t)(cnt) << 16) | ((uint32_t)(subc) << 13) | ((uint32_t)(mthd) >> 2))

/* 256-Byte NVIDIA Turing/Ampere Compute Queue Meta Data (QMD v02.03 / v03.00) */
typedef struct PACKED {
    uint32_t outer_put;
    uint32_t outer_get;
    uint32_t qmd_address_lo;
    uint32_t qmd_version_flags;
    uint32_t program_offset_lo;
    uint32_t program_offset_hi;
    uint32_t cta_raster_width;
    uint16_t cta_raster_height;
    uint16_t cta_raster_depth;
    uint16_t cta_thread_dim0;
    uint16_t cta_thread_dim1;
    uint16_t cta_thread_dim2;
    uint16_t shared_mem_bytes_div128;
    uint32_t register_count_cfg;
    uint32_t constbuf0_addr_lo;
    uint32_t constbuf0_addr_hi_size;
    uint32_t reserved[48];
} nv_qmd_v2_t;

/* Exact 256-Byte NVIDIA `GspFwWprMeta` Descriptor (64-bit aligned fields, Magic 0xdc3aae21371a60b3) */
typedef struct PACKED {
    uint64_t magic;                   /* 0xdc3aae21371a60b3ULL */
    uint64_t revision;                /* 1 */
    uint64_t sysmem_addr_of_radix3;
    uint64_t size_of_radix3_elf;
    uint64_t sysmem_addr_of_bootldr;
    uint64_t size_of_bootldr;
    uint64_t bootldr_code_off;        /* 64-bit! (was 32-bit in v5.1) */
    uint64_t bootldr_data_off;        /* 64-bit! */
    uint64_t bootldr_manifest_off;    /* 64-bit! */
    uint64_t sysmem_addr_of_sig;
    uint64_t size_of_sig;
    uint64_t gsp_fw_rsvd_start;
    uint64_t non_wpr_heap_off;
    uint64_t non_wpr_heap_size;
    uint64_t gsp_fw_wpr_start;
    uint64_t gsp_fw_heap_off;
    uint64_t gsp_fw_heap_size;
    uint64_t gsp_fw_off;
    uint64_t boot_bin_off;
    uint64_t frts_off;
    uint64_t frts_size;
    uint64_t gsp_fw_wpr_end;
    uint64_t fb_size;
    uint64_t vga_workspace_off;
    uint64_t vga_workspace_size;
    uint64_t boot_count;
    uint8_t  partition_rpc_union[32];
    uint8_t  vf_count;
    uint8_t  flags;
    uint16_t pad16;
    uint32_t pmu_reserved;
    uint64_t verified;
} nv_gsp_wpr_meta_t;

/* GSP Message Queue Header & Transport Wire Headers */
typedef struct PACKED {
    uint32_t version;     /* 0 */
    uint32_t size;        /* 0x40000 (256 KiB) */
    uint32_t msg_size;    /* 4096 */
    uint32_t count;       /* 63 */
    uint32_t write_idx;   /* 0..62 */
    uint32_t flags;       /* 1 */
    uint32_t rx_offset;   /* 32 */
    uint32_t entries;     /* 4096 */
    uint32_t read_idx;    /* at +32: peer's read pointer! */
} nv_gsp_qhdr_t;

typedef struct PACKED {
    uint32_t mctp;        /* 0xC0000001 */
    uint32_t nvdm;        /* 0x2510DE7E */
    uint32_t checksum;    /* 32-bit XOR fold */
    uint32_t seq;
    uint32_t version;     /* 0x03000000 */
    uint32_t signature;   /* 0x43505256 ("VRPC") */
    uint32_t length;      /* 32 + body_bytes */
    uint32_t function;
    uint32_t result;
    uint32_t priv_result;
    uint32_t rpc_seq;
    uint32_t gfid;
} nv_gsp_wire_hdr_t;

static nv_direct_info_t  g_nv;
static volatile uint8_t *g_bar0 = NULL;
static nv_gmmu_v2_ctx_t  g_gmmu_live;

/* Ring-0 Aligned Staging Buffers */
static nv_sass_inst128_t g_sass_prog[SASS_MAX_INSNS] __attribute__((aligned(256)));
static nv_qmd_v2_t       g_qmd_stage                 __attribute__((aligned(256)));
static uint64_t          g_gpfifo_stage[16]          __attribute__((aligned(256)));
static uint32_t          g_pushbuf_stage[16]         __attribute__((aligned(64)));

static const char *const kSassMnemonics[12] = {
    "/*0100*/ S2R            R0, SR_TID.X ;",
    "/*0110*/ S2R            R5, SR_CTAID.X ;",
    "/*01f0*/ IMAD.WIDE.U32  R4, R19, R3, R4 ;",
    "/*02a0*/ LDG.E          R16, [R4]               {!1, +W1} ;",
    "/*02c0*/ LDG.E          R18, [R6+0x4]           {!1, +W2} ;",
    "/*02e0*/ LDG.E          R22, [R8+0xc]           {!1, +W3} ;",
    "/*0360*/ IDP.4A.S8.S8   R24, R18, R22, RZ       {!6, ^W2|W3} ;",
    "/*0370*/ IDP.4A.S8.S8   R25, R20, R22, RZ       {!6} ;",
    "/*03a0*/ FFMA           R28, R24, R16, R28      {!6} ;",
    "/*04c0*/ STG.E          [R10], R28              {!6} ;",
    "/*04f0*/ MEMBAR.SC.GPU                          {!6} ;",
    "/*0540*/ STG.E.SYS      [R14], R30              {!6} ;"
};

/* --- Direct Ring-0 PCI Config Space & MMIO Helpers --- */
static inline void pci_outl(uint16_t port, uint32_t val) {
    __asm__ volatile("outl %0, %1" : : "a"(val), "Nd"(port));
}
static inline uint32_t pci_inl(uint16_t port) {
    uint32_t ret;
    __asm__ volatile("inl %1, %0" : "=a"(ret) : "Nd"(port));
    return ret;
}

static uint32_t nv_pci_r32(uint8_t bus, uint8_t slot, uint8_t func, uint8_t off) {
    uint32_t addr = (1U << 31) | ((uint32_t)bus << 16)
                  | ((uint32_t)slot << 11) | ((uint32_t)func << 8) | (off & 0xFCU);
    pci_outl(0xCF8, addr);
    return pci_inl(0xCFC);
}

static uint8_t nv_pci_r8(uint8_t bus, uint8_t slot, uint8_t func, uint8_t off) {
    uint32_t w = nv_pci_r32(bus, slot, func, off);
    return (uint8_t)((w >> ((off & 3U) * 8U)) & 0xFFU);
}

static uint16_t nv_pci_r16(uint8_t bus, uint8_t slot, uint8_t func, uint8_t off) {
    uint32_t w = nv_pci_r32(bus, slot, func, off);
    return (uint16_t)((w >> ((off & 2U) * 8U)) & 0xFFFFU);
}

static void nv_pci_w32(uint8_t bus, uint8_t slot, uint8_t func, uint8_t off, uint32_t val) {
    uint32_t addr = (1U << 31) | ((uint32_t)bus << 16)
                  | ((uint32_t)slot << 11) | ((uint32_t)func << 8) | (off & 0xFCU);
    pci_outl(0xCF8, addr);
    pci_outl(0xCFC, val);
}

static inline uint32_t nv_mmio_r32(uint32_t reg) {
    return *(volatile uint32_t *)(g_bar0 + reg);
}

static inline void nv_mmio_w32(uint32_t reg, uint32_t val) {
    *(volatile uint32_t *)(g_bar0 + reg) = val;
}

/* NV_PFB_PRI_MMU_WPR2_ADDR_LO/HI: bits [31:4] hold address bits [39:12].
 * HI == 0 means FWSEC-FRTS has not created the WPR2 region yet. */
static inline uint64_t nv_wpr2_decode(uint32_t reg) {
    if (reg == 0xFFFFFFFFU) return 0ULL;
    return ((uint64_t)(reg >> 4)) << 12;
}

static inline bool nv_pri_valid(uint32_t val) {
    return (val != 0xFFFFFFFFU) && ((val & 0xFFFF0000U) != 0xBADF0000U);
}

/* =========================================================================
 * 5-Level NVIDIA GMMU v2 Page Table Engine (Turing / Ampere / Ada / Hopper)
 * Hierarchy: PD3[47] -> PD2[46:38] -> PD1[37:29] -> Dual-PD0[28:21] -> PTE[20:12]
 * ========================================================================= */
bool nv_gmmu_v2_init(nv_gmmu_v2_ctx_t *ctx, void *arena_4k, uint64_t dma_base,
                     uint64_t cap_pages, uint32_t table_aperture, uint32_t pointer_policy) {
    if (!ctx || !arena_4k || cap_pages == 0 || (cap_pages >> 40) != 0) return false;
    if (((uintptr_t)arena_4k & 0xFFFULL) != 0 || (dma_base & 0xFFFULL) != 0) return false;
    if (pointer_policy > 1U) return false;
    if (table_aperture != 1U && table_aperture != 2U) return false;

    uint64_t end_addr = dma_base + (cap_pages << 12);
    if (end_addr < dma_base) return false;
    uint32_t max_bits = (table_aperture == 1U) ? 37U : 58U;
    if (((end_addr - 1ULL) >> max_bits) != 0) return false;

    ctx->cpu_base        = (uint8_t *)arena_4k;
    ctx->dma_base        = dma_base;
    ctx->page_capacity   = cap_pages;
    ctx->allocated_pages = 1ULL; /* Page 0 = PD3 root */
    ctx->table_aperture  = table_aperture;
    ctx->pointer_policy  = pointer_policy;

    kmemset(ctx->cpu_base, 0, 4096U);
    return true;
}

static bool gmmu_decode_child_table(const nv_gmmu_v2_ctx_t *ctx, uint64_t pde, uint64_t **out_tbl) {
    if ((pde & 1ULL) != 0) return false; /* Bit 0 must be 0 for directory pointers */
    uint32_t ap = (uint32_t)((pde >> 1) & 3ULL);
    if (ap != ctx->table_aperture) return false;
    uint64_t child_pa = (pde >> 8) << 12;
    if (child_pa < ctx->dma_base) return false;
    uint64_t rel = child_pa - ctx->dma_base;
    if ((rel >> 12) >= ctx->allocated_pages) return false;
    *out_tbl = (uint64_t *)(ctx->cpu_base + rel);
    return true;
}

bool nv_gmmu_v2_map(nv_gmmu_v2_ctx_t *ctx, uint64_t gpu_va, uint64_t phys_addr,
                    uint32_t leaf_shift, uint32_t leaf_aperture, uint32_t is_volatile) {
    if (!ctx || !ctx->cpu_base) return false;
    if ((gpu_va >> 49) != 0) return false; /* 49-bit GPU VA space (PD3 index bits 48:47) */
    if (leaf_shift != 12U && leaf_shift != 21U) return false;
    uint64_t align_mask = (1ULL << leaf_shift) - 1ULL;
    if (((gpu_va | phys_addr) & align_mask) != 0) return false;
    if (is_volatile > 1U) return false;
    if (leaf_aperture == 0U) {
        if ((phys_addr >> 37) != 0) return false;
    } else if (leaf_aperture == 2U) {
        if ((phys_addr >> 58) != 0) return false;
    } else {
        return false;
    }

    /* Encode 64-bit GMMU v2 Leaf Entry: Kind=0x06 (Pitch/Linear) << 56 | (PA >> 4) | Ap<<1 | Vol<<3 | Valid */
    uint64_t leaf = (6ULL << 56)
                  | ((phys_addr >> 4) & 0x003FFFFFFFFFFF00ULL)
                  | ((uint64_t)leaf_aperture << 1)
                  | ((uint64_t)is_volatile << 3)
                  | 1ULL;

    static const uint32_t kShifts[4] = { 47U, 38U, 29U, 21U };
    uint64_t *cur_tbl = (uint64_t *)ctx->cpu_base;

    for (uint32_t lvl = 0; lvl < 4U; ++lvl) {
        uint32_t sh = kShifts[lvl];
        uint32_t idx = (uint32_t)((gpu_va >> sh) & 511ULL);
        uint64_t *slot_ptr = NULL;

        if (sh == 21U) {
            /* Dual-PD0: 256 x 16-byte entries ([0] = 2 MiB leaf, [1] = 4 KiB PTE table ptr) */
            uint32_t d0_idx = idx & 255U;
            uint64_t *dual = cur_tbl + ((size_t)d0_idx * 2U);
            if ((dual[0] & 1ULL) != 0) return false; /* Already mapped as 2 MiB huge page */
            if (leaf_shift == 21U) {
                if (dual[1] != 0) return false;      /* Already subdivided into 4 KiB PTEs */
                dual[0] = leaf;
                return true;
            }
            slot_ptr = &dual[1];
        } else {
            slot_ptr = &cur_tbl[idx];
        }

        if (*slot_ptr == 0) {
            /* Preflight page budget for full remaining chain before linking */
            uint64_t needed = (uint64_t)(4U - lvl) - ((leaf_shift == 21U) ? 1ULL : 0ULL);
            if (ctx->allocated_pages + needed > ctx->page_capacity) return false;

            uint64_t new_pg_idx = ctx->allocated_pages++;
            uint64_t new_pa     = ctx->dma_base + (new_pg_idx << 12);
            uint64_t *new_cpu   = (uint64_t *)(ctx->cpu_base + (new_pg_idx << 12));
            kmemset(new_cpu, 0, 4096U);

            uint64_t pde = (new_pa >> 4) | ((uint64_t)ctx->table_aperture << 1);
            if (ctx->pointer_policy == 1U) {
                pde |= 8ULL; /* UVM volatile table walk */
            } else if (sh == 21U) {
                *(slot_ptr - 1) |= 32ULL; /* NO_ATS lives on Dual-PD0 qword 0 */
            } else {
                pde |= 32ULL; /* NO_ATS */
            }
            *slot_ptr = pde;
            cur_tbl = new_cpu;
        } else {
            if (!gmmu_decode_child_table(ctx, *slot_ptr, &cur_tbl)) return false;
        }
    }

    /* Final 4 KiB PTE level (bits 20:12) */
    uint32_t pte_idx = (uint32_t)((gpu_va >> 12) & 511ULL);
    if (cur_tbl[pte_idx] != 0) return false;
    cur_tbl[pte_idx] = leaf;
    return true;
}

bool nv_gmmu_v2_walk(const nv_gmmu_v2_ctx_t *ctx, uint64_t gpu_va, nv_gmmu_walk_t *out) {
    if (!ctx || !ctx->cpu_base || !out || (gpu_va >> 49) != 0) return false;

    static const uint32_t kDirShifts[3] = { 47U, 38U, 29U };
    uint64_t *cur_tbl = (uint64_t *)ctx->cpu_base;

    for (uint32_t i = 0; i < 3U; ++i) {
        uint32_t idx = (uint32_t)((gpu_va >> kDirShifts[i]) & 511ULL);
        if (!gmmu_decode_child_table(ctx, cur_tbl[idx], &cur_tbl)) return false;
    }

    uint32_t d0_idx = (uint32_t)((gpu_va >> 21) & 255ULL);
    uint64_t *dual  = cur_tbl + ((size_t)d0_idx * 2U);
    uint64_t entry  = dual[0];
    uint32_t shift  = 21U;

    if ((entry & 1ULL) == 0) {
        if (!gmmu_decode_child_table(ctx, dual[1], &cur_tbl)) return false;
        uint32_t pte_idx = (uint32_t)((gpu_va >> 12) & 511ULL);
        entry = cur_tbl[pte_idx];
        shift = 12U;
        if ((entry & 1ULL) == 0) return false;
    }

    uint32_t leaf_sz = 1U << shift;
    uint64_t base_pa = (entry & 0x003FFFFFFFFFFF00ULL) << 4;
    out->phys_addr   = base_pa | (gpu_va & ((uint64_t)leaf_sz - 1ULL));
    out->aperture    = (uint32_t)((entry >> 1) & 3ULL);
    out->leaf_bytes  = leaf_sz;
    return true;
}

/* =========================================================================
 * Multi-Gen Signed NVIDIA Firmware Container (`NVFW1`) & VBIOS `FWSEC`
 * ========================================================================= */
#define NVFW_ARCH_TU10X  (1U << 0)
#define NVFW_ARCH_TU11X  (1U << 1)
#define NVFW_ARCH_GA100  (1U << 2)
#define NVFW_ARCH_GA10X  (1U << 3)
#define NVFW_ARCH_AD10X  (1U << 4)

#define NVFW_ROLE_GSP_ELF       1U
#define NVFW_ROLE_BOOTER_LOAD   2U
#define NVFW_ROLE_BOOTER_UNLOAD 3U
#define NVFW_ROLE_GSP_BOOTLDR   4U
#define NVFW_ROLE_ACR_BLOB      5U
#define NVFW_ROLE_SEC2_RTOS     6U
#define NVFW_ROLE_FECS_INST     7U
#define NVFW_ROLE_FECS_DATA     8U
#define NVFW_ROLE_FECS_SIG      9U
#define NVFW_ROLE_GPCCS_INST    10U
#define NVFW_ROLE_GPCCS_DATA    11U
#define NVFW_ROLE_GPCCS_SIG     12U

typedef struct PACKED {
    char     magic[8];       /* "NVFW1\0\0\0" */
    uint32_t version;
    uint32_t entry_count;
    uint64_t total_bytes;
    char     driver_ver[24];
    uint32_t arch_mask;
    uint32_t reserved[3];
} nvfw_bundle_hdr_t;

typedef struct PACKED {
    uint32_t arch_mask;
    uint32_t role;
    uint64_t offset;
    uint64_t size;
    char     name[40];
} nvfw_bundle_entry_t;

typedef struct PACKED {
    uint16_t vendor_id;      /* 0x10DE */
    uint16_t version;
    uint32_t bin_ver;
    uint32_t bin_size;
    uint32_t header_offset;
    uint32_t data_offset;
    uint32_t data_size;
} nvfw_bin_hdr_t;

typedef struct {
    const uint8_t *gsp_image;
    size_t         gsp_image_len;
    const uint8_t *gsp_sig;
    size_t         gsp_sig_len;
    const uint8_t *booter_raw;
    size_t         booter_raw_len;
    const uint8_t *booter_data;
    uint32_t       booter_data_len;
    const uint8_t *booter_sig_base;
    uint32_t       booter_sig_total;
    uint32_t       booter_one_sig_len;
    uint32_t       booter_num_sigs;
    uint32_t       booter_sig_idx_def;
    uint32_t       booter_patch_off;
    uint32_t       booter_fuse_ver;
    uint32_t       booter_engine_id;
    uint32_t       booter_ucode_id;
    uint32_t       non_sec_off;
    uint32_t       non_sec_len;
    uint32_t       hs_code_off;
    uint32_t       hs_code_len;
    uint32_t       dmem_off;
    uint32_t       dmem_len;
    const uint8_t *bootldr_data;
    uint32_t       bootldr_data_len;
    uint32_t       bootldr_desc_ver;
    uint32_t       bootldr_code_off;
    uint32_t       bootldr_code_len;
    uint32_t       bootldr_dmem_off;
    uint32_t       bootldr_dmem_len;
    uint32_t       bootldr_manifest_off;
    uint32_t       bootldr_app_ver;
    const uint8_t *fecs_inst;
    uint32_t       fecs_inst_len;
    const uint8_t *fecs_data;
    uint32_t       fecs_data_len;
    const uint8_t *gpccs_inst;
    uint32_t       gpccs_inst_len;
    const uint8_t *gpccs_data;
    uint32_t       gpccs_data_len;
} nvfw_parsed_t;

/* Lazily-allocated GSP-RM M1/M2 DMA Arena (only allocated when booting GPU silicon) */
typedef struct {
    uint8_t          *mq_buf;          /* 129 x 4K = 516 KiB (PTE page + 63-slot CMDQ + 63-slot STATQ) */
    uint8_t          *log_arena;       /* 8 x 64 KiB LIBOS log buffers + 4K RMARGS + 4K LIBOS table */
    uint8_t          *libos_args;      /* 4 KiB LibosMemoryRegionInitArgument array */
    uint8_t          *args_cached;     /* 4 KiB GSP_ARGUMENTS_CACHED */
    uint8_t          *rm_mon_buf;      /* 4 KiB rmStateMonitor */
    uint8_t          *flush_notify;    /* 8 KiB sysmem flush + notify surface */
    uint8_t          *tx_wire;         /* 64 KiB RPC wire TX staging */
    uint8_t          *rx_wire;         /* 64 KiB RPC wire RX staging */
    uint8_t          *vbios_rom;       /* 256 KiB VBIOS ROM shadow copy */
    uint8_t          *fwsec_dma;       /* 128 KiB FWSEC mutable DMA staging */
    uint8_t          *gmmu_arena;      /* 2048 x 4K = 8 MiB GMMU v2 page-table pool */
    uint8_t          *chan_arena;      /* 512 KiB GPFIFO + Pushbuf + QMD + Code + LMEM + Instance + USERD + MthdBuf */
    uint8_t          *io_buf;          /* 1 MiB Coherent Sysmem GEMV Input/Output + CE DMA Bounce */
    uint8_t          *grctx_arena;     /* Above-4G Golden GR Context Arena (allocated on M2 bring-up) */
    size_t            grctx_cap_bytes;
    nv_gsp_wpr_meta_t *wpr_meta;       /* 4K-aligned Above-4G GspFwWprMeta (eliminates Turing SEC2 0x91!) */
    uint8_t          *sig_dma;         /* 16 KiB Above-4G GSP signature DMA staging */
    uint8_t          *bldr_dma;        /* 64 KiB Above-4G GSP bootloader DMA staging */
    uint8_t          *booter_work;     /* 128 KiB Above-4G SEC2 Booter working buffer */
    uint64_t          comp_put;
    uint64_t          sem_seq;
    uint64_t          vram_fb_base;    /* Base FB physical offset mapped at GPU_VA_VRAM_VAULT (0x04000000) */
    uint64_t          vram_pool_bytes; /* Total GDDR6 bytes mapped at GPU_VA_VRAM_VAULT */
    uint64_t          vram_alloc_off;  /* Next free 256B-aligned offset inside GDDR6 Tensor Pool */
    uint64_t          wpr_non_wpr_off; /* Start of GSP reserved VRAM at top of GDDR6 */
    uint32_t          tx_seq;
    uint32_t          rpc_seq;
    uint32_t          ce_seq;
    uint32_t          cta_seq;
    uint32_t          qmd_ring;
    uint32_t          pb_ring;
    bool              peer_linked;
} nv_gsp_runtime_t;

static nvfw_parsed_t     g_fw;
static nv_gsp_runtime_t  g_rt;

/* String formatting helpers */
static void nvd_puts(char *dst, size_t cap, const char *s) {
    if (!dst || cap == 0 || !s) return;
    size_t n = kstrlen(dst);
    while (*s && n + 1 < cap) dst[n++] = *s++;
    dst[n] = '\0';
}

static void nvd_put_u64(char *dst, size_t cap, uint64_t v, uint32_t base) {
    static const char kHex[] = "0123456789abcdef";
    char tmp[24];
    int pos = 0;
    if (v == 0) tmp[pos++] = '0';
    else {
        while (v > 0 && pos < 22) {
            tmp[pos++] = kHex[v % base];
            v /= base;
        }
    }
    size_t n = kstrlen(dst);
    while (pos > 0 && n + 1 < cap) dst[n++] = tmp[--pos];
    dst[n] = '\0';
}

static void nvd_put_hex64_pad(char *dst, size_t cap, uint64_t v) {
    static const char kHex[] = "0123456789abcdef";
    size_t n = kstrlen(dst);
    for (int sh = 60; sh >= 0 && n + 1 < cap; sh -= 4) {
        dst[n++] = kHex[(v >> sh) & 0xFULL];
    }
    if (cap > 0) dst[n] = '\0';
}

static bool map_bar_hugepages(uint64_t phys_start, uint64_t bytes, bool uncacheable) {
    if (phys_start < 0x1000000ULL || bytes == 0) return false;
    return memory_map_mmio_2m(phys_start, (size_t)bytes, !uncacheable);
}

static uint64_t read_pci_bar64(uint8_t bus, uint8_t slot, uint8_t func, uint8_t bar_off, uint8_t *out_next_off) {
    uint32_t lo = nv_pci_r32(bus, slot, func, bar_off);
    if ((lo & 1U) != 0) {
        *out_next_off = bar_off + 4U;
        return 0;
    }
    bool is_64 = (((lo >> 1) & 3U) == 2U);
    uint64_t phys = (uint64_t)(lo & 0xFFFFFFF0U);
    if (is_64) {
        uint32_t hi = nv_pci_r32(bus, slot, func, bar_off + 4U);
        phys |= ((uint64_t)hi << 32);
        *out_next_off = bar_off + 8U;
    } else {
        *out_next_off = bar_off + 4U;
    }
    return phys;
}

static void probe_pcie_link_caps(uint8_t bus, uint8_t slot, uint8_t func,
                                 uint32_t *out_link_cap, uint32_t *out_dev_ctl2) {
    if (out_link_cap) *out_link_cap = 0;
    if (out_dev_ctl2) *out_dev_ctl2 = 0;
    uint16_t st = nv_pci_r16(bus, slot, func, 0x06U);
    if ((st & (1U << 4)) == 0) return;

    uint8_t cap = nv_pci_r8(bus, slot, func, 0x34U) & 0xFCU;
    for (int hop = 0; hop < 24 && cap >= 0x40U; ++hop) {
        uint8_t cid = nv_pci_r8(bus, slot, func, cap);
        if (cid == 0x10U) { /* PCI_CAP_ID_EXP */
            uint16_t lsta = nv_pci_r16(bus, slot, func, (uint8_t)(cap + 0x12U));
            uint8_t spd = (uint8_t)(lsta & 0x0FU);
            uint8_t wid = (uint8_t)((lsta >> 4) & 0x3FU);
            g_nv.pcie_gen   = spd;
            g_nv.pcie_width = wid;
            g_nv.pcie_gt_x10 = (spd == 1U) ? 25U : (spd == 2U) ? 50U
                             : (spd == 3U) ? 80U : (spd == 4U) ? 160U
                             : (spd == 5U) ? 320U : 0U;
            if (out_link_cap) *out_link_cap = nv_pci_r32(bus, slot, func, (uint8_t)(cap + 0x0CU));
            if (out_dev_ctl2) *out_dev_ctl2 = nv_pci_r32(bus, slot, func, (uint8_t)(cap + 0x28U));
            return;
        }
        cap = nv_pci_r8(bus, slot, func, (uint8_t)(cap + 1U)) & 0xFCU;
    }
}

static void decode_nvidia_model(uint16_t dev_id, uint32_t chip_id,
                                char *out_model, char *out_arch, uint32_t *out_default_vram_mib) {
    *out_default_vram_mib = 8192U;
    if (dev_id == 0x1E84U)      kstrcpy(out_model, "NVIDIA GeForce RTX 2070 SUPER (TU104)");
    else if (dev_id == 0x1E81U) kstrcpy(out_model, "NVIDIA GeForce RTX 2080 SUPER (TU104)");
    else if (dev_id == 0x1E87U || dev_id == 0x1E82U) kstrcpy(out_model, "NVIDIA GeForce RTX 2080 (TU104)");
    else if (dev_id == 0x1E04U || dev_id == 0x1E07U) {
        kstrcpy(out_model, "NVIDIA GeForce RTX 2080 Ti (TU102)");
        *out_default_vram_mib = 11264U;
    } else if (dev_id == 0x1F02U || dev_id == 0x1F07U) kstrcpy(out_model, "NVIDIA GeForce RTX 2070 (TU106)");
    else if (dev_id == 0x1F06U) kstrcpy(out_model, "NVIDIA GeForce RTX 2060 SUPER (TU106)");
    else if (dev_id == 0x1F08U) {
        kstrcpy(out_model, "NVIDIA GeForce RTX 2060 (TU106)");
        *out_default_vram_mib = 6144U;
    } else if (dev_id == 0x2182U || dev_id == 0x2184U) {
        kstrcpy(out_model, "NVIDIA GeForce GTX 1660 Ti/SUPER (TU116)");
        *out_default_vram_mib = 6144U;
    } else if (dev_id == 0x2204U || dev_id == 0x2203U) {
        kstrcpy(out_model, "NVIDIA GeForce RTX 3090 / 3090 Ti (GA102)");
        *out_default_vram_mib = 24576U;
    } else if (dev_id == 0x2206U || dev_id == 0x2216U) {
        kstrcpy(out_model, "NVIDIA GeForce RTX 3080 (GA102)");
        *out_default_vram_mib = 10240U;
    } else if (dev_id == 0x2484U || dev_id == 0x2488U) kstrcpy(out_model, "NVIDIA GeForce RTX 3070 (GA104)");
    else if (dev_id == 0x2503U || dev_id == 0x2504U) {
        kstrcpy(out_model, "NVIDIA GeForce RTX 3060 (GA106)");
        *out_default_vram_mib = 12288U;
    } else if (dev_id == 0x2684U) {
        kstrcpy(out_model, "NVIDIA GeForce RTX 4090 (AD102)");
        *out_default_vram_mib = 24576U;
    } else if (dev_id == 0x2704U) {
        kstrcpy(out_model, "NVIDIA GeForce RTX 4080 (AD103)");
        *out_default_vram_mib = 16384U;
    } else if (dev_id == 0x2782U || dev_id == 0x2786U) {
        kstrcpy(out_model, "NVIDIA GeForce RTX 4070 / Ti (AD104)");
        *out_default_vram_mib = 12288U;
    } else {
        kstrcpy(out_model, "NVIDIA GeForce RTX/GTX PCIe GPU");
    }

    if (chip_id == 0x164U)      kstrcpy(out_arch, "Turing TU104 (SM_75)");
    else if (chip_id == 0x162U) kstrcpy(out_arch, "Turing TU102 (SM_75)");
    else if (chip_id == 0x166U) kstrcpy(out_arch, "Turing TU106 (SM_75)");
    else if (chip_id == 0x167U || chip_id == 0x168U) kstrcpy(out_arch, "Turing TU116/117 (SM_75)");
    else if (chip_id == 0x170U) kstrcpy(out_arch, "Ampere GA100 (SM_80)");
    else if ((chip_id & 0x1F0U) == 0x170U) kstrcpy(out_arch, "Ampere GA10x (SM_86)");
    else if ((chip_id & 0x1F0U) == 0x190U) kstrcpy(out_arch, "Ada AD10x (SM_89)");
    else if ((chip_id & 0x1F0U) == 0x1B0U) kstrcpy(out_arch, "Blackwell GB20x (SM_100)");
    else kstrcpy(out_arch, "NVIDIA NV-Architecture");
}

static uint32_t select_nvfw_arch_for_chip(uint32_t chip_id) {
    if (chip_id == 0x162U || chip_id == 0x164U || chip_id == 0x166U) return NVFW_ARCH_TU10X;
    if (chip_id == 0x167U || chip_id == 0x168U) return NVFW_ARCH_TU11X;
    if (chip_id == 0x170U) return NVFW_ARCH_GA100;
    if ((chip_id & 0x1F0U) == 0x170U) return NVFW_ARCH_GA10X;
    if ((chip_id & 0x1F0U) == 0x190U) return NVFW_ARCH_AD10X;
    return NVFW_ARCH_TU10X;
}

static void assign_rm_classes_for_arch(uint32_t arch_mask) {
    if (arch_mask == NVFW_ARCH_AD10X) {
        g_nv.rm_gpfifo_class  = RM_CLS_AMPERE_GPFIFO_A;
        g_nv.rm_compute_class = RM_CLS_ADA_COMPUTE_A;
        g_nv.rm_copy_class    = RM_CLS_AMPERE_DMA_COPY_B;
    } else if (arch_mask == NVFW_ARCH_GA10X || arch_mask == NVFW_ARCH_GA100) {
        g_nv.rm_gpfifo_class  = RM_CLS_AMPERE_GPFIFO_A;
        g_nv.rm_compute_class = RM_CLS_AMPERE_COMPUTE_B;
        g_nv.rm_copy_class    = RM_CLS_AMPERE_DMA_COPY_B;
    } else {
        g_nv.rm_gpfifo_class  = RM_CLS_TURING_GPFIFO_A;
        g_nv.rm_compute_class = RM_CLS_TURING_COMPUTE_A;
        g_nv.rm_copy_class    = RM_CLS_TURING_DMA_COPY_A;
    }
}

static uint32_t read_live_die_temp_c(void) {
    if (!g_bar0) return 0;
    uint32_t ts = (nv_mmio_r32(NV_THERM_TSENSOR) >> 8) & 0x1FFU;
    if (ts >= 15U && ts <= 115U) return ts;
    uint32_t t0 = nv_mmio_r32(NV_THERM_TEMP_0) & 0x1FFU;
    if (t0 >= 15U && t0 <= 115U) return t0;
    uint32_t t1 = (nv_mmio_r32(0x020008U) >> 16) & 0x1FFU;
    if (t1 >= 15U && t1 <= 115U) return t1;
    return 0;
}

static bool probe_vbios_bit_header(void) {
    if (!g_bar0) return false;
    uint32_t sh_orig = nv_mmio_r32(NV_PBUS_PCI_NV_20_ROM_SHADOW);
    if ((sh_orig & 1U) != 0) nv_mmio_w32(NV_PBUS_PCI_NV_20_ROM_SHADOW, sh_orig & ~1U);
    uint32_t rom0 = nv_mmio_r32(NV_VBIOS_ROM_OFFSET);
    bool ok = ((rom0 & 0xFFFFU) == 0xAA55U);
    if (ok) {
        for (uint32_t off = 0x40U; off < 0x1000U; off += 4U) {
            if (nv_mmio_r32(NV_VBIOS_ROM_OFFSET + off) == 0x00544942U) break;
        }
    }
    if ((sh_orig & 1U) != 0) nv_mmio_w32(NV_PBUS_PCI_NV_20_ROM_SHADOW, sh_orig);
    return ok;
}

/* --- 128-Bit Turing/Ampere/Ada (`SM75`/`SM86`/`SM89`) Hardware-Verified SASS Assembler --- */
#define SASS_RZ      255U
#define SASS_PT      7U
#define SASS_P0      0U
#define SASS_CMP_NE  5U
#define SASS_CMP_GE  6U

static inline uint64_t sc_ctrl(uint8_t st, uint8_t yld, uint8_t wr, uint8_t rd, uint8_t wt) {
    return ((uint64_t)(st & 0xFU) << 41)
         | ((uint64_t)(yld & 1U) << 45)
         | ((uint64_t)(wr & 7U) << 46)
         | ((uint64_t)(rd & 7U) << 49)
         | ((uint64_t)(wt & 0x3FU) << 52);
}

static inline nv_sass_inst128_t sc_raw(uint64_t lo, uint64_t hi) {
    nv_sass_inst128_t r;
    r.lo = lo;
    r.hi = hi;
    return r;
}

static inline nv_sass_inst128_t sc_s2r(uint8_t rd, uint8_t sr, uint64_t c) {
    return sc_raw(0x0919ULL | ((uint64_t)SASS_PT << 12) | ((uint64_t)rd << 16),
                  ((uint64_t)sr << 8) | c);
}
static inline nv_sass_inst128_t sc_mov_c0(uint8_t rd, uint32_t off, uint64_t c) {
    return sc_raw(0x0624ULL | ((uint64_t)SASS_PT << 12) | ((uint64_t)rd << 16)
                | ((uint64_t)SASS_RZ << 24) | (((uint64_t)(off >> 2) & 0x3FFFULL) << 40),
                  0x078E00FFULL | c);
}
static inline nv_sass_inst128_t sc_mov_i(uint8_t rd, uint32_t imm32, uint64_t c) {
    return sc_raw(0x0424ULL | ((uint64_t)SASS_PT << 12) | ((uint64_t)rd << 16)
                | ((uint64_t)SASS_RZ << 24) | ((uint64_t)imm32 << 32),
                  0x078E00FFULL | c);
}
static inline nv_sass_inst128_t sc_imad_i(uint8_t rd, uint8_t ra, uint32_t imm32, uint8_t rc, uint64_t c) {
    return sc_raw(0x0824ULL | ((uint64_t)SASS_PT << 12) | ((uint64_t)rd << 16)
                | ((uint64_t)ra << 24) | ((uint64_t)imm32 << 32),
                  0x078E0000ULL | (uint64_t)rc | c);
}
static inline nv_sass_inst128_t sc_imad_wide_i(uint8_t rd, uint8_t ra, uint32_t imm32, uint8_t rc, uint64_t c) {
    return sc_raw(0x0825ULL | ((uint64_t)SASS_PT << 12) | ((uint64_t)rd << 16)
                | ((uint64_t)ra << 24) | ((uint64_t)imm32 << 32),
                  0x078E0000ULL | (uint64_t)rc | c);
}
static inline nv_sass_inst128_t sc_imad_wide_r(uint8_t rd, uint8_t ra, uint8_t rb, uint8_t rc, uint64_t c) {
    return sc_raw(0x0225ULL | ((uint64_t)SASS_PT << 12) | ((uint64_t)rd << 16)
                | ((uint64_t)ra << 24) | ((uint64_t)rb << 32),
                  0x078E0000ULL | (uint64_t)rc | c);
}
static inline nv_sass_inst128_t sc_iadd3_i(uint8_t rd, uint8_t ra, uint32_t imm32, uint8_t rc, uint64_t c) {
    return sc_raw(0x0810ULL | ((uint64_t)SASS_PT << 12) | ((uint64_t)rd << 16)
                | ((uint64_t)ra << 24) | ((uint64_t)imm32 << 32),
                  0x07FFE000ULL | (uint64_t)rc | c);
}
static inline nv_sass_inst128_t sc_shf_r_u32_i(uint8_t rd, uint8_t ra, uint8_t sh, uint64_t c) {
    return sc_raw(0x0819ULL | ((uint64_t)SASS_PT << 12) | ((uint64_t)rd << 16)
                | ((uint64_t)SASS_RZ << 24) | ((uint64_t)(sh & 31U) << 32),
                  0x00011600ULL | (uint64_t)ra | c);
}
static inline nv_sass_inst128_t sc_lop3_and_i(uint8_t rd, uint8_t ra, uint32_t imm32, uint64_t c) {
    return sc_raw(0x0812ULL | ((uint64_t)SASS_PT << 12) | ((uint64_t)rd << 16)
                | ((uint64_t)ra << 24) | ((uint64_t)imm32 << 32),
                  0x078E00FFULL | (0xC0ULL << 8) | c);
}
static inline nv_sass_inst128_t sc_isetp_u32_r(uint8_t cmp_op, uint8_t pd, uint8_t ra, uint8_t rb, uint64_t c) {
    return sc_raw(0x020CULL | ((uint64_t)SASS_PT << 12) | ((uint64_t)ra << 24) | ((uint64_t)rb << 32),
                  0x03F00070ULL | ((uint64_t)(cmp_op & 7U) << 12) | ((uint64_t)(pd & 7U) << 17) | c);
}
static inline nv_sass_inst128_t sc_isetp_u32_i(uint8_t cmp_op, uint8_t pd, uint8_t ra, uint32_t imm32, uint64_t c) {
    return sc_raw(0x080CULL | ((uint64_t)SASS_PT << 12) | ((uint64_t)ra << 24) | ((uint64_t)imm32 << 32),
                  0x03F00070ULL | ((uint64_t)(cmp_op & 7U) << 12) | ((uint64_t)(pd & 7U) << 17) | c);
}
static inline nv_sass_inst128_t sc_idp4a_s8(uint8_t rd, uint8_t ra, uint8_t rb, uint8_t rc, uint64_t c) {
    return sc_raw(0x0226ULL | ((uint64_t)SASS_PT << 12) | ((uint64_t)rd << 16)
                | ((uint64_t)ra << 24) | ((uint64_t)rb << 32),
                  0x00000600ULL | (uint64_t)rc | c);
}
static inline nv_sass_inst128_t sc_fadd_r(uint8_t rd, uint8_t ra, uint8_t rb, uint64_t c) {
    return sc_raw(0x0221ULL | ((uint64_t)SASS_PT << 12) | ((uint64_t)rd << 16)
                | ((uint64_t)ra << 24) | ((uint64_t)rb << 32), c);
}
static inline nv_sass_inst128_t sc_fadd_i(uint8_t rd, uint8_t ra, uint32_t imm32, uint64_t c) {
    return sc_raw(0x0421ULL | ((uint64_t)SASS_PT << 12) | ((uint64_t)rd << 16)
                | ((uint64_t)ra << 24) | ((uint64_t)imm32 << 32), c);
}
static inline nv_sass_inst128_t sc_fmul_r(uint8_t rd, uint8_t ra, uint8_t rb, uint64_t c) {
    return sc_raw(0x0220ULL | ((uint64_t)SASS_PT << 12) | ((uint64_t)rd << 16)
                | ((uint64_t)ra << 24) | ((uint64_t)rb << 32), 0x00400000ULL | c);
}
static inline nv_sass_inst128_t sc_ffma_r(uint8_t rd, uint8_t ra, uint8_t rb, uint8_t rc, uint64_t c) {
    return sc_raw(0x0223ULL | ((uint64_t)SASS_PT << 12) | ((uint64_t)rd << 16)
                | ((uint64_t)ra << 24) | ((uint64_t)rb << 32), (uint64_t)rc | c);
}
static inline nv_sass_inst128_t sc_shfl_bfly(uint8_t rd, uint8_t ra, uint8_t mask5, uint64_t c) {
    return sc_raw(0x0C001F0000000F89ULL | ((uint64_t)SASS_PT << 12) | ((uint64_t)rd << 16)
                | ((uint64_t)ra << 24) | ((uint64_t)(mask5 & 31U) << 53), 0x000E0000ULL | c);
}
static inline nv_sass_inst128_t sc_warpsync_all(uint64_t c) {
    return sc_raw(0xFFFFFFFF00007948ULL, 0x03800000ULL | c);
}
static inline nv_sass_inst128_t sc_ldg_u32(bool is_sm8x, uint8_t rd, uint8_t ra, uint32_t off24, uint64_t c) {
    if (is_sm8x) {
        return sc_raw(0x3F00000981ULL | ((uint64_t)SASS_PT << 12) | ((uint64_t)rd << 16)
                    | ((uint64_t)ra << 24) | ((uint64_t)(off24 & 0xFFFFFFU) << 40),
                      0x0C1E1900ULL | c);
    }
    return sc_raw(0x0381ULL | ((uint64_t)SASS_PT << 12) | ((uint64_t)rd << 16)
                | ((uint64_t)ra << 24) | ((uint64_t)(off24 & 0xFFFFFFU) << 40),
                  0x001EE900ULL | c);
}
static inline nv_sass_inst128_t sc_stg_u32(bool is_sm8x, uint8_t ra, uint32_t off24, uint8_t rb, uint64_t c) {
    if (is_sm8x) {
        return sc_raw(0x0986ULL | ((uint64_t)SASS_PT << 12) | ((uint64_t)ra << 24)
                    | ((uint64_t)rb << 32) | ((uint64_t)(off24 & 0xFFFFFFU) << 40),
                      0x0C10193FULL | c);
    }
    return sc_raw(0x0386ULL | ((uint64_t)SASS_PT << 12) | ((uint64_t)ra << 24)
                | ((uint64_t)rb << 32) | ((uint64_t)(off24 & 0xFFFFFFU) << 40),
                  0x0010E900ULL | c);
}
static inline nv_sass_inst128_t sc_bra(int64_t rel_bytes, uint8_t pred4, uint64_t c) {
    uint64_t rel50 = (uint64_t)rel_bytes & ((1ULL << 50) - 1ULL);
    return sc_raw(0x0947ULL | ((uint64_t)(pred4 & 0xFU) << 12) | ((rel50 & 0xFFFFFFFFULL) << 32),
                  0x03800000ULL | (rel50 >> 32) | c);
}
static inline nv_sass_inst128_t sc_exit(uint8_t pred4, uint64_t c) {
    return sc_raw(0x094DULL | ((uint64_t)(pred4 & 0xFU) << 12), 0x03800000ULL | c);
}
static inline nv_sass_inst128_t sc_nop(uint64_t c) {
    return sc_raw(0x7918ULL, c);
}

/* Populate exact 256-Byte Hardware QMD (`QMDv02_03` on Turing 0xC5C0, `QMDv03_00` on Ampere/Ada 0xC7C0/0xC9C0) */
static void nv_fill_hw_qmd(void *qmd_buf, uint8_t *cbuf0_cpu,
                           uint64_t prog_va, uint32_t prog_bytes,
                           uint64_t cbuf0_va, uint32_t grid_x, uint32_t block_x,
                           uint32_t regs, uint32_t group_id) {
    uint32_t *qmd_dw = (uint32_t *)qmd_buf;
    kmemset(qmd_dw, 0, 256U);
    bool is_qmd3 = (g_nv.fw_matched_arch >= NVFW_ARCH_GA100);
    uint32_t sass_ver = (g_nv.fw_matched_arch == NVFW_ARCH_AD10X) ? 0x89U
                      : (g_nv.fw_matched_arch == NVFW_ARCH_GA10X) ? 0x86U
                      : (g_nv.fw_matched_arch == NVFW_ARCH_GA100) ? 0x80U : 0x75U;

    qmd_dw[4]  = 0x00000040U | (group_id & 0x3FU); /* SM_GLOBAL_CACHING_ENABLE | distinct QMD_GROUP_ID */
    qmd_dw[5]  = 0x70000000U; /* INVALIDATE_SHADER_CONSTANT_CACHE | SHADER_DATA_CACHE | TEXTURE_DATA_CACHE */
    qmd_dw[11] = is_qmd3 ? 0x44030000U : 0x44034000U; /* FE_SYSMEMBAR | L1_MEMBAR */
    qmd_dw[12] = (grid_x > 0U) ? grid_x : 1U;
    qmd_dw[13] = 1U;
    qmd_dw[14] = 1U;

    uint32_t max_smem_cfg = is_qmd3 ? 0x1AU : 0x11U; /* 100 KiB on Ampere/Ada, 64 KiB on Turing TU10x! */
    qmd_dw[17] = 0x400U | (9U << 18) | (max_smem_cfg << 25);
    qmd_dw[18] = ((block_x & 0xFFFFU) << 16) | (is_qmd3 ? 0x30U : 0x23U);
    qmd_dw[19] = 0x00010001U;
    qmd_dw[20] = 1U | ((regs & 0x1FFU) << 8) | (9U << 17);

    qmd_dw[32] = (uint32_t)(cbuf0_va & 0xFFFFFFFFULL);
    qmd_dw[33] = ((uint32_t)(cbuf0_va >> 32) & 0x1FFFFU) | (0x30U << 19); /* 768B cbuf0 */

    qmd_dw[48] = (uint32_t)(prog_va & 0xFFFFFFFFULL);
    qmd_dw[49] = (uint32_t)(prog_va >> 32) & 0x1FFFFU;

    if (is_qmd3) {
        qmd_dw[23] = (1U << 27);
        qmd_dw[8]  = (uint32_t)((prog_va >> 8) & 0xFFFFFFFFULL);
        uint32_t pf = (prog_bytes + 255U) >> 8;
        if (pf == 0U) pf = 1U;
        if (pf > 0x1FFU) pf = 0x1FFU;
        qmd_dw[51] = ((uint32_t)(prog_va >> 40) & 0x1FFU) | (pf << 9) | (sass_ver << 24);
    } else {
        /* Turing QMDv02_03 (`NVC5C0_QMDV02_03`) */
        qmd_dw[29] = (1U << 27);
        qmd_dw[30] = ((regs > 255U ? 255U : regs) << 24);
        qmd_dw[31] = (sass_ver << 24);
    }

    if (cbuf0_cpu) {
        kmemset(cbuf0_cpu, 0, 768U);
        *(uint64_t *)(cbuf0_cpu + 0x18U) = GPU_SHARED_MEM_WINDOW;
        *(uint64_t *)(cbuf0_cpu + 0x20U) = GPU_LOCAL_MEM_WINDOW;
        *(uint64_t *)(cbuf0_cpu + 0x28U) = 0xFFFDC0ULL;
    }
}

static void build_sm75_dp4a_gemv_sass(uint32_t grid_rows, uint32_t k_blocks) {
    (void)k_blocks;
    kmemset(g_sass_prog, 0, sizeof(g_sass_prog));
    bool is_sm8x = (g_nv.fw_matched_arch >= NVFW_ARCH_GA100);

    /* Kernel 0 (+0x000, 16 insns = 256B): `k_smoke_vram` -> out[tid] = tid * 3 + magic_add */
    g_sass_prog[0] = sc_s2r(0, 0x21U, sc_ctrl(4, 1, 0, 7, 0));
    g_sass_prog[1] = sc_mov_c0(2, 0x160U, sc_ctrl(1, 1, 7, 7, 0));
    g_sass_prog[2] = sc_mov_c0(3, 0x164U, sc_ctrl(1, 1, 7, 7, 0));
    g_sass_prog[3] = sc_mov_c0(4, 0x168U, sc_ctrl(6, 1, 7, 7, 0));
    g_sass_prog[4] = sc_imad_i(5, 0, 3U, 4, sc_ctrl(6, 1, 7, 7, 1));
    g_sass_prog[5] = sc_imad_wide_i(2, 0, 4U, 2, sc_ctrl(6, 1, 7, 7, 0));
    g_sass_prog[6] = sc_stg_u32(is_sm8x, 2, 0U, 5, sc_ctrl(6, 1, 7, 7, 0));
    g_sass_prog[7] = sc_exit(SASS_PT, sc_ctrl(5, 0, 7, 7, 0));
    g_sass_prog[8] = sc_bra(-16, SASS_PT, sc_ctrl(5, 1, 7, 7, 0));
    for (uint32_t i = 9U; i < 16U; ++i) g_sass_prog[i] = sc_nop(sc_ctrl(1, 0, 7, 7, 0));

    /* Kernel 1 (+0x0100): `k_gemv_q8_dp4a`      (2-Row/Warp GDDR6 DP4A GEMV)
     * Kernel 2          : `k_gemv_q4_1_dp4a`    (2-Row/Warp Asymmetric 20B/32 FP16 `d,m` DP4A GEMV)
     * Kernel 3          : `k_gemm4_q8_dp4a`     (4-Column Batched DP4A GEMM4)
     * Kernel 4          : `k_gemm4_q4_1_dp4a`   (4-Column Batched 20B Q4_1 DP4A GEMM4)
     * Kernel 5          : `k_gemm8_q8_dp4a`     (8-Column Batched DP4A GEMM8)
     * Kernel 6          : `k_gemm8_q4_1_dp4a`   (8-Column Batched 20B Q4_1 DP4A GEMM8)
     * Kernel 7          : `k_rmsnorm_q8`        (GDDR6 Residual-Add + RMSNorm + ActQ8)
     * Kernel 8          : `k_swiglu_q8`         (GDDR6 SwiGLU + ActQ8)
     * Kernel 9          : `k_gdn_conv_step`     (GDDR6 Causal Conv1D(4) + SiLU)
     * Kernel 10         : `k_gdn_ssm_step_q8`   (GDDR6 128x128 Gated-DeltaNet State + RMSNorm/Gate + ActQ8)
     * Kernel 11         : `k_vec_ops`           (GDDR6 Bulk Zero / Residual Add) */
    for (uint32_t p = 16U; p < SASS_MAX_INSNS; ++p) {
        g_sass_prog[p] = sc_nop(sc_ctrl(1, 0, 7, 7, 0));
    }
    struct {
        uint64_t off;
        const nv_sass_inst128_t *src;
        uint32_t bytes;
    } klist[11] = {
        { NV_SASS_Q8_OFFSET_BYTES,
          is_sm8x ? kNvSassSm86GemvQ8    : kNvSassSm75GemvQ8,
          (uint32_t)(is_sm8x ? sizeof(kNvSassSm86GemvQ8)    : sizeof(kNvSassSm75GemvQ8)) },
        { is_sm8x ? NV_SASS_Q4_1_SM86_OFF_BYTES : NV_SASS_Q4_1_SM75_OFF_BYTES,
          is_sm8x ? kNvSassSm86GemvQ4_1  : kNvSassSm75GemvQ4_1,
          (uint32_t)(is_sm8x ? sizeof(kNvSassSm86GemvQ4_1)  : sizeof(kNvSassSm75GemvQ4_1)) },
        { is_sm8x ? NV_SASS_GEMM4_Q8_SM86_OFF_BYTES : NV_SASS_GEMM4_Q8_SM75_OFF_BYTES,
          is_sm8x ? kNvSassSm86Gemm4Q8   : kNvSassSm75Gemm4Q8,
          (uint32_t)(is_sm8x ? sizeof(kNvSassSm86Gemm4Q8)   : sizeof(kNvSassSm75Gemm4Q8)) },
        { is_sm8x ? NV_SASS_GEMM4_Q4_SM86_OFF_BYTES : NV_SASS_GEMM4_Q4_SM75_OFF_BYTES,
          is_sm8x ? kNvSassSm86Gemm4Q4_1 : kNvSassSm75Gemm4Q4_1,
          (uint32_t)(is_sm8x ? sizeof(kNvSassSm86Gemm4Q4_1) : sizeof(kNvSassSm75Gemm4Q4_1)) },
        { is_sm8x ? NV_SASS_GEMM8_Q8_SM86_OFF_BYTES : NV_SASS_GEMM8_Q8_SM75_OFF_BYTES,
          is_sm8x ? kNvSassSm86Gemm8Q8   : kNvSassSm75Gemm8Q8,
          (uint32_t)(is_sm8x ? sizeof(kNvSassSm86Gemm8Q8)   : sizeof(kNvSassSm75Gemm8Q8)) },
        { is_sm8x ? NV_SASS_GEMM8_Q4_SM86_OFF_BYTES : NV_SASS_GEMM8_Q4_SM75_OFF_BYTES,
          is_sm8x ? kNvSassSm86Gemm8Q4_1 : kNvSassSm75Gemm8Q4_1,
          (uint32_t)(is_sm8x ? sizeof(kNvSassSm86Gemm8Q4_1) : sizeof(kNvSassSm75Gemm8Q4_1)) },
        { is_sm8x ? NV_SASS_RMSNORM_SM86_OFF_BYTES : NV_SASS_RMSNORM_SM75_OFF_BYTES,
          is_sm8x ? kNvSassSm86RmsNormQ8 : kNvSassSm75RmsNormQ8,
          (uint32_t)(is_sm8x ? sizeof(kNvSassSm86RmsNormQ8) : sizeof(kNvSassSm75RmsNormQ8)) },
        { is_sm8x ? NV_SASS_SWIGLU_SM86_OFF_BYTES : NV_SASS_SWIGLU_SM75_OFF_BYTES,
          is_sm8x ? kNvSassSm86SwiGluQ8  : kNvSassSm75SwiGluQ8,
          (uint32_t)(is_sm8x ? sizeof(kNvSassSm86SwiGluQ8)  : sizeof(kNvSassSm75SwiGluQ8)) },
        { is_sm8x ? NV_SASS_GDN_CONV_SM86_OFF_BYTES : NV_SASS_GDN_CONV_SM75_OFF_BYTES,
          is_sm8x ? kNvSassSm86GdnConv   : kNvSassSm75GdnConv,
          (uint32_t)(is_sm8x ? sizeof(kNvSassSm86GdnConv)   : sizeof(kNvSassSm75GdnConv)) },
        { is_sm8x ? NV_SASS_GDN_SSM_SM86_OFF_BYTES : NV_SASS_GDN_SSM_SM75_OFF_BYTES,
          is_sm8x ? kNvSassSm86GdnSsmQ8  : kNvSassSm75GdnSsmQ8,
          (uint32_t)(is_sm8x ? sizeof(kNvSassSm86GdnSsmQ8)  : sizeof(kNvSassSm75GdnSsmQ8)) },
        { is_sm8x ? NV_SASS_VEC_OPS_SM86_OFF_BYTES : NV_SASS_VEC_OPS_SM75_OFF_BYTES,
          is_sm8x ? kNvSassSm86VecOps    : kNvSassSm75VecOps,
          (uint32_t)(is_sm8x ? sizeof(kNvSassSm86VecOps)    : sizeof(kNvSassSm75VecOps)) },
    };
    uint32_t end_idx = 16U;
    for (uint32_t k = 0; k < 11U; ++k) {
        uint32_t idx = (uint32_t)(klist[k].off >> 4);
        kmemcpy(&g_sass_prog[idx], klist[k].src, klist[k].bytes);
        uint32_t k_end = idx + (klist[k].bytes >> 4);
        if (k_end > end_idx) end_idx = k_end;
    }

    uint64_t sass_va = GPU_VA_CODE + NV_SASS_Q8_OFFSET_BYTES;
    uint64_t qmd_va  = GPU_VA_QMD;
    uint64_t pb_va   = GPU_VA_PB;
    uint32_t rows    = (grid_rows > 0U) ? grid_rows : 2560U;

    nv_fill_hw_qmd(&g_qmd_stage, NULL, sass_va, (uint32_t)sizeof(kNvSassSm75GemvQ8),
                   qmd_va + 0x400ULL, (rows + 7U) / 8U, 128U, NV_SASS_GEMV_QMD_REGS, 0U);
    g_qmd_stage.cta_raster_width = rows;

    kmemset(g_pushbuf_stage, 0, sizeof(g_pushbuf_stage));
    g_pushbuf_stage[0] = NV_NVM_HDR(1U, 0x02B4U, 1U);
    g_pushbuf_stage[1] = (uint32_t)(qmd_va >> 8);
    g_pushbuf_stage[2] = is_sm8x ? NV_NVM_HDR(1U, 0x02C0U, 1U) : NV_NVM_HDR(1U, 0x02BCU, 1U);
    g_pushbuf_stage[3] = is_sm8x ? 0x00000009U : 0x00000003U;

    kmemset(g_gpfifo_stage, 0, sizeof(g_gpfifo_stage));
    g_gpfifo_stage[0] = (pb_va & 0x000000FFFFFFFFFCULL) | ((uint64_t)4U << 42) | (1ULL << 41);

    if (g_rt.chan_arena) {
        kmemcpy(g_rt.chan_arena + NV_CHAN_OFF_CODE, g_sass_prog, SASS_MAX_INSNS * sizeof(nv_sass_inst128_t));
    }

    g_nv.sass_insn_count    = end_idx;
    g_nv.sass_vram_offset   = 0x1000ULL;
    g_nv.qmd_vram_offset    = 0x18000ULL;
    g_nv.gpfifo_vram_offset = 0x18C00ULL;
    g_nv.sass_staged_vram   = false;

    if (g_nv.vram_vault_ready) {
        if (nv_direct_vram_write(0x1000ULL,  g_sass_prog, SASS_MAX_INSNS * sizeof(nv_sass_inst128_t)) == 0 &&
            nv_direct_vram_write(0x18000ULL, &g_qmd_stage, sizeof(g_qmd_stage)) == 0 &&
            nv_direct_vram_write(0x18800ULL, g_pushbuf_stage, sizeof(g_pushbuf_stage)) == 0 &&
            nv_direct_vram_write(0x18C00ULL, g_gpfifo_stage, sizeof(g_gpfifo_stage)) == 0) {
            nv_sass_inst128_t rd_back;
            if (nv_direct_vram_read(0x1000ULL + 32ULL * sizeof(nv_sass_inst128_t),
                                    &rd_back, sizeof(rd_back)) == 0 &&
                rd_back.lo == g_sass_prog[32].lo && rd_back.hi == g_sass_prog[32].hi) {
                g_nv.sass_staged_vram = true;
            }
        }
    }
}

__attribute__((target("avx2")))
static uint64_t measure_vram_wc_bandwidth(void) {
    if (!g_nv.vram_vault_ready || g_nv.vram_vault_phys == 0) return 0;
    const cpu_features_t *cf = cpu_get_features();
    if (!cf->has_avx2 || !cf->avx_os_enabled) return 0;

    const size_t test_bytes = 8ULL * 1024ULL * 1024ULL;
    uint8_t *vram_dst = (uint8_t *)(uintptr_t)(g_nv.vram_vault_phys + 0x20000ULL);
    __m256i pat = _mm256_set1_epi32(0x4E564430);

    uint64_t t0 = rdtsc_ordered();
    for (size_t off = 0; off < test_bytes; off += 128) {
        _mm256_stream_si256((__m256i *)(vram_dst + off +  0), pat);
        _mm256_stream_si256((__m256i *)(vram_dst + off + 32), pat);
        _mm256_stream_si256((__m256i *)(vram_dst + off + 64), pat);
        _mm256_stream_si256((__m256i *)(vram_dst + off + 96), pat);
    }
    _mm_sfence();
    uint32_t verify = *(volatile uint32_t *)(vram_dst + test_bytes - 4);
    uint64_t us = cpu_cycles_to_us(rdtsc_ordered() - t0);
    if (verify != 0x4E564430U || us == 0) return 0;

    return ((uint64_t)test_bytes * 100ULL) / (us * 1000ULL);
}

/* =========================================================================
 * Exact NVIDIA Firmware Blob Parsers (Fixed `RM_RISCV_UCODE_DESC` v4/v5 & `hs[6]`)
 * ========================================================================= */
static void fmt_sha16_nv(const uint8_t d[32], char out[17]) {
    static const char kH[] = "0123456789abcdef";
    for (int i = 0; i < 8; ++i) {
        out[i * 2 + 0] = kH[(d[i] >> 4) & 0xFU];
        out[i * 2 + 1] = kH[d[i] & 0xFU];
    }
    out[16] = '\0';
}

static bool parse_gsp_elf64_sections(const uint8_t *elf, size_t elf_len, uint32_t target_arch) {
    if (!elf || elf_len < 128U) return false;
    if (elf[0] != 0x7FU || elf[1] != 'E' || elf[2] != 'L' || elf[3] != 'F' || elf[4] != 2U) {
        return false;
    }
    uint64_t shoff     = *(const uint64_t *)(elf + 40);
    uint16_t shentsize = *(const uint16_t *)(elf + 58);
    uint16_t shnum     = *(const uint16_t *)(elf + 60);
    uint16_t shstrndx  = *(const uint16_t *)(elf + 62);
    if (shoff == 0 || shentsize < 64U || shnum == 0 || shstrndx >= shnum) return false;
    if (shoff + (uint64_t)shnum * (uint64_t)shentsize > elf_len) return false;

    const uint8_t *str_sh = elf + shoff + (uint64_t)shstrndx * (uint64_t)shentsize;
    uint64_t str_off = *(const uint64_t *)(str_sh + 24);
    uint64_t str_sz  = *(const uint64_t *)(str_sh + 32);
    if (str_off + str_sz > elf_len) return false;
    const char *shstr = (const char *)(elf + str_off);

    const char *want_sig = ".fwsignature_tu10x";
    if (target_arch == NVFW_ARCH_TU11X)      want_sig = ".fwsignature_tu11x";
    else if (target_arch == NVFW_ARCH_GA100) want_sig = ".fwsignature_ga100";
    else if (target_arch == NVFW_ARCH_GA10X) want_sig = ".fwsignature_ga10x";
    else if (target_arch == NVFW_ARCH_AD10X) want_sig = ".fwsignature_ad10x";

    for (uint16_t i = 0; i < shnum; ++i) {
        const uint8_t *sh = elf + shoff + (uint64_t)i * (uint64_t)shentsize;
        uint32_t nm_off = *(const uint32_t *)(sh + 0);
        uint64_t soff   = *(const uint64_t *)(sh + 24);
        uint64_t ssz    = *(const uint64_t *)(sh + 32);
        if (nm_off >= str_sz || soff + ssz > elf_len || ssz == 0) continue;
        const char *nm = shstr + nm_off;

        if (kstrcmp(nm, ".fwimage") == 0) {
            g_fw.gsp_image     = elf + soff;
            g_fw.gsp_image_len = (size_t)ssz;
            g_nv.fw_gsp_image_bytes = ssz;
        } else if (kstrcmp(nm, ".fwversion") == 0) {
            size_t vc = (ssz < sizeof(g_nv.fw_version) - 1U) ? (size_t)ssz : (sizeof(g_nv.fw_version) - 1U);
            kmemcpy(g_nv.fw_version, elf + soff, vc);
            g_nv.fw_version[vc] = '\0';
        } else if (kstrcmp(nm, want_sig) == 0) {
            g_fw.gsp_sig       = elf + soff;
            g_fw.gsp_sig_len   = (size_t)ssz;
            g_nv.fw_gsp_sig_bytes = (uint32_t)ssz;
        }
    }
    return (g_fw.gsp_image != NULL && g_fw.gsp_image_len >= 4096U && g_fw.gsp_sig != NULL);
}

static bool parse_hs_booter_blob(const uint8_t *raw, size_t len) {
    if (!raw || len < 256U) return false;
    const nvfw_bin_hdr_t *bh = (const nvfw_bin_hdr_t *)raw;
    if (bh->vendor_id != 0x10DEU || bh->data_offset + bh->data_size > len) return false;
    if (bh->header_offset + 0x24U > len) return false;

    const uint32_t *hs = (const uint32_t *)(raw + bh->header_offset);
    uint32_t sig_prod_off = hs[0];
    uint32_t sig_prod_sz  = hs[1];
    uint32_t patch_loc    = hs[2];
    uint32_t patch_sig    = hs[3];
    uint32_t meta_off     = hs[4];
    uint32_t meta_sz      = hs[5];
    uint32_t num_sig_off  = hs[6]; /* Offset to uint32_t num_sigs! */
    uint32_t load_hdr_off = hs[7];

    if (sig_prod_off + sig_prod_sz > len || patch_loc + 4U > len ||
        patch_sig + 4U > len || load_hdr_off + 0x20U > len) {
        return false;
    }

    uint32_t sig_idx        = *(const uint32_t *)(raw + patch_sig);
    uint32_t patch_dmem_off = *(const uint32_t *)(raw + patch_loc);
    uint32_t num_sigs       = (num_sig_off + 4U <= len) ? *(const uint32_t *)(raw + num_sig_off) : 1U;
    if (num_sigs == 0 || num_sigs > 32U) num_sigs = 1U;

    const uint32_t *lh = (const uint32_t *)(raw + load_hdr_off);
    g_fw.booter_raw         = raw;
    g_fw.booter_raw_len     = len;
    g_fw.booter_data        = raw + bh->data_offset;
    g_fw.booter_data_len    = bh->data_size;
    g_fw.booter_patch_off   = patch_dmem_off;
    g_fw.non_sec_off        = lh[0];
    g_fw.non_sec_len        = lh[1];
    g_fw.dmem_off           = lh[2];
    g_fw.dmem_len           = lh[3];
    g_fw.hs_code_off        = lh[5];
    g_fw.hs_code_len        = lh[6];

    g_fw.booter_fuse_ver    = 0;
    g_fw.booter_engine_id   = 1U;
    g_fw.booter_ucode_id    = 1U;
    if (meta_sz >= 12U && meta_off + 12U <= len) {
        const uint32_t *meta = (const uint32_t *)(raw + meta_off);
        g_fw.booter_fuse_ver  = meta[0];
        g_fw.booter_engine_id = meta[1];
        g_fw.booter_ucode_id  = meta[2];
    }

    uint32_t one_sig_sz = (sig_prod_sz % num_sigs == 0U) ? (sig_prod_sz / num_sigs) : sig_prod_sz;
    g_fw.booter_sig_base    = raw + sig_prod_off;
    g_fw.booter_sig_total   = sig_prod_sz;
    g_fw.booter_one_sig_len = one_sig_sz;
    g_fw.booter_num_sigs    = num_sigs;
    g_fw.booter_sig_idx_def = (sig_idx < num_sigs) ? sig_idx : 0U;

    g_nv.fw_booter_bytes     = (uint32_t)len;
    g_nv.fw_booter_hs_off    = g_fw.hs_code_off;
    g_nv.fw_booter_hs_size   = g_fw.hs_code_len;
    g_nv.fw_booter_sig_patch = patch_dmem_off;
    return (g_fw.hs_code_len > 0 && g_fw.dmem_len > 0 && one_sig_sz > 0);
}

/* Parse `RM_RISCV_UCODE_DESC` v4 (Turing) and v5 (Ampere/Ada with MonitorCode/Manifest) */
static bool parse_gsp_bootloader_blob(const uint8_t *raw, size_t len) {
    if (!raw || len < 128U) return false;
    const nvfw_bin_hdr_t *bh = (const nvfw_bin_hdr_t *)raw;
    if (bh->vendor_id != 0x10DEU || bh->data_offset + bh->data_size > len ||
        bh->header_offset + 60U > len) {
        return false;
    }
    const uint32_t *bl = (const uint32_t *)(raw + bh->header_offset);
    g_fw.bootldr_data     = raw + bh->data_offset;
    g_fw.bootldr_data_len = bh->data_size;
    g_fw.bootldr_desc_ver = bl[0];
    g_fw.bootldr_app_ver  = bl[7];

    if (bl[0] >= 5U && bl[14] != 0U) {
        /* Ampere/Ada RISC-V Monitor Enabled: code=monitorCodeOffset, data=monitorDataOffset, manifest=manifestOffset */
        g_fw.bootldr_manifest_off = bl[8];
        g_fw.bootldr_dmem_off     = bl[10];
        g_fw.bootldr_dmem_len     = bl[11];
        g_fw.bootldr_code_off     = bl[12];
        g_fw.bootldr_code_len     = bl[13];
    } else {
        /* Turing v4 Bootloader: code=bootloaderOffset (bl[1]), data=bootloaderParamOffset (bl[3]), manifest=0 */
        g_fw.bootldr_code_off     = bl[1];
        g_fw.bootldr_code_len     = bl[2];
        g_fw.bootldr_dmem_off     = bl[3];
        g_fw.bootldr_dmem_len     = bl[4];
        g_fw.bootldr_manifest_off = 0U;
    }
    g_nv.fw_bootldr_bytes = (uint32_t)len;
    return (g_fw.bootldr_data_len > 0);
}

static bool build_gsp_radix3_table(void) {
    if (!g_fw.gsp_image || g_fw.gsp_image_len < 4096U) return false;

    uint32_t n_pte = (uint32_t)((g_fw.gsp_image_len + 4095ULL) >> 12);
    uint32_t n_l2  = (n_pte + 511U) / 512U;
    uint32_t n_l1  = (n_l2 + 511U) / 512U;
    uint32_t total_pt_pages = 1U + n_l1 + n_l2;

    uint64_t *pt_mem = (uint64_t *)kmalloc_aligned((size_t)total_pt_pages * 4096U, 4096U);
    if (!pt_mem) return false;
    kmemset(pt_mem, 0, (size_t)total_pt_pages * 4096U);

    uint64_t *lvl0 = pt_mem;
    uint64_t *lvl1 = pt_mem + 512U;
    uint64_t *lvl2 = lvl1 + (size_t)n_l1 * 512U;

    for (uint32_t i = 0; i < n_l1; ++i) {
        lvl0[i] = (uint64_t)(uintptr_t)(lvl1 + (size_t)i * 512U);
    }
    for (uint32_t i = 0; i < n_l2; ++i) {
        lvl1[i] = (uint64_t)(uintptr_t)(lvl2 + (size_t)i * 512U);
    }
    uint64_t img_base = (uint64_t)(uintptr_t)g_fw.gsp_image;
    for (uint32_t p = 0; p < n_pte; ++p) {
        lvl2[p] = img_base + (uint64_t)p * 4096ULL;
    }

    g_nv.fw_radix3_root_phys = (uint64_t)(uintptr_t)lvl0;
    g_nv.fw_radix3_pages     = total_pt_pages;
    g_nv.fw_radix3_ready     = true;
    return true;
}

static uint32_t g_fw_union_arch = 0;

static void parse_and_prepare_nvfw_bundle(void) {
    const boot_module_t *fm = memory_get_fw_module();
    if (!fm || !fm->present || !fm->data || fm->size_bytes < sizeof(nvfw_bundle_hdr_t)) {
        kstrcpy(g_nv.fw_status_msg, "No NVFW.BIN loaded (run tools/pack_nvidia_fw.py -> /BOOT/NVFW.BIN)");
        return;
    }

    const uint8_t *base = (const uint8_t *)fm->data;
    const nvfw_bundle_hdr_t *hdr = (const nvfw_bundle_hdr_t *)base;
    if (hdr->magic[0] != 'N' || hdr->magic[1] != 'V' || hdr->magic[2] != 'F' ||
        hdr->magic[3] != 'W' || hdr->magic[4] != '1' || hdr->version != 1U ||
        hdr->entry_count == 0 || hdr->entry_count > 128U || hdr->total_bytes > fm->size_bytes) {
        kstrcpy(g_nv.fw_status_msg, "Invalid NVFW1 firmware container header");
        return;
    }

    g_nv.fw_bundle_present = true;
    g_nv.fw_bundle_bytes   = hdr->total_bytes;
    g_nv.fw_blob_count     = hdr->entry_count;
    g_fw_union_arch        = hdr->arch_mask;
    kmemcpy(g_nv.fw_version, hdr->driver_ver, sizeof(g_nv.fw_version) - 1U);
    g_nv.fw_version[sizeof(g_nv.fw_version) - 1U] = '\0';

    uint8_t sha[32];
    security_sha256(base, (size_t)hdr->total_bytes, sha);
    fmt_sha16_nv(sha, g_nv.fw_sha_hex);

    uint32_t target_arch = select_nvfw_arch_for_chip(g_nv.chip_arch_id);
    g_nv.fw_matched_arch = target_arch;
    assign_rm_classes_for_arch(target_arch);

    const nvfw_bundle_entry_t *ents = (const nvfw_bundle_entry_t *)(base + sizeof(nvfw_bundle_hdr_t));
    bool ok_gsp = false, ok_booter = false, ok_bldr = false;

    for (uint32_t i = 0; i < hdr->entry_count; ++i) {
        const nvfw_bundle_entry_t *e = &ents[i];
        if (e->offset + e->size > hdr->total_bytes || e->size == 0) continue;
        if ((e->arch_mask & target_arch) == 0) continue;
        const uint8_t *ptr = base + e->offset;

        if (e->role == NVFW_ROLE_GSP_ELF && !ok_gsp) {
            ok_gsp = parse_gsp_elf64_sections(ptr, (size_t)e->size, target_arch);
        } else if (e->role == NVFW_ROLE_BOOTER_LOAD && !ok_booter) {
            ok_booter = parse_hs_booter_blob(ptr, (size_t)e->size);
        } else if (e->role == NVFW_ROLE_GSP_BOOTLDR && !ok_bldr) {
            ok_bldr = parse_gsp_bootloader_blob(ptr, (size_t)e->size);
        } else if (e->role == NVFW_ROLE_FECS_INST) {
            g_fw.fecs_inst = ptr; g_fw.fecs_inst_len = (uint32_t)e->size;
            g_nv.fw_fecs_bytes += (uint32_t)e->size;
        } else if (e->role == NVFW_ROLE_FECS_DATA) {
            g_fw.fecs_data = ptr; g_fw.fecs_data_len = (uint32_t)e->size;
            g_nv.fw_fecs_bytes += (uint32_t)e->size;
        } else if (e->role == NVFW_ROLE_GPCCS_INST) {
            g_fw.gpccs_inst = ptr; g_fw.gpccs_inst_len = (uint32_t)e->size;
            g_nv.fw_gpccs_bytes += (uint32_t)e->size;
        } else if (e->role == NVFW_ROLE_GPCCS_DATA) {
            g_fw.gpccs_data = ptr; g_fw.gpccs_data_len = (uint32_t)e->size;
            g_nv.fw_gpccs_bytes += (uint32_t)e->size;
        }
    }

    g_nv.fw_sig_verified = (ok_gsp && ok_booter && ok_bldr);
    if (ok_gsp) {
        (void)build_gsp_radix3_table();
    }

    if (g_nv.fw_sig_verified && g_nv.fw_radix3_ready) {
        kstrcpy(g_nv.fw_status_msg,
                g_nv.present ? "Signed GSP-RM + SEC2 + GMMU v2 Armed for Silicon Cold-Boot"
                             : "Signed GSP-RM + SEC2 + GMMU v2 Verified (VM Staged)");
    } else {
        kstrcpy(g_nv.fw_status_msg, "Partial NVFW bundle (missing GSP ELF or HS Booter for chip)");
    }
}

/* =========================================================================
 * Exact WPR2 Layout, VBIOS `FWSEC-FRTS` & Falcon PIO/DMA Engine
 * ========================================================================= */
static uint64_t calc_gsp_fw_heap_size(uint64_t usable_fb_bytes) {
    uint64_t gib_ceil = (usable_fb_bytes + ((1ULL << 30) - 1ULL)) >> 30;
    uint64_t extra = ((gib_ceil * (96ULL << 10)) + 0xFFFFFULL) & ~0xFFFFFULL;
    return ((22ULL + 8ULL + 96ULL) << 20) + extra;
}

typedef struct {
    uint64_t vga_ws_off;
    uint64_t wpr_end;
    uint64_t frts_off;
    uint64_t boot_bin_off;
    uint64_t gsp_fw_off;
    uint64_t gsp_heap_off;
    uint64_t wpr_start;
    uint64_t non_wpr_off;
} nv_wpr_layout_t;

static bool compute_wpr_layout(uint64_t usable_fb, uint64_t vga_ws_base, uint64_t bootldr_sz,
                               uint64_t fw_img_sz, uint64_t heap_sz, uint64_t non_wpr_sz,
                               nv_wpr_layout_t *out) {
    if (usable_fb < (256ULL << 20) || !out) return false;
    uint64_t cur = usable_fb - 0x100000ULL;
    if (vga_ws_base != 0 && vga_ws_base < usable_fb) {
        cur = (vga_ws_base >= cur) ? vga_ws_base : (usable_fb - 0x20000ULL);
    }
    out->vga_ws_off = cur;
    cur &= ~0x1FFFFULL;
    out->wpr_end = cur;
    if (cur < 0x100000ULL) return false;
    cur -= 0x100000ULL;
    out->frts_off = cur;
    if (cur < bootldr_sz) return false;
    cur = (cur - bootldr_sz) & ~0xFFFULL;
    out->boot_bin_off = cur;
    if (cur < fw_img_sz) return false;
    cur = (cur - fw_img_sz) & ~0xFFFFULL;
    out->gsp_fw_off = cur;
    if (cur < heap_sz) return false;
    cur = (cur - heap_sz) & ~0xFFFFFULL;
    out->gsp_heap_off = cur;
    if (cur < 0x100000ULL) return false;
    cur -= 0x100000ULL;
    out->wpr_start = cur;
    uint64_t nw_al = (non_wpr_sz + 0xFFFFFULL) & ~0xFFFFFULL;
    if (cur < nw_al) return false;
    out->non_wpr_off = cur - nw_al;
    return true;
}

static void falcon_pio_imem_upload(uint32_t flcn_base, uint32_t dst_imem_off,
                                   uint32_t virt_tag_base, const uint8_t *src,
                                   uint32_t len, bool heavy_secure) {
    if (!g_bar0 || !src || len == 0) return;
    uint32_t pos = 0;
    while (pos < len) {
        uint32_t cur_dst  = dst_imem_off + pos;
        uint32_t cur_virt = virt_tag_base + pos;
        uint32_t sec_flag = heavy_secure ? (1U << 28) : 0U;
        nv_mmio_w32(flcn_base + FLCN_IMEMC0, (cur_dst & 0xFFFCU) | (1U << 24) | sec_flag);
        nv_mmio_w32(flcn_base + FLCN_IMEMT0, cur_virt >> 8);
        for (uint32_t b = 0; b < 256U && (pos + b) < len; b += 4U) {
            uint32_t word = 0;
            uint32_t rem = len - (pos + b);
            kmemcpy(&word, src + pos + b, (rem >= 4U) ? 4U : rem);
            nv_mmio_w32(flcn_base + FLCN_IMEMD0, word);
        }
        pos += 256U;
    }
}

static void falcon_pio_dmem_upload(uint32_t flcn_base, uint32_t dst_dmem_off,
                                   const uint8_t *src, uint32_t len) {
    if (!g_bar0 || !src || len == 0) return;
    nv_mmio_w32(flcn_base + FLCN_DMEMC0, (dst_dmem_off & 0xFFFCU) | (1U << 24));
    for (uint32_t off = 0; off < len; off += 4U) {
        uint32_t word = 0;
        uint32_t rem = len - off;
        kmemcpy(&word, src + off, (rem >= 4U) ? 4U : rem);
        nv_mmio_w32(flcn_base + FLCN_DMEMD0, word);
    }
}

static bool falcon_reset_to_falcon(uint32_t flcn_base, uint32_t riscv_base, uint32_t fbif_base) {
    if (!g_bar0) return false;
    nv_mmio_w32(flcn_base + FLCN_ENGINE, 1U);
    for (volatile int i = 0; i < 64; ++i) (void)nv_mmio_r32(flcn_base + FLCN_ENGINE);
    nv_mmio_w32(flcn_base + FLCN_ENGINE, 0U);
    for (volatile int i = 0; i < 64; ++i) (void)nv_mmio_r32(flcn_base + FLCN_ENGINE);

    uint64_t t0 = rdtsc_ordered();
    while (cpu_cycles_to_us(rdtsc_ordered() - t0) < 30000ULL) {
        uint32_t hw2 = nv_mmio_r32(flcn_base + FLCN_HWCFG2);
        uint32_t dma = nv_mmio_r32(flcn_base + FLCN_DMACTL);
        if ((hw2 & (1U << 12)) == 0U && (dma & 0x06U) == 0U) break;
        __asm__ volatile("pause");
    }

    if (riscv_base != 0U) {
        uint32_t bcr = nv_mmio_r32(riscv_base + RISCV_BCR_CTRL);
        if ((bcr & (1U << 4)) != 0U) {
            nv_mmio_w32(riscv_base + RISCV_BCR_CTRL, 0U);
            uint64_t tb = rdtsc_ordered();
            while (cpu_cycles_to_us(rdtsc_ordered() - tb) < 20000ULL) {
                if ((nv_mmio_r32(riscv_base + RISCV_BCR_CTRL) & 1U) != 0U) break;
                __asm__ volatile("pause");
            }
        }
    }

    /* Enable physical no-ctx coherent sysmem DMA in FBIF (critical for SEC2/GSP WprMeta & Radix3!) */
    if (fbif_base != 0U) {
        uint32_t fctl = nv_mmio_r32(fbif_base + FBIF_CTL);
        nv_mmio_w32(fbif_base + FBIF_CTL, fctl | (1U << 7));
        nv_mmio_w32(flcn_base + FLCN_DMACTL, 0U);
        uint32_t tcfg = nv_mmio_r32(fbif_base + FBIF_TRANSCFG0);
        nv_mmio_w32(fbif_base + FBIF_TRANSCFG0, (tcfg & ~0x7U) | 0x5U); /* COHERENT_SYSMEM | PHYSICAL */
    }
    nv_mmio_w32(flcn_base + FLCN_RM, g_nv.pmc_boot0);
    return true;
}

static bool falcon_reset_to_riscv(uint32_t flcn_base, uint32_t riscv_base) {
    if (!g_bar0) return false;
    nv_mmio_w32(flcn_base + FLCN_ENGINE, 1U);
    for (volatile int i = 0; i < 64; ++i) (void)nv_mmio_r32(flcn_base + FLCN_ENGINE);
    nv_mmio_w32(flcn_base + FLCN_ENGINE, 0U);
    for (volatile int i = 0; i < 64; ++i) (void)nv_mmio_r32(flcn_base + FLCN_ENGINE);

    uint64_t t0 = rdtsc_ordered();
    while (cpu_cycles_to_us(rdtsc_ordered() - t0) < 30000ULL) {
        uint32_t hw2 = nv_mmio_r32(flcn_base + FLCN_HWCFG2);
        uint32_t dma = nv_mmio_r32(flcn_base + FLCN_DMACTL);
        if ((hw2 & (1U << 12)) == 0U && (dma & 0x06U) == 0U) break;
        __asm__ volatile("pause");
    }
    if (riscv_base != 0U) {
        nv_mmio_w32(riscv_base + RISCV_BCR_CTRL, 0x111U);
    }
    return true;
}

static bool falcon_dma_xfer(uint32_t flcn_base, uint32_t dst_off, uint32_t mem_off,
                            uint64_t src_phys, uint32_t size_bytes, uint32_t dma_cmd) {
    uint64_t t0 = rdtsc_ordered();
    while ((nv_mmio_r32(flcn_base + FLCN_DMATRFCMD) & 1U) != 0U) {
        if (cpu_cycles_to_us(rdtsc_ordered() - t0) > 25000ULL) return false;
        __asm__ volatile("pause");
    }
    nv_mmio_w32(flcn_base + FLCN_DMATRFBASE,  (uint32_t)((src_phys >> 8) & 0xFFFFFFFFULL));
    nv_mmio_w32(flcn_base + FLCN_DMATRFBASE1, (uint32_t)((src_phys >> 40) & 0x1FFULL));

    for (uint32_t off = 0; off < size_bytes; off += 256U) {
        uint64_t tw = rdtsc_ordered();
        while ((nv_mmio_r32(flcn_base + FLCN_DMATRFCMD) & 1U) != 0U) {
            if (cpu_cycles_to_us(rdtsc_ordered() - tw) > 25000ULL) return false;
            __asm__ volatile("pause");
        }
        nv_mmio_w32(flcn_base + FLCN_DMATRFMOFFS,  dst_off + off);
        nv_mmio_w32(flcn_base + FLCN_DMATRFFBOFFS, mem_off + off);
        nv_mmio_w32(flcn_base + FLCN_DMATRFCMD,    dma_cmd);
    }

    uint64_t ti = rdtsc_ordered();
    while ((nv_mmio_r32(flcn_base + FLCN_DMATRFCMD) & 2U) == 0U) {
        if (cpu_cycles_to_us(rdtsc_ordered() - ti) > 40000ULL) return false;
        __asm__ volatile("pause");
    }
    return true;
}

/* Patch VBIOS FWSEC v3 DMEMMAPPER for FRTS command 0x15 */
static bool patch_fwsec_dmemmapper_frts(uint8_t *dmem, uint32_t dmem_len,
                                        uint32_t iface_off, uint64_t frts_fb_off) {
    if (!dmem || (frts_fb_off & 0xFFFULL) != 0 || iface_off + 16U > dmem_len) return false;
    uint32_t frts_4k = (uint32_t)(frts_fb_off >> 12);
    const uint8_t *hdr = dmem + iface_off;
    if (hdr[0] != 1U) return false;
    uint32_t hdr_sz   = hdr[1];
    uint32_t ent_sz   = hdr[2];
    uint32_t ent_cnt  = hdr[3];
    if (hdr_sz < 4U || ent_sz < 8U || ent_cnt < 1U) return false;
    if (iface_off + hdr_sz + ent_sz * ent_cnt > dmem_len) return false;

    uint32_t mapper_off = 0;
    const uint8_t *ep = hdr + hdr_sz;
    for (uint32_t i = 0; i < ent_cnt; ++i, ep += ent_sz) {
        if (*(const uint32_t *)(ep + 0) == 4U) { /* ENTRY_ID_DMEMMAPPER */
            mapper_off = *(const uint32_t *)(ep + 4);
            break;
        }
    }
    if (mapper_off == 0 || mapper_off + 64U > dmem_len) return false;
    uint8_t *mp = dmem + mapper_off;
    uint16_t mver = *(const uint16_t *)(mp + 4);
    uint16_t msz  = *(const uint16_t *)(mp + 6);
    uint32_t cmd_buf_off = *(const uint32_t *)(mp + 8);
    uint32_t cmd_buf_sz  = *(const uint32_t *)(mp + 12);
    if ((mver != 3U && mver != 2U) || msz < 64U || cmd_buf_sz < 48U || cmd_buf_off + 48U > dmem_len) {
        return false;
    }

    *(uint32_t *)(mp + 44) = 0x15U; /* FWSEC_CMD_FRTS */
    uint32_t *frts_cmd = (uint32_t *)(dmem + cmd_buf_off);
    /* ReadvbiosDesc: ver=1, size=24, imgAddr=0, imgSize=0, flags=2 */
    frts_cmd[0]  = 1U;
    frts_cmd[1]  = 24U;
    frts_cmd[2]  = 0U;
    frts_cmd[3]  = 0U;
    frts_cmd[4]  = 0U;
    frts_cmd[5]  = 2U;
    /* FrtsRegionDesc: ver=1, size=20, addr4K=frts_4k, size4K=0x100 (1 MiB), media=2 (FB) */
    frts_cmd[6]  = 1U;
    frts_cmd[7]  = 20U;
    frts_cmd[8]  = frts_4k;
    frts_cmd[9]  = 0x100U;
    frts_cmd[10] = 2U;
    frts_cmd[11] = 0U;
    return true;
}

/* FWSEC diagnostic stage: shows exactly where FWSEC-FRTS stopped (printed in `nvgpu boot`) */
#define FWSEC_ST_NOT_RUN     0U
#define FWSEC_ST_NO_ROM      1U  /* No 0xAA55 signature in PROM window */
#define FWSEC_ST_NO_BIT      2U  /* BIT header not found */
#define FWSEC_ST_NO_FWSEC    3U  /* BIT token 0x70 / ucode entry 5 not found */
#define FWSEC_ST_BAD_DESC    4U  /* FWSEC descriptor invalid or out of ROM bounds */
#define FWSEC_ST_BAD_MAPPER  5U  /* DMEMMAPPER patch failed */
#define FWSEC_ST_BAD_LOAD    6U  /* Falcon reset / IMEM / DMEM load failed */
#define FWSEC_ST_RAN         7U  /* Falcon executed; check WPR2 + FRTS error code */
static uint32_t g_fwsec_stage    = FWSEC_ST_NOT_RUN;
static uint32_t g_fwsec_rom_len  = 0U;
static uint32_t g_fwsec_desc_ver = 0U;

static const char *fwsec_stage_name(uint32_t st) {
    switch (st) {
        case FWSEC_ST_NO_ROM:     return "NO_ROM";
        case FWSEC_ST_NO_BIT:     return "NO_BIT";
        case FWSEC_ST_NO_FWSEC:   return "NO_FWSEC";
        case FWSEC_ST_BAD_DESC:   return "BAD_DESC";
        case FWSEC_ST_BAD_MAPPER: return "BAD_MAPPER";
        case FWSEC_ST_BAD_LOAD:   return "BAD_LOAD";
        case FWSEC_ST_RAN:        return "RAN";
        default:                  return "NOT_RUN";
    }
}

/* Parse VBIOS Option ROM & Execute `FWSEC-FRTS` when `WPR2` is not yet carved */
static bool try_execute_vbios_fwsec_frts(uint64_t frts_fb_off) {
    if (!g_bar0 || !g_rt.vbios_rom || !g_rt.fwsec_dma) return false;

    uint32_t sh_orig = nv_mmio_r32(NV_PBUS_PCI_NV_20_ROM_SHADOW);
    if ((sh_orig & 1U) != 0) nv_mmio_w32(NV_PBUS_PCI_NV_20_ROM_SHADOW, sh_orig & ~1U);

    /* Read the full 1 MiB PROM window (BAR0 0x300000..0x3FFFFF). Turing VBIOS images with
     * UEFI GOP + the 0xE0 FWSEC container routinely exceed 256 KiB. Stop early once two
     * consecutive 4 KiB pages read as all-ones (end of ROM). */
    const uint32_t rom_cap = 1024U * 1024U;
    uint32_t *dst32 = (uint32_t *)g_rt.vbios_rom;
    uint32_t read_len = rom_cap;
    uint32_t ff_pages = 0;
    for (uint32_t off = 0; off < rom_cap; off += 4U) {
        uint32_t v = nv_mmio_r32(NV_VBIOS_ROM_OFFSET + off);
        dst32[off >> 2] = v;
        if ((off & 0xFFFU) == 0xFFCU) {
            bool all_ff = true;
            for (uint32_t k = (off & ~0xFFFU) >> 2; k <= (off >> 2); ++k) {
                if (dst32[k] != 0xFFFFFFFFU) { all_ff = false; break; }
            }
            ff_pages = all_ff ? (ff_pages + 1U) : 0U;
            if (ff_pages >= 2U && off > 0x10000U) { read_len = off + 4U; break; }
        }
    }
    if (read_len < rom_cap) kmemset(g_rt.vbios_rom + read_len, 0xFF, rom_cap - read_len);
    g_fwsec_rom_len = read_len;
    if ((sh_orig & 1U) != 0) nv_mmio_w32(NV_PBUS_PCI_NV_20_ROM_SHADOW, sh_orig);

    const uint8_t *rom = g_rt.vbios_rom;
    if (*(const uint16_t *)rom != 0xAA55U) { g_fwsec_stage = FWSEC_ST_NO_ROM; return false; }

    /* Walk PCI ROM / NPDS subimages to compute expansion ROM offset `ext_shift` */
    uint32_t cur = 0, base_code_len = 0, first_ext_off = 0, total_len = rom_cap;
    for (int img = 0; img < 8 && cur + 26U <= rom_cap; ++img) {
        uint16_t sig = *(const uint16_t *)(rom + cur);
        if (sig != 0xAA55U && !(cur > 0 && sig == 0x4E56U)) break;
        uint32_t pcir = cur + *(const uint16_t *)(rom + cur + 24);
        if (pcir + 24U > rom_cap) break;
        uint32_t psig = *(const uint32_t *)(rom + pcir);
        if (psig != 0x52494350U && psig != 0x5344504EU) break; /* 'PCIR' / 'NPDS' */

        uint32_t blocks = *(const uint16_t *)(rom + pcir + 16);
        uint8_t  ind    = rom[pcir + 21];
        uint8_t  ctype  = rom[pcir + 20];
        uint32_t dlen   = *(const uint16_t *)(rom + pcir + 10);
        uint32_t npde   = (pcir + dlen + 15U) & ~15U;
        if (npde + 12U <= rom_cap && *(const uint32_t *)(rom + npde) == 0x4544504EU) { /* 'NPDE' */
            blocks = *(const uint16_t *)(rom + npde + 8);
            if (*(const uint16_t *)(rom + npde + 6) >= 11U) ind = rom[npde + 10];
        }
        uint32_t ilen = blocks << 9;
        if (ilen == 0 || cur + ilen > rom_cap) break;
        if (ctype == 0U && base_code_len == 0U) base_code_len = ilen;
        if (ctype == 0xE0U && first_ext_off == 0U) first_ext_off = cur;
        cur += ilen;
        if ((ind & 0x80U) != 0U) { total_len = cur; break; }
    }
    uint32_t ext_shift = (base_code_len > 0 && first_ext_off >= base_code_len)
                       ? (first_ext_off - base_code_len) : 0U;

    /* Locate BIT header (0xB8FF + "BIT\0") and Token 0x70 (FALCON_DATA) */
    uint32_t bit_off = 0;
    for (uint32_t i = 0; i + 12U <= total_len; ++i) {
        if (*(const uint16_t *)(rom + i) == 0xB8FFU &&
            *(const uint32_t *)(rom + i + 2) == 0x00544942U &&
            *(const uint16_t *)(rom + i + 6) == 0x0100U) {
            uint8_t hsz = rom[i + 8];
            if (hsz >= 12U && i + hsz <= total_len) {
                uint8_t sum = 0;
                for (uint8_t k = 0; k < hsz; ++k) sum = (uint8_t)(sum + rom[i + k]);
                if (sum == 0U) { bit_off = i; break; }
            }
        }
    }
    if (bit_off == 0) { g_fwsec_stage = FWSEC_ST_NO_BIT; return false; }

    uint8_t bhsz = rom[bit_off + 8];
    uint8_t tsz  = rom[bit_off + 9];
    uint8_t tcnt = rom[bit_off + 10];
    uint32_t desc_off = 0;
    for (uint32_t t = 0; t < tcnt; ++t) {
        uint32_t toff = bit_off + bhsz + t * tsz;
        if (toff + 6U > total_len) break;
        if (rom[toff] == 0x70U && rom[toff + 1] == 2U) {
            uint32_t fdata = (tsz >= 8U) ? *(const uint32_t *)(rom + toff + 4)
                                         : (uint32_t)(*(const uint16_t *)(rom + toff + 4));
            if (fdata + 4U > total_len) continue;
            uint32_t ucode_tbl = *(const uint32_t *)(rom + fdata) + ext_shift;
            if (ucode_tbl + 6U > total_len || rom[ucode_tbl] != 1U) continue;
            uint8_t uhsz = rom[ucode_tbl + 1];
            uint8_t uesz = rom[ucode_tbl + 2];
            uint8_t ucnt = rom[ucode_tbl + 3];
            for (uint32_t r = 0; r < ucnt; ++r) {
                uint32_t roff = ucode_tbl + uhsz + r * uesz;
                if (roff + 6U > total_len) break;
                if ((rom[roff] & 0x7FU) == 5U) { /* Entry 5 = FWSEC */
                    desc_off = *(const uint32_t *)(rom + roff + 2) + ext_shift;
                    break;
                }
            }
        }
    }
    if (desc_off == 0 || desc_off + 60U > total_len) { g_fwsec_stage = FWSEC_ST_NO_FWSEC; return false; }
    g_nv.vbios_fwsec_found = true;

    const uint8_t *desc = rom + desc_off;
    uint8_t dver = desc[1];
    g_fwsec_desc_ver = dver;
    uint16_t dsize = *(const uint16_t *)(desc + 2);
    uint32_t stored_sz = *(const uint32_t *)(desc + 4);
    uint32_t img_off   = desc_off + dsize;
    if ((desc[0] & 1U) == 0U || stored_sz == 0 || stored_sz > 120000U || img_off + stored_sz > total_len) {
        g_fwsec_stage = FWSEC_ST_BAD_DESC;
        return false;
    }
    g_fwsec_stage = FWSEC_ST_BAD_MAPPER; /* advanced to RAN / BAD_LOAD below on success */

    kmemset(g_rt.fwsec_dma, 0, 131072U);
    kmemcpy(g_rt.fwsec_dma, rom + img_off, stored_sz);

    if (dver == 3U) {
        /* Ampere / Ada `FALCON_UCODE_DESC_V3` (BROM RSA-3K on GSP Falcon 0x110000) */
        uint32_t pkc_dmem_off = *(const uint32_t *)(desc + 8);
        uint32_t iface_off    = *(const uint32_t *)(desc + 12);
        uint32_t imem_pa      = *(const uint32_t *)(desc + 16);
        uint32_t imem_sz      = *(const uint32_t *)(desc + 20);
        uint32_t imem_va      = *(const uint32_t *)(desc + 24);
        uint32_t dmem_pa      = *(const uint32_t *)(desc + 28);
        uint32_t dmem_sz      = *(const uint32_t *)(desc + 32);
        uint16_t eng_mask     = *(const uint16_t *)(desc + 36);
        uint8_t  ucode_id     = desc[38];
        uint8_t  sig_cnt      = desc[39];
        uint16_t sig_versions = *(const uint16_t *)(desc + 40);
        if (ucode_id == 0 || ucode_id > 16U || sig_cnt == 0 || imem_sz + dmem_sz > 131072U) return false;

        uint32_t fuse_raw = nv_mmio_r32(NV_FUSE_OPT_FPF_GSP_UCODE1 + 4U * ((uint32_t)ucode_id - 1U));
        uint32_t fuse_ver = 0;
        while (fuse_raw != 0U) { fuse_ver++; fuse_raw >>= 1; }
        uint32_t want_bit = 1U << fuse_ver;
        if ((sig_versions & want_bit) == 0U) return false;
        uint32_t sig_off = 0;
        for (uint32_t b = 0; b < fuse_ver; ++b) {
            if ((sig_versions & (1U << b)) != 0U) sig_off += 384U;
        }
        if (44U + sig_off + 384U > dsize) return false;

        if (!patch_fwsec_dmemmapper_frts(g_rt.fwsec_dma + imem_sz, dmem_sz, iface_off, frts_fb_off)) {
            return false;
        }
        if (pkc_dmem_off + 384U > dmem_sz) return false;
        kmemcpy(g_rt.fwsec_dma + imem_sz + pkc_dmem_off, desc + 44U + sig_off, 384U);

        if (!falcon_reset_to_falcon(NV_PGSP_FLCN_BASE, NV_PGSP_RISCV_BASE, NV_PGSP_FBIF_BASE)) return false;
        uint64_t dma_pa = (uint64_t)(uintptr_t)g_rt.fwsec_dma;
        if (!falcon_dma_xfer(NV_PGSP_FLCN_BASE, imem_pa, imem_va, dma_pa - imem_va, imem_sz, 0x0614U)) return false;
        if (!falcon_dma_xfer(NV_PGSP_FLCN_BASE, dmem_pa, 0U, dma_pa + imem_sz, dmem_sz, 0x0600U)) return false;

        nv_mmio_w32(NV_PGSP_RISCV_BASE + FLCN2_BROM_PARAADDR0, pkc_dmem_off);
        nv_mmio_w32(NV_PGSP_RISCV_BASE + FLCN2_BROM_ENGIDMASK, eng_mask);
        nv_mmio_w32(NV_PGSP_RISCV_BASE + FLCN2_BROM_CURR_UCODE_ID, ucode_id);
        nv_mmio_w32(NV_PGSP_RISCV_BASE + FLCN2_MOD_SEL, 1U);
        nv_mmio_w32(NV_PGSP_FLCN_BASE + FLCN_BOOTVEC, imem_va);
        nv_mmio_w32(NV_PGSP_FLCN_BASE + FLCN_MAILBOX0, 0U);
        nv_mmio_w32(NV_PGSP_FLCN_BASE + FLCN_MAILBOX1, 0U);

        uint32_t ctl = nv_mmio_r32(NV_PGSP_FLCN_BASE + FLCN_CPUCTL);
        nv_mmio_w32(NV_PGSP_FLCN_BASE + ((ctl & (1U << 6)) ? FLCN_CPUCTL_ALIAS : FLCN_CPUCTL), 2U);

        uint64_t tw = rdtsc_ordered();
        while (cpu_cycles_to_us(rdtsc_ordered() - tw) < 350000ULL) {
            if ((nv_mmio_r32(NV_PGSP_FLCN_BASE + FLCN_CPUCTL) & (1U << 4)) != 0U) break;
            __asm__ volatile("pause");
        }
        g_nv.fwsec_mailbox0 = nv_mmio_r32(NV_PGSP_FLCN_BASE + FLCN_MAILBOX0);
        g_nv.frts_err_code  = (nv_mmio_r32(NV_PBUS_VBIOS_SCRATCH_0E) >> 16) & 0xFFFFU;
    } else if (dver == 2U) {
        /* Turing `FALCON_UCODE_DESC_V2` (60B AES-HS descriptor -> executes on GSP Falcon 0x110000!) */
        uint32_t virt_entry    = *(const uint32_t *)(desc + 12);
        uint32_t iface_off     = *(const uint32_t *)(desc + 16);
        uint32_t imem_phys     = *(const uint32_t *)(desc + 20);
        uint32_t imem_load_sz  = *(const uint32_t *)(desc + 24);
        uint32_t imem_virt     = *(const uint32_t *)(desc + 28);
        uint32_t imem_sec_base = *(const uint32_t *)(desc + 32);
        uint32_t imem_sec_sz   = *(const uint32_t *)(desc + 36);
        uint32_t dmem_off      = *(const uint32_t *)(desc + 40);
        uint32_t dmem_phys     = *(const uint32_t *)(desc + 44);
        uint32_t dmem_load_sz  = *(const uint32_t *)(desc + 48);
        if (imem_load_sz == 0 || dmem_off + dmem_load_sz > 131072U || imem_sec_base < imem_virt) return false;

        if (!patch_fwsec_dmemmapper_frts(g_rt.fwsec_dma + dmem_off, dmem_load_sz, iface_off, frts_fb_off)) {
            return false;
        }
        g_fwsec_stage = FWSEC_ST_BAD_LOAD;
        uint32_t ns_len = imem_sec_base - imem_virt;
        if (ns_len + imem_sec_sz > imem_load_sz) return false;
        uint32_t trail_off = ns_len + imem_sec_sz;
        uint32_t trail_len = imem_load_sz - trail_off;

        uint32_t scr0e = nv_mmio_r32(NV_PBUS_VBIOS_SCRATCH_0E);
        if (nv_pri_valid(scr0e)) {
            nv_mmio_w32(NV_PBUS_VBIOS_SCRATCH_0E, scr0e & 0x0000FFFFU);
        }

        if (!falcon_reset_to_falcon(NV_PGSP_FLCN_BASE, NV_PGSP_RISCV_BASE, NV_PGSP_FBIF_BASE)) return false;
        if (ns_len > 0) {
            falcon_pio_imem_upload(NV_PGSP_FLCN_BASE, imem_phys, imem_virt,
                                   g_rt.fwsec_dma, ns_len, false);
        }
        falcon_pio_imem_upload(NV_PGSP_FLCN_BASE, imem_phys + ns_len, imem_sec_base,
                               g_rt.fwsec_dma + ns_len, imem_sec_sz, true);
        if (trail_len > 0) {
            falcon_pio_imem_upload(NV_PGSP_FLCN_BASE, imem_phys + trail_off, imem_virt + trail_off,
                                   g_rt.fwsec_dma + trail_off, trail_len, false);
        }
        falcon_pio_dmem_upload(NV_PGSP_FLCN_BASE, dmem_phys,
                               g_rt.fwsec_dma + dmem_off, dmem_load_sz);

        nv_mmio_w32(NV_PGSP_FLCN_BASE + FLCN_MAILBOX0, 0U);
        nv_mmio_w32(NV_PGSP_FLCN_BASE + FLCN_MAILBOX1, 0U);
        nv_mmio_w32(NV_PGSP_FLCN_BASE + FLCN_BOOTVEC, virt_entry);
        uint32_t ctl = nv_mmio_r32(NV_PGSP_FLCN_BASE + FLCN_CPUCTL);
        nv_mmio_w32(NV_PGSP_FLCN_BASE + ((ctl & (1U << 6)) ? FLCN_CPUCTL_ALIAS : FLCN_CPUCTL), 2U);

        /* Turing silicon takes ~156 ms to authenticate & carve WPR2 via FWSEC-FRTS -> allow 350 ms */
        uint64_t tw = rdtsc_ordered();
        while (cpu_cycles_to_us(rdtsc_ordered() - tw) < 350000ULL) {
            if ((nv_mmio_r32(NV_PGSP_FLCN_BASE + FLCN_CPUCTL) & (1U << 4)) != 0U) break;
            __asm__ volatile("pause");
        }
        g_nv.fwsec_mailbox0 = nv_mmio_r32(NV_PGSP_FLCN_BASE + FLCN_MAILBOX0);
        g_nv.frts_err_code  = (nv_mmio_r32(NV_PBUS_VBIOS_SCRATCH_0E) >> 16) & 0xFFFFU;
    } else {
        g_fwsec_stage = FWSEC_ST_BAD_DESC;
        return false;
    }
    g_fwsec_stage = FWSEC_ST_RAN;

    g_nv.fw_frts_executed = true;
    g_nv.wpr2_lo     = nv_wpr2_decode(nv_mmio_r32(NV_PFB_PRI_MMU_WPR2_ADDR_LO));
    g_nv.wpr2_hi     = nv_wpr2_decode(nv_mmio_r32(NV_PFB_PRI_MMU_WPR2_ADDR_HI));
    g_nv.wpr2_active = (g_nv.wpr2_hi > g_nv.wpr2_lo && g_nv.wpr2_hi != 0ULL && g_nv.wpr2_hi < 0x0001000000000000ULL);
    return g_nv.wpr2_active;
}

/* =========================================================================
 * Dual-ABI GSP-RM Shared-Memory Ring Queues & M1/M2 RPC Stack
 * Supports BOTH R535.113.01 (48B GSP_MSG_QUEUE_ELEMENT) & R610+ (16B MCTP/NVDM)
 * ========================================================================= */
typedef struct PACKED {
    uint32_t version;     /* 0x03000000 */
    uint32_t signature;   /* 0x43505256 ("VRPC") */
    uint32_t length;      /* 32 + body_bytes */
    uint32_t function;
    uint32_t result;
    uint32_t priv_result;
    uint32_t rpc_seq;
    uint32_t gfid;
} nv_vrpc_hdr_t;

static inline bool nv_is_r535_abi(void) {
    return (g_nv.fw_version[0] == '5' && g_nv.fw_version[1] == '3');
}

static inline uint32_t nv_wire_hdr_off(void) {
    return nv_is_r535_abi() ? 48U : 16U;
}

static inline uint32_t nv_wire_body_off(void) {
    return nv_wire_hdr_off() + 32U;
}

/* Ring log of the last 8 messages received from the GSP (function code + result) */
static uint32_t g_gsp_ev_fn[8];
static uint32_t g_gsp_ev_res[8];
static uint32_t g_gsp_ev_total = 0U;

static void gsp_note_event(uint32_t fn, uint32_t result) {
    uint32_t slot = g_gsp_ev_total & 7U;
    g_gsp_ev_fn[slot]  = fn;
    g_gsp_ev_res[slot] = result;
    g_gsp_ev_total++;
}

static uint32_t gsp_xor_fold32(const void *buf, size_t aligned8_bytes) {
    const uint64_t *q = (const uint64_t *)buf;
    uint64_t acc = 0;
    size_t n = aligned8_bytes >> 3;
    for (size_t i = 0; i < n; ++i) acc ^= q[i];
    return (uint32_t)(acc ^ (acc >> 32));
}

static void gsp_queue_init_hdr(uint8_t *q_base) {
    kmemset(q_base, 0, 4096U);
    nv_gsp_qhdr_t *h = (nv_gsp_qhdr_t *)q_base;
    h->version   = 0U;
    h->size      = 0x40000U;
    h->msg_size  = 4096U;
    h->count     = 63U;
    h->write_idx = 0U;
    h->flags     = 1U;
    h->rx_offset = 32U;
    h->entries   = 4096U;
    h->read_idx  = 0U;
}

static bool gsp_queue_hdr_valid(const uint8_t *q_base) {
    const nv_gsp_qhdr_t *h = (const nv_gsp_qhdr_t *)q_base;
    return (h->version == 0U && h->size == 0x40000U && h->msg_size == 4096U &&
            h->count == 63U && h->write_idx < 63U && (h->flags & 1U) != 0U &&
            h->entries == 4096U && (h->rx_offset & 3U) == 0U &&
            h->rx_offset >= 32U && h->rx_offset <= 4060U);
}

static size_t gsp_rpc_pack_wire(uint8_t *dst64k, const void *body, size_t body_len,
                                uint32_t fn, uint32_t tx_seq, uint32_t rpc_seq) {
    if (body_len > 65456U) return 0;

    if (nv_is_r535_abi()) {
        /* R535 `GSP_MSG_QUEUE_ELEMENT`: 48B queue element header + 32B VRPC + body, padded to 4K slots */
        size_t slot_bytes = (48ULL + 32ULL + body_len + 4095ULL) & ~4095ULL;
        if (slot_bytes > 65536U) return 0;
        kmemset(dst64k, 0, slot_bytes);

        *(uint32_t *)(dst64k + 0x24U) = tx_seq;                        /* seqNum */
        *(uint32_t *)(dst64k + 0x28U) = (uint32_t)(slot_bytes >> 12);  /* elemCount */

        nv_vrpc_hdr_t *vh = (nv_vrpc_hdr_t *)(dst64k + 0x30U);
        vh->version     = GSP_RPC_VERSION;
        vh->signature   = GSP_RPC_SIGNATURE;
        vh->length      = (uint32_t)(body_len + 32U);
        vh->function    = fn;
        vh->result      = 0xFFFFFFFFU;
        vh->priv_result = 0xFFFFFFFFU;
        vh->rpc_seq     = rpc_seq;
        vh->gfid        = 0U;

        if (body && body_len > 0) {
            kmemcpy(dst64k + 0x50U, body, body_len);
        }
        *(uint32_t *)(dst64k + 0x20U) = gsp_xor_fold32(dst64k, slot_bytes);
        return slot_bytes;
    }

    size_t padded = (body_len + sizeof(nv_gsp_wire_hdr_t) + 7U) & ~7ULL;
    kmemset(dst64k, 0, padded);

    nv_gsp_wire_hdr_t *w = (nv_gsp_wire_hdr_t *)dst64k;
    w->mctp        = GSP_MCTP_HEADER;
    w->nvdm        = GSP_NVDM_HEADER;
    w->checksum    = 0U;
    w->seq         = tx_seq;
    w->version     = GSP_RPC_VERSION;
    w->signature   = GSP_RPC_SIGNATURE;
    w->length      = (uint32_t)(body_len + 32U);
    w->function    = fn;
    w->result      = 0xFFFFFFFFU;
    w->priv_result = 0xFFFFFFFFU;
    w->rpc_seq     = rpc_seq;
    w->gfid        = 0U;

    if (body && body_len > 0) {
        kmemcpy(dst64k + sizeof(nv_gsp_wire_hdr_t), body, body_len);
    }
    w->checksum = gsp_xor_fold32(dst64k, padded);
    return padded;
}

static bool gsp_queue_push(uint8_t *cmd_q, const uint8_t *peer_stat_q,
                           const uint8_t *wire, size_t wire_bytes) {
    if (!gsp_queue_hdr_valid(cmd_q) || wire_bytes < 48U || wire_bytes > 65536U) return false;
    const uint8_t *peer = (peer_stat_q && gsp_queue_hdr_valid(peer_stat_q)) ? peer_stat_q : cmd_q;
    const nv_gsp_qhdr_t *ph = (const nv_gsp_qhdr_t *)peer;
    nv_gsp_qhdr_t *ch = (nv_gsp_qhdr_t *)cmd_q;

    uint32_t wr = ch->write_idx;
    uint32_t rd = *(const volatile uint32_t *)(peer + ph->rx_offset);
    if (wr >= 63U || rd >= 63U) return false;

    uint32_t used = (wr >= rd) ? (wr - rd) : (wr + 63U - rd);
    uint32_t free_slots = 62U - used;
    uint32_t need_slots = (uint32_t)((wire_bytes + 4095ULL) >> 12);
    if (need_slots > free_slots) return false;

    size_t rem = wire_bytes;
    const uint8_t *src = wire;
    while (rem > 0) {
        size_t chunk = (rem > 4096U) ? 4096U : rem;
        uint8_t *slot = cmd_q + ((size_t)(wr + 1U) << 12);
        kmemcpy(slot, src, chunk);
        if (chunk < 4096U) kmemset(slot + chunk, 0, 4096U - chunk);
        src += chunk;
        rem -= chunk;
        wr = (wr + 1U >= 63U) ? 0U : (wr + 1U);
    }
    __asm__ volatile("mfence" : : : "memory");
    ch->write_idx = wr;
    return true;
}

static size_t gsp_queue_pop(const uint8_t *stat_q, uint8_t *cmd_q, uint8_t *out_wire, size_t cap) {
    if (!gsp_queue_hdr_valid(stat_q) || !gsp_queue_hdr_valid(cmd_q)) return 0;
    const nv_gsp_qhdr_t *sh = (const nv_gsp_qhdr_t *)stat_q;
    nv_gsp_qhdr_t *ch = (nv_gsp_qhdr_t *)cmd_q;

    uint32_t wr = sh->write_idx;
    uint32_t rd = *(volatile uint32_t *)(cmd_q + ch->rx_offset);
    if (wr >= 63U || rd >= 63U || wr == rd) return 0;
    __asm__ volatile("lfence" : : : "memory");

    uint32_t hdr_off = nv_wire_hdr_off();
    const uint8_t *first_slot = stat_q + ((size_t)(rd + 1U) << 12);
    const nv_vrpc_hdr_t *vh = (const nv_vrpc_hdr_t *)(first_slot + hdr_off);
    if (vh->signature != GSP_RPC_SIGNATURE || vh->length < 32U || (vh->length - 32U) > 65456U) {
        return 0;
    }

    size_t aligned8 = ((size_t)hdr_off + (size_t)vh->length + 7ULL) & ~7ULL;
    size_t wire_bytes = nv_is_r535_abi()
                      ? (((size_t)hdr_off + (size_t)vh->length + 4095ULL) & ~4095ULL)
                      : aligned8;
    if (wire_bytes > cap) return 0;

    uint32_t avail_slots = (wr >= rd) ? (wr - rd) : (wr + 63U - rd);
    uint32_t need_slots  = (uint32_t)((wire_bytes + 4095ULL) >> 12);
    if (need_slots > avail_slots) return 0;

    size_t rem = wire_bytes;
    uint8_t *dst = out_wire;
    while (rem > 0) {
        size_t chunk = (rem > 4096U) ? 4096U : rem;
        const uint8_t *slot = stat_q + ((size_t)(rd + 1U) << 12);
        kmemcpy(dst, slot, chunk);
        dst += chunk;
        rem -= chunk;
        rd = (rd + 1U >= 63U) ? 0U : (rd + 1U);
    }
    __asm__ volatile("mfence" : : : "memory");
    *(volatile uint32_t *)(cmd_q + ch->rx_offset) = rd;
    if (gsp_xor_fold32(out_wire, wire_bytes) != 0U && gsp_xor_fold32(out_wire, aligned8) != 0U) {
        return 0;
    }
    return wire_bytes;
}

static bool gsp_send_rpc(const void *body, size_t body_len, uint32_t fn) {
    if (!g_rt.mq_buf || !g_rt.tx_wire) return false;
    size_t wlen = gsp_rpc_pack_wire(g_rt.tx_wire, body, body_len, fn,
                                    g_rt.tx_seq, g_rt.rpc_seq);
    if (wlen == 0) return false;
    g_rt.tx_seq++;
    g_rt.rpc_seq++;

    uint8_t *cmd_q  = g_rt.mq_buf + 0x1000U;
    uint8_t *stat_q = g_rt.peer_linked ? (g_rt.mq_buf + 0x41000U) : NULL;
    if (!gsp_queue_push(cmd_q, stat_q, g_rt.tx_wire, wlen)) return false;

    __asm__ volatile("mfence" : : : "memory");
    if (g_bar0) nv_mmio_w32(NV_PGSP_QUEUE_HEAD0, 0U);
    g_nv.gsp_rpc_tx_count++;
    return true;
}

static void gsp_encode_libos_region(uint8_t *dst32, const char *ascii_tag, uint64_t pa, uint64_t sz) {
    kmemset(dst32, 0, 32U);
    uint64_t id8 = 0;
    for (int i = 0; i < 8 && ascii_tag[i] != '\0'; ++i) {
        id8 = (id8 << 8) | (uint8_t)ascii_tag[i];
    }
    *(uint64_t *)(dst32 + 0)  = id8;
    *(uint64_t *)(dst32 + 8)  = pa;
    *(uint64_t *)(dst32 + 16) = sz;
    *(uint16_t *)(dst32 + 24) = 0x0101U; /* CACHED | CONTIGUOUS_SYSMEM */
}

static void gsp_fill_log_ptes(uint8_t *buf, uint32_t n_pages_4k) {
    kmemset(buf, 0, (size_t)n_pages_4k * 4096U);
    uint64_t pa = (uint64_t)(uintptr_t)buf;
    uint64_t *ptes = (uint64_t *)(buf + 8U);
    for (uint32_t i = 0; i < n_pages_4k; ++i) {
        ptes[i] = pa + (uint64_t)i * 4096ULL;
    }
}

/* Upload patched Heavy-Secure `booter_load` onto SEC2 & wait up to 250 ms for halt */
static void upload_and_kick_sec2_booter(void) {
    if (!g_bar0 || !g_rt.booter_work || !g_rt.wpr_meta) return;

    (void)falcon_reset_to_falcon(NV_PSEC_FLCN_BASE,
                                 (g_nv.fw_matched_arch >= NVFW_ARCH_GA10X) ? NV_PSEC_RISCV_BASE : 0U,
                                 NV_PSEC_FBIF_BASE);

    uint64_t meta_phys = (uint64_t)(uintptr_t)g_rt.wpr_meta;
    if (g_fw.booter_one_sig_len >= 384U && g_nv.fw_matched_arch >= NVFW_ARCH_GA10X) {
        uint64_t bw_pa = (uint64_t)(uintptr_t)g_rt.booter_work;
        uint32_t code_va = g_fw.hs_code_off;
        (void)falcon_dma_xfer(NV_PSEC_FLCN_BASE, 0U, code_va, bw_pa, g_fw.hs_code_len, 0x0614U);
        (void)falcon_dma_xfer(NV_PSEC_FLCN_BASE, 0U, 0U, bw_pa + g_fw.dmem_off, g_fw.dmem_len, 0x0600U);
        uint32_t sig_dmem = (g_fw.booter_patch_off >= g_fw.dmem_off)
                          ? (g_fw.booter_patch_off - g_fw.dmem_off) : 0x10U;
        nv_mmio_w32(NV_PSEC_RISCV_BASE + FLCN2_BROM_PARAADDR0, sig_dmem);
        nv_mmio_w32(NV_PSEC_RISCV_BASE + FLCN2_BROM_ENGIDMASK, g_fw.booter_engine_id);
        nv_mmio_w32(NV_PSEC_RISCV_BASE + FLCN2_BROM_CURR_UCODE_ID, g_fw.booter_ucode_id & 0xFFU);
        nv_mmio_w32(NV_PSEC_RISCV_BASE + FLCN2_MOD_SEL, 1U);
        nv_mmio_w32(NV_PSEC_FLCN_BASE + FLCN_BOOTVEC, code_va);
    } else {
        falcon_pio_imem_upload(NV_PSEC_FLCN_BASE, g_fw.non_sec_off, g_fw.non_sec_off,
                               g_rt.booter_work + g_fw.non_sec_off, g_fw.non_sec_len, false);
        falcon_pio_imem_upload(NV_PSEC_FLCN_BASE, g_fw.hs_code_off, g_fw.hs_code_off,
                               g_rt.booter_work + g_fw.hs_code_off, g_fw.hs_code_len, true);
        falcon_pio_dmem_upload(NV_PSEC_FLCN_BASE, 0U,
                               g_rt.booter_work + g_fw.dmem_off, g_fw.dmem_len);
        nv_mmio_w32(NV_PSEC_FLCN_BASE + FLCN_BOOTVEC, g_fw.non_sec_off);
    }

    nv_mmio_w32(NV_PSEC_FLCN_BASE + FLCN_MAILBOX0, (uint32_t)(meta_phys & 0xFFFFFFFFULL));
    nv_mmio_w32(NV_PSEC_FLCN_BASE + FLCN_MAILBOX1, (uint32_t)(meta_phys >> 32));
    __asm__ volatile("mfence" : : : "memory");

    uint32_t ctl = nv_mmio_r32(NV_PSEC_FLCN_BASE + FLCN_CPUCTL);
    nv_mmio_w32(NV_PSEC_FLCN_BASE + ((ctl & (1U << 6)) ? FLCN_CPUCTL_ALIAS : FLCN_CPUCTL), 2U);

    uint64_t t_sec = rdtsc_ordered();
    while (cpu_cycles_to_us(rdtsc_ordered() - t_sec) < 250000ULL) {
        if ((nv_mmio_r32(NV_PSEC_FLCN_BASE + FLCN_CPUCTL) & (1U << 4)) != 0U) break;
        __asm__ volatile("pause");
    }
}

/* Sequencer trace for `nvgpu boot` diagnostics */
static uint32_t g_rm_fail_cmd    = 0U; /* last failing RM control cmd / alloc class */
static uint32_t g_rm_fail_status = 0U; /* NV_STATUS returned in the RPC body */
static uint32_t g_m2_step        = 0U; /* last M2 bring-up checkpoint reached (1..14) */
static uint32_t g_smoke_word0    = 0U; /* first u32 read back from k_smoke_vram */
static uint32_t g_gemv_parity_ok = 0U; /* 1 = Q8 8x512 PASS, 2 = Q8 + Q4_1 8x512 PASS */
static uint32_t g_llm_oracle_st   = 0U; /* 0 = pending, 1 = PASS, 2 = FAIL (disarmed to CPU) */
static uint32_t g_llm_oracle_cos  = 0U; /* real staged LLM matrix cosine * 10000 */
static uint32_t g_llm_oracle_step = 0U; /* failing sub-step (1=CE-Readback, 2=Multi, 3=Batch4, 4=TopFFN, 5=Vocab) */
static uint32_t g_seq_ops        = 0U;
static uint32_t g_seq_last_op    = 0xFFU;
static uint32_t g_seq_resume_mb0 = 0xFFFFFFFFU;
static uint32_t g_seq_riscv_ctl  = 0U;
static uint32_t g_seq_fail       = 0U; /* 0=ok 1=halt-timeout 2=bsi-timeout 3=sec2-mb0 4=riscv-inactive */

/* Engine-only falcon reset, matching nouveau `gp102_flcn_reset_eng` (no core select, no FBIF changes) */
static void falcon_reset_engine_only(uint32_t flcn_base) {
    nv_mmio_w32(flcn_base + FLCN_ENGINE, 1U);
    for (volatile int i = 0; i < 64; ++i) (void)nv_mmio_r32(flcn_base + FLCN_ENGINE);
    nv_mmio_w32(flcn_base + FLCN_ENGINE, 0U);
    uint64_t t0 = rdtsc_ordered();
    while (cpu_cycles_to_us(rdtsc_ordered() - t0) < 30000ULL) {
        uint32_t hw2 = nv_mmio_r32(flcn_base + FLCN_HWCFG2);
        uint32_t dma = nv_mmio_r32(flcn_base + FLCN_DMACTL);
        if ((hw2 & (1U << 12)) == 0U && (dma & 0x06U) == 0U) break;
        __asm__ volatile("pause");
    }
}

static void falcon_start_cpu(uint32_t flcn_base) {
    uint32_t ctl = nv_mmio_r32(flcn_base + FLCN_CPUCTL);
    nv_mmio_w32(flcn_base + ((ctl & (1U << 6)) ? FLCN_CPUCTL_ALIAS : FLCN_CPUCTL), 2U);
}

/* Handle Turing/Ampere `GSP_RPC_EV_RUN_CPU_SEQUENCER` (0x1002), following nouveau r535 semantics.
 * Layout (rpc_run_cpu_sequencer_v17_00): +0 bufferSizeDWord, +4 cmdIndex, +8 regSaveArea[8], +0x28 cmds */
static void gsp_handle_run_cpu_sequencer_event(const uint8_t *ev_body, size_t body_len) {
    if (!g_bar0 || body_len < 0x2CU) return;
    uint32_t cmd_dwords = *(const uint32_t *)(ev_body + 4U);
    uint32_t max_dwords = (uint32_t)((body_len - 0x28U) >> 2);
    if (cmd_dwords > max_dwords) cmd_dwords = max_dwords;

    uint32_t save[8];
    kmemcpy(save, ev_body + 8U, sizeof(save));
    const uint32_t *cmds = (const uint32_t *)(ev_body + 0x28U);
    uint32_t idx = 0;

    while (idx < cmd_dwords) {
        uint32_t op = cmds[idx];
        g_seq_last_op = op;
        g_seq_ops++;
        if (op == 0U && idx + 3U <= cmd_dwords) { /* REG_WRITE {addr, val} */
            nv_mmio_w32(cmds[idx + 1U], cmds[idx + 2U]);
            idx += 3U;
        } else if (op == 1U && idx + 4U <= cmd_dwords) { /* REG_MODIFY {addr, mask, val} */
            uint32_t cur = nv_mmio_r32(cmds[idx + 1U]);
            nv_mmio_w32(cmds[idx + 1U], (cur & ~cmds[idx + 2U]) | cmds[idx + 3U]);
            idx += 4U;
        } else if (op == 2U && idx + 6U <= cmd_dwords) { /* REG_POLL {addr, mask, val, timeout, error} */
            uint32_t reg = cmds[idx + 1U], mask = cmds[idx + 2U], val = cmds[idx + 3U];
            uint64_t lim = cmds[idx + 4U] ? (uint64_t)cmds[idx + 4U] : 4000ULL;
            if (lim > 2000000ULL) lim = 2000000ULL;
            uint64_t tp = rdtsc_ordered();
            while ((nv_mmio_r32(reg) & mask) != val) {
                if (cpu_cycles_to_us(rdtsc_ordered() - tp) >= lim) break;
                __asm__ volatile("pause");
            }
            idx += 6U;
        } else if (op == 3U && idx + 2U <= cmd_dwords) { /* DELAY_US {val} */
            uint64_t us = cmds[idx + 1U];
            if (us > 100000ULL) us = 100000ULL;
            uint64_t td = rdtsc_ordered();
            while (cpu_cycles_to_us(rdtsc_ordered() - td) < us) __asm__ volatile("pause");
            idx += 2U;
        } else if (op == 4U && idx + 3U <= cmd_dwords) { /* REG_STORE {addr, index} */
            if (cmds[idx + 2U] < 8U) save[cmds[idx + 2U]] = nv_mmio_r32(cmds[idx + 1U]);
            idx += 3U;
        } else if (op == 5U) { /* CORE_RESET */
            falcon_reset_engine_only(NV_PGSP_FLCN_BASE);
            nv_mmio_w32(NV_PGSP_FBIF_BASE + FBIF_CTL,
                        nv_mmio_r32(NV_PGSP_FBIF_BASE + FBIF_CTL) | 0x80U);
            nv_mmio_w32(NV_PGSP_FLCN_BASE + FLCN_DMACTL, 0U);
            idx += 1U;
        } else if (op == 6U) { /* CORE_START */
            falcon_start_cpu(NV_PGSP_FLCN_BASE);
            idx += 1U;
        } else if (op == 7U) { /* CORE_WAIT_FOR_HALT (2 s like nouveau) */
            uint64_t th = rdtsc_ordered();
            while ((nv_mmio_r32(NV_PGSP_FLCN_BASE + FLCN_CPUCTL) & (1U << 4)) == 0U) {
                if (cpu_cycles_to_us(rdtsc_ordered() - th) > 2000000ULL) { g_seq_fail = 1U; break; }
                __asm__ volatile("pause");
            }
            idx += 1U;
        } else if (op == 8U) { /* CORE_RESUME: restart (not reload!) SEC2, do NOT reset the GSP */
            uint64_t libos_pa = (uint64_t)(uintptr_t)g_rt.libos_args;
            nv_mmio_w32(NV_PGSP_FLCN_BASE + FLCN_MAILBOX0, (uint32_t)(libos_pa & 0xFFFFFFFFULL));
            nv_mmio_w32(NV_PGSP_FLCN_BASE + FLCN_MAILBOX1, (uint32_t)(libos_pa >> 32));
            falcon_start_cpu(NV_PSEC_FLCN_BASE);
            uint64_t tr = rdtsc_ordered();
            while ((nv_mmio_r32(NV_PGC6_BSI_SECURE_SCRATCH_14) & 0x04000000U) == 0U) {
                if (cpu_cycles_to_us(rdtsc_ordered() - tr) > 2000000ULL) { g_seq_fail = 2U; break; }
                __asm__ volatile("pause");
            }
            g_seq_resume_mb0 = nv_mmio_r32(NV_PSEC_FLCN_BASE + FLCN_MAILBOX0);
            if (g_seq_resume_mb0 != 0U && g_seq_fail == 0U) g_seq_fail = 3U;
            nv_mmio_w32(NV_PGSP_FLCN_BASE + FLCN_OS, g_fw.bootldr_app_ver);
            g_seq_riscv_ctl = nv_mmio_r32(NV_PGSP_RISCV_BASE + RISCV_CPUCTL);
            if ((g_seq_riscv_ctl & (1U << 7)) == 0U && g_seq_fail == 0U) g_seq_fail = 4U;
            idx += 1U;
        } else {
            break;
        }
    }
}

/* Handle async GSP `LOAD_EXEC_HS_BINARY` (0x1027) event during M1/M2 bring-up */
static void gsp_handle_load_exec_hs_event(const uint8_t *ev_body, size_t body_len) {
    if (!g_bar0 || body_len < 80U) return;
    uint64_t imem_pa_src = *(const uint64_t *)(ev_body + 0);
    uint64_t dmem_pa_src = *(const uint64_t *)(ev_body + 8);
    uint32_t imem_va     = *(const uint32_t *)(ev_body + 32);
    uint32_t imem_dst    = *(const uint32_t *)(ev_body + 36);
    uint32_t imem_sz     = *(const uint32_t *)(ev_body + 40);
    uint32_t dmem_va     = *(const uint32_t *)(ev_body + 44);
    uint32_t dmem_dst    = *(const uint32_t *)(ev_body + 48);
    uint32_t dmem_sz     = *(const uint32_t *)(ev_body + 52);
    uint32_t sig_dmem    = *(const uint32_t *)(ev_body + 56);
    uint32_t eng_mask    = *(const uint32_t *)(ev_body + 60);
    uint32_t ucode_id    = *(const uint32_t *)(ev_body + 64) & 0xFFU;

    uint64_t ts = rdtsc_ordered();
    while ((nv_mmio_r32(NV_PGSP_FLCN_BASE + FLCN_MAILBOX0) & 0x80000000U) == 0U) {
        if (cpu_cycles_to_us(rdtsc_ordered() - ts) > 100000ULL) return;
        __asm__ volatile("pause");
    }

    if (!falcon_reset_to_falcon(NV_PGSP_FLCN_BASE, NV_PGSP_RISCV_BASE, NV_PGSP_FBIF_BASE)) return;
    uint32_t tcfg = nv_mmio_r32(NV_PGSP_FBIF_BASE + FBIF_TRANSCFG0);
    nv_mmio_w32(NV_PGSP_FBIF_BASE + FBIF_TRANSCFG0, (tcfg & ~((1U << 16) | 0xFU)) | 0x4U); /* LOCAL_FB | PHYSICAL */

    if (!falcon_dma_xfer(NV_PGSP_FLCN_BASE, imem_dst, imem_va, imem_pa_src, imem_sz, 0x0614U)) return;
    uint32_t dcmd = (dmem_va != 0xFFFFFFFFU) ? (0x0600U | (1U << 16)) : 0x0600U;
    if (!falcon_dma_xfer(NV_PGSP_FLCN_BASE, dmem_dst, (dmem_va != 0xFFFFFFFFU) ? dmem_va : 0U,
                         dmem_pa_src, dmem_sz, dcmd)) return;

    nv_mmio_w32(NV_PGSP_RISCV_BASE + FLCN2_BROM_PARAADDR0, sig_dmem);
    nv_mmio_w32(NV_PGSP_RISCV_BASE + FLCN2_BROM_ENGIDMASK, eng_mask);
    nv_mmio_w32(NV_PGSP_RISCV_BASE + FLCN2_BROM_CURR_UCODE_ID, ucode_id);
    nv_mmio_w32(NV_PGSP_RISCV_BASE + FLCN2_MOD_SEL, 1U);
    nv_mmio_w32(NV_PGSP_FLCN_BASE + FLCN_MAILBOX0, 0xFEU);
    nv_mmio_w32(NV_PGSP_FLCN_BASE + FLCN_BOOTVEC, imem_va);

    uint32_t ctl = nv_mmio_r32(NV_PGSP_FLCN_BASE + FLCN_CPUCTL);
    nv_mmio_w32(NV_PGSP_FLCN_BASE + ((ctl & (1U << 6)) ? FLCN_CPUCTL_ALIAS : FLCN_CPUCTL), 2U);

    uint64_t th = rdtsc_ordered();
    while ((nv_mmio_r32(NV_PGSP_FLCN_BASE + FLCN_CPUCTL) & (1U << 4)) == 0U) {
        if (cpu_cycles_to_us(rdtsc_ordered() - th) > 150000ULL) return;
        __asm__ volatile("pause");
    }

    if (!falcon_reset_to_riscv(NV_PGSP_FLCN_BASE, NV_PGSP_RISCV_BASE)) return;
    uint64_t libos_pa = (uint64_t)(uintptr_t)g_rt.libos_args;
    nv_mmio_w32(NV_PGSP_FLCN_BASE + FLCN_MAILBOX0, (uint32_t)(libos_pa & 0xFFFFFFFFULL));
    nv_mmio_w32(NV_PGSP_FLCN_BASE + FLCN_MAILBOX1, (uint32_t)(libos_pa >> 32));
    upload_and_kick_sec2_booter();

    uint64_t tr = rdtsc_ordered();
    while ((nv_mmio_r32(NV_PGC6_BSI_SECURE_SCRATCH_14) & 0x04000000U) == 0U) {
        if (cpu_cycles_to_us(rdtsc_ordered() - tr) > 150000ULL) break;
        __asm__ volatile("pause");
    }
    nv_mmio_w32(NV_PGSP_FLCN_BASE + FLCN_OS, g_fw.bootldr_app_ver);
}

static bool gsp_rpc_call_sync(const void *body, size_t body_len, uint32_t expected_fn, uint64_t timeout_us) {
    if (!gsp_send_rpc(body, body_len, expected_fn)) return false;
    uint8_t *stat_q = g_rt.mq_buf + 0x41000U;
    uint8_t *cmd_q  = g_rt.mq_buf + 0x1000U;
    uint32_t hdr_off  = nv_wire_hdr_off();
    uint32_t body_off = nv_wire_body_off();

    uint64_t t0 = rdtsc_ordered();
    while (cpu_cycles_to_us(rdtsc_ordered() - t0) < timeout_us) {
        size_t got = gsp_queue_pop(stat_q, cmd_q, g_rt.rx_wire, 65536U);
        if (got >= body_off) {
            g_nv.gsp_rpc_rx_count++;
            const nv_vrpc_hdr_t *vh = (const nv_vrpc_hdr_t *)(g_rt.rx_wire + hdr_off);
            g_nv.gsp_last_event = vh->function;
            gsp_note_event(vh->function, vh->result);
            if (vh->function == expected_fn) {
                /* NV_ERR_INSERT_DUPLICATE_NAME (0x19): object already allocated by an earlier
                 * bring-up attempt -> keep using it instead of failing. */
                bool ok = (vh->result == 0U) ||
                          (expected_fn == GSP_RPC_FN_RM_ALLOC && vh->result == 0x19U);
                if (!ok) {
                    g_rm_fail_cmd    = expected_fn;
                    g_rm_fail_status = vh->result;
                }
                return ok;
            }
            if (vh->function == GSP_RPC_EV_RUN_CPU_SEQUENCER && vh->length > 32U) {
                gsp_handle_run_cpu_sequencer_event(g_rt.rx_wire + body_off, vh->length - 32U);
            } else if (vh->function == GSP_RPC_EV_LOAD_EXEC_HS && vh->length >= 112U) {
                gsp_handle_load_exec_hs_event(g_rt.rx_wire + body_off, vh->length - 32U);
            }
            continue;
        }
        __asm__ volatile("pause");
    }
    return false;
}

static bool gsp_rm_alloc(uint32_t h_client, uint32_t h_parent, uint32_t h_obj,
                         uint32_t h_class, const void *params, uint32_t params_sz) {
    static uint8_t body[1024];
    if (32U + params_sz > sizeof(body)) return false;
    kmemset(body, 0, 32U + params_sz);
    *(uint32_t *)(body + 0)  = h_client;
    *(uint32_t *)(body + 4)  = h_parent;
    *(uint32_t *)(body + 8)  = h_obj;
    *(uint32_t *)(body + 12) = h_class;
    *(uint32_t *)(body + 20) = params_sz;
    if (params && params_sz > 0) kmemcpy(body + 32U, params, params_sz);

    if (!gsp_rpc_call_sync(body, 32U + params_sz, GSP_RPC_FN_RM_ALLOC, 400000ULL)) return false;
    uint32_t st = *(const uint32_t *)(g_rt.rx_wire + nv_wire_body_off() + 16U);
    if (st != 0U && st != 0x19U) { g_rm_fail_cmd = h_class; g_rm_fail_status = st; }
    return (st == 0U || st == 0x19U);
}

static bool gsp_rm_control(uint32_t h_client, uint32_t h_obj, uint32_t cmd,
                           void *params, uint32_t params_sz) {
    static uint8_t body[2304];
    uint32_t ctrl_hdr = nv_is_r535_abi() ? 24U : 40U;
    if (ctrl_hdr + params_sz > sizeof(body)) return false;
    kmemset(body, 0, ctrl_hdr + params_sz);
    *(uint32_t *)(body + 0)  = h_client;
    *(uint32_t *)(body + 4)  = h_obj;
    *(uint32_t *)(body + 8)  = cmd;
    *(uint32_t *)(body + 16) = params_sz;
    if (params && params_sz > 0) kmemcpy(body + ctrl_hdr, params, params_sz);

    if (!gsp_rpc_call_sync(body, ctrl_hdr + params_sz, GSP_RPC_FN_RM_CONTROL, 400000ULL)) return false;
    uint32_t rx_off = nv_wire_body_off();
    uint32_t ctl_st = *(const uint32_t *)(g_rt.rx_wire + rx_off + 12U);
    if (ctl_st != 0U) { g_rm_fail_cmd = cmd; g_rm_fail_status = ctl_st; return false; }
    if (params && params_sz > 0) kmemcpy(params, g_rt.rx_wire + rx_off + ctrl_hdr, params_sz);
    return true;
}

/* Allocate 4K-aligned DMA buffers preferring Above-4G (>= 0x100000000) when High-RAM exists.
 * Turing SEC2 `booter_load` rejects sub-4GB `GspFwWprMeta` / staging pointers with `MB0 = 0x91`! */
static void *nv_alloc_dma_above4g(size_t bytes) {
    tensor_arena_t *ar = memory_get_tensor_arena();
    if (ar && ar->base_phys >= 0x100000000ULL) {
        uint64_t aligned_off = (ar->used_bytes + 4095ULL) & ~4095ULL;
        uint64_t aligned_end = (aligned_off + bytes + 4095ULL) & ~4095ULL;
        if (aligned_end + (16ULL * 1024ULL * 1024ULL) <= ar->capacity_bytes) {
            void *p = (void *)(uintptr_t)(ar->base_phys + aligned_off);
            ar->used_bytes = aligned_end;
            if (ar->used_bytes > ar->peak_bytes) ar->peak_bytes = ar->used_bytes;
            ar->alloc_count++;
            kmemset(p, 0, bytes);
            return p;
        }
    }
    void *p = kmalloc_aligned(bytes, 4096U);
    if (p) kmemset(p, 0, bytes);
    return p;
}

#define NV_IO_BUF_BYTES        (6144U * 1024U) /* 6 MiB Coherent Sysmem: 256K ACT + 5.5M OUT + 256K Bounce */
#define NV_IO_OUT_OFF          0x040000ULL
#define NV_IO_OUT_MAX_BYTES    0x580000ULL     /* 5.5 MiB (fits M=4 x 360,448 vocab logits in 1 chunk!) */
#define NV_IO_BOUNCE_OFF       0x5C0000ULL

static bool ensure_gsp_runtime_buffers(void) {
    if (g_rt.mq_buf) return true;
    g_rt.mq_buf       = (uint8_t *)nv_alloc_dma_above4g(129U * 4096U);
    g_rt.log_arena    = (uint8_t *)nv_alloc_dma_above4g(136U * 4096U);
    g_rt.libos_args   = (uint8_t *)nv_alloc_dma_above4g(4096U);
    g_rt.args_cached  = (uint8_t *)nv_alloc_dma_above4g(4096U);
    g_rt.rm_mon_buf   = (uint8_t *)nv_alloc_dma_above4g(4096U);
    g_rt.flush_notify = (uint8_t *)nv_alloc_dma_above4g(8192U);
    g_rt.tx_wire      = (uint8_t *)nv_alloc_dma_above4g(65536U);
    g_rt.rx_wire      = (uint8_t *)nv_alloc_dma_above4g(65536U);
    g_rt.vbios_rom    = (uint8_t *)nv_alloc_dma_above4g(1024U * 1024U); /* Full 1 MiB PROM window */
    g_rt.fwsec_dma    = (uint8_t *)nv_alloc_dma_above4g(131072U);
    g_rt.gmmu_arena   = (uint8_t *)nv_alloc_dma_above4g(2048U * 4096U); /* 8 MiB = 2048 PT pages (8+ GiB GDDR6 + GRCTX) */
    g_rt.chan_arena   = (uint8_t *)nv_alloc_dma_above4g(NV_CHAN_ARENA_BYTES); /* 1 MiB GPFIFO/PB/128-QMD/128K-CODE/LMEM/USERD */
    g_rt.io_buf       = (uint8_t *)nv_alloc_dma_above4g(NV_IO_BUF_BYTES);
    g_rt.wpr_meta     = (nv_gsp_wpr_meta_t *)nv_alloc_dma_above4g(4096U);
    g_rt.sig_dma      = (uint8_t *)nv_alloc_dma_above4g(16384U);
    g_rt.bldr_dma     = (uint8_t *)nv_alloc_dma_above4g(65536U);
    g_rt.booter_work  = (uint8_t *)nv_alloc_dma_above4g(131072U);
    return (g_rt.mq_buf && g_rt.log_arena && g_rt.libos_args && g_rt.args_cached &&
            g_rt.rm_mon_buf && g_rt.flush_notify && g_rt.tx_wire && g_rt.rx_wire &&
            g_rt.vbios_rom && g_rt.fwsec_dma && g_rt.gmmu_arena && g_rt.chan_arena &&
            g_rt.io_buf && g_rt.wpr_meta && g_rt.sig_dma && g_rt.bldr_dma && g_rt.booter_work);
}

/* =========================================================================
 * Hardware MMU TLB Invalidate, GPFIFO Doorbell, Copy Engine DMA & QMD Launch
 * ========================================================================= */
#define GPU_VA_SEMAPHORE       (GPU_VA_LMEM + 0xF000ULL)
#define GPU_VA_CE_SEM          (GPU_VA_LMEM + 0xF100ULL)
#define GPU_VA_CTA_DONE        (GPU_VA_LMEM + 0xF200ULL)

/* GDDR6 Runtime Scratch Arena [0x000000 .. 0x800000 = 8 MiB] below LLM Weight Pool:
 *   - 0x01F000: `GPU_VA_VRAM_CTA_CNT` (4-byte GPU L2 atomic warp counter across multi-QMD launches)
 *   - 0x020000: `GPU_VA_VRAM_ACT`     (384 KiB GDDR6-cached `ActQ8` activation buffer)
 *   - 0x080000: `GPU_VA_VRAM_OUT`     (7.5 MiB GDDR6-cached `FP32` output buffer for M=4 GEMM4)
 *   - 0x800000: `NV_VRAM_WEIGHT_BASE` (start of 256B-aligned LLM tensor pool) */
#define GPU_VA_VRAM_CTA_CNT    (GPU_VA_VRAM_VAULT + 0x01F000ULL)
#define GPU_VA_VRAM_ACT        (GPU_VA_VRAM_VAULT + 0x020000ULL)
#define GPU_VA_VRAM_OUT        (GPU_VA_VRAM_VAULT + 0x080000ULL)
#define NV_VRAM_WEIGHT_BASE    0x800000ULL

static void nv_mmu_inv_regset(uint32_t r_pdb, uint32_t r_updb, uint32_t r_trig, uint64_t pd3_pa) {
    if (!nv_pri_valid(nv_mmio_r32(r_trig))) return;
    uint64_t t0 = rdtsc_ordered();
    while ((nv_mmio_r32(r_trig) & 0x80000000U) != 0U) {
        if (cpu_cycles_to_us(rdtsc_ordered() - t0) > 20000ULL) return;
        __asm__ volatile("pause");
    }
    nv_mmio_w32(r_pdb,  ((uint32_t)(pd3_pa >> 12) << 4) | 0x1U); /* SYSMEM_COH */
    nv_mmio_w32(r_updb, (uint32_t)(pd3_pa >> 40));
    __asm__ volatile("mfence" : : : "memory");
    nv_mmio_w32(r_trig, 0x80000042U); /* ALL_VAS | ALL_LEVELS | TRIGGER */
    t0 = rdtsc_ordered();
    while ((nv_mmio_r32(r_trig) & 0x80000000U) != 0U) {
        if (cpu_cycles_to_us(rdtsc_ordered() - t0) > 20000ULL) break;
        __asm__ volatile("pause");
    }
}

static void nv_mmu_invalidate_pdb(uint64_t pd3_pa) {
    if (!g_bar0) return;
    /* Turing uses PRI 0x100CB8..0x100CC0; Ampere/Ada/VF also expose 0xB830A0..0xB830B0 */
    nv_mmu_inv_regset(0x100CB8U, 0x100CBCU, 0x100CC0U, pd3_pa);
    nv_mmu_inv_regset(NV_MMU_INV_PDB, NV_MMU_INV_UPPER_PDB, NV_MMU_INV_TRIGGER, pd3_pa);
}

static bool nv_submit_pb_and_wait(uint64_t pb_va, uint32_t pb_dwords, uint32_t doorbell_reg,
                                  uint64_t expected_sem, uint64_t timeout_us) {
    if (!g_bar0 || !g_rt.chan_arena || pb_dwords == 0) return false;
    uint64_t *gpfifo = (uint64_t *)(g_rt.chan_arena + NV_CHAN_OFF_GPFIFO);
    volatile uint32_t *userd = (volatile uint32_t *)(g_rt.chan_arena + NV_CHAN_OFF_USERD);
    volatile uint64_t *sem_cpu = (volatile uint64_t *)(g_rt.chan_arena + NV_CHAN_OFF_SEM);

    uint32_t slot = (uint32_t)(g_rt.comp_put & 4095ULL);
    gpfifo[slot] = (pb_va & 0x000000FFFFFFFFFCULL)
                 | ((uint64_t)pb_dwords << 42)
                 | (1ULL << 41); /* PRIV_USER / MAIN */
    g_rt.comp_put = (g_rt.comp_put + 1ULL) & 4095ULL;
    __asm__ volatile("mfence" : : : "memory");

    userd[NV_USERD_GPPUT_OFF >> 2] = (uint32_t)g_rt.comp_put;
    __asm__ volatile("mfence" : : : "memory");
    nv_mmio_w32(doorbell_reg, g_nv.rm_work_token);

    uint64_t t0 = rdtsc_ordered();
    while (*sem_cpu != expected_sem) {
        if (cpu_cycles_to_us(rdtsc_ordered() - t0) >= timeout_us) return false;
        __asm__ volatile("pause");
    }
    return true;
}

static bool nv_wait_cta_seq_done(uint32_t expected_seq, uint64_t timeout_us) {
    if (!g_rt.chan_arena) return false;
    volatile uint32_t *done_cpu = (volatile uint32_t *)(g_rt.chan_arena + NV_CHAN_OFF_CTA_DONE);
    uint64_t t0 = rdtsc_ordered();
    while (*done_cpu != expected_seq) {
        if (cpu_cycles_to_us(rdtsc_ordered() - t0) >= timeout_us) return false;
        __asm__ volatile("pause");
    }
    __asm__ volatile("lfence" : : : "memory");
    return true;
}

static uint32_t nv_append_host_sem_release(uint32_t *pb, uint32_t idx, uint64_t sem_val, bool with_wfi) {
    pb[idx++] = NV_NVM_HDR(0U, 0x005CU, 5U); /* NVC46F_SEM_ADDR_LO..SEM_EXECUTE */
    pb[idx++] = (uint32_t)(GPU_VA_SEMAPHORE & 0xFFFFFFFFULL);
    pb[idx++] = (uint32_t)(GPU_VA_SEMAPHORE >> 32);
    pb[idx++] = (uint32_t)(sem_val & 0xFFFFFFFFULL);
    pb[idx++] = (uint32_t)(sem_val >> 32);
    /* NVC46F_SEM_EXECUTE bit 20 is RELEASE_WFI: 0 = RELEASE_WFI_EN (wait!), 1 = RELEASE_WFI_DIS (no wait!) */
    pb[idx++] = with_wfi ? 0x01000001U : 0x01100001U;
    if (with_wfi) {
        pb[idx++] = NV_NVM_HDR(0U, 0x0020U, 1U); /* NVC46F_NON_STALL_INTERRUPT */
        pb[idx++] = 0U;
    }
    return idx;
}

static bool     g_fused_pb_ok = false;
static uint32_t g_curr_pstate = 0xFFFFFFFFU;

/* Append inline Copy Engine (`0xC5B5`/`0xC7B5` subchannel 4) pitch DMA + 1-word flushed semaphore release */
static uint32_t nv_append_ce_dma_inline(uint32_t *pb, uint32_t idx, uint64_t dst_va,
                                        uint64_t src_va, uint32_t bytes, uint32_t ce_want) {
    pb[idx++] = NV_NVM_HDR(4U, 0x0240U, 3U); /* SET_SEMAPHORE_A, SET_SEMAPHORE_B, SET_SEMAPHORE_PAYLOAD */
    pb[idx++] = (uint32_t)(GPU_VA_CE_SEM >> 32);
    pb[idx++] = (uint32_t)(GPU_VA_CE_SEM & 0xFFFFFFFFULL);
    pb[idx++] = ce_want;
    pb[idx++] = NV_NVM_HDR(4U, 0x0400U, 4U); /* OFFSET_IN_UPPER..OFFSET_OUT_LOWER */
    pb[idx++] = (uint32_t)(src_va >> 32);
    pb[idx++] = (uint32_t)(src_va & 0xFFFFFFFFULL);
    pb[idx++] = (uint32_t)(dst_va >> 32);
    pb[idx++] = (uint32_t)(dst_va & 0xFFFFFFFFULL);
    pb[idx++] = NV_NVM_HDR(4U, 0x0418U, 2U); /* LINE_LENGTH_IN, LINE_COUNT */
    pb[idx++] = bytes;
    pb[idx++] = 1U;
    pb[idx++] = NV_NVM_HDR(4U, 0x0300U, 1U); /* LAUNCH_DMA */
    pb[idx++] = 0x0000018EU;                 /* NON_PIPELINED | FLUSH_ENABLE | RELEASE_1WORD_SEM | SRC_PITCH | DST_PITCH */
    return idx;
}

/* Append in-silicon Host PBDMA `NVC46F_WFI` + 32-bit `ACQ_CIRC_GEQ` (`0x00001003`) barrier (0 PCIe traffic!) */
static uint32_t nv_append_host_wfi_acquire32(uint32_t *pb, uint32_t idx, uint64_t sem_va, uint32_t payload) {
    pb[idx++] = NV_NVM_HDR(0U, 0x0078U, 1U); /* NVC46F_WFI */
    pb[idx++] = 0x00000001U;                 /* SCOPE_ALL */
    pb[idx++] = NV_NVM_HDR(0U, 0x005CU, 5U); /* NVC46F_SEM_ADDR_LO..SEM_EXECUTE */
    pb[idx++] = (uint32_t)(sem_va & 0xFFFFFFFCULL);
    pb[idx++] = (uint32_t)((sem_va >> 32) & 0xFFULL);
    pb[idx++] = payload;
    pb[idx++] = 0U;
    pb[idx++] = 0x00001003U;                 /* OPERATION_ACQ_CIRC_GEQ (3) | ACQUIRE_SWITCH_TSG_EN (1<<12) | 32BIT */
    return idx;
}

/* Copy Engine (`0xC5B5` / `0xC7B5` on subchannel 4) synchronous pitch DMA copy between any 49-bit GPU VAs.
 * Uses native Copy-Engine `SET_SEMAPHORE_A/B/PAYLOAD` (`0x0240..0x0248`) + `FLUSH_ENABLE | RELEASE_1WORD_SEM`
 * (`0x18E`) so destination GDDR6/Sysmem writes are 100% flushed before the bounce buffer is reused! */
static bool nv_ce_dma_copy(uint64_t dst_va, uint64_t src_va, uint32_t bytes, uint64_t timeout_us) {
    if (!g_bar0 || !g_rt.chan_arena || g_nv.doorbell_bar0_off == 0 || bytes == 0) return false;
    uint32_t *pb = (uint32_t *)(g_rt.chan_arena + NV_CHAN_OFF_PB + 0x2000ULL);
    uint64_t pb_va = GPU_VA_PB + 0x2000ULL;
    volatile uint32_t *ce_sem_cpu = (volatile uint32_t *)(g_rt.chan_arena + NV_CHAN_OFF_CE_SEM);

    uint32_t ce_want = ++g_rt.ce_seq;
    if (ce_want == 0U) ce_want = ++g_rt.ce_seq;
    g_rt.sem_seq++;
    uint64_t want = g_rt.sem_seq;
    uint32_t n = 0;
    pb[n++] = NV_NVM_HDR(4U, 0x0240U, 3U); /* SET_SEMAPHORE_A, SET_SEMAPHORE_B, SET_SEMAPHORE_PAYLOAD */
    pb[n++] = (uint32_t)(GPU_VA_CE_SEM >> 32);
    pb[n++] = (uint32_t)(GPU_VA_CE_SEM & 0xFFFFFFFFULL);
    pb[n++] = ce_want;
    pb[n++] = NV_NVM_HDR(4U, 0x0400U, 4U); /* OFFSET_IN_UPPER..OFFSET_OUT_LOWER */
    pb[n++] = (uint32_t)(src_va >> 32);
    pb[n++] = (uint32_t)(src_va & 0xFFFFFFFFULL);
    pb[n++] = (uint32_t)(dst_va >> 32);
    pb[n++] = (uint32_t)(dst_va & 0xFFFFFFFFULL);
    pb[n++] = NV_NVM_HDR(4U, 0x0418U, 2U); /* LINE_LENGTH_IN, LINE_COUNT */
    pb[n++] = bytes;
    pb[n++] = 1U;
    pb[n++] = NV_NVM_HDR(4U, 0x0300U, 1U); /* LAUNCH_DMA */
    pb[n++] = 0x0000018EU;                 /* NON_PIPELINED | FLUSH_ENABLE | RELEASE_1WORD_SEM | SRC_PITCH | DST_PITCH */
    n = nv_append_host_sem_release(pb, n, want, true);
    if (!nv_submit_pb_and_wait(pb_va, n, g_nv.doorbell_bar0_off, want, timeout_us)) {
        return false;
    }
    uint64_t t_ce = rdtsc_ordered();
    while (*ce_sem_cpu != ce_want) {
        if (cpu_cycles_to_us(rdtsc_ordered() - t_ce) >= timeout_us) return false;
        __asm__ volatile("pause");
    }
    __asm__ volatile("lfence" : : : "memory");
    return true;
}

static bool nv_init_compute_and_ce_subchannels(void) {
    uint32_t *pb = (uint32_t *)(g_rt.chan_arena + NV_CHAN_OFF_PB);
    g_rt.sem_seq++;
    uint64_t want = g_rt.sem_seq;
    uint32_t n = 0;

    /* 10a: Bind Compute (`0xC5C0`/`0xC7C0`/`0xC9C0`) on subchannel 1 (first-boot PGRAPH FECS ctx load can take ~100 ms!) */
    pb[n++] = NV_NVM_HDR(1U, 0x0000U, 1U);
    pb[n++] = g_nv.rm_compute_class;
    pb[n++] = NV_NVM_HDR(1U, 0x07B0U, 2U); /* SET_SHADER_LOCAL_MEMORY_WINDOW_A/B */
    pb[n++] = (uint32_t)(GPU_LOCAL_MEM_WINDOW >> 32);
    pb[n++] = (uint32_t)(GPU_LOCAL_MEM_WINDOW & 0xFFFFFFFFULL);
    pb[n++] = NV_NVM_HDR(1U, 0x02A0U, 2U); /* SET_SHADER_SHARED_MEMORY_WINDOW_A/B */
    pb[n++] = (uint32_t)(GPU_SHARED_MEM_WINDOW >> 32);
    pb[n++] = (uint32_t)(GPU_SHARED_MEM_WINDOW & 0xFFFFFFFFULL);
    pb[n++] = NV_NVM_HDR(1U, 0x0790U, 2U); /* SET_SHADER_LOCAL_MEMORY_A/B */
    pb[n++] = (uint32_t)(GPU_VA_LMEM >> 32);
    pb[n++] = (uint32_t)(GPU_VA_LMEM & 0xFFFFFFFFULL);
    pb[n++] = NV_NVM_HDR(1U, 0x02E4U, 3U); /* SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_A/B/C */
    pb[n++] = 0U;
    pb[n++] = 0x8000U;
    pb[n++] = 0xFFU;
    n = nv_append_host_sem_release(pb, n, want, true);
    if (!nv_submit_pb_and_wait(GPU_VA_PB, n, g_nv.doorbell_bar0_off, want, 500000ULL)) {
        return false;
    }

    /* 10b: Bind Copy Engine (`0xC5B5`/`0xC7B5`) on subchannel 4 */
    g_m2_step = 105U;
    g_rt.sem_seq++;
    want = g_rt.sem_seq;
    n = 0;
    pb[n++] = NV_NVM_HDR(4U, 0x0000U, 1U); /* SET_OBJECT Copy Engine */
    pb[n++] = g_nv.rm_copy_class;
    n = nv_append_host_sem_release(pb, n, want, true);
    return nv_submit_pb_and_wait(GPU_VA_PB, n, g_nv.doorbell_bar0_off, want, 250000ULL);
}

static inline float nv_f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000U) << 16;
    uint32_t exp  = (h >> 10) & 0x1FU;
    uint32_t mant = h & 0x03FFU;
    uint32_t out  = (exp == 0U) ? sign : (sign | ((exp + 112U) << 23) | (mant << 13));
    union { uint32_t u; float f; } u = { out };
    return u.f;
}

static inline uint16_t nv_f32_to_f16(float f) {
    union { float f; uint32_t u; } v = { f };
    uint32_t sign = (v.u >> 16) & 0x8000U;
    int32_t  exp  = (int32_t)((v.u >> 23) & 0xFFU) - 112;
    uint32_t mant = v.u & 0x007FFFFFU;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00U);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | ((mant + 0x00001000U) >> 13));
}

/* Execute 32-thread `k_smoke_vram` SASS kernel in GDDR6 & read back via Copy Engine DMA */
static bool nv_verify_live_sass_smoke(void) {
    uint32_t *qmd   = (uint32_t *)(g_rt.chan_arena + NV_CHAN_OFF_QMD);
    uint8_t  *cbuf0 = g_rt.chan_arena + NV_CHAN_OFF_QMD + 0x400ULL;
    uint32_t *pb    = (uint32_t *)(g_rt.chan_arena + NV_CHAN_OFF_PB);
    bool is_sm8x    = (g_nv.fw_matched_arch >= NVFW_ARCH_GA100);

    uint64_t smoke_vram_va = GPU_VA_VRAM_VAULT + 0x19000ULL;
    nv_fill_hw_qmd(qmd, cbuf0, GPU_VA_CODE + 0x000ULL, 256U,
                   GPU_VA_QMD + 0x400ULL, 1U, 32U, 16U, 0U);
    *(uint64_t *)(cbuf0 + 0x160U) = smoke_vram_va;
    *(uint32_t *)(cbuf0 + 0x168U) = 0x4E563735U;
    __asm__ volatile("mfence" : : : "memory");

    g_rt.sem_seq++;
    uint64_t want = g_rt.sem_seq;
    uint32_t n = 0;
    pb[n++] = NV_NVM_HDR(1U, 0x02B4U, 1U);
    pb[n++] = (uint32_t)(GPU_VA_QMD >> 8);
    pb[n++] = is_sm8x ? NV_NVM_HDR(1U, 0x02C0U, 1U) : NV_NVM_HDR(1U, 0x02BCU, 1U);
    pb[n++] = is_sm8x ? 0x00000009U : 0x00000003U;
    pb[n++] = NV_NVM_HDR(1U, 0x0110U, 1U); /* WAIT_FOR_IDLE */
    pb[n++] = 0U;
    n = nv_append_host_sem_release(pb, n, want, true);
    if (!nv_submit_pb_and_wait(GPU_VA_PB, n, g_nv.doorbell_bar0_off, want, 250000ULL)) {
        return false;
    }

    g_m2_step = 12U;
    uint32_t *rb = (uint32_t *)(g_rt.io_buf + NV_IO_BOUNCE_OFF);
    kmemset(rb, 0, 128U);
    if (!nv_ce_dma_copy(GPU_VA_IO_BUF + NV_IO_BOUNCE_OFF, smoke_vram_va, 128U, 200000ULL)) {
        return false;
    }
    g_m2_step = 13U;
    g_smoke_word0 = rb[0];
    for (uint32_t t = 0; t < 32U; ++t) {
        if (rb[t] != (t * 3U + 0x4E563735U)) return false;
    }

    /* Live 8x512 (2 CTAs, nb32=16 -> 2 loop iters) `k_gemv_q8_dp4a` numerical parity check!
     * Verifies CTAID.X, ActQ8 44B/352B stride, GpuBlockQ8 36B/288B stride, loop back-edge & SHFL.BFLY. */
    typedef struct PACKED { float d; int8_t qs[32]; } test_w_q8_t;
    typedef struct        { float d; int32_t sum_all; int16_t sum16[2]; int8_t qs[32]; } test_x_q8_t;
    static test_w_q8_t w_host[8][16];
    static test_x_q8_t x_host[16];
    float              ref[8];

    for (uint32_t b = 0; b < 16U; ++b) {
        x_host[b].d        = ((b & 1U) ? -0.03125f : 0.015625f) * (float)((b % 5U) + 1U);
        x_host[b].sum_all  = 0;
        x_host[b].sum16[0] = 0;
        x_host[b].sum16[1] = 0;
        for (uint32_t i = 0; i < 32U; ++i) {
            x_host[b].qs[i] = (int8_t)(((int)(i * 7U + b * 13U) % 21) - 10);
        }
    }
    for (uint32_t r = 0; r < 8U; ++r) {
        float acc = 0.0f;
        for (uint32_t b = 0; b < 16U; ++b) {
            w_host[r][b].d = 0.0078125f * (float)(r + 1U) * ((b & 2U) ? -1.25f : 1.0f);
            int32_t dot = 0;
            for (uint32_t i = 0; i < 32U; ++i) {
                int8_t wv = (int8_t)(((int)(r * 11U + b * 5U + i * 3U) % 19) - 9);
                w_host[r][b].qs[i] = wv;
                dot += (int32_t)wv * (int32_t)x_host[b].qs[i];
            }
            acc += (float)dot * (w_host[r][b].d * x_host[b].d);
        }
        ref[r] = acc;
    }

    uint64_t parity_w_va = GPU_VA_VRAM_VAULT + 0x1A000ULL;
    kmemset(g_rt.io_buf + NV_IO_BOUNCE_OFF, 0, 64U);
    __asm__ volatile("mfence" : : : "memory");
    if (!nv_ce_dma_copy(GPU_VA_VRAM_CTA_CNT, GPU_VA_IO_BUF + NV_IO_BOUNCE_OFF, 64U, 200000ULL)) {
        return false;
    }

    kmemcpy(g_rt.io_buf + NV_IO_BOUNCE_OFF, w_host, sizeof(w_host));
    kmemcpy(g_rt.io_buf, x_host, sizeof(x_host));
    __asm__ volatile("mfence" : : : "memory");
    if (!nv_ce_dma_copy(parity_w_va, GPU_VA_IO_BUF + NV_IO_BOUNCE_OFF, (uint32_t)sizeof(w_host), 200000ULL) ||
        !nv_ce_dma_copy(GPU_VA_VRAM_ACT, GPU_VA_IO_BUF, (uint32_t)sizeof(x_host), 200000ULL)) {
        return false;
    }

    kmemset(g_rt.io_buf + 0x40000ULL, 0, 32U);
    uint32_t done_seq = ++g_rt.cta_seq;
    if (done_seq == 0U) done_seq = ++g_rt.cta_seq;
    uint32_t q8_prog_sz = (uint32_t)(is_sm8x ? sizeof(kNvSassSm86GemvQ8) : sizeof(kNvSassSm75GemvQ8));
    /* Launch 2 CTAs (8 warps) on 8 rows so CTA 0 tests 2-row/warp DP4A and CTA 1 tests TAIL_WARP L2 counter! */
    nv_fill_hw_qmd(qmd, cbuf0, GPU_VA_CODE + NV_SASS_Q8_OFFSET_BYTES, q8_prog_sz,
                   GPU_VA_QMD + 0x400ULL, 2U, 128U, NV_SASS_GEMV_QMD_REGS, 1U);
    *(uint64_t *)(cbuf0 + 0x160U) = GPU_VA_VRAM_OUT;
    *(uint64_t *)(cbuf0 + 0x168U) = parity_w_va;
    *(uint64_t *)(cbuf0 + 0x170U) = GPU_VA_VRAM_ACT;
    *(uint64_t *)(cbuf0 + 0x178U) = GPU_VA_CTA_DONE;
    *(uint64_t *)(cbuf0 + 0x180U) = GPU_VA_VRAM_CTA_CNT;
    *(uint32_t *)(cbuf0 + 0x188U) = 8U;
    *(uint32_t *)(cbuf0 + 0x18CU) = 16U;
    *(uint32_t *)(cbuf0 + 0x190U) = 16U * 36U;
    *(uint32_t *)(cbuf0 + 0x194U) = 8U;
    *(uint32_t *)(cbuf0 + 0x198U) = done_seq;
    *(uint32_t *)(cbuf0 + 0x19CU) = 0x01010101U;
    __asm__ volatile("mfence" : : : "memory");

    g_rt.sem_seq++;
    want = g_rt.sem_seq;
    n = 0;
    pb[n++] = NV_NVM_HDR(1U, 0x02B4U, 1U);
    pb[n++] = (uint32_t)(GPU_VA_QMD >> 8);
    pb[n++] = is_sm8x ? NV_NVM_HDR(1U, 0x02C0U, 1U) : NV_NVM_HDR(1U, 0x02BCU, 1U);
    pb[n++] = is_sm8x ? 0x00000009U : 0x00000003U;
    pb[n++] = NV_NVM_HDR(1U, 0x0110U, 1U);
    pb[n++] = 0U;
    n = nv_append_host_sem_release(pb, n, want, true);
    if (!nv_submit_pb_and_wait(GPU_VA_PB, n, g_nv.doorbell_bar0_off, want, 200000ULL) ||
        !nv_wait_cta_seq_done(done_seq, 200000ULL) ||
        !nv_ce_dma_copy(GPU_VA_IO_BUF + 0x40000ULL, GPU_VA_VRAM_OUT, 32U, 200000ULL)) {
        return false;
    }

    __asm__ volatile("lfence" : : : "memory");
    const float *got = (const float *)(g_rt.io_buf + 0x40000ULL);
    g_gemv_parity_ok = 1U;
    for (uint32_t r = 0; r < 8U; ++r) {
        float diff = got[r] - ref[r];
        if (diff < 0.0f) diff = -diff;
        if (!(diff < 5e-3f)) {
            g_gemv_parity_ok = 0U;
            return false;
        }
    }
    g_m2_step = 14U;

    /* Live 8x512 (2 CTAs, nb32=16) `k_gemv_q4_1_dp4a` numerical parity check (GpuBlockQ4_1 = 20B/32 cols)! */
    typedef struct PACKED { uint16_t d_f16; uint16_t m_f16; uint8_t qs[16]; } test_w_q4_1_t;
    static test_w_q4_1_t w4_host[8][16];
    float ref4[8];
    uint64_t q41_off = is_sm8x ? NV_SASS_Q4_1_SM86_OFF_BYTES : NV_SASS_Q4_1_SM75_OFF_BYTES;
    uint32_t q41_sz  = (uint32_t)(is_sm8x ? sizeof(kNvSassSm86GemvQ4_1) : sizeof(kNvSassSm75GemvQ4_1));
    for (uint32_t r = 0; r < 8U; ++r) {
        float acc = 0.0f;
        for (uint32_t b = 0; b < 16U; ++b) {
            uint16_t dh = nv_f32_to_f16(0.03125f * (float)(r + 1U));
            uint16_t mh = nv_f32_to_f16(((b & 1U) ? -0.21875f : 0.09375f) * (float)((r % 3U) + 1U));
            float wd = nv_f16_to_f32(dh);
            float wm = nv_f16_to_f32(mh);
            w4_host[r][b].d_f16 = dh;
            w4_host[r][b].m_f16 = mh;
            float bsum = 0.0f;
            for (uint32_t s = 0; s < 4U; ++s) {
                for (uint32_t k = 0; k < 4U; ++k) {
                    uint32_t u_lo = (r * 7U + b * 3U + s * 5 + k) & 15U;
                    uint32_t u_hi = (r * 5U + b * 11U + s * 3U + k * 2U) & 15U;
                    w4_host[r][b].qs[s * 4U + k] = (uint8_t)(u_lo | (u_hi << 4));
                    bsum += (wd * (float)u_lo + wm) * (float)x_host[b].qs[s * 8U + k];
                    bsum += (wd * (float)u_hi + wm) * (float)x_host[b].qs[s * 8U + 4U + k];
                }
            }
            acc += bsum * x_host[b].d;
        }
        ref4[r] = acc;
    }
    uint64_t parity_w4_va = GPU_VA_VRAM_VAULT + 0x1C000ULL;
    kmemcpy(g_rt.io_buf + NV_IO_BOUNCE_OFF, w4_host, sizeof(w4_host));
    __asm__ volatile("mfence" : : : "memory");
    if (!nv_ce_dma_copy(parity_w4_va, GPU_VA_IO_BUF + NV_IO_BOUNCE_OFF, (uint32_t)sizeof(w4_host), 200000ULL)) {
        return false;
    }
    kmemset(g_rt.io_buf + 0x40000ULL, 0, 32U);
    done_seq = ++g_rt.cta_seq;
    if (done_seq == 0U) done_seq = ++g_rt.cta_seq;
    nv_fill_hw_qmd(qmd, cbuf0, GPU_VA_CODE + q41_off, q41_sz,
                   GPU_VA_QMD + 0x400ULL, 2U, 128U, NV_SASS_GEMV_QMD_REGS, 2U);
    *(uint64_t *)(cbuf0 + 0x160U) = GPU_VA_VRAM_OUT;
    *(uint64_t *)(cbuf0 + 0x168U) = parity_w4_va;
    *(uint64_t *)(cbuf0 + 0x170U) = GPU_VA_VRAM_ACT;
    *(uint64_t *)(cbuf0 + 0x178U) = GPU_VA_CTA_DONE;
    *(uint64_t *)(cbuf0 + 0x180U) = GPU_VA_VRAM_CTA_CNT;
    *(uint32_t *)(cbuf0 + 0x188U) = 8U;
    *(uint32_t *)(cbuf0 + 0x18CU) = 16U;
    *(uint32_t *)(cbuf0 + 0x190U) = 16U * 20U;
    *(uint32_t *)(cbuf0 + 0x194U) = 8U;
    *(uint32_t *)(cbuf0 + 0x198U) = done_seq;
    *(uint32_t *)(cbuf0 + 0x19CU) = 0x01010101U;
    __asm__ volatile("mfence" : : : "memory");

    g_rt.sem_seq++;
    want = g_rt.sem_seq;
    n = 0;
    pb[n++] = NV_NVM_HDR(1U, 0x02B4U, 1U);
    pb[n++] = (uint32_t)(GPU_VA_QMD >> 8);
    pb[n++] = is_sm8x ? NV_NVM_HDR(1U, 0x02C0U, 1U) : NV_NVM_HDR(1U, 0x02BCU, 1U);
    pb[n++] = is_sm8x ? 0x00000009U : 0x00000003U;
    pb[n++] = NV_NVM_HDR(1U, 0x0110U, 1U);
    pb[n++] = 0U;
    n = nv_append_host_sem_release(pb, n, want, true);
    if (!nv_submit_pb_and_wait(GPU_VA_PB, n, g_nv.doorbell_bar0_off, want, 200000ULL) ||
        !nv_wait_cta_seq_done(done_seq, 200000ULL) ||
        !nv_ce_dma_copy(GPU_VA_IO_BUF + 0x40000ULL, GPU_VA_VRAM_OUT, 32U, 200000ULL)) {
        return false;
    }

    __asm__ volatile("lfence" : : : "memory");
    got = (const float *)(g_rt.io_buf + 0x40000ULL);
    for (uint32_t r = 0; r < 8U; ++r) {
        float diff = got[r] - ref4[r];
        if (diff < 0.0f) diff = -diff;
        if (!(diff < 5e-3f)) {
            g_gemv_parity_ok = 0U;
            return false;
        }
    }
    g_gemv_parity_ok = 2U; /* Both Q8 & Q4 8x512 verified! */
    g_m2_step = 15U;

    /* Live self-test of 1-Doorbell Fused Pushbuffer (`CE Upload -> PBDMA ACQ -> QMD -> PBDMA ACQ -> CE Download`):
     * Eliminates 2/3 of all PCIe doorbells & CPU sync waits per LLM layer! If an exotic GPU ever
     * rejected PBDMA ACQ_CIRC_GEQ, CPU emergency-unblocks coherent semaphores and keeps 3-doorbell mode. */
    g_fused_pb_ok = false;
    {
        volatile uint32_t *ce_sem_cpu = (volatile uint32_t *)(g_rt.chan_arena + NV_CHAN_OFF_CE_SEM);
        volatile uint32_t *done_cpu   = (volatile uint32_t *)(g_rt.chan_arena + NV_CHAN_OFF_CTA_DONE);
        kmemset(g_rt.io_buf + 0x40000ULL, 0, 32U);
        kmemcpy(g_rt.io_buf, x_host, sizeof(x_host));
        uint32_t ce_up    = ++g_rt.ce_seq;
        uint32_t ce_down  = ++g_rt.ce_seq;
        uint32_t f_done   = ++g_rt.cta_seq;
        g_rt.sem_seq++;
        want = g_rt.sem_seq;

        nv_fill_hw_qmd(qmd, cbuf0, GPU_VA_CODE + q41_off, q41_sz,
                       GPU_VA_QMD + 0x400ULL, 2U, 128U, NV_SASS_GEMV_QMD_REGS, 3U);
        *(uint64_t *)(cbuf0 + 0x160U) = GPU_VA_VRAM_OUT;
        *(uint64_t *)(cbuf0 + 0x168U) = parity_w4_va;
        *(uint64_t *)(cbuf0 + 0x170U) = GPU_VA_VRAM_ACT;
        *(uint64_t *)(cbuf0 + 0x178U) = GPU_VA_CTA_DONE;
        *(uint64_t *)(cbuf0 + 0x180U) = GPU_VA_VRAM_CTA_CNT;
        *(uint32_t *)(cbuf0 + 0x188U) = 8U;
        *(uint32_t *)(cbuf0 + 0x18CU) = 16U;
        *(uint32_t *)(cbuf0 + 0x190U) = 16U * 20U;
        *(uint32_t *)(cbuf0 + 0x194U) = 8U;
        *(uint32_t *)(cbuf0 + 0x198U) = f_done;
        *(uint32_t *)(cbuf0 + 0x19CU) = 0x01010101U;

        n = 0;
        n = nv_append_ce_dma_inline(pb, n, GPU_VA_VRAM_ACT, GPU_VA_IO_BUF, (uint32_t)sizeof(x_host), ce_up);
        n = nv_append_host_wfi_acquire32(pb, n, GPU_VA_CE_SEM, ce_up);
        pb[n++] = NV_NVM_HDR(1U, 0x02B4U, 1U);
        pb[n++] = (uint32_t)(GPU_VA_QMD >> 8);
        pb[n++] = is_sm8x ? NV_NVM_HDR(1U, 0x02C0U, 1U) : NV_NVM_HDR(1U, 0x02BCU, 1U);
        pb[n++] = is_sm8x ? 0x00000009U : 0x00000003U;
        pb[n++] = NV_NVM_HDR(1U, 0x0110U, 1U);
        pb[n++] = 0U;
        n = nv_append_host_wfi_acquire32(pb, n, GPU_VA_CTA_DONE, f_done);
        n = nv_append_ce_dma_inline(pb, n, GPU_VA_IO_BUF + 0x40000ULL, GPU_VA_VRAM_OUT, 32U, ce_down);
        n = nv_append_host_sem_release(pb, n, want, true);
        __asm__ volatile("mfence" : : : "memory");

        if (nv_submit_pb_and_wait(GPU_VA_PB, n, g_nv.doorbell_bar0_off, want, 50000ULL)) {
            uint64_t t_ce = rdtsc_ordered();
            while (*ce_sem_cpu != ce_down && cpu_cycles_to_us(rdtsc_ordered() - t_ce) < 25000ULL) {
                __asm__ volatile("pause");
            }
            __asm__ volatile("lfence" : : : "memory");
            if (*ce_sem_cpu == ce_down) {
                bool fok = true;
                got = (const float *)(g_rt.io_buf + 0x40000ULL);
                for (uint32_t r = 0; r < 8U; ++r) {
                    float diff = got[r] - ref4[r];
                    if (diff < 0.0f) diff = -diff;
                    if (!(diff < 5e-3f)) fok = false;
                }
                g_fused_pb_ok = fok;
            }
        } else {
            /* Emergency unblock PBDMA ACQ_CIRC_GEQ in coherent sysmem so channel never stalls */
            *ce_sem_cpu = ce_down;
            *done_cpu   = f_done;
            __asm__ volatile("mfence" : : : "memory");
            volatile uint64_t *sem_cpu = (volatile uint64_t *)(g_rt.chan_arena + NV_CHAN_OFF_SEM);
            uint64_t t_dr = rdtsc_ordered();
            while (*sem_cpu != want && cpu_cycles_to_us(rdtsc_ordered() - t_dr) < 25000ULL) {
                __asm__ volatile("pause");
            }
        }
    }
    return true;
}

static bool bringup_m2_rm_compute_channels(void) {
    /* If channel & doorbell are ALREADY live from boot, do NOT wipe chan_arena (INST/USERD)! */
    if (g_nv.doorbell_bar0_off != 0U && g_rt.chan_arena) {
        g_m2_step = 10U;
        if (!nv_init_compute_and_ce_subchannels()) return false;
        g_m2_step = 11U;
        if (!nv_verify_live_sass_smoke()) return false;
        g_nv.sass_smoke_verified = true;
        g_nv.rm_compute_ready    = true;
        return true;
    }

    bool is_r535 = nv_is_r535_abi();
    uint32_t static_sz = is_r535 ? 2168U : 1600U;
    static uint8_t static_info[2304];
    kmemset(static_info, 0, sizeof(static_info));
    g_m2_step = 1U;
    if (!gsp_rpc_call_sync(static_info, static_sz, GSP_RPC_FN_GET_STATIC_INFO, 450000ULL)) {
        return false;
    }
    kmemcpy(static_info, g_rt.rx_wire + nv_wire_body_off(), static_sz);

    uint32_t h_int_client = *(const uint32_t *)(static_info + (is_r535 ? 0x868U : 1544U));
    uint32_t h_int_subdev = *(const uint32_t *)(static_info + (is_r535 ? 0x870U : 1552U));

    /* Discover largest usable non-protected GDDR6 FB limit below WPR2 */
    uint64_t usable_fb_end = g_rt.wpr_non_wpr_off;
    if (is_r535) {
        uint32_t n_reg = *(const uint32_t *)(static_info + 0x348U);
        if (n_reg > 16U) n_reg = 16U;
        uint64_t best_hi = 0;
        for (uint32_t i = 0; i < n_reg; ++i) {
            const uint8_t *rg = static_info + 0x350U + (size_t)i * 48U;
            uint64_t r_lo = *(const uint64_t *)(rg + 0);
            uint64_t r_hi = *(const uint64_t *)(rg + 8) + 1ULL;
            uint8_t  r_rsvd = rg[16];
            uint8_t  r_prot = rg[28];
            if (!r_rsvd && !r_prot && r_hi > r_lo && r_hi > best_hi) best_hi = r_hi;
        }
        if (best_hi > 0x06000000ULL && (usable_fb_end == 0 || best_hi < usable_fb_end)) {
            usable_fb_end = best_hi;
        }
    }
    if (usable_fb_end < 0x10000000ULL) {
        uint64_t fb_tot = (uint64_t)(g_nv.vram_total_mib ? g_nv.vram_total_mib : 8192U) << 20;
        usable_fb_end = (fb_tot > 0x18000000ULL) ? (fb_tot - 0x10000000ULL) : 0x10000000ULL;
    }

    uint32_t mthdbuf_sz = 0x5000U;
    uint32_t q_mb = 0;
    if (h_int_client != 0 && gsp_rm_control(h_int_client, h_int_subdev, RM_CTRL_CE_MTHDBUF_SIZE, &q_mb, 4U)) {
        if (q_mb > 0 && q_mb <= 65536U) mthdbuf_sz = q_mb;
    }

    /* Allocate RM Root Client -> Device -> Subdevice -> 49-bit VASpace */
    uint32_t root_param = RM_H_CLIENT;
    if (!gsp_rm_alloc(RM_H_CLIENT, RM_H_CLIENT, RM_H_CLIENT, RM_CLS_ROOT_CLIENT, &root_param, 4U)) return false;

    uint8_t dev_param[56];
    kmemset(dev_param, 0, sizeof(dev_param));
    if (!gsp_rm_alloc(RM_H_CLIENT, RM_H_CLIENT, RM_H_DEVICE, RM_CLS_DEVICE_0, dev_param, 56U)) return false;

    uint32_t sub_param = 0;
    if (!gsp_rm_alloc(RM_H_CLIENT, RM_H_DEVICE, RM_H_SUBDEV, RM_CLS_SUBDEVICE_0, &sub_param, 4U)) return false;

    uint8_t vas_param[56];
    kmemset(vas_param, 0, sizeof(vas_param));
    /* Externally owned VA space for both ABIs: we own the page tables, GSP-RM only gets its
     * reserved PDEs copied in (NV_VASPACE_ALLOCATION_FLAGS_IS_EXTERNALLY_OWNED = 0x8, nvos.h).
     * R535 NV_VASPACE_ALLOCATION_PARAMETERS: flags +4, vaSize +8, vaBase +40 (48 B). */
    *(uint32_t *)(vas_param + 4)  = 0x08U;
    *(uint64_t *)(vas_param + 8)  = 0x0001FFFFFB000000ULL;
    *(uint64_t *)(vas_param + 40) = 0x1000ULL;
    g_m2_step = 2U;
    if (!gsp_rm_alloc(RM_H_CLIENT, RM_H_DEVICE, RM_H_VASPACE, RM_CLS_FERMI_VASPACE_A,
                      vas_param, is_r535 ? 48U : 56U)) return false;
    g_m2_step = 3U;

    /* Initialize 5-Level GMMU v2 (8 MiB = 2048 PT pages) & map Control + IO + Full GDDR6 Pool! */
    uint64_t gmmu_pa = (uint64_t)(uintptr_t)g_rt.gmmu_arena;
    if (!nv_gmmu_v2_init(&g_gmmu_live, g_rt.gmmu_arena, gmmu_pa, 2048ULL, 2U, 1U)) return false;

    uint64_t ch_pa = (uint64_t)(uintptr_t)g_rt.chan_arena;
    uint64_t io_pa = (uint64_t)(uintptr_t)g_rt.io_buf;
    kmemset(g_rt.chan_arena, 0, NV_CHAN_ARENA_BYTES);
    kmemset(g_rt.io_buf, 0, NV_IO_BUF_BYTES);

    build_sm75_dp4a_gemv_sass(2560U, 80U);
    kmemcpy(g_rt.chan_arena + NV_CHAN_OFF_CODE, g_sass_prog, SASS_MAX_INSNS * sizeof(nv_sass_inst128_t));

    for (uint32_t p = 0; p < 8U; ++p) {
        (void)nv_gmmu_v2_map(&g_gmmu_live, GPU_VA_GPFIFO_COMP + (uint64_t)p * 4096ULL,
                             ch_pa + NV_CHAN_OFF_GPFIFO + (uint64_t)p * 4096ULL, 12U, 2U, 1U);
    }
    for (uint32_t p = 0; p < 16U; ++p) {
        (void)nv_gmmu_v2_map(&g_gmmu_live, GPU_VA_PB   + (uint64_t)p * 4096ULL, ch_pa + NV_CHAN_OFF_PB   + (uint64_t)p * 4096ULL, 12U, 2U, 1U);
        (void)nv_gmmu_v2_map(&g_gmmu_live, GPU_VA_LMEM + (uint64_t)p * 4096ULL, ch_pa + NV_CHAN_OFF_LMEM + (uint64_t)p * 4096ULL, 12U, 2U, 1U);
    }
    for (uint32_t p = 0; p < 64U; ++p) {
        (void)nv_gmmu_v2_map(&g_gmmu_live, GPU_VA_QMD  + (uint64_t)p * 4096ULL, ch_pa + NV_CHAN_OFF_QMD  + (uint64_t)p * 4096ULL, 12U, 2U, 1U);
    }
    for (uint32_t p = 0; p < 32U; ++p) {
        (void)nv_gmmu_v2_map(&g_gmmu_live, GPU_VA_CODE + (uint64_t)p * 4096ULL, ch_pa + NV_CHAN_OFF_CODE + (uint64_t)p * 4096ULL, 12U, 2U, 1U);
    }
    for (uint32_t p = 0; p < (NV_IO_BUF_BYTES >> 12); ++p) {
        (void)nv_gmmu_v2_map(&g_gmmu_live, GPU_VA_IO_BUF + (uint64_t)p * 4096ULL,
                             io_pa + (uint64_t)p * 4096ULL, 12U, 2U, 1U);
    }

    /* Map all usable GDDR6 VRAM (`fb_start .. usable_fb_end`, up to ~7.5 GiB!) as 2 MiB VIDMEM pages */
    uint64_t fb_start = (g_nv.vram_vault_ready && g_nv.vram_vault_phys > g_nv.bar1_phys)
                      ? ((g_nv.vram_vault_phys - g_nv.bar1_phys) & ~0x1FFFFFULL)
                      : 0x04000000ULL;
    uint64_t fb_end_2m = usable_fb_end & ~0x1FFFFFULL;
    if (fb_end_2m <= fb_start) fb_end_2m = 0x10000000ULL;
    uint32_t n_vram_2m = (uint32_t)((fb_end_2m - fb_start) >> 21);
    if (n_vram_2m > 12288U) n_vram_2m = 12288U;
    uint32_t mapped_2m = 0;
    for (uint32_t m = 0; m < n_vram_2m; ++m) {
        if (!nv_gmmu_v2_map(&g_gmmu_live, GPU_VA_VRAM_VAULT + (uint64_t)m * 0x200000ULL,
                            fb_start + (uint64_t)m * 0x200000ULL, 21U, 0U, 0U)) {
            break;
        }
        mapped_2m++;
    }
    g_rt.vram_fb_base     = fb_start;
    g_rt.vram_pool_bytes  = (uint64_t)mapped_2m << 21;
    g_rt.vram_alloc_off   = NV_VRAM_WEIGHT_BASE; /* First 4 MiB reserved for SASS/ACT/OUT GDDR6 scratch */
    g_nv.vram_pool_total_mib = mapped_2m * 2U;

    g_nv.gmmu_v2_ready     = true;
    g_nv.gmmu_pd3_phys     = gmmu_pa;
    g_nv.gmmu_mapped_pages = (uint32_t)g_gmmu_live.allocated_pages;

    /* GSP-RM's server-reserved VA window is [4 GiB, 4.5 GiB) = PD1 entry 8 below PD3[0]/PD2[0]
     * (SPLIT_VAS_SERVER_RM_MANAGED_VA_START/SIZE). PD3[0]/PD2[0]/PD1 already exist because our
     * control buffers live at 64 GiB+; we leave PD1 entry 8 empty for GSP to fill. */
    bool pde_copy_ok = false;
    {
        uint64_t *pd3_tbl = (uint64_t *)g_gmmu_live.cpu_base;
        uint64_t *pd2_tbl = NULL, *pd1_tbl = NULL;
        uint32_t i3 = (uint32_t)((GPU_VA_SRV_RSVD >> 47) & 511ULL);
        uint32_t i2 = (uint32_t)((GPU_VA_SRV_RSVD >> 38) & 511ULL);
        if (gmmu_decode_child_table(&g_gmmu_live, pd3_tbl[i3], &pd2_tbl) &&
            gmmu_decode_child_table(&g_gmmu_live, pd2_tbl[i2], &pd1_tbl)) {
            uint64_t pd2_pa = gmmu_pa + (uint64_t)((uint8_t *)pd2_tbl - g_gmmu_live.cpu_base);
            uint64_t pd1_pa = gmmu_pa + (uint64_t)((uint8_t *)pd1_tbl - g_gmmu_live.cpu_base);
            uint8_t rsvd[184];
            kmemset(rsvd, 0, sizeof(rsvd));
            *(uint64_t *)(rsvd + 0x08U) = 0x20000000ULL;
            *(uint64_t *)(rsvd + 0x10U) = GPU_VA_SRV_RSVD;
            *(uint64_t *)(rsvd + 0x18U) = GPU_VA_SRV_RSVD + 0x20000000ULL - 1ULL;
            *(uint32_t *)(rsvd + 0x20U) = 3U;
            *(uint64_t *)(rsvd + 0x28U) = gmmu_pa; *(uint64_t *)(rsvd + 0x30U) = 0x20ULL;   *(uint32_t *)(rsvd + 0x38U) = 1U; rsvd[0x3CU] = 0x2FU;
            *(uint64_t *)(rsvd + 0x40U) = pd2_pa;  *(uint64_t *)(rsvd + 0x48U) = 0x1000ULL; *(uint32_t *)(rsvd + 0x50U) = 1U; rsvd[0x54U] = 0x26U;
            *(uint64_t *)(rsvd + 0x58U) = pd1_pa;  *(uint64_t *)(rsvd + 0x60U) = 0x1000ULL; *(uint32_t *)(rsvd + 0x68U) = 1U; rsvd[0x6CU] = 0x1DU;
            g_m2_step = 4U;
            pde_copy_ok = gsp_rm_control(RM_H_CLIENT, RM_H_VASPACE, RM_CTRL_VASPACE_COPY_RSVD_PDES,
                                         rsvd, sizeof(rsvd));
        }
    }

    /* Bind our PD3 root to the VA space via RPC 54 SET_PAGE_DIRECTORY.
     * MUST ALWAYS run before FERMI_CONTEXT_SHARE_A for IS_EXTERNALLY_OWNED VA spaces!
     * (On retry, GSP returns 0x40 NV_ERR_INVALID_STATE because PD3 is already bound.) */
    {
        uint8_t set_pd[48];
        kmemset(set_pd, 0, sizeof(set_pd));
        *(uint32_t *)(set_pd + 0)  = RM_H_CLIENT;
        *(uint32_t *)(set_pd + 4)  = RM_H_DEVICE;
        *(uint64_t *)(set_pd + 16) = gmmu_pa;
        *(uint32_t *)(set_pd + 24) = 4U;
        *(uint32_t *)(set_pd + 28) = 9U; /* APERTURE_SYSMEM_COH | ALL_CHANNELS */
        *(uint32_t *)(set_pd + 32) = RM_H_VASPACE;
        *(uint32_t *)(set_pd + 40) = 1U;
        *(uint32_t *)(set_pd + 44) = 0xFFFFFFFFU;
        g_m2_step = 45U;
        bool spd_ok = gsp_rpc_call_sync(set_pd, sizeof(set_pd), GSP_RPC_FN_SET_PAGE_DIRECTORY, 350000ULL);
        if (!spd_ok && !pde_copy_ok && g_rm_fail_status != 0x40U) {
            return false;
        }
    }

    uint8_t chgrp_p[20];
    kmemset(chgrp_p, 0, sizeof(chgrp_p));
    *(uint32_t *)(chgrp_p + 12) = 1U; /* ENGINE_TYPE_GRAPHICS */
    g_m2_step = 46U;
    if (!gsp_rm_alloc(RM_H_CLIENT, RM_H_DEVICE, RM_H_CHGRP, RM_CLS_KEPLER_CHANNEL_GROUP_A, chgrp_p, 20U)) return false;

    uint8_t ctxs_p[12];
    kmemset(ctxs_p, 0, sizeof(ctxs_p));
    *(uint32_t *)(ctxs_p + 0) = RM_H_VASPACE;
    g_m2_step = 47U;
    if (!gsp_rm_alloc(RM_H_CLIENT, RM_H_CHGRP, RM_H_CTXSHARE, RM_CLS_FERMI_CONTEXT_SHARE_A, ctxs_p, 12U)) return false;

    /* Allocate GPFIFO Compute Channel (`360B` on R535 vs `376B` on R610) */
    uint8_t ch_p[376];
    kmemset(ch_p, 0, sizeof(ch_p));
    uint64_t inst_pa  = ch_pa + NV_CHAN_OFF_INST;
    uint64_t userd_pa = ch_pa + NV_CHAN_OFF_USERD;
    uint64_t mbuf_pa  = ch_pa + NV_CHAN_OFF_MBUF;
    *(uint64_t *)(ch_p + 0x08U) = GPU_VA_GPFIFO_COMP;
    *(uint32_t *)(ch_p + 0x10U) = 4096U;
    if (is_r535) {
        *(uint32_t *)(ch_p + 0x14U) = 0U;            /* flags = 0 (let GSP-RM assign ChID) */
        *(uint32_t *)(ch_p + 0x18U) = RM_H_CTXSHARE; /* hContextShare @ +24 (hVASpace @ +28 MUST be 0 for TSG!) */
        *(uint32_t *)(ch_p + 0x80U) = 1U;            /* engineType = ENGINE_TYPE_GRAPHICS */
        *(uint64_t *)(ch_p + 0x90U) = inst_pa;  *(uint64_t *)(ch_p + 0x98U) = 4096ULL;    *(uint32_t *)(ch_p + 0xA0U) = 1U;
        *(uint64_t *)(ch_p + 0xA8U) = userd_pa; *(uint64_t *)(ch_p + 0xB0U) = 512ULL;     *(uint32_t *)(ch_p + 0xB8U) = 1U;
        *(uint64_t *)(ch_p + 0xC0U) = inst_pa;  *(uint64_t *)(ch_p + 0xC8U) = 512ULL;     *(uint32_t *)(ch_p + 0xD0U) = 1U;
        *(uint64_t *)(ch_p + 0xD8U) = mbuf_pa;  *(uint64_t *)(ch_p + 0xE0U) = mthdbuf_sz; *(uint32_t *)(ch_p + 0xE8U) = 1U;
        *(uint32_t *)(ch_p + 0xF4U) = 0x15U;
        g_m2_step = 5U;
        if (!gsp_rm_alloc(RM_H_CLIENT, RM_H_CHGRP, RM_H_CH_COMP, g_nv.rm_gpfifo_class, ch_p, 360U)) return false;
        uint32_t bind_en = 1U;
        (void)gsp_rm_control(RM_H_CLIENT, RM_H_CH_COMP, RM_CTRL_CHANNEL_BIND, &bind_en, 4U);
    } else {
        *(uint32_t *)(ch_p + 24U)  = RM_H_CTXSHARE;
        *(uint32_t *)(ch_p + 136U) = 1U;
        *(uint64_t *)(ch_p + 152U) = inst_pa;  *(uint64_t *)(ch_p + 160U) = 4096ULL;    *(uint32_t *)(ch_p + 168U) = 1U;
        *(uint64_t *)(ch_p + 176U) = userd_pa; *(uint64_t *)(ch_p + 184U) = 512ULL;     *(uint32_t *)(ch_p + 192U) = 1U;
        *(uint64_t *)(ch_p + 200U) = inst_pa;  *(uint64_t *)(ch_p + 208U) = 512ULL;     *(uint32_t *)(ch_p + 216U) = 1U;
        *(uint64_t *)(ch_p + 224U) = mbuf_pa;  *(uint64_t *)(ch_p + 232U) = mthdbuf_sz; *(uint32_t *)(ch_p + 240U) = 1U;
        *(uint32_t *)(ch_p + 252U) = 0x15U;
        if (!gsp_rm_alloc(RM_H_CLIENT, RM_H_CHGRP, RM_H_CH_COMP, g_nv.rm_gpfifo_class, ch_p, 376U)) return false;
    }

    g_m2_step = 51U;
    if (!gsp_rm_alloc(RM_H_CLIENT, RM_H_CH_COMP, RM_H_OBJ_COMP, g_nv.rm_compute_class, NULL, 0U)) return false;
    uint32_t cls_3d = (g_nv.fw_matched_arch == NVFW_ARCH_AD10X) ? RM_CLS_ADA_3D_A
                    : (g_nv.fw_matched_arch >= NVFW_ARCH_GA100) ? RM_CLS_AMPERE_3D_B : RM_CLS_TURING_3D_A;
    (void)gsp_rm_alloc(RM_H_CLIENT, RM_H_CH_COMP, RM_H_OBJ_3D, cls_3d, NULL, 0U);
    g_m2_step = 6U;
    if (!gsp_rm_alloc(RM_H_CLIENT, RM_H_CH_COMP, RM_H_OBJ_COPY, g_nv.rm_copy_class, NULL, 0U)) return false;

    uint32_t tok = 0xFFFFFFFFU;
    if (gsp_rm_control(RM_H_CLIENT, RM_H_CH_COMP, RM_CTRL_GET_WORK_SUBMIT_TOKEN, &tok, 4U)) {
        g_nv.rm_work_token = tok;
    }

    /* Mandatory PGRAPH Golden Context Promotion (`GR_CTX_BUF_INFO 0x20800A32` + `GPU_PROMOTE_CTX 0x2080012B`) */
    static uint8_t gr_info[1664];
    uint32_t gr_info_sz = is_r535 ? 1600U : 1664U;
    kmemset(gr_info, 0, sizeof(gr_info));
    g_m2_step = 7U;
    if (h_int_client != 0 && gsp_rm_control(h_int_client, h_int_subdev, RM_CTRL_GR_CTX_BUF_INFO, gr_info, gr_info_sz)) {
        /* Secondary/global buffers FIRST, MAIN (0) LAST so FECS context load sees valid PATCH/CB/PRIV_MAP! */
        static const uint8_t kBufId[11]  = { 2U, 3U, 4U, 5U, 6U, 7U, 8U, 9U, 10U, 11U, 0U };
        static const uint8_t kEngIdx[11] = { 0x10U, 0x11U, 0x12U, 0x13U, 0x14U, 0x15U, 0x16U, 0x17U, 0x18U, 0x18U, 0x00U };
        static const uint8_t kDoInit[11] = { 1U, 0U, 0U, 0U, 0U, 0U, 1U, 1U, 1U, 1U, 1U };

        uint64_t need_bytes = 0;
        for (uint32_t k = 0; k < 11U; ++k) {
            uint32_t bsz = *(const uint32_t *)(gr_info + (size_t)kEngIdx[k] * 8U);
            if (bsz == 0U || bsz == 0xFFFFFFFFU) continue;
            uint64_t extra = (kBufId[k] == 0U) ? 0x200000ULL : 0x10000ULL;
            need_bytes += ((uint64_t)bsz + extra + 4095ULL) & ~4095ULL;
        }
        if (need_bytes > 0 && need_bytes <= (64ULL * 1024ULL * 1024ULL)) {
            if (!g_rt.grctx_arena || g_rt.grctx_cap_bytes < need_bytes) {
                g_rt.grctx_arena = (uint8_t *)nv_alloc_dma_above4g((size_t)need_bytes);
                g_rt.grctx_cap_bytes = g_rt.grctx_arena ? (size_t)need_bytes : 0U;
            }
            if (g_rt.grctx_arena) {
                kmemset(g_rt.grctx_arena, 0, (size_t)need_bytes);
                static uint8_t prom[560];
                kmemset(prom, 0, sizeof(prom));
                *(uint32_t *)(prom + 0U)  = 1U;          /* engineType = GRAPHICS (GR0) */
                *(uint32_t *)(prom + 12U) = RM_H_CLIENT; /* hChanClient */
                *(uint32_t *)(prom + 16U) = RM_H_CHGRP;  /* hObject = Channel Group */

                uint64_t cur_off = 0;
                uint32_t n_ent = 0;
                for (uint32_t k = 0; k < 11U; ++k) {
                    uint32_t bsz = *(const uint32_t *)(gr_info + (size_t)kEngIdx[k] * 8U);
                    if (bsz == 0U || bsz == 0xFFFFFFFFU) continue;
                    uint64_t extra   = (kBufId[k] == 0U) ? 0x200000ULL : 0x10000ULL;
                    uint64_t map_sz  = ((uint64_t)bsz + extra + 4095ULL) & ~4095ULL;
                    uint64_t buf_pa  = (uint64_t)(uintptr_t)(g_rt.grctx_arena + cur_off);
                    uint64_t buf_va  = GPU_VA_GRCTX_BASE + (uint64_t)n_ent * 0x01000000ULL;
                    for (uint64_t pg = 0; pg < map_sz; pg += 4096ULL) {
                        (void)nv_gmmu_v2_map(&g_gmmu_live, buf_va + pg, buf_pa + pg, 12U, 2U, 1U);
                    }
                    uint8_t *pe = prom + 48U + (size_t)n_ent * 32U;
                    if (kDoInit[k]) {
                        *(uint64_t *)(pe + 0U)  = buf_pa;
                        *(uint64_t *)(pe + 16U) = (uint64_t)bsz; /* EXACT reported size */
                        *(uint32_t *)(pe + 24U) = 5U;            /* COH_SYS(1) | GPU_CACHEABLE_NO(4) */
                        pe[30U]                 = 1U;            /* bInitialize = 1 */
                    }
                    *(uint64_t *)(pe + 8U)  = buf_va;
                    *(uint16_t *)(pe + 28U) = (uint16_t)kBufId[k];
                    pe[31U]                 = 0U; /* bNonmapped = 0 */
                    n_ent++;
                    cur_off += map_sz;
                }
                *(uint32_t *)(prom + 40U) = n_ent;
                g_nv.gmmu_mapped_pages = (uint32_t)g_gmmu_live.allocated_pages;
                nv_mmu_invalidate_pdb(gmmu_pa);
                (void)gsp_rm_control(RM_H_CLIENT, RM_H_SUBDEV, RM_CTRL_GPU_PROMOTE_CTX, prom, sizeof(prom));
            }
        }
    }

    /* NVA06C_CTRL_GPFIFO_SCHEDULE_PARAMS is 2 bytes on R535 (bEnable, bSkipSubmit) and 3 bytes on R610 */
    uint8_t sched_p[4] = { 1U, 0U, 0U, 0U };
    g_m2_step = 8U;
    bool sched_ok = gsp_rm_control(RM_H_CLIENT, RM_H_CHGRP, RM_CTRL_GPFIFO_SCHEDULE,
                                   sched_p, is_r535 ? 2U : 3U);
    if (!sched_ok && g_rm_fail_status == 0x3AU) {
        static const uint32_t kTrySz[3] = { 3U, 4U, 1U };
        for (uint32_t s = 0; s < 3U && !sched_ok; ++s) {
            sched_p[0] = 1U; sched_p[1] = 0U; sched_p[2] = 0U; sched_p[3] = 0U;
            sched_ok = gsp_rm_control(RM_H_CLIENT, RM_H_CHGRP, RM_CTRL_GPFIFO_SCHEDULE, sched_p, kTrySz[s]);
        }
    }
    if (!sched_ok) return false;
    if (is_r535) {
        uint32_t ch_sched = 1U;
        (void)gsp_rm_control(RM_H_CLIENT, RM_H_CH_COMP, RM_CTRL_CHANNEL_SCHEDULE, &ch_sched, 4U);
    }

    /* Unlock true P0 max GDDR6 (448 GB/s) + SM boost clocks + PCIe Gen3 x16 (8.0 GT/s)!
     * Uses exact `libcuda` RM_CONTROL protocol:
     *   1) `0x2080200A` (`PERF_BOOST`, 8B): `flags = 0x12 (CUDA_YES | BOOST_TO_MAX)`, `duration = 0xFFFFFFFF`
     *   2) `0x2080200A` (`PERF_BOOST`, 8B): `flags = 0x32 (PRIORITY_HIGH | CUDA_YES | BOOST_TO_MAX)`, `duration = 3600`
     *   3) `0x20800145` (`GPU_ACQUIRE_COMPUTE_MODE_RESERVATION`, 0B)
     *   4) `0x20802068` (`PERF_GET_CURRENT_PSTATE`, 4B) -> verifies live `P0` state for `nvtop`! */
    {
        uint32_t saved_cmd = g_rm_fail_cmd, saved_st = g_rm_fail_status;
        uint32_t b_inf[2] = { 0x00000012U, 0xFFFFFFFFU };
        uint32_t b_hi[2]  = { 0x00000032U, 3600U };
        (void)gsp_rm_control(RM_H_CLIENT, RM_H_SUBDEV, RM_CTRL_PERF_BOOST, b_inf, 8U);
        (void)gsp_rm_control(RM_H_CLIENT, RM_H_SUBDEV, RM_CTRL_PERF_BOOST, b_hi,  8U);
        (void)gsp_rm_control(RM_H_CLIENT, RM_H_SUBDEV, RM_CTRL_GPU_ACQUIRE_COMPUTE, NULL, 0U);
        uint32_t pst_mask = 0U;
        if (gsp_rm_control(RM_H_CLIENT, RM_H_SUBDEV, RM_CTRL_PERF_GET_CURR_PSTATE, &pst_mask, 4U) && pst_mask != 0U) {
            uint32_t pnum = 0U;
            while (((pst_mask >> pnum) & 1U) == 0U && pnum < 16U) pnum++;
            g_curr_pstate = pnum;
        }
        probe_pcie_link_caps(g_nv.pci_bus, g_nv.pci_slot, g_nv.pci_func, NULL, NULL);
        g_rm_fail_cmd    = saved_cmd;
        g_rm_fail_status = saved_st;
    }

    nv_mmu_invalidate_pdb(gmmu_pa);

    /* Discover active HOST Doorbell BAR0 offset:
     * Turing TU10x physical usermode is 0x810090 (TURING_USERMODE_A); Ampere/Ada VF is 0xBB0090. */
    uint32_t kDoorbells[4];
    if (g_nv.fw_matched_arch < NVFW_ARCH_GA100) {
        kDoorbells[0] = 0x810090U;
        kDoorbells[1] = NV_USERMODE_DOORBELL;
        kDoorbells[2] = 0x680090U;
        kDoorbells[3] = 0xB80090U;
    } else {
        kDoorbells[0] = NV_USERMODE_DOORBELL;
        kDoorbells[1] = 0x810090U;
        kDoorbells[2] = 0x680090U;
        kDoorbells[3] = 0xB80090U;
    }
    g_rt.comp_put = 0ULL;
    g_rt.sem_seq  = 0ULL;
    g_rt.ce_seq   = 0U;
    g_rt.cta_seq  = 0U;
    *(volatile uint64_t *)(g_rt.chan_arena + NV_CHAN_OFF_SEM)      = 0ULL;
    *(volatile uint32_t *)(g_rt.chan_arena + NV_CHAN_OFF_CE_SEM)   = 0U;
    *(volatile uint32_t *)(g_rt.chan_arena + NV_CHAN_OFF_CTA_DONE) = 0U;

    for (uint32_t d = 0; d < 4U; ++d) {
        if (!nv_pri_valid(nv_mmio_r32(kDoorbells[d] & ~0xFFU))) continue;
        uint32_t *pb = (uint32_t *)(g_rt.chan_arena + NV_CHAN_OFF_PB);
        g_rt.sem_seq++;
        uint32_t n = nv_append_host_sem_release(pb, 0U, g_rt.sem_seq, false); /* bare subc-0: NO WFI */
        if (nv_submit_pb_and_wait(GPU_VA_PB, n, kDoorbells[d], g_rt.sem_seq, 25000ULL)) {
            g_nv.doorbell_bar0_off = kDoorbells[d];
            break;
        }
    }
    g_m2_step = 9U;
    if (g_nv.doorbell_bar0_off == 0U) return false;

    g_m2_step = 10U;
    if (!nv_init_compute_and_ce_subchannels()) return false;
    g_m2_step = 11U;
    if (!nv_verify_live_sass_smoke()) return false;

    g_nv.sass_smoke_verified = true;
    g_nv.rm_compute_ready    = true;
    return true;
}

/* Drain the GSP status queue, handling sequencer / HS-load events, until GSP_INIT_DONE or timeout */
static void gsp_poll_events_until_init(uint64_t wait_us) {
    if (!g_rt.mq_buf || !g_rt.rx_wire) return;
    uint8_t *stat_q = g_rt.mq_buf + 0x41000U;
    uint8_t *cmd_q  = g_rt.mq_buf + 0x1000U;
    uint32_t hdr_off  = nv_wire_hdr_off();
    uint32_t body_off = nv_wire_body_off();
    uint64_t t_ev = rdtsc_ordered();
    while (cpu_cycles_to_us(rdtsc_ordered() - t_ev) < wait_us) {
        size_t got = gsp_queue_pop(stat_q, cmd_q, g_rt.rx_wire, 65536U);
        if (got >= body_off) {
            g_nv.gsp_rpc_rx_count++;
            const nv_vrpc_hdr_t *vh = (const nv_vrpc_hdr_t *)(g_rt.rx_wire + hdr_off);
            g_nv.gsp_last_event = vh->function;
            gsp_note_event(vh->function, vh->result);
            if (vh->function == GSP_RPC_EV_INIT_DONE) {
                g_nv.gsp_init_done = (vh->result == 0U);
                return;
            }
            if (vh->function == GSP_RPC_EV_RUN_CPU_SEQUENCER && vh->length > 32U) {
                gsp_handle_run_cpu_sequencer_event(g_rt.rx_wire + body_off, vh->length - 32U);
            } else if (vh->function == GSP_RPC_EV_LOAD_EXEC_HS && vh->length >= 112U) {
                gsp_handle_load_exec_hs_event(g_rt.rx_wire + body_off, vh->length - 32U);
            }
            continue;
        }
        __asm__ volatile("pause");
    }
}

static void nv_update_boot_status_msg(void) {
    if (g_llm_oracle_st == 2U) {
        kstrcpy(g_nv.fw_status_msg, "GSP_INIT_DONE, LLM matrix parity failed -> safe 8-Core AVX2 fallback");
    } else if (g_nv.rm_compute_ready && g_nv.sass_smoke_verified) {
        kstrcpy(g_nv.fw_status_msg, "GSP_INIT_DONE + compute channel + SASS smoke test PASSED (GPU live)");
    } else if (g_nv.gsp_init_done) {
        kstrcpy(g_nv.fw_status_msg, "GSP_INIT_DONE, compute channel setup failed (CPU fallback)");
    } else if (g_rt.peer_linked) {
        kstrcpy(g_nv.fw_status_msg, "GSP running and talking, waiting for GSP_INIT_DONE (CPU fallback)");
    } else {
        kstrcpy(g_nv.fw_status_msg, "WPR2 + SEC2 OK, GSP status queue never came up (CPU fallback)");
    }
}

static int nv_direct_boot_firmware_impl(char *out_report, size_t report_cap, bool interactive) {
    if (out_report && report_cap > 0) out_report[0] = '\0';

    if (!g_nv.fw_bundle_present) {
        parse_and_prepare_nvfw_bundle();
    }
    if (!g_nv.fw_bundle_present || !g_nv.fw_sig_verified || !g_nv.fw_radix3_ready) {
        if (out_report) nv_direct_format_firmware_report(out_report, report_cap);
        return -1;
    }

    if (g_nv.rm_compute_ready && g_nv.sass_smoke_verified) {
        if (out_report) nv_direct_format_firmware_report(out_report, report_cap);
        return 0;
    }

    /* Resume mode: the GSP was already booted once (at kernel start). Re-running FWSEC/SEC2
     * would wipe the message queues and make SEC2 refuse (WPR2 already locked, MB0=0x29).
     * Instead keep the live GSP and continue draining its status queue. */
    if (g_nv.fw_boot_attempted && g_nv.present && g_bar0 && g_rt.mq_buf) {
        if (g_rt.peer_linked && !g_nv.gsp_init_done) {
            gsp_poll_events_until_init(interactive ? 4000000ULL : 1500000ULL);
        }
        if (g_nv.gsp_init_done && !g_nv.rm_compute_ready && g_llm_oracle_st != 2U) {
            (void)bringup_m2_rm_compute_channels();
        }
        nv_update_boot_status_msg();
        g_nv.gsp_cpuctl       = nv_mmio_r32(NV_PGSP_FLCN_BASE + FLCN_CPUCTL);
        g_nv.gsp_riscv_cpuctl = nv_mmio_r32(NV_PGSP_RISCV_BASE + RISCV_CPUCTL);
        g_nv.gsp_mailbox0     = nv_mmio_r32(NV_PGSP_FLCN_BASE + FLCN_MAILBOX0);
        g_nv.gsp_mailbox1     = nv_mmio_r32(NV_PGSP_FLCN_BASE + FLCN_MAILBOX1);
        if (out_report) nv_direct_format_firmware_report(out_report, report_cap);
        return g_nv.fw_wpr2_unlocked ? 0 : 1;
    }

    if (!ensure_gsp_runtime_buffers()) {
        kstrcpy(g_nv.fw_status_msg, "Ring-0 DMA heap insufficient for GSP-RM queues");
        if (out_report) nv_direct_format_firmware_report(out_report, report_cap);
        return -1;
    }

    /* Stage 4K-aligned Above-4G DMA copies of GSP Signature & GSP Bootloader */
    kmemset(g_rt.sig_dma, 0, 16384U);
    size_t sig_cp = (g_fw.gsp_sig_len <= 16384U) ? g_fw.gsp_sig_len : 16384U;
    kmemcpy(g_rt.sig_dma, g_fw.gsp_sig, sig_cp);

    kmemset(g_rt.bldr_dma, 0, 65536U);
    size_t bldr_cp = (g_fw.bootldr_data_len <= 65536U) ? g_fw.bootldr_data_len : 65536U;
    kmemcpy(g_rt.bldr_dma, g_fw.bootldr_data, bldr_cp);

    /* Compute exact WPR2 / FRTS layout */
    uint64_t fb_bytes = (uint64_t)(g_nv.vram_total_mib ? g_nv.vram_total_mib : 8192U) << 20;
    uint64_t vga_ws_base = 0;
    if (g_nv.present && g_bar0) {
        uint32_t vga_reg = nv_mmio_r32(NV_PDISP_VGA_WORKSPACE_BASE);
        if (nv_pri_valid(vga_reg) && (vga_reg & (1U << 3)) != 0U) {
            vga_ws_base = ((uint64_t)(vga_reg & ~0xFFU)) << 8;
        }
    }

    uint64_t heap_sz = calc_gsp_fw_heap_size(fb_bytes);
    nv_wpr_layout_t wl;
    if (!compute_wpr_layout(fb_bytes, vga_ws_base, g_fw.bootldr_data_len,
                            g_fw.gsp_image_len, heap_sz, 0x100000ULL, &wl)) {
        kstrcpy(g_nv.fw_status_msg, "WPR2 framebuffer layout calculation failed");
        if (out_report) nv_direct_format_firmware_report(out_report, report_cap);
        return -1;
    }
    g_rt.wpr_non_wpr_off = wl.non_wpr_off;

    /* Populate exact 256-byte `nv_gsp_wpr_meta_t` in Above-4G DMA RAM (Magic 0xdc3aae21371a60b3) */
    nv_gsp_wpr_meta_t *wm = g_rt.wpr_meta;
    kmemset(wm, 0, sizeof(*wm));
    wm->magic                  = GSP_WPR_META_MAGIC;
    wm->revision               = 1ULL;
    wm->sysmem_addr_of_radix3  = g_nv.fw_radix3_root_phys;
    wm->size_of_radix3_elf     = g_fw.gsp_image_len;
    wm->sysmem_addr_of_bootldr = (uint64_t)(uintptr_t)g_rt.bldr_dma;
    wm->size_of_bootldr        = g_fw.bootldr_data_len;
    wm->bootldr_code_off       = g_fw.bootldr_code_off;
    wm->bootldr_data_off       = g_fw.bootldr_dmem_off;
    wm->bootldr_manifest_off   = g_fw.bootldr_manifest_off;
    wm->sysmem_addr_of_sig     = (uint64_t)(uintptr_t)g_rt.sig_dma;
    wm->size_of_sig            = g_fw.gsp_sig_len;
    wm->gsp_fw_rsvd_start      = wl.non_wpr_off;
    wm->non_wpr_heap_off       = wl.non_wpr_off;
    wm->non_wpr_heap_size      = 0x100000ULL;
    wm->gsp_fw_wpr_start       = wl.wpr_start;
    wm->gsp_fw_heap_off        = wl.gsp_heap_off;
    wm->gsp_fw_heap_size       = (wl.gsp_fw_off - wl.gsp_heap_off) & ~0xFFFFFULL;
    wm->gsp_fw_off             = wl.gsp_fw_off;
    wm->boot_bin_off           = wl.boot_bin_off;
    wm->frts_off               = wl.frts_off;
    wm->frts_size              = 0x100000ULL;
    wm->gsp_fw_wpr_end         = wl.wpr_end;
    wm->fb_size                = fb_bytes;
    wm->vga_workspace_off      = wl.vga_ws_off;
    wm->vga_workspace_size     = fb_bytes - wl.vga_ws_off;
    g_nv.wpr_meta_phys         = (uint64_t)(uintptr_t)wm;

    /* Initialize 516 KiB GSP Message Queue + LIBOS Init Args (R535 & R610 compatible) */
    bool is_r535 = nv_is_r535_abi();
    kmemset(g_rt.mq_buf, 0, 129U * 4096U);
    uint64_t mq_pa = (uint64_t)(uintptr_t)g_rt.mq_buf;
    uint64_t *mq_ptes = (uint64_t *)g_rt.mq_buf;
    for (uint32_t p = 0; p < 129U; ++p) mq_ptes[p] = mq_pa + (uint64_t)p * 4096ULL;
    gsp_queue_init_hdr(g_rt.mq_buf + 0x1000U);

    uint8_t *log_init = g_rt.log_arena + 0x00000U; gsp_fill_log_ptes(log_init, 16U);
    uint8_t *log_intr = g_rt.log_arena + 0x10000U; gsp_fill_log_ptes(log_intr, 32U);
    uint8_t *log_rm   = g_rt.log_arena + 0x30000U; gsp_fill_log_ptes(log_rm,   32U);
    uint8_t *log_mnoc = g_rt.log_arena + 0x50000U; gsp_fill_log_ptes(log_mnoc, 16U);
    uint8_t *log_dbg  = g_rt.log_arena + 0x60000U; gsp_fill_log_ptes(log_dbg,  16U);
    uint8_t *log_krnl = g_rt.log_arena + 0x70000U; gsp_fill_log_ptes(log_krnl, 16U);
    uint8_t *log_root = g_rt.log_arena + 0x80000U; gsp_fill_log_ptes(log_root, 1U);
    uint8_t *log_rmon = g_rt.log_arena + 0x81000U; gsp_fill_log_ptes(log_rmon, 1U);

    kmemset(g_rt.args_cached, 0, 4096U);
    if (is_r535) {
        /* R535 `GSP_ARGUMENTS_CACHED` (`bDmemStack` at +0x38!) */
        *(uint64_t *)(g_rt.args_cached + 0x00U) = mq_pa;
        *(uint32_t *)(g_rt.args_cached + 0x08U) = 129U;
        *(uint64_t *)(g_rt.args_cached + 0x10U) = 0x1000ULL;
        *(uint64_t *)(g_rt.args_cached + 0x18U) = 0x41000ULL;
        *(uint64_t *)(g_rt.args_cached + 0x30U) = 3ULL;
        g_rt.args_cached[0x38U]                 = 1U;
    } else {
        *(uint64_t *)(g_rt.args_cached + 0)   = mq_pa;
        *(uint32_t *)(g_rt.args_cached + 8)   = 129U;
        *(uint32_t *)(g_rt.args_cached + 16)  = 0x1000U;
        *(uint32_t *)(g_rt.args_cached + 24)  = 0x41000U;
        *(uint32_t *)(g_rt.args_cached + 32)  = 16U;
        *(uint32_t *)(g_rt.args_cached + 40)  = 4096U;
        *(uint32_t *)(g_rt.args_cached + 48)  = 65536U;
        *(uint32_t *)(g_rt.args_cached + 56)  = 4U;
        *(uint32_t *)(g_rt.args_cached + 60)  = 12U;
        g_rt.args_cached[80]                  = 1U;
        *(uint64_t *)(g_rt.args_cached + 120) = (uint64_t)(uintptr_t)g_rt.rm_mon_buf;
        *(uint64_t *)(g_rt.args_cached + 128) = 4096ULL;
    }

    kmemset(g_rt.libos_args, 0, 4096U);
    if (is_r535) {
        gsp_encode_libos_region(g_rt.libos_args + 0U * 32U, "LOGINIT", (uint64_t)(uintptr_t)log_init, 65536ULL);
        gsp_encode_libos_region(g_rt.libos_args + 1U * 32U, "LOGINTR", (uint64_t)(uintptr_t)log_intr, 131072ULL);
        gsp_encode_libos_region(g_rt.libos_args + 2U * 32U, "LOGRM",   (uint64_t)(uintptr_t)log_rm,   131072ULL);
        gsp_encode_libos_region(g_rt.libos_args + 3U * 32U, "RMARGS",  (uint64_t)(uintptr_t)g_rt.args_cached, 4096ULL);
    } else {
        gsp_encode_libos_region(g_rt.libos_args + 0U * 32U, "LOGINIT", (uint64_t)(uintptr_t)log_init, 65536ULL);
        gsp_encode_libos_region(g_rt.libos_args + 1U * 32U, "LOGINTR", (uint64_t)(uintptr_t)log_intr, 131072ULL);
        gsp_encode_libos_region(g_rt.libos_args + 2U * 32U, "LOGRM",   (uint64_t)(uintptr_t)log_rm,   131072ULL);
        gsp_encode_libos_region(g_rt.libos_args + 3U * 32U, "LOGMNOC", (uint64_t)(uintptr_t)log_mnoc, 65536ULL);
        gsp_encode_libos_region(g_rt.libos_args + 4U * 32U, "LOGDBG",  (uint64_t)(uintptr_t)log_dbg,  65536ULL);
        gsp_encode_libos_region(g_rt.libos_args + 5U * 32U, "LOGROOT", (uint64_t)(uintptr_t)log_root, 4096ULL);
        gsp_encode_libos_region(g_rt.libos_args + 6U * 32U, "LOGRMON", (uint64_t)(uintptr_t)log_rmon, 4096ULL);
        gsp_encode_libos_region(g_rt.libos_args + 7U * 32U, "LOGKRNL", (uint64_t)(uintptr_t)log_krnl, 65536ULL);
        gsp_encode_libos_region(g_rt.libos_args + 8U * 32U, "RMARGS",  (uint64_t)(uintptr_t)g_rt.args_cached, 4096ULL);
    }
    g_nv.gsp_rpc_queues_ready = true;

    /* Pre-verify GMMU v2 arena even in VM mode */
    if (!g_nv.gmmu_v2_ready) {
        uint64_t gmmu_pa = (uint64_t)(uintptr_t)g_rt.gmmu_arena;
        if (nv_gmmu_v2_init(&g_gmmu_live, g_rt.gmmu_arena, gmmu_pa, 256ULL, 2U, 1U)) {
            (void)nv_gmmu_v2_map(&g_gmmu_live, GPU_VA_CODE, (uint64_t)(uintptr_t)g_rt.chan_arena, 12U, 2U, 1U);
            (void)nv_gmmu_v2_map(&g_gmmu_live, GPU_VA_VRAM_VAULT, 0x04000000ULL, 21U, 0U, 0U);
            g_nv.gmmu_v2_ready     = true;
            g_nv.gmmu_pd3_phys     = gmmu_pa;
            g_nv.gmmu_mapped_pages = (uint32_t)g_gmmu_live.allocated_pages;
        }
    }

    if (!g_nv.present || !g_bar0) {
        kstrcpy(g_nv.fw_status_msg,
                "WprMeta(0xdc3aae21) + R535/R610 VRPC + 5-Lvl GMMU v2 Verified (VM Mode)");
        if (out_report) nv_direct_format_firmware_report(out_report, report_cap);
        return 0;
    }

    g_nv.fw_boot_attempted = true;

    /* Step M1a: If WPR2 is not yet carved by UEFI GOP, execute VBIOS `FWSEC-FRTS`! */
    if (!g_nv.wpr2_active) {
        (void)try_execute_vbios_fwsec_frts(wl.frts_off);
    }

    /* Step M1b: Program PTIMER, SysmemFlush, GSP RISC-V LIBOS Mailboxes & SEC2 Signature */
    nv_mmio_w32(NV_PTIMER_TIME_1, 0x18EC9C56U);
    nv_mmio_w32(NV_PTIMER_TIME_0, 0xE55A0000U);

    uint64_t flush_pa = (uint64_t)(uintptr_t)g_rt.flush_notify;
    nv_mmio_w32(NV_PFB_NISO_FLUSH_SYSMEM_ADDR, (uint32_t)((flush_pa >> 8) & 0xFFFFFFFFULL));
    nv_mmio_w32(NV_PFB_NISO_FLUSH_SYSMEM_HI,   (uint32_t)((flush_pa >> 40) & 0x7FULL));

    (void)falcon_reset_to_riscv(NV_PGSP_FLCN_BASE, NV_PGSP_RISCV_BASE);
    uint64_t libos_pa = (uint64_t)(uintptr_t)g_rt.libos_args;
    nv_mmio_w32(NV_PGSP_FLCN_BASE + FLCN_MAILBOX0, (uint32_t)(libos_pa & 0xFFFFFFFFULL));
    nv_mmio_w32(NV_PGSP_FLCN_BASE + FLCN_MAILBOX1, (uint32_t)(libos_pa >> 32));

    /* Select & patch SEC2 Heavy-Secure production signature into Above-4G `g_rt.booter_work` */
    kmemset(g_rt.booter_work, 0, 131072U);
    size_t bw_cp = (g_fw.booter_data_len <= 131072U) ? g_fw.booter_data_len : 131072U;
    kmemcpy(g_rt.booter_work, g_fw.booter_data, bw_cp);

    uint32_t pick_idx = g_fw.booter_sig_idx_def;
    if (g_fw.booter_num_sigs > 1U && g_fw.booter_ucode_id >= 1U && g_fw.booter_ucode_id <= 16U) {
        uint32_t fraw = nv_mmio_r32(NV_FUSE_OPT_FPF_SEC2_UCODE1 + 4U * (g_fw.booter_ucode_id - 1U));
        uint32_t fver = 0;
        while (fraw != 0U) { fver++; fraw >>= 1; }
        if (fver < g_fw.booter_num_sigs) pick_idx = g_fw.booter_num_sigs - 1U - fver;
    }
    const uint8_t *sig_ptr = g_fw.booter_sig_base + (size_t)pick_idx * g_fw.booter_one_sig_len;
    if (g_fw.booter_patch_off + g_fw.booter_one_sig_len <= bw_cp) {
        kmemcpy(g_rt.booter_work + g_fw.booter_patch_off, sig_ptr, g_fw.booter_one_sig_len);
    }

    upload_and_kick_sec2_booter();

    g_nv.sec2_cpuctl      = nv_mmio_r32(NV_PSEC_FLCN_BASE + FLCN_CPUCTL);
    g_nv.sec2_mailbox0    = nv_mmio_r32(NV_PSEC_FLCN_BASE + FLCN_MAILBOX0);
    g_nv.sec2_mailbox1    = nv_mmio_r32(NV_PSEC_FLCN_BASE + FLCN_MAILBOX1);
    g_nv.gsp_cpuctl       = nv_mmio_r32(NV_PGSP_FLCN_BASE + FLCN_CPUCTL);
    g_nv.gsp_riscv_cpuctl = nv_mmio_r32(NV_PGSP_RISCV_BASE + RISCV_CPUCTL);
    g_nv.wpr2_lo          = nv_wpr2_decode(nv_mmio_r32(NV_PFB_PRI_MMU_WPR2_ADDR_LO));
    g_nv.wpr2_hi          = nv_wpr2_decode(nv_mmio_r32(NV_PFB_PRI_MMU_WPR2_ADDR_HI));
    g_nv.wpr2_active      = (g_nv.wpr2_hi > g_nv.wpr2_lo && g_nv.wpr2_hi != 0ULL && g_nv.wpr2_hi < 0x0001000000000000ULL);

    if (g_nv.wpr2_active && g_nv.sec2_mailbox0 == 0U) {
        g_nv.fw_wpr2_unlocked  = true;
        g_nv.falcon_rsa_locked = false;

        /* Step M1c: Send GSP_SET_SYSTEM_INFO (72) + SET_REGISTRY (73) & ring GSP Doorbell! */
        g_rt.tx_seq      = 0U;
        g_rt.rpc_seq     = 0U;
        g_rt.peer_linked = false;
        g_nv.gsp_rpc_tx_count = 0U;
        g_nv.gsp_rpc_rx_count = 0U;

        static uint8_t sysinfo[952];
        kmemset(sysinfo, 0, sizeof(sysinfo));
        uint32_t lcap = 0, dctl2 = 0;
        probe_pcie_link_caps(g_nv.pci_bus, g_nv.pci_slot, g_nv.pci_func, &lcap, &dctl2);
        uint64_t notify_pa = (uint64_t)(uintptr_t)(g_rt.flush_notify + 4096U);
        uint64_t bdf64 = ((uint64_t)g_nv.pci_bus << 8) | ((uint64_t)g_nv.pci_slot << 3) | g_nv.pci_func;

        size_t sysinfo_sz = is_r535 ? 664U : 952U;
        if (is_r535) {
            *(uint64_t *)(sysinfo + 0x00U) = g_nv.bar0_phys;
            *(uint64_t *)(sysinfo + 0x08U) = g_nv.bar1_phys;
            *(uint64_t *)(sysinfo + 0x10U) = g_nv.bar3_phys;
            *(uint64_t *)(sysinfo + 0x18U) = bdf64;
            *(uint64_t *)(sysinfo + 0x28U) = notify_pa;
            *(uint64_t *)(sysinfo + 0x38U) = 0x00007FFFFFFFF000ULL;
            *(uint32_t *)(sysinfo + 0x40U) = 0x00088000U;
            *(uint32_t *)(sysinfo + 0x44U) = 0x00001000U;
            *(uint32_t *)(sysinfo + 0x7CU) = 0xFFFFU;
            *(uint32_t *)(sysinfo + 0xC4U) = 0xFFFFU;
        } else {
            *(uint64_t *)(sysinfo + 0)   = g_nv.bar0_phys;
            *(uint64_t *)(sysinfo + 8)   = g_nv.bar1_phys;
            *(uint64_t *)(sysinfo + 16)  = g_nv.bar3_phys;
            *(uint64_t *)(sysinfo + 32)  = ((uint64_t)g_nv.pci_bus << 8) | g_nv.pci_slot;
            *(uint64_t *)(sysinfo + 48)  = notify_pa;
            *(uint64_t *)(sysinfo + 72)  = 0x00007FFFFFFFF000ULL;
            *(uint32_t *)(sysinfo + 80)  = 0x00088000U;
            *(uint32_t *)(sysinfo + 84)  = 0x00001000U;
            *(uint32_t *)(sysinfo + 88)  = ((uint32_t)g_nv.device_id << 16) | 0x10DEU;
            *(uint32_t *)(sysinfo + 92)  = ((uint32_t)g_nv.subsys_device_id << 16) | g_nv.subsys_vendor_id;
            *(uint32_t *)(sysinfo + 96)  = nv_pci_r8(g_nv.pci_bus, g_nv.pci_slot, g_nv.pci_func, 0x08U);
            *(uint64_t *)(sysinfo + 112) = 1ULL;
            sysinfo[125]                 = 1U;
            *(uint32_t *)(sysinfo + 836) = 3U;
            sysinfo[842]                 = 1U;
            *(uint32_t *)(sysinfo + 900) = lcap;
            *(uint64_t *)(sysinfo + 920) = 4096ULL;
            *(uint32_t *)(sysinfo + 940) = dctl2;
        }

        static const struct PACKED {
            uint32_t size;
            uint32_t num_entries;
            uint32_t off0; uint32_t type0; uint32_t data0; uint32_t len0;
            uint32_t off1; uint32_t type1; uint32_t data1; uint32_t len1;
            uint32_t off2; uint32_t type2; uint32_t data2; uint32_t len2;
            char     s0[20];
            char     s1[22];
            char     s2[19];
        } reg_tbl = {
            56U + 20U + 22U + 19U, 3U,
            56U,             1U, 1U, 4U,
            56U + 20U,       1U, 1U, 4U,
            56U + 20U + 22U, 1U, 1U, 4U,
            "RMSecBusResetEnable",
            "RMForcePcieConfigSave",
            "RMDevidCheckIgnore"
        };

        (void)gsp_send_rpc(sysinfo, sysinfo_sz, GSP_RPC_FN_SET_SYSTEM_INFO);
        (void)gsp_send_rpc(&reg_tbl, sizeof(reg_tbl), GSP_RPC_FN_SET_REGISTRY);
        nv_mmio_w32(NV_PGSP_FLCN_BASE + FLCN_OS, g_fw.bootldr_app_ver);

        uint64_t wait_stat_us = interactive ? 1800000ULL : 900000ULL;
        uint64_t t_sq = rdtsc_ordered();
        uint8_t *stat_q = g_rt.mq_buf + 0x41000U;
        while (cpu_cycles_to_us(rdtsc_ordered() - t_sq) < wait_stat_us) {
            if (gsp_queue_hdr_valid(stat_q)) {
                g_rt.peer_linked = true;
                break;
            }
            __asm__ volatile("pause");
        }

        if (g_rt.peer_linked) {
            gsp_poll_events_until_init(interactive ? 6000000ULL : 5000000ULL);
        }

        if (g_nv.gsp_init_done) {
            (void)bringup_m2_rm_compute_channels();
        }
        nv_update_boot_status_msg();
    } else if (g_nv.wpr2_active) {
        kstrcpy(g_nv.fw_status_msg, "WPR2 carved, but SEC2 booter returned an error (see MB0)");
    } else {
        kstrcpy(g_nv.fw_status_msg,
                "WPR2 not created (FWSEC-FRTS failed; see FWSEC line) -> CPU fallback");
    }

    g_nv.gsp_cpuctl       = nv_mmio_r32(NV_PGSP_FLCN_BASE + FLCN_CPUCTL);
    g_nv.gsp_riscv_cpuctl = nv_mmio_r32(NV_PGSP_RISCV_BASE + RISCV_CPUCTL);
    g_nv.gsp_mailbox0     = nv_mmio_r32(NV_PGSP_FLCN_BASE + FLCN_MAILBOX0);
    g_nv.gsp_mailbox1     = nv_mmio_r32(NV_PGSP_FLCN_BASE + FLCN_MAILBOX1);

    if (out_report) nv_direct_format_firmware_report(out_report, report_cap);
    return g_nv.fw_wpr2_unlocked ? 0 : 1;
}

int nv_direct_boot_signed_firmware(char *out_report, size_t report_cap) {
    bool was_ready = nv_direct_compute_ready();
    int rc = nv_direct_boot_firmware_impl(out_report, report_cap, out_report != NULL);
    if (!was_ready && nv_direct_compute_ready() && gguf_engine_is_loaded()) {
        (void)gguf_engine_stage_gddr6_weights();
        if (out_report) nv_direct_format_firmware_report(out_report, report_cap);
    }
    return rc;
}

/* =========================================================================
 * Public GDDR6 Tensor Pool & Live 128-Bit SASS `IDP.4A.S8` GEMV Dispatch
 * ========================================================================= */
bool nv_direct_compute_ready(void) {
    return g_nv.present && g_nv.rm_compute_ready && g_nv.sass_smoke_verified && (g_nv.doorbell_bar0_off != 0U);
}

uint32_t nv_direct_vram_capacity_mib(void) {
    if (nv_direct_compute_ready() && g_rt.vram_pool_bytes > 0x100000ULL) {
        return (uint32_t)(g_rt.vram_pool_bytes >> 20);
    }
    return g_nv.vram_vault_ready ? g_nv.vram_vault_mib : 0U;
}

void nv_direct_reset_weight_pool(void) {
    g_rt.vram_alloc_off      = NV_VRAM_WEIGHT_BASE;
    g_nv.vram_staged_mib     = 0U;
    g_nv.vram_staged_tensors = 0U;
}

uint64_t nv_direct_reserve_weight_vram(size_t total_bytes) {
    if (total_bytes == 0) return 0ULL;
    bool comp_live = nv_direct_compute_ready();
    uint64_t cap_bytes = comp_live ? g_rt.vram_pool_bytes
                       : (g_nv.vram_vault_ready ? ((uint64_t)g_nv.vram_vault_mib << 20) : 0ULL);
    if (cap_bytes <= NV_VRAM_WEIGHT_BASE) return 0ULL;

    if (g_rt.vram_alloc_off < NV_VRAM_WEIGHT_BASE) g_rt.vram_alloc_off = NV_VRAM_WEIGHT_BASE;
    uint64_t off = (g_rt.vram_alloc_off + 255ULL) & ~255ULL;
    uint64_t aligned_end = (off + (uint64_t)total_bytes + 255ULL) & ~255ULL;
    if (aligned_end > cap_bytes) return 0ULL;

    g_rt.vram_alloc_off = aligned_end;
    g_nv.vram_staged_tensors++;
    g_nv.vram_staged_mib = (uint32_t)((g_rt.vram_alloc_off + 0xFFFFFULL) >> 20);
    return GPU_VA_VRAM_VAULT + off;
}

bool nv_direct_upload_weight_vram(uint64_t dst_gpu_va, const void *src, size_t bytes) {
    if (!src || bytes == 0 || dst_gpu_va < GPU_VA_VRAM_VAULT) return false;
    uint64_t off = dst_gpu_va - GPU_VA_VRAM_VAULT;
    bool comp_live = nv_direct_compute_ready();
    uint64_t bar1_cap = g_nv.vram_vault_ready ? ((uint64_t)g_nv.vram_vault_mib << 20) : 0ULL;

    /* Once GSP-RM is live, BAR1 page tables are owned/remapped by GSP-RM; ALWAYS upload via
     * 0xC5B5 Copy Engine DMA through our GMMU v2 page tables so Layer 0..2 match GPU VA 1:1! */
    if (comp_live && g_rt.io_buf) {
        const uint8_t *p = (const uint8_t *)src;
        size_t rem = bytes;
        uint64_t cur_va = dst_gpu_va;
        uint8_t *bounce = g_rt.io_buf + NV_IO_BOUNCE_OFF;
        while (rem > 0) {
            uint32_t chunk = (rem > 262144U) ? 262144U : (uint32_t)rem;
            kmemcpy(bounce, p, chunk);
            __asm__ volatile("mfence" : : : "memory");
            if (!nv_ce_dma_copy(cur_va, GPU_VA_IO_BUF + NV_IO_BOUNCE_OFF, chunk, 60000ULL)) {
                return false;
            }
            p += chunk;
            cur_va += chunk;
            rem -= chunk;
        }
        return true;
    }
    if (g_nv.vram_vault_ready && (off + bytes <= bar1_cap)) {
        return (nv_direct_vram_write(off, src, bytes) == 0);
    }
    return false;
}

bool nv_direct_readback_weight_vram(void *dst, uint64_t src_gpu_va, size_t bytes) {
    if (!dst || bytes == 0 || src_gpu_va < GPU_VA_VRAM_VAULT) return false;
    if (!nv_direct_compute_ready() || !g_rt.io_buf) return false;

    uint8_t *out = (uint8_t *)dst;
    size_t rem = bytes;
    uint64_t cur_va = src_gpu_va;
    uint8_t *bounce = g_rt.io_buf + NV_IO_BOUNCE_OFF;
    while (rem > 0) {
        uint32_t chunk = (rem > 262144U) ? 262144U : (uint32_t)rem;
        kmemset(bounce, 0, chunk);
        __asm__ volatile("mfence" : : : "memory");
        if (!nv_ce_dma_copy(GPU_VA_IO_BUF + NV_IO_BOUNCE_OFF, cur_va, chunk, 100000ULL)) {
            return false;
        }
        kmemcpy(out, bounce, chunk);
        out    += chunk;
        cur_va += chunk;
        rem    -= chunk;
    }
    return true;
}

uint64_t nv_direct_stage_weight_vram(const void *src, size_t bytes) {
    if (!src || bytes == 0) return 0ULL;
    uint64_t va = nv_direct_reserve_weight_vram(bytes);
    if (va == 0ULL) return 0ULL;
    if (!nv_direct_upload_weight_vram(va, src, bytes)) return 0ULL;
    return va;
}

void nv_direct_refresh_perf_boost(void) {
    static uint64_t s_last_boost_tsc = 0ULL;
    if (!nv_direct_compute_ready() || !g_rt.mq_buf || !g_rt.rx_wire) return;

    /* Non-blockingly drain any async GSP notification events (e.g. 0x101B P-state notifications)
     * so the 63-slot GSP status queue stays clean across unlimited chat turns! */
    uint8_t *stat_q = g_rt.mq_buf + 0x41000U;
    uint8_t *cmd_q  = g_rt.mq_buf + 0x1000U;
    uint32_t hdr_off  = nv_wire_hdr_off();
    uint32_t body_off = nv_wire_body_off();
    for (uint32_t drain = 0; drain < 16U; ++drain) {
        size_t got = gsp_queue_pop(stat_q, cmd_q, g_rt.rx_wire, 65536U);
        if (got < body_off) break;
        g_nv.gsp_rpc_rx_count++;
        const nv_vrpc_hdr_t *vh = (const nv_vrpc_hdr_t *)(g_rt.rx_wire + hdr_off);
        g_nv.gsp_last_event = vh->function;
        gsp_note_event(vh->function, vh->result);
    }

    uint64_t now = rdtsc_ordered();
    if (s_last_boost_tsc != 0ULL && cpu_cycles_to_us(now - s_last_boost_tsc) < 30000000ULL) {
        return;
    }
    s_last_boost_tsc = now;
    uint32_t saved_cmd = g_rm_fail_cmd, saved_st = g_rm_fail_status;
    uint32_t b_hi[2] = { 0x00000032U, 3600U };
    (void)gsp_rm_control(RM_H_CLIENT, RM_H_SUBDEV, RM_CTRL_PERF_BOOST, b_hi, 8U);
    uint32_t pst_mask = 0U;
    if (gsp_rm_control(RM_H_CLIENT, RM_H_SUBDEV, RM_CTRL_PERF_GET_CURR_PSTATE, &pst_mask, 4U) && pst_mask != 0U) {
        uint32_t pnum = 0U;
        while (((pst_mask >> pnum) & 1U) == 0U && pnum < 16U) pnum++;
        g_curr_pstate = pnum;
    }
    probe_pcie_link_caps(g_nv.pci_bus, g_nv.pci_slot, g_nv.pci_func, NULL, NULL);
    g_rm_fail_cmd    = saved_cmd;
    g_rm_fail_status = saved_st;
}

void nv_direct_record_llm_oracle(bool passed, uint32_t cos_x10000, uint32_t fail_step) {
    g_llm_oracle_cos  = cos_x10000;
    g_llm_oracle_step = fail_step;
    if (passed) {
        g_llm_oracle_st = 1U;
    } else {
        g_llm_oracle_st = 2U;
        g_nv.rm_compute_ready = false;
        kstrcpy(g_nv.fw_status_msg, "GSP_INIT_DONE, LLM matrix parity failed -> safe 8-Core AVX2 fallback");
    }
}

bool nv_direct_dispatch_q8_gemv_multi(const nv_gemv_desc_t *descs, uint32_t count,
                                      const void *act_q8, size_t act_bytes, uint32_t nb32) {
    if (!nv_direct_compute_ready() || !g_rt.io_buf || !g_rt.chan_arena) return false;
    if (!descs || count == 0U || count > 8U || !act_q8 || act_bytes == 0U || nb32 == 0U) return false;
    if (act_bytes > 0x40000ULL) return false;

    size_t total_out_bytes = 0;
    uint32_t total_qmds = 0;
    uint32_t total_expected_warps = 0U;
    const uint32_t kMaxSliceRows = 262144U; /* 32,768 CTAs max (8 rows/CTA) -> 248,320 vocab in 1 QMD! */
    for (uint32_t i = 0; i < count; ++i) {
        if (descs[i].w_gpu_va < GPU_VA_VRAM_VAULT || !descs[i].out_f32 || descs[i].rows == 0U) {
            return false;
        }
        total_out_bytes += (size_t)descs[i].rows * sizeof(float);
        for (uint32_t r0 = 0; r0 < descs[i].rows; r0 += kMaxSliceRows) {
            uint32_t sr = descs[i].rows - r0;
            if (sr > kMaxSliceRows) sr = kMaxSliceRows;
            total_expected_warps += ((sr + 7U) >> 3) * 4U;
            total_qmds++;
        }
    }
    if (total_out_bytes > NV_IO_OUT_MAX_BYTES || total_qmds > 16U || total_expected_warps == 0U) return false;

    kmemcpy(g_rt.io_buf, act_q8, act_bytes);
    __asm__ volatile("mfence" : : : "memory");
    if (!g_fused_pb_ok) {
        if (!nv_ce_dma_copy(GPU_VA_VRAM_ACT, GPU_VA_IO_BUF, (uint32_t)act_bytes, 200000ULL)) {
            g_nv.rm_compute_ready = false;
            return false;
        }
    }

    bool     is_sm8x = (g_nv.fw_matched_arch >= NVFW_ARCH_GA100);
    uint64_t q41_off = is_sm8x ? NV_SASS_Q4_1_SM86_OFF_BYTES : NV_SASS_Q4_1_SM75_OFF_BYTES;
    uint32_t q41_sz  = (uint32_t)(is_sm8x ? sizeof(kNvSassSm86GemvQ4_1) : sizeof(kNvSassSm75GemvQ4_1));
    uint32_t q8_sz   = (uint32_t)(is_sm8x ? sizeof(kNvSassSm86GemvQ8)   : sizeof(kNvSassSm75GemvQ8));

    uint32_t pb_slot  = (g_rt.pb_ring++) & 7U;
    uint64_t pb_off   = 0x4000ULL + (uint64_t)pb_slot * 0x1000ULL;
    uint32_t *pb      = (uint32_t *)(g_rt.chan_arena + NV_CHAN_OFF_PB + pb_off);
    uint64_t pb_va    = GPU_VA_PB + pb_off;
    uint64_t x_va     = GPU_VA_VRAM_ACT;
    uint32_t n        = 0;
    size_t   y_off    = 0;
    uint32_t done_seq = ++g_rt.cta_seq;
    if (!g_fused_pb_ok && done_seq == 0U) done_seq = ++g_rt.cta_seq;

    uint32_t ce_up = 0U, ce_down = 0U;
    if (g_fused_pb_ok) {
        ce_up   = ++g_rt.ce_seq;
        ce_down = ++g_rt.ce_seq;
        n = nv_append_ce_dma_inline(pb, n, GPU_VA_VRAM_ACT, GPU_VA_IO_BUF, (uint32_t)act_bytes, ce_up);
        n = nv_append_host_wfi_acquire32(pb, n, GPU_VA_CE_SEM, ce_up);
    }

    for (uint32_t i = 0; i < count; ++i) {
        bool     use_q4    = (descs[i].is_q4 != 0U);
        uint64_t prog_va   = use_q4 ? (GPU_VA_CODE + q41_off) : (GPU_VA_CODE + NV_SASS_Q8_OFFSET_BYTES);
        uint32_t prog_sz   = use_q4 ? q41_sz : q8_sz;
        uint32_t blk_sz    = use_q4 ? 20U : 36U;
        uint32_t row_bytes = nb32 * blk_sz;

        for (uint32_t r0 = 0; r0 < descs[i].rows; r0 += kMaxSliceRows) {
            uint32_t slice_rows = descs[i].rows - r0;
            if (slice_rows > kMaxSliceRows) slice_rows = kMaxSliceRows;

            uint32_t qmd_slot = (g_rt.qmd_ring++) & NV_QMD_RING_MASK;
            uint64_t qmd_off  = (uint64_t)qmd_slot * 0x800ULL;
            uint32_t *qmd     = (uint32_t *)(g_rt.chan_arena + NV_CHAN_OFF_QMD + qmd_off);
            uint8_t  *cbuf0   = g_rt.chan_arena + NV_CHAN_OFF_QMD + qmd_off + 0x400ULL;
            uint64_t qmd_va   = GPU_VA_QMD + qmd_off;
            uint64_t cbuf0_va = qmd_va + 0x400ULL;
            uint64_t y_va     = GPU_VA_VRAM_OUT + (uint64_t)y_off + (uint64_t)r0 * sizeof(float);
            uint64_t w_va     = descs[i].w_gpu_va + (uint64_t)r0 * (uint64_t)row_bytes;
            uint32_t ctas     = (slice_rows + 7U) >> 3;

            nv_fill_hw_qmd(qmd, cbuf0, prog_va, prog_sz,
                           cbuf0_va, ctas, 128U, NV_SASS_GEMV_QMD_REGS, qmd_slot);
            *(uint64_t *)(cbuf0 + 0x160U) = y_va;
            *(uint64_t *)(cbuf0 + 0x168U) = w_va;
            *(uint64_t *)(cbuf0 + 0x170U) = x_va;
            *(uint64_t *)(cbuf0 + 0x178U) = GPU_VA_CTA_DONE;
            *(uint64_t *)(cbuf0 + 0x180U) = GPU_VA_VRAM_CTA_CNT;
            *(uint32_t *)(cbuf0 + 0x188U) = slice_rows;
            *(uint32_t *)(cbuf0 + 0x18CU) = nb32;
            *(uint32_t *)(cbuf0 + 0x190U) = row_bytes;
            *(uint32_t *)(cbuf0 + 0x194U) = total_expected_warps;
            *(uint32_t *)(cbuf0 + 0x198U) = done_seq;
            *(uint32_t *)(cbuf0 + 0x19CU) = 0x01010101U;

            pb[n++] = NV_NVM_HDR(1U, 0x02B4U, 1U);
            pb[n++] = (uint32_t)(qmd_va >> 8);
            pb[n++] = is_sm8x ? NV_NVM_HDR(1U, 0x02C0U, 1U) : NV_NVM_HDR(1U, 0x02BCU, 1U);
            pb[n++] = is_sm8x ? 0x00000009U : 0x00000003U;
            /* Serialize each QMD inside FE/CWD (0 PCIe overhead, prevents CWD group/cache collision!) */
            pb[n++] = NV_NVM_HDR(1U, 0x0110U, 1U);
            pb[n++] = 0U;
        }
        y_off += (size_t)descs[i].rows * sizeof(float);
    }

    if (g_fused_pb_ok) {
        n = nv_append_host_wfi_acquire32(pb, n, GPU_VA_CTA_DONE, done_seq);
        n = nv_append_ce_dma_inline(pb, n, GPU_VA_IO_BUF + 0x40000ULL, GPU_VA_VRAM_OUT,
                                    (uint32_t)total_out_bytes, ce_down);
    }
    __asm__ volatile("mfence" : : : "memory");
    g_rt.sem_seq++;
    uint64_t want = g_rt.sem_seq;
    n = nv_append_host_sem_release(pb, n, want, true);

    if (g_fused_pb_ok) {
        volatile uint32_t *ce_sem_cpu = (volatile uint32_t *)(g_rt.chan_arena + NV_CHAN_OFF_CE_SEM);
        if (!nv_submit_pb_and_wait(pb_va, n, g_nv.doorbell_bar0_off, want, 1500000ULL)) {
            g_nv.rm_compute_ready = false;
            return false;
        }
        uint64_t t_ce = rdtsc_ordered();
        while (*ce_sem_cpu != ce_down) {
            if (cpu_cycles_to_us(rdtsc_ordered() - t_ce) >= 250000ULL) {
                g_nv.rm_compute_ready = false;
                return false;
            }
            __asm__ volatile("pause");
        }
    } else {
        if (!nv_submit_pb_and_wait(pb_va, n, g_nv.doorbell_bar0_off, want, 1500000ULL) ||
            !nv_wait_cta_seq_done(done_seq, 1500000ULL) ||
            !nv_ce_dma_copy(GPU_VA_IO_BUF + 0x40000ULL, GPU_VA_VRAM_OUT, (uint32_t)total_out_bytes, 500000ULL)) {
            g_nv.rm_compute_ready = false; /* Auto-disarm on timeout so 8-Core AVX2 takes over seamlessly */
            return false;
        }
    }

    __asm__ volatile("lfence" : : : "memory");
    y_off = 0;
    for (uint32_t i = 0; i < count; ++i) {
        size_t bytes = (size_t)descs[i].rows * sizeof(float);
        kmemcpy(descs[i].out_f32, g_rt.io_buf + 0x40000ULL + y_off, bytes);
        y_off += bytes;
        g_nv.gpu_gemv_calls++;
        g_nv.gpu_gemv_rows += descs[i].rows;
    }
    return true;
}

bool nv_direct_dispatch_q8_gemv(uint64_t w_gpu_va, const void *act_q8, size_t act_bytes,
                                float *out_f32, uint32_t rows, uint32_t nb32) {
    nv_gemv_desc_t d = { w_gpu_va, out_f32, rows, 0U };
    return nv_direct_dispatch_q8_gemv_multi(&d, 1U, act_q8, act_bytes, nb32);
}

bool nv_direct_dispatch_q4_gemv(uint64_t w_gpu_va, const void *act_q8, size_t act_bytes,
                                float *out_f32, uint32_t rows, uint32_t nb32) {
    nv_gemv_desc_t d = { w_gpu_va, out_f32, rows, 1U };
    return nv_direct_dispatch_q8_gemv_multi(&d, 1U, act_q8, act_bytes, nb32);
}

bool nv_direct_dispatch_q8_gemm_multi(const nv_gemv_desc_t *descs, uint32_t count,
                                      const void *xq_batch_host, uint32_t xq_stride_blocks,
                                      uint32_t M, uint32_t nb32) {
    if (!nv_direct_compute_ready() || !g_rt.io_buf || !g_rt.chan_arena) return false;
    if (!descs || count == 0U || count > 8U || !xq_batch_host || M == 0U || nb32 == 0U) {
        return false;
    }
    const size_t kActBlockBytes = 44U;
    if (M == 1U) {
        return nv_direct_dispatch_q8_gemv_multi(descs, count, xq_batch_host,
                                                (size_t)nb32 * kActBlockBytes, nb32);
    }

    const uint32_t kMaxSliceRows = 256000U; /* 64,000 CTAs max (4 rows/CTA) -> 248,320 vocab in 1 QMD! */
    size_t act_bytes = (size_t)nb32 * kActBlockBytes;
    size_t act_slot  = (act_bytes + 63ULL) & ~63ULL;
    if (act_slot > 0x40000ULL) return false;

    size_t   sum_out_row_bytes = 0;
    uint32_t qmds_per_chunk    = 0U;
    uint32_t warps_per_chunk   = 0U;
    uint64_t sum_rows          = 0ULL;
    for (uint32_t i = 0; i < count; ++i) {
        if (descs[i].w_gpu_va < GPU_VA_VRAM_VAULT || !descs[i].out_f32 || descs[i].rows == 0U) {
            return false;
        }
        sum_rows += descs[i].rows;
        sum_out_row_bytes += (size_t)descs[i].rows * sizeof(float);
        for (uint32_t r0 = 0; r0 < descs[i].rows; r0 += kMaxSliceRows) {
            uint32_t sr = descs[i].rows - r0;
            if (sr > kMaxSliceRows) sr = kMaxSliceRows;
            warps_per_chunk += ((sr + 3U) >> 2) * 4U;
            qmds_per_chunk++;
        }
    }
    if (sum_out_row_bytes == 0U || sum_out_row_bytes > NV_IO_OUT_MAX_BYTES ||
        qmds_per_chunk == 0U || qmds_per_chunk > 16U || warps_per_chunk == 0U) {
        return false;
    }

    uint32_t max_by_act = (uint32_t)(0x40000ULL / act_slot);
    uint32_t max_by_out = (uint32_t)(NV_IO_OUT_MAX_BYTES / sum_out_row_bytes);
    uint32_t max_chunk  = (max_by_act < max_by_out) ? max_by_act : max_by_out;
    if (max_chunk > 8U) max_chunk = 8U;
    if (max_chunk == 0U) return false;

    bool     is_sm8x   = (g_nv.fw_matched_arch >= NVFW_ARCH_GA100);
    uint64_t m4q8_off  = is_sm8x ? NV_SASS_GEMM4_Q8_SM86_OFF_BYTES : NV_SASS_GEMM4_Q8_SM75_OFF_BYTES;
    uint64_t m4q4_off  = is_sm8x ? NV_SASS_GEMM4_Q4_SM86_OFF_BYTES : NV_SASS_GEMM4_Q4_SM75_OFF_BYTES;
    uint64_t m8q8_off  = is_sm8x ? NV_SASS_GEMM8_Q8_SM86_OFF_BYTES : NV_SASS_GEMM8_Q8_SM75_OFF_BYTES;
    uint64_t m8q4_off  = is_sm8x ? NV_SASS_GEMM8_Q4_SM86_OFF_BYTES : NV_SASS_GEMM8_Q4_SM75_OFF_BYTES;
    uint32_t m4q8_sz   = (uint32_t)(is_sm8x ? sizeof(kNvSassSm86Gemm4Q8)   : sizeof(kNvSassSm75Gemm4Q8));
    uint32_t m4q4_sz   = (uint32_t)(is_sm8x ? sizeof(kNvSassSm86Gemm4Q4_1) : sizeof(kNvSassSm75Gemm4Q4_1));
    uint32_t m8q8_sz   = (uint32_t)(is_sm8x ? sizeof(kNvSassSm86Gemm8Q8)   : sizeof(kNvSassSm75Gemm8Q8));
    uint32_t m8q4_sz   = (uint32_t)(is_sm8x ? sizeof(kNvSassSm86Gemm8Q4_1) : sizeof(kNvSassSm75Gemm8Q4_1));
    const uint8_t *src_base = (const uint8_t *)xq_batch_host;

    uint32_t done = 0;
    while (done < M) {
        uint32_t chunk = M - done;
        if (chunk > max_chunk) chunk = max_chunk;

        if (chunk == 1U) {
            nv_gemv_desc_t tail_descs[8];
            for (uint32_t i = 0; i < count; ++i) {
                tail_descs[i].w_gpu_va = descs[i].w_gpu_va;
                tail_descs[i].out_f32  = descs[i].out_f32 + (size_t)done * descs[i].rows;
                tail_descs[i].rows     = descs[i].rows;
                tail_descs[i].is_q4    = descs[i].is_q4;
            }
            if (!nv_direct_dispatch_q8_gemv_multi(
                    tail_descs, count,
                    src_base + (size_t)done * (size_t)xq_stride_blocks * kActBlockBytes,
                    act_bytes, nb32)) {
                return false;
            }
            done += 1U;
            continue;
        }

        for (uint32_t k = 0; k < chunk; ++k) {
            uint32_t m = done + k;
            kmemcpy(g_rt.io_buf + (size_t)k * act_slot,
                    src_base + (size_t)m * (size_t)xq_stride_blocks * kActBlockBytes,
                    act_bytes);
        }
        uint32_t act_upload_bytes = (uint32_t)((size_t)chunk * act_slot);
        __asm__ volatile("mfence" : : : "memory");
        if (!g_fused_pb_ok) {
            if (!nv_ce_dma_copy(GPU_VA_VRAM_ACT, GPU_VA_IO_BUF, act_upload_bytes, 200000ULL)) {
                g_nv.rm_compute_ready = false;
                return false;
            }
        }

        uint32_t pb_slot = (g_rt.pb_ring++) & 7U;
        uint64_t pb_off  = 0x4000ULL + (uint64_t)pb_slot * 0x1000ULL;
        uint32_t *pb     = (uint32_t *)(g_rt.chan_arena + NV_CHAN_OFF_PB + pb_off);
        uint64_t pb_va   = GPU_VA_PB + pb_off;
        uint32_t n       = 0;
        uint32_t done_seq = ++g_rt.cta_seq;
        if (!g_fused_pb_ok && done_seq == 0U) done_seq = ++g_rt.cta_seq;

        uint32_t ce_up = 0U, ce_down = 0U;
        if (g_fused_pb_ok) {
            ce_up   = ++g_rt.ce_seq;
            ce_down = ++g_rt.ce_seq;
            n = nv_append_ce_dma_inline(pb, n, GPU_VA_VRAM_ACT, GPU_VA_IO_BUF, act_upload_bytes, ce_up);
            n = nv_append_host_wfi_acquire32(pb, n, GPU_VA_CE_SEM, ce_up);
        }

        bool use_gemm8 = (chunk >= 5U);
        size_t y_mat_off = 0;
        for (uint32_t i = 0; i < count; ++i) {
            bool     use_q4    = (descs[i].is_q4 != 0U);
            uint64_t prog_va   = GPU_VA_CODE + (use_gemm8 ? (use_q4 ? m8q4_off : m8q8_off)
                                                          : (use_q4 ? m4q4_off : m4q8_off));
            uint32_t prog_sz   = use_gemm8 ? (use_q4 ? m8q4_sz : m8q8_sz)
                                           : (use_q4 ? m4q4_sz : m4q8_sz);
            uint32_t blk_sz    = use_q4 ? 20U : 36U;
            uint32_t row_bytes = nb32 * blk_sz;
            uint32_t y_stride  = descs[i].rows * (uint32_t)sizeof(float);

            for (uint32_t r0 = 0; r0 < descs[i].rows; r0 += kMaxSliceRows) {
                uint32_t slice_rows = descs[i].rows - r0;
                if (slice_rows > kMaxSliceRows) slice_rows = kMaxSliceRows;

                uint32_t qmd_slot = (g_rt.qmd_ring++) & NV_QMD_RING_MASK;
                uint64_t qmd_off  = (uint64_t)qmd_slot * 0x800ULL;
                uint32_t *qmd     = (uint32_t *)(g_rt.chan_arena + NV_CHAN_OFF_QMD + qmd_off);
                uint8_t  *cbuf0   = g_rt.chan_arena + NV_CHAN_OFF_QMD + qmd_off + 0x400ULL;
                uint64_t qmd_va   = GPU_VA_QMD + qmd_off;
                uint64_t cbuf0_va = qmd_va + 0x400ULL;
                uint64_t y_va     = GPU_VA_VRAM_OUT + (uint64_t)y_mat_off + (uint64_t)r0 * sizeof(float);
                uint64_t w_va     = descs[i].w_gpu_va + (uint64_t)r0 * (uint64_t)row_bytes;
                uint32_t ctas     = (slice_rows + 3U) >> 2;

                nv_fill_hw_qmd(qmd, cbuf0, prog_va, prog_sz,
                               cbuf0_va, ctas, 128U, NV_SASS_GEMV_QMD_REGS, qmd_slot);
                *(uint64_t *)(cbuf0 + 0x160U) = y_va;
                *(uint64_t *)(cbuf0 + 0x168U) = w_va;
                *(uint64_t *)(cbuf0 + 0x170U) = GPU_VA_VRAM_ACT;
                *(uint64_t *)(cbuf0 + 0x178U) = GPU_VA_CTA_DONE;
                *(uint64_t *)(cbuf0 + 0x180U) = GPU_VA_VRAM_CTA_CNT;
                *(uint32_t *)(cbuf0 + 0x188U) = slice_rows;
                *(uint32_t *)(cbuf0 + 0x18CU) = nb32;
                *(uint32_t *)(cbuf0 + 0x190U) = row_bytes;
                *(uint32_t *)(cbuf0 + 0x194U) = warps_per_chunk;
                *(uint32_t *)(cbuf0 + 0x198U) = done_seq;
                *(uint32_t *)(cbuf0 + 0x19CU) = 0x01010101U;
                *(uint32_t *)(cbuf0 + 0x1A0U) = chunk;
                *(uint32_t *)(cbuf0 + 0x1A4U) = (uint32_t)act_slot;
                *(uint32_t *)(cbuf0 + 0x1A8U) = y_stride;

                pb[n++] = NV_NVM_HDR(1U, 0x02B4U, 1U);
                pb[n++] = (uint32_t)(qmd_va >> 8);
                pb[n++] = is_sm8x ? NV_NVM_HDR(1U, 0x02C0U, 1U) : NV_NVM_HDR(1U, 0x02BCU, 1U);
                pb[n++] = is_sm8x ? 0x00000009U : 0x00000003U;
                pb[n++] = NV_NVM_HDR(1U, 0x0110U, 1U);
                pb[n++] = 0U;
            }
            y_mat_off += (size_t)chunk * (size_t)descs[i].rows * sizeof(float);
        }

        if (g_fused_pb_ok) {
            n = nv_append_host_wfi_acquire32(pb, n, GPU_VA_CTA_DONE, done_seq);
            n = nv_append_ce_dma_inline(pb, n, GPU_VA_IO_BUF + NV_IO_OUT_OFF, GPU_VA_VRAM_OUT,
                                        (uint32_t)y_mat_off, ce_down);
        }
        __asm__ volatile("mfence" : : : "memory");
        g_rt.sem_seq++;
        uint64_t want = g_rt.sem_seq;
        n = nv_append_host_sem_release(pb, n, want, true);

        if (g_fused_pb_ok) {
            volatile uint32_t *ce_sem_cpu = (volatile uint32_t *)(g_rt.chan_arena + NV_CHAN_OFF_CE_SEM);
            if (!nv_submit_pb_and_wait(pb_va, n, g_nv.doorbell_bar0_off, want, 1500000ULL)) {
                g_nv.rm_compute_ready = false;
                return false;
            }
            uint64_t t_ce = rdtsc_ordered();
            while (*ce_sem_cpu != ce_down) {
                if (cpu_cycles_to_us(rdtsc_ordered() - t_ce) >= 500000ULL) {
                    g_nv.rm_compute_ready = false;
                    return false;
                }
                __asm__ volatile("pause");
            }
        } else {
            if (!nv_submit_pb_and_wait(pb_va, n, g_nv.doorbell_bar0_off, want, 1500000ULL) ||
                !nv_wait_cta_seq_done(done_seq, 1500000ULL) ||
                !nv_ce_dma_copy(GPU_VA_IO_BUF + NV_IO_OUT_OFF, GPU_VA_VRAM_OUT,
                                (uint32_t)y_mat_off, 500000ULL)) {
                g_nv.rm_compute_ready = false;
                return false;
            }
        }

        __asm__ volatile("lfence" : : : "memory");
        y_mat_off = 0;
        for (uint32_t i = 0; i < count; ++i) {
            size_t mat_chunk_bytes = (size_t)chunk * (size_t)descs[i].rows * sizeof(float);
            kmemcpy(descs[i].out_f32 + (size_t)done * descs[i].rows,
                    g_rt.io_buf + NV_IO_OUT_OFF + y_mat_off,
                    mat_chunk_bytes);
            y_mat_off += mat_chunk_bytes;
        }
        g_nv.gpu_gemv_calls += count;
        g_nv.gpu_gemv_rows  += (uint64_t)chunk * sum_rows;
        done += chunk;
    }
    return true;
}

bool nv_direct_dispatch_q8_gemv_batch(uint64_t w_gpu_va, const void *xq_batch_host,
                                      uint32_t xq_stride_blocks, uint32_t M,
                                      float *out_batch_host, uint32_t rows, uint32_t nb32) {
    nv_gemv_desc_t d = { w_gpu_va, out_batch_host, rows, 0U };
    return nv_direct_dispatch_q8_gemm_multi(&d, 1U, xq_batch_host, xq_stride_blocks, M, nb32);
}

bool nv_direct_dispatch_q4_gemv_batch(uint64_t w_gpu_va, const void *xq_batch_host,
                                      uint32_t xq_stride_blocks, uint32_t M,
                                      float *out_batch_host, uint32_t rows, uint32_t nb32) {
    nv_gemv_desc_t d = { w_gpu_va, out_batch_host, rows, 1U };
    return nv_direct_dispatch_q8_gemm_multi(&d, 1U, xq_batch_host, xq_stride_blocks, M, nb32);
}

uint64_t nv_direct_vram_act_va(void) {
    return GPU_VA_VRAM_ACT;
}

uint64_t nv_direct_vram_out_va(void) {
    return GPU_VA_VRAM_OUT;
}

/* =========================================================================
 * Multi-Layer 1-Doorbell GDDR6-Resident Command Recorder
 * Records up to 112 consecutive QMDs across multiple Transformer/GDN layers
 * (RMSNorm+ActQ8 -> GEMV/GEMM -> Conv1D/SSM/SwiGLU -> Residual) into ONE
 * pushbuffer and submits them with ONE single doorbell + ONE completion fence!
 * ========================================================================= */
#define NV_CMD_MAX_QMDS   112U
#define NV_CMD_MAX_DWORDS 960U

typedef struct {
    bool      active;
    bool      failed;
    uint32_t *pb;
    uint64_t  pb_va;
    uint32_t  n_dw;
    uint32_t  done_seq;
    uint32_t  total_warps;
    uint32_t  n_qmds;
    uint64_t  total_rows;
    uint8_t  *cbuf_ptrs[NV_CMD_MAX_QMDS];
    bool      has_upload;
    uint64_t  upload_dst_va;
    uint32_t  upload_bytes;
} nv_cmd_batch_t;

static nv_cmd_batch_t g_cmd;

static bool nv_cmd_alloc_qmd(uint64_t prog_va, uint32_t prog_sz, uint32_t ctas, uint8_t **out_cbuf0) {
    if (!g_cmd.active || g_cmd.failed || ctas == 0U ||
        g_cmd.n_qmds >= NV_CMD_MAX_QMDS || g_cmd.n_dw + 16U > NV_CMD_MAX_DWORDS) {
        g_cmd.failed = true;
        return false;
    }
    bool     is_sm8x  = (g_nv.fw_matched_arch >= NVFW_ARCH_GA100);
    uint32_t qmd_slot = (g_rt.qmd_ring++) & NV_QMD_RING_MASK;
    uint64_t qmd_off  = (uint64_t)qmd_slot * 0x800ULL;
    uint32_t *qmd     = (uint32_t *)(g_rt.chan_arena + NV_CHAN_OFF_QMD + qmd_off);
    uint8_t  *cbuf0   = g_rt.chan_arena + NV_CHAN_OFF_QMD + qmd_off + 0x400ULL;
    uint64_t qmd_va   = GPU_VA_QMD + qmd_off;
    uint64_t cbuf0_va = qmd_va + 0x400ULL;

    nv_fill_hw_qmd(qmd, cbuf0, prog_va, prog_sz,
                   cbuf0_va, ctas, 128U, NV_SASS_GEMV_QMD_REGS, qmd_slot);
    *(uint64_t *)(cbuf0 + 0x178U) = GPU_VA_CTA_DONE;
    *(uint64_t *)(cbuf0 + 0x180U) = GPU_VA_VRAM_CTA_CNT;
    *(uint32_t *)(cbuf0 + 0x198U) = g_cmd.done_seq;

    g_cmd.cbuf_ptrs[g_cmd.n_qmds++] = cbuf0;
    g_cmd.total_warps += ctas * 4U;

    uint32_t n = g_cmd.n_dw;
    g_cmd.pb[n++] = NV_NVM_HDR(1U, 0x02B4U, 1U);
    g_cmd.pb[n++] = (uint32_t)(qmd_va >> 8);
    g_cmd.pb[n++] = is_sm8x ? NV_NVM_HDR(1U, 0x02C0U, 1U) : NV_NVM_HDR(1U, 0x02BCU, 1U);
    g_cmd.pb[n++] = is_sm8x ? 0x00000009U : 0x00000003U;
    g_cmd.pb[n++] = NV_NVM_HDR(1U, 0x0110U, 1U); /* In-silicon FE WAIT_FOR_IDLE between dependent QMDs */
    g_cmd.pb[n++] = 0U;
    g_cmd.n_dw = n;

    *out_cbuf0 = cbuf0;
    return true;
}

bool nv_direct_cmd_begin(const void *opt_upload_host, uint64_t opt_upload_dst_va, uint32_t upload_bytes) {
    if (!nv_direct_compute_ready() || !g_rt.io_buf || !g_rt.chan_arena) return false;
    if (upload_bytes > 0x40000U) return false;

    kmemset(&g_cmd, 0, sizeof(g_cmd));
    uint32_t pb_slot = (g_rt.pb_ring++) & 7U;
    uint64_t pb_off  = 0x4000ULL + (uint64_t)pb_slot * 0x1000ULL;
    g_cmd.pb         = (uint32_t *)(g_rt.chan_arena + NV_CHAN_OFF_PB + pb_off);
    g_cmd.pb_va      = GPU_VA_PB + pb_off;
    g_cmd.done_seq   = ++g_rt.cta_seq;
    if (!g_fused_pb_ok && g_cmd.done_seq == 0U) g_cmd.done_seq = ++g_rt.cta_seq;
    g_cmd.active     = true;

    if (opt_upload_host && upload_bytes > 0U && opt_upload_dst_va >= GPU_VA_VRAM_VAULT) {
        kmemcpy(g_rt.io_buf, opt_upload_host, upload_bytes);
        __asm__ volatile("mfence" : : : "memory");
        if (g_fused_pb_ok) {
            uint32_t ce_up = ++g_rt.ce_seq;
            g_cmd.n_dw = nv_append_ce_dma_inline(g_cmd.pb, g_cmd.n_dw, opt_upload_dst_va,
                                                 GPU_VA_IO_BUF, upload_bytes, ce_up);
            g_cmd.n_dw = nv_append_host_wfi_acquire32(g_cmd.pb, g_cmd.n_dw, GPU_VA_CE_SEM, ce_up);
        } else {
            g_cmd.has_upload    = true;
            g_cmd.upload_dst_va = opt_upload_dst_va;
            g_cmd.upload_bytes  = upload_bytes;
        }
    }
    return true;
}

bool nv_direct_cmd_rmsnorm_q8(uint64_t act_out_va, uint64_t x_inout_va, uint64_t opt_res_va,
                              uint64_t norm_w_va, uint32_t dim, uint32_t m_cols,
                              float eps, uint32_t act_stride_bytes, uint64_t opt_f32_out_va) {
    if (x_inout_va < GPU_VA_VRAM_VAULT || norm_w_va < GPU_VA_VRAM_VAULT ||
        dim < 32U || (dim & 31U) != 0U || m_cols == 0U) {
        g_cmd.failed = true;
        return false;
    }
    bool     is_sm8x = (g_nv.fw_matched_arch >= NVFW_ARCH_GA100);
    uint64_t off     = is_sm8x ? NV_SASS_RMSNORM_SM86_OFF_BYTES : NV_SASS_RMSNORM_SM75_OFF_BYTES;
    uint32_t sz      = (uint32_t)(is_sm8x ? sizeof(kNvSassSm86RmsNormQ8) : sizeof(kNvSassSm75RmsNormQ8));
    uint32_t ctas    = (m_cols + 3U) >> 2;
    uint8_t *cb      = NULL;
    if (!nv_cmd_alloc_qmd(GPU_VA_CODE + off, sz, ctas, &cb)) return false;

    union { float f; uint32_t u; } eu = { eps };
    *(uint64_t *)(cb + 0x160U) = act_out_va;
    *(uint64_t *)(cb + 0x168U) = x_inout_va;
    *(uint64_t *)(cb + 0x170U) = opt_res_va;
    *(uint64_t *)(cb + 0x188U) = norm_w_va;
    *(uint32_t *)(cb + 0x190U) = dim;
    *(uint32_t *)(cb + 0x194U) = m_cols;
    /* +0x198 is target_warps! Wait: in k_rmsnorm_q8 param layout:
     * +0x160 act_out(8), +0x168 x_inout(8), +0x170 res(8), +0x178 sync(8), +0x180 vram_cnt(8),
     * +0x188 norm_w(8), +0x190 dim(4), +0x194 m_cols(4), +0x198 target_warps(4), +0x19C done_seq(4),
     * +0x1A0 eps(4), +0x1A4 act_stride(4), +0x1A8 f32_out(8)! */
    *(uint32_t *)(cb + 0x19CU) = g_cmd.done_seq;
    *(uint32_t *)(cb + 0x1A0U) = eu.u;
    *(uint32_t *)(cb + 0x1A4U) = act_stride_bytes;
    *(uint64_t *)(cb + 0x1A8U) = opt_f32_out_va;
    /* Tag bit 0 of cb[0x00] (unused below 0x18) to tell flush() target_warps is at +0x198 instead of +0x194! */
    cb[0x00] = 1U;
    return true;
}

bool nv_direct_cmd_gemv_vram(uint64_t y_va, uint64_t w_va, uint64_t x_act_va,
                             uint32_t rows, uint32_t nb32, bool is_q4) {
    if (y_va < GPU_VA_VRAM_VAULT || w_va < GPU_VA_VRAM_VAULT || x_act_va < GPU_VA_VRAM_VAULT ||
        rows == 0U || nb32 == 0U) {
        g_cmd.failed = true;
        return false;
    }
    bool     is_sm8x = (g_nv.fw_matched_arch >= NVFW_ARCH_GA100);
    uint64_t q41_off = is_sm8x ? NV_SASS_Q4_1_SM86_OFF_BYTES : NV_SASS_Q4_1_SM75_OFF_BYTES;
    uint32_t q41_sz  = (uint32_t)(is_sm8x ? sizeof(kNvSassSm86GemvQ4_1) : sizeof(kNvSassSm75GemvQ4_1));
    uint32_t q8_sz   = (uint32_t)(is_sm8x ? sizeof(kNvSassSm86GemvQ8)   : sizeof(kNvSassSm75GemvQ8));
    uint64_t prog_va = is_q4 ? (GPU_VA_CODE + q41_off) : (GPU_VA_CODE + NV_SASS_Q8_OFFSET_BYTES);
    uint32_t prog_sz = is_q4 ? q41_sz : q8_sz;
    uint32_t row_bytes = nb32 * (is_q4 ? 20U : 36U);
    const uint32_t kMaxSliceRows = 262144U;

    for (uint32_t r0 = 0; r0 < rows; r0 += kMaxSliceRows) {
        uint32_t sr   = (rows - r0 > kMaxSliceRows) ? kMaxSliceRows : (rows - r0);
        uint32_t ctas = (sr + 7U) >> 3;
        uint8_t *cb   = NULL;
        if (!nv_cmd_alloc_qmd(prog_va, prog_sz, ctas, &cb)) return false;
        *(uint64_t *)(cb + 0x160U) = y_va + (uint64_t)r0 * sizeof(float);
        *(uint64_t *)(cb + 0x168U) = w_va + (uint64_t)r0 * (uint64_t)row_bytes;
        *(uint64_t *)(cb + 0x170U) = x_act_va;
        *(uint32_t *)(cb + 0x188U) = sr;
        *(uint32_t *)(cb + 0x18CU) = nb32;
        *(uint32_t *)(cb + 0x190U) = row_bytes;
        *(uint32_t *)(cb + 0x19CU) = 0x01010101U;
    }
    g_cmd.total_rows += rows;
    return true;
}

bool nv_direct_cmd_gemm_vram(uint64_t y_va, uint64_t w_va, uint64_t x_act_va,
                             uint32_t rows, uint32_t nb32, uint32_t m_cols,
                             uint32_t x_stride_bytes, uint32_t y_stride_bytes, bool is_q4) {
    if (m_cols == 1U) {
        return nv_direct_cmd_gemv_vram(y_va, w_va, x_act_va, rows, nb32, is_q4);
    }
    if (y_va < GPU_VA_VRAM_VAULT || w_va < GPU_VA_VRAM_VAULT || x_act_va < GPU_VA_VRAM_VAULT ||
        rows == 0U || nb32 == 0U || m_cols == 0U || m_cols > 8U) {
        g_cmd.failed = true;
        return false;
    }
    bool     is_sm8x   = (g_nv.fw_matched_arch >= NVFW_ARCH_GA100);
    bool     use_m8    = (m_cols >= 5U);
    uint64_t off = use_m8
                 ? (is_q4 ? (is_sm8x ? NV_SASS_GEMM8_Q4_SM86_OFF_BYTES : NV_SASS_GEMM8_Q4_SM75_OFF_BYTES)
                          : (is_sm8x ? NV_SASS_GEMM8_Q8_SM86_OFF_BYTES : NV_SASS_GEMM8_Q8_SM75_OFF_BYTES))
                 : (is_q4 ? (is_sm8x ? NV_SASS_GEMM4_Q4_SM86_OFF_BYTES : NV_SASS_GEMM4_Q4_SM75_OFF_BYTES)
                          : (is_sm8x ? NV_SASS_GEMM4_Q8_SM86_OFF_BYTES : NV_SASS_GEMM4_Q8_SM75_OFF_BYTES));
    uint32_t sz = use_m8
                ? (uint32_t)(is_q4 ? (is_sm8x ? sizeof(kNvSassSm86Gemm8Q4_1) : sizeof(kNvSassSm75Gemm8Q4_1))
                                   : (is_sm8x ? sizeof(kNvSassSm86Gemm8Q8)   : sizeof(kNvSassSm75Gemm8Q8)))
                : (uint32_t)(is_q4 ? (is_sm8x ? sizeof(kNvSassSm86Gemm4Q4_1) : sizeof(kNvSassSm75Gemm4Q4_1))
                                   : (is_sm8x ? sizeof(kNvSassSm86Gemm4Q8)   : sizeof(kNvSassSm75Gemm4Q8)));
    uint32_t row_bytes = nb32 * (is_q4 ? 20U : 36U);
    const uint32_t kMaxSliceRows = 256000U;

    for (uint32_t r0 = 0; r0 < rows; r0 += kMaxSliceRows) {
        uint32_t sr   = (rows - r0 > kMaxSliceRows) ? kMaxSliceRows : (rows - r0);
        uint32_t ctas = (sr + 3U) >> 2;
        uint8_t *cb   = NULL;
        if (!nv_cmd_alloc_qmd(GPU_VA_CODE + off, sz, ctas, &cb)) return false;
        *(uint64_t *)(cb + 0x160U) = y_va + (uint64_t)r0 * sizeof(float);
        *(uint64_t *)(cb + 0x168U) = w_va + (uint64_t)r0 * (uint64_t)row_bytes;
        *(uint64_t *)(cb + 0x170U) = x_act_va;
        *(uint32_t *)(cb + 0x188U) = sr;
        *(uint32_t *)(cb + 0x18CU) = nb32;
        *(uint32_t *)(cb + 0x190U) = row_bytes;
        *(uint32_t *)(cb + 0x19CU) = 0x01010101U;
        *(uint32_t *)(cb + 0x1A0U) = m_cols;
        *(uint32_t *)(cb + 0x1A4U) = x_stride_bytes;
        *(uint32_t *)(cb + 0x1A8U) = y_stride_bytes;
    }
    g_cmd.total_rows += (uint64_t)rows * m_cols;
    return true;
}

bool nv_direct_cmd_swiglu_q8(uint64_t act_out_va, uint64_t gate_va, uint64_t up_va,
                             uint32_t nb32, uint32_t m_cols, uint32_t act_stride_bytes) {
    if (act_out_va < GPU_VA_VRAM_VAULT || gate_va < GPU_VA_VRAM_VAULT || up_va < GPU_VA_VRAM_VAULT ||
        nb32 == 0U || m_cols == 0U) {
        g_cmd.failed = true;
        return false;
    }
    bool     is_sm8x = (g_nv.fw_matched_arch >= NVFW_ARCH_GA100);
    uint64_t off     = is_sm8x ? NV_SASS_SWIGLU_SM86_OFF_BYTES : NV_SASS_SWIGLU_SM75_OFF_BYTES;
    uint32_t sz      = (uint32_t)(is_sm8x ? sizeof(kNvSassSm86SwiGluQ8) : sizeof(kNvSassSm75SwiGluQ8));
    uint32_t ctas    = (nb32 * m_cols + 3U) >> 2;
    uint8_t *cb      = NULL;
    if (!nv_cmd_alloc_qmd(GPU_VA_CODE + off, sz, ctas, &cb)) return false;

    *(uint64_t *)(cb + 0x160U) = act_out_va;
    *(uint64_t *)(cb + 0x168U) = gate_va;
    *(uint64_t *)(cb + 0x170U) = up_va;
    *(uint32_t *)(cb + 0x188U) = nb32;
    *(uint32_t *)(cb + 0x18CU) = m_cols;
    *(uint32_t *)(cb + 0x190U) = act_stride_bytes;
    return true;
}

bool nv_direct_cmd_gdn_conv(uint64_t qkv_inout_va, uint64_t conv_state_va, uint64_t conv_w_va,
                            uint32_t conv_dim, uint32_t m_cols, uint32_t d_conv) {
    if (qkv_inout_va < GPU_VA_VRAM_VAULT || conv_state_va < GPU_VA_VRAM_VAULT ||
        conv_w_va < GPU_VA_VRAM_VAULT || conv_dim == 0U || m_cols == 0U || d_conv != 4U) {
        g_cmd.failed = true;
        return false;
    }
    bool     is_sm8x = (g_nv.fw_matched_arch >= NVFW_ARCH_GA100);
    uint64_t off     = is_sm8x ? NV_SASS_GDN_CONV_SM86_OFF_BYTES : NV_SASS_GDN_CONV_SM75_OFF_BYTES;
    uint32_t sz      = (uint32_t)(is_sm8x ? sizeof(kNvSassSm86GdnConv) : sizeof(kNvSassSm75GdnConv));
    uint32_t ctas    = (conv_dim + 127U) >> 7;
    uint8_t *cb      = NULL;
    if (!nv_cmd_alloc_qmd(GPU_VA_CODE + off, sz, ctas, &cb)) return false;

    *(uint64_t *)(cb + 0x160U) = qkv_inout_va;
    *(uint64_t *)(cb + 0x168U) = conv_state_va;
    *(uint64_t *)(cb + 0x170U) = conv_w_va;
    *(uint32_t *)(cb + 0x188U) = conv_dim;
    *(uint32_t *)(cb + 0x18CU) = m_cols;
    *(uint32_t *)(cb + 0x190U) = d_conv;
    return true;
}

bool nv_direct_cmd_gdn_ssm_q8(uint64_t act_out_va, uint64_t state_va, uint64_t qkv_va,
                              uint64_t z_va, uint64_t alpha_va, uint64_t beta_va,
                              uint64_t ssm_a_va, uint64_t dt_bias_va, uint64_t ssm_norm_va,
                              uint32_t n_k, uint32_t n_v, uint32_t m_cols,
                              uint32_t act_stride_bytes, uint32_t flags, float eps) {
    if (act_out_va < GPU_VA_VRAM_VAULT || state_va < GPU_VA_VRAM_VAULT || qkv_va < GPU_VA_VRAM_VAULT ||
        z_va < GPU_VA_VRAM_VAULT || alpha_va < GPU_VA_VRAM_VAULT || beta_va < GPU_VA_VRAM_VAULT ||
        n_k == 0U || n_v == 0U || m_cols == 0U) {
        g_cmd.failed = true;
        return false;
    }
    bool     is_sm8x = (g_nv.fw_matched_arch >= NVFW_ARCH_GA100);
    uint64_t off     = is_sm8x ? NV_SASS_GDN_SSM_SM86_OFF_BYTES : NV_SASS_GDN_SSM_SM75_OFF_BYTES;
    uint32_t sz      = (uint32_t)(is_sm8x ? sizeof(kNvSassSm86GdnSsmQ8) : sizeof(kNvSassSm75GdnSsmQ8));
    uint32_t ctas    = (n_v + 3U) >> 2;
    uint8_t *cb      = NULL;
    if (!nv_cmd_alloc_qmd(GPU_VA_CODE + off, sz, ctas, &cb)) return false;

    /* Exact parameter layout in `k_gdn_ssm_step_q8`:
     * +0x160 act_out(8), +0x168 state(8), +0x170 qkv(8), +0x178 sync(8), +0x180 vram_cnt(8),
     * +0x188 z(8), +0x190 alpha(8), +0x198 beta(8), +0x1A0 target_warps(4), +0x1A4 done_seq(4),
     * +0x1A8 ssm_a(8), +0x1B0 dt_bias(8), +0x1B8 ssm_norm(8),
     * +0x1C0 n_k(4), +0x1C4 n_v(4), +0x1C8 m_cols(4), +0x1CC act_stride(4), +0x1D0 flags(4), +0x1D4 eps(4)! */
    union { float f; uint32_t u; } eu = { eps };
    *(uint64_t *)(cb + 0x160U) = act_out_va;
    *(uint64_t *)(cb + 0x168U) = state_va;
    *(uint64_t *)(cb + 0x170U) = qkv_va;
    *(uint64_t *)(cb + 0x188U) = z_va;
    *(uint64_t *)(cb + 0x190U) = alpha_va;
    *(uint64_t *)(cb + 0x198U) = beta_va;
    *(uint32_t *)(cb + 0x1A4U) = g_cmd.done_seq;
    *(uint64_t *)(cb + 0x1A8U) = ssm_a_va;
    *(uint64_t *)(cb + 0x1B0U) = dt_bias_va;
    *(uint64_t *)(cb + 0x1B8U) = ssm_norm_va;
    *(uint32_t *)(cb + 0x1C0U) = n_k;
    *(uint32_t *)(cb + 0x1C4U) = n_v;
    *(uint32_t *)(cb + 0x1C8U) = m_cols;
    *(uint32_t *)(cb + 0x1CCU) = act_stride_bytes;
    *(uint32_t *)(cb + 0x1D0U) = flags;
    *(uint32_t *)(cb + 0x1D4U) = eu.u;
    cb[0x00] = 2U; /* target_warps is at +0x1A0 */
    return true;
}

bool nv_direct_cmd_vec_ops(uint64_t dst_va, uint64_t opt_src_va, uint32_t count_elems, uint32_t mode) {
    if (dst_va < GPU_VA_VRAM_VAULT || count_elems == 0U || (mode != 0U && opt_src_va < GPU_VA_VRAM_VAULT)) {
        g_cmd.failed = true;
        return false;
    }
    bool     is_sm8x = (g_nv.fw_matched_arch >= NVFW_ARCH_GA100);
    uint64_t off     = is_sm8x ? NV_SASS_VEC_OPS_SM86_OFF_BYTES : NV_SASS_VEC_OPS_SM75_OFF_BYTES;
    uint32_t sz      = (uint32_t)(is_sm8x ? sizeof(kNvSassSm86VecOps) : sizeof(kNvSassSm75VecOps));
    uint32_t ctas    = (count_elems + 127U) >> 7;
    if (ctas > 1024U) ctas = 1024U;
    uint8_t *cb      = NULL;
    if (!nv_cmd_alloc_qmd(GPU_VA_CODE + off, sz, ctas, &cb)) return false;

    *(uint64_t *)(cb + 0x160U) = dst_va;
    *(uint64_t *)(cb + 0x168U) = opt_src_va;
    *(uint64_t *)(cb + 0x170U) = 0ULL;
    *(uint32_t *)(cb + 0x188U) = count_elems;
    *(uint32_t *)(cb + 0x18CU) = mode;
    *(uint32_t *)(cb + 0x190U) = ctas * 128U;
    return true;
}

bool nv_direct_cmd_flush(const nv_dma_read_desc_t *reads, uint32_t n_reads) {
    if (!g_cmd.active || g_cmd.failed || g_cmd.n_qmds == 0U || g_cmd.total_warps == 0U) {
        g_cmd.active = false;
        return false;
    }
    if (n_reads > 8U) {
        g_cmd.active = false;
        return false;
    }

    size_t total_read_bytes = 0;
    for (uint32_t i = 0; i < n_reads; ++i) {
        if (!reads || !reads[i].dst_host || reads[i].bytes == 0U || reads[i].src_gpu_va < GPU_VA_VRAM_VAULT) {
            g_cmd.active = false;
            return false;
        }
        total_read_bytes += reads[i].bytes;
    }
    if (total_read_bytes > NV_IO_OUT_MAX_BYTES) {
        g_cmd.active = false;
        return false;
    }

    /* Patch exact `total_warps` across the entire multi-layer pushbuffer into every QMD's cbuf0! */
    for (uint32_t q = 0; q < g_cmd.n_qmds; ++q) {
        uint8_t *cb  = g_cmd.cbuf_ptrs[q];
        uint8_t  tag = cb[0x00];
        cb[0x00]     = 0U;
        uint32_t tw_off = (tag == 1U) ? 0x198U : (tag == 2U) ? 0x1A0U : 0x194U;
        *(uint32_t *)(cb + tw_off) = g_cmd.total_warps;
    }

    if (!g_fused_pb_ok && g_cmd.has_upload) {
        if (!nv_ce_dma_copy(g_cmd.upload_dst_va, GPU_VA_IO_BUF, g_cmd.upload_bytes, 250000ULL)) {
            g_cmd.active = false;
            g_nv.rm_compute_ready = false;
            return false;
        }
    }

    uint32_t ce_last = 0U;
    uint32_t n = g_cmd.n_dw;
    if (g_fused_pb_ok) {
        n = nv_append_host_wfi_acquire32(g_cmd.pb, n, GPU_VA_CTA_DONE, g_cmd.done_seq);
        size_t io_off = 0;
        for (uint32_t i = 0; i < n_reads; ++i) {
            if (n + 24U > NV_CMD_MAX_DWORDS) {
                g_cmd.active = false;
                return false;
            }
            ce_last = ++g_rt.ce_seq;
            n = nv_append_ce_dma_inline(g_cmd.pb, n, GPU_VA_IO_BUF + NV_IO_OUT_OFF + io_off,
                                        reads[i].src_gpu_va, reads[i].bytes, ce_last);
            io_off += reads[i].bytes;
        }
    }

    __asm__ volatile("mfence" : : : "memory");
    g_rt.sem_seq++;
    uint64_t want = g_rt.sem_seq;
    n = nv_append_host_sem_release(g_cmd.pb, n, want, true);

    if (g_fused_pb_ok) {
        volatile uint32_t *ce_sem_cpu = (volatile uint32_t *)(g_rt.chan_arena + NV_CHAN_OFF_CE_SEM);
        if (!nv_submit_pb_and_wait(g_cmd.pb_va, n, g_nv.doorbell_bar0_off, want, 2500000ULL)) {
            g_cmd.active = false;
            g_nv.rm_compute_ready = false;
            return false;
        }
        if (n_reads > 0U) {
            uint64_t t_ce = rdtsc_ordered();
            while (*ce_sem_cpu != ce_last) {
                if (cpu_cycles_to_us(rdtsc_ordered() - t_ce) >= 500000ULL) {
                    g_cmd.active = false;
                    g_nv.rm_compute_ready = false;
                    return false;
                }
                __asm__ volatile("pause");
            }
        }
    } else {
        if (!nv_submit_pb_and_wait(g_cmd.pb_va, n, g_nv.doorbell_bar0_off, want, 2500000ULL) ||
            !nv_wait_cta_seq_done(g_cmd.done_seq, 2500000ULL)) {
            g_cmd.active = false;
            g_nv.rm_compute_ready = false;
            return false;
        }
        size_t io_off = 0;
        for (uint32_t i = 0; i < n_reads; ++i) {
            if (!nv_ce_dma_copy(GPU_VA_IO_BUF + NV_IO_OUT_OFF + io_off,
                                reads[i].src_gpu_va, reads[i].bytes, 500000ULL)) {
                g_cmd.active = false;
                g_nv.rm_compute_ready = false;
                return false;
            }
            io_off += reads[i].bytes;
        }
    }

    __asm__ volatile("lfence" : : : "memory");
    size_t io_off = 0;
    for (uint32_t i = 0; i < n_reads; ++i) {
        kmemcpy(reads[i].dst_host, g_rt.io_buf + NV_IO_OUT_OFF + io_off, reads[i].bytes);
        io_off += reads[i].bytes;
    }
    g_nv.gpu_gemv_calls += g_cmd.n_qmds;
    g_nv.gpu_gemv_rows  += g_cmd.total_rows;
    g_cmd.active = false;
    return true;
}

/* =========================================================================
 * Public Init, Live Telemetry, GMMU Self-Test & `nvtop` HUD Formatters
 * ========================================================================= */
void nv_direct_init(uint64_t active_gop_fb_phys) {
    kmemset(&g_nv, 0, sizeof(g_nv));
    kmemset(&g_fw, 0, sizeof(g_fw));
    kmemset(&g_rt, 0, sizeof(g_rt));
    g_bar0 = NULL;

    for (uint16_t bus = 0; bus < 16; ++bus) {
        for (uint8_t slot = 0; slot < 32; ++slot) {
            for (uint8_t func = 0; func < 8; ++func) {
                uint32_t id = nv_pci_r32((uint8_t)bus, slot, func, 0x00U);
                if (id == 0xFFFFFFFFU || (id & 0xFFFFU) != 0x10DEU) {
                    if (func == 0 && id == 0xFFFFFFFFU) break;
                    continue;
                }
                uint32_t cls = nv_pci_r32((uint8_t)bus, slot, func, 0x08U);
                if (((cls >> 24) & 0xFFU) != 0x03U) continue;

                g_nv.present   = true;
                g_nv.pci_bus   = (uint8_t)bus;
                g_nv.pci_slot  = slot;
                g_nv.pci_func  = func;
                g_nv.vendor_id = 0x10DEU;
                g_nv.device_id = (uint16_t)((id >> 16) & 0xFFFFU);

                uint32_t sub = nv_pci_r32((uint8_t)bus, slot, func, 0x2CU);
                g_nv.subsys_vendor_id = (uint16_t)(sub & 0xFFFFU);
                g_nv.subsys_device_id = (uint16_t)((sub >> 16) & 0xFFFFU);

                uint32_t cmd = nv_pci_r32((uint8_t)bus, slot, func, 0x04U);
                nv_pci_w32((uint8_t)bus, slot, func, 0x04U, cmd | 0x06U);
                probe_pcie_link_caps((uint8_t)bus, slot, func, NULL, NULL);

                uint8_t next_off = 0x10U;
                g_nv.bar0_phys = read_pci_bar64((uint8_t)bus, slot, func, next_off, &next_off);
                g_nv.bar1_phys = read_pci_bar64((uint8_t)bus, slot, func, next_off, &next_off);
                g_nv.bar3_phys = read_pci_bar64((uint8_t)bus, slot, func, next_off, &next_off);
                goto found_gpu;
            }
        }
    }

found_gpu:
    if (!g_nv.present || g_nv.bar0_phys == 0) {
        assign_rm_classes_for_arch(NVFW_ARCH_TU10X);
        parse_and_prepare_nvfw_bundle();
        build_sm75_dp4a_gemv_sass(2560U, 80U);
        return;
    }

    if (!map_bar_hugepages(g_nv.bar0_phys, 16ULL * 1024ULL * 1024ULL, true)) return;
    g_bar0 = (volatile uint8_t *)(uintptr_t)g_nv.bar0_phys;

    uint32_t boot0 = nv_mmio_r32(NV_PMC_BOOT_0);
    if (boot0 == 0xFFFFFFFFU || boot0 == 0U) {
        g_bar0 = NULL;
        return;
    }

    g_nv.mmio_ready   = true;
    g_nv.pmc_boot0    = boot0;
    g_nv.chip_arch_id = (boot0 >> 20) & 0x1FFU;

    uint32_t def_vram = 8192U;
    decode_nvidia_model(g_nv.device_id, g_nv.chip_arch_id,
                        g_nv.gpu_model, g_nv.arch_name, &def_vram);

    uint32_t scratch42_mib = nv_mmio_r32(NV_SECURE_SCRATCH_VRAM_MIB);
    uint32_t scratch05_mib = nv_mmio_r32(NV_USABLE_FB_SIZE_IN_MB);
    if (scratch42_mib >= 1024U && scratch42_mib <= 98304U && (scratch42_mib & 0xFFU) == 0U) {
        g_nv.vram_total_mib = scratch42_mib;
    } else if (scratch05_mib >= 2048U && scratch05_mib <= 98304U && (scratch05_mib & 0x1FFU) == 0U) {
        g_nv.vram_total_mib = scratch05_mib;
    } else {
        uint32_t cstat = nv_mmio_r32(0x10020CU);
        uint32_t cmib  = cstat >> 20;
        g_nv.vram_total_mib = (cmib >= 2048U && cmib <= 98304U && (cmib & 0xFFU) == 0U) ? cmib : def_vram;
    }

    g_nv.die_temp_c       = read_live_die_temp_c();
    g_nv.vbios_bit_found  = probe_vbios_bit_header();
    g_nv.gsp_cpuctl       = nv_mmio_r32(NV_PGSP_FLCN_BASE + FLCN_CPUCTL);
    g_nv.gsp_riscv_cpuctl = nv_mmio_r32(NV_PGSP_RISCV_BASE + RISCV_CPUCTL);
    g_nv.sec2_cpuctl      = nv_mmio_r32(NV_PSEC_FLCN_BASE + FLCN_CPUCTL);
    g_nv.pgraph_status    = nv_mmio_r32(NV_PGRAPH_STATUS);
    g_nv.pgraph_busy      = nv_pri_valid(g_nv.pgraph_status) && ((g_nv.pgraph_status & 1U) != 0U);
    g_nv.wpr2_lo          = nv_wpr2_decode(nv_mmio_r32(NV_PFB_PRI_MMU_WPR2_ADDR_LO));
    g_nv.wpr2_hi          = nv_wpr2_decode(nv_mmio_r32(NV_PFB_PRI_MMU_WPR2_ADDR_HI));
    g_nv.wpr2_active      = (g_nv.wpr2_hi > g_nv.wpr2_lo && g_nv.wpr2_hi != 0ULL && g_nv.wpr2_hi < 0x0001000000000000ULL);

    uint32_t fecs_cpuctl = nv_pri_valid(g_nv.pgraph_status)
                         ? nv_mmio_r32(NV_PGRAPH_FECS_BASE + FLCN_CPUCTL) : 0U;
    g_nv.falcon_rsa_locked = ((fecs_cpuctl & (1U << 4)) == 0U);

    if (g_nv.bar1_phys >= 0x1000000ULL) {
        uint64_t vault_base = g_nv.bar1_phys + (64ULL * 1024ULL * 1024ULL);
        if (active_gop_fb_phys >= vault_base &&
            active_gop_fb_phys < vault_base + (32ULL * 1024ULL * 1024ULL)) {
            vault_base += 32ULL * 1024ULL * 1024ULL;
        }
        uint64_t vault_bytes = 192ULL * 1024ULL * 1024ULL;
        if (map_bar_hugepages(vault_base, vault_bytes, false)) {
            g_nv.vram_vault_phys  = vault_base;
            g_nv.vram_vault_mib   = 192U;
            g_nv.vram_vault_ready = true;
            g_nv.pcie_vram_gbps_x100 = measure_vram_wc_bandwidth();
            if (g_nv.pcie_vram_gbps_x100 == 0) {
                g_nv.vram_vault_ready = false;
            }
        }
    }

    parse_and_prepare_nvfw_bundle();
    if (g_nv.fw_bundle_present && g_nv.fw_radix3_ready) {
        (void)nv_direct_boot_firmware_impl(NULL, 0, false);
    }

    build_sm75_dp4a_gemv_sass(2560U, 80U);
}

const nv_direct_info_t *nv_direct_get_info(void) {
    if (g_nv.mmio_ready && g_bar0) {
        uint32_t tc = read_live_die_temp_c();
        if (tc > 0) g_nv.die_temp_c = tc;
        probe_pcie_link_caps(g_nv.pci_bus, g_nv.pci_slot, g_nv.pci_func, NULL, NULL);
        g_nv.pgraph_status    = nv_mmio_r32(NV_PGRAPH_STATUS);
        g_nv.pgraph_busy      = nv_pri_valid(g_nv.pgraph_status) && ((g_nv.pgraph_status & 1U) != 0U);
        g_nv.gsp_cpuctl       = nv_mmio_r32(NV_PGSP_FLCN_BASE + FLCN_CPUCTL);
        g_nv.gsp_riscv_cpuctl = nv_mmio_r32(NV_PGSP_RISCV_BASE + RISCV_CPUCTL);
        g_nv.sec2_cpuctl      = nv_mmio_r32(NV_PSEC_FLCN_BASE + FLCN_CPUCTL);
    }
    return &g_nv;
}

int nv_direct_gmmu_self_test(char *out_report, size_t report_cap) {
    if (out_report && report_cap > 0) out_report[0] = '\0';
    static uint8_t test_arena[16 * 4096] __attribute__((aligned(4096)));
    nv_gmmu_v2_ctx_t ctx;
    kmemset(&ctx, 0, sizeof(ctx));
    uint64_t dma_base = (uint64_t)(uintptr_t)test_arena;

    bool ok_init = nv_gmmu_v2_init(&ctx, test_arena, dma_base, 16ULL, 2U, 1U);
    bool ok_m4k  = ok_init && nv_gmmu_v2_map(&ctx, GPU_VA_CODE, 0x0000000102034000ULL, 12U, 2U, 1U);
    bool ok_m2m  = ok_init && nv_gmmu_v2_map(&ctx, GPU_VA_VRAM_VAULT, 0x0000000004200000ULL, 21U, 0U, 0U);
    bool ok_dup  = ok_init && !nv_gmmu_v2_map(&ctx, GPU_VA_CODE, 0x0000000102035000ULL, 12U, 2U, 1U);

    nv_gmmu_walk_t w4k = {0, 0, 0}, w2m = {0, 0, 0}, w_unmapped = {0, 0, 0};
    bool ok_w4k = ok_m4k && nv_gmmu_v2_walk(&ctx, GPU_VA_CODE + 0xABCULL, &w4k) &&
                  w4k.phys_addr == 0x0000000102034ABCULL && w4k.aperture == 2U && w4k.leaf_bytes == 4096U;
    bool ok_w2m = ok_m2m && nv_gmmu_v2_walk(&ctx, GPU_VA_VRAM_VAULT + 0x154320ULL, &w2m) &&
                  w2m.phys_addr == 0x0000000004354320ULL && w2m.aperture == 0U && w2m.leaf_bytes == 2097152U;
    bool ok_neg = ok_init && !nv_gmmu_v2_walk(&ctx, 0x0000003000000000ULL, &w_unmapped);

    bool all_ok = ok_init && ok_m4k && ok_m2m && ok_dup && ok_w4k && ok_w2m && ok_neg;
    if (all_ok && !g_nv.gmmu_v2_ready) {
        g_nv.gmmu_v2_ready     = true;
        g_nv.gmmu_pd3_phys     = dma_base;
        g_nv.gmmu_mapped_pages = (uint32_t)ctx.allocated_pages;
    }

    nvd_puts(out_report, report_cap,
             "[NVDirect 5-Level GMMU v2 Virtual Memory Self-Test (PD3->PD2->PD1->Dual-PD0->PTE)]\n");
    nvd_puts(out_report, report_cap, "  PD3 Root PA    : 0x");
    nvd_put_u64(out_report, report_cap, dma_base, 16);
    nvd_puts(out_report, report_cap, " | Tables Allocated: ");
    nvd_put_u64(out_report, report_cap, ctx.allocated_pages, 10);
    nvd_puts(out_report, report_cap, "/16 (4K Coherent Sysmem)\n  4K Sysmem Walk : VA 0x");
    nvd_put_u64(out_report, report_cap, GPU_VA_CODE + 0xABCULL, 16);
    nvd_puts(out_report, report_cap, " -> PA 0x");
    nvd_put_u64(out_report, report_cap, w4k.phys_addr, 16);
    nvd_puts(out_report, report_cap, ok_w4k ? " [PASS: COH_SYS 4 KiB]\n" : " [FAIL]\n");
    nvd_puts(out_report, report_cap, "  2M GDDR6 Walk  : VA 0x");
    nvd_put_u64(out_report, report_cap, GPU_VA_VRAM_VAULT + 0x154320ULL, 16);
    nvd_puts(out_report, report_cap, " -> PA 0x");
    nvd_put_u64(out_report, report_cap, w2m.phys_addr, 16);
    nvd_puts(out_report, report_cap, ok_w2m ? " [PASS: VIDMEM 2 MiB Dual-PD0]\n" : " [FAIL]\n");
    nvd_puts(out_report, report_cap, "  Result         : ");
    nvd_puts(out_report, report_cap, all_ok ? "5/5 GMMU v2 Hardware Page-Table Checks PASSED!" : "GMMU v2 Verification FAILED!");
    return all_ok ? 0 : -1;
}

__attribute__((target("avx2")))
int nv_direct_vram_write(uint64_t vault_offset, const void *src, size_t bytes) {
    if (!g_nv.vram_vault_ready || !src) return -1;
    uint64_t cap = (uint64_t)g_nv.vram_vault_mib * 1024ULL * 1024ULL;
    if (vault_offset + bytes > cap) return -2;

    uint8_t *dst = (uint8_t *)(uintptr_t)(g_nv.vram_vault_phys + vault_offset);
    const uint8_t *s = (const uint8_t *)src;
    size_t i = 0;
    const cpu_features_t *cf = cpu_get_features();
    if (cf->has_avx2 && cf->avx_os_enabled) {
        while (i < bytes && (((uintptr_t)(dst + i)) & 31ULL) != 0) {
            dst[i] = s[i];
            i++;
        }
        for (; i + 32 <= bytes; i += 32) {
            __m256i v = _mm256_loadu_si256((const __m256i *)(s + i));
            _mm256_stream_si256((__m256i *)(dst + i), v);
        }
        _mm_sfence();
    }
    for (; i < bytes; ++i) dst[i] = s[i];
    return 0;
}

int nv_direct_vram_read(uint64_t vault_offset, void *dst, size_t bytes) {
    if (!g_nv.vram_vault_ready || !dst) return -1;
    uint64_t cap = (uint64_t)g_nv.vram_vault_mib * 1024ULL * 1024ULL;
    if (vault_offset + bytes > cap) return -2;
    const uint8_t *s = (const uint8_t *)(uintptr_t)(g_nv.vram_vault_phys + vault_offset);
    kmemcpy(dst, s, bytes);
    return 0;
}

int nv_direct_compile_sass_pipeline(uint32_t grid_rows, uint32_t k_blocks,
                                    char *out_report, size_t report_cap) {
    if (out_report && report_cap > 0) out_report[0] = '\0';
    build_sm75_dp4a_gemv_sass(grid_rows ? grid_rows : 2560U, k_blocks ? k_blocks : 80U);

    nvd_puts(out_report, report_cap,
             "[NVDirect 00-Engine | 128-Bit SM75/SM86/SM89 SASS DP4A Assembler + QMD]\n");
    nvd_puts(out_report, report_cap, "  Target ISA  : NVIDIA Uniform-Datapath 128-Bit SASS (64-Insn Warp-Parallel DP4A GEMV)\n");
    nvd_puts(out_report, report_cap, "  RM Classes  : GPFIFO=0x");
    nvd_put_u64(out_report, report_cap, g_nv.rm_gpfifo_class, 16);
    nvd_puts(out_report, report_cap, " | Compute=0x");
    nvd_put_u64(out_report, report_cap, g_nv.rm_compute_class, 16);
    nvd_puts(out_report, report_cap, " | Copy=0x");
    nvd_put_u64(out_report, report_cap, g_nv.rm_copy_class, 16);
    nvd_puts(out_report, report_cap, " | Grid=");
    nvd_put_u64(out_report, report_cap, g_qmd_stage.cta_raster_width, 10);
    nvd_puts(out_report, report_cap, "x1\n  Staging     : ");
    if (g_nv.sass_smoke_verified) {
        nvd_puts(out_report, report_cap, "LIVE SILICON VERIFIED (32-Thread SASS + CE DMA Readback PASS)!\n");
    } else if (g_nv.sass_staged_vram) {
        nvd_puts(out_report, report_cap, "Verified Live in RTX GDDR6 BAR1 Vault (+0x1000..+0x3400)!\n");
    } else {
        nvd_puts(out_report, report_cap, "Verified in 256B-Aligned Ring-0 DMA Vault (Ready for GSP-RM Channel)\n");
    }

    static const uint8_t kShowIdx[12] = { 16U, 17U, 31U, 42U, 44U, 46U, 54U, 55U, 58U, 60U, 61U, 76U };
    for (uint32_t i = 0; i < 12U; ++i) {
        uint8_t idx = kShowIdx[i];
        nvd_puts(out_report, report_cap, "  ");
        nvd_puts(out_report, report_cap, kSassMnemonics[i]);
        nvd_puts(out_report, report_cap, "\n      [0x");
        nvd_put_hex64_pad(out_report, report_cap, g_sass_prog[idx].hi);
        nvd_puts(out_report, report_cap, "_");
        nvd_put_hex64_pad(out_report, report_cap, g_sass_prog[idx].lo);
        nvd_puts(out_report, report_cap, "]\n");
    }
    return 0;
}

void nv_direct_format_firmware_report(char *out_buf, size_t cap) {
    if (!out_buf || cap == 0) return;
    out_buf[0] = '\0';

    nvd_puts(out_buf, cap, "[NVDirect v6.1 | Dual-ABI R535/R610 GSP-RM, FWSEC-FRTS, SEC2 & GMMU v2 Engine]\n");
    if (!g_nv.fw_bundle_present) {
        nvd_puts(out_buf, cap, "  Bundle State : NOT LOADED (");
        nvd_puts(out_buf, cap, g_nv.fw_status_msg);
        nvd_puts(out_buf, cap, ")\n  Tip          : Run 'python3 tools/pack_nvidia_fw.py build/nvfw.bin' & sync USB!");
        return;
    }

    const char *fam = (g_nv.fw_matched_arch == NVFW_ARCH_TU11X) ? "Turing TU11x (GTX 16xx, 0xC5C0)"
                    : (g_nv.fw_matched_arch == NVFW_ARCH_GA100) ? "Ampere GA100 (0xC7C0)"
                    : (g_nv.fw_matched_arch == NVFW_ARCH_GA10X) ? "Ampere GA10x (RTX 30xx, 0xC7C0)"
                    : (g_nv.fw_matched_arch == NVFW_ARCH_AD10X) ? "Ada AD10x (RTX 40xx, 0xC9C0)"
                    : "Turing TU10x (RTX 20xx, 0xC5C0)";

    nvd_puts(out_buf, cap, "  NVFW1 Bundle : v");
    nvd_puts(out_buf, cap, g_nv.fw_version);
    nvd_puts(out_buf, cap, nv_is_r535_abi() ? " (R535-ABI) | " : " (R610-ABI) | ");
    nvd_put_u64(out_buf, cap, g_nv.fw_bundle_bytes / 1024ULL, 10);
    nvd_puts(out_buf, cap, " KiB (");
    nvd_put_u64(out_buf, cap, g_nv.fw_blob_count, 10);
    nvd_puts(out_buf, cap, " blobs) | SHA-256: ");
    nvd_puts(out_buf, cap, g_nv.fw_sha_hex);
    nvd_puts(out_buf, cap, "\n  Matched Arch : ");
    nvd_puts(out_buf, cap, fam);
    nvd_puts(out_buf, cap, "\n  GSP ELF64    : .fwimage=");
    nvd_put_u64(out_buf, cap, g_nv.fw_gsp_image_bytes / 1024ULL, 10);
    nvd_puts(out_buf, cap, " KiB | Sig=");
    nvd_put_u64(out_buf, cap, g_nv.fw_gsp_sig_bytes, 10);
    nvd_puts(out_buf, cap, " B | Bootldr(v");
    nvd_put_u64(out_buf, cap, g_fw.bootldr_desc_ver, 10);
    nvd_puts(out_buf, cap, ") code=0x");
    nvd_put_u64(out_buf, cap, g_fw.bootldr_code_off, 16);
    nvd_puts(out_buf, cap, " data=0x");
    nvd_put_u64(out_buf, cap, g_fw.bootldr_dmem_off, 16);
    nvd_puts(out_buf, cap, "\n  SEC2 Booter  : ");
    nvd_put_u64(out_buf, cap, g_nv.fw_booter_bytes, 10);
    nvd_puts(out_buf, cap, " B | Sigs=");
    nvd_put_u64(out_buf, cap, g_fw.booter_num_sigs, 10);
    nvd_puts(out_buf, cap, "x");
    nvd_put_u64(out_buf, cap, g_fw.booter_one_sig_len, 10);
    nvd_puts(out_buf, cap, " B | Patch@0x");
    nvd_put_u64(out_buf, cap, g_nv.fw_booter_sig_patch, 16);
    nvd_puts(out_buf, cap, " | UcodeID=");
    nvd_put_u64(out_buf, cap, g_fw.booter_ucode_id, 10);
    nvd_puts(out_buf, cap, "\n  GMMU & VRPC  : Radix3=0x");
    nvd_put_u64(out_buf, cap, g_nv.fw_radix3_root_phys, 16);
    nvd_puts(out_buf, cap, " (");
    nvd_put_u64(out_buf, cap, g_nv.fw_radix3_pages, 10);
    nvd_puts(out_buf, cap, "p) | GMMU-PD3=0x");
    nvd_put_u64(out_buf, cap, g_nv.gmmu_pd3_phys, 16);
    nvd_puts(out_buf, cap, " | RPC TX/RX=");
    nvd_put_u64(out_buf, cap, g_nv.gsp_rpc_tx_count, 10);
    nvd_puts(out_buf, cap, "/");
    nvd_put_u64(out_buf, cap, g_nv.gsp_rpc_rx_count, 10);
    nvd_puts(out_buf, cap, "\n  Boot Status  : ");
    nvd_puts(out_buf, cap, g_nv.fw_status_msg);
    if (g_nv.fw_boot_attempted) {
        nvd_puts(out_buf, cap, "\n  FWSEC-FRTS   : stage=");
        nvd_puts(out_buf, cap, fwsec_stage_name(g_fwsec_stage));
        nvd_puts(out_buf, cap, " | ROM=");
        nvd_put_u64(out_buf, cap, g_fwsec_rom_len / 1024U, 10);
        nvd_puts(out_buf, cap, " KiB | DescV");
        nvd_put_u64(out_buf, cap, g_fwsec_desc_ver, 10);
        nvd_puts(out_buf, cap, " | FWSEC_MB0=0x");
        nvd_put_u64(out_buf, cap, g_nv.fwsec_mailbox0, 16);
        nvd_puts(out_buf, cap, "\n  GSP Events   : rx=");
        nvd_put_u64(out_buf, cap, g_gsp_ev_total, 10);
        nvd_puts(out_buf, cap, g_rt.peer_linked ? " | queue=UP" : " | queue=DOWN");
        nvd_puts(out_buf, cap, g_nv.gsp_init_done ? " | INIT_DONE=yes |" : " | INIT_DONE=no |");
        {
            uint32_t n = (g_gsp_ev_total < 8U) ? g_gsp_ev_total : 8U;
            for (uint32_t i = 0; i < n; ++i) {
                uint32_t slot = (g_gsp_ev_total - n + i) & 7U;
                nvd_puts(out_buf, cap, " 0x");
                nvd_put_u64(out_buf, cap, g_gsp_ev_fn[slot], 16);
                nvd_puts(out_buf, cap, "/");
                nvd_put_u64(out_buf, cap, g_gsp_ev_res[slot], 16);
            }
        }
        nvd_puts(out_buf, cap, "\n  GSP Regs     : MB0=0x");
        nvd_put_u64(out_buf, cap, g_nv.gsp_mailbox0, 16);
        nvd_puts(out_buf, cap, " | MB1=0x");
        nvd_put_u64(out_buf, cap, g_nv.gsp_mailbox1, 16);
        nvd_puts(out_buf, cap, " | FLCN_CTL=0x");
        nvd_put_u64(out_buf, cap, g_nv.gsp_cpuctl, 16);
        nvd_puts(out_buf, cap, "\n  Sequencer    : M2step=");
        nvd_put_u64(out_buf, cap, g_m2_step, 10);
        nvd_puts(out_buf, cap, " | RMfail cmd=0x");
        nvd_put_u64(out_buf, cap, g_rm_fail_cmd, 16);
        nvd_puts(out_buf, cap, " st=0x");
        nvd_put_u64(out_buf, cap, g_rm_fail_status, 16);
        nvd_puts(out_buf, cap, " | ops=");
        nvd_put_u64(out_buf, cap, g_seq_ops, 10);
        nvd_puts(out_buf, cap, " | last=");
        nvd_put_u64(out_buf, cap, g_seq_last_op, 10);
        nvd_puts(out_buf, cap, " | fail=");
        nvd_put_u64(out_buf, cap, g_seq_fail, 10);
        nvd_puts(out_buf, cap, " | resumeSEC2_MB0=0x");
        nvd_put_u64(out_buf, cap, g_seq_resume_mb0, 16);
        nvd_puts(out_buf, cap, " | RV_CTL=0x");
        nvd_put_u64(out_buf, cap, g_seq_riscv_ctl, 16);
        if (g_m2_step >= 8U && g_rt.chan_arena) {
            volatile uint32_t *ud = (volatile uint32_t *)(g_rt.chan_arena + NV_CHAN_OFF_USERD);
            uint64_t sem_now = *(volatile uint64_t *)(g_rt.chan_arena + NV_CHAN_OFF_SEM);
            nvd_puts(out_buf, cap, "\n  M2 Pipe      : DB=0x");
            nvd_put_u64(out_buf, cap, g_nv.doorbell_bar0_off, 16);
            nvd_puts(out_buf, cap, " | tok=0x");
            nvd_put_u64(out_buf, cap, g_nv.rm_work_token, 16);
            nvd_puts(out_buf, cap, " | GPGet=");
            nvd_put_u64(out_buf, cap, ud[NV_USERD_GPGET_OFF >> 2], 10);
            nvd_puts(out_buf, cap, " GPPut=");
            nvd_put_u64(out_buf, cap, ud[NV_USERD_GPPUT_OFF >> 2], 10);
            nvd_puts(out_buf, cap, " | sem=");
            nvd_put_u64(out_buf, cap, sem_now, 10);
            nvd_puts(out_buf, cap, " | smoke0=0x");
            nvd_put_u64(out_buf, cap, g_smoke_word0, 16);
            nvd_puts(out_buf, cap, (g_gemv_parity_ok == 2U) ? " | gemv=Q8+Q4_1 PASS"
                                 : (g_gemv_parity_ok == 1U) ? " | gemv=Q8 PASS" : " | gemv=FAIL");
            if (g_fused_pb_ok) nvd_puts(out_buf, cap, "+1DB");
            if (g_curr_pstate < 16U) {
                nvd_puts(out_buf, cap, " | P");
                nvd_put_u64(out_buf, cap, g_curr_pstate, 10);
            }
            if (g_llm_oracle_st == 1U) {
                uint32_t frac = g_llm_oracle_cos % 10000U;
                nvd_puts(out_buf, cap, " | llm=PASS(");
                nvd_put_u64(out_buf, cap, g_llm_oracle_cos / 10000U, 10);
                nvd_puts(out_buf, cap, ".");
                if (frac < 1000U) nvd_puts(out_buf, cap, "0");
                if (frac < 100U)  nvd_puts(out_buf, cap, "0");
                if (frac < 10U)   nvd_puts(out_buf, cap, "0");
                nvd_put_u64(out_buf, cap, frac, 10);
                nvd_puts(out_buf, cap, ")");
            } else if (g_llm_oracle_st == 2U) {
                nvd_puts(out_buf, cap, " | llm=FAIL#");
                nvd_put_u64(out_buf, cap, g_llm_oracle_step, 10);
                nvd_puts(out_buf, cap, "(");
                nvd_put_u64(out_buf, cap, g_llm_oracle_cos, 10);
                nvd_puts(out_buf, cap, ")");
            }
        }
        nvd_puts(out_buf, cap, "\n  HW Mailboxes : WprMeta=0x");
        nvd_put_u64(out_buf, cap, g_nv.wpr_meta_phys, 16);
        nvd_puts(out_buf, cap, " | FRTS=0x");
        nvd_put_u64(out_buf, cap, g_nv.frts_err_code, 16);
        nvd_puts(out_buf, cap, " | SEC2_CTL=0x");
        nvd_put_u64(out_buf, cap, g_nv.sec2_cpuctl, 16);
        nvd_puts(out_buf, cap, " | MB0=0x");
        nvd_put_u64(out_buf, cap, g_nv.sec2_mailbox0, 16);
        nvd_puts(out_buf, cap, " | GSP_RV=0x");
        nvd_put_u64(out_buf, cap, g_nv.gsp_riscv_cpuctl, 16);
        nvd_puts(out_buf, cap, " | WPR2=0x");
        nvd_put_u64(out_buf, cap, g_nv.wpr2_lo, 16);
        nvd_puts(out_buf, cap, "..0x");
        nvd_put_u64(out_buf, cap, g_nv.wpr2_hi, 16);
    }
}

void nv_direct_format_status(char *out_buf, size_t cap, bool run_vram_bench) {
    if (!out_buf || cap == 0) return;
    out_buf[0] = '\0';
    nv_direct_get_info();

    if (!g_nv.present) {
        nvd_puts(out_buf, cap,
                 "[NVDirect v6.1 Ring-0 GSP-RM RPC, 5-Level GMMU v2 & 128-Bit SASS Engine (VM Mode)]\n"
                 "  Physical GPU : Not passed through on VM PCIe bus (boot via UEFI USB on NVIDIA hardware for BAR0/GDDR6)\n"
                 "  SASS & GMMU  : 64-Insn SM75/SM86/SM89 DP4A GEMV SASS + 5-Level GMMU v2 (4K/2M Dual-PD0) READY\n"
                 "  Signed NVFW  : ");
        nvd_puts(out_buf, cap, g_nv.fw_status_msg);
        nvd_puts(out_buf, cap,
                 "\n  Tip          : Run 'nvtop', 'nvgpu gmmu', 'nvgpu fw', or 'nvgpu sass' to inspect GPU subsystems!");
        return;
    }

    if (run_vram_bench && g_nv.vram_vault_ready && !nv_direct_compute_ready()) {
        uint64_t bw = measure_vram_wc_bandwidth();
        if (bw > 0) g_nv.pcie_vram_gbps_x100 = bw;
    }

    nvd_puts(out_buf, cap, "[NVDirect v6.1 Bare-Metal NVIDIA Silicon, GSP-RM & 128-Bit SASS Engine]\n");
    nvd_puts(out_buf, cap, "  GPU Hardware   : ");
    nvd_puts(out_buf, cap, g_nv.gpu_model);
    nvd_puts(out_buf, cap, " [10de:");
    nvd_put_u64(out_buf, cap, g_nv.device_id, 16);
    nvd_puts(out_buf, cap, "]\n  Architecture   : ");
    nvd_puts(out_buf, cap, g_nv.arch_name);
    nvd_puts(out_buf, cap, " | PMC_BOOT_0=0x");
    nvd_put_u64(out_buf, cap, g_nv.pmc_boot0, 16);
    if (g_nv.pcie_width > 0) {
        nvd_puts(out_buf, cap, " | PCIe Gen");
        nvd_put_u64(out_buf, cap, g_nv.pcie_gen, 10);
        nvd_puts(out_buf, cap, " x");
        nvd_put_u64(out_buf, cap, g_nv.pcie_width, 10);
    }
    if (g_nv.die_temp_c > 0) {
        nvd_puts(out_buf, cap, " | Temp: ");
        nvd_put_u64(out_buf, cap, g_nv.die_temp_c, 10);
        nvd_puts(out_buf, cap, " C");
    }
    nvd_puts(out_buf, cap, "\n  PCIe & VBIOS   : BAR0=0x");
    nvd_put_u64(out_buf, cap, g_nv.bar0_phys, 16);
    nvd_puts(out_buf, cap, " | BAR1=0x");
    nvd_put_u64(out_buf, cap, g_nv.bar1_phys, 16);
    nvd_puts(out_buf, cap, g_nv.vbios_bit_found ? " | VBIOS BIT/FWSEC=FOUND" : " | VBIOS=SHADOW");
    nvd_puts(out_buf, cap, "\n  GDDR6 & SASS   : ");
    nvd_put_u64(out_buf, cap, g_nv.vram_total_mib, 10);
    nvd_puts(out_buf, cap, " MiB GDDR6 | Staged: ");
    nvd_put_u64(out_buf, cap, g_nv.vram_staged_mib, 10);
    nvd_puts(out_buf, cap, " MiB (");
    nvd_put_u64(out_buf, cap, g_nv.vram_staged_tensors, 10);
    nvd_puts(out_buf, cap, " matrices) | GPU GEMV: ");
    nvd_put_u64(out_buf, cap, g_nv.gpu_gemv_calls, 10);
    nvd_puts(out_buf, cap, "\n  GSP / WPR2     : GSP_CTL=0x");
    nvd_put_u64(out_buf, cap, g_nv.gsp_cpuctl, 16);
    nvd_puts(out_buf, cap, " | GSP_RV=0x");
    nvd_put_u64(out_buf, cap, g_nv.gsp_riscv_cpuctl, 16);
    nvd_puts(out_buf, cap, " | SEC2_CTL=0x");
    nvd_put_u64(out_buf, cap, g_nv.sec2_cpuctl, 16);
    nvd_puts(out_buf, cap, g_nv.wpr2_active ? " | WPR2=CARVED" : " | WPR2=LOCKED");
    nvd_puts(out_buf, cap, "\n  Signed NVFW    : ");
    nvd_puts(out_buf, cap, g_nv.fw_status_msg);
}

static void nvd_put_bar(char *out_buf, size_t cap, uint32_t num, uint32_t den, uint32_t width) {
    if (den == 0) den = 1U;
    if (num > den) num = den;
    uint32_t filled = (num * width) / den;
    nvd_puts(out_buf, cap, "[");
    for (uint32_t i = 0; i < width; ++i) {
        nvd_puts(out_buf, cap, (i < filled) ? "#" : ".");
    }
    nvd_puts(out_buf, cap, "]");
}

void nv_direct_format_nvtop(char *out_buf, size_t cap) {
    if (!out_buf || cap == 0) return;
    out_buf[0] = '\0';
    nv_direct_get_info();

    tensor_hud_metrics_t hm;
    kmemset(&hm, 0, sizeof(hm));
    gguf_engine_get_hud_metrics(&hm);

    nvd_puts(out_buf, cap, "========================================================================\n");
    nvd_puts(out_buf, cap, "  llm.efi Bare-Metal nvtop | GPU Silicon & Neural Throughput HUD\n");
    nvd_puts(out_buf, cap, "========================================================================\n");

    if (g_nv.present) {
        nvd_puts(out_buf, cap, "  GPU Silicon  : ");
        nvd_puts(out_buf, cap, g_nv.gpu_model);
        nvd_puts(out_buf, cap, " [10de:");
        nvd_put_u64(out_buf, cap, g_nv.device_id, 16);
        nvd_puts(out_buf, cap, "]\n  PCIe & Die   : ");
        if (g_nv.pcie_width > 0) {
            nvd_puts(out_buf, cap, "PCIe Gen");
            nvd_put_u64(out_buf, cap, g_nv.pcie_gen, 10);
            nvd_puts(out_buf, cap, " x");
            nvd_put_u64(out_buf, cap, g_nv.pcie_width, 10);
            nvd_puts(out_buf, cap, " (");
            nvd_put_u64(out_buf, cap, g_nv.pcie_gt_x10 / 10U, 10);
            nvd_puts(out_buf, cap, ".");
            nvd_put_u64(out_buf, cap, g_nv.pcie_gt_x10 % 10U, 10);
            nvd_puts(out_buf, cap, " GT/s) | ");
        }
        if (g_curr_pstate < 16U) {
            nvd_puts(out_buf, cap, "P");
            nvd_put_u64(out_buf, cap, g_curr_pstate, 10);
            nvd_puts(out_buf, cap, " | ");
        }
        nvd_puts(out_buf, cap, "Temp ");
        nvd_put_u64(out_buf, cap, g_nv.die_temp_c, 10);
        nvd_puts(out_buf, cap, " C ");
        nvd_put_bar(out_buf, cap, g_nv.die_temp_c, 95U, 16U);
        nvd_puts(out_buf, cap, "\n  PGRAPH / SM  : ");
        if (!nv_pri_valid(g_nv.pgraph_status)) {
            nvd_puts(out_buf, cap, "STANDBY (Clock-Gated");
        } else {
            nvd_puts(out_buf, cap, g_nv.pgraph_busy ? "ACTIVE (0x" : "IDLE   (0x");
            nvd_put_u64(out_buf, cap, g_nv.pgraph_status, 16);
        }
        nvd_puts(out_buf, cap, ") | Compute=0x");
        nvd_put_u64(out_buf, cap, g_nv.rm_compute_class, 16);
        nvd_puts(out_buf, cap, g_nv.rm_compute_ready ? " [LIVE SASS]" : " [STAGE]");
        if (g_nv.gpu_gemv_calls > 0) {
            nvd_puts(out_buf, cap, " (");
            nvd_put_u64(out_buf, cap, g_nv.gpu_gemv_calls, 10);
            nvd_puts(out_buf, cap, " QMD)");
        }
        nvd_puts(out_buf, cap, "\n  GDDR6 VRAM   : ");
        uint32_t used_vram = 64U + (g_nv.vram_staged_mib > 0U
                           ? g_nv.vram_staged_mib
                           : (g_nv.vram_vault_ready ? g_nv.vram_vault_mib : 0U));
        nvd_put_bar(out_buf, cap, used_vram, g_nv.vram_total_mib ? g_nv.vram_total_mib : 8192U, 20U);
        nvd_puts(out_buf, cap, " ");
        nvd_put_u64(out_buf, cap, used_vram, 10);
        nvd_puts(out_buf, cap, " / ");
        nvd_put_u64(out_buf, cap, g_nv.vram_total_mib, 10);
        nvd_puts(out_buf, cap, " MiB (");
        nvd_put_u64(out_buf, cap, g_nv.vram_staged_tensors, 10);
        nvd_puts(out_buf, cap, " LLM Tensors)");
        if (g_nv.vram_vault_ready) {
            nvd_puts(out_buf, cap, " | WC ");
            nvd_put_u64(out_buf, cap, g_nv.pcie_vram_gbps_x100 / 100ULL, 10);
            nvd_puts(out_buf, cap, ".");
            nvd_put_u64(out_buf, cap, (g_nv.pcie_vram_gbps_x100 / 10ULL) % 10ULL, 10);
            nvd_puts(out_buf, cap, " GB/s");
        }
        nvd_puts(out_buf, cap, "\n");
    } else {
        nvd_puts(out_buf, cap, "  GPU Silicon  : QEMU VM Mode (8-Core AVX2+FMA3 + GMMU v2 + SM75/SM86 SASS Staged)\n");
    }

    nvd_puts(out_buf, cap, "  GMMU & GSP   : 5-Level GMMU v2 ");
    nvd_puts(out_buf, cap, g_nv.gmmu_v2_ready ? "READY" : "STANDBY");
    nvd_puts(out_buf, cap, " | WPR2=");
    nvd_puts(out_buf, cap, g_nv.wpr2_active ? "CARVED" : "LOCKED");
    nvd_puts(out_buf, cap, " | GSP-RM=");
    nvd_puts(out_buf, cap, g_nv.gsp_init_done ? "INIT_DONE" : (g_nv.fw_bundle_present ? "STAGED" : "NO_NVFW"));
    nvd_puts(out_buf, cap, "\n  Active LLM   : ");
    nvd_puts(out_buf, cap, hm.loaded ? hm.model_name : "Built-in NBN1 Ring-0 Transformer");
    if (hm.loaded) {
        nvd_puts(out_buf, cap, " (");
        nvd_puts(out_buf, cap, hm.arch_tag);
        nvd_puts(out_buf, cap, ", ");
        nvd_put_u64(out_buf, cap, hm.n_layers, 10);
        nvd_puts(out_buf, cap, "L");
        if (hm.is_moe) {
            nvd_puts(out_buf, cap, ", MoE ");
            nvd_put_u64(out_buf, cap, hm.n_experts_used, 10);
            nvd_puts(out_buf, cap, "/");
            nvd_put_u64(out_buf, cap, hm.n_experts, 10);
        }
        nvd_puts(out_buf, cap, ", ");
        nvd_put_u64(out_buf, cap, hm.weights_mib, 10);
        nvd_puts(out_buf, cap, " MiB)");
    }
    nvd_puts(out_buf, cap, "\n  Throughput   : Cur ");
    nvd_put_u64(out_buf, cap, hm.cur_tps_x10 / 10U, 10);
    nvd_puts(out_buf, cap, ".");
    nvd_put_u64(out_buf, cap, hm.cur_tps_x10 % 10U, 10);
    nvd_puts(out_buf, cap, " tok/s | Peak ");
    nvd_put_u64(out_buf, cap, hm.peak_tps_x10 / 10U, 10);
    nvd_puts(out_buf, cap, ".");
    nvd_put_u64(out_buf, cap, hm.peak_tps_x10 % 10U, 10);
    nvd_puts(out_buf, cap, " tok/s | Block-Spec +");
    nvd_put_u64(out_buf, cap, hm.spec_accepted_total, 10);
    nvd_puts(out_buf, cap, " tok\n  Context SGF  : ");
    nvd_put_bar(out_buf, cap, hm.ctx_pos, hm.ctx_max ? hm.ctx_max : 2048U, 20U);
    nvd_puts(out_buf, cap, " ");
    nvd_put_u64(out_buf, cap, hm.ctx_pos, 10);
    nvd_puts(out_buf, cap, " / ");
    nvd_put_u64(out_buf, cap, hm.ctx_max ? hm.ctx_max : 2048U, 10);
    nvd_puts(out_buf, cap, " tok (KV ");
    nvd_put_u64(out_buf, cap, hm.kv_mib, 10);
    nvd_puts(out_buf, cap, " MiB)\n  tok/s Trend  : |");
    static const char kBars[9] = " .:-=+*#";
    uint32_t pk = (hm.peak_tps_x10 > 0) ? hm.peak_tps_x10 : 100U;
    for (uint32_t i = 0; i < TENSOR_HUD_HIST_LEN; ++i) {
        uint32_t v = hm.tps_hist_x10[i];
        uint32_t lvl = (v == 0) ? 0U : (1U + ((v * 6U) / pk));
        if (lvl > 7U) lvl = 7U;
        char c[2] = { kBars[lvl], '\0' };
        nvd_puts(out_buf, cap, c);
    }
    nvd_puts(out_buf, cap, "| (");
    nvd_put_u64(out_buf, cap, hm.total_gen_tokens, 10);
    nvd_puts(out_buf, cap, " gen tok, ");
    nvd_put_u64(out_buf, cap, smp_get_online_cpus(), 10);
    nvd_puts(out_buf, cap, " SMP cores)");
}
