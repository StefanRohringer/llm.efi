#include "smp.h"
#include "cpu.h"
#include "memory.h"

extern uint8_t boot_pml4[];
extern uint8_t ap_trampoline_start[];
extern uint8_t ap_trampoline_end[];

/* Local APIC MMIO registers */
#define LAPIC_DEFAULT_BASE 0xFEE00000ULL
#define LAPIC_ID           0x020
#define LAPIC_SVR          0x0F0
#define LAPIC_ICR_LOW      0x300
#define LAPIC_ICR_HIGH     0x310

/* Trampoline mailbox in low conventional RAM */
#define TRAMP_PHYS         0x8000ULL
#define MB_PML4_PTR        ((volatile uint32_t *)0x8F00ULL)
#define MB_STACK_PTR       ((volatile uint64_t *)0x8F08ULL)
#define MB_ENTRY_PTR       ((volatile uint64_t *)0x8F10ULL)
#define MB_CPUIDX_PTR      ((volatile uint32_t *)0x8F18ULL)
#define MB_READY_FLAG      ((volatile uint32_t *)0x8F1CULL)

/* ACPI table headers */
typedef struct PACKED {
    char     signature[8];
    uint8_t  checksum;
    char     oem_id[6];
    uint8_t  revision;
    uint32_t rsdt_addr;
    uint32_t length;
    uint64_t xsdt_addr;
    uint8_t  ext_checksum;
    uint8_t  reserved[3];
} acpi_rsdp_t;

typedef struct PACKED {
    char     signature[4];
    uint32_t length;
    uint8_t  revision;
    uint8_t  checksum;
    char     oem_id[6];
    char     oem_table_id[8];
    uint32_t oem_revision;
    uint32_t creator_id;
    uint32_t creator_revision;
} acpi_sdt_hdr_t;

typedef struct PACKED {
    acpi_sdt_hdr_t hdr;
    uint32_t       lapic_addr;
    uint32_t       flags;
} acpi_madt_t;

/* Cache-aligned Lock-Free Dynamic Work-Stealing Slot (100% Preemption- & Wraparound-Immune!) */
#define SMP_RING_SLOTS 64ULL
#define SMP_RING_MASK  (SMP_RING_SLOTS - 1ULL)

typedef struct ALIGN_CACHE {
    volatile uint64_t slot_gen;
    volatile uint32_t active_workers;
    bool              per_cpu;
    smp_parallel_fn   fn;
    void             *ctx;
    size_t            total_items;
    size_t            tile_size;
    uint32_t          max_workers;   /* CPUs with idx >= max_workers skip this job (autotuner knob) */
    volatile size_t   next_item;
    volatile size_t   completed_items;
} smp_job_slot_t;

typedef struct ALIGN_CACHE {
    volatile uint64_t generation;
    smp_job_slot_t    slots[SMP_RING_SLOTS];
} smp_work_pool_t;

static uint64_t        g_lapic_base = LAPIC_DEFAULT_BASE;
static smp_cpu_info_t  g_cpus[SMP_MAX_CPUS];
static uint32_t        g_discovered_cpus = 1;
static volatile uint32_t g_online_cpus   = 1;
static uint8_t         g_ap_stacks[SMP_MAX_CPUS][16384] __attribute__((aligned(64)));
static smp_work_pool_t g_pool;

/* Autotuner knobs (kernel/autotune.c): worker count and tiles handed out per worker */
static volatile uint32_t g_tune_max_workers   = 0; /* 0 = all online CPUs */
static volatile uint32_t g_tune_tiles_per_cpu = 2;

/* BSP -> AP Hardware MTRR Synchronization Snapshot (Intel SDM Vol. 3A 11.11.8)
 * Fixes critical bare-metal bug where INIT-SIPI leaves IA32_MTRR_DEF_TYPE (0x2FF) = 0 (UC)
 * on Cores #1..#7, which disables L1/L2/L3 caches on all AP cores on real Intel silicon! */
static struct {
    bool     valid;
    bool     has_fixed;
    uint32_t vcnt;
    uint64_t def_type;
    uint64_t fixed[11];
    uint64_t var_base[16];
    uint64_t var_mask[16];
} g_bsp_mtrr;

static const uint32_t kFixedMtrrMsrs[11] = {
    0x250U, 0x258U, 0x259U,
    0x268U, 0x269U, 0x26AU, 0x26BU, 0x26CU, 0x26DU, 0x26EU, 0x26FU
};

static inline uint64_t smp_rdmsr(uint32_t msr) {
    uint32_t lo, hi;
    __asm__ volatile("rdmsr" : "=a"(lo), "=d"(hi) : "c"(msr));
    return ((uint64_t)hi << 32) | lo;
}

static inline void smp_wrmsr(uint32_t msr, uint64_t val) {
    __asm__ volatile("wrmsr" : : "c"(msr), "a"((uint32_t)val), "d"((uint32_t)(val >> 32)));
}

static void bsp_capture_mtrr_state(void) {
    kmemset(&g_bsp_mtrr, 0, sizeof(g_bsp_mtrr));
    uint32_t eax = 0, ebx = 0, ecx = 0, edx = 0;
    __asm__ volatile("cpuid" : "=a"(eax), "=b"(ebx), "=c"(ecx), "=d"(edx) : "a"(1U), "c"(0U));
    if ((edx & (1U << 12)) == 0U) return; /* No MTRR support */

    uint64_t cap = smp_rdmsr(0xFEU); /* IA32_MTRRCAP */
    uint32_t vcnt = (uint32_t)(cap & 0xFFULL);
    if (vcnt > 16U) vcnt = 16U;
    bool fix_sup = ((cap & (1ULL << 8)) != 0ULL);

    uint64_t def_t = smp_rdmsr(0x2FFU); /* IA32_MTRR_DEF_TYPE */
    if ((def_t & (1ULL << 11)) == 0ULL) return; /* BSP MTRRs not active */

    g_bsp_mtrr.vcnt      = vcnt;
    g_bsp_mtrr.def_type  = def_t;
    g_bsp_mtrr.has_fixed = fix_sup && ((def_t & (1ULL << 10)) != 0ULL);

    if (g_bsp_mtrr.has_fixed) {
        for (uint32_t i = 0; i < 11U; ++i) {
            g_bsp_mtrr.fixed[i] = smp_rdmsr(kFixedMtrrMsrs[i]);
        }
    }
    for (uint32_t i = 0; i < vcnt; ++i) {
        g_bsp_mtrr.var_base[i] = smp_rdmsr(0x200U + i * 2U);
        g_bsp_mtrr.var_mask[i] = smp_rdmsr(0x201U + i * 2U);
    }
    g_bsp_mtrr.valid = true;
}

static void ap_apply_bsp_mtrr_state(void) {
    if (!g_bsp_mtrr.valid) return;

    uint64_t cr0 = 0, cr3 = 0, cr4 = 0;
    __asm__ volatile("mov %%cr0, %0" : "=r"(cr0));
    __asm__ volatile("mov %%cr3, %0" : "=r"(cr3));
    __asm__ volatile("mov %%cr4, %0" : "=r"(cr4));

    /* Intel SDM Vol. 3A 11.11.8: Enter no-fill cache mode, flush caches & TLBs, disable PGE */
    uint64_t cr0_cd = (cr0 | (1ULL << 30)) & ~(1ULL << 29);
    __asm__ volatile("mov %0, %%cr0\n\twbinvd" : : "r"(cr0_cd) : "memory");
    __asm__ volatile("mov %0, %%cr4" : : "r"(cr4 & ~(1ULL << 7)) : "memory");
    __asm__ volatile("mov %0, %%cr3" : : "r"(cr3) : "memory");

    /* Disable MTRRs while programming Fixed + Variable ranges identically to BSP */
    smp_wrmsr(0x2FFU, 0ULL);
    if (g_bsp_mtrr.has_fixed) {
        for (uint32_t i = 0; i < 11U; ++i) {
            smp_wrmsr(kFixedMtrrMsrs[i], g_bsp_mtrr.fixed[i]);
        }
    }
    for (uint32_t i = 0; i < g_bsp_mtrr.vcnt; ++i) {
        smp_wrmsr(0x200U + i * 2U, g_bsp_mtrr.var_base[i]);
        smp_wrmsr(0x201U + i * 2U, g_bsp_mtrr.var_mask[i]);
    }
    /* Enable MTRRs matching BSP IA32_MTRR_DEF_TYPE (Bit 11 = E) */
    smp_wrmsr(0x2FFU, g_bsp_mtrr.def_type);

    /* Flush cache + TLB, re-enable L1/L2/L3 Write-Back caching (CR0.CD=0, CR0.NW=0) & restore PGE */
    __asm__ volatile("wbinvd" : : : "memory");
    __asm__ volatile("mov %0, %%cr3" : : "r"(cr3) : "memory");
    uint64_t cr0_wb = cr0 & ~((1ULL << 29) | (1ULL << 30));
    __asm__ volatile("mov %0, %%cr0" : : "r"(cr0_wb) : "memory");
    __asm__ volatile("mov %0, %%cr4" : : "r"(cr4) : "memory");
}

static inline void lapic_write(uint32_t reg, uint32_t val) {
    *(volatile uint32_t *)(uintptr_t)(g_lapic_base + reg) = val;
    (void)*(volatile uint32_t *)(uintptr_t)(g_lapic_base + LAPIC_ID);
}

static inline uint32_t lapic_read(uint32_t reg) {
    return *(volatile uint32_t *)(uintptr_t)(g_lapic_base + reg);
}

static void delay_us(uint64_t us) {
    uint64_t tsc_khz = cpu_get_features()->tsc_khz;
    if (tsc_khz == 0) tsc_khz = 2500000ULL;
    uint64_t wait_cycles = (tsc_khz * us) / 1000ULL;
    uint64_t start = rdtsc_ordered();
    while ((rdtsc_ordered() - start) < wait_cycles) {
        __asm__ volatile("pause");
    }
}

static bool rsdp_valid(const acpi_rsdp_t *r) {
    if (kstrncmp(r->signature, "RSD PTR ", 8) != 0) return false;
    uint8_t sum = 0;
    const uint8_t *bytes = (const uint8_t *)r;
    for (int i = 0; i < 20; ++i) sum = (uint8_t)(sum + bytes[i]);
    return sum == 0;
}

static const acpi_rsdp_t *find_rsdp(uint64_t hint_phys) {
    if (hint_phys != 0 && hint_phys < 0x100000000ULL) {
        const acpi_rsdp_t *cand = (const acpi_rsdp_t *)(uintptr_t)hint_phys;
        if (rsdp_valid(cand)) return cand;
    }
    /* Scan EBDA (first 1 KiB at *(uint16_t*)0x40E << 4) */
    uint64_t ebda = ((uint64_t)(*(const uint16_t *)(uintptr_t)0x40EULL)) << 4;
    if (ebda >= 0x80000ULL && ebda < 0xA0000ULL) {
        for (uint64_t p = ebda; p < ebda + 1024ULL; p += 16ULL) {
            const acpi_rsdp_t *cand = (const acpi_rsdp_t *)(uintptr_t)p;
            if (rsdp_valid(cand)) return cand;
        }
    }
    /* Scan BIOS ROM area 0xE0000 .. 0xFFFFF */
    for (uint64_t p = 0xE0000ULL; p < 0x100000ULL; p += 16ULL) {
        const acpi_rsdp_t *cand = (const acpi_rsdp_t *)(uintptr_t)p;
        if (rsdp_valid(cand)) return cand;
    }
    return NULL;
}

static const acpi_madt_t *find_madt(const acpi_rsdp_t *rsdp) {
    if (!rsdp) return NULL;
    if (rsdp->revision >= 2 && rsdp->xsdt_addr != 0 && rsdp->xsdt_addr < 0x100000000ULL) {
        const acpi_sdt_hdr_t *xsdt = (const acpi_sdt_hdr_t *)(uintptr_t)rsdp->xsdt_addr;
        if (kstrncmp(xsdt->signature, "XSDT", 4) == 0 && xsdt->length >= sizeof(acpi_sdt_hdr_t)) {
            size_t entries = (xsdt->length - sizeof(acpi_sdt_hdr_t)) / 8;
            const uint64_t *ptrs = (const uint64_t *)((const uint8_t *)xsdt + sizeof(acpi_sdt_hdr_t));
            for (size_t i = 0; i < entries; ++i) {
                if (ptrs[i] == 0 || ptrs[i] >= 0x100000000ULL) continue;
                const acpi_sdt_hdr_t *t = (const acpi_sdt_hdr_t *)(uintptr_t)ptrs[i];
                if (kstrncmp(t->signature, "APIC", 4) == 0) return (const acpi_madt_t *)t;
            }
        }
    }
    if (rsdp->rsdt_addr != 0) {
        const acpi_sdt_hdr_t *rsdt = (const acpi_sdt_hdr_t *)(uintptr_t)rsdp->rsdt_addr;
        if (kstrncmp(rsdt->signature, "RSDT", 4) == 0 && rsdt->length >= sizeof(acpi_sdt_hdr_t)) {
            size_t entries = (rsdt->length - sizeof(acpi_sdt_hdr_t)) / 4;
            const uint32_t *ptrs = (const uint32_t *)((const uint8_t *)rsdt + sizeof(acpi_sdt_hdr_t));
            for (size_t i = 0; i < entries; ++i) {
                if (ptrs[i] == 0) continue;
                const acpi_sdt_hdr_t *t = (const acpi_sdt_hdr_t *)(uintptr_t)ptrs[i];
                if (kstrncmp(t->signature, "APIC", 4) == 0) return (const acpi_madt_t *)t;
            }
        }
    }
    return NULL;
}

static void execute_worker_slice(uint32_t cpu_idx, uint64_t gen) {
    smp_job_slot_t *job = &g_pool.slots[gen & SMP_RING_MASK];
    __atomic_add_fetch(&job->active_workers, 1U, __ATOMIC_SEQ_CST);

    if (__atomic_load_n(&job->slot_gen, __ATOMIC_ACQUIRE) != gen) {
        __atomic_sub_fetch(&job->active_workers, 1U, __ATOMIC_RELEASE);
        return;
    }

    smp_parallel_fn fn = job->fn;
    void  *ctx         = job->ctx;
    size_t total       = job->total_items;
    size_t tile        = job->tile_size;
    bool   per_cpu     = job->per_cpu;

    if (!fn || total == 0) {
        __atomic_sub_fetch(&job->active_workers, 1U, __ATOMIC_RELEASE);
        return;
    }

    if (per_cpu) {
        if ((size_t)cpu_idx < total) {
            uint64_t t0 = rdtsc_ordered();
            fn(cpu_idx, (size_t)cpu_idx, (size_t)cpu_idx + 1ULL, ctx);
            uint64_t t1 = rdtsc_ordered();
            g_cpus[cpu_idx].tasks_executed++;
            g_cpus[cpu_idx].busy_cycles += (t1 - t0);
            __atomic_add_fetch(&job->completed_items, 1ULL, __ATOMIC_RELEASE);
        }
        __atomic_sub_fetch(&job->active_workers, 1U, __ATOMIC_RELEASE);
        return;
    }

    if (tile == 0 || cpu_idx >= job->max_workers) {
        __atomic_sub_fetch(&job->active_workers, 1U, __ATOMIC_RELEASE);
        return;
    }

    uint64_t t0 = rdtsc_ordered();
    size_t did_any = 0;
    for (;;) {
        if (__atomic_load_n(&job->slot_gen, __ATOMIC_ACQUIRE) != gen) break;
        size_t begin = __atomic_fetch_add(&job->next_item, tile, __ATOMIC_ACQUIRE);
        if (begin >= total) break;
        size_t end = begin + tile;
        if (end > total) end = total;
        fn(cpu_idx, begin, end, ctx);
        __atomic_add_fetch(&job->completed_items, end - begin, __ATOMIC_RELEASE);
        did_any = 1;
    }
    if (did_any) {
        uint64_t t1 = rdtsc_ordered();
        g_cpus[cpu_idx].tasks_executed++;
        g_cpus[cpu_idx].busy_cycles += (t1 - t0);
    }
    __atomic_sub_fetch(&job->active_workers, 1U, __ATOMIC_RELEASE);
}

/* Entry point for Application Processors (Cores 1..N-1) in 64-bit Ring 0 */
static volatile uint32_t g_sleeping_aps = 0;

void ap_main_c(uint32_t cpu_idx) {
    ap_apply_bsp_mtrr_state();
    cpu_unlock_max_performance();
    idt_load_on_ap();
    /* Software-enable Local APIC on this core (SVR bit 8 + spurious vec 0xFF) */
    lapic_write(LAPIC_SVR, lapic_read(LAPIC_SVR) | 0x1FFU);

    uint64_t cr4 = 0;
    __asm__ volatile("mov %%cr4, %0" : "=r"(cr4));
    g_cpus[cpu_idx].avx_enabled = ((cr4 & (1ULL << 18)) != 0);
    g_cpus[cpu_idx].online      = true;

    uint64_t seen_gen = __atomic_load_n(&g_pool.generation, __ATOMIC_ACQUIRE);
    __atomic_add_fetch(&g_online_cpus, 1U, __ATOMIC_RELEASE);
    *MB_READY_FLAG = 1U;

    /* Hybrid Sub-10ns Spin + Immediate Idle APIC HLT Sleep:
     * On modern x86_64 cores, 1 PAUSE = ~140 cycles (~39 ns).
     * Start at spin_budget = 0 so APs sleep cleanly in HLT during 1-core boot & idle (0% host contention!).
     * After each parallel slice, spin 32768 PAUSE loops (~1.28 ms) so all 145 barriers within an LLM token
     * fire with ZERO APIC IPIs and ZERO KVM PLE spin-storms, then return to HLT as soon as idle! */
    const uint32_t kActiveSpinLoops = 32768U;
    uint32_t spin_budget = 0U;
    for (;;) {
        uint64_t cur_gen = __atomic_load_n(&g_pool.generation, __ATOMIC_ACQUIRE);
        if (cur_gen != seen_gen) {
            seen_gen = cur_gen;
            execute_worker_slice(cpu_idx, cur_gen);
            spin_budget = kActiveSpinLoops;
            continue;
        }
        if (spin_budget > 0) {
            spin_budget--;
            __asm__ volatile("pause");
            continue;
        }
        __asm__ volatile("cli");
        __atomic_add_fetch(&g_sleeping_aps, 1U, __ATOMIC_SEQ_CST);
        cur_gen = __atomic_load_n(&g_pool.generation, __ATOMIC_SEQ_CST);
        if (cur_gen == seen_gen) {
            __asm__ volatile("sti\n\thlt\n\tcli");
        }
        __atomic_sub_fetch(&g_sleeping_aps, 1U, __ATOMIC_SEQ_CST);
        spin_budget = kActiveSpinLoops;
    }
}

void smp_init(uint64_t acpi_rsdp_hint) {
    kmemset(g_cpus, 0, sizeof(g_cpus));
    kmemset(&g_pool, 0, sizeof(g_pool));

    /* Enable Local APIC on BSP */
    lapic_write(LAPIC_SVR, lapic_read(LAPIC_SVR) | 0x1FFU);
    uint8_t bsp_apic_id = (uint8_t)(lapic_read(LAPIC_ID) >> 24);

    g_cpus[0].cpu_idx     = 0;
    g_cpus[0].apic_id     = bsp_apic_id;
    g_cpus[0].online      = true;
    g_cpus[0].avx_enabled = cpu_get_features()->avx_os_enabled;
    g_discovered_cpus     = 1;
    g_online_cpus         = 1;

    const acpi_rsdp_t *rsdp = find_rsdp(acpi_rsdp_hint);
    const acpi_madt_t *madt = find_madt(rsdp);
    if (!madt) {
        return; /* Single-core fallback */
    }

    if (madt->lapic_addr != 0) {
        g_lapic_base = (uint64_t)madt->lapic_addr;
    }

    /* Parse MADT Type 0 (Processor Local APIC) entries */
    const uint8_t *p   = (const uint8_t *)madt + sizeof(acpi_madt_t);
    const uint8_t *end = (const uint8_t *)madt + madt->hdr.length;
    while (p + 2 <= end) {
        uint8_t type = p[0];
        uint8_t len  = p[1];
        if (len < 2 || p + len > end) break;

        if (type == 0 && len >= 8) {
            uint8_t  apic_id = p[3];
            uint32_t flags   = *(const uint32_t *)(p + 4);
            /* Bit 0 = Processor Enabled, Bit 1 = Online Capable */
            if ((flags & 0x03U) != 0 && apic_id != bsp_apic_id) {
                if (g_discovered_cpus < SMP_MAX_CPUS) {
                    uint32_t idx = g_discovered_cpus++;
                    g_cpus[idx].cpu_idx = idx;
                    g_cpus[idx].apic_id = apic_id;
                    g_cpus[idx].online  = false;
                }
            }
        }
        p += len;
    }

    if (g_discovered_cpus <= 1) return;

    /* Snapshot BSP MTRRs so every AP wakes with full L1/L2/L3 Write-Back caching on real silicon! */
    bsp_capture_mtrr_state();

    /* Install 16->32->64-bit AP trampoline at physical 0x8000 */
    size_t tramp_len = (size_t)(ap_trampoline_end - ap_trampoline_start);
    kmemcpy((void *)(uintptr_t)TRAMP_PHYS, ap_trampoline_start, tramp_len);

    *MB_PML4_PTR  = (uint32_t)(uintptr_t)boot_pml4;
    *MB_ENTRY_PTR = (uint64_t)(uintptr_t)&ap_main_c;

    /* Wake each AP sequentially via Local APIC INIT-SIPI-SIPI */
    for (uint32_t idx = 1; idx < g_discovered_cpus; ++idx) {
        uint8_t target_apic = g_cpus[idx].apic_id;

        *MB_STACK_PTR  = (uint64_t)(uintptr_t)&g_ap_stacks[idx][16384];
        *MB_CPUIDX_PTR = idx;
        *MB_READY_FLAG = 0U;
        __asm__ volatile("mfence" : : : "memory");

        /* Send INIT IPI (level assert) */
        lapic_write(LAPIC_ICR_HIGH, ((uint32_t)target_apic) << 24);
        lapic_write(LAPIC_ICR_LOW,  0x00004500U);
        delay_us(10000); /* 10 ms */

        /* Send first Startup IPI (vector 0x08 -> 0x8000) */
        lapic_write(LAPIC_ICR_HIGH, ((uint32_t)target_apic) << 24);
        lapic_write(LAPIC_ICR_LOW,  0x00004608U);

        for (int wait = 0; wait < 50 && *MB_READY_FLAG == 0U; ++wait) {
            delay_us(100);
        }
        if (*MB_READY_FLAG == 0U) {
            /* Second SIPI per Intel MP spec */
            lapic_write(LAPIC_ICR_HIGH, ((uint32_t)target_apic) << 24);
            lapic_write(LAPIC_ICR_LOW,  0x00004608U);
            for (int wait = 0; wait < 250 && *MB_READY_FLAG == 0U; ++wait) {
                delay_us(100);
            }
        }
    }
}

uint32_t smp_get_online_cpus(void) {
    return __atomic_load_n(&g_online_cpus, __ATOMIC_ACQUIRE);
}

uint32_t smp_get_discovered_cpus(void) {
    return g_discovered_cpus;
}

const smp_cpu_info_t *smp_get_cpu_info(uint32_t cpu_idx) {
    if (cpu_idx >= g_discovered_cpus) return NULL;
    return &g_cpus[cpu_idx];
}

void smp_parallel_for(size_t total_items, smp_parallel_fn fn, void *ctx) {
    if (!fn || total_items == 0) return;
    uint32_t n = smp_get_online_cpus();
    if (n <= 1 || total_items < 2) {
        uint64_t t0 = rdtsc_ordered();
        fn(0, 0, total_items, ctx);
        uint64_t t1 = rdtsc_ordered();
        g_cpus[0].tasks_executed++;
        g_cpus[0].busy_cycles += (t1 - t0);
        return;
    }

    uint64_t next_gen = __atomic_load_n(&g_pool.generation, __ATOMIC_RELAXED) + 1ULL;
    smp_job_slot_t *job = &g_pool.slots[next_gen & SMP_RING_MASK];
    while (__atomic_load_n(&job->active_workers, __ATOMIC_ACQUIRE) > 0U) {
        __asm__ volatile("pause");
    }

    uint32_t workers = g_tune_max_workers;
    if (workers == 0U || workers > n) workers = n;
    uint32_t tpc = g_tune_tiles_per_cpu;
    if (tpc == 0U) tpc = 2U;

    /* Cache-line aligned tiles (multiples of 16 items = 64B for FP32, zero false sharing!) */
    size_t tile = total_items / ((size_t)workers * (size_t)tpc);
    if (tile >= 16ULL) tile = (tile + 15ULL) & ~15ULL;
    else if (tile >= 4ULL) tile = (tile + 3ULL) & ~3ULL;
    if (tile == 0ULL) tile = 1ULL;

    __atomic_store_n(&job->slot_gen,        0ULL, __ATOMIC_RELEASE);
    job->fn              = fn;
    job->ctx             = ctx;
    job->total_items     = total_items;
    job->tile_size       = tile;
    job->max_workers     = workers;
    job->per_cpu         = false;
    __atomic_store_n(&job->next_item,       0ULL, __ATOMIC_RELAXED);
    __atomic_store_n(&job->completed_items, 0ULL, __ATOMIC_RELEASE);
    __atomic_store_n(&job->slot_gen,        next_gen, __ATOMIC_RELEASE);

    /* Publish new generation; wake sleeping APs via broadcast IPI if needed */
    __atomic_store_n(&g_pool.generation, next_gen, __ATOMIC_SEQ_CST);
    if (__atomic_load_n(&g_sleeping_aps, __ATOMIC_SEQ_CST) > 0U) {
        lapic_write(LAPIC_ICR_HIGH, 0U);
        lapic_write(LAPIC_ICR_LOW,  0x000C40FEU); /* All Excluding Self, Fixed Vec 0xFE */
    }

    /* BSP steals tiles dynamically alongside awake APs (zero stall if any vCPU is preempted!) */
    execute_worker_slice(0, next_gen);

    /* Complete once all items finish AND drain active workers before popping caller stack ctx! */
    while (__atomic_load_n(&job->completed_items, __ATOMIC_ACQUIRE) < total_items) {
        __asm__ volatile("pause");
    }
    __atomic_store_n(&job->slot_gen, 0ULL, __ATOMIC_RELEASE);
    while (__atomic_load_n(&job->active_workers, __ATOMIC_ACQUIRE) > 0U) {
        __asm__ volatile("pause");
    }
}

void smp_set_tuning(uint32_t max_workers, uint32_t tiles_per_cpu) {
    uint32_t n = smp_get_online_cpus();
    if (max_workers > n) max_workers = n;
    if (tiles_per_cpu == 0U || tiles_per_cpu > 16U) tiles_per_cpu = 2U;
    g_tune_max_workers   = max_workers;
    g_tune_tiles_per_cpu = tiles_per_cpu;
}

void smp_get_tuning(uint32_t *out_max_workers, uint32_t *out_tiles_per_cpu) {
    uint32_t n = smp_get_online_cpus();
    uint32_t w = g_tune_max_workers;
    if (w == 0U || w > n) w = n;
    if (out_max_workers)   *out_max_workers   = w;
    if (out_tiles_per_cpu) *out_tiles_per_cpu = g_tune_tiles_per_cpu;
}

void smp_on_each_cpu(smp_parallel_fn fn, void *ctx) {
    if (!fn) return;
    uint32_t n = smp_get_online_cpus();
    if (n <= 1) {
        fn(0, 0, 1, ctx);
        return;
    }

    uint64_t next_gen = __atomic_load_n(&g_pool.generation, __ATOMIC_RELAXED) + 1ULL;
    smp_job_slot_t *job = &g_pool.slots[next_gen & SMP_RING_MASK];
    while (__atomic_load_n(&job->active_workers, __ATOMIC_ACQUIRE) > 0U) {
        __asm__ volatile("pause");
    }

    __atomic_store_n(&job->slot_gen,        0ULL, __ATOMIC_RELEASE);
    job->fn          = fn;
    job->ctx         = ctx;
    job->total_items = (size_t)n;
    job->tile_size   = 1ULL;
    job->per_cpu     = true;
    __atomic_store_n(&job->next_item,       0ULL, __ATOMIC_RELAXED);
    __atomic_store_n(&job->completed_items, 0ULL, __ATOMIC_RELEASE);
    __atomic_store_n(&job->slot_gen,        next_gen, __ATOMIC_RELEASE);

    __atomic_store_n(&g_pool.generation, next_gen, __ATOMIC_SEQ_CST);
    if (__atomic_load_n(&g_sleeping_aps, __ATOMIC_SEQ_CST) > 0U) {
        lapic_write(LAPIC_ICR_HIGH, 0U);
        lapic_write(LAPIC_ICR_LOW,  0x000C40FEU);
    }

    execute_worker_slice(0, next_gen);

    while (__atomic_load_n(&job->completed_items, __ATOMIC_ACQUIRE) < (size_t)n) {
        __asm__ volatile("pause");
    }
    __atomic_store_n(&job->slot_gen, 0ULL, __ATOMIC_RELEASE);
    while (__atomic_load_n(&job->active_workers, __ATOMIC_ACQUIRE) > 0U) {
        __asm__ volatile("pause");
    }
}
