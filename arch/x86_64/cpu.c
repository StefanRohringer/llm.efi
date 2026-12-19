#include "cpu.h"
#include "types.h"

static cpu_features_t g_cpu;

static inline void cpuid_leaf(uint32_t leaf, uint32_t subleaf,
                              uint32_t *eax, uint32_t *ebx,
                              uint32_t *ecx, uint32_t *edx) {
    __asm__ volatile("cpuid"
                     : "=a"(*eax), "=b"(*ebx), "=c"(*ecx), "=d"(*edx)
                     : "a"(leaf), "c"(subleaf));
}

static inline uint64_t xgetbv_u64(uint32_t index) {
    uint32_t eax, edx;
    __asm__ volatile("xgetbv" : "=a"(eax), "=d"(edx) : "c"(index));
    return ((uint64_t)edx << 32) | eax;
}

static inline uint64_t rdmsr_u64(uint32_t msr) {
    uint32_t lo, hi;
    __asm__ volatile("rdmsr" : "=a"(lo), "=d"(hi) : "c"(msr));
    return ((uint64_t)hi << 32) | lo;
}

static inline void wrmsr_u64(uint32_t msr, uint64_t val) {
    __asm__ volatile("wrmsr" : : "c"(msr), "a"((uint32_t)val), "d"((uint32_t)(val >> 32)));
}

void cpu_unlock_max_performance(void) {
    /* 1. Ensure L1/L2/L3 Hardware Caches are enabled on this core (CR0.CD=0, CR0.NW=0) */
    uint64_t cr0 = 0;
    __asm__ volatile("mov %%cr0, %0" : "=r"(cr0));
    if (cr0 & ((1ULL << 29) | (1ULL << 30))) {
        cr0 &= ~((1ULL << 29) | (1ULL << 30));
        __asm__ volatile("mov %0, %%cr0" : : "r"(cr0) : "memory");
    }

    /* 2. On physical bare-metal Intel silicon (Hypervisor bit 31 == 0), unlock EIST + HWP Max Turbo! */
    uint32_t eax = 0, ebx = 0, ecx = 0, edx = 0;
    cpuid_leaf(0, 0, &eax, &ebx, &ecx, &edx);
    uint32_t max_leaf = eax;
    bool is_intel = (ebx == 0x756E6547U && edx == 0x49656E69U && ecx == 0x6C65746EU);
    if (!is_intel || max_leaf < 6U) return;

    cpuid_leaf(1, 0, &eax, &ebx, &ecx, &edx);
    if ((ecx & (1U << 31)) != 0U) return; /* Running inside VM/KVM -> host manages frequency */
    bool has_eist = (ecx & (1U << 7)) != 0U;

    uint32_t eax6 = 0, ebx6 = 0, ecx6 = 0, edx6 = 0;
    cpuid_leaf(6, 0, &eax6, &ebx6, &ecx6, &edx6);
    bool has_turbo = (eax6 & (1U << 1)) != 0U;
    bool has_hwp   = (eax6 & (1U << 7)) != 0U;

    if (has_eist) {
        uint64_t misc = rdmsr_u64(0x1A0U); /* IA32_MISC_ENABLE */
        uint64_t want = misc | (1ULL << 16);
        if (has_turbo) want &= ~(1ULL << 38); /* Clear Turbo Mode Disable */
        if (want != misc) wrmsr_u64(0x1A0U, want);
    }

    if (has_hwp) {
        uint64_t pm = rdmsr_u64(0x770U); /* IA32_PM_ENABLE */
        if ((pm & 1ULL) == 0ULL) {
            wrmsr_u64(0x770U, 1ULL);
        }
        uint64_t cap = rdmsr_u64(0x771U); /* IA32_HWP_CAPABILITIES */
        uint64_t highest = cap & 0xFFULL;
        uint64_t guar    = (cap >> 8) & 0xFFULL;
        if (highest == 0ULL) highest = 0xFFULL;
        if (guar == 0ULL)    guar    = highest;
        /* IA32_HWP_REQUEST (0x774): Min=Guaranteed, Max=Highest Turbo, Desired=0 (Auto), EPP=0x00 (Max Perf) */
        uint64_t req = (guar & 0xFFULL) | ((highest & 0xFFULL) << 8);
        wrmsr_u64(0x774U, req);
    }
}

/* Calibrate TSC frequency using PIT Channel 2 one-shot (~10 ms gate) */
static uint64_t calibrate_tsc_khz(void) {
    /* PIT base clock = 1,193,182 Hz; 11932 ticks ≈ 10.00015 ms */
    const uint16_t pit_ticks = 11932;

    uint8_t port61 = inb(0x61);
    outb(0x61, (uint8_t)((port61 & ~0x02) | 0x01)); /* Gate high, speaker off */
    outb(0x43, 0xB0); /* Channel 2, lobyte/hibyte, mode 0 (interrupt on terminal count) */
    outb(0x42, (uint8_t)(pit_ticks & 0xFF));
    outb(0x42, (uint8_t)((pit_ticks >> 8) & 0xFF));

    uint64_t start_tsc = rdtsc_ordered();
    /* Wait until PIT Channel 2 output bit (bit 5 of port 0x61) goes high */
    uint32_t guard = 50000000U;
    while (((inb(0x61) & 0x20) == 0) && --guard) {
        __asm__ volatile("pause");
    }
    uint64_t end_tsc = rdtsc_ordered();

    if (guard == 0 || end_tsc <= start_tsc) {
        return 2500000ULL; /* Fallback 2.5 GHz */
    }
    /* ticks over 10 ms -> ticks / 10 = ticks per 1 ms = kHz */
    return (end_tsc - start_tsc) / 10ULL;
}

void cpu_detect_and_calibrate(void) {
    kmemset(&g_cpu, 0, sizeof(g_cpu));

    uint32_t eax, ebx, ecx, edx;
    cpuid_leaf(0, 0, &eax, &ebx, &ecx, &edx);
    uint32_t max_basic = eax;

    ((uint32_t *)g_cpu.vendor)[0] = ebx;
    ((uint32_t *)g_cpu.vendor)[1] = edx;
    ((uint32_t *)g_cpu.vendor)[2] = ecx;
    g_cpu.vendor[12] = '\0';

    if (max_basic >= 1) {
        cpuid_leaf(1, 0, &eax, &ebx, &ecx, &edx);
        g_cpu.has_sse2  = (edx & (1U << 26)) != 0;
        g_cpu.has_sse41 = (ecx & (1U << 19)) != 0;
        g_cpu.has_fma   = (ecx & (1U << 12)) != 0;
        g_cpu.has_avx    = (ecx & (1U << 28)) != 0;
        g_cpu.has_f16c   = (ecx & (1U << 29)) != 0;
        g_cpu.has_rdrand = (ecx & (1U << 30)) != 0;

        bool osxsave = (ecx & (1U << 27)) != 0;
        if (osxsave) {
            uint64_t xcr0 = xgetbv_u64(0);
            g_cpu.avx_os_enabled = ((xcr0 & 0x06ULL) == 0x06ULL);
        }
    }

    if (max_basic >= 7) {
        cpuid_leaf(7, 0, &eax, &ebx, &ecx, &edx);
        g_cpu.has_avx2   = (ebx & (1U << 5))  != 0;
        g_cpu.has_smep   = (ebx & (1U << 7))  != 0;
        g_cpu.has_rdseed = (ebx & (1U << 18)) != 0;
        g_cpu.has_smap   = (ebx & (1U << 20)) != 0;
    }

    /* Extended CPUID 0x80000001 (Hardware NX bit) & Brand string leaves 0x80000002 .. 0x80000004 */
    cpuid_leaf(0x80000000U, 0, &eax, &ebx, &ecx, &edx);
    uint32_t max_ext = eax;
    if (max_ext >= 0x80000001U) {
        cpuid_leaf(0x80000001U, 0, &eax, &ebx, &ecx, &edx);
        g_cpu.has_nx = (edx & (1U << 20)) != 0;
    }
    if (max_ext >= 0x80000004U) {
        uint32_t *dst = (uint32_t *)g_cpu.brand;
        for (uint32_t leaf = 0x80000002U; leaf <= 0x80000004U; ++leaf) {
            cpuid_leaf(leaf, 0, &dst[0], &dst[1], &dst[2], &dst[3]);
            dst += 4;
        }
        g_cpu.brand[48] = '\0';
    } else {
        kstrcpy(g_cpu.brand, "x86_64 Generic Processor");
    }

    cpu_unlock_max_performance();
    g_cpu.tsc_khz = calibrate_tsc_khz();
}

const cpu_features_t *cpu_get_features(void) {
    return &g_cpu;
}

uint64_t cpu_cycles_to_us(uint64_t cycles) {
    if (g_cpu.tsc_khz == 0) return 0;
    return (cycles * 1000ULL) / g_cpu.tsc_khz;
}

void cpu_shutdown_qemu(void) {
    /* QEMU PIIX4 / Q35 ACPI poweroff ports */
    outw(0x604, 0x2000);
    outw(0xB004, 0x2000);
    for (;;) {
        __asm__ volatile("cli; hlt");
    }
}
