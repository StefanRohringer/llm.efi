#pragma once

#include "types.h"

#ifdef __cplusplus
extern "C" {
#endif

#define SMP_MAX_CPUS 16

typedef void (*smp_parallel_fn)(uint32_t cpu_idx, size_t begin, size_t end, void *ctx);

typedef struct {
    uint32_t cpu_idx;
    uint8_t  apic_id;
    bool     online;
    bool     avx_enabled;
    uint64_t tasks_executed;
    uint64_t busy_cycles;
} smp_cpu_info_t;

void smp_init(uint64_t acpi_rsdp_hint);
uint32_t smp_get_online_cpus(void);
uint32_t smp_get_discovered_cpus(void);
const smp_cpu_info_t *smp_get_cpu_info(uint32_t cpu_idx);

/* Sub-100ns lock-free bare-metal parallel work dispatch across all online cores */
void smp_parallel_for(size_t total_items, smp_parallel_fn fn, void *ctx);

/* Autotuner knobs: limit worker CPUs (0 = all) and tiles handed out per worker (1..16) */
void smp_set_tuning(uint32_t max_workers, uint32_t tiles_per_cpu);
void smp_get_tuning(uint32_t *out_max_workers, uint32_t *out_tiles_per_cpu);

/* Strict 1-to-1 per-CPU hardware broadcast (runs fn exactly once on every online CPU 0..N-1) */
void smp_on_each_cpu(smp_parallel_fn fn, void *ctx);

#ifdef __cplusplus
}
#endif
