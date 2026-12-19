#pragma once

#include "gop_term.h"
#include "types.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    const void *data;
    size_t      size_bytes;
    char        cmdline[64];
    bool        present;
} boot_module_t;

typedef struct {
    uint64_t base_phys;
    uint64_t capacity_bytes;
    uint64_t used_bytes;
    uint64_t peak_bytes;
    uint32_t alloc_count;
} tensor_arena_t;

typedef struct {
    uint64_t total_ram_bytes;
    uint64_t kernel_image_bytes;
    uint64_t heap_base;
    uint64_t heap_capacity;
    uint64_t heap_used;
    uint64_t tensor_arena_capacity;
    uint64_t tensor_arena_used;
} mem_stats_t;

void memory_init(uint32_t mb_magic, uint64_t mb_info_phys);
bool memory_map_mmio_2m(uint64_t phys_addr, size_t byte_len, bool write_combining);
void *kmalloc_aligned(size_t size, size_t alignment);
void *kmalloc(size_t size);

tensor_arena_t *memory_get_tensor_arena(void);
void *arena_alloc(tensor_arena_t *arena, size_t size);
uint64_t arena_mark(const tensor_arena_t *arena);
void arena_reset_to(tensor_arena_t *arena, uint64_t mark);

const boot_module_t *memory_get_boot_module(void);
const boot_module_t *memory_get_fw_module(void);
const boot_fb_info_t *memory_get_boot_fb(void);
uint64_t memory_get_acpi_rsdp(void);
const char *memory_get_kernel_cmdline(void);
void memory_get_stats(mem_stats_t *out_stats);

#ifdef __cplusplus
}
#endif
