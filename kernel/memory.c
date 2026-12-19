#include "memory.h"
#include "cpu.h"
#include "types.h"

extern uint8_t  _kernel_start[];
extern uint8_t  _kernel_end[];
extern uint64_t boot_pml4[];
extern uint64_t boot_pdpt[];
extern uint64_t boot_pd0[];

typedef struct PACKED {
    uint32_t flags;
    uint32_t mem_lower;
    uint32_t mem_upper;
    uint32_t boot_device;
    uint32_t cmdline;
    uint32_t mods_count;
    uint32_t mods_addr;
    uint32_t syms[4];
    uint32_t mmap_length;
    uint32_t mmap_addr;
} mb1_info_t;

typedef struct PACKED {
    uint32_t size;
    uint64_t addr;
    uint64_t len;
    uint32_t type;
} mb1_mmap_entry_t;

typedef struct PACKED {
    uint32_t mod_start;
    uint32_t mod_end;
    uint32_t string;
    uint32_t reserved;
} mb1_module_t;

typedef struct PACKED {
    uint32_t type;
    uint32_t size;
} mb2_tag_t;

static uint64_t       g_total_ram_bytes = 256ULL * 1024ULL * 1024ULL;
static uint64_t       g_heap_base = 0;
static uint64_t       g_heap_cap  = 0;
static uint64_t       g_heap_used = 0;
static tensor_arena_t g_tensor_arena;
static boot_module_t  g_boot_mod;
static boot_module_t  g_fw_mod;
static boot_fb_info_t g_boot_fb;
static uint64_t       g_acpi_rsdp_phys = 0;
static char           g_kernel_cmdline[1024];

const char *memory_get_kernel_cmdline(void) { return g_kernel_cmdline; }
const boot_fb_info_t *memory_get_boot_fb(void) { return &g_boot_fb; }
const boot_module_t *memory_get_fw_module(void) { return &g_fw_mod; }
uint64_t memory_get_acpi_rsdp(void) { return g_acpi_rsdp_phys; }

static void copy_str_bounded(char *dst, size_t cap, const char *src) {
    if (!dst || cap == 0) return;
    if (!src) { dst[0] = '\0'; return; }
    size_t i = 0;
    while (i + 1 < cap && src[i] != '\0') {
        dst[i] = src[i];
        i++;
    }
    dst[i] = '\0';
}

void memory_init(uint32_t mb_magic, uint64_t mb_info_phys) {
    kmemset(&g_boot_mod, 0, sizeof(g_boot_mod));
    kmemset(&g_fw_mod, 0, sizeof(g_fw_mod));
    kmemset(&g_boot_fb, 0, sizeof(g_boot_fb));
    kmemset(&g_tensor_arena, 0, sizeof(g_tensor_arena));
    g_acpi_rsdp_phys = 0;
    g_kernel_cmdline[0] = '\0';

    uint64_t kernel_end_phys  = (uint64_t)(uintptr_t)_kernel_end;
    uint64_t highest_reserved = kernel_end_phys;
    uint64_t mod_phys_start   = 0;
    uint64_t low_ram_limit    = 256ULL * 1024ULL * 1024ULL;
    uint64_t high_ram_base    = 0;
    uint64_t high_ram_end     = 0;
    uint64_t mb2_low_base     = 0;
    uint64_t mb2_low_end      = 0;

    if (mb_magic == 0x2BADB002U && mb_info_phys != 0) {
        const mb1_info_t *mb = (const mb1_info_t *)(uintptr_t)mb_info_phys;
        if (mb->flags & (1U << 0)) {
            low_ram_limit = (1024ULL + (uint64_t)mb->mem_upper) * 1024ULL;
        }
        if ((mb->flags & (1U << 6)) && mb->mmap_length > 0 && mb->mmap_addr != 0) {
            uint32_t off = 0;
            while (off + 20 <= mb->mmap_length) {
                const mb1_mmap_entry_t *e = (const mb1_mmap_entry_t *)(uintptr_t)(mb->mmap_addr + off);
                if (e->size == 0) break;
                if (e->type == 1) {
                    if (e->addr < 0xE0000000ULL) {
                        uint64_t end = e->addr + e->len;
                        if (end > 0xE0000000ULL) end = 0xE0000000ULL;
                        if (end > low_ram_limit) low_ram_limit = end;
                    } else if (e->addr >= 0x100000000ULL && e->addr < 0x1000000000ULL) {
                        uint64_t end = e->addr + e->len;
                        if (end > 0x1000000000ULL) end = 0x1000000000ULL;
                        if ((end - e->addr) > (high_ram_end - high_ram_base)) {
                            high_ram_base = e->addr;
                            high_ram_end  = end;
                        }
                    }
                }
                off += e->size + 4U;
            }
        }
        if ((mb->flags & (1U << 2)) && mb->cmdline != 0) {
            copy_str_bounded(g_kernel_cmdline, sizeof(g_kernel_cmdline),
                             (const char *)(uintptr_t)mb->cmdline);
        }
        if ((mb->flags & (1U << 3)) && mb->mods_count >= 1 && mb->mods_addr != 0) {
            const mb1_module_t *mods = (const mb1_module_t *)(uintptr_t)mb->mods_addr;
            for (uint32_t mi = 0; mi < mb->mods_count; ++mi) {
                const mb1_module_t *mod = &mods[mi];
                if (mod->mod_end <= mod->mod_start) continue;
                const uint8_t *mptr = (const uint8_t *)(uintptr_t)mod->mod_start;
                size_t msz = (size_t)(mod->mod_end - mod->mod_start);
                bool is_nvfw = (msz >= 64U && mptr[0] == 'N' && mptr[1] == 'V' &&
                                mptr[2] == 'F' && mptr[3] == 'W' && mptr[4] == '1');
                boot_module_t *dst = is_nvfw ? &g_fw_mod
                                             : (!g_boot_mod.present ? &g_boot_mod : NULL);
                if (dst) {
                    dst->data       = (const void *)mptr;
                    dst->size_bytes = msz;
                    dst->present    = true;
                    if (mod->string) {
                        copy_str_bounded(dst->cmdline, sizeof(dst->cmdline),
                                         (const char *)(uintptr_t)mod->string);
                    }
                }
                if (mod_phys_start == 0 || (uint64_t)mod->mod_start < mod_phys_start) {
                    mod_phys_start = (uint64_t)mod->mod_start;
                }
                if ((uint64_t)mod->mod_end > highest_reserved && (uint64_t)mod->mod_end < 0xE0000000ULL) {
                    highest_reserved = (uint64_t)mod->mod_end;
                }
            }
        }
    } else if (mb_magic == 0x36D76289U && mb_info_phys != 0) {
        const uint8_t *p = (const uint8_t *)(uintptr_t)(mb_info_phys + 8);
        for (;;) {
            const mb2_tag_t *tag = (const mb2_tag_t *)p;
            if (tag->type == 0 || tag->size < 8) break;

            if (tag->type == 1) {
                copy_str_bounded(g_kernel_cmdline, sizeof(g_kernel_cmdline),
                                 (const char *)(p + 8));
            } else if (tag->type == 3) {
                uint32_t mod_start = *(const uint32_t *)(p + 8);
                uint32_t mod_end   = *(const uint32_t *)(p + 12);
                if (mod_end > mod_start) {
                    const uint8_t *mptr = (const uint8_t *)(uintptr_t)mod_start;
                    size_t msz = (size_t)(mod_end - mod_start);
                    bool is_nvfw = (msz >= 64U && mptr[0] == 'N' && mptr[1] == 'V' &&
                                    mptr[2] == 'F' && mptr[3] == 'W' && mptr[4] == '1');
                    boot_module_t *dst = is_nvfw ? &g_fw_mod
                                                 : (!g_boot_mod.present ? &g_boot_mod : NULL);
                    if (dst) {
                        dst->data       = (const void *)mptr;
                        dst->size_bytes = msz;
                        dst->present    = true;
                        copy_str_bounded(dst->cmdline, sizeof(dst->cmdline),
                                         (const char *)(p + 16));
                    }
                    if (mod_phys_start == 0 || (uint64_t)mod_start < mod_phys_start) {
                        mod_phys_start = (uint64_t)mod_start;
                    }
                    if ((uint64_t)mod_end > highest_reserved && (uint64_t)mod_end < 0xE0000000ULL) {
                        highest_reserved = (uint64_t)mod_end;
                    }
                }
            } else if (tag->type == 0x4E42U && !g_boot_mod.present) {
                /* Native 64-bit High-RAM Module Tag (supports > 4 GiB physical RAM!) */
                uint64_t mod_start64 = *(const uint64_t *)(p + 8);
                uint64_t mod_size64  = *(const uint64_t *)(p + 16);
                if (mod_size64 > 0 && mod_start64 < 0x1000000000ULL) {
                    g_boot_mod.data       = (const void *)(uintptr_t)mod_start64;
                    g_boot_mod.size_bytes = (size_t)mod_size64;
                    g_boot_mod.present    = true;
                    mod_phys_start        = mod_start64;
                    copy_str_bounded(g_boot_mod.cmdline, sizeof(g_boot_mod.cmdline),
                                     (const char *)(p + 24));
                    uint64_t mod_end64 = mod_start64 + mod_size64;
                    if (mod_end64 > highest_reserved && mod_end64 < 0xE0000000ULL) {
                        highest_reserved = mod_end64;
                    }
                }
            } else if (tag->type == 0x4E56U && !g_fw_mod.present) {
                /* Signed NVIDIA GSP/Falcon Firmware Bundle Tag (64-bit High-RAM) */
                uint64_t fw_start64 = *(const uint64_t *)(p + 8);
                uint64_t fw_size64  = *(const uint64_t *)(p + 16);
                if (fw_size64 >= 64ULL && fw_start64 < 0x1000000000ULL) {
                    g_fw_mod.data       = (const void *)(uintptr_t)fw_start64;
                    g_fw_mod.size_bytes = (size_t)fw_size64;
                    g_fw_mod.present    = true;
                    copy_str_bounded(g_fw_mod.cmdline, sizeof(g_fw_mod.cmdline), "NVFW.BIN");
                    uint64_t fw_end64 = fw_start64 + fw_size64;
                    if (fw_end64 > highest_reserved && fw_end64 < 0xE0000000ULL) {
                        highest_reserved = fw_end64;
                    }
                }
            } else if (tag->type == 4) {
                uint32_t mem_upper = *(const uint32_t *)(p + 12);
                uint64_t basic_ram = (1024ULL + (uint64_t)mem_upper) * 1024ULL;
                if (basic_ram > low_ram_limit) {
                    low_ram_limit = basic_ram;
                }
            } else if (tag->type == 6) {
                uint32_t entry_size = *(const uint32_t *)(p + 8);
                if (entry_size >= 24) {
                    uint64_t max_avail_end = 0;
                    for (uint32_t off = 16; off + entry_size <= tag->size; off += entry_size) {
                        uint64_t base = *(const uint64_t *)(p + off);
                        uint64_t len  = *(const uint64_t *)(p + off + 8);
                        uint32_t mtyp = *(const uint32_t *)(p + off + 16);
                        if (mtyp == 1 && base < 0xE0000000ULL) {
                            uint64_t end = base + len;
                            if (end > 0xDF000000ULL) end = 0xDF000000ULL;
                            if (end > max_avail_end) max_avail_end = end;
                            uint64_t s0 = (base > kernel_end_phys + 65536ULL) ? base : (kernel_end_phys + 65536ULL);
                            if (end > s0 && (end - s0) > (mb2_low_end - mb2_low_base)) {
                                mb2_low_base = s0;
                                mb2_low_end  = end;
                            }
                        } else if (mtyp == 1 && base >= 0x100000000ULL && base < 0x1000000000ULL) {
                            uint64_t end = base + len;
                            if (end > 0x1000000000ULL) end = 0x1000000000ULL;
                            if ((end - base) > (high_ram_end - high_ram_base)) {
                                high_ram_base = base;
                                high_ram_end  = end;
                            }
                        }
                    }
                    if (max_avail_end > (32ULL * 1024ULL * 1024ULL)) {
                        low_ram_limit = max_avail_end;
                    }
                }
            } else if (tag->type == 8) { /* Framebuffer info (UEFI GOP / VESA, including 64-bit >4GiB BARs!) */
                uint64_t fb_addr = *(const uint64_t *)(p + 8);
                uint32_t pitch   = *(const uint32_t *)(p + 16);
                uint32_t width   = *(const uint32_t *)(p + 20);
                uint32_t height  = *(const uint32_t *)(p + 24);
                uint8_t  bpp     = *(const uint8_t *)(p + 28);
                uint8_t  fb_type = *(const uint8_t *)(p + 29);
                if (fb_type == 1 && (bpp == 32 || bpp == 24) && fb_addr < 0x1000000000ULL) {
                    g_boot_fb.phys_addr = fb_addr;
                    g_boot_fb.pitch     = pitch;
                    g_boot_fb.width     = width;
                    g_boot_fb.height    = height;
                    g_boot_fb.bpp       = bpp;
                    g_boot_fb.bgr_swap  = false;
                    if (tag->size >= 38) {
                        uint8_t red_pos  = *(const uint8_t *)(p + 32);
                        uint8_t blue_pos = *(const uint8_t *)(p + 36);
                        if (red_pos == 0 && blue_pos == 16) {
                            g_boot_fb.bgr_swap = true;
                        }
                    }
                    g_boot_fb.present   = true;
                }
            } else if (tag->type == 15) {
                g_acpi_rsdp_phys = (uint64_t)(uintptr_t)(p + 8);
            } else if (tag->type == 14 && g_acpi_rsdp_phys == 0) {
                g_acpi_rsdp_phys = (uint64_t)(uintptr_t)(p + 8);
            }
            p += align_up_u64(tag->size, 8);
        }
    }

    if (low_ram_limit > 0xDF000000ULL) {
        low_ram_limit = 0xDF000000ULL;
    }

    /* Check free Low-RAM both after module and before top-down GRUB UEFI module, plus High-RAM >= 4 GiB */
    uint64_t after_mod_start = align_up_u64(highest_reserved + 65536ULL, 2ULL * 1024ULL * 1024ULL);
    uint64_t after_mod_cap   = (low_ram_limit > after_mod_start) ? (low_ram_limit - after_mod_start) : 0;

    uint64_t before_mod_start = align_up_u64(kernel_end_phys + 65536ULL, 2ULL * 1024ULL * 1024ULL);
    uint64_t before_mod_end   = (mod_phys_start > 2ULL * 1024ULL * 1024ULL)
                              ? (mod_phys_start & ~(2ULL * 1024ULL * 1024ULL - 1ULL))
                              : 0;
    uint64_t before_mod_cap   = (before_mod_end > before_mod_start) ? (before_mod_end - before_mod_start) : 0;

    uint64_t low_bank_base = after_mod_start;
    uint64_t low_bank_cap  = after_mod_cap;
    if (before_mod_cap > low_bank_cap) {
        low_bank_base = before_mod_start;
        low_bank_cap  = before_mod_cap;
    }
    if (mb2_low_end > mb2_low_base) {
        /* Clamp Multiboot2/UEFI Low-RAM bank strictly inside verified mtyp==1 span (avoids ACPI NVS/RT!) */
        uint64_t s0 = align_up_u64(mb2_low_base, 2ULL * 1024ULL * 1024ULL);
        uint64_t s1 = mb2_low_end & ~(2ULL * 1024ULL * 1024ULL - 1ULL);
        if (mod_phys_start != 0 && mod_phys_start < 0xE0000000ULL) {
            uint64_t m0 = mod_phys_start & ~(2ULL * 1024ULL * 1024ULL - 1ULL);
            uint64_t raw_m1 = g_boot_mod.present ? (mod_phys_start + g_boot_mod.size_bytes) : mod_phys_start;
            if (highest_reserved > raw_m1) raw_m1 = highest_reserved;
            uint64_t m1 = align_up_u64(raw_m1, 2ULL * 1024ULL * 1024ULL);
            if (m0 < s1 && m1 > s0) {
                uint64_t pre  = (m0 > s0) ? (m0 - s0) : 0;
                uint64_t post = (s1 > m1) ? (s1 - m1) : 0;
                if (post >= pre) s0 = m1;
                else             s1 = m0;
            }
        }
        if (s1 > s0 && (s1 - s0) >= 64ULL * 1024ULL * 1024ULL) {
            low_bank_base = s0;
            low_bank_cap  = s1 - s0;
        }
    }

    /* Guard High-RAM Tensor Arena against overlapping a 64-bit High-RAM Boot Module (>= 4 GiB)! */
    if (g_boot_mod.present && (mod_phys_start + g_boot_mod.size_bytes) > 0x100000000ULL && high_ram_end > high_ram_base) {
        uint64_t m0 = (mod_phys_start > 0x100000000ULL)
                    ? (mod_phys_start & ~(2ULL * 1024ULL * 1024ULL - 1ULL))
                    : 0x100000000ULL;
        uint64_t m1 = align_up_u64(mod_phys_start + g_boot_mod.size_bytes, 2ULL * 1024ULL * 1024ULL);
        if (m0 < high_ram_end && m1 > high_ram_base) {
            uint64_t pre_sz  = (m0 > high_ram_base) ? (m0 - high_ram_base) : 0;
            uint64_t post_sz = (high_ram_end > m1)  ? (high_ram_end - m1)  : 0;
            if (post_sz >= pre_sz) {
                high_ram_base = m1;
            } else {
                high_ram_end = m0;
            }
        }
    }

    uint64_t high_usable  = (high_ram_end > high_ram_base) ? (high_ram_end - high_ram_base) : 0;
    g_total_ram_bytes     = low_ram_limit + high_usable;
    uint64_t hi_aligned   = align_up_u64(high_ram_base, 2ULL * 1024ULL * 1024ULL);
    uint64_t hi_arena_cap = (high_ram_end > hi_aligned) ? (high_ram_end - hi_aligned) : 0;

    if (mb_magic == 0x36D76289U && hi_arena_cap >= 256ULL * 1024ULL * 1024ULL) {
        /* On 64-bit UEFI High-RAM systems, keep both Kernel Heap & Tensor Arena in verified High-RAM! */
        uint64_t heap_bytes = 96ULL * 1024ULL * 1024ULL;
        g_heap_base   = hi_aligned;
        g_heap_cap    = heap_bytes;
        g_heap_used   = 0;
        hi_aligned   += heap_bytes;
        hi_arena_cap -= heap_bytes;
    } else if (low_bank_cap >= 96ULL * 1024ULL * 1024ULL) {
        uint64_t heap_bytes = low_bank_cap / 4ULL;
        if (heap_bytes < 64ULL * 1024ULL * 1024ULL) {
            heap_bytes = 64ULL * 1024ULL * 1024ULL;
        }
        if (heap_bytes > 96ULL * 1024ULL * 1024ULL) heap_bytes = 96ULL * 1024ULL * 1024ULL;
        heap_bytes = align_up_u64(heap_bytes, 2ULL * 1024ULL * 1024ULL);

        g_heap_base   = low_bank_base;
        g_heap_cap    = heap_bytes;
        g_heap_used   = 0;
        low_bank_base += heap_bytes;
        low_bank_cap  -= heap_bytes;
    } else if (hi_arena_cap >= 128ULL * 1024ULL * 1024ULL) {
        uint64_t heap_bytes = 64ULL * 1024ULL * 1024ULL;
        g_heap_base   = hi_aligned;
        g_heap_cap    = heap_bytes;
        g_heap_used   = 0;
        hi_aligned   += heap_bytes;
        hi_arena_cap -= heap_bytes;
    } else {
        g_heap_base   = after_mod_start;
        g_heap_cap    = 32ULL * 1024ULL * 1024ULL;
        g_heap_used   = 0;
        low_bank_base = after_mod_start + g_heap_cap;
        low_bank_cap  = 64ULL * 1024ULL * 1024ULL;
    }

    if (hi_arena_cap > low_bank_cap) {
        g_tensor_arena.base_phys      = hi_aligned;
        g_tensor_arena.capacity_bytes = hi_arena_cap;
    } else {
        g_tensor_arena.base_phys      = low_bank_base;
        g_tensor_arena.capacity_bytes = low_bank_cap;
    }
    g_tensor_arena.used_bytes     = 0;
    g_tensor_arena.peak_bytes     = 0;
    g_tensor_arena.alloc_count    = 0;
}

void *kmalloc_aligned(size_t size, size_t alignment) {
    if (alignment < CACHE_LINE_BYTES) alignment = CACHE_LINE_BYTES;
    uint64_t cur = align_up_u64(g_heap_base + g_heap_used, (uint64_t)alignment);
    uint64_t next_used = (cur - g_heap_base) + (uint64_t)size;
    if (next_used > g_heap_cap) return NULL;
    g_heap_used = next_used;
    void *ptr = (void *)(uintptr_t)cur;
    kmemset(ptr, 0, size);
    return ptr;
}

void *kmalloc(size_t size) {
    return kmalloc_aligned(size, CACHE_LINE_BYTES);
}

tensor_arena_t *memory_get_tensor_arena(void) { return &g_tensor_arena; }

void *arena_alloc(tensor_arena_t *arena, size_t size) {
    if (!arena || size == 0) return NULL;
    uint64_t aligned_off = align_up_u64(arena->used_bytes, CACHE_LINE_BYTES);
    if (aligned_off + size > arena->capacity_bytes) return NULL;
    void *ptr = (void *)(uintptr_t)(arena->base_phys + aligned_off);
    arena->used_bytes = aligned_off + size;
    if (arena->used_bytes > arena->peak_bytes) {
        arena->peak_bytes = arena->used_bytes;
    }
    arena->alloc_count++;
    return ptr;
}

uint64_t arena_mark(const tensor_arena_t *arena) {
    return arena ? arena->used_bytes : 0;
}

void arena_reset_to(tensor_arena_t *arena, uint64_t mark) {
    if (arena && mark <= arena->used_bytes) {
        arena->used_bytes = mark;
    }
}

const boot_module_t *memory_get_boot_module(void) { return &g_boot_mod; }

bool memory_map_mmio_2m(uint64_t phys_addr, size_t byte_len, bool write_combining) {
    if (phys_addr < 0x100000ULL || byte_len == 0) return false;
    uint64_t end_phys = phys_addr + (uint64_t)byte_len;
    if (end_phys < phys_addr || (end_phys >> 48) != 0ULL) return false;

    uint64_t start_2m = phys_addr & ~0x1FFFFFULL;
    uint64_t end_2m   = (end_phys + 0x1FFFFFULL) & ~0x1FFFFFULL;
    uint64_t nx_bit   = cpu_get_features()->has_nx ? (1ULL << 63) : 0ULL;
    uint64_t attr     = write_combining ? (1ULL << 12) : 0x18ULL;

    for (uint64_t addr = start_2m; addr < end_2m; addr += 0x200000ULL) {
        uint64_t pml4_i = (addr >> 39) & 0x1FFULL;
        uint64_t pdpt_i = (addr >> 30) & 0x1FFULL;
        uint64_t pd_i   = (addr >> 21) & 0x1FFULL;

        uint64_t *pdpt = NULL;
        if (pml4_i == 0ULL) {
            pdpt = boot_pdpt;
        } else if ((boot_pml4[pml4_i] & 1ULL) != 0ULL) {
            pdpt = (uint64_t *)(uintptr_t)(boot_pml4[pml4_i] & 0x000FFFFFFFFFF000ULL);
        } else {
            pdpt = (uint64_t *)kmalloc_aligned(4096, 4096);
            if (!pdpt) return false;
            boot_pml4[pml4_i] = ((uint64_t)(uintptr_t)pdpt) | 0x03ULL;
        }

        uint64_t *pd = NULL;
        if (pml4_i == 0ULL && pdpt_i < 64ULL) {
            pd = &boot_pd0[pdpt_i * 512ULL];
        } else if ((pdpt[pdpt_i] & 1ULL) != 0ULL) {
            pd = (uint64_t *)(uintptr_t)(pdpt[pdpt_i] & 0x000FFFFFFFFFF000ULL);
        } else {
            pd = (uint64_t *)kmalloc_aligned(4096, 4096);
            if (!pd) return false;
            pdpt[pdpt_i] = ((uint64_t)(uintptr_t)pd) | 0x03ULL;
        }

        pd[pd_i] = addr | 0x83ULL | attr | nx_bit;
    }

    uint64_t cr3v = 0;
    __asm__ volatile("mov %%cr3, %0\n\tmov %0, %%cr3" : "=&r"(cr3v) : : "memory");
    return true;
}

void memory_get_stats(mem_stats_t *out_stats) {
    if (!out_stats) return;
    out_stats->total_ram_bytes       = g_total_ram_bytes;
    out_stats->kernel_image_bytes    = (uint64_t)((uintptr_t)_kernel_end - (uintptr_t)_kernel_start);
    out_stats->heap_base             = g_heap_base;
    out_stats->heap_capacity         = g_heap_cap;
    out_stats->heap_used             = g_heap_used;
    out_stats->tensor_arena_capacity = g_tensor_arena.capacity_bytes;
    out_stats->tensor_arena_used     = g_tensor_arena.used_bytes;
}
