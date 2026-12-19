/*
 * llm.efi — Lean Bare-Metal UEFI x86_64 Kernel Entry
 * Zero Linux | Zero Windows | Zero CUDA | Zero libc
 * Boots directly via UEFI from USB into Turing (SM75) GSP-RM + 128-bit SASS LLM inference.
 */

#include "console.h"
#include "cpu.h"
#include "gop_term.h"
#include "memory.h"
#include "nv_direct.h"
#include "smp.h"
#include "tensor.h"
#include "xhci_hid.h"

extern void shell_run(const char *autorun);

static const char *extract_autorun_arg(const char *cmdline) {
    if (!cmdline) return NULL;
    const char *p = kstrstr_ci(cmdline, "autorun=");
    return p ? (p + 8) : NULL;
}

static void print_banner(void) {
    const cpu_features_t *cpu = cpu_get_features();
    mem_stats_t mem;
    memory_get_stats(&mem);

    console_set_color(VGA_LIGHT_CYAN, VGA_BLACK);
    console_puts("========================================================================\n");
    console_puts("  llm.efi  |  Bare-Metal UEFI USB + NVIDIA SM75 SASS LLM\n");
    console_puts("  Zero Linux | Zero Windows | Zero CUDA | Zero libc\n");
    console_puts("========================================================================\n");
    console_set_color(VGA_LIGHT_GREY, VGA_BLACK);

    console_printf("[CPU] %s @ %lu.%02lu GHz | SMP: %u/%u cores | SIMD: %s\n",
                   cpu->brand,
                   cpu->tsc_khz / 1000000ULL,
                   (cpu->tsc_khz % 1000000ULL) / 10000ULL,
                   smp_get_online_cpus(), smp_get_discovered_cpus(),
                   tensor_get_backend_name());

    console_printf("[MEM] RAM: %lu MiB | Heap: %lu MiB | Tensor Arena: %lu MiB\n",
                   mem.total_ram_bytes / (1024ULL * 1024ULL),
                   mem.heap_capacity / (1024ULL * 1024ULL),
                   mem.tensor_arena_capacity / (1024ULL * 1024ULL));

    const xhci_hid_info_t *usb = xhci_hid_get_info();
    if (usb && usb->present) {
        console_printf("[USB] xHCI %02x:%02x.%u [%04x:%04x] %s | Kbd:%u\n",
                       usb->pci_bus, usb->pci_slot, usb->pci_func,
                       usb->vendor_id, usb->device_id,
                       usb->online ? "ONLINE" : "PROBED",
                       usb->keyboards_found);
    }

    const nv_direct_info_t *nvd = nv_direct_get_info();
    if (nvd && nvd->present && nvd->mmio_ready) {
        console_set_color(VGA_LIGHT_GREEN, VGA_BLACK);
        console_printf("[GPU] %s | %u MiB VRAM | %uC | PCIe Gen%u x%u | Compute:%s\n",
                       nvd->gpu_model, nvd->vram_total_mib, nvd->die_temp_c,
                       nvd->pcie_gen, nvd->pcie_width,
                       nv_direct_compute_ready() ? "LIVE" : "STANDBY");
        console_set_color(VGA_LIGHT_GREY, VGA_BLACK);
    } else {
        console_set_color(VGA_YELLOW, VGA_BLACK);
        console_puts("[GPU] No NVIDIA PCIe GPU detected (CPU AVX2/SSE2 fallback active)\n");
        console_set_color(VGA_LIGHT_GREY, VGA_BLACK);
    }

    if (nvd && nvd->fw_bundle_present) {
        console_printf("[NVF] NVFW.BIN: %lu KiB (%u blobs, GSP %s, SHA:%s)\n",
                       nvd->fw_bundle_bytes / 1024ULL,
                       nvd->fw_blob_count,
                       nvd->fw_version[0] ? nvd->fw_version : "multi-gen",
                       nvd->fw_sha_hex);
    }

    if (gguf_engine_is_loaded()) {
        console_set_color(VGA_LIGHT_GREEN, VGA_BLACK);
        console_printf("[LLM] Loaded: %s (max ctx: %u)\n",
                       gguf_engine_model_name(), gguf_engine_get_max_ctx());
        console_set_color(VGA_LIGHT_GREY, VGA_BLACK);
    } else {
        console_set_color(VGA_YELLOW, VGA_BLACK);
        console_puts("[LLM] No GGUF model loaded. Add \\BOOT\\MODEL.G00 (or build usb-img with MODEL=...).\n");
        console_set_color(VGA_LIGHT_GREY, VGA_BLACK);
    }

    console_puts("Type a prompt to chat, or 'help' for commands.\n\n");
}

void kernel_main(uint32_t mb_magic, uint64_t mb_info_phys) {
    console_init();
    cpu_detect_and_calibrate();
    idt_and_interrupts_init();
    memory_init(mb_magic, mb_info_phys);
    smp_init(memory_get_acpi_rsdp());

    tensor_simd_init();

    const boot_fb_info_t *bfb = memory_get_boot_fb();
    bool disable_gop = (kstrstr_ci(memory_get_kernel_cmdline(), "nogop") != NULL) ||
                       (kstrstr_ci(memory_get_kernel_cmdline(), "nogui") != NULL);
    (void)gop_term_init(bfb, disable_gop);

    xhci_hid_init();
    nv_direct_init((bfb && bfb->present) ? bfb->phys_addr : 0ULL);

    const boot_module_t *mod = memory_get_boot_module();
    if (mod && mod->present && mod->data && mod->size_bytes > 0) {
        if (gguf_engine_try_init(mod->data, mod->size_bytes)) {
            (void)gguf_engine_stage_gddr6_weights();
        }
    }

    print_banner();
    gop_term_refresh_hud(true);
    shell_run(extract_autorun_arg(memory_get_kernel_cmdline()));
}
