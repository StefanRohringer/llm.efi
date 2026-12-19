/*
 * Minimal Interactive Console Shell for llm.efi
 * Supports USB xHCI keyboards, legacy PS/2 keyboards, and COM1 serial UART.
 */

#include "console.h"
#include "cpu.h"
#include "gop_term.h"
#include "memory.h"
#include "nv_direct.h"
#include "smp.h"
#include "tensor.h"

static const char *skip_spaces(const char *s) {
    while (*s == ' ' || *s == '\t') s++;
    return s;
}

static void cmd_help(void) {
    console_puts("Commands:\n");
    console_puts("  <any text>           - Chat directly with the loaded GGUF LLM (ESC aborts)\n");
    console_puts("  nvgpu [status]       - GPU info, BAR0 temp, PCIe link & VRAM bench\n");
    console_puts("  nvgpu boot           - Cold-boot signed GSP-RM/SEC2 firmware + compute channel\n");
    console_puts("  nvgpu fw             - Inspect NVFW.BIN bundle & RSA/Radix3 state\n");
    console_puts("  nvgpu gmmu           - Run 5-level GMMU v2 page-table self-test\n");
    console_puts("  nvgpu sass           - Assemble & verify 128-bit SM75/SM86 SASS DP4A QMD\n");
    console_puts("  nvgpu top            - Live bare-metal nvtop GPU & tok/s HUD\n");
    console_puts("  reset                - Clear conversation KV-cache\n");
    console_puts("  smp / mem / bench    - CPU cores, memory stats, or SIMD GEMV benchmark\n");
    console_puts("  kbd qwertz | qwerty  - Switch keyboard layout (default: qwertz)\n");
    console_puts("  clear / help         - Clear screen / show this help\n");
    console_puts("  poweroff             - Shut down\n");
}

static void cmd_nvgpu(const char *arg) {
    const char *a = arg ? skip_spaces(arg) : "";
    if (kstrncmp(a, "sass", 4) == 0 || kstrncmp(a, "qmd", 3) == 0) {
        static char sbuf[1792];
        nv_direct_compile_sass_pipeline(2560U, 80U, sbuf, sizeof(sbuf));
        console_set_color(VGA_LIGHT_GREEN, VGA_BLACK);
        console_printf("%s\n", sbuf);
        console_set_color(VGA_LIGHT_GREY, VGA_BLACK);
        return;
    }
    if (kstrcmp(a, "fw") == 0 || kstrcmp(a, "firmware") == 0) {
        static char fbuf[1536];
        nv_direct_format_firmware_report(fbuf, sizeof(fbuf));
        console_set_color(VGA_LIGHT_CYAN, VGA_BLACK);
        console_printf("%s\n", fbuf);
        console_set_color(VGA_LIGHT_GREY, VGA_BLACK);
        return;
    }
    if (kstrcmp(a, "gmmu") == 0 || kstrcmp(a, "pt") == 0 || kstrcmp(a, "mmu") == 0) {
        static char gbuf[1280];
        int rc = nv_direct_gmmu_self_test(gbuf, sizeof(gbuf));
        console_set_color(rc == 0 ? VGA_LIGHT_GREEN : VGA_LIGHT_RED, VGA_BLACK);
        console_printf("%s\n", gbuf);
        console_set_color(VGA_LIGHT_GREY, VGA_BLACK);
        return;
    }
    if (kstrcmp(a, "top") == 0 || kstrcmp(a, "hud") == 0 || kstrcmp(a, "nvtop") == 0) {
        static char tbuf[1536];
        nv_direct_format_nvtop(tbuf, sizeof(tbuf));
        console_set_color(VGA_LIGHT_CYAN, VGA_BLACK);
        console_printf("%s\n", tbuf);
        console_set_color(VGA_LIGHT_GREY, VGA_BLACK);
        return;
    }
    if (kstrcmp(a, "boot") == 0 || kstrcmp(a, "load") == 0 || kstrcmp(a, "unlock") == 0) {
        static char bbuf[1536];
        int rc = nv_direct_boot_signed_firmware(bbuf, sizeof(bbuf));
        console_set_color(rc == 0 ? VGA_LIGHT_GREEN : VGA_YELLOW, VGA_BLACK);
        console_printf("%s\n", bbuf);
        console_set_color(VGA_LIGHT_GREY, VGA_BLACK);
        if (rc == 0 && gguf_engine_is_loaded()) {
            (void)gguf_engine_stage_gddr6_weights();
        }
        gop_term_refresh_hud(true);
        return;
    }
    static char buf[1152];
    nv_direct_format_status(buf, sizeof(buf), true);
    console_set_color(VGA_LIGHT_CYAN, VGA_BLACK);
    console_printf("%s\n", buf);
    console_set_color(VGA_LIGHT_GREY, VGA_BLACK);
}

static void cmd_mem(void) {
    mem_stats_t m;
    memory_get_stats(&m);
    console_printf("[MEM] Total: %lu MiB | Kernel: %lu KiB | Heap: %lu/%lu MiB | Arena: %lu/%lu MiB\n",
                   m.total_ram_bytes / (1024ULL * 1024ULL),
                   m.kernel_image_bytes / 1024ULL,
                   m.heap_used / (1024ULL * 1024ULL),
                   m.heap_capacity / (1024ULL * 1024ULL),
                   m.tensor_arena_used / (1024ULL * 1024ULL),
                   m.tensor_arena_capacity / (1024ULL * 1024ULL));
}

static void cmd_smp(void) {
    console_printf("[SMP] %u/%u logical cores online | Backend: %s\n",
                   smp_get_online_cpus(), smp_get_discovered_cpus(), tensor_get_backend_name());
}

static void cmd_bench(void) {
    tensor_bench_result_t r;
    tensor_run_benchmark(&r);
    console_printf("[BENCH] Scalar: %lu.%02lu | SSE2: %lu.%02lu | AVX2: %lu.%02lu | Q8: %lu.%02lu | SMP: %lu.%02lu GFLOPS\n",
                   r.scalar_gflops_x100 / 100ULL, r.scalar_gflops_x100 % 100ULL,
                   r.sse2_gflops_x100 / 100ULL,   r.sse2_gflops_x100 % 100ULL,
                   r.avx2_gflops_x100 / 100ULL,   r.avx2_gflops_x100 % 100ULL,
                   r.q8_gops_x100 / 100ULL,       r.q8_gops_x100 % 100ULL,
                   r.smp_gflops_x100 / 100ULL,    r.smp_gflops_x100 % 100ULL);
    gop_term_record_bench((uint32_t)r.avx2_gflops_x100, (uint32_t)r.q8_gops_x100);
}

static void cmd_chat(const char *prompt) {
    if (!gguf_engine_is_loaded()) {
        console_set_color(VGA_YELLOW, VGA_BLACK);
        console_puts("[LLM] No GGUF model loaded. Boot with \\BOOT\\MODEL.G00.\n");
        console_set_color(VGA_LIGHT_GREY, VGA_BLACK);
        return;
    }
    char stats[160];
    stats[0] = '\0';
    console_set_color(VGA_LIGHT_CYAN, VGA_BLACK);
    console_puts("ai> ");
    console_set_color(VGA_WHITE, VGA_BLACK);
    gguf_engine_stream_chat(prompt, 256, true, false, stats, sizeof(stats));
    console_set_color(VGA_DARK_GREY, VGA_BLACK);
    if (stats[0]) console_printf("\n[%s]\n", stats);
    else console_putc('\n');
    console_set_color(VGA_LIGHT_GREY, VGA_BLACK);
    gop_term_refresh_hud(true);
}

static void execute_line(const char *raw) {
    const char *line = skip_spaces(raw);
    if (!line[0]) return;

    if (kstrcmp(line, "help") == 0 || kstrcmp(line, "?") == 0) {
        cmd_help();
    } else if (kstrcmp(line, "clear") == 0 || kstrcmp(line, "cls") == 0) {
        console_clear();
    } else if (kstrcmp(line, "nvgpu") == 0 || kstrcmp(line, "gpu") == 0) {
        cmd_nvgpu("");
    } else if (kstrncmp(line, "nvgpu ", 6) == 0) {
        cmd_nvgpu(line + 6);
    } else if (kstrcmp(line, "nvtop") == 0) {
        cmd_nvgpu("top");
    } else if (kstrcmp(line, "nvgpu_sass") == 0) {
        cmd_nvgpu("sass");
    } else if (kstrcmp(line, "nvgpu_gmmu") == 0) {
        cmd_nvgpu("gmmu");
    } else if (kstrcmp(line, "reset") == 0) {
        gguf_engine_reset_chat();
        console_puts("[LLM] Conversation KV-cache reset.\n");
    } else if (kstrcmp(line, "mem") == 0) {
        cmd_mem();
    } else if (kstrcmp(line, "smp") == 0) {
        cmd_smp();
    } else if (kstrcmp(line, "bench") == 0) {
        cmd_bench();
    } else if (kstrcmp(line, "kbd qwertz") == 0) {
        console_set_kbd_layout(true);
        console_puts("[KBD] Layout: QWERTZ\n");
    } else if (kstrcmp(line, "kbd qwerty") == 0) {
        console_set_kbd_layout(false);
        console_puts("[KBD] Layout: QWERTY\n");
    } else if (kstrcmp(line, "poweroff") == 0 || kstrcmp(line, "shutdown") == 0) {
        console_puts("Shutting down...\n");
        cpu_shutdown_qemu();
    } else {
        cmd_chat(line);
    }
}

void shell_run(const char *autorun) {
    if (autorun && autorun[0]) {
        char script[256];
        size_t i = 0;
        while (autorun[i] && autorun[i] != ' ' && i + 1 < sizeof(script)) {
            script[i] = autorun[i];
            i++;
        }
        script[i] = '\0';

        char *cur = script;
        while (*cur) {
            char *sep = cur;
            while (*sep && *sep != ';') sep++;
            char saved = *sep;
            *sep = '\0';
            console_set_color(VGA_LIGHT_GREEN, VGA_BLACK);
            console_printf("llm.efi> %s\n", cur);
            console_set_color(VGA_LIGHT_GREY, VGA_BLACK);
            execute_line(cur);
            if (saved == '\0') break;
            cur = sep + 1;
        }
    }

    char line_buf[512];
    for (;;) {
        console_set_color(VGA_LIGHT_GREEN, VGA_BLACK);
        console_puts("llm.efi> ");
        console_set_color(VGA_WHITE, VGA_BLACK);
        console_readline(line_buf, sizeof(line_buf));
        console_set_color(VGA_LIGHT_GREY, VGA_BLACK);
        execute_line(line_buf);
    }
}
