#pragma once

#include "console.h"
#include "types.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint64_t phys_addr;
    uint32_t pitch;
    uint32_t width;
    uint32_t height;
    uint8_t  bpp;
    bool     bgr_swap; /* True if UEFI GOP uses RGBX (Red at bit 0) instead of BGRX (Red at bit 16) */
    bool     present;
} boot_fb_info_t;

bool gop_term_init(const boot_fb_info_t *fb, bool disable);
bool gop_term_is_active(void);
void gop_term_clear(void);
void gop_term_set_color(vga_color_t fg, vga_color_t bg);
void gop_term_putc(char c);
void gop_term_puts(const char *s);
void gop_term_poll_mouse(void);
void gop_term_refresh_hud(bool force);
void gop_term_record_bench(uint32_t avx2_gflops_x100, uint32_t q8_gops_x100);

#ifdef __cplusplus
}
#endif
