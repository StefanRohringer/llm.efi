/*
 * llm.efi — Futuristic Aerospace Glass Cockpit (32-bit UEFI GOP)
 *
 * Original 3-tier horizontal flight-deck layout rendered directly to UEFI GOP
 * with zero OS, zero window manager, zero libm, and zero external assets:
 *   - Deep cosmic indigo horizon with subtle aurora radial bloom & precision ticks
 *   - TOP INSTRUMENT CLUSTER: dual 240-deg anti-aliased radial arc gauges (Left:
 *     GPU VRAM + Die Temp + PCIe, Right: Arena/KV + AVX2/Q8 GFLOPS), flanking a
 *     central animated Turing SM75 hexagon die-core hologram, hero tok/s readout,
 *     and 4-node ignition pipeline (NVFW -> GSP -> GMMU -> CE)
 *   - MIDDLE FLOATING GLASS DECK: full-width frosted dialogue & console panel
 *     with specular top highlight edge, model/layout badges, and inline sparkline
 *   - BOTTOM DETACHED PILL DOCK: hovering VisionOS-style action capsule driven by
 *     live USB xHCI HID / PS/2 mouse cursor + side coordinate capsules
 */

#include "gop_term.h"
#include "cpu.h"
#include "font8x16.h"
#include "memory.h"
#include "mouse.h"
#include "nv_direct.h"
#include "smp.h"
#include "tensor.h"
#include "xhci_hid.h"

#define GLYPH_W  8U
#define GLYPH_H  16U
#define CURSOR_W 12U
#define CURSOR_H 18U

/* Original Ceramic-Ice / Solar-Titanium / Deep-Indigo aerospace palette */
#define C_SPACE_TOP   0x000A101EU
#define C_SPACE_MID   0x00070B14U
#define C_SPACE_BOT   0x000E1526U

#define C_GLASS       0x00111828U
#define C_GLASS_ALT   0x000D1320U
#define C_GLASS_HDR   0x00172034U
#define C_WELL        0x00090E19U
#define C_SPECULAR    0x003D5275U
#define C_RIM         0x00243148U
#define C_RIM_SOFT    0x001B2638U
#define C_SHADOW      0x0004060CU

#define C_ICE         0x00EDF3FCU
#define C_SILVER      0x00BAC7DAU
#define C_SLATE       0x006A7E99U

#define C_SOLAR       0x00FF6B2BU  /* Signature accent: Solar Titanium Orange */
#define C_SOLAR_HI    0x00FF9C66U
#define C_SOLAR_DEEP  0x00522014U

#define C_SAPPHIRE    0x004DA3FFU  /* Secondary accent: Electric Sapphire */
#define C_SAPPHIRE_HI 0x0099C9FFU
#define C_SAPPHIRE_DP 0x00132C4FU

#define C_TEAL        0x0038BDF8U
#define C_MINT        0x005EEAD4U
#define C_ROSE        0x00FB7185U
#define C_WHITE       0x00FFFFFFU

typedef struct {
    uint32_t    x, y, w, h;
    const char *label;
    const char *cmd;
    uint32_t    accent;
} dock_btn_t;

#define DOCK_BTN_COUNT 8U

static bool     g_active = false;
static bool     g_hud_ready = false;
static uint64_t g_fb_addr = 0;
static uint32_t g_pitch = 0;
static uint32_t g_width = 0;
static uint32_t g_height = 0;
static bool     g_bgr_swap = false;

/* 3-tier horizontal deck geometry */
static uint32_t g_pad = 24U;
static uint32_t g_hero_y, g_hero_h;
static uint32_t g_left_card_x, g_left_card_w;
static uint32_t g_mid_card_x, g_mid_card_w;
static uint32_t g_right_card_x, g_right_card_w;

static uint32_t g_con_x, g_con_y, g_con_w, g_con_h;
static uint32_t g_tx0, g_ty0, g_tw, g_th;
static uint32_t g_cols = 80U, g_rows = 24U;
static uint32_t g_col = 0U, g_row = 0U;

static uint32_t g_dock_x, g_dock_y, g_dock_w, g_dock_h;
static dock_btn_t g_btns[DOCK_BTN_COUNT];
static int32_t    g_hover_btn = -1;

static uint32_t g_fg = C_SILVER;
static uint32_t g_bg = C_GLASS;

/* Software cursor overlay */
static bool     g_cursor_drawn = false;
static int32_t  g_cur_x = 0;
static int32_t  g_cur_y = 0;
static bool     g_cur_down = false;
static uint32_t g_cursor_bg[CURSOR_H][CURSOR_W];

/* Animation & live state */
static bool     g_caret_drawn = false;
static uint64_t g_last_hud_ms = 0;
static uint64_t g_last_blink_ms = 0;
static uint64_t g_boot_ms = 0;
static uint32_t g_anim_tick = 0;
static uint32_t g_bench_gflops_x100 = 0;
static uint32_t g_bench_q8_x100 = 0;

/* Quarter-wave sine LUT (0..90 deg in 64 steps, scaled by 1024 — zero libm!) */
static const int16_t k_sin64[65] = {
       0,   25,   50,   75,  100,  125,  150,  175,  200,  224,  248,  273,  297,  320,  344,  367,
     390,  413,  436,  458,  480,  502,  523,  544,  565,  585,  605,  624,  643,  662,  680,  697,
     714,  731,  747,  763,  778,  793,  807,  820,  833,  846,  858,  869,  880,  890,  900,  909,
     918,  926,  934,  941,  947,  953,  958,  963,  967,  971,  974,  976,  978,  980,  981,  981,
    1024
};

static int32_t isin_deg(int32_t deg) {
    while (deg < 0) deg += 360;
    deg %= 360;
    if (deg <= 90)  return  k_sin64[(deg * 64) / 90];
    if (deg <= 180) return  k_sin64[((180 - deg) * 64) / 90];
    if (deg <= 270) return -k_sin64[((deg - 180) * 64) / 90];
    return -k_sin64[((360 - deg) * 64) / 90];
}

static int32_t icos_deg(int32_t deg) {
    return isin_deg(deg + 90);
}

static uint32_t isqrt_u32(uint32_t n) {
    uint32_t r = 0U, bit = 1U << 30;
    while (bit > n) bit >>= 2;
    while (bit != 0U) {
        if (n >= r + bit) { n -= r + bit; r = (r >> 1) + bit; }
        else { r >>= 1; }
        bit >>= 2;
    }
    return r;
}

/* Integer atan2 returning 0..359 deg (sufficiently accurate for radial arcs!) */
static int32_t iatan2_deg(int32_t dy, int32_t dx) {
    if (dx == 0 && dy == 0) return 0;
    int32_t ax = (dx < 0) ? -dx : dx;
    int32_t ay = (dy < 0) ? -dy : dy;
    int32_t num = (ax < ay) ? ax : ay;
    int32_t den = (ax < ay) ? ay : ax;
    /* Polynomial approx of atan(t) in degrees: t * (45 + 15.67*(1-t)) */
    int32_t t = (num * 1024) / (den ? den : 1);
    int32_t a = (t * (45 * 1024 + ((1024 - t) * 16046) / 1024)) / (1024 * 1024);
    if (ax < ay) a = 90 - a;
    if (dx < 0 && dy >= 0) a = 180 - a;
    else if (dx < 0 && dy < 0) a = 180 + a;
    else if (dx >= 0 && dy < 0) a = 360 - a;
    return a % 360;
}

/* 0 = transparent, 1 = crisp dark border, 2 = ceramic white fill */
static const uint8_t k_cursor_mask[CURSOR_H][CURSOR_W] = {
    { 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 },
    { 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 },
    { 1, 2, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0 },
    { 1, 2, 2, 1, 0, 0, 0, 0, 0, 0, 0, 0 },
    { 1, 2, 2, 2, 1, 0, 0, 0, 0, 0, 0, 0 },
    { 1, 2, 2, 2, 2, 1, 0, 0, 0, 0, 0, 0 },
    { 1, 2, 2, 2, 2, 2, 1, 0, 0, 0, 0, 0 },
    { 1, 2, 2, 2, 2, 2, 2, 1, 0, 0, 0, 0 },
    { 1, 2, 2, 2, 2, 2, 2, 2, 1, 0, 0, 0 },
    { 1, 2, 2, 2, 2, 2, 2, 2, 2, 1, 0, 0 },
    { 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 0 },
    { 1, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1 },
    { 1, 2, 2, 2, 1, 2, 2, 1, 0, 0, 0, 0 },
    { 1, 2, 2, 1, 0, 1, 2, 2, 1, 0, 0, 0 },
    { 1, 2, 1, 0, 0, 1, 2, 2, 1, 0, 0, 0 },
    { 1, 1, 0, 0, 0, 0, 1, 2, 2, 1, 0, 0 },
    { 1, 0, 0, 0, 0, 0, 1, 2, 2, 1, 0, 0 },
    { 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0 },
};

/* Refined ceramic-ice / solar / sapphire console color mapping */
static const uint32_t k_vga_rgb[16] = {
    C_GLASS,       /* 0  Black -> frosted glass */
    0x003B82F6U,   /* 1  Blue */
    C_MINT,        /* 2  Green -> soft aerospace mint */
    C_SAPPHIRE,    /* 3  Cyan -> electric sapphire */
    C_ROSE,        /* 4  Red */
    0x00C4B5FDU,   /* 5  Magenta -> soft iris */
    C_SOLAR,       /* 6  Brown -> solar titanium */
    C_SILVER,      /* 7  Light Grey -> silver */
    C_SLATE,       /* 8  Dark Grey -> slate */
    C_SAPPHIRE_HI, /* 9  Light Blue */
    C_MINT,        /* 10 Light Green -> mint */
    C_SAPPHIRE_HI, /* 11 Light Cyan -> sapphire ice */
    C_ROSE,        /* 12 Light Red */
    0x00DDD6FEU,   /* 13 Light Magenta */
    C_SOLAR_HI,    /* 14 Yellow -> solar amber */
    C_ICE          /* 15 White -> ceramic ice */
};

static inline uint32_t enc(uint32_t rgb) {
    if (!g_bgr_swap) return rgb;
    return ((rgb & 0xFFU) << 16) | (rgb & 0xFF00U) | ((rgb >> 16) & 0xFFU);
}

static inline uint32_t dec(uint32_t px) {
    if (!g_bgr_swap) return px & 0x00FFFFFFU;
    return ((px & 0xFFU) << 16) | (px & 0xFF00U) | ((px >> 16) & 0xFFU);
}

static uint32_t lerp_rgb(uint32_t a, uint32_t b, uint32_t num, uint32_t den) {
    if (den == 0U) return a;
    if (num > den) num = den;
    uint32_t inv = den - num;
    uint32_t r  = (((a >> 16) & 0xFFU) * inv + ((b >> 16) & 0xFFU) * num) / den;
    uint32_t g  = (((a >>  8) & 0xFFU) * inv + ((b >>  8) & 0xFFU) * num) / den;
    uint32_t bl = ((a & 0xFFU)         * inv + (b & 0xFFU)         * num) / den;
    return (r << 16) | (g << 8) | bl;
}

static inline void put_px(uint32_t x, uint32_t y, uint32_t rgb) {
    if (x >= g_width || y >= g_height) return;
    volatile uint32_t *row = (volatile uint32_t *)(uintptr_t)(g_fb_addr + (uint64_t)y * g_pitch);
    row[x] = enc(rgb);
}

static inline void blend_px(uint32_t x, uint32_t y, uint32_t rgb, uint32_t alpha255) {
    if (x >= g_width || y >= g_height || alpha255 == 0U) return;
    volatile uint32_t *row = (volatile uint32_t *)(uintptr_t)(g_fb_addr + (uint64_t)y * g_pitch);
    if (alpha255 >= 255U) { row[x] = enc(rgb); return; }
    uint32_t bg = dec(row[x]);
    row[x] = enc(lerp_rgb(bg, rgb, alpha255, 255U));
}

static void fill_rect(uint32_t x, uint32_t y, uint32_t w, uint32_t h, uint32_t rgb) {
    uint32_t px = enc(rgb);
    for (uint32_t dy = 0; dy < h && (y + dy) < g_height; ++dy) {
        volatile uint32_t *row = (volatile uint32_t *)(uintptr_t)(g_fb_addr + (uint64_t)(y + dy) * g_pitch);
        for (uint32_t dx = 0; dx < w && (x + dx) < g_width; ++dx) {
            row[x + dx] = px;
        }
    }
}

static void fill_grad_h(uint32_t x, uint32_t y, uint32_t w, uint32_t h, uint32_t c0, uint32_t c1) {
    if (w == 0U || h == 0U) return;
    for (uint32_t dx = 0; dx < w && (x + dx) < g_width; ++dx) {
        uint32_t rgb = lerp_rgb(c0, c1, dx, (w > 1U) ? (w - 1U) : 1U);
        uint32_t px = enc(rgb);
        for (uint32_t dy = 0; dy < h && (y + dy) < g_height; ++dy) {
            volatile uint32_t *row = (volatile uint32_t *)(uintptr_t)(g_fb_addr + (uint64_t)(y + dy) * g_pitch);
            row[x + dx] = px;
        }
    }
}

static void fill_grad_v(uint32_t x, uint32_t y, uint32_t w, uint32_t h, uint32_t c0, uint32_t c1) {
    if (w == 0U || h == 0U) return;
    for (uint32_t dy = 0; dy < h && (y + dy) < g_height; ++dy) {
        uint32_t px = enc(lerp_rgb(c0, c1, dy, (h > 1U) ? (h - 1U) : 1U));
        volatile uint32_t *row = (volatile uint32_t *)(uintptr_t)(g_fb_addr + (uint64_t)(y + dy) * g_pitch);
        for (uint32_t dx = 0; dx < w && (x + dx) < g_width; ++dx) {
            row[x + dx] = px;
        }
    }
}

static void draw_line(int32_t x0, int32_t y0, int32_t x1, int32_t y1, uint32_t rgb) {
    int32_t dx = (x1 > x0) ? (x1 - x0) : (x0 - x1);
    int32_t dy = (y1 > y0) ? (y1 - y0) : (y0 - y1);
    int32_t sx = (x0 < x1) ? 1 : -1;
    int32_t sy = (y0 < y1) ? 1 : -1;
    int32_t err = dx - dy;
    for (;;) {
        if (x0 >= 0 && y0 >= 0) put_px((uint32_t)x0, (uint32_t)y0, rgb);
        if (x0 == x1 && y0 == y1) break;
        int32_t e2 = err * 2;
        if (e2 > -dy) { err -= dy; x0 += sx; }
        if (e2 <  dx) { err += dx; y0 += sy; }
    }
}

/* Rounded frosted-glass capsule with drop shadow + crisp specular top edge! */
static bool in_rounded(int32_t x, int32_t y, int32_t w, int32_t h, int32_t r) {
    int32_t cx = (x < r) ? r : ((x >= w - r) ? (w - r - 1) : x);
    int32_t cy = (y < r) ? r : ((y >= h - r) ? (h - r - 1) : y);
    int32_t dx = x - cx, dy = y - cy;
    return (dx * dx + dy * dy) <= (r * r);
}

static void draw_glass_panel(uint32_t x, uint32_t y, uint32_t w, uint32_t h, int32_t r,
                             uint32_t fill_top, uint32_t fill_bot, uint32_t rim_col,
                             uint32_t spec_col, bool shadow) {
    if (w < 8U || h < 8U) return;
    if (shadow) {
        for (uint32_t s = 0; s < 4U; ++s) {
            uint32_t sx = x + 1U, sy = y + h + s;
            if (sy < g_height && w > 12U) {
                for (uint32_t dx = 6U; dx + 6U < w; ++dx) {
                    blend_px(sx + dx, sy, C_SHADOW, (uint32_t)(110U - s * 25U));
                }
            }
        }
    }
    int32_t wi = (int32_t)w, hi = (int32_t)h;
    int32_t r2_in = (r > 1) ? ((r - 1) * (r - 1)) : 0;
    for (int32_t py = 0; py < hi; ++py) {
        uint32_t fill_rgb = lerp_rgb(fill_top, fill_bot, (uint32_t)py, (h > 1U) ? (h - 1U) : 1U);
        volatile uint32_t *row = (volatile uint32_t *)(uintptr_t)(g_fb_addr + (uint64_t)(y + (uint32_t)py) * g_pitch);
        for (int32_t px = 0; px < wi; ++px) {
            /* Fast interior path (skips corner distance check on 95% of pixels!) */
            bool is_corner = (px < r || px >= wi - r) && (py < r || py >= hi - r);
            if (!is_corner) {
                if (py == 0) {
                    row[x + (uint32_t)px] = enc(spec_col);
                } else if (py == hi - 1 || px == 0 || px == wi - 1) {
                    row[x + (uint32_t)px] = enc(rim_col);
                } else {
                    row[x + (uint32_t)px] = enc(fill_rgb);
                }
                continue;
            }
            int32_t cx = (px < r) ? r : (wi - r - 1);
            int32_t cy = (py < r) ? r : (hi - r - 1);
            int32_t dx = px - cx, dy = py - cy;
            int32_t d2 = dx * dx + dy * dy;
            if (d2 <= r * r) {
                uint32_t col = (d2 >= r2_in) ? ((py < r) ? spec_col : rim_col) : fill_rgb;
                row[x + (uint32_t)px] = enc(col);
            }
        }
    }
    (void)in_rounded;
}

static void draw_pill_r(uint32_t x, uint32_t y, uint32_t w, uint32_t h,
                        const char *label, uint32_t fg_rgb, uint32_t bg_rgb,
                        uint32_t rim_rgb, uint32_t spec_rgb);

static void draw_char_ui(uint32_t x, uint32_t y, char ch, uint32_t fg_rgb, uint32_t bg_rgb,
                         uint32_t scale, bool opaque_bg) {
    uint8_t idx = ((uint8_t)ch < 128U) ? (uint8_t)ch : (uint8_t)'?';
    const uint8_t *bits = kFont8x16[idx];
    uint32_t fg = enc(fg_rgb);
    uint32_t bg = enc(bg_rgb);
    for (uint32_t gy = 0; gy < GLYPH_H; ++gy) {
        uint8_t b = bits[gy];
        for (uint32_t sy = 0; sy < scale; ++sy) {
            uint32_t py = y + gy * scale + sy;
            if (py >= g_height) return;
            volatile uint32_t *row = (volatile uint32_t *)(uintptr_t)(g_fb_addr + (uint64_t)py * g_pitch);
            for (uint32_t gx = 0; gx < GLYPH_W; ++gx) {
                bool on = (b & (0x80U >> gx)) != 0U;
                if (!on && !opaque_bg) continue;
                uint32_t px = on ? fg : bg;
                for (uint32_t sx = 0; sx < scale; ++sx) {
                    uint32_t pxx = x + gx * scale + sx;
                    if (pxx < g_width) row[pxx] = px;
                }
            }
        }
    }
}

static void draw_str_ui(uint32_t x, uint32_t y, const char *s, uint32_t fg_rgb, uint32_t bg_rgb,
                        uint32_t scale, bool opaque_bg, uint32_t max_chars) {
    if (!s) return;
    uint32_t adv = GLYPH_W * scale;
    for (uint32_t i = 0; s[i] && (max_chars == 0U || i < max_chars); ++i) {
        draw_char_ui(x + i * adv, y, s[i], fg_rgb, bg_rgb, scale, opaque_bg);
    }
}

static size_t slen(const char *s) {
    size_t n = 0;
    if (s) while (s[n]) n++;
    return n;
}

static void draw_str_centered(uint32_t cx, uint32_t y, const char *s, uint32_t fg_rgb,
                              uint32_t bg_rgb, uint32_t scale, bool opaque_bg) {
    uint32_t tw = (uint32_t)slen(s) * GLYPH_W * scale;
    uint32_t sx = (cx > tw / 2U) ? (cx - tw / 2U) : 0U;
    draw_str_ui(sx, y, s, fg_rgb, bg_rgb, scale, opaque_bg, 0U);
}

static char *fmt_u64(char *p, char *end, uint64_t v) {
    char tmp[24];
    int n = 0;
    if (v == 0ULL) tmp[n++] = '0';
    else while (v > 0ULL && n < 24) { tmp[n++] = (char)('0' + (v % 10ULL)); v /= 10ULL; }
    while (n > 0 && p < end) *p++ = tmp[--n];
    *p = '\0';
    return p;
}

static char *fmt_str(char *p, char *end, const char *s) {
    if (!s) return p;
    while (*s && p < end) *p++ = *s++;
    *p = '\0';
    return p;
}

static char *fmt_2d(char *p, char *end, uint64_t v) {
    if (p + 2 <= end) {
        *p++ = (char)('0' + ((v / 10ULL) % 10ULL));
        *p++ = (char)('0' + (v % 10ULL));
        *p = '\0';
    }
    return p;
}

static void draw_pill_r(uint32_t x, uint32_t y, uint32_t w, uint32_t h,
                        const char *label, uint32_t fg_rgb, uint32_t bg_rgb,
                        uint32_t rim_rgb, uint32_t spec_rgb) {
    int32_t r = (int32_t)(h / 2U);
    if (r > 10) r = 10;
    draw_glass_panel(x, y, w, h, r, lerp_rgb(bg_rgb, C_WHITE, 1U, 16U), bg_rgb, rim_rgb, spec_rgb, false);
    size_t len = slen(label);
    uint32_t tw = (uint32_t)len * GLYPH_W;
    uint32_t lx = (w > tw) ? (x + (w - tw) / 2U) : (x + 3U);
    uint32_t ly = (h > GLYPH_H) ? (y + (h - GLYPH_H) / 2U) : y;
    draw_str_ui(lx, ly, label, fg_rgb, bg_rgb, 1U, false, w / GLYPH_W);
}

static void draw_dot(int32_t cx, int32_t cy, int32_t r, uint32_t core, uint32_t halo) {
    int32_t r2 = r * r;
    int32_t hr2 = (r + 3) * (r + 3);
    for (int32_t dy = -r - 3; dy <= r + 3; ++dy) {
        for (int32_t dx = -r - 3; dx <= r + 3; ++dx) {
            int32_t d2 = dx * dx + dy * dy;
            if (cx + dx < 0 || cy + dy < 0) continue;
            if (d2 <= r2) put_px((uint32_t)(cx + dx), (uint32_t)(cy + dy), core);
            else if (d2 <= hr2) {
                uint32_t a = (uint32_t)(160 - (d2 * 130) / hr2);
                blend_px((uint32_t)(cx + dx), (uint32_t)(cy + dy), halo, a);
            }
        }
    }
}

/* --- Sweeping 240-deg Aerospace Radial Arc Gauge (150 deg .. 390 deg clockwise) --- */
static void draw_arc_gauge(int32_t cx, int32_t cy, int32_t r_out, int32_t thick,
                           uint32_t pct, uint32_t col_lo, uint32_t col_hi, uint32_t track_col) {
    if (pct > 100U) pct = 100U;
    int32_t r_in = r_out - thick;
    uint32_t span = 240U;
    uint32_t lit_span = (span * pct) / 100U;

    for (int32_t dy = -r_out - 2; dy <= r_out + 2; ++dy) {
        int32_t py = cy + dy;
        if (py < 0 || (uint32_t)py >= g_height) continue;
        for (int32_t dx = -r_out - 2; dx <= r_out + 2; ++dx) {
            int32_t px = cx + dx;
            if (px < 0 || (uint32_t)px >= g_width) continue;
            int32_t d2 = dx * dx + dy * dy;
            if (d2 < (r_in - 1) * (r_in - 1) || d2 > (r_out + 1) * (r_out + 1)) continue;

            int32_t ang = iatan2_deg(dy, dx); /* 0 = +X, 90 = down (+Y), 180 = -X, 270 = up */
            /* Map clockwise sweep starting at 150 deg (bottom-left) over top (270) to 30 deg (bottom-right) */
            int32_t rel = ang - 150;
            if (rel < 0) rel += 360;
            if (rel > (int32_t)span) continue;

            uint32_t d = isqrt_u32((uint32_t)d2);
            if ((int32_t)d < r_in || (int32_t)d > r_out) continue;

            /* Subtle segmented cockpit tick marks every 20 degrees */
            bool gap = ((rel % 20) == 0 && rel > 0 && rel < (int32_t)span);
            if (gap) { put_px((uint32_t)px, (uint32_t)py, C_GLASS); continue; }

            if ((uint32_t)rel <= lit_span && pct > 0U) {
                uint32_t c = lerp_rgb(col_lo, col_hi, (uint32_t)rel, span);
                if ((int32_t)d == r_out) c = lerp_rgb(c, C_WHITE, 1U, 3U);
                put_px((uint32_t)px, (uint32_t)py, c);
            } else {
                put_px((uint32_t)px, (uint32_t)py, track_col);
            }
        }
    }

    /* Crisp glowing indicator bead at active tip when pct > 0 */
    if (pct > 0U) {
        int32_t tip_deg = (150 + (int32_t)lit_span) % 360;
        int32_t r_mid = r_in + thick / 2;
        int32_t tx = cx + (icos_deg(tip_deg) * r_mid) / 1024;
        int32_t ty = cy + (isin_deg(tip_deg) * r_mid) / 1024;
        draw_dot(tx, ty, 3, C_WHITE, col_hi);
    }
}

/* --- Central Geometric Turing Hexagon Die-Core Hologram --- */
static void draw_hex_core(int32_t cx, int32_t cy, int32_t r, bool gpu_live, bool gpu_ok) {
    uint32_t primary = gpu_live ? C_SOLAR : (gpu_ok ? C_SAPPHIRE : C_SAPPHIRE_HI);
    uint32_t secondary = gpu_live ? C_SOLAR_HI : C_TEAL;

    /* Clear interior softly */
    for (int32_t dy = -r - 8; dy <= r + 8; ++dy) {
        int32_t py = cy + dy;
        if (py < 0 || (uint32_t)py >= g_height) continue;
        for (int32_t dx = -r - 8; dx <= r + 8; ++dx) {
            int32_t px = cx + dx;
            if (px < 0 || (uint32_t)px >= g_width) continue;
            uint32_t d2 = (uint32_t)(dx * dx + dy * dy);
            uint32_t max2 = (uint32_t)((r + 8) * (r + 8));
            if (d2 <= max2) {
                uint32_t bg = lerp_rgb(C_GLASS_HDR, C_GLASS, (uint32_t)(dy + r + 8), (uint32_t)((r + 8) * 2));
                uint32_t glow = (max2 > 0U) ? (42U * (max2 - d2)) / max2 : 0U;
                put_px((uint32_t)px, (uint32_t)py, lerp_rgb(bg, primary, glow, 255U));
            }
        }
    }

    /* Outer rotating orbital ring ticks */
    int32_t rot = (int32_t)((g_anim_tick * 6U) % 360U);
    for (int32_t k = 0; k < 24; ++k) {
        int32_t deg = (k * 15 + rot) % 360;
        int32_t r0 = r + 2;
        int32_t r1 = (k % 3 == 0) ? (r + 7) : (r + 4);
        int32_t x0 = cx + (icos_deg(deg) * r0) / 1024;
        int32_t y0 = cy + (isin_deg(deg) * r0) / 1024;
        int32_t x1 = cx + (icos_deg(deg) * r1) / 1024;
        int32_t y1 = cy + (isin_deg(deg) * r1) / 1024;
        draw_line(x0, y0, x1, y1, (k % 6 == 0) ? secondary : C_RIM);
    }

    /* Double crisp hexagonal silicon package outline */
    for (int pass = 0; pass < 2; ++pass) {
        int32_t hr = (pass == 0) ? (r - 2) : (r - 10);
        uint32_t col = (pass == 0) ? primary : lerp_rgb(C_RIM, secondary, 1U, 2U);
        for (int i = 0; i < 6; ++i) {
            int32_t a0 = i * 60 + 30;
            int32_t a1 = (i + 1) * 60 + 30;
            int32_t x0 = cx + (icos_deg(a0) * hr) / 1024;
            int32_t y0 = cy + (isin_deg(a0) * hr) / 1024;
            int32_t x1 = cx + (icos_deg(a1) * hr) / 1024;
            int32_t y1 = cy + (isin_deg(a1) * hr) / 1024;
            draw_line(x0, y0, x1, y1, col);
        }
    }

    /* 4x4 SM75 micro-die tensor array inside the hexagon */
    int32_t cell = (r >= 48) ? 7 : 5;
    int32_t gap  = 3;
    int32_t grid_w = 4 * cell + 3 * gap;
    int32_t gx0 = cx - grid_w / 2;
    int32_t gy0 = cy - grid_w / 2;
    for (int ry = 0; ry < 4; ++ry) {
        for (int rx = 0; rx < 4; ++rx) {
            uint32_t idx = (uint32_t)(ry * 4 + rx);
            bool hot = ((idx + g_anim_tick) % 5U == 0U) || ((idx == 5U || idx == 6U || idx == 9U || idx == 10U));
            uint32_t dc = hot ? primary : lerp_rgb(C_WELL, secondary, 1U, 3U);
            if ((idx == 5U || idx == 6U || idx == 9U || idx == 10U) && (g_anim_tick & 1U) == 0U) {
                dc = secondary;
            }
            fill_rect((uint32_t)(gx0 + rx * (cell + gap)),
                      (uint32_t)(gy0 + ry * (cell + gap)),
                      (uint32_t)cell, (uint32_t)cell, dc);
        }
    }
}

/* --- Compact Inline Sparkline Ribbon (in Dialogue Deck header) --- */
static void draw_ribbon_spark(uint32_t x, uint32_t y, uint32_t w, uint32_t h,
                              const uint16_t *hist, uint32_t count, uint32_t peak_x10) {
    fill_rect(x, y, w, h, C_WELL);
    fill_rect(x, y + h / 2U, w, 1U, C_RIM_SOFT);
    if (count == 0U || peak_x10 == 0U) {
        /* Subtle idle flat baseline wave */
        for (uint32_t i = 0; i < 24U; ++i) {
            uint32_t bx = x + 4U + (i * (w - 8U)) / 24U;
            uint32_t amp = (uint32_t)(2 + ((i + g_anim_tick) % 3U));
            fill_rect(bx, y + h - 3U - amp, 3U, amp, C_RIM);
        }
        return;
    }
    uint32_t slots = TENSOR_HUD_HIST_LEN;
    uint32_t step = (w - 6U) / slots;
    if (step < 3U) step = 3U;
    uint32_t bw = (step > 1U) ? (step - 1U) : 1U;
    uint32_t start = (count < slots) ? (slots - count) : 0U;
    for (uint32_t i = 0; i < count && i < slots; ++i) {
        uint32_t bh = (uint32_t)(((uint64_t)hist[i] * (uint64_t)(h - 4U)) / (uint64_t)peak_x10);
        if (hist[i] > 0U && bh < 2U) bh = 2U;
        if (bh > h - 3U) bh = h - 3U;
        uint32_t bx = x + 3U + (start + i) * step;
        if (bx + bw >= x + w) break;
        fill_grad_v(bx, y + h - 2U - bh, bw, bh, C_SOLAR_HI, C_SAPPHIRE_DP);
        fill_rect(bx, y + h - 2U - bh, bw, 1U, C_ICE);
    }
}

/* --- Software Cursor Overlay --- */
static inline void cursor_hide(void) {
    if (!g_active || !g_cursor_drawn) return;
    for (uint32_t dy = 0; dy < CURSOR_H; ++dy) {
        int32_t py = g_cur_y + (int32_t)dy;
        if (py < 0 || (uint32_t)py >= g_height) continue;
        volatile uint32_t *row = (volatile uint32_t *)(uintptr_t)(g_fb_addr + (uint64_t)(uint32_t)py * g_pitch);
        for (uint32_t dx = 0; dx < CURSOR_W; ++dx) {
            if (k_cursor_mask[dy][dx] == 0U) continue;
            int32_t px = g_cur_x + (int32_t)dx;
            if (px < 0 || (uint32_t)px >= g_width) continue;
            row[(uint32_t)px] = g_cursor_bg[dy][dx];
        }
    }
    g_cursor_drawn = false;
}

static inline void cursor_show(int32_t x, int32_t y, bool pressed) {
    if (!g_active) return;
    if (x < 0) x = 0;
    if (y < 0) y = 0;
    if ((uint32_t)x >= g_width) x = (int32_t)(g_width - 1U);
    if ((uint32_t)y >= g_height) y = (int32_t)(g_height - 1U);

    uint32_t outline = enc(pressed ? C_SOLAR : 0x0003050AU);
    uint32_t fill    = enc(pressed ? C_SOLAR_HI : C_ICE);
    for (uint32_t dy = 0; dy < CURSOR_H; ++dy) {
        int32_t py = y + (int32_t)dy;
        if (py < 0 || (uint32_t)py >= g_height) continue;
        volatile uint32_t *row = (volatile uint32_t *)(uintptr_t)(g_fb_addr + (uint64_t)(uint32_t)py * g_pitch);
        for (uint32_t dx = 0; dx < CURSOR_W; ++dx) {
            uint8_t m = k_cursor_mask[dy][dx];
            if (m == 0U) continue;
            int32_t px = x + (int32_t)dx;
            if (px < 0 || (uint32_t)px >= g_width) continue;
            g_cursor_bg[dy][dx] = row[(uint32_t)px];
            row[(uint32_t)px] = (m == 1U) ? outline : fill;
        }
    }
    g_cur_x = x;
    g_cur_y = y;
    g_cur_down = pressed;
    g_cursor_drawn = true;
}

/* --- Terminal Text & Blinking Solar Caret --- */
static void caret_draw(bool on) {
    if (!g_active || g_col >= g_cols || g_row >= g_rows) return;
    uint32_t cx = g_tx0 + g_col * GLYPH_W;
    uint32_t cy = g_ty0 + g_row * GLYPH_H;
    fill_rect(cx, cy + 2U, 3U, GLYPH_H - 4U, on ? C_SOLAR : g_bg);
    g_caret_drawn = on;
}

static void draw_glyph_term(uint32_t col, uint32_t row, char ch) {
    uint8_t idx = ((uint8_t)ch < 128U) ? (uint8_t)ch : (uint8_t)'?';
    const uint8_t *bits = kFont8x16[idx];
    uint32_t x0 = g_tx0 + col * GLYPH_W;
    uint32_t y0 = g_ty0 + row * GLYPH_H;
    uint32_t fg = enc(g_fg);
    uint32_t bg = enc(g_bg);
    for (uint32_t gy = 0; gy < GLYPH_H; ++gy) {
        volatile uint32_t *dst = (volatile uint32_t *)(uintptr_t)(g_fb_addr + (uint64_t)(y0 + gy) * g_pitch);
        uint8_t b = bits[gy];
        for (uint32_t gx = 0; gx < GLYPH_W; ++gx) {
            dst[x0 + gx] = (b & (0x80U >> gx)) ? fg : bg;
        }
    }
}

static void scroll_term_one_row(void) {
    uint32_t copy_rows = (g_rows - 1U) * GLYPH_H;
    uint32_t row_bytes = g_tw * 4U;
    for (uint32_t y = 0; y < copy_rows; ++y) {
        uint8_t *dst = (uint8_t *)(uintptr_t)(g_fb_addr + (uint64_t)(g_ty0 + y) * g_pitch + (uint64_t)g_tx0 * 4ULL);
        const uint8_t *src = (const uint8_t *)(uintptr_t)(g_fb_addr + (uint64_t)(g_ty0 + y + GLYPH_H) * g_pitch + (uint64_t)g_tx0 * 4ULL);
        kmemcpy(dst, src, row_bytes);
    }
    fill_rect(g_tx0, g_ty0 + copy_rows, g_tw, g_th - copy_rows, C_GLASS);
    g_row = g_rows - 1U;
}

static void putc_raw(char c) {
    if (c == '\n') {
        g_col = 0;
        g_row++;
        if (g_row >= g_rows) scroll_term_one_row();
    } else if (c == '\r') {
        g_col = 0;
    } else if (c == '\b') {
        if (g_col > 0) g_col--;
        else if (g_row > 0) { g_row--; g_col = g_cols - 1U; }
        draw_glyph_term(g_col, g_row, ' ');
    } else if (c == '\t') {
        g_col = (g_col + 4U) & ~3U;
        if (g_col >= g_cols) {
            g_col = 0;
            g_row++;
            if (g_row >= g_rows) scroll_term_one_row();
        }
    } else {
        draw_glyph_term(g_col, g_row, c);
        g_col++;
        if (g_col >= g_cols) {
            g_col = 0;
            g_row++;
            if (g_row >= g_rows) scroll_term_one_row();
        }
    }
}

/* --- Responsive 3-Tier Layout --- */
static void compute_layout(void) {
    g_pad = (g_width >= 1400U) ? 28U : 14U;
    uint32_t gap = (g_width >= 1400U) ? 18U : 12U;
    uint32_t usable_w = g_width - 2U * g_pad;

    g_hero_y = (g_height >= 900U) ? 20U : 12U;
    g_hero_h = (g_height >= 900U) ? 248U : 196U;

    uint32_t lw = (usable_w * 29U) / 100U;
    uint32_t rw = lw;
    uint32_t mw = usable_w - lw - rw - 2U * gap;
    g_left_card_x  = g_pad;               g_left_card_w  = lw;
    g_mid_card_x   = g_pad + lw + gap;    g_mid_card_w   = mw;
    g_right_card_x = g_mid_card_x + mw + gap; g_right_card_w = rw;

    g_dock_h = (g_height >= 900U) ? 42U : 36U;
    uint32_t dock_bot = (g_height >= 900U) ? 18U : 12U;
    g_dock_y = g_height - dock_bot - g_dock_h;

    g_con_x = g_pad;
    g_con_y = g_hero_y + g_hero_h + gap;
    g_con_w = usable_w;
    g_con_h = (g_dock_y > g_con_y + gap) ? (g_dock_y - g_con_y - gap) : 200U;

    g_tx0  = g_con_x + 20U;
    g_ty0  = g_con_y + 44U;
    g_tw   = (g_con_w > 40U) ? (g_con_w - 40U) : 80U;
    g_th   = (g_con_h > 56U) ? (g_con_h - 56U) : 80U;
    g_cols = g_tw / GLYPH_W;
    g_rows = g_th / GLYPH_H;
    g_tw   = g_cols * GLYPH_W;
    g_th   = g_rows * GLYPH_H;

    /* Centered hovering VisionOS-style action pill dock */
    static const struct { const char *label; const char *cmd; uint32_t accent; } k_spec[DOCK_BTN_COUNT] = {
        { "STATUS",     "nvgpu",      C_SAPPHIRE_HI },
        { "IGNITE GPU", "nvgpu boot", C_SOLAR       },
        { "GMMU",       "nvgpu gmmu", C_SAPPHIRE    },
        { "SASS",       "nvgpu sass", C_TEAL        },
        { "BENCH",      "bench",      C_MINT        },
        { "RESET",      "reset",      C_SOLAR_HI    },
        { "CLEAR",      "clear",      C_SILVER      },
        { "HELP",       "help",       C_SAPPHIRE_HI },
    };
    uint32_t total_bw = 16U;
    for (uint32_t i = 0; i < DOCK_BTN_COUNT; ++i) {
        g_btns[i].w = (uint32_t)slen(k_spec[i].label) * GLYPH_W + 22U;
        total_bw += g_btns[i].w + ((i + 1U < DOCK_BTN_COUNT) ? 8U : 0U);
    }
    g_dock_w = total_bw;
    g_dock_x = (g_width > g_dock_w) ? ((g_width - g_dock_w) / 2U) : 0U;
    uint32_t bx = g_dock_x + 8U;
    uint32_t by = g_dock_y + (g_dock_h - 26U) / 2U;
    for (uint32_t i = 0; i < DOCK_BTN_COUNT; ++i) {
        g_btns[i].x = bx;
        g_btns[i].y = by;
        g_btns[i].h = 26U;
        g_btns[i].label = k_spec[i].label;
        g_btns[i].cmd = k_spec[i].cmd;
        g_btns[i].accent = k_spec[i].accent;
        bx += g_btns[i].w + 8U;
    }
}

/* --- Deep Cosmic Indigo Horizon Backdrop with Soft Radial Aurora --- */
static void draw_backdrop(void) {
    /* Smooth 3-stop indigo sky gradient */
    uint32_t mid = g_height / 2U;
    fill_grad_v(0, 0, g_width, mid, C_SPACE_TOP, C_SPACE_MID);
    fill_grad_v(0, mid, g_width, g_height - mid, C_SPACE_MID, C_SPACE_BOT);

    /* Smooth continuous solar -> sapphire radial aurora glow behind hero cluster (zero seam!) */
    int32_t ax = (int32_t)(g_width / 2U);
    int32_t ay = (int32_t)(g_hero_y + g_hero_h / 2U);
    int32_t ar = (int32_t)(g_width / 2U);
    int32_t limit_y = (int32_t)(g_hero_y + g_hero_h + 60U);
    if (limit_y > (int32_t)g_height) limit_y = (int32_t)g_height;
    for (int32_t y = 0; y < limit_y; y += 2) {
        int32_t dy = y - ay;
        for (int32_t x = ax - ar; x < ax + ar; x += 2) {
            if (x < 0 || (uint32_t)x >= g_width) continue;
            int32_t dx = x - ax;
            int32_t d2 = (dx * dx) / 6 + dy * dy;
            int32_t r2 = (ar * ar) / 6;
            if (d2 >= r2) continue;
            uint32_t a = (uint32_t)((26 * (r2 - d2)) / r2);
            uint32_t col = lerp_rgb(C_SOLAR, C_SAPPHIRE, (uint32_t)(dx + ar), (uint32_t)(2 * ar));
            blend_px((uint32_t)x, (uint32_t)y, col, a);
            blend_px((uint32_t)(x + 1), (uint32_t)y, col, a);
            blend_px((uint32_t)x, (uint32_t)(y + 1), col, a);
            blend_px((uint32_t)(x + 1), (uint32_t)(y + 1), col, a);
        }
    }

    /* Ultra-subtle aerospace horizon hairline rules */
    fill_grad_h(0, 0, g_width, 2U, C_SAPPHIRE, C_SOLAR);
}

static void draw_static_chrome(void) {
    draw_backdrop();

    /* Floating frosted-glass shells for the 3 top instrument modules */
    draw_glass_panel(g_left_card_x,  g_hero_y, g_left_card_w,  g_hero_h, 14,
                     C_GLASS_HDR, C_GLASS_ALT, C_RIM, C_SPECULAR, true);
    draw_glass_panel(g_mid_card_x,   g_hero_y, g_mid_card_w,   g_hero_h, 14,
                     C_GLASS_HDR, C_GLASS_ALT, C_RIM, C_SPECULAR, true);
    draw_glass_panel(g_right_card_x, g_hero_y, g_right_card_w, g_hero_h, 14,
                     C_GLASS_HDR, C_GLASS_ALT, C_RIM, C_SPECULAR, true);

    /* Main wide floating Dialogue & Command Deck */
    draw_glass_panel(g_con_x, g_con_y, g_con_w, g_con_h, 14,
                     C_GLASS, C_GLASS_ALT, C_RIM, C_SPECULAR, true);
    fill_grad_v(g_con_x + 1U, g_con_y + 1U, g_con_w - 2U, 34U, C_GLASS_HDR, C_GLASS);
    fill_rect(g_con_x + 16U, g_con_y + 35U, g_con_w - 32U, 1U, C_RIM);
    draw_dot((int32_t)(g_con_x + 22U), (int32_t)(g_con_y + 18U), 3, C_SOLAR, C_SOLAR_HI);
    draw_str_ui(g_con_x + 34U, g_con_y + 10U, "DIALOGUE & COMMAND DECK", C_ICE, C_GLASS_HDR, 1U, false, 28U);
}

static void draw_dock_area(const mouse_state_t *ms) {
    /* Centered detached hovering pill dock */
    draw_glass_panel(g_dock_x, g_dock_y, g_dock_w, g_dock_h, (int32_t)(g_dock_h / 2U),
                     C_GLASS_HDR, C_GLASS_ALT, C_RIM, C_SPECULAR, true);

    for (uint32_t i = 0; i < DOCK_BTN_COUNT; ++i) {
        const dock_btn_t *b = &g_btns[i];
        bool hov = ((int32_t)i == g_hover_btn);
        uint32_t bg = hov ? lerp_rgb(C_GLASS_HDR, b->accent, 1U, 3U) : C_WELL;
        uint32_t rim = hov ? b->accent : C_RIM_SOFT;
        uint32_t spec = hov ? C_WHITE : lerp_rgb(C_RIM, b->accent, 1U, 3U);
        uint32_t fg = hov ? C_WHITE : b->accent;
        draw_pill_r(b->x, b->y, b->w, b->h, b->label, fg, bg, rim, spec);
        if (hov) {
            fill_rect(b->x + 10U, b->y + b->h - 2U, b->w - 20U, 2U, b->accent);
        }
    }

    /* Left & right detached floating micro-capsules (mouse telemetry + spec) */
    if (g_width >= 1150U) {
        char mbuf[36];
        char *p = mbuf, *end = mbuf + sizeof(mbuf) - 1;
        p = fmt_str(p, end, "X:");
        p = fmt_u64(p, end, ms ? (uint64_t)ms->x : (uint64_t)g_cur_x);
        p = fmt_str(p, end, "  Y:");
        fmt_u64(p, end, ms ? (uint64_t)ms->y : (uint64_t)g_cur_y);
        bool lmb = ms ? ms->left_down : g_cur_down;
        uint32_t lw = 148U;
        draw_glass_panel(g_pad, g_dock_y + 5U, lw, 30U, 15,
                         C_GLASS, C_GLASS_ALT, lmb ? C_SOLAR : C_RIM, lmb ? C_SOLAR_HI : C_SPECULAR, false);
        draw_dot((int32_t)(g_pad + 14U), (int32_t)(g_dock_y + 20U), 3,
                 lmb ? C_SOLAR : C_SAPPHIRE, lmb ? C_SOLAR_HI : C_SAPPHIRE_HI);
        draw_str_ui(g_pad + 26U, g_dock_y + 12U, mbuf, C_SILVER, C_GLASS, 1U, false, 15U);

        char rbuf[36];
        p = rbuf; end = rbuf + sizeof(rbuf) - 1;
        p = fmt_u64(p, end, g_width); p = fmt_str(p, end, "x");
        p = fmt_u64(p, end, g_height); p = fmt_str(p, end, "  ESC");
        uint32_t rw = 148U;
        draw_glass_panel(g_width - g_pad - rw, g_dock_y + 5U, rw, 30U, 15,
                         C_GLASS, C_GLASS_ALT, C_RIM, C_SPECULAR, false);
        draw_str_centered(g_width - g_pad - rw / 2U, g_dock_y + 12U, rbuf, C_SLATE, C_GLASS, 1U, false);
    }
}

static void draw_ignition_nodes(uint32_t x, uint32_t y, uint32_t w,
                                bool s0, bool s1, bool s2, bool s3) {
    const char *names[4] = { "NVFW", "GSP", "GMMU", "CE" };
    bool states[4] = { s0, s1, s2, s3 };
    uint32_t cols[4] = { C_MINT, C_SOLAR, C_SAPPHIRE_HI, C_SOLAR_HI };
    uint32_t step = w / 4U;
    uint32_t cy = y + 9U;
    for (uint32_t i = 0; i < 4U; ++i) {
        uint32_t nx = x + step / 2U + i * step;
        if (i < 3U) {
            uint32_t nx2 = nx + step;
            fill_rect(nx + 7U, cy - 1U, nx2 - nx - 14U, 2U,
                      (states[i] && states[i + 1U]) ? cols[i] : C_RIM);
        }
        if (states[i]) {
            draw_dot((int32_t)nx, (int32_t)cy, 5, cols[i], cols[i]);
            draw_dot((int32_t)nx, (int32_t)cy, 2, C_WHITE, cols[i]);
        } else {
            draw_dot((int32_t)nx, (int32_t)cy, 4, C_WELL, C_RIM);
        }
        draw_str_centered(nx, y + 20U, names[i], states[i] ? C_ICE : C_SLATE, C_GLASS_ALT, 1U, false);
    }
}

static void draw_hud_all(bool redraw_static) {
    if (!g_active) return;

    const nv_direct_info_t *nvd = g_hud_ready ? nv_direct_get_info() : NULL;
    tensor_hud_metrics_t hm;
    kmemset(&hm, 0, sizeof(hm));
    if (g_hud_ready) gguf_engine_get_hud_metrics(&hm);

    mem_stats_t mem;
    kmemset(&mem, 0, sizeof(mem));
    memory_get_stats(&mem);
    const xhci_hid_info_t *usb = xhci_hid_get_info();
    const cpu_features_t *cpu = cpu_get_features();

    uint64_t now_ms = timer_get_ticks_ms();
    uint64_t up_s = (now_ms >= g_boot_ms) ? ((now_ms - g_boot_ms) / 1000ULL) : 0ULL;
    bool gpu_live = (nvd && nvd->present && nvd->rm_compute_ready);
    bool gpu_ok   = (nvd && nvd->present && nvd->mmio_ready);
    g_anim_tick++;

    if (redraw_static) {
        draw_static_chrome();
    }

    int32_t r_arc = (g_hero_h >= 230U) ? 70 : 54;
    int32_t t_arc = (g_hero_h >= 230U) ? 10 : 8;

    /* ========== LEFT INSTRUMENT: GPU SILICON RADIAL GAUGE ========== */
    {
        uint32_t x = g_left_card_x, w = g_left_card_w, y = g_hero_y, h = g_hero_h;
        draw_glass_panel(x, y, w, h, 14, C_GLASS_HDR, C_GLASS_ALT, C_RIM, C_SPECULAR, false);
        draw_str_ui(x + 18U, y + 12U, "SILICON", C_ICE, C_GLASS_HDR, 1U, false, 10U);
        draw_pill_r(x + w - 74U, y + 10U, 58U, 20U, gpu_ok ? "SM75" : "HOST",
                    gpu_live ? C_SOLAR_HI : C_SAPPHIRE_HI,
                    gpu_live ? C_SOLAR_DEEP : C_SAPPHIRE_DP,
                    gpu_live ? C_SOLAR : C_SAPPHIRE, C_SPECULAR);

        int32_t gx = (int32_t)(x + w / 2U);
        int32_t gy = (int32_t)(y + h / 2U + 6U);

        uint32_t vtot = gpu_ok ? nvd->vram_total_mib : 0U;
        uint32_t vused = gpu_ok ? nvd->vram_staged_mib : 0U;
        uint32_t vpct = (vtot > 0U) ? ((vused * 100U) / vtot) : 0U;
        uint32_t temp = gpu_ok ? nvd->die_temp_c : 0U;
        uint32_t tpct = (temp > 95U) ? 100U : ((temp * 100U) / 95U);

        draw_arc_gauge(gx, gy, r_arc, t_arc, vpct, C_SAPPHIRE, C_MINT, C_RIM_SOFT);
        draw_arc_gauge(gx, gy, r_arc - t_arc - 5, (t_arc > 6) ? (t_arc - 3) : 5,
                       tpct, C_SOLAR, (temp >= 78U) ? C_ROSE : C_SOLAR_HI, C_WELL);

        /* Center hero metric inside dial */
        char tv[16]; char *p = tv, *end = tv + sizeof(tv) - 1;
        if (gpu_ok && temp > 0U) { p = fmt_u64(p, end, temp); fmt_str(p, end, "C"); }
        else { fmt_str(p, end, "--C"); }
        draw_str_centered((uint32_t)gx, (uint32_t)(gy - 16), tv,
                          gpu_ok ? C_ICE : C_SLATE, C_GLASS, 2U, false);
        draw_str_centered((uint32_t)gx, (uint32_t)(gy + 20), gpu_ok ? "DIE TEMP" : "NO GPU",
                          C_SLATE, C_GLASS, 1U, false);

        /* Bottom metric strip */
        char bl[44]; p = bl; end = bl + sizeof(bl) - 1;
        if (gpu_ok) {
            p = fmt_str(p, end, "VRAM "); p = fmt_u64(p, end, vused); p = fmt_str(p, end, "/");
            p = fmt_u64(p, end, vtot); p = fmt_str(p, end, "M  G");
            p = fmt_u64(p, end, nvd->pcie_gen); p = fmt_str(p, end, "x");
            fmt_u64(p, end, nvd->pcie_width);
        } else {
            fmt_str(p, end, "VRAM --   |   CPU AVX2 FALLBACK");
        }
        draw_str_centered(x + w / 2U, y + h - 26U, bl, C_SILVER, C_GLASS_ALT, 1U, false);
    }

    /* ========== CENTER INSTRUMENT: HEX CORE + HERO KPI + IGNITION CHAIN ========== */
    {
        uint32_t x = g_mid_card_x, w = g_mid_card_w, y = g_hero_y, h = g_hero_h;
        draw_glass_panel(x, y, w, h, 14, C_GLASS_HDR, C_GLASS_ALT,
                         gpu_live ? C_SOLAR : C_RIM,
                         gpu_live ? C_SOLAR_HI : C_SPECULAR, false);

        /* Centered brand header (strictly 7-bit ASCII for kFont8x16!) */
        draw_str_ui(x + 20U, y + 12U, "LLM.EFI", C_ICE, C_GLASS_HDR, 1U, false, 10U);
        draw_str_ui(x + 84U, y + 12U, "|", C_SOLAR, C_GLASS_HDR, 1U, false, 2U);
        draw_str_ui(x + 100U, y + 12U, "BARE-METAL", C_SILVER, C_GLASS_HDR, 1U, false, 12U);

        char up[20]; char *p = up, *end = up + sizeof(up) - 1;
        p = fmt_2d(p, end, (up_s / 3600ULL) % 100ULL); p = fmt_str(p, end, ":");
        p = fmt_2d(p, end, (up_s / 60ULL) % 60ULL);    p = fmt_str(p, end, ":");
        fmt_2d(p, end, up_s % 60ULL);
        draw_str_ui(x + w - 84U, y + 12U, up, C_SLATE, C_GLASS_HDR, 1U, false, 10U);

        /* Left inside center card: animated Hexagon Silicon Die Hologram */
        int32_t hr = (h >= 230U) ? 54 : 40;
        int32_t hx = (int32_t)(x + (w >= 540U ? (w * 30U) / 100U : 84U));
        int32_t hy = (int32_t)(y + h / 2U - 8U);
        draw_hex_core(hx, hy, hr, gpu_live, gpu_ok);

        /* Right inside center card: Hero tok/s KPI + state pill + 4-node ignition sequence */
        uint32_t rx = (uint32_t)(hx + hr + 44);
        uint32_t rw = (x + w > rx + 20U) ? (x + w - rx - 20U) : 140U;
        const char *st = gpu_live ? "GPU LIVE | SM75" : (gpu_ok ? "GPU STANDBY" : "HOST ENGINE | AVX2");
        uint32_t sc = gpu_live ? C_SOLAR_HI : (gpu_ok ? C_SAPPHIRE_HI : C_SOLAR_HI);
        draw_pill_r(rx, y + 50U, (rw > 184U) ? 178U : rw, 22U, st,
                    sc, gpu_live ? C_SOLAR_DEEP : C_SAPPHIRE_DP,
                    gpu_live ? C_SOLAR : C_SAPPHIRE, C_SPECULAR);

        char kpi[16]; p = kpi; end = kpi + sizeof(kpi) - 1;
        if (hm.cur_tps_x10 > 0U) {
            p = fmt_u64(p, end, hm.cur_tps_x10 / 10U); p = fmt_str(p, end, ".");
            fmt_u64(p, end, hm.cur_tps_x10 % 10U);
        } else {
            fmt_str(p, end, "--.-");
        }
        draw_str_ui(rx, y + 88U, kpi, C_ICE, C_GLASS, 2U, false, 6U);
        draw_str_ui(rx + (uint32_t)slen(kpi) * 16U + 10U, y + 102U, "tok/s", C_SLATE, C_GLASS, 1U, false, 6U);

        char meta[48]; p = meta; end = meta + sizeof(meta) - 1;
        p = fmt_str(p, end, "PEAK ");
        if (hm.peak_tps_x10 > 0U) {
            p = fmt_u64(p, end, hm.peak_tps_x10 / 10U); p = fmt_str(p, end, ".");
            p = fmt_u64(p, end, hm.peak_tps_x10 % 10U);
        } else {
            p = fmt_str(p, end, "--.-");
        }
        p = fmt_str(p, end, "  |  SP+"); fmt_u64(p, end, hm.spec_accepted_total);
        draw_str_ui(rx, y + 130U, meta, C_SILVER, C_GLASS, 1U, false, rw / GLYPH_W);

        /* Compact 4-stage firmware ignition chain across bottom of center card */
        draw_ignition_nodes(x + 20U, y + h - 46U, w - 40U,
                            (nvd && nvd->fw_bundle_present),
                            (nvd && nvd->gsp_init_done),
                            (nvd && nvd->gmmu_v2_ready),
                            (nvd && nvd->rm_compute_ready));
    }

    /* ========== RIGHT INSTRUMENT: HOST ARENA / KV / GFLOPS RADIAL GAUGE ========== */
    {
        uint32_t x = g_right_card_x, w = g_right_card_w, y = g_hero_y, h = g_hero_h;
        draw_glass_panel(x, y, w, h, 14, C_GLASS_HDR, C_GLASS_ALT, C_RIM, C_SPECULAR, false);
        draw_str_ui(x + 18U, y + 12U, "SYSTEM", C_ICE, C_GLASS_HDR, 1U, false, 10U);
        char sb[16]; char *p = sb, *end = sb + sizeof(sb) - 1;
        p = fmt_u64(p, end, smp_get_online_cpus()); p = fmt_str(p, end, "/");
        fmt_u64(p, end, smp_get_discovered_cpus());
        draw_pill_r(x + w - 66U, y + 10U, 50U, 20U, sb, C_SAPPHIRE_HI, C_SAPPHIRE_DP, C_SAPPHIRE, C_SPECULAR);

        int32_t gx = (int32_t)(x + w / 2U);
        int32_t gy = (int32_t)(y + h / 2U + 6U);

        uint64_t ar_u = mem.tensor_arena_used / (1024ULL * 1024ULL);
        uint64_t ar_c = mem.tensor_arena_capacity / (1024ULL * 1024ULL);
        uint32_t kv_pct = (hm.ctx_max > 0U) ? ((hm.ctx_pos * 100U) / hm.ctx_max) : 0U;
        uint32_t ar_pct = (ar_c > 0ULL) ? (uint32_t)((ar_u * 100ULL) / ar_c) : 0U;
        uint32_t gf_pct = (g_bench_gflops_x100 * 100U) / 5000U;
        if (gf_pct > 100U) gf_pct = 100U;

        /* Outer arc: live AVX2 GFLOPS (or Arena %) in Sapphire->Solar; inner arc: KV % */
        draw_arc_gauge(gx, gy, r_arc, t_arc, (g_bench_gflops_x100 > 0U) ? gf_pct : ar_pct,
                       C_SAPPHIRE, C_SOLAR_HI, C_RIM_SOFT);
        draw_arc_gauge(gx, gy, r_arc - t_arc - 5, (t_arc > 6) ? (t_arc - 3) : 5,
                       kv_pct, C_MINT, C_SAPPHIRE, C_WELL);

        char cv[16]; p = cv; end = cv + sizeof(cv) - 1;
        if (g_bench_gflops_x100 > 0U) {
            p = fmt_u64(p, end, g_bench_gflops_x100 / 100U); p = fmt_str(p, end, ".");
            fmt_u64(p, end, (g_bench_gflops_x100 % 100U) / 10U);
        } else {
            p = fmt_u64(p, end, mem.total_ram_bytes / (1024ULL * 1024ULL));
        }
        draw_str_centered((uint32_t)gx, (uint32_t)(gy - 16), cv, C_ICE, C_GLASS, 2U, false);
        draw_str_centered((uint32_t)gx, (uint32_t)(gy + 20),
                          (g_bench_gflops_x100 > 0U) ? "AVX2 GFLOPS" : "MIB RAM",
                          C_SLATE, C_GLASS, 1U, false);

        char br[44]; p = br; end = br + sizeof(br) - 1;
        bool has_avx = cpu && cpu->has_avx2 && cpu->avx_os_enabled;
        bool has_usb = usb && usb->online;
        p = fmt_str(p, end, has_avx ? "AVX2" : "SSE2");
        p = fmt_str(p, end, has_usb ? " | xHCI OK | " : " | PS/2 | ");
        p = fmt_u64(p, end, hm.ctx_pos); p = fmt_str(p, end, "/");
        fmt_u64(p, end, hm.ctx_max);
        draw_str_centered(x + w / 2U, y + h - 26U, br, C_SILVER, C_GLASS_ALT, 1U, false);
    }

    /* ========== MIDDLE DECK HEADER STRIP (Badges + Inline Waveform Ribbon) ========== */
    {
        uint32_t rx = g_con_x + g_con_w - 18U;
        const char *lay = console_is_qwertz() ? "QWERTZ" : "QWERTY";
        uint32_t lw = 64U;
        rx -= lw;
        draw_pill_r(rx, g_con_y + 7U, lw, 22U, lay, C_SAPPHIRE_HI, C_SAPPHIRE_DP, C_SAPPHIRE, C_SPECULAR);

        if (g_con_w >= 900U) {
            uint32_t sw = 210U;
            rx -= sw + 10U;
            draw_ribbon_spark(rx, g_con_y + 7U, sw, 22U, hm.tps_hist_x10, hm.hist_count, hm.peak_tps_x10);
        }

        if (hm.loaded && hm.model_name[0]) {
            char mtag[36]; size_t mi = 0;
            while (hm.model_name[mi] && mi < 28U) { mtag[mi] = hm.model_name[mi]; mi++; }
            mtag[mi] = '\0';
            uint32_t mw = (uint32_t)mi * GLYPH_W + 20U;
            rx -= mw + 10U;
            if (rx > g_con_x + 260U) {
                draw_pill_r(rx, g_con_y + 7U, mw, 22U, mtag, C_SOLAR_HI, C_SOLAR_DEEP, C_SOLAR, C_SPECULAR);
            }
        } else if (nvd && nvd->fw_bundle_present && nvd->fw_sha_hex[0] && g_con_w >= 900U) {
            char ft[28]; char *p = ft, *end = ft + sizeof(ft) - 1;
            p = fmt_str(p, end, "FW "); fmt_str(p, end, nvd->fw_sha_hex);
            uint32_t fw = (uint32_t)slen(ft) * GLYPH_W + 18U;
            rx -= fw + 10U;
            if (rx > g_con_x + 260U) {
                draw_pill_r(rx, g_con_y + 7U, fw, 22U, ft, C_MINT, C_WELL, C_RIM, C_SPECULAR);
            }
        }
    }

    draw_dock_area(NULL);
}

/* --- Public API --- */
bool gop_term_init(const boot_fb_info_t *fb, bool disable) {
    g_active = false;
    g_hud_ready = false;
    g_cursor_drawn = false;
    g_caret_drawn = false;
    if (disable || !fb || !fb->present || fb->phys_addr == 0 || fb->bpp != 32 ||
        fb->width < 640 || fb->height < 480) {
        return false;
    }
    size_t fb_bytes = (size_t)fb->pitch * (size_t)fb->height;
    (void)memory_map_mmio_2m(fb->phys_addr, fb_bytes, true);

    g_fb_addr  = fb->phys_addr;
    g_pitch    = fb->pitch;
    g_width    = fb->width;
    g_height   = fb->height;
    g_bgr_swap = fb->bgr_swap;
    g_fg       = k_vga_rgb[VGA_LIGHT_GREY];
    g_bg       = C_GLASS;
    g_boot_ms  = timer_get_ticks_ms();
    g_last_hud_ms = g_boot_ms;
    g_last_blink_ms = g_boot_ms;
    g_hover_btn = -1;

    compute_layout();
    g_active = true;

    mouse_init((int32_t)g_width, (int32_t)g_height);
    g_cur_x    = (int32_t)(g_width / 2U);
    g_cur_y    = (int32_t)(g_height / 2U);
    g_cur_down = false;

    draw_hud_all(true);
    g_col = 0;
    g_row = 0;
    caret_draw(true);
    cursor_show(g_cur_x, g_cur_y, g_cur_down);
    return true;
}

bool gop_term_is_active(void) {
    return g_active;
}

void gop_term_clear(void) {
    if (!g_active) return;
    cursor_hide();
    fill_rect(g_con_x + 4U, g_con_y + 38U, g_con_w - 8U, g_con_h - 46U, C_GLASS);
    g_col = 0;
    g_row = 0;
    caret_draw(true);
    cursor_show(g_cur_x, g_cur_y, g_cur_down);
}

void gop_term_set_color(vga_color_t fg, vga_color_t bg) {
    if (!g_active) return;
    g_fg = k_vga_rgb[(uint32_t)fg & 0x0FU];
    g_bg = (bg == VGA_BLACK) ? C_GLASS : k_vga_rgb[(uint32_t)bg & 0x0FU];
}

void gop_term_putc(char c) {
    if (!g_active) return;
    cursor_hide();
    caret_draw(false);
    putc_raw(c);
    caret_draw(true);
    cursor_show(g_cur_x, g_cur_y, g_cur_down);
}

void gop_term_puts(const char *s) {
    if (!g_active || !s) return;
    cursor_hide();
    caret_draw(false);
    while (*s) putc_raw(*s++);
    caret_draw(true);
    cursor_show(g_cur_x, g_cur_y, g_cur_down);
}

void gop_term_record_bench(uint32_t avx2_gflops_x100, uint32_t q8_gops_x100) {
    g_bench_gflops_x100 = avx2_gflops_x100;
    g_bench_q8_x100 = q8_gops_x100;
    gop_term_refresh_hud(true);
}

void gop_term_refresh_hud(bool force) {
    if (!g_active) return;
    if (force) g_hud_ready = true;
    uint64_t now = timer_get_ticks_ms();
    if (!force && (now - g_last_hud_ms) < 250ULL) return;
    g_last_hud_ms = now;
    cursor_hide();
    draw_hud_all(false);
    cursor_show(g_cur_x, g_cur_y, g_cur_down);
}

static int32_t hit_test_dock(int32_t x, int32_t y) {
    for (uint32_t i = 0; i < DOCK_BTN_COUNT; ++i) {
        const dock_btn_t *b = &g_btns[i];
        if (x >= (int32_t)b->x && x < (int32_t)(b->x + b->w) &&
            y >= (int32_t)b->y && y < (int32_t)(b->y + b->h)) {
            return (int32_t)i;
        }
    }
    return -1;
}

void gop_term_poll_mouse(void) {
    if (!g_active) return;
    mouse_state_t ms;
    (void)mouse_poll(&ms);

    int32_t new_hover = hit_test_dock(ms.x, ms.y);
    bool moved = (!g_cursor_drawn || ms.x != g_cur_x || ms.y != g_cur_y || ms.left_down != g_cur_down);
    bool hover_changed = (new_hover != g_hover_btn);

    if (ms.left_pressed && new_hover >= 0) {
        const char *cmd = g_btns[new_hover].cmd;
        while (*cmd) console_inject_char(*cmd++);
        console_inject_char('\n');
    }

    uint64_t now = timer_get_ticks_ms();
    bool do_hud   = g_hud_ready && ((now - g_last_hud_ms) >= 250ULL);
    bool do_blink = ((now - g_last_blink_ms) >= 500ULL);

    if (moved || hover_changed || do_hud || do_blink) {
        cursor_hide();
        if (hover_changed || moved) {
            g_hover_btn = new_hover;
            draw_dock_area(&ms);
        }
        if (do_hud) {
            g_last_hud_ms = now;
            draw_hud_all(false);
            draw_dock_area(&ms);
        }
        if (do_blink) {
            g_last_blink_ms = now;
            caret_draw(!g_caret_drawn);
        }
        cursor_show(ms.x, ms.y, ms.left_down);
    }
}
