#pragma once

#include "types.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    VGA_BLACK         = 0,
    VGA_BLUE          = 1,
    VGA_GREEN         = 2,
    VGA_CYAN          = 3,
    VGA_RED           = 4,
    VGA_MAGENTA       = 5,
    VGA_BROWN         = 6,
    VGA_LIGHT_GREY    = 7,
    VGA_DARK_GREY     = 8,
    VGA_LIGHT_BLUE    = 9,
    VGA_LIGHT_GREEN   = 10,
    VGA_LIGHT_CYAN    = 11,
    VGA_LIGHT_RED     = 12,
    VGA_LIGHT_MAGENTA = 13,
    VGA_YELLOW        = 14,
    VGA_WHITE         = 15,
} vga_color_t;

void console_init(void);
void console_clear(void);
void console_set_color(vga_color_t fg, vga_color_t bg);
void console_putc(char c);
void console_puts(const char *s);
void console_printf(const char *fmt, ...);
void console_print_float(float val, int decimals);
void console_set_kbd_layout(bool german_qwertz);
bool console_is_qwertz(void);

/* Non-blocking & blocking input (reads from BOTH UART COM1 and PS/2 Keyboard) */
bool console_try_getc(char *out_char);
char console_getc_blocking(void);
size_t console_readline(char *buf, size_t max_len);

/* Keyboard IRQ hook & USB xHCI HID character injection */
void keyboard_on_irq(void);
void console_inject_char(char c);

#ifdef __cplusplus
}
#endif
