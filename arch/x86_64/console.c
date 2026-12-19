#include "console.h"
#include "cpu.h"
#include "gop_term.h"
#include <stdarg.h>

#define COM1_PORT 0x3F8
#define VGA_WIDTH 80
#define VGA_HEIGHT 25
#define VGA_MEM ((volatile uint16_t *)0xB8000ULL)

#define KBD_RING_SIZE 256

static size_t  g_vga_row = 0;
static size_t  g_vga_col = 0;
static uint8_t g_vga_attr = 0x0F; /* White on Black */

static volatile char    g_kbd_ring[KBD_RING_SIZE];
static volatile uint8_t g_kbd_head = 0;
static volatile uint8_t g_kbd_tail = 0;
static bool             g_shift_down = false;
static bool             g_qwertz_layout = true; /* Default: German QWERTZ! */
static bool             g_uart_present  = false;

extern void xhci_hid_poll(void);

void console_set_kbd_layout(bool german_qwertz) {
    g_qwertz_layout = german_qwertz;
}

bool console_is_qwertz(void) {
    return g_qwertz_layout;
}

static void uart_init(void) {
    /* Detect floating bus (0xFF) on modern motherboards without physical COM1 0x3F8! */
    outb(COM1_PORT + 1, 0x00);
    /* Scratch register test (offset +7) + LSR sanity check */
    outb(COM1_PORT + 7, 0x5AU);
    bool scr_ok = (inb(COM1_PORT + 7) == 0x5AU);
    outb(COM1_PORT + 7, 0xA5U);
    scr_ok = scr_ok && (inb(COM1_PORT + 7) == 0xA5U);
    if (!scr_ok || inb(COM1_PORT + 5) == 0xFFU) {
        g_uart_present = false;
        return;
    }

    outb(COM1_PORT + 3, 0x80); /* Enable DLAB */
    outb(COM1_PORT + 0, 0x01); /* 115200 baud (divisor 1) */
    outb(COM1_PORT + 1, 0x00);
    outb(COM1_PORT + 3, 0x03); /* 8 bits, no parity, 1 stop bit */
    outb(COM1_PORT + 2, 0xC7); /* Enable FIFO, clear, 14-byte threshold */
    outb(COM1_PORT + 4, 0x0B); /* IRQs enabled, RTS/DSR set */
    g_uart_present = (inb(COM1_PORT + 5) != 0xFFU);
}

static void uart_putc(char c) {
    if (!g_uart_present) return;
    if (c == '\n') {
        uint32_t guard = 100000U;
        while (((inb(COM1_PORT + 5) & 0x20) == 0) && --guard) {}
        outb(COM1_PORT, '\r');
    }
    uint32_t guard = 100000U;
    while (((inb(COM1_PORT + 5) & 0x20) == 0) && --guard) {}
    outb(COM1_PORT, (uint8_t)c);
}

static bool uart_try_getc(char *out) {
    if (!g_uart_present) return false;
    uint8_t lsr = inb(COM1_PORT + 5);
    if (lsr == 0xFFU) {
        g_uart_present = false;
        return false;
    }
    if ((lsr & 0x01U) != 0) {
        char c = (char)inb(COM1_PORT);
        if (c == '\r') c = '\n';
        if (c == 0x7F) c = '\b';
        *out = c;
        return true;
    }
    return false;
}

static void vga_update_cursor(void) {
    uint16_t pos = (uint16_t)(g_vga_row * VGA_WIDTH + g_vga_col);
    outb(0x3D4, 0x0F);
    outb(0x3D5, (uint8_t)(pos & 0xFF));
    outb(0x3D4, 0x0E);
    outb(0x3D5, (uint8_t)((pos >> 8) & 0xFF));
}

static void vga_scroll_if_needed(void) {
    if (g_vga_row < VGA_HEIGHT) return;
    for (size_t r = 1; r < VGA_HEIGHT; ++r) {
        for (size_t c = 0; c < VGA_WIDTH; ++c) {
            VGA_MEM[(r - 1) * VGA_WIDTH + c] = VGA_MEM[r * VGA_WIDTH + c];
        }
    }
    uint16_t blank = (uint16_t)' ' | ((uint16_t)g_vga_attr << 8);
    for (size_t c = 0; c < VGA_WIDTH; ++c) {
        VGA_MEM[(VGA_HEIGHT - 1) * VGA_WIDTH + c] = blank;
    }
    g_vga_row = VGA_HEIGHT - 1;
}

static void vga_putc(char c) {
    if (c == '\n') {
        g_vga_col = 0;
        g_vga_row++;
        vga_scroll_if_needed();
    } else if (c == '\r') {
        g_vga_col = 0;
    } else if (c == '\b') {
        if (g_vga_col > 0) {
            g_vga_col--;
        } else if (g_vga_row > 0) {
            g_vga_row--;
            g_vga_col = VGA_WIDTH - 1;
        }
        VGA_MEM[g_vga_row * VGA_WIDTH + g_vga_col] =
            (uint16_t)' ' | ((uint16_t)g_vga_attr << 8);
    } else if (c == '\t') {
        g_vga_col = (g_vga_col + 4) & ~3UL;
        if (g_vga_col >= VGA_WIDTH) {
            g_vga_col = 0;
            g_vga_row++;
            vga_scroll_if_needed();
        }
    } else {
        VGA_MEM[g_vga_row * VGA_WIDTH + g_vga_col] =
            (uint16_t)(uint8_t)c | ((uint16_t)g_vga_attr << 8);
        g_vga_col++;
        if (g_vga_col >= VGA_WIDTH) {
            g_vga_col = 0;
            g_vga_row++;
            vga_scroll_if_needed();
        }
    }
    vga_update_cursor();
}

void console_init(void) {
    uart_init();
    console_set_color(VGA_LIGHT_GREY, VGA_BLACK);
    console_clear();
}

void console_clear(void) {
    if (gop_term_is_active()) {
        gop_term_clear();
        return;
    }
    uint16_t blank = (uint16_t)' ' | ((uint16_t)g_vga_attr << 8);
    for (size_t i = 0; i < VGA_WIDTH * VGA_HEIGHT; ++i) {
        VGA_MEM[i] = blank;
    }
    g_vga_row = 0;
    g_vga_col = 0;
    vga_update_cursor();
}

void console_set_color(vga_color_t fg, vga_color_t bg) {
    g_vga_attr = (uint8_t)fg | ((uint8_t)bg << 4);
    if (gop_term_is_active()) {
        gop_term_set_color(fg, bg);
    }
}

void console_putc(char c) {
    if (c == '\b') {
        uart_putc('\b');
        uart_putc(' ');
        uart_putc('\b');
    } else {
        uart_putc(c);
    }
    if (gop_term_is_active()) {
        gop_term_putc(c);
    } else {
        vga_putc(c);
    }
}

void console_puts(const char *s) {
    if (!s) s = "(null)";
    if (gop_term_is_active()) {
        for (const char *p = s; *p; ++p) {
            if (*p == '\b') {
                uart_putc('\b');
                uart_putc(' ');
                uart_putc('\b');
            } else {
                uart_putc(*p);
            }
        }
        gop_term_puts(s);
        return;
    }
    while (*s) {
        console_putc(*s++);
    }
}

static void print_str_padded(const char *s, int width, bool left_align) {
    if (!s) s = "(null)";
    int len = (int)kstrlen(s);
    if (!left_align) {
        for (int i = len; i < width; ++i) console_putc(' ');
    }
    console_puts(s);
    if (left_align) {
        for (int i = len; i < width; ++i) console_putc(' ');
    }
}

static void print_uint_padded(uint64_t val, uint32_t base, int min_width,
                              char pad, bool left_align) {
    char buf[32];
    const char *digits = "0123456789abcdef";
    int idx = 0;
    if (val == 0) {
        buf[idx++] = '0';
    } else {
        while (val > 0) {
            buf[idx++] = digits[val % base];
            val /= base;
        }
    }
    if (!left_align) {
        while (idx < min_width) {
            buf[idx++] = pad;
        }
    }
    int printed = idx;
    while (idx > 0) {
        console_putc(buf[--idx]);
    }
    if (left_align) {
        for (int i = printed; i < min_width; ++i) {
            console_putc(' ');
        }
    }
}

static void print_int64(int64_t val, int width, bool left_align) {
    if (val < 0) {
        console_putc('-');
        uint64_t u = (uint64_t)(-(val + 1)) + 1ULL;
        print_uint_padded(u, 10, width > 0 ? width - 1 : 0, ' ', left_align);
    } else {
        print_uint_padded((uint64_t)val, 10, width, ' ', left_align);
    }
}

void console_print_float(float val, int decimals) {
    if (val < 0.0f) {
        console_putc('-');
        val = -val;
    }
    uint64_t whole = (uint64_t)val;
    print_uint_padded(whole, 10, 0, ' ', false);
    if (decimals <= 0) return;
    console_putc('.');
    float frac = val - (float)whole;
    for (int i = 0; i < decimals; ++i) {
        frac *= 10.0f;
        int digit = (int)frac;
        if (digit < 0) digit = 0;
        if (digit > 9) digit = 9;
        console_putc((char)('0' + digit));
        frac -= (float)digit;
    }
}

void console_printf(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);

    while (*fmt) {
        if (*fmt != '%') {
            console_putc(*fmt++);
            continue;
        }
        fmt++; /* skip '%' */

        bool left_align = false;
        char pad = ' ';
        while (*fmt == '-' || *fmt == '0') {
            if (*fmt == '-') left_align = true;
            if (*fmt == '0') pad = '0';
            fmt++;
        }
        if (left_align) pad = ' ';

        int width = 0;
        while (*fmt >= '0' && *fmt <= '9') {
            width = width * 10 + (*fmt - '0');
            fmt++;
        }

        bool is_long = false;
        if (*fmt == 'l') {
            is_long = true;
            fmt++;
            if (*fmt == 'l') fmt++;
        } else if (*fmt == 'z') {
            is_long = true;
            fmt++;
        }

        switch (*fmt) {
            case 's': {
                const char *s = va_arg(ap, const char *);
                print_str_padded(s, width, left_align);
                break;
            }
            case 'c': {
                char c = (char)va_arg(ap, int);
                console_putc(c);
                break;
            }
            case 'd':
            case 'i': {
                int64_t v = is_long ? va_arg(ap, int64_t) : (int64_t)va_arg(ap, int);
                print_int64(v, width, left_align);
                break;
            }
            case 'u': {
                uint64_t v = is_long ? va_arg(ap, uint64_t) : (uint64_t)va_arg(ap, unsigned int);
                print_uint_padded(v, 10, width, pad, left_align);
                break;
            }
            case 'x':
            case 'X': {
                uint64_t v = is_long ? va_arg(ap, uint64_t) : (uint64_t)va_arg(ap, unsigned int);
                print_uint_padded(v, 16, width, pad, left_align);
                break;
            }
            case 'p': {
                uint64_t v = (uint64_t)va_arg(ap, void *);
                console_puts("0x");
                print_uint_padded(v, 16, 16, '0', false);
                break;
            }
            case '%':
                console_putc('%');
                break;
            default:
                console_putc('%');
                if (*fmt) console_putc(*fmt);
                break;
        }
        if (*fmt) fmt++;
    }
    va_end(ap);
}

/* US QWERTY Scancode Set 1 */
static const char kbd_us_normal[128] = {
    0,  27, '1','2','3','4','5','6','7','8','9','0','-','=', '\b',
  '\t','q','w','e','r','t','y','u','i','o','p','[',']','\n',  0,
   'a','s','d','f','g','h','j','k','l',';','\'','`',  0,'\\',
   'z','x','c','v','b','n','m',',','.','/',  0, '*',  0, ' '
};

static const char kbd_us_shift[128] = {
    0,  27, '!','@','#','$','%','^','&','*','(',')','_','+', '\b',
  '\t','Q','W','E','R','T','Y','U','I','O','P','{','}','\n',  0,
   'A','S','D','F','G','H','J','K','L',':','"','~',  0, '|',
   'Z','X','C','V','B','N','M','<','>','?',  0, '*',  0, ' '
};

/* German QWERTZ Scancode Set 1 (z<->y, Shift+ß='?', Shift+2='"', '-', '_', etc.) */
static const char kbd_de_normal[128] = {
    0,  27, '1','2','3','4','5','6','7','8','9','0','s','\'','\b',
  '\t','q','w','e','r','t','z','u','i','o','p','u','+','\n',  0,
   'a','s','d','f','g','h','j','k','l','o','a','^',  0, '#',
   'y','x','c','v','b','n','m',',','.','-',  0, '*',  0, ' ',
    0,   0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,
    0,   0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0, '<'
};

static const char kbd_de_shift[128] = {
    0,  27, '!','"','#','$','%','&','/','(',')','=','?','`', '\b',
  '\t','Q','W','E','R','T','Z','U','I','O','P','U','*','\n',  0,
   'A','S','D','F','G','H','J','K','L','O','A','~',  0,'\'',
   'Y','X','C','V','B','N','M',';',':','_',  0, '*',  0, ' ',
    0,   0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,
    0,   0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0, '>'
};

void keyboard_on_irq(void) {
    if ((inb(0x64) & 0x01) == 0) return;
    uint8_t sc = inb(0x60);
    if (sc == 0x2A || sc == 0x36) { g_shift_down = true;  return; }
    if (sc == 0xAA || sc == 0xB6) { g_shift_down = false; return; }
    if (sc & 0x80) return; /* key release */

    const char *tbl = g_qwertz_layout
        ? (g_shift_down ? kbd_de_shift : kbd_de_normal)
        : (g_shift_down ? kbd_us_shift : kbd_us_normal);
    char c = tbl[sc];
    if (c != 0) {
        uint8_t next = (uint8_t)(g_kbd_head + 1U);
        if (next != g_kbd_tail) {
            g_kbd_ring[g_kbd_head] = c;
            g_kbd_head = next;
        }
    }
}

void console_inject_char(char c) {
    if (c == 0) return;
    uint8_t next = (uint8_t)(g_kbd_head + 1U);
    if (next != g_kbd_tail) {
        g_kbd_ring[g_kbd_head] = c;
        g_kbd_head = next;
    }
}

bool console_try_getc(char *out_char) {
    gop_term_poll_mouse();
    xhci_hid_poll();
    if (uart_try_getc(out_char)) return true;
    if (g_kbd_tail != g_kbd_head) {
        *out_char = g_kbd_ring[g_kbd_tail];
        g_kbd_tail = (uint8_t)(g_kbd_tail + 1U);
        return true;
    }
    return false;
}

char console_getc_blocking(void) {
    char c = 0;
    while (!console_try_getc(&c)) {
        if (gop_term_is_active()) {
            /* Keep polling USB xHCI mice smoothly instead of sleeping until next IRQ. */
            for (int sp = 0; sp < 128; ++sp) {
                __asm__ volatile("pause");
            }
        } else {
            __asm__ volatile("hlt");
        }
    }
    return c;
}

size_t console_readline(char *buf, size_t max_len) {
    if (max_len == 0) return 0;
    size_t len = 0;
    for (;;) {
        char c = console_getc_blocking();
        if (c == '\n') {
            console_putc('\n');
            buf[len] = '\0';
            return len;
        } else if (c == '\b') {
            if (len > 0) {
                len--;
                console_putc('\b');
            }
        } else if ((uint8_t)c >= 32 && (uint8_t)c < 127) {
            if (len + 1 < max_len) {
                buf[len++] = c;
                console_putc(c);
            }
        }
    }
}
