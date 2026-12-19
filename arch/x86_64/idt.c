#include "console.h"
#include "cpu.h"
#include "memory.h"
#include "mouse.h"
#include "types.h"

typedef struct PACKED {
    uint16_t offset_low;
    uint16_t selector;
    uint8_t  ist;
    uint8_t  type_attr;
    uint16_t offset_mid;
    uint32_t offset_high;
    uint32_t zero;
} idt_entry_t;

typedef struct PACKED {
    uint16_t limit;
    uint64_t base;
} idt_ptr_t;

extern uint64_t isr_stub_table[48];
extern void isr_stub_128(void);
extern void isr_apic_ipi_254(void);
extern void isr_apic_spurious_255(void);
extern void ap_load_kernel_gdt64(void);

static idt_entry_t g_idt[256] __attribute__((aligned(16)));
static volatile uint64_t g_ticks_ms = 0;

static const char *const k_exc_names[32] = {
    "#DE Divide Error", "#DB Debug", "NMI", "#BP Breakpoint",
    "#OF Overflow", "#BR Bound Range", "#UD Invalid Opcode (SIMD/ISA)",
    "#NM Device Not Available (FPU/SSE)", "#DF Double Fault",
    "Coprocessor Overrun", "#TS Invalid TSS", "#NP Segment Not Present",
    "#SS Stack Fault", "#GP General Protection", "#PF Page Fault",
    "Reserved", "#MF x87 FPU Error", "#AC Alignment Check",
    "#MC Machine Check", "#XM SIMD Floating-Point", "#VE Virtualization",
    "#CP Control Protection", "Reserved", "Reserved", "Reserved", "Reserved",
    "Reserved", "Reserved", "Reserved", "Reserved", "#SX Security", "Reserved"
};

static void idt_set_gate_dpl(uint8_t vec, uint64_t handler, uint8_t type_attr) {
    g_idt[vec].offset_low  = (uint16_t)(handler & 0xFFFFULL);
    g_idt[vec].selector    = 0x08; /* 64-bit Kernel Code */
    g_idt[vec].ist         = 0;
    g_idt[vec].type_attr   = type_attr;
    g_idt[vec].offset_mid  = (uint16_t)((handler >> 16) & 0xFFFFULL);
    g_idt[vec].offset_high = (uint32_t)((handler >> 32) & 0xFFFFFFFFULL);
    g_idt[vec].zero        = 0;
}

static void idt_set_gate(uint8_t vec, uint64_t handler) {
    idt_set_gate_dpl(vec, handler, 0x8E); /* Present | DPL=0 | Interrupt Gate */
}

static void pic_remap_and_pit_init(void) {
    /* Remap 8259 PIC to vectors 32..47 */
    outb(0x20, 0x11);
    outb(0xA0, 0x11);
    outb(0x21, 0x20);
    outb(0xA1, 0x28);
    outb(0x21, 0x04);
    outb(0xA1, 0x02);
    outb(0x21, 0x01);
    outb(0xA1, 0x01);

    /* Unmask IRQ0 (PIT Timer), IRQ1 (PS/2 Keyboard), and IRQ2 (Slave PIC Cascade) */
    outb(0x21, (uint8_t)~0x07U);
    /* Unmask IRQ12 (PS/2 Mouse = Slave IRQ4, bit 4) */
    outb(0xA1, (uint8_t)~0x10U);

    /* Configure PIT Channel 0 for 1000 Hz (1193182 / 1000 = 1193) */
    uint16_t divisor = 1193;
    outb(0x43, 0x36);
    outb(0x40, (uint8_t)(divisor & 0xFF));
    outb(0x40, (uint8_t)((divisor >> 8) & 0xFF));
}

static uint8_t panic_glyph_row(char ch, int row) {
    /* Minimal 5x7 bitmap glyphs for '0'..'9', 'A'..'F', 'G'..'Z' subset & punctuation */
    static const uint8_t kHex5x7[16][7] = {
        {0x0E,0x11,0x13,0x15,0x19,0x11,0x0E}, {0x04,0x0C,0x04,0x04,0x04,0x04,0x0E},
        {0x0E,0x11,0x01,0x06,0x08,0x10,0x1F}, {0x1F,0x02,0x04,0x06,0x01,0x11,0x0E},
        {0x02,0x06,0x0A,0x12,0x1F,0x02,0x02}, {0x1F,0x10,0x1E,0x01,0x01,0x11,0x0E},
        {0x06,0x08,0x10,0x1E,0x11,0x11,0x0E}, {0x1F,0x01,0x02,0x04,0x08,0x08,0x08},
        {0x0E,0x11,0x11,0x0E,0x11,0x11,0x0E}, {0x0E,0x11,0x11,0x0F,0x01,0x02,0x0C},
        {0x0E,0x11,0x11,0x1F,0x11,0x11,0x11}, {0x1E,0x11,0x11,0x1E,0x11,0x11,0x1E},
        {0x0E,0x11,0x10,0x10,0x10,0x11,0x0E}, {0x1C,0x12,0x11,0x11,0x11,0x12,0x1C},
        {0x1F,0x10,0x10,0x1E,0x10,0x10,0x1F}, {0x1F,0x10,0x10,0x1E,0x10,0x10,0x10}
    };
    if (row < 0 || row >= 7) return 0;
    if (ch >= '0' && ch <= '9') return kHex5x7[ch - '0'][row];
    if (ch >= 'a' && ch <= 'f') return kHex5x7[10 + (ch - 'a')][row];
    if (ch >= 'A' && ch <= 'F') return kHex5x7[10 + (ch - 'A')][row];
    switch (ch) {
        case 'I': return (const uint8_t[7]){0x0E,0x04,0x04,0x04,0x04,0x04,0x0E}[row];
        case 'N': return (const uint8_t[7]){0x11,0x19,0x15,0x13,0x11,0x11,0x11}[row];
        case 'P': return (const uint8_t[7]){0x1E,0x11,0x11,0x1E,0x10,0x10,0x10}[row];
        case 'R': return (const uint8_t[7]){0x1E,0x11,0x11,0x1E,0x14,0x12,0x11}[row];
        case 'S': return (const uint8_t[7]){0x0F,0x10,0x10,0x0E,0x01,0x01,0x1E}[row];
        case 'X': case 'x': return (const uint8_t[7]){0x11,0x0A,0x04,0x04,0x0A,0x11,0x11}[row];
        case '=': return (const uint8_t[7]){0x00,0x00,0x1F,0x00,0x1F,0x00,0x00}[row];
        case ':': return (const uint8_t[7]){0x00,0x04,0x04,0x00,0x04,0x04,0x00}[row];
        case '#': return (const uint8_t[7]){0x0A,0x1F,0x0A,0x0A,0x1F,0x0A,0x00}[row];
        default:  return 0;
    }
}

static void draw_gop_panic_banner(uint64_t vec, uint64_t rip, uint64_t err, uint64_t cr2, uint64_t rsp) {
    const boot_fb_info_t *fb = memory_get_boot_fb();
    if (!fb || !fb->present || fb->phys_addr == 0 || fb->bpp != 32 || fb->width < 320) return;

    char line[128];
    size_t p = 0;
    const char *hdr = "PANIC #";
    while (*hdr) line[p++] = *hdr++;
    line[p++] = (char)('0' + ((vec / 10ULL) % 10ULL));
    line[p++] = (char)('0' + (vec % 10ULL));

    const char *lbl[4] = { " RIP=0x", " ERR=0x", " CR2=0x", " RSP=0x" };
    uint64_t    val[4] = { rip, err, cr2, rsp };
    static const char kH[16] = {'0','1','2','3','4','5','6','7','8','9','A','B','C','D','E','F'};
    for (int k = 0; k < 4; ++k) {
        const char *s = lbl[k];
        while (*s && p + 2 < sizeof(line)) line[p++] = *s++;
        int sh = 60;
        while (sh > 0 && ((val[k] >> sh) & 0xFULL) == 0ULL) sh -= 4;
        for (; sh >= 0 && p + 2 < sizeof(line); sh -= 4) {
            line[p++] = kH[(val[k] >> sh) & 0xFULL];
        }
    }
    line[p] = '\0';

    uint32_t bg = fb->bgr_swap ? 0x000018B8U : 0x00B81800U;
    uint32_t fg = 0x00FFFFFFU;
    uint32_t h  = (fb->height < 40U) ? fb->height : 40U;
    for (uint32_t y = 0; y < h; ++y) {
        volatile uint32_t *row_px = (volatile uint32_t *)(uintptr_t)(fb->phys_addr + (uint64_t)y * fb->pitch);
        for (uint32_t x = 0; x < fb->width; ++x) row_px[x] = bg;
    }
    for (size_t i = 0; i < p; ++i) {
        uint32_t x0 = 16U + (uint32_t)i * 12U;
        if (x0 + 12U >= fb->width) break;
        for (int gy = 0; gy < 7; ++gy) {
            uint8_t bits = panic_glyph_row(line[i], gy);
            for (int gx = 0; gx < 5; ++gx) {
                if ((bits & (1U << (4 - gx))) == 0U) continue;
                for (uint32_t sy = 0; sy < 2U; ++sy) {
                    volatile uint32_t *rp = (volatile uint32_t *)(uintptr_t)(fb->phys_addr + (uint64_t)(12U + (uint32_t)gy * 2U + sy) * fb->pitch);
                    rp[x0 + (uint32_t)gx * 2U + 0U] = fg;
                    rp[x0 + (uint32_t)gx * 2U + 1U] = fg;
                }
            }
        }
    }
}

void isr_dispatch_c(isr_frame_t *frame) {
    if (frame->int_no < 32) {
        uint64_t cr2 = 0;
        __asm__ volatile("mov %%cr2, %0" : "=r"(cr2));
        draw_gop_panic_banner(frame->int_no, frame->rip, frame->err_code, cr2, frame->rsp);
        console_set_color(VGA_WHITE, VGA_RED);
        console_printf("\n[KERNEL PANIC] CPU Exception %lu (%s)\n",
                       frame->int_no, k_exc_names[frame->int_no]);
        console_printf("  RIP=%p  ERR=0x%lx  CR2=%p  RSP=%p\n",
                       (void *)frame->rip, frame->err_code,
                       (void *)cr2, (void *)frame->rsp);
        for (;;) {
            __asm__ volatile("cli; hlt");
        }
    }

    if (frame->int_no == 32) {
        g_ticks_ms++;
    } else if (frame->int_no == 33) {
        keyboard_on_irq();
    } else if (frame->int_no == 44) {
        mouse_on_irq();
    }

    if (frame->int_no >= 40) {
        outb(0xA0, 0x20);
    }
    if (frame->int_no >= 32) {
        outb(0x20, 0x20);
    }
}

void idt_and_interrupts_init(void) {
    kmemset(g_idt, 0, sizeof(g_idt));
    for (int i = 0; i < 48; ++i) {
        idt_set_gate((uint8_t)i, isr_stub_table[i]);
    }
    /* Vector 0x80 (128): DPL=3 Interrupt Gate (0xEE) for Ring-3 Hardware Sandbox Syscalls */
    idt_set_gate_dpl(128, (uint64_t)(uintptr_t)&isr_stub_128, 0xEE);
    idt_set_gate(254, (uint64_t)(uintptr_t)&isr_apic_ipi_254);
    idt_set_gate(255, (uint64_t)(uintptr_t)&isr_apic_spurious_255);
    idt_ptr_t idtr = {
        .limit = (uint16_t)(sizeof(g_idt) - 1),
        .base  = (uint64_t)&g_idt[0]
    };
    __asm__ volatile("lidt %0" : : "m"(idtr));
    pic_remap_and_pit_init();
    __asm__ volatile("sti");
}

void idt_load_on_ap(void) {
    ap_load_kernel_gdt64();
    idt_ptr_t idtr = {
        .limit = (uint16_t)(sizeof(g_idt) - 1),
        .base  = (uint64_t)&g_idt[0]
    };
    __asm__ volatile("lidt %0" : : "m"(idtr));
}

uint64_t timer_get_ticks_ms(void) {
    return g_ticks_ms;
}
