/*
 * llm.efi - Ring-0 8042 PS/2 Hardware Mouse Driver (IRQ12 -> Vector 44)
 */

#include "mouse.h"
#include "cpu.h"

extern void xhci_hid_poll(void);

static volatile int32_t  g_mx = 640;
static volatile int32_t  g_my = 400;
static int32_t           g_max_x = 1279;
static int32_t           g_max_y = 799;

static volatile bool     g_left_down = false;
static volatile bool     g_right_down = false;
static volatile bool     g_mid_down = false;
static volatile bool     g_left_pressed_edge = false;
static volatile bool     g_left_released_edge = false;
static volatile bool     g_moved_edge = false;
static volatile uint64_t g_packets = 0;

static uint8_t           g_pkt[3];
static uint8_t           g_pkt_cycle = 0;

static void kbd_wait_write(void) {
    uint32_t timeout = 100000U;
    while (timeout--) {
        if ((inb(0x64) & 0x02U) == 0) return;
        __asm__ volatile("pause");
    }
}

static void kbd_wait_read(void) {
    uint32_t timeout = 25000U;
    while (timeout--) {
        if ((inb(0x64) & 0x01U) != 0) return;
        __asm__ volatile("pause");
    }
}

static void mouse_write_cmd(uint8_t val) {
    kbd_wait_write();
    outb(0x64, 0xD4);
    kbd_wait_write();
    outb(0x60, val);
    kbd_wait_read();
    if ((inb(0x64) & 0x01U) != 0) {
        (void)inb(0x60); /* ACK (0xFA) */
    }
}

/* Crisp adaptive desktop pointer velocity curve for Full-HD / Widescreen displays:
 *   |d| <= 1 : 1.0x (1-pixel precision aiming)
 *   |d| <= 4 : 2.0x (responsive window & button navigation)
 *   |d| >  4 : 3.0x (fast cross-screen sweeps across 1920x1080) */
static inline int32_t scale_mouse_delta(int32_t d) {
    if (g_max_x < 1200) return d;
    int32_t ad = (d < 0) ? -d : d;
    if (ad <= 1) return d;
    if (ad <= 4) return d * 2;
    return d * 3;
}

void mouse_set_bounds(int32_t screen_w, int32_t screen_h) {
    if (screen_w > 64) g_max_x = screen_w - 1;
    if (screen_h > 64) g_max_y = screen_h - 1;
    if (g_mx > g_max_x) g_mx = g_max_x / 2;
    if (g_my > g_max_y) g_my = g_max_y / 2;
}

void mouse_init(int32_t screen_w, int32_t screen_h) {
    mouse_set_bounds(screen_w, screen_h);
    g_mx = (g_max_x + 1) / 2;
    g_my = (g_max_y + 1) / 2;
    g_pkt_cycle = 0;

    /* Enable auxiliary PS/2 mouse port on 8042 controller */
    kbd_wait_write();
    outb(0x64, 0xA8);

    /* Read controller configuration byte and enable IRQ12 (bit 1) + clear Aux Clock Disable (bit 5) */
    kbd_wait_write();
    outb(0x64, 0x20);
    kbd_wait_read();
    uint8_t status = inb(0x60);
    status |= 0x02U;
    status &= (uint8_t)~0x20U;

    kbd_wait_write();
    outb(0x64, 0x60);
    kbd_wait_write();
    outb(0x60, status);

    /* Load default settings (0xF6), configure 200 Hz sample rate + 8 counts/mm, and start streaming (0xF4) */
    mouse_write_cmd(0xF6);
    mouse_write_cmd(0xF3);
    mouse_write_cmd(200U);
    mouse_write_cmd(0xE8);
    mouse_write_cmd(0x03U);
    mouse_write_cmd(0xF4);
}

void mouse_on_irq(void) {
    uint8_t status = inb(0x64);
    if ((status & 0x01U) == 0) return;
    uint8_t data = inb(0x60);
    /* Bit 5 of 0x64 indicates byte came from auxiliary PS/2 mouse */
    if ((status & 0x20U) == 0) return;

    if (g_pkt_cycle == 0) {
        /* Byte 0 always has bit 3 == 1 in standard PS/2 protocol; re-sync if lost */
        if ((data & 0x08U) == 0) return;
        /* Drop overflow packets */
        if ((data & 0xC0U) != 0) return;
        g_pkt[0] = data;
        g_pkt_cycle = 1;
    } else if (g_pkt_cycle == 1) {
        g_pkt[1] = data;
        g_pkt_cycle = 2;
    } else {
        g_pkt[2] = data;
        g_pkt_cycle = 0;

        int32_t dx = scale_mouse_delta((int32_t)g_pkt[1] - ((g_pkt[0] & 0x10U) ? 256 : 0));
        int32_t dy = scale_mouse_delta((int32_t)g_pkt[2] - ((g_pkt[0] & 0x20U) ? 256 : 0));

        int32_t nx = g_mx + dx;
        int32_t ny = g_my - dy; /* PS/2 +Y is up; screen +Y is down */
        if (nx < 0) nx = 0;
        if (nx > g_max_x) nx = g_max_x;
        if (ny < 0) ny = 0;
        if (ny > g_max_y) ny = g_max_y;

        if (nx != g_mx || ny != g_my) {
            g_mx = nx;
            g_my = ny;
            g_moved_edge = true;
        }

        bool new_left  = (g_pkt[0] & 0x01U) != 0;
        bool new_right = (g_pkt[0] & 0x02U) != 0;
        bool new_mid   = (g_pkt[0] & 0x04U) != 0;

        if (new_left && !g_left_down)  g_left_pressed_edge  = true;
        if (!new_left && g_left_down)  g_left_released_edge = true;

        g_left_down  = new_left;
        g_right_down = new_right;
        g_mid_down   = new_mid;
        g_packets++;
    }
}

void mouse_inject_usb_rel(int32_t dx, int32_t dy, uint8_t buttons) {
    int32_t nx = g_mx + scale_mouse_delta(dx);
    int32_t ny = g_my + scale_mouse_delta(dy); /* USB HID +Y is down (same as screen +Y)! */
    if (nx < 0) nx = 0;
    if (nx > g_max_x) nx = g_max_x;
    if (ny < 0) ny = 0;
    if (ny > g_max_y) ny = g_max_y;

    if (nx != g_mx || ny != g_my) {
        g_mx = nx;
        g_my = ny;
        g_moved_edge = true;
    }

    bool new_left  = (buttons & 0x01U) != 0;
    bool new_right = (buttons & 0x02U) != 0;
    bool new_mid   = (buttons & 0x04U) != 0;

    if (new_left && !g_left_down)  g_left_pressed_edge  = true;
    if (!new_left && g_left_down)  g_left_released_edge = true;

    g_left_down  = new_left;
    g_right_down = new_right;
    g_mid_down   = new_mid;
    g_packets++;
}

void mouse_inject_usb_abs(uint32_t abs_x_32767, uint32_t abs_y_32767, uint8_t buttons) {
    int32_t nx = (int32_t)(((uint64_t)abs_x_32767 * (uint64_t)g_max_x) / 32767ULL);
    int32_t ny = (int32_t)(((uint64_t)abs_y_32767 * (uint64_t)g_max_y) / 32767ULL);
    if (nx < 0) nx = 0;
    if (nx > g_max_x) nx = g_max_x;
    if (ny < 0) ny = 0;
    if (ny > g_max_y) ny = g_max_y;

    if (nx != g_mx || ny != g_my) {
        g_mx = nx;
        g_my = ny;
        g_moved_edge = true;
    }

    bool new_left  = (buttons & 0x01U) != 0;
    bool new_right = (buttons & 0x02U) != 0;
    bool new_mid   = (buttons & 0x04U) != 0;

    if (new_left && !g_left_down)  g_left_pressed_edge  = true;
    if (!new_left && g_left_down)  g_left_released_edge = true;

    g_left_down  = new_left;
    g_right_down = new_right;
    g_mid_down   = new_mid;
    g_packets++;
}

bool mouse_poll(mouse_state_t *out_state) {
    if (!out_state) return false;
    xhci_hid_poll();
    bool changed = false;
    __asm__ volatile("cli");
    out_state->x             = g_mx;
    out_state->y             = g_my;
    out_state->left_down     = g_left_down;
    out_state->right_down    = g_right_down;
    out_state->middle_down   = g_mid_down;
    out_state->left_pressed  = g_left_pressed_edge;
    out_state->left_released = g_left_released_edge;
    out_state->moved         = g_moved_edge;
    out_state->packets       = g_packets;

    changed = g_moved_edge || g_left_pressed_edge || g_left_released_edge;
    g_moved_edge         = false;
    g_left_pressed_edge  = false;
    g_left_released_edge = false;
    __asm__ volatile("sti");
    return changed;
}
