#pragma once

#include "types.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int32_t  x;
    int32_t  y;
    bool     left_down;
    bool     right_down;
    bool     middle_down;
    bool     left_pressed;   /* Edge: went down since last poll */
    bool     left_released;  /* Edge: went up since last poll */
    bool     moved;
    uint64_t packets;
} mouse_state_t;

void mouse_init(int32_t screen_w, int32_t screen_h);
void mouse_set_bounds(int32_t screen_w, int32_t screen_h);
void mouse_on_irq(void);
void mouse_inject_usb_rel(int32_t dx, int32_t dy, uint8_t buttons);
void mouse_inject_usb_abs(uint32_t abs_x_32767, uint32_t abs_y_32767, uint8_t buttons);

/* Atomically snapshots current mouse state and clears edge flags */
bool mouse_poll(mouse_state_t *out_state);

#ifdef __cplusplus
}
#endif
