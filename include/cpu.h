#pragma once

#include "types.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    char     vendor[13];
    char     brand[49];
    bool     has_sse2;
    bool     has_sse41;
    bool     has_avx;
    bool     has_avx2;
    bool     has_fma;
    bool     has_f16c;
    bool     has_nx;
    bool     has_smep;
    bool     has_smap;
    bool     has_rdrand;
    bool     has_rdseed;
    bool     avx_os_enabled; /* XCR0[2:1] == 11b */
    uint64_t tsc_khz;        /* Calibrated via PIT 8254 */
} cpu_features_t;

static inline void outb(uint16_t port, uint8_t val) {
    __asm__ volatile("outb %0, %1" : : "a"(val), "Nd"(port));
}

static inline void outw(uint16_t port, uint16_t val) {
    __asm__ volatile("outw %0, %1" : : "a"(val), "Nd"(port));
}

static inline uint8_t inb(uint16_t port) {
    uint8_t ret;
    __asm__ volatile("inb %1, %0" : "=a"(ret) : "Nd"(port));
    return ret;
}

static inline uint64_t rdtsc_ordered(void) {
    uint32_t lo, hi;
    __asm__ volatile("lfence\n\trdtsc" : "=a"(lo), "=d"(hi) : : "memory");
    return ((uint64_t)hi << 32) | lo;
}

typedef struct {
    uint64_t r15, r14, r13, r12, r11, r10, r9, r8;
    uint64_t rbp, rdi, rsi, rdx, rcx, rbx, rax;
    uint64_t int_no, err_code;
    uint64_t rip, cs, rflags, rsp, ss;
} isr_frame_t;

void cpu_detect_and_calibrate(void);
void cpu_unlock_max_performance(void);
const cpu_features_t *cpu_get_features(void);
uint64_t cpu_cycles_to_us(uint64_t cycles);
void idt_and_interrupts_init(void);
void idt_load_on_ap(void);
uint64_t timer_get_ticks_ms(void);
void cpu_shutdown_qemu(void);

#ifdef __cplusplus
}
#endif
