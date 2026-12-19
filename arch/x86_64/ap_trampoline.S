/*
 * 16-bit Real Mode -> 32-bit Protected Mode -> 64-bit Long Mode AP Trampoline
 * Copied at runtime to physical 0x8000 (SIPI vector 0x08 -> CS:IP = 0800:0000).
 * Mailbox parameters placed by BSP at physical 0x8F00..0x8F20:
 *   0x8F00 (u32): boot_pml4 physical address
 *   0x8F08 (u64): per-AP 64-bit stack top
 *   0x8F10 (u64): C entry function pointer (ap_main_c)
 *   0x8F18 (u32): logical cpu_idx (1..N-1)
 */

.section .rodata
.global ap_trampoline_start
.global ap_trampoline_end

.set TRAMP_BASE, 0x8000
.set MB_PML4,    0x8F00
.set MB_STACK,   0x8F08
.set MB_ENTRY,   0x8F10
.set MB_CPUIDX,  0x8F18

.code16
ap_trampoline_start:
    cli
    cld
    xorw %ax, %ax
    movw %ax, %ds
    movw %ax, %es
    movw %ax, %ss

    lgdt (TRAMP_BASE + (ap_gdt_desc - ap_trampoline_start))

    movl %cr0, %eax
    orl  $0x01, %eax
    movl %eax, %cr0

    /* Far jump to 32-bit Protected Mode */
    .byte 0x66, 0xEA
    .long TRAMP_BASE + (ap_pm32 - ap_trampoline_start)
    .word 0x0008

.code32
ap_pm32:
    movw $0x10, %ax
    movw %ax, %ds
    movw %ax, %es
    movw %ax, %ss

    /* Enable PAE + PGE */
    movl %cr4, %eax
    orl  $((1 << 5) | (1 << 7)), %eax
    movl %eax, %cr4

    /* Load shared 4-GiB 2-MiB-HugePage PML4 */
    movl (MB_PML4), %eax
    movl %eax, %cr3

    /* Enable Long Mode (LME, bit 8) + Hardware NX (NXE, bit 11 if supported) in IA32_EFER */
    xorl %edi, %edi
    movl $0x80000000, %eax
    cpuid
    cmpl $0x80000001, %eax
    jb   0f
    movl $0x80000001, %eax
    cpuid
    testl $(1 << 20), %edx
    jz   0f
    movl $(1 << 11), %edi
0:
    movl $0xC0000080, %ecx
    rdmsr
    orl  $(1 << 8), %eax
    orl  %edi, %eax
    wrmsr

    /* Enable Paging */
    movl %cr0, %eax
    orl  $0x80000001, %eax
    movl %eax, %cr0

    /* Far jump to 64-bit Ring-0 Code (selector 0x18) */
    ljmp $0x18, $(TRAMP_BASE + (ap_lm64 - ap_trampoline_start))

.code64
ap_lm64:
    movw $0x20, %ax
    movw %ax, %ds
    movw %ax, %es
    movw %ax, %ss
    xorw %ax, %ax
    movw %ax, %fs
    movw %ax, %gs

    movq (MB_STACK), %rsp
    andq $-16, %rsp

    /* Unlock x87 + SSE/SSE2 AND ensure L1/L2/L3 Hardware Caches enabled (CR0.CD=0, CR0.NW=0) */
    movq %cr0, %rax
    andq $~((1 << 2) | (1 << 29) | (1 << 30)), %rax
    orq  $((1 << 1) | (1 << 5)), %rax
    movq %rax, %cr0

    movq %cr4, %rax
    orq  $((1 << 9) | (1 << 10)), %rax
    movq %rax, %cr4
    fninit

    /* Unlock 256-bit AVX/AVX2/FMA YMM registers on this AP if supported */
    movl $1, %eax
    cpuid
    movl %ecx, %eax
    andl $((1 << 26) | (1 << 28)), %eax
    cmpl $((1 << 26) | (1 << 28)), %eax
    jne  1f

    movq %cr4, %rax
    orq  $(1 << 18), %rax
    movq %rax, %cr4

    xorl %ecx, %ecx
    xgetbv
    orl  $0x07, %eax
    xsetbv
1:
    /* Match BSP IA32_PAT MSR (0x277): PA4 = 0x01 (Write-Combining WC) per Intel SDM */
    movl $0x00000277, %ecx
    rdmsr
    andl $0xFFFFFF00, %edx
    orl  $0x00000001, %edx
    wrmsr

    movl (MB_CPUIDX), %edi
    movq (MB_ENTRY), %rax
    call *%rax

2:
    cli
    hlt
    jmp 2b

.align 8
ap_gdt:
    .quad 0x0000000000000000 /* 0x00: Null */
    .quad 0x00CF9A000000FFFF /* 0x08: 32-bit Code */
    .quad 0x00CF92000000FFFF /* 0x10: 32-bit Data */
    .quad 0x00AF9A000000FFFF /* 0x18: 64-bit Code */
    .quad 0x00CF92000000FFFF /* 0x20: 64-bit Data */
ap_gdt_end:

ap_gdt_desc:
    .word ap_gdt_end - ap_gdt - 1
    .long TRAMP_BASE + (ap_gdt - ap_trampoline_start)

ap_trampoline_end:
