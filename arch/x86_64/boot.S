/*
 * llm.efi - x86_64 Bare-Metal Boot, HugePages & SIMD Unlock
 * - Multiboot1 + Multiboot2 compliant (with 1024x768x32 Framebuffer tag for UEFI/GRUB2)
 * - Identity-maps 4 GiB physical space with 2 MiB HugePages (+ UC attributes on APIC MMIO)
 * - Unlocks x87 FPU, SSE/SSE2 (XMM), and AVX/AVX2/FMA (256-bit YMM via XCR0)
 */

.section .multiboot, "a"
.align 8

/* Multiboot 1 Header (QEMU -kernel & GRUB legacy multiboot) */
.set MB1_MAGIC,    0x1BADB002
.set MB1_FLAGS,    0x00000003  /* page align modules + memory info */
.set MB1_CHECKSUM, -(MB1_MAGIC + MB1_FLAGS)

.long MB1_MAGIC
.long MB1_FLAGS
.long MB1_CHECKSUM

/* Multiboot 2 Header (GRUB2 UEFI / BIOS multiboot2 + 1024x768x32 GOP Framebuffer) */
.align 8
mb2_header_start:
    .long 0xE85250D6                                  /* magic */
    .long 0                                           /* arch: i386/x86 */
    .long mb2_header_end - mb2_header_start           /* length */
    .long -(0xE85250D6 + 0 + (mb2_header_end - mb2_header_start))

    /* Framebuffer request tag (type 5, optional flag=1): Native Full-HD 1920x1080x32 for UEFI GOP */
    .align 8
    .short 5
    .short 1
    .long 20
    .long 1920
    .long 1080
    .long 32

    /* End tag (8-byte aligned) */
    .align 8
    .short 0
    .short 0
    .long 8
mb2_header_end:

/* Native 64-bit UEFI Boot Handoff Anchor ("LLMEFI64") */
    .align 16
    .long 0x454D4C4C                                  /* "LLME" */
    .long 0x34364946                                  /* "FI64" */
    .quad _start_uefi64

.section .text.boot, "ax"
.code32
.global _start
.global boot_pml4
.global boot_pdpt
.global boot_pd0
.extern kernel_main
.extern __init_array_start
.extern __init_array_end

_start:
    cli
    cld

    /* Preserve Multiboot magic (EAX) and info struct physical pointer (EBX) */
    movl %eax, %ebp
    movl %ebx, %esi

    /* Temporary 32-bit boot stack */
    movl $boot_stack_top, %esp

    /* Clear page tables: PML4 (4K) + PDPT (4K) + 64 * PD (256K) = 264 KiB */
    movl $boot_pml4, %edi
    xorl %eax, %eax
    movl $((4096 + 4096 + 64 * 4096) / 4), %ecx
    rep stosl

    /* Link PML4[0] -> PDPT */
    movl $boot_pdpt, %eax
    orl  $0x03, %eax               /* Present | Writable */
    movl %eax, boot_pml4

    /* Link PDPT[0..63] -> boot_pd[0..63] (covers 0 .. 64 GiB physical RAM & 64-bit PCIe BARs!) */
    movl $boot_pd0, %eax
    orl  $0x03, %eax
    movl $boot_pdpt, %edi
    movl $64, %ecx
0:
    movl %eax, (%edi)
    movl $0, 4(%edi)
    addl $4096, %eax
    addl $8, %edi
    decl %ecx
    jnz  0b

    /* Fill 32768 x 2 MiB HugePage entries (64 GiB identity map!) */
    movl $boot_pd0, %edi
    movl $0x00000083, %eax         /* Present | Writable | PS (2 MiB HugePage) */
    xorl %edx, %edx
    movl $32768, %ecx
1:
    movl %eax, (%edi)
    movl %edx, 4(%edi)
    addl $0x00200000, %eax
    adcl $0, %edx
    addl $8, %edi
    decl %ecx
    jnz  1b

    /* Mark IOAPIC (0xFEC00000, idx 2038) & LAPIC (0xFEE00000, idx 2039) Uncacheable (PCD|PWT) */
    movl $boot_pd0, %edi
    orl  $0x18, 2038*8(%edi)
    orl  $0x18, 2039*8(%edi)

    /* Load PML4 into CR3 */
    movl $boot_pml4, %eax
    movl %eax, %cr3

    /* Enable PAE (bit 5) and PGE (bit 7) in CR4 */
    movl %cr4, %eax
    orl  $((1 << 5) | (1 << 7)), %eax
    movl %eax, %cr4

    /* Enable Long Mode (LME, bit 8) + Hardware NX (NXE, bit 11 if CPUID.80000001H:EDX[20]) in IA32_EFER */
    xorl %edi, %edi
    movl $0x80000000, %eax
    cpuid
    cmpl $0x80000001, %eax
    jb   2f
    movl $0x80000001, %eax
    cpuid
    testl $(1 << 20), %edx
    jz   2f
    movl $(1 << 11), %edi
2:
    movl $0xC0000080, %ecx
    rdmsr
    orl  $(1 << 8), %eax
    orl  %edi, %eax
    wrmsr

    /* Enable Paging (PG, bit 31) + Protected Mode (PE, bit 0) in CR0 */
    movl %cr0, %eax
    orl  $0x80000001, %eax
    movl %eax, %cr0

    /* Load 64-bit GDT and far-jump into 64-bit Long Mode */
    lgdt gdt64_ptr
    ljmp $0x08, $long_mode_entry

.code64
.global _start_uefi64
_start_uefi64:
    /* Called directly from 64-bit BOOTX64.EFI after ExitBootServices()!
     * %rdi = 0x36D76289 (MB2 magic), %rsi = physical pointer to MB2 handoff table */
    cli
    cld
    movq %rdi, %r12
    movq %rsi, %r13
    movq $boot_stack_top, %rsp
    andq $-16, %rsp

    /* Build 64-GiB 2-MiB HugePage Tables (boot_pml4 / boot_pdpt / boot_pd0) */
    leaq boot_pml4(%rip), %rdi
    xorl %eax, %eax
    movl $((4096 + 4096 + 64 * 4096) / 8), %ecx
    rep stosq

    leaq boot_pdpt(%rip), %rax
    orq  $0x03, %rax
    movq %rax, boot_pml4(%rip)

    leaq boot_pd0(%rip), %rax
    orq  $0x03, %rax
    leaq boot_pdpt(%rip), %rdi
    movl $64, %ecx
.uefi_pdpt_lp:
    movq %rax, (%rdi)
    addq $4096, %rax
    addq $8, %rdi
    decl %ecx
    jnz  .uefi_pdpt_lp

    leaq boot_pd0(%rip), %rdi
    movq $0x00000083, %rax
    movl $32768, %ecx
.uefi_pd_lp:
    movq %rax, (%rdi)
    addq $0x00200000, %rax
    addq $8, %rdi
    decl %ecx
    jnz  .uefi_pd_lp

    /* Mark IOAPIC (2038) & LAPIC (2039) Uncacheable */
    leaq boot_pd0(%rip), %rdi
    orq  $0x18, 2038*8(%rdi)
    orq  $0x18, 2039*8(%rdi)

    /* Enable PAE + PGE in CR4 and NXE (if supported) in IA32_EFER */
    movq %cr4, %rax
    orq  $((1 << 5) | (1 << 7)), %rax
    movq %rax, %cr4

    movl $0x80000001, %eax
    cpuid
    testl $(1 << 20), %edx
    jz   .uefi_no_nx
    movl $0xC0000080, %ecx
    rdmsr
    orl  $(1 << 11), %eax
    wrmsr
.uefi_no_nx:
    leaq boot_pml4(%rip), %rax
    movq %rax, %cr3

    lgdt gdt64_ptr(%rip)
    pushq $0x08
    leaq .uefi_cs_ready(%rip), %rax
    pushq %rax
    lretq

.uefi_cs_ready:
    movl %r12d, %ebp
    movq %r13,  %rsi
    jmp  .common_64_init

long_mode_entry:
    /* Zero-extend 32-bit Multiboot1/2 physical pointers */
    movl %ebp, %r12d
    movl %esi, %r13d

.common_64_init:
    movw $0x10, %ax
    movw %ax, %ds
    movw %ax, %es
    movw %ax, %ss
    xorw %ax, %ax
    movw %ax, %fs
    movw %ax, %gs

    movq $boot_stack_top, %rsp
    andq $-16, %rsp

    /* --- Unlock x87 FPU + SSE/SSE2 in Ring 0 --- */
    movq %cr0, %rax
    andq $~(1 << 2), %rax
    orq  $((1 << 1) | (1 << 5)), %rax
    movq %rax, %cr0

    movq %cr4, %rax
    orq  $((1 << 9) | (1 << 10)), %rax
    movq %rax, %cr4
    fninit

    /* --- Check CPUID for XSAVE + AVX and unlock 256-bit YMM registers --- */
    movl $1, %eax
    cpuid
    movl %ecx, %eax
    andl $((1 << 26) | (1 << 28)), %eax
    cmpl $((1 << 26) | (1 << 28)), %eax
    jne  .no_avx_unlock

    movq %cr4, %rax
    orq  $(1 << 18), %rax
    movq %rax, %cr4

    xorl %ecx, %ecx
    xgetbv
    orl  $0x07, %eax
    xsetbv

.no_avx_unlock:
    /* Program IA32_PAT MSR (0x277): set PA4 (EDX[7:0]) = 0x01 (Write-Combining WC) */
    movl $0x00000277, %ecx
    rdmsr
    andl $0xFFFFFF00, %edx
    orl  $0x00000001, %edx
    wrmsr

    /* Run Freestanding C++20 global constructors (.init_array) */
    leaq __init_array_start(%rip), %rbx
    leaq __init_array_end(%rip), %r14
.init_loop:
    cmpq %r14, %rbx
    jae  .init_done
    movq (%rbx), %rax
    call *%rax
    addq $8, %rbx
    jmp  .init_loop
.init_done:

    movq %r12, %rdi
    movq %r13, %rsi
    call kernel_main

.halt_forever:
    cli
    hlt
    jmp .halt_forever

/* 64-bit GDT */
.section .rodata
.align 16
gdt64:
    .quad 0x0000000000000000       /* 0x00: Null */
    .quad 0x00AF9A000000FFFF       /* 0x08: 64-bit Ring-0 Code */
    .quad 0x00CF92000000FFFF       /* 0x10: 64-bit Ring-0 Data */
gdt64_end:

.global gdt64_ptr
gdt64_ptr:
    .word gdt64_end - gdt64 - 1
    .quad gdt64

/* Page Tables (264 KiB for 64 GiB HugePages) & 64 KiB BSP Kernel Stack */
.section .bss
.align 4096
boot_pml4:
    .skip 4096
boot_pdpt:
    .skip 4096
boot_pd0:
    .skip 262144

.align 64
boot_stack_bottom:
    .skip 262144
boot_stack_top:
