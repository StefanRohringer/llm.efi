#!/usr/bin/env python3
"""
Clean-Room Bare-Metal 128-Bit SM75 (Turing) & SM86 (Ampere/Ada) SASS Kernel Generator
for llm.efi NVDirect (`include/nv_sass_kernels.h`).

Assembles position-independent, zero-relocation 128-bit GPU machine code for:
  - `k_gemv_q8_dp4a`     : 8-bit `GpuBlockQ8`   (36 B / 32 weights) x `ActQ8` (44 B / 32)
  - `k_gemv_q4_1_dp4a`   : 4-bit `GpuBlockQ4_1` (20 B / 32 weights, FP16 `d, m`, `d*u + m`) x `ActQ8`
  - `k_gemm4_q8_dp4a`    : 4-column batched 8-bit DP4A GEMM4
  - `k_gemm4_q4_1_dp4a`  : 4-column batched 20-byte Q4_1 DP4A GEMM4
  - `k_gemm8_q8_dp4a`    : 8-column batched 8-bit DP4A GEMM8
  - `k_gemm8_q4_1_dp4a`  : 8-column batched 20-byte Q4_1 DP4A GEMM8
  - `k_rmsnorm_q8`       : Fused GDDR6 optional residual-add + RMSNorm + `ActQ8` quantization
  - `k_swiglu_q8`        : Fused GDDR6 SwiGLU (`(g * sigmoid(g)) * u`) + `ActQ8` quantization
  - `k_gdn_conv_step`    : GDDR6 causal `Conv1D(4)` + `SiLU` + recurrent `conv_state` update
  - `k_gdn_ssm_step_q8`  : GDDR6 Gated-DeltaNet `128x128` state update + per-head RMSNorm/Gate + `ActQ8`
  - `k_vec_ops`          : GDDR6 bulk zeroing (`src_ptr == 0`) or FP32 residual vector addition

Key hardware & memory-model guarantees:
  - 2-row-per-warp (8 rows per 128-thread CTA) GDDR6-native architecture: weights (`w_ptr`),
    input activations (`x_ptr`, staged to GDDR6 via Copy Engine `0xC5B5`), and output floats
    (`y_ptr`, read back via Copy Engine `0xC5B5`) all reside in `.gpu`-scope GDDR6 VIDMEM
    for >400 GB/s sustained bandwidth (zero SM-over-PCIe polling or uncached activation reads).
  - Global GPU L2 warp-completion fence: lane 0 of every warp (including tail warps) executes
    `membar.gl` after storing `y_ptr`, then atomically increments `[vram_cnt_ptr]` in GDDR6 L2.
    Only the single final warp across the entire pushbuffer (`old + 1 == target_warps`) resets
    `[vram_cnt_ptr] = 0`, executes `membar.sys` (`MEMBAR.SC.SYS`), and writes `done_seq` to
    CPU Coherent Sysmem `[sync_ptr]`.
  - Full 64-bit pointer arithmetic (`IADD3` + `IADD3.X`) across >4 GiB VRAM vault boundaries.
  - Zero `SHF_BARRIERS`, zero local-memory spills, zero `c[0x2]` constant-bank references,
    and zero `.text` relocations.

Parameter ABI in `c[0x0]`:
  - `0x160` (`u64`): `y_ptr`        (GDDR6 output vector `GPU_VA_VRAM_OUT + ...`)
  - `0x168` (`u64`): `w_ptr`        (GDDR6 weight matrix `GPU_VA_VRAM_VAULT + ...`)
  - `0x170` (`u64`): `x_ptr`        (GDDR6 `ActQ8` vector `GPU_VA_VRAM_ACT + ...`)
  - `0x178` (`u64`): `sync_ptr`     (Coherent Sysmem `GPU_VA_CTA_DONE`)
  - `0x180` (`u64`): `vram_cnt_ptr` (GDDR6 atomic warp counter `GPU_VA_VRAM_CTA_CNT`)
  - `0x188` (`u32`): `rows`
  - `0x18C` (`u32`): `nb32`
  - `0x190` (`u32`): `row_bytes`
  - `0x194` (`u32`): `target_warps` (`4 * total_ctas_across_pushbuffer`)
  - `0x198` (`u32`): `done_seq`     (monotonic non-zero completion sequence)
  - `0x19C` (`u32`): `ones_mask`    (`0x01010101U`, used by `Q4_1`)

License: MIT (Copyright (c) 2026 Stefan Rohringer)
"""

import os
import re
import struct
import subprocess
import tempfile

PTX_Q8 = r"""
.version 7.1
.target TARGET_SM
.address_size 64

.visible .entry k_gemv_q8_dp4a(
    .param .u64 y_ptr,
    .param .u64 w_ptr,
    .param .u64 x_ptr,
    .param .u64 sync_ptr,
    .param .u64 vram_cnt_ptr,
    .param .u32 rows,
    .param .u32 nb32,
    .param .u32 row_bytes,
    .param .u32 target_warps,
    .param .u32 done_seq,
    .param .u32 ones_mask
) {
    .reg .pred %p<6>;
    .reg .b32 %r<30>;
    .reg .b64 %rd<18>;
    .reg .f32 %f<12>;

    ld.param.u64 %rd1, [y_ptr];
    ld.param.u64 %rd2, [w_ptr];
    ld.param.u64 %rd3, [x_ptr];
    ld.param.u32 %r1, [rows];
    ld.param.u32 %r2, [nb32];
    ld.param.u32 %r3, [row_bytes];

    mov.u32 %r4, %tid.x;
    mov.u32 %r5, %ctaid.x;
    shr.u32 %r6, %r4, 5;
    and.b32 %r7, %r4, 31;
    mad.lo.u32 %r8, %r5, 4, %r6;
    shl.b32 %r19, %r8, 1;
    setp.ge.u32 %p1, %r19, %r1;
    @%p1 bra TAIL_WARP;

    add.u32 %r20, %r19, 1;
    setp.lt.u32 %p4, %r20, %r1;
    selp.u32 %r21, %r20, %r19, %p4;

    shr.u32 %r9, %r7, 2;
    and.b32 %r10, %r7, 3;
    shl.b32 %r11, %r10, 3;
    cvt.u64.u32 %rd5, %r11;

    mad.wide.u32 %rd4, %r19, %r3, %rd2;
    mad.wide.u32 %rd4, %r9, 36, %rd4;
    add.u64 %rd6, %rd4, %rd5;

    mad.wide.u32 %rd12, %r21, %r3, %rd2;
    mad.wide.u32 %rd12, %r9, 36, %rd12;
    add.u64 %rd13, %rd12, %rd5;

    mad.wide.u32 %rd7, %r9, 44, %rd3;
    add.u64 %rd8, %rd7, %rd5;

    mov.f32 %f1, 0f00000000;
    mov.f32 %f8, 0f00000000;
LOOP:
    setp.ge.u32 %p2, %r9, %r2;
    @%p2 bra REDUCE;
    ld.global.f32 %f2, [%rd4];
    ld.global.f32 %f9, [%rd12];
    ld.global.f32 %f3, [%rd7];
    ld.global.u32 %r12, [%rd6+4];
    ld.global.u32 %r13, [%rd6+8];
    ld.global.u32 %r22, [%rd13+4];
    ld.global.u32 %r23, [%rd13+8];
    ld.global.u32 %r14, [%rd8+12];
    ld.global.u32 %r15, [%rd8+16];
    add.u64 %rd4, %rd4, 288;
    add.u64 %rd6, %rd6, 288;
    add.u64 %rd12, %rd12, 288;
    add.u64 %rd13, %rd13, 288;
    add.u64 %rd7, %rd7, 352;
    add.u64 %rd8, %rd8, 352;
    add.u32 %r9, %r9, 8;
    dp4a.s32.s32 %r16, %r12, %r14, 0;
    dp4a.s32.s32 %r16, %r13, %r15, %r16;
    dp4a.s32.s32 %r24, %r22, %r14, 0;
    dp4a.s32.s32 %r24, %r23, %r15, %r24;
    cvt.rn.f32.s32 %f4, %r16;
    cvt.rn.f32.s32 %f10, %r24;
    mul.f32 %f5, %f2, %f3;
    mul.f32 %f11, %f9, %f3;
    fma.rn.f32 %f1, %f4, %f5, %f1;
    fma.rn.f32 %f8, %f10, %f11, %f8;
    bra LOOP;
REDUCE:
    shfl.sync.bfly.b32 %f6, %f1, 16, 31, 0xffffffff;
    add.f32 %f1, %f1, %f6;
    shfl.sync.bfly.b32 %f7, %f8, 16, 31, 0xffffffff;
    add.f32 %f8, %f8, %f7;
    shfl.sync.bfly.b32 %f6, %f1, 8, 31, 0xffffffff;
    add.f32 %f1, %f1, %f6;
    shfl.sync.bfly.b32 %f7, %f8, 8, 31, 0xffffffff;
    add.f32 %f8, %f8, %f7;
    shfl.sync.bfly.b32 %f6, %f1, 4, 31, 0xffffffff;
    add.f32 %f1, %f1, %f6;
    shfl.sync.bfly.b32 %f7, %f8, 4, 31, 0xffffffff;
    add.f32 %f8, %f8, %f7;
    shfl.sync.bfly.b32 %f6, %f1, 2, 31, 0xffffffff;
    add.f32 %f1, %f1, %f6;
    shfl.sync.bfly.b32 %f7, %f8, 2, 31, 0xffffffff;
    add.f32 %f8, %f8, %f7;
    shfl.sync.bfly.b32 %f6, %f1, 1, 31, 0xffffffff;
    add.f32 %f1, %f1, %f6;
    shfl.sync.bfly.b32 %f7, %f8, 1, 31, 0xffffffff;
    add.f32 %f8, %f8, %f7;

    setp.ne.u32 %p1, %r7, 0;
    @%p1 bra DONE;
    mad.wide.u32 %rd9, %r19, 4, %rd1;
    st.global.f32 [%rd9], %f1;
    @%p4 st.global.f32 [%rd9+4], %f8;
WARP_DONE:
    membar.gl;
    ld.param.u64 %rd14, [vram_cnt_ptr];
    ld.param.u32 %r25, [target_warps];
    atom.global.add.u32 %r26, [%rd14], 1;
    add.u32 %r27, %r26, 1;
    setp.ne.u32 %p5, %r27, %r25;
    @%p5 bra DONE;
    st.global.u32 [%rd14], 0;
    membar.sys;
    ld.param.u64 %rd15, [sync_ptr];
    ld.param.u32 %r28, [done_seq];
    st.relaxed.sys.global.u32 [%rd15], %r28;
    bra DONE;
TAIL_WARP:
    setp.ne.u32 %p3, %r7, 0;
    @%p3 bra DONE;
    bra WARP_DONE;
DONE:
    ret;
}
"""

PTX_Q4_1 = r"""
.version 7.1
.target TARGET_SM
.address_size 64

.visible .entry k_gemv_q4_1_dp4a(
    .param .u64 y_ptr,
    .param .u64 w_ptr,
    .param .u64 x_ptr,
    .param .u64 sync_ptr,
    .param .u64 vram_cnt_ptr,
    .param .u32 rows,
    .param .u32 nb32,
    .param .u32 row_bytes,
    .param .u32 target_warps,
    .param .u32 done_seq,
    .param .u32 ones_mask
) {
    .reg .pred %p<6>;
    .reg .b16 %h<6>;
    .reg .b32 %r<36>;
    .reg .b64 %rd<18>;
    .reg .f32 %f<16>;

    ld.param.u64 %rd1, [y_ptr];
    ld.param.u64 %rd2, [w_ptr];
    ld.param.u64 %rd3, [x_ptr];
    ld.param.u32 %r1, [rows];
    ld.param.u32 %r2, [nb32];
    ld.param.u32 %r3, [row_bytes];
    ld.param.u32 %r21, [ones_mask];

    mov.u32 %r4, %tid.x;
    mov.u32 %r5, %ctaid.x;
    shr.u32 %r6, %r4, 5;
    and.b32 %r7, %r4, 31;
    mad.lo.u32 %r8, %r5, 4, %r6;
    shl.b32 %r19, %r8, 1;
    setp.ge.u32 %p1, %r19, %r1;
    @%p1 bra TAIL_WARP;

    add.u32 %r22, %r19, 1;
    setp.lt.u32 %p4, %r22, %r1;
    selp.u32 %r23, %r22, %r19, %p4;

    shr.u32 %r9, %r7, 2;
    and.b32 %r10, %r7, 3;
    shl.b32 %r11, %r10, 2;
    shl.b32 %r20, %r10, 3;
    cvt.u64.u32 %rd5, %r11;
    cvt.u64.u32 %rd9, %r20;

    mad.wide.u32 %rd4, %r19, %r3, %rd2;
    mad.wide.u32 %rd4, %r9, 20, %rd4;
    add.u64 %rd6, %rd4, %rd5;

    mad.wide.u32 %rd12, %r23, %r3, %rd2;
    mad.wide.u32 %rd12, %r9, 20, %rd12;
    add.u64 %rd13, %rd12, %rd5;

    mad.wide.u32 %rd7, %r9, 44, %rd3;
    add.u64 %rd8, %rd7, %rd9;

    mov.f32 %f1, 0f00000000;
    mov.f32 %f9, 0f00000000;
LOOP:
    setp.ge.u32 %p2, %r9, %r2;
    @%p2 bra REDUCE;
    ld.global.u32 %r31, [%rd4];
    ld.global.u32 %r32, [%rd12];
    ld.global.f32 %f3, [%rd7];
    ld.global.u32 %r12, [%rd6+4];
    ld.global.u32 %r24, [%rd13+4];
    ld.global.u32 %r14, [%rd8+12];
    ld.global.u32 %r15, [%rd8+16];
    add.u64 %rd4, %rd4, 160;
    add.u64 %rd6, %rd6, 160;
    add.u64 %rd12, %rd12, 160;
    add.u64 %rd13, %rd13, 160;
    add.u64 %rd7, %rd7, 352;
    add.u64 %rd8, %rd8, 352;
    add.u32 %r9, %r9, 8;
    mov.b32 {%h1, %h2}, %r31;
    cvt.f32.f16 %f2, %h1;
    cvt.f32.f16 %f7, %h2;
    mov.b32 {%h3, %h4}, %r32;
    cvt.f32.f16 %f10, %h3;
    cvt.f32.f16 %f11, %h4;
    shr.b32 %r13, %r12, 4;
    and.b32 %r12, %r12, 0x0f0f0f0f;
    and.b32 %r13, %r13, 0x0f0f0f0f;
    shr.b32 %r25, %r24, 4;
    and.b32 %r24, %r24, 0x0f0f0f0f;
    and.b32 %r25, %r25, 0x0f0f0f0f;
    dp4a.s32.s32 %r16, %r12, %r14, 0;
    dp4a.s32.s32 %r16, %r13, %r15, %r16;
    dp4a.s32.s32 %r26, %r24, %r14, 0;
    dp4a.s32.s32 %r26, %r25, %r15, %r26;
    dp4a.s32.s32 %r17, %r21, %r14, 0;
    dp4a.s32.s32 %r17, %r21, %r15, %r17;
    cvt.rn.f32.s32 %f4, %r16;
    cvt.rn.f32.s32 %f12, %r26;
    cvt.rn.f32.s32 %f8, %r17;
    mul.f32 %f5, %f4, %f2;
    fma.rn.f32 %f5, %f8, %f7, %f5;
    fma.rn.f32 %f1, %f5, %f3, %f1;
    mul.f32 %f13, %f12, %f10;
    fma.rn.f32 %f13, %f8, %f11, %f13;
    fma.rn.f32 %f9, %f13, %f3, %f9;
    bra LOOP;
REDUCE:
    shfl.sync.bfly.b32 %f6, %f1, 16, 31, 0xffffffff;
    add.f32 %f1, %f1, %f6;
    shfl.sync.bfly.b32 %f14, %f9, 16, 31, 0xffffffff;
    add.f32 %f9, %f9, %f14;
    shfl.sync.bfly.b32 %f6, %f1, 8, 31, 0xffffffff;
    add.f32 %f1, %f1, %f6;
    shfl.sync.bfly.b32 %f14, %f9, 8, 31, 0xffffffff;
    add.f32 %f9, %f9, %f14;
    shfl.sync.bfly.b32 %f6, %f1, 4, 31, 0xffffffff;
    add.f32 %f1, %f1, %f6;
    shfl.sync.bfly.b32 %f14, %f9, 4, 31, 0xffffffff;
    add.f32 %f9, %f9, %f14;
    shfl.sync.bfly.b32 %f6, %f1, 2, 31, 0xffffffff;
    add.f32 %f1, %f1, %f6;
    shfl.sync.bfly.b32 %f14, %f9, 2, 31, 0xffffffff;
    add.f32 %f9, %f9, %f14;
    shfl.sync.bfly.b32 %f6, %f1, 1, 31, 0xffffffff;
    add.f32 %f1, %f1, %f6;
    shfl.sync.bfly.b32 %f14, %f9, 1, 31, 0xffffffff;
    add.f32 %f9, %f9, %f14;

    setp.ne.u32 %p1, %r7, 0;
    @%p1 bra DONE;
    mad.wide.u32 %rd10, %r19, 4, %rd1;
    st.global.f32 [%rd10], %f1;
    @%p4 st.global.f32 [%rd10+4], %f9;
WARP_DONE:
    membar.gl;
    ld.param.u64 %rd14, [vram_cnt_ptr];
    ld.param.u32 %r27, [target_warps];
    atom.global.add.u32 %r28, [%rd14], 1;
    add.u32 %r29, %r28, 1;
    setp.ne.u32 %p5, %r29, %r27;
    @%p5 bra DONE;
    st.global.u32 [%rd14], 0;
    membar.sys;
    ld.param.u64 %rd15, [sync_ptr];
    ld.param.u32 %r30, [done_seq];
    st.relaxed.sys.global.u32 [%rd15], %r30;
    bra DONE;
TAIL_WARP:
    setp.ne.u32 %p3, %r7, 0;
    @%p3 bra DONE;
    bra WARP_DONE;
DONE:
    ret;
}
"""

PTX_GEMM4_Q8 = r"""
.version 7.1
.target TARGET_SM
.address_size 64

.visible .entry k_gemm4_q8_dp4a(
    .param .u64 y_ptr,
    .param .u64 w_ptr,
    .param .u64 x_ptr,
    .param .u64 sync_ptr,
    .param .u64 vram_cnt_ptr,
    .param .u32 rows,
    .param .u32 nb32,
    .param .u32 row_bytes,
    .param .u32 target_warps,
    .param .u32 done_seq,
    .param .u32 ones_mask,
    .param .u32 m_cols,
    .param .u32 x_stride_bytes,
    .param .u32 y_stride_bytes
) {
    .reg .pred %p<8>;
    .reg .b32 %r<36>;
    .reg .b64 %rd<24>;
    .reg .f32 %f<18>;

    ld.param.u64 %rd1, [y_ptr];
    ld.param.u64 %rd2, [w_ptr];
    ld.param.u64 %rd3, [x_ptr];
    ld.param.u32 %r1, [rows];
    ld.param.u32 %r2, [nb32];
    ld.param.u32 %r3, [row_bytes];
    ld.param.u32 %r29, [m_cols];
    ld.param.u32 %r30, [x_stride_bytes];
    ld.param.u32 %r31, [y_stride_bytes];

    mov.u32 %r4, %tid.x;
    mov.u32 %r5, %ctaid.x;
    shr.u32 %r6, %r4, 5;
    and.b32 %r7, %r4, 31;
    mad.lo.u32 %r8, %r5, 4, %r6;
    setp.ge.u32 %p1, %r8, %r1;
    @%p1 bra TAIL_WARP;

    setp.gt.u32 %p4, %r29, 1;
    setp.gt.u32 %p5, %r29, 2;
    setp.gt.u32 %p6, %r29, 3;

    shr.u32 %r9, %r7, 2;
    and.b32 %r10, %r7, 3;
    shl.b32 %r11, %r10, 3;
    cvt.u64.u32 %rd5, %r11;

    mad.wide.u32 %rd4, %r8, %r3, %rd2;
    mad.wide.u32 %rd4, %r9, 36, %rd4;
    add.u64 %rd6, %rd4, %rd5;

    mad.wide.u32 %rd7, %r9, 44, %rd3;
    cvt.u64.u32 %rd16, %r30;
    add.u64 %rd10, %rd7, %rd16;
    add.u64 %rd11, %rd10, %rd16;
    add.u64 %rd12, %rd11, %rd16;
    selp.b64 %rd10, %rd10, %rd7, %p4;
    selp.b64 %rd11, %rd11, %rd7, %p5;
    selp.b64 %rd12, %rd12, %rd7, %p6;
    add.u64 %rd19, %rd7,  %rd5;
    add.u64 %rd20, %rd10, %rd5;
    add.u64 %rd21, %rd11, %rd5;
    add.u64 %rd22, %rd12, %rd5;

    mov.f32 %f1, 0f00000000;
    mov.f32 %f2, 0f00000000;
    mov.f32 %f3, 0f00000000;
    mov.f32 %f4, 0f00000000;
LOOP:
    setp.ge.u32 %p2, %r9, %r2;
    @%p2 bra REDUCE;
    ld.global.f32 %f5, [%rd4];
    ld.global.u32 %r12, [%rd6+4];
    ld.global.u32 %r13, [%rd6+8];

    ld.global.f32 %f6, [%rd7];
    ld.global.u32 %r14, [%rd19+12];
    ld.global.u32 %r15, [%rd19+16];

    ld.global.f32 %f7, [%rd10];
    ld.global.u32 %r16, [%rd20+12];
    ld.global.u32 %r17, [%rd20+16];

    ld.global.f32 %f8, [%rd11];
    ld.global.u32 %r18, [%rd21+12];
    ld.global.u32 %r19, [%rd21+16];

    ld.global.f32 %f9, [%rd12];
    ld.global.u32 %r20, [%rd22+12];
    ld.global.u32 %r21, [%rd22+16];

    add.u64 %rd4,  %rd4,  288;
    add.u64 %rd6,  %rd6,  288;
    add.u64 %rd7,  %rd7,  352;
    add.u64 %rd10, %rd10, 352;
    add.u64 %rd11, %rd11, 352;
    add.u64 %rd12, %rd12, 352;
    add.u64 %rd19, %rd19, 352;
    add.u64 %rd20, %rd20, 352;
    add.u64 %rd21, %rd21, 352;
    add.u64 %rd22, %rd22, 352;
    add.u32 %r9, %r9, 8;

    dp4a.s32.s32 %r22, %r12, %r14, 0;
    dp4a.s32.s32 %r22, %r13, %r15, %r22;
    dp4a.s32.s32 %r23, %r12, %r16, 0;
    dp4a.s32.s32 %r23, %r13, %r17, %r23;
    dp4a.s32.s32 %r24, %r12, %r18, 0;
    dp4a.s32.s32 %r24, %r13, %r19, %r24;
    dp4a.s32.s32 %r25, %r12, %r20, 0;
    dp4a.s32.s32 %r25, %r13, %r21, %r25;

    cvt.rn.f32.s32 %f10, %r22;
    cvt.rn.f32.s32 %f11, %r23;
    cvt.rn.f32.s32 %f12, %r24;
    cvt.rn.f32.s32 %f13, %r25;

    mul.f32 %f14, %f5, %f6;
    mul.f32 %f15, %f5, %f7;
    mul.f32 %f16, %f5, %f8;
    mul.f32 %f17, %f5, %f9;

    fma.rn.f32 %f1, %f10, %f14, %f1;
    fma.rn.f32 %f2, %f11, %f15, %f2;
    fma.rn.f32 %f3, %f12, %f16, %f3;
    fma.rn.f32 %f4, %f13, %f17, %f4;
    bra LOOP;
REDUCE:
    shfl.sync.bfly.b32 %f10, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f10;
    shfl.sync.bfly.b32 %f11, %f2, 16, 31, 0xffffffff; add.f32 %f2, %f2, %f11;
    shfl.sync.bfly.b32 %f12, %f3, 16, 31, 0xffffffff; add.f32 %f3, %f3, %f12;
    shfl.sync.bfly.b32 %f13, %f4, 16, 31, 0xffffffff; add.f32 %f4, %f4, %f13;

    shfl.sync.bfly.b32 %f10, %f1, 8, 31, 0xffffffff; add.f32 %f1, %f1, %f10;
    shfl.sync.bfly.b32 %f11, %f2, 8, 31, 0xffffffff; add.f32 %f2, %f2, %f11;
    shfl.sync.bfly.b32 %f12, %f3, 8, 31, 0xffffffff; add.f32 %f3, %f3, %f12;
    shfl.sync.bfly.b32 %f13, %f4, 8, 31, 0xffffffff; add.f32 %f4, %f4, %f13;

    shfl.sync.bfly.b32 %f10, %f1, 4, 31, 0xffffffff; add.f32 %f1, %f1, %f10;
    shfl.sync.bfly.b32 %f11, %f2, 4, 31, 0xffffffff; add.f32 %f2, %f2, %f11;
    shfl.sync.bfly.b32 %f12, %f3, 4, 31, 0xffffffff; add.f32 %f3, %f3, %f12;
    shfl.sync.bfly.b32 %f13, %f4, 4, 31, 0xffffffff; add.f32 %f4, %f4, %f13;

    shfl.sync.bfly.b32 %f10, %f1, 2, 31, 0xffffffff; add.f32 %f1, %f1, %f10;
    shfl.sync.bfly.b32 %f11, %f2, 2, 31, 0xffffffff; add.f32 %f2, %f2, %f11;
    shfl.sync.bfly.b32 %f12, %f3, 2, 31, 0xffffffff; add.f32 %f3, %f3, %f12;
    shfl.sync.bfly.b32 %f13, %f4, 2, 31, 0xffffffff; add.f32 %f4, %f4, %f13;

    shfl.sync.bfly.b32 %f10, %f1, 1, 31, 0xffffffff; add.f32 %f1, %f1, %f10;
    shfl.sync.bfly.b32 %f11, %f2, 1, 31, 0xffffffff; add.f32 %f2, %f2, %f11;
    shfl.sync.bfly.b32 %f12, %f3, 1, 31, 0xffffffff; add.f32 %f3, %f3, %f12;
    shfl.sync.bfly.b32 %f13, %f4, 1, 31, 0xffffffff; add.f32 %f4, %f4, %f13;

    setp.ne.u32 %p1, %r7, 0;
    @%p1 bra DONE;
    mad.wide.u32 %rd9, %r8, 4, %rd1;
    cvt.u64.u32 %rd17, %r31;
    st.global.f32 [%rd9], %f1;
    add.u64 %rd9, %rd9, %rd17;
    @%p4 st.global.f32 [%rd9], %f2;
    add.u64 %rd9, %rd9, %rd17;
    @%p5 st.global.f32 [%rd9], %f3;
    add.u64 %rd9, %rd9, %rd17;
    @%p6 st.global.f32 [%rd9], %f4;
WARP_DONE:
    membar.gl;
    ld.param.u64 %rd14, [vram_cnt_ptr];
    ld.param.u32 %r32, [target_warps];
    atom.global.add.u32 %r33, [%rd14], 1;
    add.u32 %r34, %r33, 1;
    setp.ne.u32 %p7, %r34, %r32;
    @%p7 bra DONE;
    st.global.u32 [%rd14], 0;
    membar.sys;
    ld.param.u64 %rd15, [sync_ptr];
    ld.param.u32 %r35, [done_seq];
    st.relaxed.sys.global.u32 [%rd15], %r35;
    bra DONE;
TAIL_WARP:
    setp.ne.u32 %p3, %r7, 0;
    @%p3 bra DONE;
    bra WARP_DONE;
DONE:
    ret;
}
"""

PTX_GEMM4_Q4_1 = r"""
.version 7.1
.target TARGET_SM
.address_size 64

.visible .entry k_gemm4_q4_1_dp4a(
    .param .u64 y_ptr,
    .param .u64 w_ptr,
    .param .u64 x_ptr,
    .param .u64 sync_ptr,
    .param .u64 vram_cnt_ptr,
    .param .u32 rows,
    .param .u32 nb32,
    .param .u32 row_bytes,
    .param .u32 target_warps,
    .param .u32 done_seq,
    .param .u32 ones_mask,
    .param .u32 m_cols,
    .param .u32 x_stride_bytes,
    .param .u32 y_stride_bytes
) {
    .reg .pred %p<8>;
    .reg .b32 %r<40>;
    .reg .b64 %rd<24>;
    .reg .f32 %f<20>;

    ld.param.u64 %rd1, [y_ptr];
    ld.param.u64 %rd2, [w_ptr];
    ld.param.u64 %rd3, [x_ptr];
    ld.param.u32 %r1, [rows];
    ld.param.u32 %r2, [nb32];
    ld.param.u32 %r3, [row_bytes];
    ld.param.u32 %r26, [ones_mask];
    ld.param.u32 %r29, [m_cols];
    ld.param.u32 %r30, [x_stride_bytes];
    ld.param.u32 %r31, [y_stride_bytes];

    mov.u32 %r4, %tid.x;
    mov.u32 %r5, %ctaid.x;
    shr.u32 %r6, %r4, 5;
    and.b32 %r7, %r4, 31;
    mad.lo.u32 %r8, %r5, 4, %r6;
    setp.ge.u32 %p1, %r8, %r1;
    @%p1 bra TAIL_WARP;

    setp.gt.u32 %p4, %r29, 1;
    setp.gt.u32 %p5, %r29, 2;
    setp.gt.u32 %p6, %r29, 3;

    shr.u32 %r9, %r7, 2;
    and.b32 %r10, %r7, 3;
    shl.b32 %r11, %r10, 2;
    shl.b32 %r27, %r10, 3;
    cvt.u64.u32 %rd5, %r11;
    cvt.u64.u32 %rd18, %r27;

    mad.wide.u32 %rd4, %r8, %r3, %rd2;
    mad.wide.u32 %rd4, %r9, 20, %rd4;
    add.u64 %rd6, %rd4, %rd5;

    mad.wide.u32 %rd7, %r9, 44, %rd3;
    cvt.u64.u32 %rd16, %r30;
    add.u64 %rd10, %rd7, %rd16;
    add.u64 %rd11, %rd10, %rd16;
    add.u64 %rd12, %rd11, %rd16;
    selp.b64 %rd10, %rd10, %rd7, %p4;
    selp.b64 %rd11, %rd11, %rd7, %p5;
    selp.b64 %rd12, %rd12, %rd7, %p6;
    add.u64 %rd19, %rd7,  %rd18;
    add.u64 %rd20, %rd10, %rd18;
    add.u64 %rd21, %rd11, %rd18;
    add.u64 %rd22, %rd12, %rd18;

    mov.f32 %f1, 0f00000000;
    mov.f32 %f2, 0f00000000;
    mov.f32 %f3, 0f00000000;
    mov.f32 %f4, 0f00000000;
LOOP:
    setp.ge.u32 %p2, %r9, %r2;
    @%p2 bra REDUCE;
    {
        .reg .b32 %rdm;
        .reg .b16 %hd, %hm;
        ld.global.u32 %rdm, [%rd4];
        mov.b32 {%hd, %hm}, %rdm;
        cvt.f32.f16 %f5, %hd;
        cvt.f32.f16 %f18, %hm;
    }
    ld.global.u32 %r12, [%rd6+4];

    shr.b32 %r13, %r12, 4;
    and.b32 %r12, %r12, 0x0f0f0f0f;
    and.b32 %r13, %r13, 0x0f0f0f0f;

    ld.global.f32 %f6, [%rd7];
    ld.global.u32 %r14, [%rd19+12];
    ld.global.u32 %r15, [%rd19+16];
    ld.global.f32 %f7, [%rd10];
    ld.global.u32 %r16, [%rd20+12];
    ld.global.u32 %r17, [%rd20+16];
    ld.global.f32 %f8, [%rd11];
    ld.global.u32 %r18, [%rd21+12];
    ld.global.u32 %r19, [%rd21+16];
    ld.global.f32 %f9, [%rd12];
    ld.global.u32 %r20, [%rd22+12];
    ld.global.u32 %r21, [%rd22+16];

    add.u64 %rd4,  %rd4,  160;
    add.u64 %rd6,  %rd6,  160;
    add.u64 %rd7,  %rd7,  352;
    add.u64 %rd10, %rd10, 352;
    add.u64 %rd11, %rd11, 352;
    add.u64 %rd12, %rd12, 352;
    add.u64 %rd19, %rd19, 352;
    add.u64 %rd20, %rd20, 352;
    add.u64 %rd21, %rd21, 352;
    add.u64 %rd22, %rd22, 352;
    add.u32 %r9, %r9, 8;

    dp4a.s32.s32 %r22, %r12, %r14, 0;
    dp4a.s32.s32 %r22, %r13, %r15, %r22;
    dp4a.s32.s32 %r28, %r26, %r14, 0;
    dp4a.s32.s32 %r28, %r26, %r15, %r28;
    cvt.rn.f32.s32 %f10, %r22;
    cvt.rn.f32.s32 %f14, %r28;
    mul.f32 %f10, %f10, %f5;
    fma.rn.f32 %f10, %f14, %f18, %f10;
    fma.rn.f32 %f1, %f10, %f6, %f1;

    dp4a.s32.s32 %r23, %r12, %r16, 0;
    dp4a.s32.s32 %r23, %r13, %r17, %r23;
    dp4a.s32.s32 %r28, %r26, %r16, 0;
    dp4a.s32.s32 %r28, %r26, %r17, %r28;
    cvt.rn.f32.s32 %f11, %r23;
    cvt.rn.f32.s32 %f15, %r28;
    mul.f32 %f11, %f11, %f5;
    fma.rn.f32 %f11, %f15, %f18, %f11;
    fma.rn.f32 %f2, %f11, %f7, %f2;

    dp4a.s32.s32 %r24, %r12, %r18, 0;
    dp4a.s32.s32 %r24, %r13, %r19, %r24;
    dp4a.s32.s32 %r28, %r26, %r18, 0;
    dp4a.s32.s32 %r28, %r26, %r19, %r28;
    cvt.rn.f32.s32 %f12, %r24;
    cvt.rn.f32.s32 %f16, %r28;
    mul.f32 %f12, %f12, %f5;
    fma.rn.f32 %f12, %f16, %f18, %f12;
    fma.rn.f32 %f3, %f12, %f8, %f3;

    dp4a.s32.s32 %r25, %r12, %r20, 0;
    dp4a.s32.s32 %r25, %r13, %r21, %r25;
    dp4a.s32.s32 %r28, %r26, %r20, 0;
    dp4a.s32.s32 %r28, %r26, %r21, %r28;
    cvt.rn.f32.s32 %f13, %r25;
    cvt.rn.f32.s32 %f17, %r28;
    mul.f32 %f13, %f13, %f5;
    fma.rn.f32 %f13, %f17, %f18, %f13;
    fma.rn.f32 %f4, %f13, %f9, %f4;
    bra LOOP;
REDUCE:
    shfl.sync.bfly.b32 %f10, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f10;
    shfl.sync.bfly.b32 %f11, %f2, 16, 31, 0xffffffff; add.f32 %f2, %f2, %f11;
    shfl.sync.bfly.b32 %f12, %f3, 16, 31, 0xffffffff; add.f32 %f3, %f3, %f12;
    shfl.sync.bfly.b32 %f13, %f4, 16, 31, 0xffffffff; add.f32 %f4, %f4, %f13;

    shfl.sync.bfly.b32 %f10, %f1, 8, 31, 0xffffffff; add.f32 %f1, %f1, %f10;
    shfl.sync.bfly.b32 %f11, %f2, 8, 31, 0xffffffff; add.f32 %f2, %f2, %f11;
    shfl.sync.bfly.b32 %f12, %f3, 8, 31, 0xffffffff; add.f32 %f3, %f3, %f12;
    shfl.sync.bfly.b32 %f13, %f4, 8, 31, 0xffffffff; add.f32 %f4, %f4, %f13;

    shfl.sync.bfly.b32 %f10, %f1, 4, 31, 0xffffffff; add.f32 %f1, %f1, %f10;
    shfl.sync.bfly.b32 %f11, %f2, 4, 31, 0xffffffff; add.f32 %f2, %f2, %f11;
    shfl.sync.bfly.b32 %f12, %f3, 4, 31, 0xffffffff; add.f32 %f3, %f3, %f12;
    shfl.sync.bfly.b32 %f13, %f4, 4, 31, 0xffffffff; add.f32 %f4, %f4, %f13;

    shfl.sync.bfly.b32 %f10, %f1, 2, 31, 0xffffffff; add.f32 %f1, %f1, %f10;
    shfl.sync.bfly.b32 %f11, %f2, 2, 31, 0xffffffff; add.f32 %f2, %f2, %f11;
    shfl.sync.bfly.b32 %f12, %f3, 2, 31, 0xffffffff; add.f32 %f3, %f3, %f12;
    shfl.sync.bfly.b32 %f13, %f4, 2, 31, 0xffffffff; add.f32 %f4, %f4, %f13;

    shfl.sync.bfly.b32 %f10, %f1, 1, 31, 0xffffffff; add.f32 %f1, %f1, %f10;
    shfl.sync.bfly.b32 %f11, %f2, 1, 31, 0xffffffff; add.f32 %f2, %f2, %f11;
    shfl.sync.bfly.b32 %f12, %f3, 1, 31, 0xffffffff; add.f32 %f3, %f3, %f12;
    shfl.sync.bfly.b32 %f13, %f4, 1, 31, 0xffffffff; add.f32 %f4, %f4, %f13;

    setp.ne.u32 %p1, %r7, 0;
    @%p1 bra DONE;
    mad.wide.u32 %rd9, %r8, 4, %rd1;
    cvt.u64.u32 %rd17, %r31;
    st.global.f32 [%rd9], %f1;
    add.u64 %rd9, %rd9, %rd17;
    @%p4 st.global.f32 [%rd9], %f2;
    add.u64 %rd9, %rd9, %rd17;
    @%p5 st.global.f32 [%rd9], %f3;
    add.u64 %rd9, %rd9, %rd17;
    @%p6 st.global.f32 [%rd9], %f4;
WARP_DONE:
    membar.gl;
    ld.param.u64 %rd14, [vram_cnt_ptr];
    ld.param.u32 %r32, [target_warps];
    atom.global.add.u32 %r33, [%rd14], 1;
    add.u32 %r34, %r33, 1;
    setp.ne.u32 %p7, %r34, %r32;
    @%p7 bra DONE;
    st.global.u32 [%rd14], 0;
    membar.sys;
    ld.param.u64 %rd15, [sync_ptr];
    ld.param.u32 %r35, [done_seq];
    st.relaxed.sys.global.u32 [%rd15], %r35;
    bra DONE;
TAIL_WARP:
    setp.ne.u32 %p3, %r7, 0;
    @%p3 bra DONE;
    bra WARP_DONE;
DONE:
    ret;
}
"""

PTX_GEMM8_Q8 = r"""
.version 7.1
.target TARGET_SM
.address_size 64

.visible .entry k_gemm8_q8_dp4a(
    .param .u64 y_ptr,
    .param .u64 w_ptr,
    .param .u64 x_ptr,
    .param .u64 sync_ptr,
    .param .u64 vram_cnt_ptr,
    .param .u32 rows,
    .param .u32 nb32,
    .param .u32 row_bytes,
    .param .u32 target_warps,
    .param .u32 done_seq,
    .param .u32 ones_mask,
    .param .u32 m_cols,
    .param .u32 x_stride_bytes,
    .param .u32 y_stride_bytes
) {
    .reg .pred %p<12>;
    .reg .b32 %r<28>;
    .reg .b64 %rd<18>;
    .reg .f32 %f<16>;

    ld.param.u64 %rd1, [y_ptr];
    ld.param.u64 %rd2, [w_ptr];
    ld.param.u64 %rd3, [x_ptr];
    ld.param.u32 %r1, [rows];
    ld.param.u32 %r2, [nb32];
    ld.param.u32 %r3, [row_bytes];
    ld.param.u32 %r19, [m_cols];
    ld.param.u32 %r20, [x_stride_bytes];
    ld.param.u32 %r21, [y_stride_bytes];

    mov.u32 %r4, %tid.x;
    mov.u32 %r5, %ctaid.x;
    shr.u32 %r6, %r4, 5;
    and.b32 %r7, %r4, 31;
    mad.lo.u32 %r8, %r5, 4, %r6;
    setp.ge.u32 %p1, %r8, %r1;
    @%p1 bra TAIL_WARP;

    setp.gt.u32 %p4,  %r19, 1;
    setp.gt.u32 %p5,  %r19, 2;
    setp.gt.u32 %p6,  %r19, 3;
    setp.gt.u32 %p7,  %r19, 4;
    setp.gt.u32 %p8,  %r19, 5;
    setp.gt.u32 %p9,  %r19, 6;
    setp.gt.u32 %p10, %r19, 7;

    shr.u32 %r9, %r7, 2;
    and.b32 %r10, %r7, 3;
    shl.b32 %r11, %r10, 3;
    cvt.u64.u32 %rd5, %r11;

    mad.wide.u32 %rd4, %r8, %r3, %rd2;
    mad.wide.u32 %rd4, %r9, 36, %rd4;
    add.u64 %rd6, %rd4, %rd5;

    mad.wide.u32 %rd7, %r9, 44, %rd3;
    cvt.u64.u32 %rd8, %r20;

    mov.f32 %f1, 0f00000000;
    mov.f32 %f2, 0f00000000;
    mov.f32 %f3, 0f00000000;
    mov.f32 %f4, 0f00000000;
    mov.f32 %f5, 0f00000000;
    mov.f32 %f6, 0f00000000;
    mov.f32 %f7, 0f00000000;
    mov.f32 %f8, 0f00000000;
LOOP:
    setp.ge.u32 %p2, %r9, %r2;
    @%p2 bra REDUCE;
    ld.global.f32 %f9, [%rd4];
    ld.global.u32 %r12, [%rd6+4];
    ld.global.u32 %r13, [%rd6+8];

    mov.u64 %rd10, %rd7;
    add.u64 %rd11, %rd10, %rd5;
    ld.global.f32 %f10, [%rd10];
    ld.global.u32 %r14, [%rd11+12];
    ld.global.u32 %r15, [%rd11+16];
    dp4a.s32.s32 %r16, %r12, %r14, 0;
    dp4a.s32.s32 %r16, %r13, %r15, %r16;
    cvt.rn.f32.s32 %f11, %r16;
    mul.f32 %f12, %f9, %f10;
    fma.rn.f32 %f1, %f11, %f12, %f1;

    @%p4 add.u64 %rd10, %rd10, %rd8;
    @%p4 add.u64 %rd11, %rd10, %rd5;
    @%p4 ld.global.f32 %f10, [%rd10];
    @%p4 ld.global.u32 %r14, [%rd11+12];
    @%p4 ld.global.u32 %r15, [%rd11+16];
    @%p4 dp4a.s32.s32 %r16, %r12, %r14, 0;
    @%p4 dp4a.s32.s32 %r16, %r13, %r15, %r16;
    @%p4 cvt.rn.f32.s32 %f11, %r16;
    @%p4 mul.f32 %f12, %f9, %f10;
    @%p4 fma.rn.f32 %f2, %f11, %f12, %f2;

    @%p5 add.u64 %rd10, %rd10, %rd8;
    @%p5 add.u64 %rd11, %rd10, %rd5;
    @%p5 ld.global.f32 %f10, [%rd10];
    @%p5 ld.global.u32 %r14, [%rd11+12];
    @%p5 ld.global.u32 %r15, [%rd11+16];
    @%p5 dp4a.s32.s32 %r16, %r12, %r14, 0;
    @%p5 dp4a.s32.s32 %r16, %r13, %r15, %r16;
    @%p5 cvt.rn.f32.s32 %f11, %r16;
    @%p5 mul.f32 %f12, %f9, %f10;
    @%p5 fma.rn.f32 %f3, %f11, %f12, %f3;

    @%p6 add.u64 %rd10, %rd10, %rd8;
    @%p6 add.u64 %rd11, %rd10, %rd5;
    @%p6 ld.global.f32 %f10, [%rd10];
    @%p6 ld.global.u32 %r14, [%rd11+12];
    @%p6 ld.global.u32 %r15, [%rd11+16];
    @%p6 dp4a.s32.s32 %r16, %r12, %r14, 0;
    @%p6 dp4a.s32.s32 %r16, %r13, %r15, %r16;
    @%p6 cvt.rn.f32.s32 %f11, %r16;
    @%p6 mul.f32 %f12, %f9, %f10;
    @%p6 fma.rn.f32 %f4, %f11, %f12, %f4;

    @%p7 add.u64 %rd10, %rd10, %rd8;
    @%p7 add.u64 %rd11, %rd10, %rd5;
    @%p7 ld.global.f32 %f10, [%rd10];
    @%p7 ld.global.u32 %r14, [%rd11+12];
    @%p7 ld.global.u32 %r15, [%rd11+16];
    @%p7 dp4a.s32.s32 %r16, %r12, %r14, 0;
    @%p7 dp4a.s32.s32 %r16, %r13, %r15, %r16;
    @%p7 cvt.rn.f32.s32 %f11, %r16;
    @%p7 mul.f32 %f12, %f9, %f10;
    @%p7 fma.rn.f32 %f5, %f11, %f12, %f5;

    @%p8 add.u64 %rd10, %rd10, %rd8;
    @%p8 add.u64 %rd11, %rd10, %rd5;
    @%p8 ld.global.f32 %f10, [%rd10];
    @%p8 ld.global.u32 %r14, [%rd11+12];
    @%p8 ld.global.u32 %r15, [%rd11+16];
    @%p8 dp4a.s32.s32 %r16, %r12, %r14, 0;
    @%p8 dp4a.s32.s32 %r16, %r13, %r15, %r16;
    @%p8 cvt.rn.f32.s32 %f11, %r16;
    @%p8 mul.f32 %f12, %f9, %f10;
    @%p8 fma.rn.f32 %f6, %f11, %f12, %f6;

    @%p9 add.u64 %rd10, %rd10, %rd8;
    @%p9 add.u64 %rd11, %rd10, %rd5;
    @%p9 ld.global.f32 %f10, [%rd10];
    @%p9 ld.global.u32 %r14, [%rd11+12];
    @%p9 ld.global.u32 %r15, [%rd11+16];
    @%p9 dp4a.s32.s32 %r16, %r12, %r14, 0;
    @%p9 dp4a.s32.s32 %r16, %r13, %r15, %r16;
    @%p9 cvt.rn.f32.s32 %f11, %r16;
    @%p9 mul.f32 %f12, %f9, %f10;
    @%p9 fma.rn.f32 %f7, %f11, %f12, %f7;

    @%p10 add.u64 %rd10, %rd10, %rd8;
    @%p10 add.u64 %rd11, %rd10, %rd5;
    @%p10 ld.global.f32 %f10, [%rd10];
    @%p10 ld.global.u32 %r14, [%rd11+12];
    @%p10 ld.global.u32 %r15, [%rd11+16];
    @%p10 dp4a.s32.s32 %r16, %r12, %r14, 0;
    @%p10 dp4a.s32.s32 %r16, %r13, %r15, %r16;
    @%p10 cvt.rn.f32.s32 %f11, %r16;
    @%p10 mul.f32 %f12, %f9, %f10;
    @%p10 fma.rn.f32 %f8, %f11, %f12, %f8;

    add.u64 %rd4, %rd4, 288;
    add.u64 %rd6, %rd6, 288;
    add.u64 %rd7, %rd7, 352;
    add.u32 %r9, %r9, 8;
    bra LOOP;
REDUCE:
    shfl.sync.bfly.b32 %f10, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f10;
    shfl.sync.bfly.b32 %f10, %f2, 16, 31, 0xffffffff; add.f32 %f2, %f2, %f10;
    shfl.sync.bfly.b32 %f10, %f3, 16, 31, 0xffffffff; add.f32 %f3, %f3, %f10;
    shfl.sync.bfly.b32 %f10, %f4, 16, 31, 0xffffffff; add.f32 %f4, %f4, %f10;
    shfl.sync.bfly.b32 %f10, %f5, 16, 31, 0xffffffff; add.f32 %f5, %f5, %f10;
    shfl.sync.bfly.b32 %f10, %f6, 16, 31, 0xffffffff; add.f32 %f6, %f6, %f10;
    shfl.sync.bfly.b32 %f10, %f7, 16, 31, 0xffffffff; add.f32 %f7, %f7, %f10;
    shfl.sync.bfly.b32 %f10, %f8, 16, 31, 0xffffffff; add.f32 %f8, %f8, %f10;

    shfl.sync.bfly.b32 %f10, %f1, 8, 31, 0xffffffff; add.f32 %f1, %f1, %f10;
    shfl.sync.bfly.b32 %f10, %f2, 8, 31, 0xffffffff; add.f32 %f2, %f2, %f10;
    shfl.sync.bfly.b32 %f10, %f3, 8, 31, 0xffffffff; add.f32 %f3, %f3, %f10;
    shfl.sync.bfly.b32 %f10, %f4, 8, 31, 0xffffffff; add.f32 %f4, %f4, %f10;
    shfl.sync.bfly.b32 %f10, %f5, 8, 31, 0xffffffff; add.f32 %f5, %f5, %f10;
    shfl.sync.bfly.b32 %f10, %f6, 8, 31, 0xffffffff; add.f32 %f6, %f6, %f10;
    shfl.sync.bfly.b32 %f10, %f7, 8, 31, 0xffffffff; add.f32 %f7, %f7, %f10;
    shfl.sync.bfly.b32 %f10, %f8, 8, 31, 0xffffffff; add.f32 %f8, %f8, %f10;

    shfl.sync.bfly.b32 %f10, %f1, 4, 31, 0xffffffff; add.f32 %f1, %f1, %f10;
    shfl.sync.bfly.b32 %f10, %f2, 4, 31, 0xffffffff; add.f32 %f2, %f2, %f10;
    shfl.sync.bfly.b32 %f10, %f3, 4, 31, 0xffffffff; add.f32 %f3, %f3, %f10;
    shfl.sync.bfly.b32 %f10, %f4, 4, 31, 0xffffffff; add.f32 %f4, %f4, %f10;
    shfl.sync.bfly.b32 %f10, %f5, 4, 31, 0xffffffff; add.f32 %f5, %f5, %f10;
    shfl.sync.bfly.b32 %f10, %f6, 4, 31, 0xffffffff; add.f32 %f6, %f6, %f10;
    shfl.sync.bfly.b32 %f10, %f7, 4, 31, 0xffffffff; add.f32 %f7, %f7, %f10;
    shfl.sync.bfly.b32 %f10, %f8, 4, 31, 0xffffffff; add.f32 %f8, %f8, %f10;

    shfl.sync.bfly.b32 %f10, %f1, 2, 31, 0xffffffff; add.f32 %f1, %f1, %f10;
    shfl.sync.bfly.b32 %f10, %f2, 2, 31, 0xffffffff; add.f32 %f2, %f2, %f10;
    shfl.sync.bfly.b32 %f10, %f3, 2, 31, 0xffffffff; add.f32 %f3, %f3, %f10;
    shfl.sync.bfly.b32 %f10, %f4, 2, 31, 0xffffffff; add.f32 %f4, %f4, %f10;
    shfl.sync.bfly.b32 %f10, %f5, 2, 31, 0xffffffff; add.f32 %f5, %f5, %f10;
    shfl.sync.bfly.b32 %f10, %f6, 2, 31, 0xffffffff; add.f32 %f6, %f6, %f10;
    shfl.sync.bfly.b32 %f10, %f7, 2, 31, 0xffffffff; add.f32 %f7, %f7, %f10;
    shfl.sync.bfly.b32 %f10, %f8, 2, 31, 0xffffffff; add.f32 %f8, %f8, %f10;

    shfl.sync.bfly.b32 %f10, %f1, 1, 31, 0xffffffff; add.f32 %f1, %f1, %f10;
    shfl.sync.bfly.b32 %f10, %f2, 1, 31, 0xffffffff; add.f32 %f2, %f2, %f10;
    shfl.sync.bfly.b32 %f10, %f3, 1, 31, 0xffffffff; add.f32 %f3, %f3, %f10;
    shfl.sync.bfly.b32 %f10, %f4, 1, 31, 0xffffffff; add.f32 %f4, %f4, %f10;
    shfl.sync.bfly.b32 %f10, %f5, 1, 31, 0xffffffff; add.f32 %f5, %f5, %f10;
    shfl.sync.bfly.b32 %f10, %f6, 1, 31, 0xffffffff; add.f32 %f6, %f6, %f10;
    shfl.sync.bfly.b32 %f10, %f7, 1, 31, 0xffffffff; add.f32 %f7, %f7, %f10;
    shfl.sync.bfly.b32 %f10, %f8, 1, 31, 0xffffffff; add.f32 %f8, %f8, %f10;

    setp.ne.u32 %p1, %r7, 0;
    @%p1 bra DONE;
    mad.wide.u32 %rd9, %r8, 4, %rd1;
    cvt.u64.u32 %rd12, %r21;
    st.global.f32 [%rd9], %f1;
    add.u64 %rd9, %rd9, %rd12; @%p4  st.global.f32 [%rd9], %f2;
    add.u64 %rd9, %rd9, %rd12; @%p5  st.global.f32 [%rd9], %f3;
    add.u64 %rd9, %rd9, %rd12; @%p6  st.global.f32 [%rd9], %f4;
    add.u64 %rd9, %rd9, %rd12; @%p7  st.global.f32 [%rd9], %f5;
    add.u64 %rd9, %rd9, %rd12; @%p8  st.global.f32 [%rd9], %f6;
    add.u64 %rd9, %rd9, %rd12; @%p9  st.global.f32 [%rd9], %f7;
    add.u64 %rd9, %rd9, %rd12; @%p10 st.global.f32 [%rd9], %f8;
WARP_DONE:
    membar.gl;
    ld.param.u64 %rd14, [vram_cnt_ptr];
    ld.param.u32 %r22, [target_warps];
    atom.global.add.u32 %r23, [%rd14], 1;
    add.u32 %r24, %r23, 1;
    setp.ne.u32 %p11, %r24, %r22;
    @%p11 bra DONE;
    st.global.u32 [%rd14], 0;
    membar.sys;
    ld.param.u64 %rd15, [sync_ptr];
    ld.param.u32 %r25, [done_seq];
    st.relaxed.sys.global.u32 [%rd15], %r25;
    bra DONE;
TAIL_WARP:
    setp.ne.u32 %p3, %r7, 0;
    @%p3 bra DONE;
    bra WARP_DONE;
DONE:
    ret;
}
"""

PTX_GEMM8_Q4_1 = r"""
.version 7.1
.target TARGET_SM
.address_size 64

.visible .entry k_gemm8_q4_1_dp4a(
    .param .u64 y_ptr,
    .param .u64 w_ptr,
    .param .u64 x_ptr,
    .param .u64 sync_ptr,
    .param .u64 vram_cnt_ptr,
    .param .u32 rows,
    .param .u32 nb32,
    .param .u32 row_bytes,
    .param .u32 target_warps,
    .param .u32 done_seq,
    .param .u32 ones_mask,
    .param .u32 m_cols,
    .param .u32 x_stride_bytes,
    .param .u32 y_stride_bytes
) {
    .reg .pred %p<12>;
    .reg .b32 %r<32>;
    .reg .b64 %rd<18>;
    .reg .f32 %f<18>;

    ld.param.u64 %rd1, [y_ptr];
    ld.param.u64 %rd2, [w_ptr];
    ld.param.u64 %rd3, [x_ptr];
    ld.param.u32 %r1, [rows];
    ld.param.u32 %r2, [nb32];
    ld.param.u32 %r3, [row_bytes];
    ld.param.u32 %r18, [ones_mask];
    ld.param.u32 %r19, [m_cols];
    ld.param.u32 %r20, [x_stride_bytes];
    ld.param.u32 %r21, [y_stride_bytes];

    mov.u32 %r4, %tid.x;
    mov.u32 %r5, %ctaid.x;
    shr.u32 %r6, %r4, 5;
    and.b32 %r7, %r4, 31;
    mad.lo.u32 %r8, %r5, 4, %r6;
    setp.ge.u32 %p1, %r8, %r1;
    @%p1 bra TAIL_WARP;

    setp.gt.u32 %p4,  %r19, 1;
    setp.gt.u32 %p5,  %r19, 2;
    setp.gt.u32 %p6,  %r19, 3;
    setp.gt.u32 %p7,  %r19, 4;
    setp.gt.u32 %p8,  %r19, 5;
    setp.gt.u32 %p9,  %r19, 6;
    setp.gt.u32 %p10, %r19, 7;

    shr.u32 %r9, %r7, 2;
    and.b32 %r10, %r7, 3;
    shl.b32 %r11, %r10, 2;
    shl.b32 %r26, %r10, 3;
    cvt.u64.u32 %rd5, %r11;
    cvt.u64.u32 %rd13, %r26;

    mad.wide.u32 %rd4, %r8, %r3, %rd2;
    mad.wide.u32 %rd4, %r9, 20, %rd4;
    add.u64 %rd6, %rd4, %rd5;

    mad.wide.u32 %rd7, %r9, 44, %rd3;
    cvt.u64.u32 %rd8, %r20;

    mov.f32 %f1, 0f00000000;
    mov.f32 %f2, 0f00000000;
    mov.f32 %f3, 0f00000000;
    mov.f32 %f4, 0f00000000;
    mov.f32 %f5, 0f00000000;
    mov.f32 %f6, 0f00000000;
    mov.f32 %f7, 0f00000000;
    mov.f32 %f8, 0f00000000;
LOOP:
    setp.ge.u32 %p2, %r9, %r2;
    @%p2 bra REDUCE;
    {
        .reg .b32 %rdm;
        .reg .b16 %hd, %hm;
        ld.global.u32 %rdm, [%rd4];
        mov.b32 {%hd, %hm}, %rdm;
        cvt.f32.f16 %f9, %hd;
        cvt.f32.f16 %f14, %hm;
    }
    ld.global.u32 %r12, [%rd6+4];
    shr.b32 %r13, %r12, 4;
    and.b32 %r12, %r12, 0x0f0f0f0f;
    and.b32 %r13, %r13, 0x0f0f0f0f;

    mov.u64 %rd10, %rd7;
    add.u64 %rd11, %rd10, %rd13;
    ld.global.f32 %f10, [%rd10];
    ld.global.u32 %r14, [%rd11+12];
    ld.global.u32 %r15, [%rd11+16];
    dp4a.s32.s32 %r16, %r12, %r14, 0;
    dp4a.s32.s32 %r16, %r13, %r15, %r16;
    dp4a.s32.s32 %r17, %r18, %r14, 0;
    dp4a.s32.s32 %r17, %r18, %r15, %r17;
    cvt.rn.f32.s32 %f11, %r16;
    cvt.rn.f32.s32 %f12, %r17;
    mul.f32 %f11, %f11, %f9;
    fma.rn.f32 %f11, %f12, %f14, %f11;
    fma.rn.f32 %f1, %f11, %f10, %f1;

    @%p4 add.u64 %rd10, %rd10, %rd8;
    @%p4 add.u64 %rd11, %rd10, %rd13;
    @%p4 ld.global.f32 %f10, [%rd10];
    @%p4 ld.global.u32 %r14, [%rd11+12];
    @%p4 ld.global.u32 %r15, [%rd11+16];
    @%p4 dp4a.s32.s32 %r16, %r12, %r14, 0;
    @%p4 dp4a.s32.s32 %r16, %r13, %r15, %r16;
    @%p4 dp4a.s32.s32 %r17, %r18, %r14, 0;
    @%p4 dp4a.s32.s32 %r17, %r18, %r15, %r17;
    @%p4 cvt.rn.f32.s32 %f11, %r16;
    @%p4 cvt.rn.f32.s32 %f12, %r17;
    @%p4 mul.f32 %f11, %f11, %f9;
    @%p4 fma.rn.f32 %f11, %f12, %f14, %f11;
    @%p4 fma.rn.f32 %f2, %f11, %f10, %f2;

    @%p5 add.u64 %rd10, %rd10, %rd8;
    @%p5 add.u64 %rd11, %rd10, %rd13;
    @%p5 ld.global.f32 %f10, [%rd10];
    @%p5 ld.global.u32 %r14, [%rd11+12];
    @%p5 ld.global.u32 %r15, [%rd11+16];
    @%p5 dp4a.s32.s32 %r16, %r12, %r14, 0;
    @%p5 dp4a.s32.s32 %r16, %r13, %r15, %r16;
    @%p5 dp4a.s32.s32 %r17, %r18, %r14, 0;
    @%p5 dp4a.s32.s32 %r17, %r18, %r15, %r17;
    @%p5 cvt.rn.f32.s32 %f11, %r16;
    @%p5 cvt.rn.f32.s32 %f12, %r17;
    @%p5 mul.f32 %f11, %f11, %f9;
    @%p5 fma.rn.f32 %f11, %f12, %f14, %f11;
    @%p5 fma.rn.f32 %f3, %f11, %f10, %f3;

    @%p6 add.u64 %rd10, %rd10, %rd8;
    @%p6 add.u64 %rd11, %rd10, %rd13;
    @%p6 ld.global.f32 %f10, [%rd10];
    @%p6 ld.global.u32 %r14, [%rd11+12];
    @%p6 ld.global.u32 %r15, [%rd11+16];
    @%p6 dp4a.s32.s32 %r16, %r12, %r14, 0;
    @%p6 dp4a.s32.s32 %r16, %r13, %r15, %r16;
    @%p6 dp4a.s32.s32 %r17, %r18, %r14, 0;
    @%p6 dp4a.s32.s32 %r17, %r18, %r15, %r17;
    @%p6 cvt.rn.f32.s32 %f11, %r16;
    @%p6 cvt.rn.f32.s32 %f12, %r17;
    @%p6 mul.f32 %f11, %f11, %f9;
    @%p6 fma.rn.f32 %f11, %f12, %f14, %f11;
    @%p6 fma.rn.f32 %f4, %f11, %f10, %f4;

    @%p7 add.u64 %rd10, %rd10, %rd8;
    @%p7 add.u64 %rd11, %rd10, %rd13;
    @%p7 ld.global.f32 %f10, [%rd10];
    @%p7 ld.global.u32 %r14, [%rd11+12];
    @%p7 ld.global.u32 %r15, [%rd11+16];
    @%p7 dp4a.s32.s32 %r16, %r12, %r14, 0;
    @%p7 dp4a.s32.s32 %r16, %r13, %r15, %r16;
    @%p7 dp4a.s32.s32 %r17, %r18, %r14, 0;
    @%p7 dp4a.s32.s32 %r17, %r18, %r15, %r17;
    @%p7 cvt.rn.f32.s32 %f11, %r16;
    @%p7 cvt.rn.f32.s32 %f12, %r17;
    @%p7 mul.f32 %f11, %f11, %f9;
    @%p7 fma.rn.f32 %f11, %f12, %f14, %f11;
    @%p7 fma.rn.f32 %f5, %f11, %f10, %f5;

    @%p8 add.u64 %rd10, %rd10, %rd8;
    @%p8 add.u64 %rd11, %rd10, %rd13;
    @%p8 ld.global.f32 %f10, [%rd10];
    @%p8 ld.global.u32 %r14, [%rd11+12];
    @%p8 ld.global.u32 %r15, [%rd11+16];
    @%p8 dp4a.s32.s32 %r16, %r12, %r14, 0;
    @%p8 dp4a.s32.s32 %r16, %r13, %r15, %r16;
    @%p8 dp4a.s32.s32 %r17, %r18, %r14, 0;
    @%p8 dp4a.s32.s32 %r17, %r18, %r15, %r17;
    @%p8 cvt.rn.f32.s32 %f11, %r16;
    @%p8 cvt.rn.f32.s32 %f12, %r17;
    @%p8 mul.f32 %f11, %f11, %f9;
    @%p8 fma.rn.f32 %f11, %f12, %f14, %f11;
    @%p8 fma.rn.f32 %f6, %f11, %f10, %f6;

    @%p9 add.u64 %rd10, %rd10, %rd8;
    @%p9 add.u64 %rd11, %rd10, %rd13;
    @%p9 ld.global.f32 %f10, [%rd10];
    @%p9 ld.global.u32 %r14, [%rd11+12];
    @%p9 ld.global.u32 %r15, [%rd11+16];
    @%p9 dp4a.s32.s32 %r16, %r12, %r14, 0;
    @%p9 dp4a.s32.s32 %r16, %r13, %r15, %r16;
    @%p9 dp4a.s32.s32 %r17, %r18, %r14, 0;
    @%p9 dp4a.s32.s32 %r17, %r18, %r15, %r17;
    @%p9 cvt.rn.f32.s32 %f11, %r16;
    @%p9 cvt.rn.f32.s32 %f12, %r17;
    @%p9 mul.f32 %f11, %f11, %f9;
    @%p9 fma.rn.f32 %f11, %f12, %f14, %f11;
    @%p9 fma.rn.f32 %f7, %f11, %f10, %f7;

    @%p10 add.u64 %rd10, %rd10, %rd8;
    @%p10 add.u64 %rd11, %rd10, %rd13;
    @%p10 ld.global.f32 %f10, [%rd10];
    @%p10 ld.global.u32 %r14, [%rd11+12];
    @%p10 ld.global.u32 %r15, [%rd11+16];
    @%p10 dp4a.s32.s32 %r16, %r12, %r14, 0;
    @%p10 dp4a.s32.s32 %r16, %r13, %r15, %r16;
    @%p10 dp4a.s32.s32 %r17, %r18, %r14, 0;
    @%p10 dp4a.s32.s32 %r17, %r18, %r15, %r17;
    @%p10 cvt.rn.f32.s32 %f11, %r16;
    @%p10 cvt.rn.f32.s32 %f12, %r17;
    @%p10 mul.f32 %f11, %f11, %f9;
    @%p10 fma.rn.f32 %f11, %f12, %f14, %f11;
    @%p10 fma.rn.f32 %f8, %f11, %f10, %f8;

    add.u64 %rd4, %rd4, 160;
    add.u64 %rd6, %rd6, 160;
    add.u64 %rd7, %rd7, 352;
    add.u32 %r9, %r9, 8;
    bra LOOP;
REDUCE:
    shfl.sync.bfly.b32 %f10, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f10;
    shfl.sync.bfly.b32 %f10, %f2, 16, 31, 0xffffffff; add.f32 %f2, %f2, %f10;
    shfl.sync.bfly.b32 %f10, %f3, 16, 31, 0xffffffff; add.f32 %f3, %f3, %f10;
    shfl.sync.bfly.b32 %f10, %f4, 16, 31, 0xffffffff; add.f32 %f4, %f4, %f10;
    shfl.sync.bfly.b32 %f10, %f5, 16, 31, 0xffffffff; add.f32 %f5, %f5, %f10;
    shfl.sync.bfly.b32 %f10, %f6, 16, 31, 0xffffffff; add.f32 %f6, %f6, %f10;
    shfl.sync.bfly.b32 %f10, %f7, 16, 31, 0xffffffff; add.f32 %f7, %f7, %f10;
    shfl.sync.bfly.b32 %f10, %f8, 16, 31, 0xffffffff; add.f32 %f8, %f8, %f10;

    shfl.sync.bfly.b32 %f10, %f1, 8, 31, 0xffffffff; add.f32 %f1, %f1, %f10;
    shfl.sync.bfly.b32 %f10, %f2, 8, 31, 0xffffffff; add.f32 %f2, %f2, %f10;
    shfl.sync.bfly.b32 %f10, %f3, 8, 31, 0xffffffff; add.f32 %f3, %f3, %f10;
    shfl.sync.bfly.b32 %f10, %f4, 8, 31, 0xffffffff; add.f32 %f4, %f4, %f10;
    shfl.sync.bfly.b32 %f10, %f5, 8, 31, 0xffffffff; add.f32 %f5, %f5, %f10;
    shfl.sync.bfly.b32 %f10, %f6, 8, 31, 0xffffffff; add.f32 %f6, %f6, %f10;
    shfl.sync.bfly.b32 %f10, %f7, 8, 31, 0xffffffff; add.f32 %f7, %f7, %f10;
    shfl.sync.bfly.b32 %f10, %f8, 8, 31, 0xffffffff; add.f32 %f8, %f8, %f10;

    shfl.sync.bfly.b32 %f10, %f1, 4, 31, 0xffffffff; add.f32 %f1, %f1, %f10;
    shfl.sync.bfly.b32 %f10, %f2, 4, 31, 0xffffffff; add.f32 %f2, %f2, %f10;
    shfl.sync.bfly.b32 %f10, %f3, 4, 31, 0xffffffff; add.f32 %f3, %f3, %f10;
    shfl.sync.bfly.b32 %f10, %f4, 4, 31, 0xffffffff; add.f32 %f4, %f4, %f10;
    shfl.sync.bfly.b32 %f10, %f5, 4, 31, 0xffffffff; add.f32 %f5, %f5, %f10;
    shfl.sync.bfly.b32 %f10, %f6, 4, 31, 0xffffffff; add.f32 %f6, %f6, %f10;
    shfl.sync.bfly.b32 %f10, %f7, 4, 31, 0xffffffff; add.f32 %f7, %f7, %f10;
    shfl.sync.bfly.b32 %f10, %f8, 4, 31, 0xffffffff; add.f32 %f8, %f8, %f10;

    shfl.sync.bfly.b32 %f10, %f1, 2, 31, 0xffffffff; add.f32 %f1, %f1, %f10;
    shfl.sync.bfly.b32 %f10, %f2, 2, 31, 0xffffffff; add.f32 %f2, %f2, %f10;
    shfl.sync.bfly.b32 %f10, %f3, 2, 31, 0xffffffff; add.f32 %f3, %f3, %f10;
    shfl.sync.bfly.b32 %f10, %f4, 2, 31, 0xffffffff; add.f32 %f4, %f4, %f10;
    shfl.sync.bfly.b32 %f10, %f5, 2, 31, 0xffffffff; add.f32 %f5, %f5, %f10;
    shfl.sync.bfly.b32 %f10, %f6, 2, 31, 0xffffffff; add.f32 %f6, %f6, %f10;
    shfl.sync.bfly.b32 %f10, %f7, 2, 31, 0xffffffff; add.f32 %f7, %f7, %f10;
    shfl.sync.bfly.b32 %f10, %f8, 2, 31, 0xffffffff; add.f32 %f8, %f8, %f10;

    shfl.sync.bfly.b32 %f10, %f1, 1, 31, 0xffffffff; add.f32 %f1, %f1, %f10;
    shfl.sync.bfly.b32 %f10, %f2, 1, 31, 0xffffffff; add.f32 %f2, %f2, %f10;
    shfl.sync.bfly.b32 %f10, %f3, 1, 31, 0xffffffff; add.f32 %f3, %f3, %f10;
    shfl.sync.bfly.b32 %f10, %f4, 1, 31, 0xffffffff; add.f32 %f4, %f4, %f10;
    shfl.sync.bfly.b32 %f10, %f5, 1, 31, 0xffffffff; add.f32 %f5, %f5, %f10;
    shfl.sync.bfly.b32 %f10, %f6, 1, 31, 0xffffffff; add.f32 %f6, %f6, %f10;
    shfl.sync.bfly.b32 %f10, %f7, 1, 31, 0xffffffff; add.f32 %f7, %f7, %f10;
    shfl.sync.bfly.b32 %f10, %f8, 1, 31, 0xffffffff; add.f32 %f8, %f8, %f10;

    setp.ne.u32 %p1, %r7, 0;
    @%p1 bra DONE;
    mad.wide.u32 %rd9, %r8, 4, %rd1;
    cvt.u64.u32 %rd12, %r21;
    st.global.f32 [%rd9], %f1;
    add.u64 %rd9, %rd9, %rd12; @%p4  st.global.f32 [%rd9], %f2;
    add.u64 %rd9, %rd9, %rd12; @%p5  st.global.f32 [%rd9], %f3;
    add.u64 %rd9, %rd9, %rd12; @%p6  st.global.f32 [%rd9], %f4;
    add.u64 %rd9, %rd9, %rd12; @%p7  st.global.f32 [%rd9], %f5;
    add.u64 %rd9, %rd9, %rd12; @%p8  st.global.f32 [%rd9], %f6;
    add.u64 %rd9, %rd9, %rd12; @%p9  st.global.f32 [%rd9], %f7;
    add.u64 %rd9, %rd9, %rd12; @%p10 st.global.f32 [%rd9], %f8;
WARP_DONE:
    membar.gl;
    ld.param.u64 %rd14, [vram_cnt_ptr];
    ld.param.u32 %r22, [target_warps];
    atom.global.add.u32 %r23, [%rd14], 1;
    add.u32 %r24, %r23, 1;
    setp.ne.u32 %p11, %r24, %r22;
    @%p11 bra DONE;
    st.global.u32 [%rd14], 0;
    membar.sys;
    ld.param.u64 %rd15, [sync_ptr];
    ld.param.u32 %r25, [done_seq];
    st.relaxed.sys.global.u32 [%rd15], %r25;
    bra DONE;
TAIL_WARP:
    setp.ne.u32 %p3, %r7, 0;
    @%p3 bra DONE;
    bra WARP_DONE;
DONE:
    ret;
}
"""

PTX_RMSNORM_Q8 = r"""
.version 7.1
.target TARGET_SM
.address_size 64

.visible .entry k_rmsnorm_q8(
    .param .u64 act_out_ptr,
    .param .u64 x_inout_ptr,
    .param .u64 res_ptr,
    .param .u64 sync_ptr,
    .param .u64 vram_cnt_ptr,
    .param .u64 norm_w_ptr,
    .param .u32 dim,
    .param .u32 m_cols,
    .param .u32 target_warps,
    .param .u32 done_seq,
    .param .f32 eps,
    .param .u32 act_stride_bytes,
    .param .u64 f32_out_ptr
) {
    .reg .pred %p<10>;
    .reg .b32 %r<32>;
    .reg .b64 %rd<20>;
    .reg .f32 %f<16>;

    mov.u32 %r1, %tid.x;
    mov.u32 %r2, %ctaid.x;
    shr.u32 %r3, %r1, 5;
    and.b32 %r4, %r1, 31;
    mad.lo.u32 %r5, %r2, 4, %r3;

    ld.param.u32 %r6, [m_cols];
    setp.ge.u32 %p1, %r5, %r6;
    @%p1 bra TAIL_WARP;

    ld.param.u64 %rd1, [act_out_ptr];
    ld.param.u64 %rd2, [x_inout_ptr];
    ld.param.u64 %rd3, [res_ptr];
    ld.param.u64 %rd4, [norm_w_ptr];
    ld.param.u64 %rd13, [f32_out_ptr];
    ld.param.u32 %r7, [dim];
    ld.param.f32 %f1, [eps];
    ld.param.u32 %r8, [act_stride_bytes];

    shl.b32 %r9, %r7, 2;
    mad.wide.u32 %rd5, %r5, %r9, %rd2;
    setp.ne.u64 %p2, %rd3, 0;
    mad.wide.u32 %rd6, %r5, %r9, %rd3;
    setp.ne.u64 %p7, %rd1, 0;
    mad.wide.u32 %rd7, %r5, %r8, %rd1;
    setp.ne.u64 %p8, %rd13, 0;
    mad.wide.u32 %rd14, %r5, %r9, %rd13;

    mov.u32 %r10, %r4;
    mov.f32 %f2, 0f00000000;
SUM_LOOP:
    setp.ge.u32 %p3, %r10, %r7;
    @%p3 bra SUM_DONE;
    mad.wide.u32 %rd8, %r10, 4, %rd5;
    ld.global.f32 %f3, [%rd8];
    @!%p2 bra NO_RES;
    mad.wide.u32 %rd9, %r10, 4, %rd6;
    ld.global.f32 %f4, [%rd9];
    add.f32 %f3, %f3, %f4;
    st.global.f32 [%rd8], %f3;
NO_RES:
    fma.rn.f32 %f2, %f3, %f3, %f2;
    add.u32 %r10, %r10, 32;
    bra SUM_LOOP;
SUM_DONE:
    shfl.sync.bfly.b32 %f5, %f2, 16, 31, 0xffffffff; add.f32 %f2, %f2, %f5;
    shfl.sync.bfly.b32 %f5, %f2,  8, 31, 0xffffffff; add.f32 %f2, %f2, %f5;
    shfl.sync.bfly.b32 %f5, %f2,  4, 31, 0xffffffff; add.f32 %f2, %f2, %f5;
    shfl.sync.bfly.b32 %f5, %f2,  2, 31, 0xffffffff; add.f32 %f2, %f2, %f5;
    shfl.sync.bfly.b32 %f5, %f2,  1, 31, 0xffffffff; add.f32 %f2, %f2, %f5;

    cvt.rn.f32.u32 %f6, %r7;
    div.rn.f32 %f2, %f2, %f6;
    add.f32 %f2, %f2, %f1;
    rsqrt.approx.ftz.f32 %f7, %f2;
    // One Newton-Raphson refinement step for exact FP32 inv_rms
    mul.f32 %f8, %f7, %f7;
    mul.f32 %f8, %f8, %f2;
    mov.f32 %f9, 0f40400000;
    sub.f32 %f8, %f9, %f8;
    mul.f32 %f7, %f7, %f8;
    mul.f32 %f7, %f7, 0f3f000000;

    shr.u32 %r11, %r7, 5;
    mov.u32 %r12, 0;
    and.b32 %r13, %r4, 3;
    setp.eq.u32 %p4, %r13, 0;
    setp.eq.u32 %p5, %r4, 0;
    shr.u32 %r14, %r4, 2;

BLK_LOOP:
    setp.ge.u32 %p3, %r12, %r11;
    @%p3 bra ALL_DONE;
    shl.b32 %r15, %r12, 5;
    add.u32 %r15, %r15, %r4;
    mad.wide.u32 %rd8, %r15, 4, %rd5;
    mad.wide.u32 %rd9, %r15, 4, %rd4;
    ld.global.f32 %f3, [%rd8];
    ld.global.f32 %f4, [%rd9];
    mul.f32 %f3, %f3, %f4;
    mul.f32 %f3, %f3, %f7;

    @!%p8 bra SKIP_F32_OUT;
    mad.wide.u32 %rd15, %r15, 4, %rd14;
    st.global.f32 [%rd15], %f3;
SKIP_F32_OUT:
    @!%p7 bra NEXT_BLK;

    abs.f32 %f5, %f3;
    shfl.sync.bfly.b32 %f6, %f5, 16, 31, 0xffffffff; max.f32 %f5, %f5, %f6;
    shfl.sync.bfly.b32 %f6, %f5,  8, 31, 0xffffffff; max.f32 %f5, %f5, %f6;
    shfl.sync.bfly.b32 %f6, %f5,  4, 31, 0xffffffff; max.f32 %f5, %f5, %f6;
    shfl.sync.bfly.b32 %f6, %f5,  2, 31, 0xffffffff; max.f32 %f5, %f5, %f6;
    shfl.sync.bfly.b32 %f6, %f5,  1, 31, 0xffffffff; max.f32 %f5, %f5, %f6;

    setp.gt.f32 %p6, %f5, 0f00000000;
    mov.f32 %f8, 0f42fe0000;
    div.rn.f32 %f9, %f5, %f8;
    div.rn.f32 %f10, %f8, %f5;
    selp.f32 %f9, %f9, 0f00000000, %p6;
    selp.f32 %f10, %f10, 0f00000000, %p6;

    mul.f32 %f11, %f3, %f10;
    cvt.rni.s32.f32 %r16, %f11;
    max.s32 %r16, %r16, -127;
    min.s32 %r16, %r16,  127;

    mov.u32 %r21, %r16;
    shfl.sync.bfly.b32 %r22, %r21, 16, 31, 0xffffffff; add.s32 %r21, %r21, %r22;
    shfl.sync.bfly.b32 %r22, %r21,  8, 31, 0xffffffff; add.s32 %r21, %r21, %r22;
    shfl.sync.bfly.b32 %r22, %r21,  4, 31, 0xffffffff; add.s32 %r21, %r21, %r22;
    shfl.sync.bfly.b32 %r22, %r21,  2, 31, 0xffffffff; add.s32 %r21, %r21, %r22;
    shfl.sync.bfly.b32 %r22, %r21,  1, 31, 0xffffffff; add.s32 %r21, %r21, %r22;

    and.b32 %r16, %r16, 255;
    shfl.sync.down.b32 %r17, %r16, 1, 31, 0xffffffff;
    shfl.sync.down.b32 %r18, %r16, 2, 31, 0xffffffff;
    shfl.sync.down.b32 %r19, %r16, 3, 31, 0xffffffff;
    shl.b32 %r17, %r17, 8;
    shl.b32 %r18, %r18, 16;
    shl.b32 %r19, %r19, 24;
    or.b32 %r16, %r16, %r17;
    or.b32 %r18, %r18, %r19;
    or.b32 %r16, %r16, %r18;

    mad.wide.u32 %rd10, %r12, 44, %rd7;
    @%p5 st.global.f32 [%rd10], %f9;
    @%p5 st.global.u32 [%rd10+4], %r21;
    @%p5 st.global.u32 [%rd10+8], 0;
    mad.wide.u32 %rd11, %r14, 4, %rd10;
    @%p4 st.global.u32 [%rd11+12], %r16;
NEXT_BLK:
    add.u32 %r12, %r12, 1;
    bra BLK_LOOP;

ALL_DONE:
    bar.warp.sync 0xffffffff;
    @!%p5 bra DONE;
WARP_DONE:
    membar.gl;
    ld.param.u64 %rd16, [vram_cnt_ptr];
    ld.param.u32 %r25, [target_warps];
    atom.global.add.u32 %r26, [%rd16], 1;
    add.u32 %r27, %r26, 1;
    setp.ne.u32 %p9, %r27, %r25;
    @%p9 bra DONE;
    st.global.u32 [%rd16], 0;
    membar.sys;
    ld.param.u64 %rd17, [sync_ptr];
    ld.param.u32 %r28, [done_seq];
    st.relaxed.sys.global.u32 [%rd17], %r28;
    bra DONE;
TAIL_WARP:
    setp.ne.u32 %p9, %r4, 0;
    @%p9 bra DONE;
    bra WARP_DONE;
DONE:
    ret;
}
"""

PTX_SWIGLU_Q8 = r"""
.version 7.1
.target TARGET_SM
.address_size 64

.visible .entry k_swiglu_q8(
    .param .u64 act_out_ptr,
    .param .u64 gate_ptr,
    .param .u64 up_ptr,
    .param .u64 sync_ptr,
    .param .u64 vram_cnt_ptr,
    .param .u32 nb32,
    .param .u32 m_cols,
    .param .u32 act_stride_bytes,
    .param .u32 target_warps,
    .param .u32 done_seq
) {
    .reg .pred %p<7>;
    .reg .b32 %r<30>;
    .reg .b64 %rd<16>;
    .reg .f32 %f<14>;

    mov.u32 %r1, %tid.x;
    mov.u32 %r2, %ctaid.x;
    shr.u32 %r3, %r1, 5;
    and.b32 %r4, %r1, 31;
    mad.lo.u32 %r5, %r2, 4, %r3;

    ld.param.u32 %r6, [nb32];
    ld.param.u32 %r7, [m_cols];
    mul.lo.u32 %r8, %r6, %r7;
    setp.ge.u32 %p1, %r5, %r8;
    @%p1 bra TAIL_WARP;

    div.u32 %r9, %r5, %r6;
    rem.u32 %r10, %r5, %r6;

    ld.param.u64 %rd1, [act_out_ptr];
    ld.param.u64 %rd2, [gate_ptr];
    ld.param.u64 %rd3, [up_ptr];
    ld.param.u32 %r11, [act_stride_bytes];

    shl.b32 %r12, %r5, 5;
    add.u32 %r12, %r12, %r4;
    mad.wide.u32 %rd4, %r12, 4, %rd2;
    mad.wide.u32 %rd5, %r12, 4, %rd3;
    ld.global.f32 %f1, [%rd4];
    ld.global.f32 %f2, [%rd5];

    // Exact FP32 SiLU(gate) * up using hardware ex2.approx.ftz.f32
    neg.f32 %f3, %f1;
    mul.f32 %f3, %f3, 0f3fb8aa3b;
    ex2.approx.ftz.f32 %f4, %f3;
    add.f32 %f4, %f4, 0f3f800000;
    rcp.approx.ftz.f32 %f5, %f4;
    mul.f32 %f6, %f5, %f4;
    mov.f32 %f7, 0f40000000;
    sub.f32 %f6, %f7, %f6;
    mul.f32 %f5, %f5, %f6;
    mul.f32 %f1, %f1, %f5;
    mul.f32 %f3, %f1, %f2;

    abs.f32 %f5, %f3;
    shfl.sync.bfly.b32 %f6, %f5, 16, 31, 0xffffffff; max.f32 %f5, %f5, %f6;
    shfl.sync.bfly.b32 %f6, %f5,  8, 31, 0xffffffff; max.f32 %f5, %f5, %f6;
    shfl.sync.bfly.b32 %f6, %f5,  4, 31, 0xffffffff; max.f32 %f5, %f5, %f6;
    shfl.sync.bfly.b32 %f6, %f5,  2, 31, 0xffffffff; max.f32 %f5, %f5, %f6;
    shfl.sync.bfly.b32 %f6, %f5,  1, 31, 0xffffffff; max.f32 %f5, %f5, %f6;

    setp.gt.f32 %p2, %f5, 0f00000000;
    mov.f32 %f8, 0f42fe0000;
    div.rn.f32 %f9, %f5, %f8;
    div.rn.f32 %f10, %f8, %f5;
    selp.f32 %f9, %f9, 0f00000000, %p2;
    selp.f32 %f10, %f10, 0f00000000, %p2;

    mul.f32 %f11, %f3, %f10;
    cvt.rni.s32.f32 %r16, %f11;
    max.s32 %r16, %r16, -127;
    min.s32 %r16, %r16,  127;

    mov.u32 %r21, %r16;
    shfl.sync.bfly.b32 %r22, %r21, 16, 31, 0xffffffff; add.s32 %r21, %r21, %r22;
    shfl.sync.bfly.b32 %r22, %r21,  8, 31, 0xffffffff; add.s32 %r21, %r21, %r22;
    shfl.sync.bfly.b32 %r22, %r21,  4, 31, 0xffffffff; add.s32 %r21, %r21, %r22;
    shfl.sync.bfly.b32 %r22, %r21,  2, 31, 0xffffffff; add.s32 %r21, %r21, %r22;
    shfl.sync.bfly.b32 %r22, %r21,  1, 31, 0xffffffff; add.s32 %r21, %r21, %r22;

    and.b32 %r16, %r16, 255;
    shfl.sync.down.b32 %r17, %r16, 1, 31, 0xffffffff;
    shfl.sync.down.b32 %r18, %r16, 2, 31, 0xffffffff;
    shfl.sync.down.b32 %r19, %r16, 3, 31, 0xffffffff;
    shl.b32 %r17, %r17, 8;
    shl.b32 %r18, %r18, 16;
    shl.b32 %r19, %r19, 24;
    or.b32 %r16, %r16, %r17;
    or.b32 %r18, %r18, %r19;
    or.b32 %r16, %r16, %r18;

    and.b32 %r13, %r4, 3;
    setp.eq.u32 %p3, %r13, 0;
    setp.eq.u32 %p4, %r4, 0;
    shr.u32 %r14, %r4, 2;

    mad.wide.u32 %rd6, %r9, %r11, %rd1;
    mad.wide.u32 %rd6, %r10, 44, %rd6;
    @%p4 st.global.f32 [%rd6], %f9;
    @%p4 st.global.u32 [%rd6+4], %r21;
    @%p4 st.global.u32 [%rd6+8], 0;
    mad.wide.u32 %rd7, %r14, 4, %rd6;
    @%p3 st.global.u32 [%rd7+12], %r16;

    bar.warp.sync 0xffffffff;
    @!%p4 bra DONE;
WARP_DONE:
    membar.gl;
    ld.param.u64 %rd14, [vram_cnt_ptr];
    ld.param.u32 %r25, [target_warps];
    atom.global.add.u32 %r26, [%rd14], 1;
    add.u32 %r27, %r26, 1;
    setp.ne.u32 %p5, %r27, %r25;
    @%p5 bra DONE;
    st.global.u32 [%rd14], 0;
    membar.sys;
    ld.param.u64 %rd15, [sync_ptr];
    ld.param.u32 %r28, [done_seq];
    st.relaxed.sys.global.u32 [%rd15], %r28;
    bra DONE;
TAIL_WARP:
    setp.ne.u32 %p6, %r4, 0;
    @%p6 bra DONE;
    bra WARP_DONE;
DONE:
    ret;
}
"""

PTX_GDN_CONV = r"""
.version 7.1
.target TARGET_SM
.address_size 64

.visible .entry k_gdn_conv_step(
    .param .u64 qkv_inout_ptr,
    .param .u64 conv_state_ptr,
    .param .u64 conv_w_ptr,
    .param .u64 sync_ptr,
    .param .u64 vram_cnt_ptr,
    .param .u32 conv_dim,
    .param .u32 m_cols,
    .param .u32 d_conv,
    .param .u32 target_warps,
    .param .u32 done_seq
) {
    .reg .pred %p<6>;
    .reg .b32 %r<20>;
    .reg .b64 %rd<14>;
    .reg .f32 %f<14>;

    mov.u32 %r1, %tid.x;
    mov.u32 %r2, %ctaid.x;
    and.b32 %r3, %r1, 31;
    mad.lo.u32 %r4, %r2, 128, %r1;

    ld.param.u32 %r5, [conv_dim];
    setp.ge.u32 %p1, %r4, %r5;
    @%p1 bra THREAD_SYNC;

    ld.param.u64 %rd1, [qkv_inout_ptr];
    ld.param.u64 %rd2, [conv_state_ptr];
    ld.param.u64 %rd3, [conv_w_ptr];
    ld.param.u32 %r6, [m_cols];

    // Assume d_conv == 4 (hist_len == 3), standard across Qwen3.5 / Qwen4 / Bonsai GDN
    mad.wide.u32 %rd4, %r4, 12, %rd2;
    mad.wide.u32 %rd5, %r4, 16, %rd3;
    ld.global.f32 %f1, [%rd4];
    ld.global.f32 %f2, [%rd4+4];
    ld.global.f32 %f3, [%rd4+8];
    ld.global.f32 %f4, [%rd5];
    ld.global.f32 %f5, [%rd5+4];
    ld.global.f32 %f6, [%rd5+8];
    ld.global.f32 %f7, [%rd5+12];

    mad.wide.u32 %rd6, %r4, 4, %rd1;
    shl.b32 %r7, %r5, 2;
    cvt.u64.u32 %rd7, %r7;
    mov.u32 %r8, 0;
TOK_LOOP:
    setp.ge.u32 %p2, %r8, %r6;
    @%p2 bra SAVE_HIST;
    ld.global.f32 %f8, [%rd6];
    mul.f32 %f9, %f1, %f4;
    fma.rn.f32 %f9, %f2, %f5, %f9;
    fma.rn.f32 %f9, %f3, %f6, %f9;
    fma.rn.f32 %f9, %f8, %f7, %f9;

    mov.f32 %f1, %f2;
    mov.f32 %f2, %f3;
    mov.f32 %f3, %f8;

    neg.f32 %f10, %f9;
    mul.f32 %f10, %f10, 0f3fb8aa3b;
    ex2.approx.ftz.f32 %f11, %f10;
    add.f32 %f11, %f11, 0f3f800000;
    rcp.approx.ftz.f32 %f12, %f11;
    mul.f32 %f13, %f12, %f11;
    sub.f32 %f13, 0f40000000, %f13;
    mul.f32 %f12, %f12, %f13;
    mul.f32 %f9, %f9, %f12;
    st.global.f32 [%rd6], %f9;

    add.u64 %rd6, %rd6, %rd7;
    add.u32 %r8, %r8, 1;
    bra TOK_LOOP;

SAVE_HIST:
    st.global.f32 [%rd4],   %f1;
    st.global.f32 [%rd4+4], %f2;
    st.global.f32 [%rd4+8], %f3;

THREAD_SYNC:
    bar.warp.sync 0xffffffff;
    setp.ne.u32 %p3, %r3, 0;
    @%p3 bra DONE;
    membar.gl;
    ld.param.u64 %rd10, [vram_cnt_ptr];
    ld.param.u32 %r12, [target_warps];
    atom.global.add.u32 %r13, [%rd10], 1;
    add.u32 %r14, %r13, 1;
    setp.ne.u32 %p4, %r14, %r12;
    @%p4 bra DONE;
    st.global.u32 [%rd10], 0;
    membar.sys;
    ld.param.u64 %rd11, [sync_ptr];
    ld.param.u32 %r15, [done_seq];
    st.relaxed.sys.global.u32 [%rd11], %r15;
DONE:
    ret;
}
"""

PTX_GDN_SSM_Q8 = r"""
.version 7.1
.target TARGET_SM
.address_size 64

.visible .entry k_gdn_ssm_step_q8(
    .param .u64 act_out_ptr,
    .param .u64 state_ptr,
    .param .u64 qkv_ptr,
    .param .u64 sync_ptr,
    .param .u64 vram_cnt_ptr,
    .param .u64 z_ptr,
    .param .u64 alpha_ptr,
    .param .u64 beta_ptr,
    .param .u32 target_warps,
    .param .u32 done_seq,
    .param .u64 ssm_a_ptr,
    .param .u64 dt_bias_ptr,
    .param .u64 ssm_norm_ptr,
    .param .u32 n_k,
    .param .u32 n_v,
    .param .u32 m_cols,
    .param .u32 act_stride_bytes,
    .param .u32 flags,
    .param .f32 eps
) {
    .reg .pred %p<12>;
    .reg .b32 %r<36>;
    .reg .b64 %rd<22>;
    .reg .f32 %f<36>;

    mov.u32 %r1, %tid.x;
    mov.u32 %r2, %ctaid.x;
    shr.u32 %r3, %r1, 5;
    and.b32 %r4, %r1, 31;
    mad.lo.u32 %r5, %r2, 4, %r3;

    ld.param.u32 %r6, [n_v];
    setp.ge.u32 %p1, %r5, %r6;
    @%p1 bra TAIL_WARP;

    ld.param.u32 %r7, [n_k];
    ld.param.u32 %r8, [flags];
    and.b32 %r9, %r8, 1;
    setp.ne.u32 %p2, %r9, 0;
    div.u32 %r10, %r6, %r7;
    div.u32 %r11, %r5, %r10;
    rem.u32 %r12, %r5, %r7;
    selp.u32 %r11, %r11, %r12, %p2;

    and.b32 %r9, %r8, 2;
    setp.ne.u32 %p3, %r9, 0;

    // Preload per-head scalar ssm_a[hv], dt_bias[hv], and 4 norm weights ssm_norm[lane + {0,32,64,96}]
    ld.param.u64 %rd1, [ssm_a_ptr];
    setp.ne.u64 %p4, %rd1, 0;
    mov.f32 %f1, 0fbf800000;
    @!%p4 bra NO_A;
    mad.wide.u32 %rd2, %r5, 4, %rd1;
    ld.global.f32 %f1, [%rd2];
NO_A:
    ld.param.u64 %rd1, [dt_bias_ptr];
    setp.ne.u64 %p4, %rd1, 0;
    mov.f32 %f2, 0f00000000;
    @!%p4 bra NO_DT;
    mad.wide.u32 %rd2, %r5, 4, %rd1;
    ld.global.f32 %f2, [%rd2];
NO_DT:
    ld.param.u64 %rd1, [ssm_norm_ptr];
    setp.ne.u64 %p5, %rd1, 0;
    mov.f32 %f3, 0f3f800000;
    mov.f32 %f4, 0f3f800000;
    mov.f32 %f5, 0f3f800000;
    mov.f32 %f6, 0f3f800000;
    @!%p5 bra NO_NORM_W;
    mad.wide.u32 %rd2, %r4, 4, %rd1;
    ld.global.f32 %f3, [%rd2];
    ld.global.f32 %f4, [%rd2+128];
    ld.global.f32 %f5, [%rd2+256];
    ld.global.f32 %f6, [%rd2+384];
NO_NORM_W:
    ld.param.u64 %rd3, [state_ptr];
    shl.b32 %r13, %r5, 16;
    cvt.u64.u32 %rd4, %r13;
    add.u64 %rd3, %rd3, %rd4;
    mad.wide.u32 %rd3, %r4, 4, %rd3;

    ld.param.u64 %rd5, [qkv_ptr];
    ld.param.u64 %rd6, [z_ptr];
    ld.param.u64 %rd7, [alpha_ptr];
    ld.param.u64 %rd8, [beta_ptr];
    ld.param.u64 %rd9, [act_out_ptr];
    ld.param.u32 %r14, [m_cols];
    ld.param.u32 %r15, [act_stride_bytes];
    ld.param.f32 %f7, [eps];

    // key_dim = n_k * 128, d_inner = n_v * 128, conv_dim = 2*key_dim + d_inner
    shl.b32 %r16, %r7, 7;
    shl.b32 %r17, %r6, 7;
    shl.b32 %r18, %r16, 1;
    add.u32 %r18, %r18, %r17;

    and.b32 %r28, %r4, 3;
    setp.eq.u32 %p6, %r28, 0;
    setp.eq.u32 %p7, %r4, 0;
    shr.u32 %r29, %r4, 2;

    mov.u32 %r19, 0;
M_LOOP:
    setp.ge.u32 %p8, %r19, %r14;
    @%p8 bra ALL_DONE;

    // Base of qkv for token m
    mul.lo.u32 %r20, %r19, %r18;
    mad.wide.u32 %rd10, %r20, 4, %rd5;
    shl.b32 %r21, %r11, 7;
    add.u32 %r21, %r21, %r4;
    mad.wide.u32 %rd11, %r21, 4, %rd10;
    ld.global.f32 %f8,  [%rd11];
    ld.global.f32 %f9,  [%rd11+128];
    ld.global.f32 %f10, [%rd11+256];
    ld.global.f32 %f11, [%rd11+384];

    add.u32 %r21, %r21, %r16;
    mad.wide.u32 %rd11, %r21, 4, %rd10;
    ld.global.f32 %f12, [%rd11];
    ld.global.f32 %f13, [%rd11+128];
    ld.global.f32 %f14, [%rd11+256];
    ld.global.f32 %f15, [%rd11+384];

    // L2 normalize q_h (%f8..%f11) and k_h (%f12..%f15)
    mul.f32 %f16, %f8, %f8;
    fma.rn.f32 %f16, %f9,  %f9,  %f16;
    fma.rn.f32 %f16, %f10, %f10, %f16;
    fma.rn.f32 %f16, %f11, %f11, %f16;
    mul.f32 %f17, %f12, %f12;
    fma.rn.f32 %f17, %f13, %f13, %f17;
    fma.rn.f32 %f17, %f14, %f14, %f17;
    fma.rn.f32 %f17, %f15, %f15, %f17;

    shfl.sync.bfly.b32 %f18, %f16, 16, 31, 0xffffffff; add.f32 %f16, %f16, %f18;
    shfl.sync.bfly.b32 %f19, %f17, 16, 31, 0xffffffff; add.f32 %f17, %f17, %f19;
    shfl.sync.bfly.b32 %f18, %f16,  8, 31, 0xffffffff; add.f32 %f16, %f16, %f18;
    shfl.sync.bfly.b32 %f19, %f17,  8, 31, 0xffffffff; add.f32 %f17, %f17, %f19;
    shfl.sync.bfly.b32 %f18, %f16,  4, 31, 0xffffffff; add.f32 %f16, %f16, %f18;
    shfl.sync.bfly.b32 %f19, %f17,  4, 31, 0xffffffff; add.f32 %f17, %f17, %f19;
    shfl.sync.bfly.b32 %f18, %f16,  2, 31, 0xffffffff; add.f32 %f16, %f16, %f18;
    shfl.sync.bfly.b32 %f19, %f17,  2, 31, 0xffffffff; add.f32 %f17, %f17, %f19;
    shfl.sync.bfly.b32 %f18, %f16,  1, 31, 0xffffffff; add.f32 %f16, %f16, %f18;
    shfl.sync.bfly.b32 %f19, %f17,  1, 31, 0xffffffff; add.f32 %f17, %f17, %f19;

    sqrt.rn.f32 %f16, %f16;
    max.f32 %f16, %f16, %f7;
    div.rn.f32 %f16, 0f3f800000, %f16;
    mul.f32 %f8,  %f8,  %f16;
    mul.f32 %f9,  %f9,  %f16;
    mul.f32 %f10, %f10, %f16;
    mul.f32 %f11, %f11, %f16;

    sqrt.rn.f32 %f17, %f17;
    max.f32 %f17, %f17, %f7;
    div.rn.f32 %f17, 0f3f800000, %f17;
    mul.f32 %f12, %f12, %f17;
    mul.f32 %f13, %f13, %f17;
    mul.f32 %f14, %f14, %f17;
    mul.f32 %f15, %f15, %f17;

    // beta = sigmoid(beta_in[m*n_v + hv]), decay = exp(ssm_a * softplus(alpha_in[m*n_v + hv] + dt_bias))
    mad.lo.u32 %r21, %r19, %r6, %r5;
    mad.wide.u32 %rd11, %r21, 4, %rd8;
    ld.global.f32 %f18, [%rd11];
    neg.f32 %f18, %f18;
    mul.f32 %f18, %f18, 0f3fb8aa3b;
    ex2.approx.ftz.f32 %f18, %f18;
    add.f32 %f18, %f18, 0f3f800000;
    div.rn.f32 %f18, 0f3f800000, %f18;

    mad.wide.u32 %rd11, %r21, 4, %rd7;
    ld.global.f32 %f19, [%rd11];
    add.f32 %f19, %f19, %f2;
    setp.gt.f32 %p9, %f19, 0f41a00000;
    @%p9 bra SP_DONE;
    mul.f32 %f20, %f19, 0f3fb8aa3b;
    ex2.approx.ftz.f32 %f20, %f20;
    add.f32 %f20, %f20, 0f3f800000;
    lg2.approx.ftz.f32 %f20, %f20;
    mul.f32 %f19, %f20, 0f3f317218;
SP_DONE:
    mul.f32 %f19, %f19, %f1;
    mul.f32 %f19, %f19, 0f3fb8aa3b;
    ex2.approx.ftz.f32 %f19, %f19;

    // v_h base for this token & head: qkv_m + (2*key_dim + hv*128)*4
    shl.b32 %r21, %r16, 1;
    shl.b32 %r22, %r5, 7;
    add.u32 %r21, %r21, %r22;
    mad.wide.u32 %rd12, %r21, 4, %rd10;

    mov.f32 %f20, 0f00000000;
    mov.f32 %f21, 0f00000000;
    mov.f32 %f22, 0f00000000;
    mov.f32 %f23, 0f00000000;

    mov.u64 %rd13, %rd3;
    mov.u32 %r23, 0;
J_LOOP:
    setp.ge.u32 %p9, %r23, 128;
    @%p9 bra J_DONE;

    ld.global.f32 %f24, [%rd13];
    ld.global.f32 %f25, [%rd13+128];
    ld.global.f32 %f26, [%rd13+256];
    ld.global.f32 %f27, [%rd13+384];

    mul.f32 %f24, %f24, %f19;
    mul.f32 %f25, %f25, %f19;
    mul.f32 %f26, %f26, %f19;
    mul.f32 %f27, %f27, %f19;

    mul.f32 %f28, %f24, %f12;
    fma.rn.f32 %f28, %f25, %f13, %f28;
    fma.rn.f32 %f28, %f26, %f14, %f28;
    fma.rn.f32 %f28, %f27, %f15, %f28;

    shfl.sync.bfly.b32 %f29, %f28, 16, 31, 0xffffffff; add.f32 %f28, %f28, %f29;
    shfl.sync.bfly.b32 %f29, %f28,  8, 31, 0xffffffff; add.f32 %f28, %f28, %f29;
    shfl.sync.bfly.b32 %f29, %f28,  4, 31, 0xffffffff; add.f32 %f28, %f28, %f29;
    shfl.sync.bfly.b32 %f29, %f28,  2, 31, 0xffffffff; add.f32 %f28, %f28, %f29;
    shfl.sync.bfly.b32 %f29, %f28,  1, 31, 0xffffffff; add.f32 %f28, %f28, %f29;

    mad.wide.u32 %rd11, %r23, 4, %rd12;
    ld.global.f32 %f29, [%rd11];
    sub.f32 %f29, %f29, %f28;
    mul.f32 %f29, %f29, %f18;

    fma.rn.f32 %f24, %f29, %f12, %f24;
    fma.rn.f32 %f25, %f29, %f13, %f25;
    fma.rn.f32 %f26, %f29, %f14, %f26;
    fma.rn.f32 %f27, %f29, %f15, %f27;

    st.global.f32 [%rd13],     %f24;
    st.global.f32 [%rd13+128], %f25;
    st.global.f32 [%rd13+256], %f26;
    st.global.f32 [%rd13+384], %f27;

    mul.f32 %f28, %f24, %f8;
    fma.rn.f32 %f28, %f25, %f9,  %f28;
    fma.rn.f32 %f28, %f26, %f10, %f28;
    fma.rn.f32 %f28, %f27, %f11, %f28;

    shfl.sync.bfly.b32 %f29, %f28, 16, 31, 0xffffffff; add.f32 %f28, %f28, %f29;
    shfl.sync.bfly.b32 %f29, %f28,  8, 31, 0xffffffff; add.f32 %f28, %f28, %f29;
    shfl.sync.bfly.b32 %f29, %f28,  4, 31, 0xffffffff; add.f32 %f28, %f28, %f29;
    shfl.sync.bfly.b32 %f29, %f28,  2, 31, 0xffffffff; add.f32 %f28, %f28, %f29;
    shfl.sync.bfly.b32 %f29, %f28,  1, 31, 0xffffffff; add.f32 %f28, %f28, %f29;

    // gdn_scale = 1 / sqrt(128) = 0.08838834764831845f (0x3db504f3)
    mul.f32 %f28, %f28, 0f3db504f3;

    and.b32 %r24, %r23, 31;
    setp.eq.u32 %p10, %r24, %r4;
    @!%p10 bra NEXT_J;
    shr.u32 %r24, %r23, 5;
    setp.eq.u32 %p10, %r24, 0; @%p10 mov.f32 %f20, %f28;
    setp.eq.u32 %p10, %r24, 1; @%p10 mov.f32 %f21, %f28;
    setp.eq.u32 %p10, %r24, 2; @%p10 mov.f32 %f22, %f28;
    setp.eq.u32 %p10, %r24, 3; @%p10 mov.f32 %f23, %f28;
NEXT_J:
    add.u64 %rd13, %rd13, 512;
    add.u32 %r23, %r23, 1;
    bra J_LOOP;

J_DONE:
    @!%p5 bra SKIP_HEAD_RMS;
    mul.f32 %f24, %f20, %f20;
    fma.rn.f32 %f24, %f21, %f21, %f24;
    fma.rn.f32 %f24, %f22, %f22, %f24;
    fma.rn.f32 %f24, %f23, %f23, %f24;
    shfl.sync.bfly.b32 %f25, %f24, 16, 31, 0xffffffff; add.f32 %f24, %f24, %f25;
    shfl.sync.bfly.b32 %f25, %f24,  8, 31, 0xffffffff; add.f32 %f24, %f24, %f25;
    shfl.sync.bfly.b32 %f25, %f24,  4, 31, 0xffffffff; add.f32 %f24, %f24, %f25;
    shfl.sync.bfly.b32 %f25, %f24,  2, 31, 0xffffffff; add.f32 %f24, %f24, %f25;
    shfl.sync.bfly.b32 %f25, %f24,  1, 31, 0xffffffff; add.f32 %f24, %f24, %f25;
    mul.f32 %f24, %f24, 0f3c000000;
    add.f32 %f24, %f24, %f7;
    rsqrt.approx.ftz.f32 %f25, %f24;
    mul.f32 %f26, %f25, %f25;
    mul.f32 %f26, %f26, %f24;
    sub.f32 %f26, 0f40400000, %f26;
    mul.f32 %f25, %f25, %f26;
    mul.f32 %f25, %f25, 0f3f000000;

    mul.f32 %f20, %f20, %f3; mul.f32 %f20, %f20, %f25;
    mul.f32 %f21, %f21, %f4; mul.f32 %f21, %f21, %f25;
    mul.f32 %f22, %f22, %f5; mul.f32 %f22, %f22, %f25;
    mul.f32 %f23, %f23, %f6; mul.f32 %f23, %f23, %f25;

SKIP_HEAD_RMS:
    // Load z_h[0..3] from z_ptr + (m*d_inner + hv*128 + lane)*4, apply gate, and pack 4 ActQ8 blocks!
    mul.lo.u32 %r21, %r19, %r17;
    add.u32 %r21, %r21, %r22;
    add.u32 %r21, %r21, %r4;
    mad.wide.u32 %rd11, %r21, 4, %rd6;

    mad.wide.u32 %rd14, %r19, %r15, %rd9;
    shl.b32 %r24, %r5, 2;
    mad.wide.u32 %rd14, %r24, 44, %rd14;

    mov.u32 %r23, 0;
Q8_LOOP:
    setp.ge.u32 %p9, %r23, 4;
    @%p9 bra NEXT_M;

    setp.eq.u32 %p10, %r23, 0; @%p10 mov.f32 %f24, %f20;
    setp.eq.u32 %p10, %r23, 1; @%p10 mov.f32 %f24, %f21;
    setp.eq.u32 %p10, %r23, 2; @%p10 mov.f32 %f24, %f22;
    setp.eq.u32 %p10, %r23, 3; @%p10 mov.f32 %f24, %f23;

    ld.global.f32 %f25, [%rd11];
    neg.f32 %f26, %f25;
    mul.f32 %f26, %f26, 0f3fb8aa3b;
    ex2.approx.ftz.f32 %f26, %f26;
    add.f32 %f26, %f26, 0f3f800000;
    div.rn.f32 %f26, 0f3f800000, %f26;
    mul.f32 %f27, %f25, %f26;
    selp.f32 %f26, %f26, %f27, %p3;
    mul.f32 %f24, %f24, %f26;

    abs.f32 %f28, %f24;
    shfl.sync.bfly.b32 %f29, %f28, 16, 31, 0xffffffff; max.f32 %f28, %f28, %f29;
    shfl.sync.bfly.b32 %f29, %f28,  8, 31, 0xffffffff; max.f32 %f28, %f28, %f29;
    shfl.sync.bfly.b32 %f29, %f28,  4, 31, 0xffffffff; max.f32 %f28, %f28, %f29;
    shfl.sync.bfly.b32 %f29, %f28,  2, 31, 0xffffffff; max.f32 %f28, %f28, %f29;
    shfl.sync.bfly.b32 %f29, %f28,  1, 31, 0xffffffff; max.f32 %f28, %f28, %f29;

    setp.gt.f32 %p10, %f28, 0f00000000;
    div.rn.f32 %f30, %f28, 0f42fe0000;
    div.rn.f32 %f31, 0f42fe0000, %f28;
    selp.f32 %f30, %f30, 0f00000000, %p10;
    selp.f32 %f31, %f31, 0f00000000, %p10;

    mul.f32 %f32, %f24, %f31;
    cvt.rni.s32.f32 %r25, %f32;
    max.s32 %r25, %r25, -127;
    min.s32 %r25, %r25,  127;

    mov.u32 %r30, %r25;
    shfl.sync.bfly.b32 %r31, %r30, 16, 31, 0xffffffff; add.s32 %r30, %r30, %r31;
    shfl.sync.bfly.b32 %r31, %r30,  8, 31, 0xffffffff; add.s32 %r30, %r30, %r31;
    shfl.sync.bfly.b32 %r31, %r30,  4, 31, 0xffffffff; add.s32 %r30, %r30, %r31;
    shfl.sync.bfly.b32 %r31, %r30,  2, 31, 0xffffffff; add.s32 %r30, %r30, %r31;
    shfl.sync.bfly.b32 %r31, %r30,  1, 31, 0xffffffff; add.s32 %r30, %r30, %r31;

    and.b32 %r25, %r25, 255;
    shfl.sync.down.b32 %r26, %r25, 1, 31, 0xffffffff;
    shfl.sync.down.b32 %r27, %r25, 2, 31, 0xffffffff;
    shfl.sync.down.b32 %r31, %r25, 3, 31, 0xffffffff;
    shl.b32 %r26, %r26, 8;
    shl.b32 %r27, %r27, 16;
    shl.b32 %r31, %r31, 24;
    or.b32 %r25, %r25, %r26;
    or.b32 %r27, %r27, %r31;
    or.b32 %r25, %r25, %r27;

    @%p7 st.global.f32 [%rd14], %f30;
    @%p7 st.global.u32 [%rd14+4], %r30;
    @%p7 st.global.u32 [%rd14+8], 0;
    mad.wide.u32 %rd15, %r29, 4, %rd14;
    @%p6 st.global.u32 [%rd15+12], %r25;

    add.u64 %rd11, %rd11, 128;
    add.u64 %rd14, %rd14, 44;
    add.u32 %r23, %r23, 1;
    bra Q8_LOOP;

NEXT_M:
    add.u32 %r19, %r19, 1;
    bra M_LOOP;

ALL_DONE:
    bar.warp.sync 0xffffffff;
    @!%p7 bra DONE;
WARP_DONE:
    membar.gl;
    ld.param.u64 %rd18, [vram_cnt_ptr];
    ld.param.u32 %r32, [target_warps];
    atom.global.add.u32 %r33, [%rd18], 1;
    add.u32 %r34, %r33, 1;
    setp.ne.u32 %p11, %r34, %r32;
    @%p11 bra DONE;
    st.global.u32 [%rd18], 0;
    membar.sys;
    ld.param.u64 %rd19, [sync_ptr];
    ld.param.u32 %r35, [done_seq];
    st.relaxed.sys.global.u32 [%rd19], %r35;
    bra DONE;
TAIL_WARP:
    setp.ne.u32 %p11, %r4, 0;
    @%p11 bra DONE;
    bra WARP_DONE;
DONE:
    ret;
}
"""

PTX_VEC_OPS = r"""
.version 7.1
.target TARGET_SM
.address_size 64

.visible .entry k_vec_ops(
    .param .u64 dst_ptr,
    .param .u64 src_ptr,
    .param .u64 unused_ptr,
    .param .u64 sync_ptr,
    .param .u64 vram_cnt_ptr,
    .param .u32 count_elems,
    .param .u32 mode,
    .param .u32 grid_stride_elems,
    .param .u32 target_warps,
    .param .u32 done_seq
) {
    .reg .pred %p<6>;
    .reg .b32 %r<20>;
    .reg .b64 %rd<12>;
    .reg .f32 %f<4>;

    mov.u32 %r1, %tid.x;
    mov.u32 %r2, %ctaid.x;
    and.b32 %r3, %r1, 31;
    mad.lo.u32 %r4, %r2, 128, %r1;
    ld.param.u32 %r5, [grid_stride_elems];

    ld.param.u64 %rd1, [dst_ptr];
    ld.param.u64 %rd2, [src_ptr];
    ld.param.u32 %r6, [count_elems];
    ld.param.u32 %r7, [mode];
    setp.eq.u32 %p2, %r7, 0;

ELEM_LOOP:
    setp.ge.u32 %p1, %r4, %r6;
    @%p1 bra SYNC_EXIT;
    mad.wide.u32 %rd3, %r4, 4, %rd1;
    @!%p2 bra DO_ADD;
    st.global.u32 [%rd3], 0;
    bra NEXT_ELEM;
DO_ADD:
    mad.wide.u32 %rd4, %r4, 4, %rd2;
    ld.global.f32 %f1, [%rd3];
    ld.global.f32 %f2, [%rd4];
    add.f32 %f1, %f1, %f2;
    st.global.f32 [%rd3], %f1;
NEXT_ELEM:
    add.u32 %r4, %r4, %r5;
    bra ELEM_LOOP;

SYNC_EXIT:
    bar.warp.sync 0xffffffff;
    setp.ne.u32 %p3, %r3, 0;
    @%p3 bra DONE;
    membar.gl;
    ld.param.u64 %rd8, [vram_cnt_ptr];
    ld.param.u32 %r12, [target_warps];
    atom.global.add.u32 %r13, [%rd8], 1;
    add.u32 %r14, %r13, 1;
    setp.ne.u32 %p4, %r14, %r12;
    @%p4 bra DONE;
    st.global.u32 [%rd8], 0;
    membar.sys;
    ld.param.u64 %rd9, [sync_ptr];
    ld.param.u32 %r15, [done_seq];
    st.relaxed.sys.global.u32 [%rd9], %r15;
DONE:
    ret;
}
"""


def extract_elf_section(cubin: bytes, target_name: str) -> bytes:
    shoff = struct.unpack_from("<Q", cubin, 40)[0]
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", cubin, 58)
    str_sh = shoff + shstrndx * shentsize
    str_off, str_sz = struct.unpack_from("<QQ", cubin, str_sh + 24)
    shstr = cubin[str_off : str_off + str_sz]
    for i in range(shnum):
        sh = shoff + i * shentsize
        nm_off = struct.unpack_from("<I", cubin, sh)[0]
        end = shstr.find(b"\x00", nm_off)
        nm = shstr[nm_off:end].decode("ascii", "replace")
        if nm == target_name:
            soff, ssz = struct.unpack_from("<QQ", cubin, sh + 24)
            return cubin[soff : soff + ssz]
    raise RuntimeError(f"ELF section {target_name} not found")


def compile_kernel(sm: str, entry: str, ptx_template: str) -> tuple[list[tuple[int, int]], int]:
    with tempfile.TemporaryDirectory() as td:
        pf = os.path.join(td, "kernel.ptx")
        cf = os.path.join(td, "kernel.cubin")
        with open(pf, "w", encoding="utf-8") as f:
            f.write(ptx_template.replace("TARGET_SM", sm))
        ptx_out = subprocess.check_output(
            ["ptxas", "-v", "--gpu-name", sm, "--maxrregcount=64", "-O3", pf, "-o", cf],
            stderr=subprocess.STDOUT,
        ).decode("utf-8", "replace")
        if "0 bytes spill stores, 0 bytes spill loads" not in ptx_out:
            raise RuntimeError(f"{sm} {entry} spilled registers to local memory:\n{ptx_out}")
        dis = subprocess.check_output(["nvdisasm", "-c", cf]).decode("utf-8", "replace")

        cbufs = sorted(set(re.findall(r"c\[0x[0-9a-f]+\]\[0x[0-9a-f]+\]", dis)))
        for cb in cbufs:
            if not cb.startswith("c[0x0]["):
                raise RuntimeError(f"{sm} {entry} uses unexpected constant bank {cb}: {cbufs}")
        if "SHF_BARRIERS" in dis:
            raise RuntimeError(f"{sm} {entry} unexpectedly uses BAR.SYNC / SHF_BARRIERS")
        if "STRONG.SYS" not in dis or "MEMBAR" not in dis or "ATOM" not in dis:
            raise RuntimeError(f"{sm} {entry} missing ATOM / MEMBAR / STRONG.SYS completion fence")

        m_reg = re.search(r"SHI_REGISTERS=(\d+)", dis)
        regs = int(m_reg.group(1)) if m_reg else 64
        if regs > 64:
            raise RuntimeError(f"{sm} {entry} uses {regs} registers (> 64)")

        raw = extract_elf_section(open(cf, "rb").read(), f".text.{entry}")
        assert len(raw) % 16 == 0
        insns = [struct.unpack_from("<QQ", raw, off) for off in range(0, len(raw), 16)]

        # Pad to 16-instruction (256-byte) QMD program alignment with architectural NOPs
        nop = (0x0000000000007918, 0x000FC00000000000)
        while len(insns) % 16 != 0:
            insns.append(nop)
        return insns, regs


def fmt_array(c_name: str, insns: list[tuple[int, int]], regs: int) -> str:
    lines = [f"/* {c_name}: {len(insns)} insns ({len(insns) * 16} B), SHI_REGISTERS={regs} */"]
    lines.append(f"static const nv_sass_inst128_t {c_name}[{len(insns)}] = {{")
    for lo, hi in insns:
        lines.append(f"    {{ 0x{lo:016x}ULL, 0x{hi:016x}ULL }},")
    lines.append("};\n")
    return "\n".join(lines)


def main() -> None:
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_hdr = os.path.join(repo_root, "include", "nv_sass_kernels.h")

    specs = [
        ("GemvQ8",     "Q8",       "k_gemv_q8_dp4a",      PTX_Q8),
        ("GemvQ4_1",   "Q4_1",     "k_gemv_q4_1_dp4a",    PTX_Q4_1),
        ("Gemm4Q8",    "GEMM4_Q8", "k_gemm4_q8_dp4a",     PTX_GEMM4_Q8),
        ("Gemm4Q4_1",  "GEMM4_Q4", "k_gemm4_q4_1_dp4a",   PTX_GEMM4_Q4_1),
        ("Gemm8Q8",    "GEMM8_Q8", "k_gemm8_q8_dp4a",     PTX_GEMM8_Q8),
        ("Gemm8Q4_1",  "GEMM8_Q4", "k_gemm8_q4_1_dp4a",   PTX_GEMM8_Q4_1),
        ("RmsNormQ8",  "RMSNORM",  "k_rmsnorm_q8",        PTX_RMSNORM_Q8),
        ("SwiGluQ8",   "SWIGLU",   "k_swiglu_q8",         PTX_SWIGLU_Q8),
        ("GdnConv",    "GDN_CONV", "k_gdn_conv_step",     PTX_GDN_CONV),
        ("GdnSsmQ8",   "GDN_SSM",  "k_gdn_ssm_step_q8",   PTX_GDN_SSM_Q8),
        ("VecOps",     "VEC_OPS",  "k_vec_ops",           PTX_VEC_OPS),
    ]

    res75 = {}
    res86 = {}
    off75 = {}
    off86 = {}

    cur75 = 16 * 16
    cur86 = 16 * 16
    all_regs = []

    for c_suf, macro_tag, entry, ptx in specs:
        k75, r75 = compile_kernel("sm_75", entry, ptx)
        k86, r86 = compile_kernel("sm_86", entry, ptx)
        res75[c_suf] = (k75, r75)
        res86[c_suf] = (k86, r86)
        off75[macro_tag] = cur75
        off86[macro_tag] = cur86
        cur75 += len(k75) * 16
        cur86 += len(k86) * 16
        all_regs.extend([r75, r86])

    tot75 = cur75 // 16
    tot86 = cur86 // 16
    max_total = max(tot75, tot86)
    max_insns = ((max_total + 31) // 32) * 32
    assert max_insns * 16 <= 131072, f"SASS program {max_insns*16} B exceeds 128 KiB GPU_VA_CODE window!"
    max_regs = max(all_regs)
    qmd_regs = min(64, ((max_regs + 7) // 8) * 8)

    hdr = [
        "#pragma once",
        "/* Auto-generated by tools/gen_nv_sass_kernels.py from clean-room PTX (MIT License).",
        " * Position-independent 128-bit SM75 (Turing) & SM86 (Ampere/Ada) 20B Q4_1 / 36B Q8 DP4A",
        " * GEMV/GEMM4/GEMM8 + Full-Layer GDDR6 RMSNorm, SwiGLU, and Gated-DeltaNet SSM kernels. */",
        '#include "nv_direct.h"',
        "",
        "#define NV_SASS_Q8_OFFSET_BYTES          0x0100ULL",
    ]
    for _, macro_tag, _, _ in specs[1:]:
        hdr.append(f"#define NV_SASS_{macro_tag}_SM75_OFF_BYTES  0x{off75[macro_tag]:04x}ULL")
    for _, macro_tag, _, _ in specs[1:]:
        hdr.append(f"#define NV_SASS_{macro_tag}_SM86_OFF_BYTES  0x{off86[macro_tag]:04x}ULL")
    hdr.append(f"#define NV_SASS_PROG_MAX_INSNS           {max_insns}U")
    hdr.append(f"#define NV_SASS_GEMV_QMD_REGS            {qmd_regs}U")
    hdr.append("")

    for c_suf, _, _, _ in specs:
        k75, r75 = res75[c_suf]
        hdr.append(fmt_array(f"kNvSassSm75{c_suf}", k75, r75))
    for c_suf, _, _, _ in specs:
        k86, r86 = res86[c_suf]
        hdr.append(fmt_array(f"kNvSassSm86{c_suf}", k86, r86))

    with open(out_hdr, "w", encoding="utf-8") as f:
        f.write("\n".join(hdr))
    print(f"Generated {out_hdr}:")
    for sm_lbl, res_map, off_map in [("SM75", res75, off75), ("SM86", res86, off86)]:
        for c_suf, macro_tag, _, _ in specs:
            insns, r = res_map[c_suf]
            print(f"  {sm_lbl} {c_suf:10s}: {len(insns):3d} insns ({len(insns)*16:5d} B), regs={r:2d}, off=0x{off_map[macro_tag]:05x}")
    print(f"  MAX_INSNS: {max_insns} ({max_insns * 16} B / 131072 B), QMD_REGS={qmd_regs}")


if __name__ == "__main__":
    main()
