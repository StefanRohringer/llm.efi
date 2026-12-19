# llm.efi

[![CI](https://github.com/StefanRohringer/llm.efi/actions/workflows/ci.yml/badge.svg)](https://github.com/StefanRohringer/llm.efi/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-0EA5E9.svg)](LICENSE)
[![GPU: NVIDIA Turing SM75](https://img.shields.io/badge/NVIDIA-Turing%20SM75%20Verified-FF6B2B.svg)](#hardware-compatibility-matrix)
[![Runtime: Zero OS / Zero CUDA](https://img.shields.io/badge/Runtime-UEFI%20Bare--Metal%20%7C%20Zero%20OS-10B981.svg)](#architecture)

**Boot an LLM straight from a USB stick on an NVIDIA Turing GPU (`SM75`) — zero Linux, zero Windows, zero CUDA, zero `libc`.**

Cold-boot an `x86_64` UEFI PC directly into a **3-tier Aerospace Glass Cockpit** running **`Qwen3.5-9B` (`Q4_K_M`)** on GDDR6 VRAM at **`41.6 tok/s` (`PEAK 41.7 tok/s`, `30–32 °C`, `4,797 / 8,192 MiB` VRAM)** — powered by a clean-room bare-metal **GSP-RM `535.113.01`**, **5-level `GMMU v2`**, **Copy-Engine DMA (`0xC5B5`)**, and **128-bit `SM75` DP4A SASS (`0xC5C0`)** engine compiled into a **`2.8 MB` ELF64** kernel and **`13 KB` UEFI PE32+ bootloader**.

![llm.efi — Bare-Metal UEFI USB LLM on NVIDIA Turing (SM75), featuring real RTX 2070 SUPER capture at 41.6 tok/s](docs/llm-efi-hero.png)

> **100% real-hardware proof:** The card above embeds the perspective-straightened photo of a physical **GeForce RTX 2070 SUPER (`TU104`, `10de:1e84`)** cold-booted from USB into `llm.efi` running **`Qwen3.5-9B` (`Q4_K_M`)** at **`41.6–41.7 tok/s` (`30–32 °C`)** — zero text or metrics altered.  
> **Full 93 s cold-boot video (metadata-free, 8.2 MiB):** [`docs/llm-efi-rtx2070s-demo.mp4`](docs/llm-efi-rtx2070s-demo.mp4) · **Standalone hardware photo:** [`docs/rtx2070s-live-hardware.jpg`](docs/rtx2070s-live-hardware.jpg)

<details>
<summary>Clean 1920×1080 OVMF UEFI UI Preview (CPU/AVX2 host fallback mode)</summary>

![llm.efi Aerospace Glass Cockpit (1920x1080 OVMF UEFI preview; host fallback mode)](docs/cockpit-preview.png)

*Captured in headless OVMF UEFI at `1920×1080` (`NVFW.BIN`, `5/5 GMMU v2`, and `SM75` SASS QMD verified; no PCIe GPU attached).*
</details>

---

## Verified Real-Hardware Benchmarks (`RTX 2070 SUPER / TU104 / 10de:1e84`)

Measured on physical hardware (`Intel Core i7-9700KF`, `NVIDIA GeForce RTX 2070 SUPER 8 GiB`, `PCIe Gen3 x16`, GSP-RM `535.113.01`, booted straight from USB via UEFI with zero OS and zero network):

| Model | Quant | GDDR6 Staged | Parity Oracle | Speed (`decode`) | TTFT | Die Temp | Notes |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Qwen3.5-9B`** | `Q4_K_M` | `4,797 / 8,192 MiB` (423 matrices) | **14/14 PASSED** (`min cos = 0.9965`) | **`41.6 tok/s`** (`PEAK 41.7`) | `201–236 ms` | `30–32 °C` | Recommended flagship model for 8 GiB Turing |
| `Qwen3-4B-abliterated` | `Q2_K` | `2,408 / 8,192 MiB` (333 matrices) | **13/13 PASSED** (`min cos = 0.9977`) | `66–101 tok/s` (`PEAK 107.7`, `SP+340`) | `105–135 ms` | `35 °C` | Fast smoke test; `Q2_K` quality is limited compared to `Q4_K_M` |

---

## Hardware Compatibility Matrix

> **Transparency rule:** Only hardware directly booted and verified on physical silicon is marked verified. Additional PCI device IDs exist in `arch/x86_64/nv_direct.c` as clean-room mappings and have **not** yet been tested on real cards — PRs and field reports are very welcome!

| Architecture | GPU / Chip | PCI Device ID | Status |
| :--- | :--- | :--- | :--- |
| **Turing (`SM75`)** | **GeForce RTX 2070 SUPER (`TU104`)** | `0x1E84` | **Verified on real hardware** (`GSP 535.113.01`, `0xC46F/0xC5C0/0xC5B5`, `41.6 tok/s` on `Qwen3.5-9B Q4_K_M`) |
| Turing (`SM75`) | RTX 2080 SUPER / 2080 (`TU104`) | `0x1E81`, `0x1E82`, `0x1E87` | ID mapped — **untested, PRs welcome** |
| Turing (`SM75`) | RTX 2080 Ti (`TU102`) | `0x1E04`, `0x1E07` | ID mapped — **untested, PRs welcome** |
| Turing (`SM75`) | RTX 2070 / 2060 SUPER / 2060 (`TU106`) | `0x1F02`, `0x1F06`, `0x1F07`, `0x1F08` | ID mapped — **untested, PRs welcome** |
| Turing (`SM75`) | GTX 1660 Ti / SUPER (`TU116`) | `0x2182`, `0x2184` | ID mapped — **untested, PRs welcome** |
| Ampere (`SM86`) | RTX 30xx (`GA10x`) | `0x17x` class mask | Firmware/SASS scaffold — **untested, PRs welcome** |
| Ada (`SM89`) | RTX 40xx (`AD10x`) | `0x19x` class mask | Firmware/SASS scaffold — **untested, PRs welcome** |

No NVIDIA GPU detected? Execution falls back cleanly to multi-core CPU `AVX2/FMA3` (or `SSE2` / scalar).

---

## Architecture

```text
UEFI Firmware (BIOS -> USB GPT/FAT32)
  └─ /EFI/BOOT/BOOTX64.EFI  (13 KB, RIP-relative PE32+, zero GRUB, zero gnu-efi)
       ├─ Streams /BOOT/MODEL.G00..G15 (<= 2 GiB FAT32 chunks) -> High-RAM (>= 4 GiB)
       ├─ Loads   /BOOT/NVFW.BIN       (locally packed from user's /lib/firmware/nvidia)
       ├─ Sets    32-bit UEFI GOP linear framebuffer + copies ACPI RSDP
       └─ ExitBootServices() -> jumps straight into /BOOT/LLMEFI64.ELF (2.8 MB ELF64)
            ├─ arch/x86_64/nv_direct.c     BAR0/BAR1 WC -> FWSEC-FRTS -> SEC2 -> GSP-RM (Radix3)
            │                              -> 5-level GMMU v2 -> GPFIFO/Compute/Copy (C46F/C5C0/C5B5)
            ├─ include/nv_sass_kernels.h   Pre-generated 128-bit SM75/SM86 DP4A SASS kernels
            ├─ tensor/gguf_engine.cpp      Freestanding GGUF v3 + GDDR6 1-doorbell pipeline
            ├─ arch/x86_64/xhci_hid.c      Bare-metal PCIe xHCI USB keyboard & mouse driver
            └─ arch/x86_64/gop_term.c      3-tier Aerospace Glass Cockpit + floating mouse dock
```

### Why bare-metal Turing (`SM75`) is notable
- Prior bare-metal UEFI USB LLM projects (such as `alesha-pro/llm.asm`) focused on **Ampere (`SM86` / RTX 3090)**.
- Turing (`TU10x` / `SM75`) was the **first NVIDIA generation with a GSP** (`gsp_tu10x.bin`), enabling OS-free cold boot without re-implementing pre-GSP Falcon clock/PMU initialization from scratch — yet requiring its own `R535` RPC offsets, Turing channel classes (`0xC46F` / `0xC5C0` / `0xC5B5`), and `SM75` 128-bit SASS kernels.

### Zero bloat
Stripped strictly to the boot-to-token path: **no** window manager, **no** browser, **no** audio stack, **no** HTTP server, **no** in-kernel compiler, **no** `libc`, **no** `libm`, and **no** bundled binaries or weights.

---

## Quick Start

### 1. Build host prerequisites (Ubuntu / Debian)
```bash
sudo apt install -y build-essential python3 qemu-system-x86 ovmf
```
> **`ptxas` / `nvdisasm` are NOT required to compile.** The pre-generated 128-bit SASS header [`include/nv_sass_kernels.h`](include/nv_sass_kernels.h) is checked into the repo; CUDA tools are only needed if you modify and re-run `tools/gen_nv_sass_kernels.py`.

### 2. Compile kernel & UEFI bootloader + run headless self-test
```bash
make all
make test
```
`make test` boots headlessly in QEMU/KVM, brings up all SMP cores, runs the SIMD benchmark, executes the 5-level `GMMU v2` page-table self-test (`5/5 PASSED`), assembles and verifies the 128-bit `SM75/SM86` SASS QMD pushbuffer, and shuts down cleanly.

### 3. Pack NVIDIA firmware locally (never redistributed!)
This repository ships **zero** NVIDIA firmware binaries. Pack them locally from your own `/lib/firmware/nvidia/` installation (any redistribution of images containing NVIDIA firmware must comply with `LICENCE.nvidia`):
```bash
# Turing-only bundle (~23 MiB)
make nvfw-tu10x

# Or multi-gen bundle (TU10x + TU11x + GA10x + AD10x, ~59 MiB)
make nvfw
```

### 4. Create a bootable UEFI USB image (with any GGUF model)
Models larger than FAT32's 4 GiB limit are automatically split into `<= 2 GiB` chunks (`MODEL.G00..G15`) and reassembled seamlessly in High-RAM:
```bash
make usb-img MODEL=/path/to/Qwen3.5-9B-Q4_K_M.gguf
```
Flash `build/llm_efi.img` to a dedicated USB drive *(double-check the target device first!)*:
```bash
sudo dd if=build/llm_efi.img of=/dev/sdX bs=4M status=progress && sync
```
**Required UEFI BIOS settings:** Disable *Secure Boot* and enable *Above 4G Decoding* (and *Resizable BAR* if available).

### 5. Supported GGUF architectures
- **Tested on hardware:** `Qwen3.5-9B` (`Q4_K_M`), `Qwen3-4B` (`Q2_K`).
- **Supported in engine:** `Q4_0`, `Q4_1`, `Q8_0`, `Q2_K..Q6_K`, `IQ*`, `BF16`, `F16`, `F32`, `PTQ1_0`, and `Qwen3` / `Qwen3.5` (Gated-DeltaNet SSM) / `Llama`.
- **Known limitation:** `Qwen4-35B-A3B` requires an external Layer-1 `PLE` USB reader, which is omitted in this lean build.

---

## Console Commands & Dock Actions

| Dock Button | Command | Action |
| :---: | :--- | :--- |
| `STATUS` | `nvgpu` | PCIe link, BAR0 die temp, VRAM & bandwidth telemetry |
| `IGNITE GPU` | `nvgpu boot` | Cold-boot signed GSP-RM/SEC2 firmware & open `0xC5C0`/`0xC5B5` channels |
| `GMMU` | `nvgpu gmmu` | Run 5-level `GMMU v2` page-table self-test |
| `SASS` | `nvgpu sass` | Assemble & verify 128-bit `SM75`/`SM86` DP4A SASS + QMD |
| `BENCH` | `bench` | Run live CPU `AVX2`/`SSE2`/`Q8` benchmark & update the `SYSTEM` radial dial |
| `RESET` | `reset` | Clear conversation KV-cache |
| `CLEAR` | `clear` | Clear console deck |
| `HELP` | `help` | List commands (`nvgpu fw`, `nvgpu top`, `smp`, `mem`, `kbd qwertz\|qwerty`, `poweroff`) |

Type any natural-language prompt directly at `llm.efi> ` to chat with the loaded model (`ESC` aborts generation). The default system prompt is a single concise sentence that matches the user's language.

---

## Repository Layout

```text
llm.efi/
├── .github/       # CI workflow (build + QEMU test + binary hygiene) & GPU report template
├── arch/x86_64/   # boot.S, isr.S, ap_trampoline.S, uefi_boot.c, gop_term.c,
│                  # console.c, idt.c, smp.c, xhci_hid.c, mouse.c, nv_direct.c
├── docs/          # Hero banner, real-hardware photo, 93 s demo video, OVMF preview
├── include/       # Minimal freestanding headers + pre-generated nv_sass_kernels.h
├── kernel/        # main.c, memory.c, string.c, sha256.c
├── services/      # Minimal interactive shell (shell.c)
├── tensor/        # gguf_engine.cpp, iq_tables.h, simd_kernels.c
├── tools/         # build_uefi_loader.py, make_standalone_usb.py,
│                  # pack_nvidia_fw.py, gen_nv_sass_kernels.py
└── PORTING_GPU.md # Guide for testing/porting additional NVIDIA GPUs
```

---

## License, Security & Attributions

- **License:** [MIT License](LICENSE) — `Copyright (c) 2026 Stefan Rohringer`.
- **Contributing & GPU Porting:** See [CONTRIBUTING.md](CONTRIBUTING.md), [PORTING_GPU.md](PORTING_GPU.md), and the [GPU Hardware Test Report](.github/ISSUE_TEMPLATE/gpu-report.yml) template.
- **CI:** [`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs binary/secret hygiene checks, Python syntax verification, full kernel + UEFI build, and headless QEMU self-tests on every push and PR.
- **Security Policy:** See [SECURITY.md](SECURITY.md).
- **Third-Party Notices & Non-Redistribution Policy:** See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) (`ggml`/`llama.cpp`, `alesha-pro/llm.asm`, `PrismML PTQ1_0`, NVIDIA `open-gpu-kernel-modules`).
