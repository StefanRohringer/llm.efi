# Third-Party Notices, Provenance & License Disclosures

`llm.efi` is an independent, clean-room bare-metal `x86_64` UEFI kernel and GPU inference engine written in freestanding C17, C++20, and `x86_64` assembly, released under the **MIT License** ([LICENSE](LICENSE)).

To ensure complete legal clarity, auditability, and license compliance, this document records every external format specification, architectural reference, vendored constant table, and optional local host tool used by this project.

---

## 1. Summary of License Compatibility

| Component / Reference | Relationship | Upstream License | Redistributed in Repo? |
| :--- | :--- | :--- | :--- |
| Kernel, UEFI loader, `gop_term.c`, `xhci_hid.c`, `nv_direct.c`, `gen_nv_sass_kernels.py`, `gguf_engine.cpp` | Original clean-room source code | **MIT** | Yes (source) |
| `ggml` / `llama.cpp` GGUF v3, K-Quants & `IQ` grids | Binary format interoperability & lookup tables (`tensor/iq_tables.h`) | **MIT** | Yes (`tensor/iq_tables.h` under MIT) |
| `alesha-pro/llm.asm` | Architectural inspiration (Head-Major FP16 KV, `FAST_Q8`, bare-metal GSP-RM RPC, 5-level `GMMU v2`, 128-bit SASS/QMD, `nvtop` HUD) | **MIT** | No code copied; clean-room C17/C++20 |
| `PrismML` `PTQ1_0` ternary format | Binary tensor format interoperability (`GGML_PTQ1_0 = 143`) | **Apache-2.0** | Clean-room unpacker only (no upstream source) |
| NVIDIA `open-gpu-kernel-modules` | Public register offsets & GSP/Radix3/WPR metadata structs | **MIT** (dual-license option) | Clean-room C structs only |
| `include/font8x16.h` | Freestanding 8×16 monochrome ASCII (`0..127`) console glyph bitmap table | Public-domain / original bitmap table | Yes (header) |
| `include/nv_sass_kernels.h` | Pre-assembled 128-bit `SM75`/`SM86` machine code generated from clean-room PTX in `tools/gen_nv_sass_kernels.py` | **MIT** | Yes (header; zero CUDA SDK files) |
| NVIDIA GPU Firmware (`/lib/firmware/nvidia`) | Packed **locally** by the end user via `tools/pack_nvidia_fw.py` | `LICENCE.nvidia` (local host install) | **NO** (excluded via `.gitignore`) |
| External GGUF LLM Weights | Supplied **locally** by the end user when creating boot media | Model-specific (Apache-2.0 / MIT / etc.) | **NO** (excluded via `.gitignore`) |

**Zero GPL / LGPL / AGPL code** is included in or linked into `llm.efi`.

---

## 2. Full Verbatim Third-Party License Texts & Attributions

### A. `ggml` and `llama.cpp` (MIT License)
`tensor/gguf_engine.cpp` implements clean-room parsers and AVX2/FMA3/F16C SIMD kernels interoperable with the **GGUF v3** file format, K-quant block layouts, and Importance-Quantization (`IQ`) grids. `tensor/iq_tables.h` contains lookup grid constants derived from `ggml` / `llama.cpp` under the MIT License:

```text
MIT License

Copyright (c) 2023-2026 Georgi Gerganov and ggml / llama.cpp contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### B. `alesha-pro/llm.asm` (MIT License)
Several systems-engineering concepts — Head-Major `FP16` KV-cache layout, `FAST_Q8` AVX2 dot-product structure, bare-metal GSP-RM `MCTP/NVDM/VRPC` queueing, 5-level `GMMU v2` page tables, VBIOS `FWSEC-FRTS`, 128-bit SASS/QMD dispatch, and bare-metal `nvtop` telemetry — were inspired by architectural ideas demonstrated in `https://github.com/alesha-pro/llm.asm`, implemented cleanly from scratch in freestanding C17 and C++20:

```text
MIT License

Copyright (c) 2026 Alexey Fateev (alesha-pro) and llm.asm contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### C. NVIDIA `open-gpu-kernel-modules` (MIT License Option)
Hardware register offsets, Falcon PIO upload sequences, `nvfw_bin_hdr` (`0x10DE`) header layouts, `GspFwWprMeta` descriptors, and 4-level GSP `Radix3` page-table layouts in `arch/x86_64/nv_direct.c` are implemented cleanly from public hardware specifications documented in NVIDIA's dual-licensed (MIT/GPL-2.0) `open-gpu-kernel-modules`, used exclusively under the **MIT License** option:

```text
MIT License

Copyright (c) NVIDIA Corporation

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### D. `PrismML` `PTQ1_0` Ternary Format Specification (Apache License 2.0)
`tensor/gguf_engine.cpp` includes an independently implemented 256-bit AVX2 base-3 trit unpacker and Sylvester Fast Walsh-Hadamard Transform (`FWHT`) kernel interoperable with the `PTQ1_0` (`type = 143`) GGUF tensor specification published by PrismML Inc. No upstream source code is copied or redistributed.

```text
PrismML Bonsai / PTQ1_0 Tensor Specification
Copyright (c) PrismML Inc.
Licensed under the Apache License, Version 2.0:
https://www.apache.org/licenses/LICENSE-2.0
```

### E. `include/nv_sass_kernels.h` (Clean-Room PTX Output)
The pre-generated header `include/nv_sass_kernels.h` contains position-independent 128-bit `SM75`/`SM86` GPU machine-code words produced exclusively from our own MIT-licensed clean-room PTX source in `tools/gen_nv_sass_kernels.py`. No NVIDIA CUDA Toolkit headers, libraries, `ptxas`, or `nvdisasm` binaries are included or redistributed in this repository.

### F. `include/font8x16.h`
Contains a standalone 8×16 monochrome ASCII (`0..127`) bitmap font table with no external runtime dependencies or third-party copyright restrictions.

---

## 3. Strict Binary Non-Redistribution Policy

This repository **does not contain, host, or redistribute**:
- NVIDIA binary firmware blobs (`gsp_*.bin`, `booter_*.bin`, `ucode_*.bin`, `nvfw.bin`, `NVFW.BIN`)
- Bootable disk images (`*.img`, `*.iso`) or compiled firmware/kernel binaries (`*.efi`, `*.elf`)
- LLM model checkpoints (`*.gguf`, `*.pt`, `*.safetensors`, `*.nbn`, `*.G00..G15`)

`tools/pack_nvidia_fw.py` reads firmware strictly **locally** from the end user's own `/lib/firmware/nvidia/` directory solely to build local boot media on that machine. Anyone who redistributes packed USB images containing NVIDIA firmware must comply with `LICENCE.nvidia` from `linux-firmware`.

---

## 4. Academic References

- **Rotary Position Embeddings (RoPE):** J. Su et al., *"RoFormer: Enhanced Transformer with Rotary Position Embedding"*, 2021 (`arXiv:2104.09864`).
- **Gated DeltaNet Linear Attention:** S. Yang et al., *"Gated Delta Networks: Improving Mamba2 with Delta Rule"*, ICLR 2025 (`arXiv:2412.06464`).

---

## 5. Trademarks Disclaimer

Intel, Intel Core, Xeon, AMD, Ryzen, NVIDIA, GeForce, GTX, RTX, Turing, Ampere, Ada Lovelace, Blackwell, CUDA, UEFI, QEMU, Qwen, and Llama are registered trademarks or trademarks of their respective owners. `llm.efi` is an independent open-source project and is neither affiliated with nor endorsed by any hardware or AI model vendor.
