# Porting & Testing Additional NVIDIA GPUs

Only the **GeForce RTX 2070 SUPER (`TU104`, `10de:1e84`)** has been verified on physical UEFI hardware so far. The codebase already contains clean-room mappings for additional Turing (`TU102`, `TU106`, `TU116`), Ampere (`GA10x`), and Ada (`AD10x`) GPUs — this guide shows exactly where to look when testing or fixing them.

## 1. Check PCI Device ID & Chip Architecture Mapping
In [`arch/x86_64/nv_direct.c`](arch/x86_64/nv_direct.c):
- `decode_nvidia_model()` maps PCI Device ID (`dev_id`) and `NV_PMC_BOOT_0` chip ID (`chip_id`) to human-readable names and default VRAM sizes.
- `select_nvfw_arch_for_chip()` selects the firmware bundle mask (`NVFW_ARCH_TU10X`, `NVFW_ARCH_TU11X`, `NVFW_ARCH_GA100`, `NVFW_ARCH_GA10X`, `NVFW_ARCH_AD10X`).
- `assign_rm_classes_for_arch()` assigns the GSP-RM channel classes:
  - **Turing (`TU10x` / `TU11x`):** `0xC46F` (GPFIFO), `0xC5C0` (Compute), `0xC5B5` (Copy Engine), `QMDv02_03`
  - **Ampere (`GA10x` / `GA100`):** `0xC56F` (GPFIFO), `0xC7C0` (Compute), `0xC7B5` (Copy Engine), `QMDv03_00`
  - **Ada (`AD10x`):** `0xC56F` (GPFIFO), `0xC9C0` (Compute), `0xC7B5` (Copy Engine), `QMDv03_00`

If your card shows up as `"NVIDIA GeForce RTX/GTX PCIe GPU"`, add its `dev_id` and expected VRAM size in `decode_nvidia_model()`.

## 2. Firmware Packaging (`NVFW.BIN`)
`tools/pack_nvidia_fw.py` reads locally installed signed blobs from `/lib/firmware/nvidia/`:
- Turing (`tu104` / `tu102` / `tu116`): `gsp`, `booter_load`, `booter_unload`, `bootloader`, `acr/ucode_ahesasc.bin`, `sec2/image.bin`, `gr/*`
- Ampere (`ga102`) & Ada (`ad102`): packed automatically by default (`make nvfw`)

Check the matched firmware mask and SHA-256 on target hardware via:
```text
llm.efi> nvgpu fw
```
> **Note:** On Turing (`TU104`), `GSP 535.113.01` is the verified baseline. Newer `550.x`/`580.x` firmware may alter `GspFwWprMeta` or RPC struct offsets — please report which version you tested!

## 3. Rebuilding `SM75` / `SM86` SASS Kernels (Optional)
Standard builds use the pre-generated header [`include/nv_sass_kernels.h`](include/nv_sass_kernels.h) and require **zero CUDA tools**.

If you modify PTX kernels or add a new target SM architecture in [`tools/gen_nv_sass_kernels.py`](tools/gen_nv_sass_kernels.py):
- Install CUDA Toolkit CLI tools (`ptxas` and `nvdisasm`) locally on your build machine.
- Re-run `python3 tools/gen_nv_sass_kernels.py` to regenerate `include/nv_sass_kernels.h`.
- Verify position independence (zero relocations, zero local spills) with `make test` (`nvgpu sass`).
- Commit the regenerated `include/nv_sass_kernels.h` alongside your generator change — never commit CUDA Toolkit files.

## 4. Recommended Hardware Test Sequence
1. Disable **Secure Boot**, enable **Above 4G Decoding** (and test *Resizable BAR* ON/OFF if boot stalls).
2. Boot with a small smoke-test model (e.g. `Qwen3-4B`) and COM1 serial logging if available.
3. Run:
   ```text
   llm.efi> nvgpu
   llm.efi> nvgpu fw
   llm.efi> nvgpu gmmu
   llm.efi> nvgpu sass
   llm.efi> nvgpu boot
   ```
4. Open a [GPU Hardware Test Report](.github/ISSUE_TEMPLATE/gpu-report.yml) issue with the results!
