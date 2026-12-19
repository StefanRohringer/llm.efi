# Contributing

Pull requests are especially welcome for **testing and fixing additional Turing (`TU102`, `TU106`, `TU116`), Ampere (`GA10x`), and Ada (`AD10x`) GPUs** on real UEFI hardware!

## Reporting a GPU Test
Please include:
1. Exact GPU model, chip codename, and PCI `Vendor:Device` ID (e.g. `10de:1e84`).
2. Motherboard / UEFI firmware version and whether *Above 4G Decoding* / *Resizable BAR* were enabled.
3. Firmware driver version packed into `NVFW.BIN` (e.g. `535.113.01` vs `550.x` vs `580.x`).
4. Output of `nvgpu fw`, `nvgpu boot`, `nvgpu gmmu`, and `nvgpu` (over COM1 serial or screen photo).
5. Model name/quantization and tokens/sec if inference ran.

## Ground Rules
- Never commit NVIDIA firmware binaries (`*.bin`), disk images (`*.img`/`*.iso`), or LLM weights (`*.gguf`).
- Never hardcode personal usernames, emails, tokens, or machine-specific paths (`/home/<user>/...`).
- If you modify `tools/gen_nv_sass_kernels.py`, note that regenerating `include/nv_sass_kernels.h` requires CUDA's `ptxas` and `nvdisasm`; commit the regenerated header alongside the generator change so standard builds stay CUDA-free.
