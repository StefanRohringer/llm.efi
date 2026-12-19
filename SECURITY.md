# Security Policy

## Scope & Hardware Safety Notice
`llm.efi` runs directly in **64-bit Ring-0** with direct PCIe MMIO, DMA, and UEFI memory-map access — there is no host operating system, IOMMU policy, or process isolation layer between the kernel and physical hardware.

- **Use dedicated hardware / test USB drives.** Always double-check target block devices before running `dd`.
- **Do not expose this software to untrusted networks.** There is no network stack included in this lean build.
- **Zero binary firmware redistribution.** Never commit or publish NVIDIA firmware blobs (`*.bin`), disk images (`*.img`/`*.iso`), or LLM checkpoints (`*.gguf`).

## Reporting a Vulnerability
If you discover a memory-safety, bootloader, DMA, or firmware-handling bug, please open a **GitHub Security Advisory** (private vulnerability report) on the repository instead of a public issue containing exploit steps.
