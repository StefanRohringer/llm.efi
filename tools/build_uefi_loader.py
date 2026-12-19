#!/usr/bin/env python3
"""
Builds 100% Standalone 64-Bit UEFI PE32+ Executable (`BOOTX64.EFI`) from `arch/x86_64/uefi_boot.c`
using standard `gcc` + `ld` + clean PE32+ (`IMAGE_SUBSYSTEM_EFI_APPLICATION = 10`) wrapper!
Verifies zero dynamic relocations so the RIP-relative x86_64 image runs at any UEFI load address.
"""
import struct
import subprocess
import sys
from pathlib import Path


def align_up(v: int, a: int) -> int:
    return (v + a - 1) & ~(a - 1)


def main() -> None:
    out_efi = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("build/BOOTX64.EFI")
    if out_efi.is_dir():
        out_efi = out_efi / "BOOTX64.EFI"
    out_efi.parent.mkdir(parents=True, exist_ok=True)
    obj_p = out_efi.parent / "uefi_boot.o"
    elf_p = out_efi.parent / "uefi_boot.elf"
    bin_p = out_efi.parent / "uefi_boot.bin"
    lds_p = out_efi.parent / "uefi_boot.ld"

    lds_p.write_text(
        """ENTRY(efi_main)
SECTIONS {
    . = 0x1000;
    .text : { *(.text.efi_main) *(.text*) *(.rodata*) }
    .data : { *(.data*) *(.bss*) *(COMMON) }
    /DISCARD/ : { *(.eh_frame*) *(.note*) *(.comment*) }
}
""",
        encoding="utf-8",
    )

    subprocess.run(
        [
            "gcc",
            "-O2",
            "-Wall",
            "-Wextra",
            "-std=gnu17",
            "-ffreestanding",
            "-fno-stack-protector",
            "-fno-plt",
            "-fpie",
            "-mabi=ms",
            "-mno-red-zone",
            "-mgeneral-regs-only",
            "-ffunction-sections",
            "-c",
            str(Path(__file__).resolve().parent.parent / "arch/x86_64/uefi_boot.c"),
            "-o",
            str(obj_p),
        ],
        check=True,
    )

    subprocess.run(
        ["ld", "-nostdlib", "-pie", "--no-dynamic-linker", "-T", str(lds_p), str(obj_p), "-o", str(elf_p)],
        check=True,
    )

    # Verify zero dynamic base relocations (100% pure RIP-relative code!)
    rel_out = subprocess.check_output(["readelf", "-r", str(elf_p)], text=True)
    if "R_X86_64_" in rel_out:
        raise SystemExit(f"[ERROR] Unexpected relocation in uefi_boot.elf:\n{rel_out}")

    # Read entry point VMA from ELF64 header
    elf_bytes = elf_p.read_bytes()
    e_entry = struct.unpack_from("<Q", elf_bytes, 24)[0]
    assert e_entry >= 0x1000, f"Unexpected entry {hex(e_entry)}"

    subprocess.run(["objcopy", "-O", "binary", str(elf_p), str(bin_p)], check=True)
    code_raw = bin_p.read_bytes()

    # Build PE32+ EFI_APPLICATION (Subsystem = 10, SectionAlignment = 0x1000, FileAlignment = 0x200)
    file_align = 0x200
    sect_align = 0x1000

    text_rva = 0x1000
    text_vsize = len(code_raw)
    text_raw = code_raw.ljust(align_up(text_vsize, file_align), b"\x00")

    reloc_rva = text_rva + align_up(text_vsize, sect_align)
    # 1 dummy empty base relocation block (RVA=0x1000, Size=8 -> 0 entries, satisfies strict UEFI PE loaders!)
    reloc_payload = struct.pack("<II", text_rva, 8)
    reloc_vsize = len(reloc_payload)
    reloc_raw = reloc_payload.ljust(file_align, b"\x00")

    size_of_headers = file_align * 2  # 0x400
    text_foff = size_of_headers
    reloc_foff = text_foff + len(text_raw)
    size_of_image = reloc_rva + sect_align

    dos_hdr = bytearray(0x40)
    dos_hdr[0:2] = b"MZ"
    struct.pack_into("<I", dos_hdr, 0x3C, 0x40)

    pe_sig = b"PE\x00\x00"
    coff_hdr = struct.pack(
        "<HHIIIHH",
        0x8664,  # IMAGE_FILE_MACHINE_AMD64
        2,       # NumberOfSections (.text, .reloc)
        0,
        0,
        0,
        240,     # SizeOfOptionalHeader (PE32+)
        0x0206,  # EXECUTABLE_IMAGE | LINE_NUMS_STRIPPED | LARGE_ADDRESS_AWARE
    )

    data_dirs = bytearray(16 * 8)
    # DataDirectory[5] = Base Relocation Table
    struct.pack_into("<II", data_dirs, 5 * 8, reloc_rva, reloc_vsize)

    opt_hdr = (
        struct.pack(
            "<HBBIIIIIQIIHHHHHHIIIIHHQQQQII",
            0x020B,             # PE32+ Magic
            2, 38,              # Linker version
            len(text_raw),      # SizeOfCode
            len(reloc_raw),     # SizeOfInitializedData
            0,                  # SizeOfUninitializedData
            e_entry,            # AddressOfEntryPoint (RVA!)
            text_rva,           # BaseOfCode
            0x0000000010000000, # ImageBase
            sect_align,
            file_align,
            0, 0, 0, 0, 0, 0,
            0,
            size_of_image,
            size_of_headers,
            0,                  # CheckSum
            10,                 # IMAGE_SUBSYSTEM_EFI_APPLICATION
            0,                  # DllCharacteristics
            0x100000, 0x10000,
            0x100000, 0x10000,
            0,
            16,                 # NumberOfRvaAndSizes
        )
        + bytes(data_dirs)
    )
    assert len(opt_hdr) == 240

    sect_text = struct.pack(
        "<8sIIIIIIHHI",
        b".text\x00\x00\x00",
        text_vsize,
        text_rva,
        len(text_raw),
        text_foff,
        0, 0, 0, 0,
        0xE0000060,  # CNT_CODE | CNT_INIT_DATA | MEM_EXECUTE | MEM_READ | MEM_WRITE
    )
    sect_reloc = struct.pack(
        "<8sIIIIIIHHI",
        b".reloc\x00\x00",
        reloc_vsize,
        reloc_rva,
        len(reloc_raw),
        reloc_foff,
        0, 0, 0, 0,
        0x42000040,  # CNT_INIT_DATA | MEM_DISCARDABLE | MEM_READ
    )

    headers = (bytes(dos_hdr) + pe_sig + coff_hdr + opt_hdr + sect_text + sect_reloc).ljust(size_of_headers, b"\x00")
    out_efi.write_bytes(headers + text_raw + reloc_raw)
    print(f"[OK] Built Native 64-Bit llm.efi UEFI Loader: {out_efi} ({out_efi.stat().st_size} bytes, entry={hex(e_entry)})")


if __name__ == "__main__":
    main()
