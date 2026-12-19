#!/usr/bin/env python3
"""
llm.efi - Multi-Generation Signed NVIDIA Firmware Bundle Packer (`NVFW1`)
Packs official RSA-3072 / AES-DMHASH signed NVIDIA Turing (`TU104`/`TU102`/`TU106`/`TU116`),
Ampere (`GA100`/`GA102..GA107`), and Ada (`AD102..AD107`) firmware blobs from `/lib/firmware/nvidia`
into a single 256-byte-aligned `NVFW1` container (`build/nvfw.bin` -> `/BOOT/NVFW.BIN` on UEFI USB).

Modes:
  python3 tools/pack_nvidia_fw.py build/nvfw.bin             # Default Universal All-Gen: GTX 16xx + RTX 20xx + RTX 30xx + RTX 40xx (~59 MiB)
  python3 tools/pack_nvidia_fw.py --tu10x-only build/nvfw.bin # Turing-only GSP + Multi-Gen Booters (~23 MiB)
  python3 tools/pack_nvidia_fw.py --lite build/nvfw_lite.bin # Fast QEMU CI test bundle (~350 KiB)
"""
import glob
import hashlib
import os
import struct
import sys
from pathlib import Path

NVFW_MAGIC = b"NVFW1\x00\x00\x00"

ARCH_TU10X = 1 << 0  # TU102, TU104 (RTX 2070 SUPER / 2080 / 2080 Ti), TU106
ARCH_TU11X = 1 << 1  # TU116, TU117 (GTX 1650 / 1660)
ARCH_GA100 = 1 << 2  # GA100 (A100)
ARCH_GA10X = 1 << 3  # GA102..GA107 (RTX 3060..3090 Ti)
ARCH_AD10X = 1 << 4  # AD102..AD107 (RTX 4060..4090)

ROLE_GSP_ELF       = 1
ROLE_BOOTER_LOAD   = 2
ROLE_BOOTER_UNLOAD = 3
ROLE_GSP_BOOTLDR   = 4
ROLE_ACR_BLOB      = 5
ROLE_SEC2_RTOS     = 6
ROLE_FECS_INST     = 7
ROLE_FECS_DATA     = 8
ROLE_FECS_SIG      = 9
ROLE_GPCCS_INST    = 10
ROLE_GPCCS_DATA    = 11
ROLE_GPCCS_SIG     = 12


def align_up(v: int, a: int = 256) -> int:
    return (v + a - 1) & ~(a - 1)


def find_first(paths: list[str]) -> Path | None:
    for pat in paths:
        for hit in sorted(glob.glob(pat)):
            p = Path(hit)
            if p.is_file() and p.stat().st_size > 0:
                return p
    return None


def build_mini_gsp_elf_from_real(real_elf_path: Path) -> bytes:
    """
    Extracts real `.fwversion` and real 4096-byte RSA-3072 `.fwsignature_tu10x` / `.fwsignature_tu11x`
    from `gsp-535.113.01.bin` alongside the real first 64 KiB of `.fwimage` into a valid ELF64 container
    for sub-second QEMU `-initrd` unit verification!
    """
    raw = real_elf_path.read_bytes()
    e_shoff = struct.unpack_from("<Q", raw, 40)[0]
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", raw, 58)
    str_off, str_sz = struct.unpack_from("<QQ", raw, e_shoff + e_shstrndx * e_shentsize + 24)
    shstr = raw[str_off : str_off + str_sz]

    extracted = {}
    for i in range(e_shnum):
        sh = raw[e_shoff + i * e_shentsize : e_shoff + (i + 1) * e_shentsize]
        nm_off, _, _, _, soff, ssz = struct.unpack_from("<IIQQQQ", sh, 0)
        end = shstr.find(b"\x00", nm_off)
        name = shstr[nm_off:end].decode("ascii", "replace")
        if name == ".fwimage":
            extracted[name] = raw[soff : soff + min(ssz, 65536)]
        elif name in (".fwversion", ".fwsignature_tu10x", ".fwsignature_tu11x", ".fwsignature_ga100"):
            extracted[name] = raw[soff : soff + ssz]

    sec_order = [".fwimage", ".fwversion", ".fwsignature_tu10x", ".fwsignature_tu11x"]
    shstrtab = bytearray(b"\x00")
    name_offs = {}
    for nm in sec_order + [".shstrtab"]:
        name_offs[nm] = len(shstrtab)
        shstrtab += nm.encode("ascii") + b"\x00"

    out = bytearray(64)
    sec_meta = [(0, 0, 0, 0)]  # NULL section 0
    for nm in sec_order:
        payload = extracted.get(nm, b"\x00" * 16)
        while len(out) % 16 != 0:
            out += b"\x00"
        off = len(out)
        out += payload
        sec_meta.append((name_offs[nm], 1, off, len(payload)))

    while len(out) % 16 != 0:
        out += b"\x00"
    shstr_off = len(out)
    out += shstrtab
    sec_meta.append((name_offs[".shstrtab"], 3, shstr_off, len(shstrtab)))

    while len(out) % 16 != 0:
        out += b"\x00"
    shoff = len(out)
    for nm_off, stype, soff, ssz in sec_meta:
        out += struct.pack("<IIQQQQIIQQ", nm_off, stype, 0, 0, soff, ssz, 0, 0, 16, 0)

    # ELF64 header
    out[0:16] = b"\x7fELF\x02\x01\x01\x00" + b"\x00" * 8
    struct.pack_into("<HHIQQQIHHHHHH", out, 16, 1, 243, 1, 0, 0, shoff, 0, 64, 0, 0, 64, len(sec_meta), len(sec_meta) - 1)
    return bytes(out)


def main() -> None:
    lite_mode = "--lite" in sys.argv
    all_gsp = ("--tu10x-only" not in sys.argv) and (not lite_mode)
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    out_path = Path(args[0]) if args else Path("build/nvfw.bin")

    fw_root = "/lib/firmware/nvidia"
    entries: list[tuple[int, int, str, bytes]] = []
    drv_ver = "535.113.01"

    # 1. Turing TU104 / TU102 / TU106 Signed GSP-RM ELF64 + Heavy-Secure SEC2 Booter + Bootloader
    tu_gsp = find_first([
        f"{fw_root}/tu104/gsp/gsp-*.bin",
        f"{fw_root}/tu102/gsp/gsp-*.bin",
        f"{fw_root}/550.*/gsp_tu10x.bin",
        f"{fw_root}/580.*/gsp_tu10x.bin",
    ])
    if not tu_gsp:
        raise SystemExit(f"[ERROR] No NVIDIA Turing GSP firmware found under {fw_root}!")

    if "580." in str(tu_gsp):
        drv_ver = "580.196.07"
    elif "550." in str(tu_gsp):
        drv_ver = "550.107.02"

    gsp_bytes = build_mini_gsp_elf_from_real(tu_gsp) if lite_mode else tu_gsp.read_bytes()
    entries.append((ARCH_TU10X | ARCH_TU11X | ARCH_GA100, ROLE_GSP_ELF, "tu10x/gsp_tu10x.elf", gsp_bytes))

    tu_specs = [
        (ARCH_TU10X, ROLE_BOOTER_LOAD,   f"{fw_root}/tu104/gsp/booter_load-*.bin",   "tu104/gsp/booter_load.bin"),
        (ARCH_TU10X, ROLE_BOOTER_UNLOAD, f"{fw_root}/tu104/gsp/booter_unload-*.bin", "tu104/gsp/booter_unload.bin"),
        (ARCH_TU10X, ROLE_GSP_BOOTLDR,   f"{fw_root}/tu104/gsp/bootloader-*.bin",    "tu104/gsp/bootloader.bin"),
        (ARCH_TU10X, ROLE_ACR_BLOB,      f"{fw_root}/tu104/acr/ucode_ahesasc.bin",   "tu104/acr/ucode_ahesasc.bin"),
        (ARCH_TU10X, ROLE_SEC2_RTOS,     f"{fw_root}/tu104/sec2/image.bin",          "tu104/sec2/image.bin"),
        (ARCH_TU10X, ROLE_FECS_INST,     f"{fw_root}/tu104/gr/fecs_inst.bin",        "tu104/gr/fecs_inst.bin"),
        (ARCH_TU10X, ROLE_FECS_DATA,     f"{fw_root}/tu104/gr/fecs_data.bin",        "tu104/gr/fecs_data.bin"),
        (ARCH_TU10X, ROLE_FECS_SIG,      f"{fw_root}/tu104/gr/fecs_sig.bin",         "tu104/gr/fecs_sig.bin"),
        (ARCH_TU10X, ROLE_GPCCS_INST,    f"{fw_root}/tu104/gr/gpccs_inst.bin",       "tu104/gr/gpccs_inst.bin"),
        (ARCH_TU10X, ROLE_GPCCS_DATA,    f"{fw_root}/tu104/gr/gpccs_data.bin",       "tu104/gr/gpccs_data.bin"),
        (ARCH_TU10X, ROLE_GPCCS_SIG,     f"{fw_root}/tu104/gr/gpccs_sig.bin",        "tu104/gr/gpccs_sig.bin"),
    ]
    for amask, role, pat, label in tu_specs:
        p = find_first([pat])
        if p:
            entries.append((amask, role, label, p.read_bytes()))

    # 2. Multi-Generation Support (TU116 GTX 16xx, GA102 RTX 30xx, AD102 RTX 40xx Full Falcon + GSP)
    other_gens = [
        (ARCH_TU11X, "tu116"),
        (ARCH_GA10X, "ga102"),
        (ARCH_AD10X, "ad102"),
    ]
    for amask, chip in other_gens:
        chip_specs = [
            (ROLE_BOOTER_LOAD,   f"{fw_root}/{chip}/gsp/booter_load-*.bin",   f"{chip}/gsp/booter_load.bin"),
            (ROLE_BOOTER_UNLOAD, f"{fw_root}/{chip}/gsp/booter_unload-*.bin", f"{chip}/gsp/booter_unload.bin"),
            (ROLE_GSP_BOOTLDR,   f"{fw_root}/{chip}/gsp/bootloader-*.bin",    f"{chip}/gsp/bootloader.bin"),
            (ROLE_ACR_BLOB,      f"{fw_root}/{chip}/acr/ucode_ahesasc.bin",   f"{chip}/acr/ucode_ahesasc.bin"),
            (ROLE_SEC2_RTOS,     f"{fw_root}/{chip}/sec2/image.bin",          f"{chip}/sec2/image.bin"),
            (ROLE_FECS_INST,     f"{fw_root}/{chip}/gr/fecs_inst.bin",        f"{chip}/gr/fecs_inst.bin"),
            (ROLE_FECS_DATA,     f"{fw_root}/{chip}/gr/fecs_data.bin",        f"{chip}/gr/fecs_data.bin"),
            (ROLE_FECS_SIG,      f"{fw_root}/{chip}/gr/fecs_sig.bin",         f"{chip}/gr/fecs_sig.bin"),
            (ROLE_GPCCS_INST,    f"{fw_root}/{chip}/gr/gpccs_inst.bin",       f"{chip}/gr/gpccs_inst.bin"),
            (ROLE_GPCCS_DATA,    f"{fw_root}/{chip}/gr/gpccs_data.bin",       f"{chip}/gr/gpccs_data.bin"),
            (ROLE_GPCCS_SIG,     f"{fw_root}/{chip}/gr/gpccs_sig.bin",        f"{chip}/gr/gpccs_sig.bin"),
        ]
        for role, pat, label in chip_specs:
            p = find_first([pat])
            if p:
                entries.append((amask, role, label, p.read_bytes()))

    if all_gsp:
        ga_gsp = find_first([f"{fw_root}/ga102/gsp/gsp-*.bin", f"{fw_root}/ad102/gsp/gsp-*.bin", f"{fw_root}/550.*/gsp_ga10x.bin"])
        if ga_gsp:
            entries.append((ARCH_GA10X | ARCH_AD10X, ROLE_GSP_ELF, "ga10x_ad10x/gsp_ga10x.elf", ga_gsp.read_bytes()))

    # Serialize 64-byte header + N * 64-byte directory + 256B-aligned payloads
    hdr_end = align_up(64 + len(entries) * 64, 256)
    cur_off = hdr_end
    dir_bytes = bytearray()
    payload_chunks = []
    union_arch = 0

    for amask, role, label, data in entries:
        union_arch |= amask
        # Page-align `.fwimage` inside ROLE_GSP_ELF so Ring-0 Radix3 4-KiB PTEs are 100% Zero-Copy!
        if role == ROLE_GSP_ELF and data[:4] == b"\x7fELF" and len(data) >= 64:
            fwimg_off = 0x40
            mis = (cur_off + fwimg_off) % 4096
            if mis != 0:
                lead_pad = 4096 - mis
                if payload_chunks:
                    payload_chunks[-1] += b"\x00" * lead_pad
                else:
                    hdr_end += lead_pad
                cur_off += lead_pad
        lbl_b = label.encode("ascii")[:39].ljust(40, b"\x00")
        dir_bytes += struct.pack("<IIQQ40s", amask, role, cur_off, len(data), lbl_b)
        pad_len = align_up(len(data), 256) - len(data)
        payload_chunks.append(data + (b"\x00" * pad_len))
        cur_off += len(data) + pad_len

    total_bytes = cur_off
    drv_b = drv_ver.encode("ascii")[:23].ljust(24, b"\x00")
    hdr = struct.pack("<8sIIQ24sIIII", NVFW_MAGIC, 1, len(entries), total_bytes, drv_b, union_arch, 0, 0, 0)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as fp:
        head_block = (hdr + dir_bytes).ljust(hdr_end, b"\x00")
        fp.write(head_block)
        for ch in payload_chunks:
            fp.write(ch)

    sha = hashlib.sha256(out_path.read_bytes()).hexdigest()[:16]
    print(
        f"[OK] Packed Signed NVIDIA Firmware Bundle: {out_path} "
        f"({total_bytes / (1024 * 1024):.2f} MiB, {len(entries)} blobs, ver={drv_ver}, sha256={sha}..)"
    )


if __name__ == "__main__":
    main()
