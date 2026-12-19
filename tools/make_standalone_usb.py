#!/usr/bin/env python3
"""
llm.efi - Zero-Root Streaming Standalone UEFI GPT + FAT32 Multi-Chunk (> 4 GiB) Image Builder
Creates bootable UEFI GPT+FAT32 images (and syncs mounted FAT32 USB sticks via `--sync-usb`) for
OS-free bare-metal boot with GGUF models of any size (0.5 GiB .. 32 GiB):
  - Protective MBR + Primary/Backup GPT with EFI System Partition (C12A7328-...)
  - Spec-compliant FAT32 filesystem (4 KiB clusters, C-array FAT serialization)
  - /EFI/BOOT/BOOTX64.EFI (Native 64-Bit High-RAM Multi-Chunk UEFI Loader, Zero GRUB)
  - /BOOT/LLMEFI64.ELF      (64-bit bare-metal kernel + NVDirect SM75/SM86 SASS engine)
  - /BOOT/MODEL.NAM       (Original GGUF filename metadata for boot banner)
  - /BOOT/MODEL.G00..G15  (Automatic 2-GiB FAT32-safe chunks reassembled in >=4 GiB High-RAM)
  - /BOOT/NVFW.BIN        (Locally packed NVIDIA firmware from /lib/firmware/nvidia; never committed)

Flashable directly to any USB drive for x86_64 UEFI PC hardware:
  sudo dd if=build/llm_efi.img of=/dev/sdX bs=4M status=progress && sync
Or update an existing mounted FAT32 USB drive in-place (supports >4 GiB multi-chunk models):
  python3 tools/make_standalone_usb.py --sync-usb /media/$USER/LLM_EFI build /path/to/model.gguf
"""
import array
import os
import shutil
import struct
import subprocess
import sys
import uuid
import zlib
from pathlib import Path

# 2 GiB per FAT32 chunk -> strictly below FAT32's (4 GiB - 1) 32-bit file size limit!
FAT32_CHUNK_MAX = int(os.environ.get("LLM_EFI_CHUNK_BYTES", 2 * 1024 * 1024 * 1024))

# Zero GRUB needed — BOOTX64.EFI boots directly via UEFI firmware.


def make_short_name(name: str) -> bytes:
    if name == ".":
        return b".          "
    if name == "..":
        return b"..         "
    parts = name.upper().split(".", 1)
    base = parts[0][:8].ljust(8, " ")
    ext = (parts[1][:3] if len(parts) > 1 else "").ljust(3, " ")
    return (base + ext).encode("ascii")


def dir_entry(name: str, attr: int, first_cluster: int, size: int) -> bytes:
    hi = (first_cluster >> 16) & 0xFFFF
    lo = first_cluster & 0xFFFF
    return struct.pack(
        "<11sBBBHHHHHHHI",
        make_short_name(name),
        attr,
        0,
        0,
        0x0000,
        0x5821,
        0x5821,
        hi,
        0x0000,
        0x5821,
        lo,
        size,
    )


def compute_gguf_chunks(gguf_size: int) -> list[tuple[str, int, int]]:
    """Returns list of (8.3_filename, byte_offset, byte_length) in <= 2 GiB FAT32 chunks."""
    chunks: list[tuple[str, int, int]] = []
    off = 0
    idx = 0
    while off < gguf_size:
        if idx >= 16:
            raise SystemExit(f"[ERROR] GGUF size {gguf_size} exceeds 16 x 2 GiB (32 GiB) limit!")
        take = min(FAT32_CHUNK_MAX, gguf_size - off)
        chunks.append((f"MODEL.G{idx:02d}", off, take))
        off += take
        idx += 1
    return chunks


def ensure_nvfw_bundle(build_dir: Path) -> Path | None:
    nvfw_p = build_dir / "nvfw.bin"
    # Universal All-Gen bundle (GTX 16xx + RTX 20xx + RTX 30xx + RTX 40xx) is ~59 MiB (>= 45 MiB)
    if nvfw_p.exists() and nvfw_p.stat().st_size >= 45 * 1024 * 1024:
        return nvfw_p
    if os.path.isdir("/lib/firmware/nvidia"):
        packer = Path(__file__).parent / "pack_nvidia_fw.py"
        if packer.exists():
            rc = subprocess.run([sys.executable, str(packer), str(nvfw_p)])
            if rc.returncode == 0 and nvfw_p.exists():
                return nvfw_p
    if nvfw_p.exists() and nvfw_p.stat().st_size >= 64:
        return nvfw_p
    return None



def build_streaming_gpt_fat32(out_img: Path, bootx64: Path, kernel: Path, gguf: Path,
                              nvfw: Path | None = None) -> None:
    bps = 512
    spc = 8  # 4096-byte clusters
    clus_bytes = bps * spc
    reserved = 32
    num_fats = 2

    gguf_size = gguf.stat().st_size
    gguf_chunks = compute_gguf_chunks(gguf_size)
    model_nam_bytes = (gguf.name[:62] + "\n").encode("ascii", errors="replace")

    nvfw_size = nvfw.stat().st_size if (nvfw and nvfw.exists()) else 0
    payload_bytes = (
        bootx64.stat().st_size
        + kernel.stat().st_size
        + gguf_size
        + nvfw_size
        + len(model_nam_bytes)
        + 96 * 1024 * 1024  # 96 MiB slack + dual-FAT headroom for NVFW.BIN & future updates
    )
    total_bytes = max(
        384 * 1024 * 1024,
        ((payload_bytes + 16 * 1024 * 1024 - 1) // (16 * 1024 * 1024)) * (16 * 1024 * 1024),
    )
    total_disk_sectors = total_bytes // bps
    esp_start_lba = 2048
    esp_sectors = total_disk_sectors - esp_start_lba - 64

    est_clusters = (esp_sectors - reserved) // spc + 4
    fat_sz = ((est_clusters * 4) + bps - 1) // bps + 128
    while (reserved + num_fats * fat_sz) % spc != 0:
        fat_sz += 1
    data_start = reserved + num_fats * fat_sz
    num_clusters = (esp_sectors - data_start) // spc
    assert num_clusters >= 65525, f"FAT32 requires >=65525 clusters, got {num_clusters}"

    fat = array.array("I", [0]) * (num_clusters + 2)
    fat[0] = 0x0FFFFFF8
    fat[1] = 0x0FFFFFFF

    esp_base_off = esp_start_lba * bps

    def clus_offset(c: int) -> int:
        return esp_base_off + (data_start + (c - 2) * spc) * bps

    out_img.parent.mkdir(parents=True, exist_ok=True)
    with open(out_img, "wb") as fp:
        fp.truncate(total_bytes)

        next_clus = 2

        def alloc_single_dir_cluster() -> int:
            nonlocal next_clus
            c = next_clus
            next_clus += 1
            fat[c] = 0x0FFFFFFF
            return c

        def stream_bytes_payload(data: bytes) -> tuple[int, int]:
            nonlocal next_clus
            size = len(data)
            n_clus = max(1, (size + clus_bytes - 1) // clus_bytes)
            first = next_clus
            for i in range(n_clus):
                c = first + i
                fat[c] = (c + 1) if (i + 1 < n_clus) else 0x0FFFFFFF
            fp.seek(clus_offset(first))
            fp.write(data)
            next_clus += n_clus
            return first, size

        def stream_file_span(src: Path, src_off: int, span_len: int) -> tuple[int, int]:
            nonlocal next_clus
            assert span_len < (1 << 32), "FAT32 single-file span must be < 4 GiB!"
            n_clus = max(1, (span_len + clus_bytes - 1) // clus_bytes)
            first = next_clus
            for i in range(n_clus):
                c = first + i
                fat[c] = (c + 1) if (i + 1 < n_clus) else 0x0FFFFFFF
            fp.seek(clus_offset(first))
            rem = span_len
            with open(src, "rb") as sfp:
                sfp.seek(src_off)
                while rem > 0:
                    buf = sfp.read(min(8 * 1024 * 1024, rem))
                    if not buf:
                        break
                    fp.write(buf)
                    rem -= len(buf)
            next_clus += n_clus
            return first, span_len

        def stream_file_payload(src: Path) -> tuple[int, int]:
            return stream_file_span(src, 0, src.stat().st_size)

        def write_dir_cluster(c: int, raw_entries: bytes) -> None:
            assert len(raw_entries) <= clus_bytes
            fp.seek(clus_offset(c))
            fp.write(raw_entries.ljust(clus_bytes, b"\x00"))

        c_root = alloc_single_dir_cluster()
        c_efi = alloc_single_dir_cluster()
        c_efi_boot = alloc_single_dir_cluster()
        c_boot = alloc_single_dir_cluster()

        c_startup, sz_startup = stream_bytes_payload(b"\\EFI\\BOOT\\BOOTX64.EFI\r\n")
        c_bootx64, sz_bootx64 = stream_file_payload(bootx64)
        c_kernel, sz_kernel = stream_file_payload(kernel)
        c_nam, sz_nam = stream_bytes_payload(model_nam_bytes)
        nvfw_entry = b""
        if nvfw and nvfw.exists():
            c_nvfw, sz_nvfw = stream_file_payload(nvfw)
            nvfw_entry = dir_entry("NVFW.BIN", 0x20, c_nvfw, sz_nvfw)

        chunk_entries = b""
        for cname, coff, clen in gguf_chunks:
            print(
                f"  -> Streaming FAT32 chunk /BOOT/{cname} "
                f"({clen / (1024 * 1024):.1f} MiB @ offset {coff // (1024 * 1024)} MiB)..."
            )
            c_part, sz_part = stream_file_span(gguf, coff, clen)
            chunk_entries += dir_entry(cname, 0x20, c_part, sz_part)

        # Optional kernel command line (\BOOT\CMDLINE.TXT), e.g. for automated tests
        cmdline_entry = b""
        cmdline_txt = os.environ.get("LLM_EFI_CMDLINE", "").strip()
        if cmdline_txt:
            c_cmd, sz_cmd = stream_bytes_payload((cmdline_txt + "\n").encode("utf-8"))
            cmdline_entry = dir_entry("CMDLINE.TXT", 0x20, c_cmd, sz_cmd)

        write_dir_cluster(
            c_root,
            dir_entry("LLM_EFI", 0x08, 0, 0)
            + dir_entry("EFI", 0x10, c_efi, 0)
            + dir_entry("BOOT", 0x10, c_boot, 0)
            + dir_entry("STARTUP.NSH", 0x20, c_startup, sz_startup),
        )
        write_dir_cluster(
            c_efi,
            dir_entry(".", 0x10, c_efi, 0)
            + dir_entry("..", 0x10, 0, 0)
            + dir_entry("BOOT", 0x10, c_efi_boot, 0),
        )
        write_dir_cluster(
            c_efi_boot,
            dir_entry(".", 0x10, c_efi_boot, 0)
            + dir_entry("..", 0x10, c_efi, 0)
            + dir_entry("BOOTX64.EFI", 0x20, c_bootx64, sz_bootx64),
        )
        write_dir_cluster(
            c_boot,
            dir_entry(".", 0x10, c_boot, 0)
            + dir_entry("..", 0x10, 0, 0)
            + dir_entry("LLMEFI64.ELF", 0x20, c_kernel, sz_kernel)
            + dir_entry("MODEL.NAM", 0x20, c_nam, sz_nam)
            + nvfw_entry
            + cmdline_entry
            + chunk_entries,
        )

        # FAT32 BPB + FSInfo
        bpb = bytearray(512)
        bpb[0:3] = b"\xEB\x58\x90"
        bpb[3:11] = b"MSWIN4.1"
        struct.pack_into(
            "<HBHBHHBHHHII",
            bpb,
            11,
            bps,
            spc,
            reserved,
            num_fats,
            0,
            0,
            0xF8,
            0,
            63,
            255,
            esp_start_lba,
            esp_sectors,
        )
        struct.pack_into(
            "<IHHIHH12sBBBI11s8s",
            bpb,
            36,
            fat_sz,
            0,
            0,
            c_root,
            1,
            6,
            b"\x00" * 12,
            0x80,
            0,
            0x29,
            0x20261213,
            b"LLM_EFI    ",
            b"FAT32   ",
        )
        bpb[510:512] = b"\x55\xAA"

        fsinfo = bytearray(512)
        struct.pack_into("<I", fsinfo, 0, 0x41615252)
        struct.pack_into("<I", fsinfo, 484, 0x61417272)
        struct.pack_into("<II", fsinfo, 488, num_clusters - (next_clus - 2), next_clus)
        struct.pack_into("<I", fsinfo, 508, 0xAA550000)

        fp.seek(esp_base_off)
        fp.write(bpb)
        fp.write(fsinfo)
        fp.seek(esp_base_off + 6 * bps)
        fp.write(bpb)
        fp.write(fsinfo)

        if sys.byteorder != "little":
            fat.byteswap()
        fat_bytes = fat.tobytes()
        for f_idx in range(num_fats):
            fp.seek(esp_base_off + (reserved + f_idx * fat_sz) * bps)
            fp.write(fat_bytes)

        # Protective MBR + Primary & Backup GPT Headers
        esp_end_lba = esp_start_lba + esp_sectors - 1
        mbr = bytearray(512)
        struct.pack_into(
            "<BBBBBBBBII",
            mbr,
            446,
            0x00,
            0x00,
            0x02,
            0x00,
            0xEE,
            0xFE,
            0xFF,
            0xFF,
            1,
            min(0xFFFFFFFF, total_disk_sectors - 1),
        )
        mbr[510:512] = b"\x55\xAA"
        fp.seek(0)
        fp.write(mbr)

        entries = bytearray(128 * 128)
        esp_type_guid = uuid.UUID("C12A7328-F81F-11D2-BA4B-00A0C93EC93B").bytes_le
        part_guid = uuid.UUID("11223344-5566-7788-99AA-BBCCDDEEFF25").bytes_le
        name_utf16 = "llm.efi UEFI".encode("utf-16le").ljust(72, b"\x00")
        struct.pack_into(
            "<16s16sQQQ72s",
            entries,
            0,
            esp_type_guid,
            part_guid,
            esp_start_lba,
            esp_end_lba,
            0,
            name_utf16,
        )
        entries_crc = zlib.crc32(entries) & 0xFFFFFFFF
        disk_guid = uuid.UUID("CAFEBABE-2030-4096-8086-009E40525000").bytes_le
        first_usable = 34
        last_usable = total_disk_sectors - 34

        def make_gpt_header(my_lba: int, alt_lba: int, entries_lba: int) -> bytes:
            hdr = bytearray(92)
            struct.pack_into(
                "<8sIIIIQQQQ16sQIII",
                hdr,
                0,
                b"EFI PART",
                0x00010000,
                92,
                0,
                0,
                my_lba,
                alt_lba,
                first_usable,
                last_usable,
                disk_guid,
                entries_lba,
                128,
                128,
                entries_crc,
            )
            hcrc = zlib.crc32(hdr) & 0xFFFFFFFF
            struct.pack_into("<I", hdr, 16, hcrc)
            return bytes(hdr).ljust(512, b"\x00")

        fp.seek(1 * bps)
        fp.write(make_gpt_header(1, total_disk_sectors - 1, 2))
        fp.write(entries)

        backup_entries_lba = total_disk_sectors - 33
        fp.seek(backup_entries_lba * bps)
        fp.write(entries)
        fp.write(make_gpt_header(total_disk_sectors - 1, 1, backup_entries_lba))

    print(
        f"[OK] Built llm.efi UEFI Image: {out_img} "
        f"({total_bytes // (1024 * 1024)} MiB, {len(gguf_chunks)} chunk(s) of {gguf.name})"
    )


def sync_mounted_usb_stick(usb_dir: Path, bootx64: Path, kernel: Path, gguf: Path) -> None:
    """Syncs BOOTX64.EFI, LLMEFI64.ELF, and <=2 GiB FAT32-safe GGUF chunks onto a mounted USB stick."""
    efi_boot = usb_dir / "EFI" / "BOOT"
    boot_dir = usb_dir / "BOOT"
    efi_boot.mkdir(parents=True, exist_ok=True)
    boot_dir.mkdir(parents=True, exist_ok=True)

    shutil.copyfile(bootx64, efi_boot / "BOOTX64.EFI")
    shutil.copyfile(kernel, boot_dir / "LLMEFI64.ELF")
    nvfw_p = ensure_nvfw_bundle(bootx64.parent)
    if nvfw_p and nvfw_p.exists():
        shutil.copyfile(nvfw_p, boot_dir / "NVFW.BIN")

    gguf_size = gguf.stat().st_size
    chunks = compute_gguf_chunks(gguf_size)
    nam_file = boot_dir / "MODEL.NAM"
    expected_nam = gguf.name[:62]

    already_synced = False
    if nam_file.exists():
        cur_nam = nam_file.read_text(encoding="ascii", errors="ignore").strip()
        if cur_nam == expected_nam:
            all_match = True
            for cname, _, clen in chunks:
                cp = boot_dir / cname
                if not cp.exists() or cp.stat().st_size != clen:
                    all_match = False
                    break
            extra = boot_dir / f"MODEL.G{len(chunks):02d}"
            if all_match and not extra.exists():
                already_synced = True

    if not already_synced:
        # Remove legacy QWEN3.GG* or stale MODEL.G* chunks first to free USB space before writing!
        for old in list(boot_dir.glob("QWEN3.GG*")) + list(boot_dir.glob("MODEL.G*")):
            old.unlink(missing_ok=True)

        with open(gguf, "rb") as sfp:
            for cname, coff, clen in chunks:
                dst_p = boot_dir / cname
                print(
                    f"[AI] Writing {dst_p} ({clen / (1024 * 1024):.1f} MiB "
                    f"of {gguf.name}, chunk {int(cname[-2:]) + 1}/{len(chunks)})..."
                )
                sfp.seek(coff)
                rem = clen
                with open(dst_p, "wb") as dfp:
                    while rem > 0:
                        buf = sfp.read(min(8 * 1024 * 1024, rem))
                        if not buf:
                            break
                        dfp.write(buf)
                        rem -= len(buf)
        nam_file.write_text(expected_nam + "\n", encoding="ascii")
    else:
        print(f"[OK] USB model chunks ({len(chunks)}x, {gguf.name}) already up-to-date!")

    os.sync()
    print(f"[OK] llm.efi kernel, UEFI loader & {gguf.name} synced to {usb_dir}")


def repack_expanded_fat32_img(img_path: Path, bootx64: Path, kernel: Path, nvfw: Path) -> bool:
    """
    Expands an older low-slack GPT+FAT32 UEFI `.img` in-place by streaming the existing
    `/BOOT/MODEL.NAM` and `/BOOT/MODEL.G*` (or `QWEN3.GGU`) chunks directly out of `img_path`
    into a fresh 96-MiB-slack GPT+FAT32 image (zero external host model path required!).
    """
    esp_base_off = 2048 * 512
    with open(img_path, "rb") as sfp:
        sfp.seek(esp_base_off)
        sbpb = sfp.read(512)
        if len(sbpb) < 512 or sbpb[82:87] != b"FAT32":
            return False
        bps, spc, reserved, num_fats = struct.unpack_from("<HBHB", sbpb, 11)
        esp_sectors = struct.unpack_from("<I", sbpb, 32)[0]
        fat_sz, _, _, c_root = struct.unpack_from("<IHHI", sbpb, 36)
        clus_bytes = bps * spc
        data_start = reserved + num_fats * fat_sz
        num_clusters = (esp_sectors - data_start) // spc

        def s_clus_off(c: int) -> int:
            return esp_base_off + (data_start + (c - 2) * spc) * bps

        sfp.seek(esp_base_off + reserved * bps)
        sfat = array.array("I")
        sfat.frombytes(sfp.read((num_clusters + 2) * 4))
        if sys.byteorder != "little":
            sfat.byteswap()

        def list_dir(dclus: int) -> dict[str, tuple[int, int]]:
            sfp.seek(s_clus_off(dclus))
            blk = sfp.read(clus_bytes)
            res = {}
            for off in range(0, clus_bytes, 32):
                ent = blk[off : off + 32]
                if ent[0] == 0x00:
                    break
                if ent[0] == 0xE5 or ent[11] == 0x0F:
                    continue
                raw_nm = ent[0:8].decode("ascii", "replace").rstrip()
                raw_ex = ent[8:11].decode("ascii", "replace").rstrip()
                nm = f"{raw_nm}.{raw_ex}" if raw_ex else raw_nm
                hi = struct.unpack_from("<H", ent, 20)[0]
                lo = struct.unpack_from("<H", ent, 26)[0]
                sz = struct.unpack_from("<I", ent, 28)[0]
                res[nm] = ((hi << 16) | lo, sz)
            return res

        root_ents = list_dir(c_root)
        if "BOOT" not in root_ents:
            return False
        boot_ents = list_dir(root_ents["BOOT"][0])
        model_nam_bytes = b"Qwen3-4B.gguf\n"
        if "MODEL.NAM" in boot_ents:
            mc, msz = boot_ents["MODEL.NAM"]
            sfp.seek(s_clus_off(mc))
            model_nam_bytes = sfp.read(min(clus_bytes, msz))

        model_files = []
        for idx in range(16):
            cn = f"MODEL.G{idx:02d}"
            if cn in boot_ents:
                model_files.append((cn, boot_ents[cn][0], boot_ents[cn][1]))
        if not model_files and "QWEN3.GGU" in boot_ents:
            model_files.append(("MODEL.G00", boot_ents["QWEN3.GGU"][0], boot_ents["QWEN3.GGU"][1]))
        if not model_files:
            return False

        total_model_sz = sum(x[2] for x in model_files)
        nvfw_sz = nvfw.stat().st_size
        payload_bytes = (
            bootx64.stat().st_size + kernel.stat().st_size + total_model_sz + nvfw_sz + 96 * 1024 * 1024
        )
        new_total_bytes = max(
            384 * 1024 * 1024,
            ((payload_bytes + 16 * 1024 * 1024 - 1) // (16 * 1024 * 1024)) * (16 * 1024 * 1024),
        )
        new_disk_secs = new_total_bytes // bps
        new_esp_start = 2048
        new_esp_secs = new_disk_secs - new_esp_start - 64
        est_clus = (new_esp_secs - reserved) // spc + 4
        new_fat_sz = ((est_clus * 4) + bps - 1) // bps + 128
        while (reserved + num_fats * new_fat_sz) % spc != 0:
            new_fat_sz += 1
        new_data_start = reserved + num_fats * new_fat_sz
        new_num_clus = (new_esp_secs - new_data_start) // spc
        nfat = array.array("I", [0]) * (new_num_clus + 2)
        nfat[0] = 0x0FFFFFF8
        nfat[1] = 0x0FFFFFFF

        def d_clus_off(c: int) -> int:
            return new_esp_start * bps + (new_data_start + (c - 2) * spc) * bps

        tmp_img = img_path.with_suffix(".img.tmp")
        with open(tmp_img, "wb") as dfp:
            dfp.truncate(new_total_bytes)
            nxt = 2

            def alloc_dir() -> int:
                nonlocal nxt
                c = nxt; nxt += 1; nfat[c] = 0x0FFFFFFF
                return c

            def write_bytes(b: bytes) -> tuple[int, int]:
                nonlocal nxt
                nc = max(1, (len(b) + clus_bytes - 1) // clus_bytes)
                first = nxt
                for i in range(nc):
                    nfat[first + i] = (first + i + 1) if (i + 1 < nc) else 0x0FFFFFFF
                dfp.seek(d_clus_off(first))
                dfp.write(b)
                nxt += nc
                return first, len(b)

            def copy_chain(start_c: int, byte_len: int) -> tuple[int, int]:
                nonlocal nxt
                nc = max(1, (byte_len + clus_bytes - 1) // clus_bytes)
                first = nxt
                for i in range(nc):
                    nfat[first + i] = (first + i + 1) if (i + 1 < nc) else 0x0FFFFFFF
                dfp.seek(d_clus_off(first))
                cur = start_c
                rem = byte_len
                while rem > 0 and 2 <= cur < min(len(sfat), 0x0FFFFFF8):
                    run_start = cur
                    run_cnt = 1
                    while (
                        rem > run_cnt * clus_bytes
                        and (sfat[cur] & 0x0FFFFFFF) == cur + 1
                        and run_cnt < 2048
                    ):
                        cur += 1
                        run_cnt += 1
                    sfp.seek(s_clus_off(run_start))
                    take = min(rem, run_cnt * clus_bytes)
                    dfp.write(sfp.read(take))
                    rem -= take
                    cur = sfat[cur] & 0x0FFFFFFF
                nxt += nc
                return first, byte_len

            dc_root = alloc_dir()
            dc_efi = alloc_dir()
            dc_efi_boot = alloc_dir()
            dc_boot = alloc_dir()

            c_st, sz_st = write_bytes(b"\\EFI\\BOOT\\BOOTX64.EFI\r\n")
            c_bx, sz_bx = write_bytes(bootx64.read_bytes())
            c_kr, sz_kr = write_bytes(kernel.read_bytes())
            c_nm, sz_nm = write_bytes(model_nam_bytes)
            c_nv, sz_nv = write_bytes(nvfw.read_bytes())

            chunk_ents = b""
            for cname, old_fc, old_sz in model_files:
                nc_first, _ = copy_chain(old_fc, old_sz)
                chunk_ents += dir_entry(cname, 0x20, nc_first, old_sz)

            def wdir(c: int, raw_e: bytes) -> None:
                dfp.seek(d_clus_off(c))
                dfp.write(raw_e.ljust(clus_bytes, b"\x00"))

            wdir(dc_root, dir_entry("LLM_EFI", 0x08, 0, 0) + dir_entry("EFI", 0x10, dc_efi, 0) + dir_entry("BOOT", 0x10, dc_boot, 0) + dir_entry("STARTUP.NSH", 0x20, c_st, sz_st))
            wdir(dc_efi, dir_entry(".", 0x10, dc_efi, 0) + dir_entry("..", 0x10, 0, 0) + dir_entry("BOOT", 0x10, dc_efi_boot, 0))
            wdir(dc_efi_boot, dir_entry(".", 0x10, dc_efi_boot, 0) + dir_entry("..", 0x10, dc_efi, 0) + dir_entry("BOOTX64.EFI", 0x20, c_bx, sz_bx))
            wdir(dc_boot, dir_entry(".", 0x10, dc_boot, 0) + dir_entry("..", 0x10, 0, 0) + dir_entry("LLMEFI64.ELF", 0x20, c_kr, sz_kr) + dir_entry("MODEL.NAM", 0x20, c_nm, sz_nm) + dir_entry("NVFW.BIN", 0x20, c_nv, sz_nv) + chunk_ents)

            bpb = bytearray(512)
            bpb[0:3] = b"\xEB\x58\x90"; bpb[3:11] = b"MSWIN4.1"
            struct.pack_into("<HBHBHHBHHHII", bpb, 11, bps, spc, reserved, num_fats, 0, 0, 0xF8, 0, 63, 255, new_esp_start, new_esp_secs)
            struct.pack_into("<IHHIHH12sBBBI11s8s", bpb, 36, new_fat_sz, 0, 0, dc_root, 1, 6, b"\x00" * 12, 0x80, 0, 0x29, 0x20261213, b"LLM_EFI    ", b"FAT32   ")
            bpb[510:512] = b"\x55\xAA"
            fsinfo = bytearray(512)
            struct.pack_into("<I", fsinfo, 0, 0x41615252)
            struct.pack_into("<I", fsinfo, 484, 0x61417272)
            struct.pack_into("<II", fsinfo, 488, new_num_clus - (nxt - 2), nxt)
            struct.pack_into("<I", fsinfo, 508, 0xAA550000)
            dfp.seek(new_esp_start * bps); dfp.write(bpb); dfp.write(fsinfo)
            dfp.seek(new_esp_start * bps + 6 * bps); dfp.write(bpb); dfp.write(fsinfo)
            if sys.byteorder != "little":
                nfat.byteswap()
            fb = nfat.tobytes()
            for fi in range(num_fats):
                dfp.seek(new_esp_start * bps + (reserved + fi * new_fat_sz) * bps)
                dfp.write(fb)

            esp_end_lba = new_esp_start + new_esp_secs - 1
            mbr = bytearray(512)
            struct.pack_into("<BBBBBBBBII", mbr, 446, 0x00, 0x00, 0x02, 0x00, 0xEE, 0xFE, 0xFF, 0xFF, 1, min(0xFFFFFFFF, new_disk_secs - 1))
            mbr[510:512] = b"\x55\xAA"
            dfp.seek(0); dfp.write(mbr)

            entries = bytearray(128 * 128)
            esp_type_guid = uuid.UUID("C12A7328-F81F-11D2-BA4B-00A0C93EC93B").bytes_le
            part_guid = uuid.UUID("11223344-5566-7788-99AA-BBCCDDEEFF25").bytes_le
            name_utf16 = "llm.efi UEFI".encode("utf-16le").ljust(72, b"\x00")
            struct.pack_into("<16s16sQQQ72s", entries, 0, esp_type_guid, part_guid, new_esp_start, esp_end_lba, 0, name_utf16)
            entries_crc = zlib.crc32(entries) & 0xFFFFFFFF
            disk_guid = uuid.UUID("CAFEBABE-2030-4096-8086-009E40525000").bytes_le
            first_usable = 34; last_usable = new_disk_secs - 34

            def mk_gpt(my_lba: int, alt_lba: int, elba: int) -> bytes:
                hdr = bytearray(92)
                struct.pack_into("<8sIIIIQQQQ16sQIII", hdr, 0, b"EFI PART", 0x00010000, 92, 0, 0, my_lba, alt_lba, first_usable, last_usable, disk_guid, elba, 128, 128, entries_crc)
                struct.pack_into("<I", hdr, 16, zlib.crc32(hdr) & 0xFFFFFFFF)
                return bytes(hdr).ljust(512, b"\x00")

            dfp.seek(1 * bps); dfp.write(mk_gpt(1, new_disk_secs - 1, 2)); dfp.write(entries)
            belba = new_disk_secs - 33
            dfp.seek(belba * bps); dfp.write(entries); dfp.write(mk_gpt(new_disk_secs - 1, 1, belba))

    os.replace(tmp_img, img_path)
    return True


def patch_kernel_in_fat32_img(
    img_path: Path,
    bootx64: Path,
    kernel: Path,
    expected_model_name: str | None = None,
    nvfw: Path | None = None,
) -> bool:
    if not img_path.exists():
        return False
    esp_base_off = 2048 * 512
    with open(img_path, "r+b") as fp:
        fp.seek(esp_base_off)
        bpb = fp.read(512)
        if len(bpb) < 512 or bpb[510:512] != b"\x55\xAA" or bpb[82:87] != b"FAT32":
            return False
        bps, spc, reserved, num_fats = struct.unpack_from("<HBHB", bpb, 11)
        esp_sectors = struct.unpack_from("<I", bpb, 32)[0]
        fat_sz, _, _, c_root = struct.unpack_from("<IHHI", bpb, 36)
        clus_bytes = bps * spc
        data_start = reserved + num_fats * fat_sz
        num_clusters = (esp_sectors - data_start) // spc

        def clus_offset(c: int) -> int:
            return esp_base_off + (data_start + (c - 2) * spc) * bps

        fp.seek(esp_base_off + reserved * bps)
        raw_fat = fp.read((num_clusters + 2) * 4)
        if len(raw_fat) < (num_clusters + 2) * 4:
            return False
        fat = array.array("I")
        fat.frombytes(raw_fat)
        if sys.byteorder != "little":
            fat.byteswap()

        def find_entry(dir_clus: int, name: str):
            target = make_short_name(name)
            base = clus_offset(dir_clus)
            fp.seek(base)
            blk = fp.read(clus_bytes)
            for off in range(0, clus_bytes, 32):
                ent = blk[off : off + 32]
                if ent[0] == 0x00:
                    break
                if ent[0:11] == target:
                    hi = struct.unpack_from("<H", ent, 20)[0]
                    lo = struct.unpack_from("<H", ent, 26)[0]
                    sz = struct.unpack_from("<I", ent, 28)[0]
                    return base + off, ((hi << 16) | lo), sz
            return None

        e_efi = find_entry(c_root, "EFI")
        e_boot = find_entry(c_root, "BOOT")
        if not e_efi or not e_boot:
            return False
        e_efi_boot = find_entry(e_efi[1], "BOOT")
        if not e_efi_boot:
            return False

        if expected_model_name is not None:
            e_nam = find_entry(e_boot[1], "MODEL.NAM")
            if not e_nam:
                return False
            fp.seek(clus_offset(e_nam[1]))
            cur_nam = fp.read(min(clus_bytes, e_nam[2])).decode("ascii", errors="replace").strip()
            if cur_nam != expected_model_name[:62]:
                return False

        def replace_or_create_file(dir_clus: int, fname: str, payload: bytes, allow_create: bool = False) -> bool:
            found = find_entry(dir_clus, fname)
            ent_off = 0
            if found:
                ent_off, old_c, _ = found
                c = old_c
                steps = 0
                while 2 <= c < min(len(fat), 0x0FFFFFF8) and steps <= num_clusters:
                    nxt = fat[c] & 0x0FFFFFFF
                    fat[c] = 0
                    c = nxt
                    steps += 1
            elif allow_create:
                base = clus_offset(dir_clus)
                fp.seek(base)
                blk = fp.read(clus_bytes)
                slot_off = -1
                for off in range(0, clus_bytes - 32, 32):
                    if blk[off] == 0x00 or blk[off] == 0xE5:
                        slot_off = off
                        break
                if slot_off < 0:
                    return False
                ent_off = base + slot_off
            else:
                return False

            need = max(1, (len(payload) + clus_bytes - 1) // clus_bytes)
            alloc = []
            for cand in range(2, num_clusters + 2):
                if fat[cand] == 0:
                    alloc.append(cand)
                    if len(alloc) == need:
                        break
            if len(alloc) < need:
                return False

            for i, cl in enumerate(alloc):
                fat[cl] = alloc[i + 1] if (i + 1 < need) else 0x0FFFFFFF
                chunk = payload[i * clus_bytes : (i + 1) * clus_bytes]
                fp.seek(clus_offset(cl))
                fp.write(chunk.ljust(clus_bytes, b"\x00"))

            first = alloc[0]
            if not found:
                fp.seek(ent_off)
                fp.write(dir_entry(fname, 0x20, first, len(payload)))
            else:
                fp.seek(ent_off + 20)
                fp.write(struct.pack("<H", (first >> 16) & 0xFFFF))
                fp.seek(ent_off + 26)
                fp.write(struct.pack("<HI", first & 0xFFFF, len(payload)))
            return True

        if not replace_or_create_file(e_efi_boot[1], "BOOTX64.EFI", bootx64.read_bytes(), False):
            return False
        if not replace_or_create_file(e_boot[1], "LLMEFI64.ELF", kernel.read_bytes(), False):
            return False
        if nvfw and nvfw.exists():
            nvfw_bytes = nvfw.read_bytes()
            exist_nv = find_entry(e_boot[1], "NVFW.BIN")
            exist_clus = max(1, (exist_nv[2] + clus_bytes - 1) // clus_bytes) if exist_nv else 0
            cur_free = sum(1 for c in range(2, num_clusters + 2) if fat[c] == 0)
            need_nv = max(1, (len(nvfw_bytes) + clus_bytes - 1) // clus_bytes)
            if cur_free + exist_clus < need_nv:
                fp.close()
                return repack_expanded_fat32_img(img_path, bootx64, kernel, nvfw)
            if not replace_or_create_file(e_boot[1], "NVFW.BIN", nvfw_bytes, True):
                return False

        cmdline_txt = os.environ.get("LLM_EFI_CMDLINE", "").strip()
        cmdline_payload = (cmdline_txt + "\n").encode("utf-8") if cmdline_txt else b" \n"
        if not replace_or_create_file(e_boot[1], "CMDLINE.TXT", cmdline_payload, True):
            return False

        free_cnt = sum(1 for c in range(2, num_clusters + 2) if fat[c] == 0)
        if sys.byteorder != "little":
            fat.byteswap()
        fat_out = fat.tobytes()
        for f_idx in range(num_fats):
            fp.seek(esp_base_off + (reserved + f_idx * fat_sz) * bps)
            fp.write(fat_out)

        for fs_sec in (1, 7):
            fp.seek(esp_base_off + fs_sec * bps + 488)
            fp.write(struct.pack("<I", free_cnt))

    return True


def main() -> None:
    if len(sys.argv) >= 2 and sys.argv[1] == "--patch-kernel":
        if len(sys.argv) < 4:
            raise SystemExit("Usage: make_standalone_usb.py --patch-kernel <img_path> <build_dir>")
        img_path = Path(sys.argv[2])
        build_dir = Path(sys.argv[3])
        bootx64_path = build_dir / "BOOTX64.EFI"
        kernel_path = build_dir / "llmefi64.elf"
        nvfw_p = ensure_nvfw_bundle(build_dir)
        subprocess.run(
            [sys.executable, str(Path(__file__).parent / "build_uefi_loader.py"), str(bootx64_path)],
            check=True,
        )
        if not patch_kernel_in_fat32_img(img_path, bootx64_path, kernel_path, None, nvfw_p):
            raise SystemExit(f"[ERROR] Could not hot-patch FAT32 kernel inside {img_path}")
        print(f"[OK] Hot-patched BOOTX64.EFI + LLMEFI64.ELF + NVFW.BIN inside {img_path}")
        return

    if len(sys.argv) >= 2 and sys.argv[1] == "--sync-usb":
        if len(sys.argv) < 5:
            raise SystemExit("Usage: make_standalone_usb.py --sync-usb <usb_mount_dir> <build_dir> <gguf_path>")
        usb_dir = Path(sys.argv[2])
        build_dir = Path(sys.argv[3])
        gguf_arg = Path(sys.argv[4])
        if not gguf_arg.exists():
            raise SystemExit(f"[ERROR] GGUF model not found at {gguf_arg}")
        bootx64_path = build_dir / "BOOTX64.EFI"
        kernel_path = build_dir / "llmefi64.elf"
        subprocess.run(
            [sys.executable, str(Path(__file__).parent / "build_uefi_loader.py"), str(bootx64_path)],
            check=True,
        )
        sync_mounted_usb_stick(usb_dir, bootx64_path, kernel_path, gguf_arg)
        return

    build_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("build")
    default_4b = Path(os.path.expanduser("~/models/Qwen3-4B-Q4_0.gguf"))
    default_17b = Path(os.path.expanduser("~/models/Qwen3-1.7B-Q4_0.gguf"))
    gguf_arg = (
        Path(sys.argv[2])
        if len(sys.argv) > 2
        else (default_4b if default_4b.exists() else default_17b)
    )
    out_img = Path(sys.argv[3]) if len(sys.argv) > 3 else (build_dir / "llm_efi.img")
    if not gguf_arg.exists():
        raise SystemExit(f"[ERROR] GGUF model not found at {gguf_arg}")

    kernel_path = build_dir / "llmefi64.elf"
    bootx64_path = build_dir / "BOOTX64.EFI"

    subprocess.run(
        [sys.executable, str(Path(__file__).parent / "build_uefi_loader.py"), str(bootx64_path)],
        check=True,
    )

    nvfw_p = ensure_nvfw_bundle(build_dir)
    if out_img.exists() and out_img.stat().st_size > gguf_arg.stat().st_size:
        if patch_kernel_in_fat32_img(out_img, bootx64_path, kernel_path, gguf_arg.name, nvfw_p):
            print(
                f"[OK] Fast-updated BOOTX64.EFI, LLMEFI64.ELF & NVFW.BIN in {out_img} "
                f"(native FAT32 patch, {gguf_arg.name} chunks cached!)"
            )
            return

    build_streaming_gpt_fat32(out_img, bootx64_path, kernel_path, gguf_arg, nvfw_p)


if __name__ == "__main__":
    main()
