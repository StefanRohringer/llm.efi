/*
 * llm.efi - Native 64-Bit Freestanding UEFI Bootloader (BOOTX64.EFI)
 * - Zero GRUB | Zero Linux | Zero gnu-efi | Pure RIP-Relative MS-ABI C17
 * - Multi-Chunk FAT32 -> Contiguous 64-Bit High-RAM (>= 4 GiB, up to 32 GiB) GGUF Mapper:
 *   reassembles \BOOT\MODEL.G00 .. \BOOT\MODEL.G15 seamlessly in 64-bit physical RAM.
 * - Sets native UEFI GOP framebuffer, copies ACPI 2.0 RSDP for SMP, calls ExitBootServices(),
 *   and jumps directly into `_start_uefi64` of `LLMEFI64.ELF`.
 */

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>

#define EFIAPI __attribute__((ms_abi))
typedef uint64_t EFI_STATUS;
typedef void    *EFI_HANDLE;
typedef uint16_t CHAR16;

#define EFI_SUCCESS 0ULL
#define EFI_ERROR(s) (((int64_t)(s)) < 0)

typedef struct {
    uint32_t Data1;
    uint16_t Data2;
    uint16_t Data3;
    uint8_t  Data4[8];
} EFI_GUID;

typedef struct {
    uint64_t Signature;
    uint32_t Revision;
    uint32_t HeaderSize;
    uint32_t CRC32;
    uint32_t Reserved;
} EFI_TABLE_HEADER;

typedef struct {
    uint16_t ScanCode;
    CHAR16   UnicodeChar;
} EFI_INPUT_KEY;

typedef struct EFI_SIMPLE_TEXT_INPUT_PROTOCOL {
    EFI_STATUS (EFIAPI *Reset)(struct EFI_SIMPLE_TEXT_INPUT_PROTOCOL *This, uint8_t ExtendedVerification);
    EFI_STATUS (EFIAPI *ReadKeyStroke)(struct EFI_SIMPLE_TEXT_INPUT_PROTOCOL *This, EFI_INPUT_KEY *Key);
    void *WaitForKey;
} EFI_SIMPLE_TEXT_INPUT_PROTOCOL;

typedef struct EFI_SIMPLE_TEXT_OUTPUT_PROTOCOL {
    void *Reset;
    EFI_STATUS (EFIAPI *OutputString)(struct EFI_SIMPLE_TEXT_OUTPUT_PROTOCOL *This, const CHAR16 *String);
    void *TestString;
    void *QueryMode;
    void *SetMode;
    void *SetAttribute;
    EFI_STATUS (EFIAPI *ClearScreen)(struct EFI_SIMPLE_TEXT_OUTPUT_PROTOCOL *This);
} EFI_SIMPLE_TEXT_OUTPUT_PROTOCOL;

typedef struct {
    uint32_t Type;
    uint64_t PhysicalStart;
    uint64_t VirtualStart;
    uint64_t NumberOfPages;
    uint64_t Attribute;
} EFI_MEMORY_DESCRIPTOR;

typedef enum {
    AllocateAnyPages = 0,
    AllocateMaxAddress = 1,
    AllocateAddress = 2
} EFI_ALLOCATE_TYPE;

typedef enum {
    EfiLoaderCode = 1,
    EfiLoaderData = 2,
    EfiBootServicesCode = 3,
    EfiBootServicesData = 4,
    EfiConventionalMemory = 7
} EFI_MEMORY_TYPE;

typedef struct {
    EFI_TABLE_HEADER Hdr;
    void *RaiseTPL;
    void *RestoreTPL;
    EFI_STATUS (EFIAPI *AllocatePages)(uint32_t Type, uint32_t MemoryType, uint64_t Pages, uint64_t *Memory);
    EFI_STATUS (EFIAPI *FreePages)(uint64_t Memory, uint64_t Pages);
    EFI_STATUS (EFIAPI *GetMemoryMap)(uint64_t *MemoryMapSize, EFI_MEMORY_DESCRIPTOR *MemoryMap,
                                      uint64_t *MapKey, uint64_t *DescriptorSize, uint32_t *DescriptorVersion);
    EFI_STATUS (EFIAPI *AllocatePool)(uint32_t PoolType, uint64_t Size, void **Buffer);
    EFI_STATUS (EFIAPI *FreePool)(void *Buffer);
    void *CreateEvent;
    void *SetTimer;
    void *WaitForEvent;
    void *SignalEvent;
    void *CloseEvent;
    void *CheckEvent;
    void *InstallProtocolInterface;
    void *ReinstallProtocolInterface;
    void *UninstallProtocolInterface;
    EFI_STATUS (EFIAPI *HandleProtocol)(EFI_HANDLE Handle, const EFI_GUID *Protocol, void **Interface);
    void *Reserved;
    void *RegisterProtocolNotify;
    void *LocateHandle;
    void *LocateDevicePath;
    void *InstallConfigurationTable;
    void *ImageLoad;
    void *ImageStart;
    void *Exit;
    void *ImageUnload;
    EFI_STATUS (EFIAPI *ExitBootServices)(EFI_HANDLE ImageHandle, uint64_t MapKey);
    void *GetNextMonotonicCount;
    EFI_STATUS (EFIAPI *Stall)(uint64_t Microseconds);
    EFI_STATUS (EFIAPI *SetWatchdogTimer)(uint64_t Timeout, uint64_t WatchdogCode, uint64_t DataSize, CHAR16 *WatchdogData);
    void *ConnectController;
    void *DisconnectController;
    void *OpenProtocol;
    void *CloseProtocol;
    void *OpenProtocolInformation;
    void *ProtocolsPerHandle;
    void *LocateHandleBuffer;
    EFI_STATUS (EFIAPI *LocateProtocol)(const EFI_GUID *Protocol, void *Registration, void **Interface);
} EFI_BOOT_SERVICES;

typedef struct {
    EFI_GUID VendorGuid;
    void    *VendorTable;
} EFI_CONFIGURATION_TABLE;

typedef struct {
    EFI_TABLE_HEADER                 Hdr;
    CHAR16                          *FirmwareVendor;
    uint32_t                         FirmwareRevision;
    EFI_HANDLE                       ConsoleInHandle;
    EFI_SIMPLE_TEXT_INPUT_PROTOCOL  *ConIn;
    EFI_HANDLE                       ConsoleOutHandle;
    EFI_SIMPLE_TEXT_OUTPUT_PROTOCOL *ConOut;
    EFI_HANDLE                       StandardErrorHandle;
    EFI_SIMPLE_TEXT_OUTPUT_PROTOCOL *StdErr;
    void                            *RuntimeServices;
    EFI_BOOT_SERVICES               *BootServices;
    uint64_t                         NumberOfTableEntries;
    EFI_CONFIGURATION_TABLE         *ConfigurationTable;
} EFI_SYSTEM_TABLE;

typedef struct {
    uint32_t        Revision;
    EFI_HANDLE      ParentHandle;
    EFI_SYSTEM_TABLE *SystemTable;
    EFI_HANDLE      DeviceHandle;
} EFI_LOADED_IMAGE_PROTOCOL;

typedef struct EFI_FILE_PROTOCOL {
    uint64_t Revision;
    EFI_STATUS (EFIAPI *Open)(struct EFI_FILE_PROTOCOL *This, struct EFI_FILE_PROTOCOL **NewHandle,
                              const CHAR16 *FileName, uint64_t OpenMode, uint64_t Attributes);
    EFI_STATUS (EFIAPI *Close)(struct EFI_FILE_PROTOCOL *This);
    void *Delete;
    EFI_STATUS (EFIAPI *Read)(struct EFI_FILE_PROTOCOL *This, uint64_t *BufferSize, void *Buffer);
    void *Write;
    void *GetPosition;
    void *SetPosition;
    EFI_STATUS (EFIAPI *GetInfo)(struct EFI_FILE_PROTOCOL *This, const EFI_GUID *InformationType,
                                 uint64_t *BufferSize, void *Buffer);
} EFI_FILE_PROTOCOL;

typedef struct EFI_SIMPLE_FILE_SYSTEM_PROTOCOL {
    uint64_t Revision;
    EFI_STATUS (EFIAPI *OpenVolume)(struct EFI_SIMPLE_FILE_SYSTEM_PROTOCOL *This, EFI_FILE_PROTOCOL **Root);
} EFI_SIMPLE_FILE_SYSTEM_PROTOCOL;

typedef struct {
    uint64_t Size;
    uint64_t FileSize;
    uint64_t PhysicalSize;
    uint8_t  Pad[256];
} EFI_FILE_INFO_MIN;

typedef struct {
    uint32_t Version;
    uint32_t HorizontalResolution;
    uint32_t VerticalResolution;
    uint32_t PixelFormat; /* 0 = RGBX, 1 = BGRX, 2 = BitMask, 3 = BltOnly */
    struct { uint32_t RedMask, GreenMask, BlueMask, ReservedMask; } PixelInformation;
    uint32_t PixelsPerScanLine;
} EFI_GRAPHICS_OUTPUT_MODE_INFORMATION;

typedef struct {
    uint32_t                              MaxMode;
    uint32_t                              Mode;
    EFI_GRAPHICS_OUTPUT_MODE_INFORMATION *Info;
    uint64_t                              SizeOfInfo;
    uint64_t                              FrameBufferBase;
    uint64_t                              FrameBufferSize;
} EFI_GRAPHICS_OUTPUT_PROTOCOL_MODE;

typedef struct EFI_GRAPHICS_OUTPUT_PROTOCOL {
    EFI_STATUS (EFIAPI *QueryMode)(struct EFI_GRAPHICS_OUTPUT_PROTOCOL *This, uint32_t ModeNumber,
                                   uint64_t *SizeOfInfo, EFI_GRAPHICS_OUTPUT_MODE_INFORMATION **Info);
    EFI_STATUS (EFIAPI *SetMode)(struct EFI_GRAPHICS_OUTPUT_PROTOCOL *This, uint32_t ModeNumber);
    void *Blt;
    EFI_GRAPHICS_OUTPUT_PROTOCOL_MODE *Mode;
} EFI_GRAPHICS_OUTPUT_PROTOCOL;

/* ELF64 structures */
typedef struct {
    uint8_t  e_ident[16];
    uint16_t e_type;
    uint16_t e_machine;
    uint32_t e_version;
    uint64_t e_entry;
    uint64_t e_phoff;
    uint64_t e_shoff;
    uint32_t e_flags;
    uint16_t e_ehsize;
    uint16_t e_phentsize;
    uint16_t e_phnum;
} Elf64_Ehdr;

typedef struct {
    uint32_t p_type;
    uint32_t p_flags;
    uint64_t p_offset;
    uint64_t p_vaddr;
    uint64_t p_paddr;
    uint64_t p_filesz;
    uint64_t p_memsz;
    uint64_t p_align;
} Elf64_Phdr;

static void u_memzero(void *dst, uint64_t n) {
    uint8_t *d = (uint8_t *)dst;
    for (uint64_t i = 0; i < n; ++i) d[i] = 0;
}

static void u_memcpy(void *dst, const void *src, uint64_t n) {
    uint8_t *d = (uint8_t *)dst;
    const uint8_t *s = (const uint8_t *)src;
    for (uint64_t i = 0; i < n; ++i) d[i] = s[i];
}

static bool guid_eq(const EFI_GUID *a, const EFI_GUID *b) {
    const uint64_t *pa = (const uint64_t *)a;
    const uint64_t *pb = (const uint64_t *)b;
    return (pa[0] == pb[0]) && (pa[1] == pb[1]);
}

static void u_puts(EFI_SIMPLE_TEXT_OUTPUT_PROTOCOL *con, const char *ascii) {
    if (!con || !ascii) return;
    CHAR16 buf[128];
    size_t p = 0;
    while (*ascii) {
        if (*ascii == '\n') {
            buf[p++] = '\r';
        }
        buf[p++] = (CHAR16)(uint8_t)(*ascii++);
        if (p >= 124) {
            buf[p] = 0;
            con->OutputString(con, buf);
            p = 0;
        }
    }
    if (p > 0) {
        buf[p] = 0;
        con->OutputString(con, buf);
    }
}

static void u_put_u64(EFI_SIMPLE_TEXT_OUTPUT_PROTOCOL *con, uint64_t v) {
    char tmp[24];
    int i = 0;
    if (v == 0) tmp[i++] = '0';
    else while (v > 0) { tmp[i++] = (char)('0' + (v % 10ULL)); v /= 10ULL; }
    char out[24];
    int o = 0;
    while (i > 0) out[o++] = tmp[--i];
    out[o] = '\0';
    u_puts(con, out);
}

static uint64_t get_file_size(EFI_FILE_PROTOCOL *f) {
    EFI_GUID fi_guid = { 0x09576e92, 0x6d3f, 0x11d2, {0x8e,0x39,0x00,0xa0,0xc9,0x69,0x72,0x3b} };
    EFI_FILE_INFO_MIN info;
    uint64_t sz = sizeof(info);
    if (EFI_ERROR(f->GetInfo(f, &fi_guid, &sz, &info))) return 0;
    return info.FileSize;
}

static bool read_file_into_span(EFI_FILE_PROTOCOL *f, uint8_t *dst, uint64_t part_size,
                                uint64_t *io_global_done, uint64_t global_total, uint64_t *io_next_pct,
                                EFI_SIMPLE_TEXT_OUTPUT_PROTOCOL *con, bool show_progress) {
    uint64_t done = 0;
    const uint64_t chunk_max = 16ULL * 1024ULL * 1024ULL;
    while (done < part_size) {
        uint64_t req = part_size - done;
        if (req > chunk_max) req = chunk_max;
        if (EFI_ERROR(f->Read(f, &req, dst + done)) || req == 0) return false;
        done += req;
        if (io_global_done) *io_global_done += req;
        if (show_progress && global_total >= chunk_max && io_global_done && io_next_pct) {
            uint64_t pct = ((*io_global_done) * 100ULL) / global_total;
            while (pct >= *io_next_pct && *io_next_pct <= 100ULL) {
                u_puts(con, " ");
                u_put_u64(con, *io_next_pct);
                u_puts(con, "%");
                *io_next_pct += 20ULL;
            }
        }
    }
    return true;
}

static bool read_full_file(EFI_FILE_PROTOCOL *f, uint8_t *dst, uint64_t total_size,
                           EFI_SIMPLE_TEXT_OUTPUT_PROTOCOL *con, bool show_progress) {
    uint64_t g_done = 0, next_pct = 20ULL;
    return read_file_into_span(f, dst, total_size, &g_done, total_size, &next_pct, con, show_progress);
}

/* Optional \BOOT\CMDLINE.TXT -> Multiboot2 command line tag (first line, printable ASCII) */
static uint32_t load_cmdline_file(EFI_FILE_PROTOCOL *root, char *dst, uint32_t cap) {
    const CHAR16 kCmdPath[] = { '\\','B','O','O','T','\\','C','M','D','L','I','N','E','.','T','X','T',0 };
    EFI_FILE_PROTOCOL *cf = NULL;
    dst[0] = '\0';
    if (EFI_ERROR(root->Open(root, &cf, kCmdPath, 1ULL, 0)) || !cf) return 0;
    char tmp[1024];
    uint64_t sz = sizeof(tmp);
    uint32_t w = 0;
    if (!EFI_ERROR(cf->Read(cf, &sz, tmp))) {
        for (uint64_t i = 0; i < sz && w + 1 < cap; ++i) {
            char c = tmp[i];
            if (c == '\r' || c == '\n' || c == '\0') break;
            if (c >= 32 && c <= 126) dst[w++] = c;
        }
    }
    while (w > 0 && dst[w - 1] == ' ') w--;
    dst[w] = '\0';
    cf->Close(cf);
    return w;
}

/* Score GOP display modes: prefer 1920x1080 -> 1920x1200 -> 1680x1050 -> 1600x900 -> 1440x900 -> 1280x1024 -> 1024x768 */
static int score_gop_mode(uint32_t w, uint32_t h, uint32_t fmt) {
    if (fmt > 2) return -1; /* BltOnly has no linear framebuffer */
    if (w == 1920 && h == 1080) return 1000;
    if (w == 1920 && h == 1200) return 950;
    if (w == 2560 && h == 1440) return 920;
    if (w == 1680 && h == 1050) return 900;
    if (w == 1600 && h == 900)  return 880;
    if (w == 1440 && h == 900)  return 860;
    if (w == 1366 && h == 768)  return 820;
    if (w == 1280 && h == 1024) return 800;
    if (w == 1280 && h == 800)  return 780;
    if (w == 1280 && h == 720)  return 760;
    if (w == 1024 && h == 768)  return 700;
    if (w >= 800 && h >= 600 && w <= 2560 && h <= 1600) return 500 + (int)(w / 16);
    return -1;
}

EFI_STATUS EFIAPI efi_main(EFI_HANDLE ImageHandle, EFI_SYSTEM_TABLE *SystemTable) {
    EFI_BOOT_SERVICES *BS = SystemTable->BootServices;
    EFI_SIMPLE_TEXT_OUTPUT_PROTOCOL *Con = SystemTable->ConOut;

    BS->SetWatchdogTimer(0, 0, 0, NULL);
    if (Con && Con->ClearScreen) Con->ClearScreen(Con);
    u_puts(Con, "====================================================================\n");
    u_puts(Con, "  llm.efi UEFI Loader (Zero GRUB | Zero Linux)\n");
    u_puts(Con, "  Multi-Chunk >4 GiB High-RAM GGUF + NVFW + GOP + SMP\n");
    u_puts(Con, "====================================================================\n");

    /* 1. Open Boot Volume via LoadedImage -> SimpleFileSystem */
    EFI_GUID li_guid  = { 0x5B1B31A1, 0x9562, 0x11d2, {0x8E,0x3F,0x00,0xA0,0xC9,0x69,0x72,0x3B} };
    EFI_GUID sfs_guid = { 0x0964e5b22, 0x6459, 0x11d2, {0x8e,0x39,0x00,0xa0,0xc9,0x69,0x72,0x3b} };

    EFI_LOADED_IMAGE_PROTOCOL *li = NULL;
    if (EFI_ERROR(BS->HandleProtocol(ImageHandle, &li_guid, (void **)&li)) || !li) {
        u_puts(Con, "[ERR] LoadedImage protocol failed.\n");
        for (;;) __asm__ volatile("hlt");
    }

    EFI_SIMPLE_FILE_SYSTEM_PROTOCOL *sfs = NULL;
    if (EFI_ERROR(BS->HandleProtocol(li->DeviceHandle, &sfs_guid, (void **)&sfs)) || !sfs) {
        u_puts(Con, "[ERR] SimpleFileSystem protocol failed.\n");
        for (;;) __asm__ volatile("hlt");
    }

    EFI_FILE_PROTOCOL *root = NULL;
    if (EFI_ERROR(sfs->OpenVolume(sfs, &root)) || !root) {
        u_puts(Con, "[ERR] OpenVolume failed.\n");
        for (;;) __asm__ volatile("hlt");
    }

    /* 2. Reserve low physical kernel zone [1 MiB, 24 MiB) per-page BEFORE any dynamic allocations
     *    so neither kbuf_phys nor GGUF/NVFW/GetMemoryMap buffers can ever overlap
     *    LLMEFI64.ELF segments, even on fragmented UEFI firmware maps. Unpack PT_LOAD after ExitBootServices. */
    for (uint64_t pg = 0x100000ULL; pg < 0x1800000ULL; pg += 4096ULL) {
        uint64_t req_pg = pg;
        (void)BS->AllocatePages(AllocateAddress, EfiLoaderCode, 1, &req_pg);
    }

    const CHAR16 kKernelPath[] = { '\\','B','O','O','T','\\','L','L','M','E','F','I','6','4','.','E','L','F',0 };
    EFI_FILE_PROTOCOL *kf = NULL;
    if (EFI_ERROR(root->Open(root, &kf, kKernelPath, 1ULL, 0)) || !kf) {
        u_puts(Con, "[ERR] Missing \\BOOT\\LLMEFI64.ELF!\n");
        for (;;) __asm__ volatile("hlt");
    }
    uint64_t ksize = get_file_size(kf);
    uint64_t kbuf_phys = 0;
    if (ksize < 4096 || EFI_ERROR(BS->AllocatePages(AllocateAnyPages, EfiLoaderData, (ksize + 4095ULL) >> 12, &kbuf_phys))) {
        u_puts(Con, "[ERR] Cannot allocate buffer for LLMEFI64.ELF.\n");
        for (;;) __asm__ volatile("hlt");
    }
    if (!read_full_file(kf, (uint8_t *)(uintptr_t)kbuf_phys, ksize, Con, false)) {
        u_puts(Con, "[ERR] Failed reading LLMEFI64.ELF.\n");
        for (;;) __asm__ volatile("hlt");
    }
    kf->Close(kf);

    const Elf64_Ehdr *eh = (const Elf64_Ehdr *)(uintptr_t)kbuf_phys;
    if (eh->e_ident[0] != 0x7F || eh->e_ident[1] != 'E' ||
        eh->e_ident[2] != 'L'  || eh->e_ident[3] != 'F' ||
        eh->e_ident[4] != 2U   || eh->e_machine != 62U ||
        eh->e_phentsize < sizeof(Elf64_Phdr) || eh->e_phnum == 0 ||
        eh->e_phoff > ksize ||
        (uint64_t)eh->e_phnum > (ksize - eh->e_phoff) / eh->e_phentsize) {
        u_puts(Con, "[ERR] Invalid ELF64 kernel image.\n");
        for (;;) __asm__ volatile("hlt");
    }

    uint64_t min_paddr = ~0ULL, max_paddr = 0;
    const Elf64_Phdr *entry_ph = NULL;
    for (uint16_t i = 0; i < eh->e_phnum; ++i) {
        const Elf64_Phdr *ph = (const Elf64_Phdr *)(uintptr_t)(kbuf_phys + eh->e_phoff + (uint64_t)i * eh->e_phentsize);
        if (ph->p_type != 1U || ph->p_memsz == 0) continue;
        if (ph->p_filesz > ph->p_memsz ||
            ph->p_offset > ksize ||
            ph->p_filesz > ksize - ph->p_offset ||
            ph->p_paddr > ~0ULL - ph->p_memsz) {
            u_puts(Con, "[ERR] Out-of-bounds ELF64 PT_LOAD segment.\n");
            for (;;) __asm__ volatile("hlt");
        }
        if (ph->p_paddr < min_paddr) {
            min_paddr = ph->p_paddr;
            entry_ph  = ph;
        }
        if (ph->p_paddr + ph->p_memsz > max_paddr) max_paddr = ph->p_paddr + ph->p_memsz;
    }
    if (!entry_ph || min_paddr < 0x100000ULL || max_paddr <= min_paddr) {
        u_puts(Con, "[ERR] Invalid ELF64 PT_LOAD physical range.\n");
        for (;;) __asm__ volatile("hlt");
    }
    /* Reserve any additional pages above 24 MiB if the kernel ever grows past 24 MiB */
    for (uint64_t pg = 0x1800000ULL; pg < ((max_paddr + 4095ULL) & ~4095ULL); pg += 4096ULL) {
        uint64_t req_pg = pg;
        (void)BS->AllocatePages(AllocateAddress, EfiLoaderCode, 1, &req_pg);
    }

    /* Locate "LLMEFI64" -> _start_uefi64 anchor directly inside staged ELF segment */
    uint64_t entry64 = 0;
    if (entry_ph->p_filesz >= 64ULL) {
        const uint32_t *scan = (const uint32_t *)(uintptr_t)(kbuf_phys + entry_ph->p_offset);
        uint32_t max_words = (entry_ph->p_filesz >= 2064ULL) ? 512U : (uint32_t)((entry_ph->p_filesz - 16ULL) >> 2);
        for (uint32_t w = 0; w < max_words; ++w) {
            if (scan[w] == 0x454D4C4CU && scan[w + 1] == 0x34364946U) {
                entry64 = *(const uint64_t *)(uintptr_t)(&scan[w + 2]);
                break;
            }
        }
    }
    if (entry64 == 0) {
        u_puts(Con, "[ERR] LLMEFI64 64-bit entry anchor not found in kernel!\n");
        for (;;) __asm__ volatile("hlt");
    }
    u_puts(Con, "[OK] Staged 64-Bit bare-metal kernel.\n");

    /* 3. Load Multi-Chunk (> 4 GiB FAT32-safe!) GGUF AI Model into ONE Contiguous 64-Bit High-RAM Buffer!
     *    Primary scheme : \BOOT\MODEL.G00 .. \BOOT\MODEL.G15 (up to 16 x 2 GiB = 32 GiB!) + optional \BOOT\MODEL.NAM
     *    Legacy fallback: \BOOT\QWEN3.GGU + optional \BOOT\QWEN3.GG1 .. \BOOT\QWEN3.GG9 */
    /* Helper to read a 1-line model display name from a UTF-8/ASCII .NAM file */
    char m1_label[64], m2_label[64], m3_label[64];
    u_memzero(m1_label, sizeof(m1_label));
    u_memzero(m2_label, sizeof(m2_label));
    u_memzero(m3_label, sizeof(m3_label));
    {
        const char *d1 = "Qwen3-4B.gguf";
        for (int i = 0; d1[i]; ++i) m1_label[i] = d1[i];
        const char *d2 = "Model-Slot-2.gguf";
        for (int i = 0; d2[i]; ++i) m2_label[i] = d2[i];
        const char *d3 = "Model-Slot-3.gguf";
        for (int i = 0; d3[i]; ++i) m3_label[i] = d3[i];
    }
    for (int slot = 0; slot < 3; ++slot) {
        const CHAR16 kNam1[] = { '\\','B','O','O','T','\\','M','O','D','E','L','.','N','A','M',0 };
        const CHAR16 kNam2[] = { '\\','B','O','O','T','\\','M','2','.','N','A','M',0 };
        const CHAR16 kNam3[] = { '\\','B','O','O','T','\\','M','3','.','N','A','M',0 };
        const CHAR16 *kPath  = (slot == 0) ? kNam1 : ((slot == 1) ? kNam2 : kNam3);
        char *dst_lbl        = (slot == 0) ? m1_label : ((slot == 1) ? m2_label : m3_label);
        EFI_FILE_PROTOCOL *nf = NULL;
        if (!EFI_ERROR(root->Open(root, &nf, kPath, 1ULL, 0)) && nf) {
            uint64_t nsz = get_file_size(nf);
            if (nsz > 0) {
                if (nsz > 62ULL) nsz = 62ULL;
                char tmp_n[64];
                u_memzero(tmp_n, sizeof(tmp_n));
                if (!EFI_ERROR(nf->Read(nf, &nsz, tmp_n)) && nsz > 0) {
                    size_t w = 0;
                    for (uint64_t i = 0; i < nsz && w < 62U; ++i) {
                        char c = tmp_n[i];
                        if (c == '\r' || c == '\n' || c == '\0') break;
                        if (c >= 32 && c <= 126) dst_lbl[w++] = c;
                    }
                    if (w > 0) dst_lbl[w] = '\0';
                }
            }
            nf->Close(nf);
        }
    }

    /* Check optional 2nd (\BOOT\M2.G00), 3rd (\BOOT\M3.G00 = Qwen4-35B MoE), and Diagnostic (\BOOT\MODEL.NBN) */
    bool has_m2 = false, has_m3 = false, has_nbn = false;
    {
        const CHAR16 kM20[] = { '\\','B','O','O','T','\\','M','2','.','G','0','0',0 };
        EFI_FILE_PROTOCOL *tf = NULL;
        if (!EFI_ERROR(root->Open(root, &tf, kM20, 1ULL, 0)) && tf) {
            if (get_file_size(tf) > 0) has_m2 = true;
            tf->Close(tf);
        }
        const CHAR16 kM30[] = { '\\','B','O','O','T','\\','M','3','.','G','0','0',0 };
        EFI_FILE_PROTOCOL *t3 = NULL;
        if (!EFI_ERROR(root->Open(root, &t3, kM30, 1ULL, 0)) && t3) {
            if (get_file_size(t3) > 0) has_m3 = true;
            t3->Close(t3);
        }
        const CHAR16 kNbn[] = { '\\','B','O','O','T','\\','M','O','D','E','L','.','N','B','N',0 };
        EFI_FILE_PROTOCOL *bf = NULL;
        if (!EFI_ERROR(root->Open(root, &bf, kNbn, 1ULL, 0)) && bf) {
            if (get_file_size(bf) > 0) has_nbn = true;
            bf->Close(bf);
        }
    }

    /* Slot codes: 1 = MODEL.G*, 2 = M2.G*, 3 = M3.G* (if has_m3) or MODEL.NBN, 4 = MODEL.NBN (when has_m3) */
    int nbn_key_slot = has_m3 ? 4 : 3;
    int chosen_slot  = 1;
    if ((has_m2 || has_m3) && SystemTable->ConIn && BS->Stall) {
        u_puts(Con, "\n  [AI MODEL SELECTOR] Multiple Standalone LLMs on USB:\n");
        u_puts(Con, "    [1] "); u_puts(Con, m1_label); u_puts(Con, " (Fast 4B Default)\n");
        if (has_m2) {
            u_puts(Con, "    [2] "); u_puts(Con, m2_label); u_puts(Con, " (Slot 2 Multi-Chunk >4GiB)\n");
        }
        if (has_m3) {
            u_puts(Con, "    [3] "); u_puts(Con, m3_label); u_puts(Con, " (Slot 3 Multi-Chunk >4GiB)\n");
        }
        if (has_nbn) {
            u_puts(Con, has_m3 ? "    [4] " : "    [3] ");
            u_puts(Con, "MODEL.NBN (Optional Diagnostic)\n");
        }
        u_puts(Con, "  Press [1]");
        if (has_m2)  u_puts(Con, ", [2]");
        if (has_m3)  u_puts(Con, ", [3]");
        if (has_nbn) u_puts(Con, has_m3 ? ", or [4]" : ", or [3]");
        u_puts(Con, " within 5s (auto-booting [1]): ");

        EFI_INPUT_KEY key;
        while (!EFI_ERROR(SystemTable->ConIn->ReadKeyStroke(SystemTable->ConIn, &key))) {}
        for (int tenth = 50; tenth > 0; --tenth) {
            if ((tenth % 10) == 0) {
                u_put_u64(Con, (uint64_t)(tenth / 10));
                u_puts(Con, ".. ");
            }
            if (!EFI_ERROR(SystemTable->ConIn->ReadKeyStroke(SystemTable->ConIn, &key))) {
                if (key.UnicodeChar == '2' && has_m2) { chosen_slot = 2; break; }
                if (key.UnicodeChar == '3' && has_m3) { chosen_slot = 3; break; }
                if (key.UnicodeChar == '3' && !has_m3 && has_nbn) { chosen_slot = 4; break; }
                if (key.UnicodeChar == '4' && has_m3 && has_nbn)  { chosen_slot = 4; break; }
                if (key.UnicodeChar == '1' || key.UnicodeChar == '\r' || key.UnicodeChar == '\n') {
                    chosen_slot = 1;
                    break;
                }
            }
            BS->Stall(100000ULL); /* 100 ms */
        }
        u_puts(Con, "-> Slot [");
        u_put_u64(Con, (uint64_t)((chosen_slot == 4) ? nbn_key_slot : chosen_slot));
        u_puts(Con, "]\n");
    }

    char mod_label[64];
    u_memzero(mod_label, sizeof(mod_label));
    {
        const char *src_l = (chosen_slot == 2) ? m2_label
                          : ((chosen_slot == 3) ? m3_label
                          : ((chosen_slot == 4) ? "MODEL.NBN" : m1_label));
        for (int i = 0; src_l[i] && i < 62; ++i) mod_label[i] = src_l[i];
    }

    EFI_FILE_PROTOCOL *mparts[16];
    uint64_t           msizes[16];
    uint32_t           n_parts = 0;
    uint64_t           mod_phys = 0, mod_total = 0;
    for (uint32_t i = 0; i < 16; ++i) { mparts[i] = NULL; msizes[i] = 0; }

    if (chosen_slot == 4) {
        const CHAR16 kNbn[] = { '\\','B','O','O','T','\\','M','O','D','E','L','.','N','B','N',0 };
        EFI_FILE_PROTOCOL *bf = NULL;
        if (!EFI_ERROR(root->Open(root, &bf, kNbn, 1ULL, 0)) && bf) {
            uint64_t bsz = get_file_size(bf);
            if (bsz > 0) {
                mparts[0] = bf; msizes[0] = bsz; mod_total = bsz; n_parts = 1;
            } else {
                bf->Close(bf);
            }
        }
    } else if (chosen_slot == 2 || chosen_slot == 3) {
        CHAR16 slot_ch = (chosen_slot == 3) ? '3' : '2';
        for (uint32_t idx = 0; idx < 16; ++idx) {
            CHAR16 pbuf[20] = {
                '\\','B','O','O','T','\\','M', slot_ch, '.','G',
                (CHAR16)('0' + (idx / 10U)), (CHAR16)('0' + (idx % 10U)), 0
            };
            EFI_FILE_PROTOCOL *pf = NULL;
            if (EFI_ERROR(root->Open(root, &pf, pbuf, 1ULL, 0)) || !pf) break;
            uint64_t psz = get_file_size(pf);
            if (psz == 0) { pf->Close(pf); break; }
            mparts[n_parts] = pf;
            msizes[n_parts] = psz;
            mod_total      += psz;
            n_parts++;
        }
    } else {
        /* Probe \BOOT\MODEL.G00 .. \BOOT\MODEL.G15 */
        for (uint32_t idx = 0; idx < 16; ++idx) {
            CHAR16 pbuf[20] = {
                '\\','B','O','O','T','\\','M','O','D','E','L','.','G',
                (CHAR16)('0' + (idx / 10U)), (CHAR16)('0' + (idx % 10U)), 0
            };
            EFI_FILE_PROTOCOL *pf = NULL;
            if (EFI_ERROR(root->Open(root, &pf, pbuf, 1ULL, 0)) || !pf) break;
            uint64_t psz = get_file_size(pf);
            if (psz == 0) { pf->Close(pf); break; }
            mparts[n_parts] = pf;
            msizes[n_parts] = psz;
            mod_total      += psz;
            n_parts++;
        }
    }

    /* Fallback to legacy \BOOT\QWEN3.GGU + optional \BOOT\QWEN3.GG1 .. GG9 */
    if (n_parts == 0) {
        const CHAR16 kMod0[] = { '\\','B','O','O','T','\\','Q','W','E','N','3','.','G','G','U',0 };
        EFI_FILE_PROTOCOL *pf0 = NULL;
        if (!EFI_ERROR(root->Open(root, &pf0, kMod0, 1ULL, 0)) && pf0) {
            uint64_t sz0 = get_file_size(pf0);
            if (sz0 > 0) {
                mparts[n_parts] = pf0;
                msizes[n_parts] = sz0;
                mod_total      += sz0;
                n_parts++;
                for (uint32_t idx = 1; idx <= 9; ++idx) {
                    CHAR16 pbuf[20] = {
                        '\\','B','O','O','T','\\','Q','W','E','N','3','.','G','G',
                        (CHAR16)('0' + idx), 0
                    };
                    EFI_FILE_PROTOCOL *pfn = NULL;
                    if (EFI_ERROR(root->Open(root, &pfn, pbuf, 1ULL, 0)) || !pfn) break;
                    uint64_t szn = get_file_size(pfn);
                    if (szn == 0) { pfn->Close(pfn); break; }
                    mparts[n_parts] = pfn;
                    msizes[n_parts] = szn;
                    mod_total      += szn;
                    n_parts++;
                }
            } else {
                pf0->Close(pf0);
            }
        }
    }

    if (n_parts > 0 && mod_total > 0) {
        uint64_t mpages = (mod_total + 4095ULL) >> 12;
        if (!EFI_ERROR(BS->AllocatePages(AllocateAnyPages, EfiLoaderData, mpages, &mod_phys))) {
            u_puts(Con, "[AI] Loading ");
            u_put_u64(Con, mod_total / (1024ULL * 1024ULL));
            u_puts(Con, " MiB GGUF (");
            u_put_u64(Con, n_parts);
            u_puts(Con, " chunk(s), ");
            u_puts(Con, mod_label);
            u_puts(Con, ") -> High-RAM:");

            uint64_t g_done = 0, next_pct = 20ULL, cur_off = 0;
            bool ok = true;
            for (uint32_t p = 0; p < n_parts; ++p) {
                if (!read_file_into_span(mparts[p], (uint8_t *)(uintptr_t)(mod_phys + cur_off),
                                         msizes[p], &g_done, mod_total, &next_pct, Con, true)) {
                    ok = false;
                    break;
                }
                cur_off += msizes[p];
            }
            if (ok) {
                u_puts(Con, " -> READY!\n");
            } else {
                u_puts(Con, " -> [ERR] Read failed, falling back to built-in NBN1.\n");
                BS->FreePages(mod_phys, mpages);
                mod_phys  = 0;
                mod_total = 0;
            }
        } else {
            u_puts(Con, "[WARN] Insufficient RAM for ");
            u_put_u64(Con, mod_total / (1024ULL * 1024ULL));
            u_puts(Con, " MiB GGUF; booting built-in NBN1.\n");
            mod_total = 0;
        }
        for (uint32_t p = 0; p < n_parts; ++p) {
            if (mparts[p]) mparts[p]->Close(mparts[p]);
        }
    }

    /* 3b. Optional Signed NVIDIA GPU Firmware Bundle (\BOOT\NVFW.BIN -> Tag 0x4E56) */
    uint64_t nvfw_phys = 0, nvfw_size = 0;
    {
        const CHAR16 kNvfwPath[] = { '\\','B','O','O','T','\\','N','V','F','W','.','B','I','N',0 };
        EFI_FILE_PROTOCOL *ff = NULL;
        if (!EFI_ERROR(root->Open(root, &ff, kNvfwPath, 1ULL, 0)) && ff) {
            uint64_t fsz = get_file_size(ff);
            if (fsz >= 64ULL) {
                uint64_t fpages = (fsz + 4095ULL) >> 12;
                if (!EFI_ERROR(BS->AllocatePages(AllocateAnyPages, EfiLoaderData, fpages, &nvfw_phys))) {
                    u_puts(Con, "[NV] Loading Signed NVIDIA GSP/Falcon Firmware (");
                    u_put_u64(Con, fsz / 1024ULL);
                    u_puts(Con, " KiB)...");
                    if (read_full_file(ff, (uint8_t *)(uintptr_t)nvfw_phys, fsz, Con, false)) {
                        nvfw_size = fsz;
                        u_puts(Con, " -> READY!\n");
                    } else {
                        BS->FreePages(nvfw_phys, fpages);
                        nvfw_phys = 0;
                    }
                }
            }
                    ff->Close(ff);
        }
    }

    /* 3c. Optional \BOOT\CMDLINE.TXT */
    char cmdline[512];
    uint32_t cmdline_len = load_cmdline_file(root, cmdline, sizeof(cmdline));
    if (cmdline_len > 0) {
        u_puts(Con, "[OK] Kernel command line: ");
        u_puts(Con, cmdline);
        u_puts(Con, "\n");
    }
    root->Close(root);

    /* 4. Switch UEFI GOP Display to Native Full-HD 1920x1080x32! */
    EFI_GUID gop_guid = { 0x9042a9de, 0x23dc, 0x4a38, {0x96,0xfb,0x7a,0xde,0xd0,0x80,0x51,0x6a} };
    EFI_GRAPHICS_OUTPUT_PROTOCOL *gop = NULL;
    uint64_t fb_phys = 0;
    uint32_t fb_w = 0, fb_h = 0, fb_pitch = 0;
    uint8_t  fb_bgr = 1;

    if (!EFI_ERROR(BS->LocateProtocol(&gop_guid, NULL, (void **)&gop)) && gop && gop->Mode) {
        int best_score = -1;
        uint32_t best_mode = gop->Mode->Mode;
        for (uint32_t m = 0; m < gop->Mode->MaxMode; ++m) {
            EFI_GRAPHICS_OUTPUT_MODE_INFORMATION *mi = NULL;
            uint64_t isz = 0;
            if (!EFI_ERROR(gop->QueryMode(gop, m, &isz, &mi)) && mi) {
                int sc = score_gop_mode(mi->HorizontalResolution, mi->VerticalResolution, mi->PixelFormat);
                if (sc > best_score) {
                    best_score = sc;
                    best_mode  = m;
                }
            }
        }
        if (best_score > 0 && best_mode != gop->Mode->Mode) {
            gop->SetMode(gop, best_mode);
        }
        if (gop->Mode->Info && gop->Mode->FrameBufferBase != 0) {
            fb_phys  = gop->Mode->FrameBufferBase;
            fb_w     = gop->Mode->Info->HorizontalResolution;
            fb_h     = gop->Mode->Info->VerticalResolution;
            fb_pitch = gop->Mode->Info->PixelsPerScanLine * 4U;
            uint32_t pf = gop->Mode->Info->PixelFormat;
            if (pf == 0) fb_bgr = 0; /* RGBX -> byte 0 is Red (kernel enables BGR swap) */
            else if (pf == 1) fb_bgr = 1; /* BGRX -> byte 0 is Blue (native 0x00RRGGBB in LE) */
            else if (pf == 2) fb_bgr = (gop->Mode->Info->PixelInformation.BlueMask == 0xFFU) ? 1 : 0;
        }
    }

    /* 5. Find ACPI 2.0 / 1.0 RSDP in UEFI SystemTable->ConfigurationTable for 8-Core SMP */
    EFI_GUID acpi2_guid = { 0x8868e871, 0xe4f1, 0x11d3, {0xbc,0x22,0x00,0x80,0xc7,0x3c,0x88,0x81} };
    EFI_GUID acpi1_guid = { 0xeb9d2d30, 0x2d88, 0x11d3, {0x9a,0x16,0x00,0x90,0x27,0x3f,0xc1,0x4d} };
    const void *rsdp_ptr = NULL;
    bool rsdp_v2 = false;
    for (uint64_t i = 0; i < SystemTable->NumberOfTableEntries; ++i) {
        if (guid_eq(&SystemTable->ConfigurationTable[i].VendorGuid, &acpi2_guid)) {
            rsdp_ptr = SystemTable->ConfigurationTable[i].VendorTable;
            rsdp_v2  = true;
            break;
        }
        if (!rsdp_ptr && guid_eq(&SystemTable->ConfigurationTable[i].VendorGuid, &acpi1_guid)) {
            rsdp_ptr = SystemTable->ConfigurationTable[i].VendorTable;
        }
    }

    /* 6. Allocate Handoff Page (< 4 GiB if possible, else anywhere < 64 GiB), GetMemoryMap & ExitBootServices */
    uint64_t mb_phys = 0x3F000000ULL;
    if (EFI_ERROR(BS->AllocatePages(AllocateMaxAddress, EfiLoaderData, 8, &mb_phys))) {
        if (EFI_ERROR(BS->AllocatePages(AllocateAnyPages, EfiLoaderData, 8, &mb_phys))) {
            for (;;) __asm__ volatile("hlt");
        }
    }

    uint64_t mmap_buf_phys = 0;
    BS->AllocatePages(AllocateAnyPages, EfiLoaderData, 8, &mmap_buf_phys);
    EFI_MEMORY_DESCRIPTOR *mmap = (EFI_MEMORY_DESCRIPTOR *)(uintptr_t)mmap_buf_phys;
    uint64_t mmap_sz = 8 * 4096, map_key = 0, desc_sz = 0;
    uint32_t desc_ver = 0;

    for (int tries = 0; tries < 5; ++tries) {
        mmap_sz = 8 * 4096;
        if (EFI_ERROR(BS->GetMemoryMap(&mmap_sz, mmap, &map_key, &desc_sz, &desc_ver))) continue;
        if (!EFI_ERROR(BS->ExitBootServices(ImageHandle, map_key))) break;
    }

    /* 6b. Unpack staged ELF64 PT_LOAD segments into physical memory now that BootServices are inactive */
    for (uint16_t i = 0; i < eh->e_phnum; ++i) {
        const Elf64_Phdr *ph = (const Elf64_Phdr *)(uintptr_t)(kbuf_phys + eh->e_phoff + (uint64_t)i * eh->e_phentsize);
        if (ph->p_type != 1U || ph->p_memsz == 0) continue;
        u_memzero((void *)(uintptr_t)ph->p_paddr, ph->p_memsz);
        if (ph->p_filesz > 0) {
            u_memcpy((void *)(uintptr_t)ph->p_paddr, (const void *)(uintptr_t)(kbuf_phys + ph->p_offset), ph->p_filesz);
        }
    }

    /* 7. Construct Multiboot2 Handoff Table at `mb_phys` */
    uint8_t *mb = (uint8_t *)(uintptr_t)mb_phys;
    u_memzero(mb, 8 * 4096);
    uint32_t off = 8;

    /* Tag 1: Boot command line (from optional \BOOT\CMDLINE.TXT) */
    if (cmdline_len > 0) {
        uint32_t tsz = 8U + cmdline_len + 1U;
        *(uint32_t *)(mb + off + 0) = 1U;
        *(uint32_t *)(mb + off + 4) = tsz;
        u_memcpy(mb + off + 8, cmdline, cmdline_len + 1U);
        off += (tsz + 7U) & ~7U;
    }

    /* Tag 0x4E42: 64-Bit High-RAM Module Tag (88 bytes -> full 63-char model filename!) */
    if (mod_total > 0 && mod_phys != 0) {
        *(uint32_t *)(mb + off + 0)  = 0x4E42U;
        *(uint32_t *)(mb + off + 4)  = 88U;
        *(uint64_t *)(mb + off + 8)  = mod_phys;
        *(uint64_t *)(mb + off + 16) = mod_total;
        for (int i = 0; i < 63 && mod_label[i]; ++i) mb[off + 24 + i] = (uint8_t)mod_label[i];
        off += 88;
    }

    /* Tag 0x4E56: Signed NVIDIA GSP/Falcon Firmware Bundle (24 bytes) */
    if (nvfw_size >= 64ULL && nvfw_phys != 0) {
        *(uint32_t *)(mb + off + 0)  = 0x4E56U;
        *(uint32_t *)(mb + off + 4)  = 24U;
        *(uint64_t *)(mb + off + 8)  = nvfw_phys;
        *(uint64_t *)(mb + off + 16) = nvfw_size;
        off += 24;
    }

    /* Tag 8: Framebuffer GOP Info */
    if (fb_phys != 0 && fb_w >= 640) {
        *(uint32_t *)(mb + off + 0)  = 8U;
        *(uint32_t *)(mb + off + 4)  = 40U;
        *(uint64_t *)(mb + off + 8)  = fb_phys;
        *(uint32_t *)(mb + off + 16) = fb_pitch;
        *(uint32_t *)(mb + off + 20) = fb_w;
        *(uint32_t *)(mb + off + 24) = fb_h;
        mb[off + 28] = 32U;
        mb[off + 29] = 1U;
        /* 0x00RRGGBB in little-endian memory is [B, G, R, 0] (red_pos=16, blue_pos=0 = BGRX).
         * If GOP is RGBX (fb_bgr == 0), set red_pos=0, blue_pos=16 so the kernel enables BGR swap. */
        mb[off + 32] = fb_bgr ? 16U : 0U;
        mb[off + 33] = 8U;
        mb[off + 34] = 8U;
        mb[off + 35] = 8U;
        mb[off + 36] = fb_bgr ? 0U : 16U;
        mb[off + 37] = 8U;
        off += 40;
    }

    /* Tag 15/14: ACPI RSDP inline copy */
    if (rsdp_ptr) {
        *(uint32_t *)(mb + off + 0) = rsdp_v2 ? 15U : 14U;
        *(uint32_t *)(mb + off + 4) = 48U;
        u_memcpy(mb + off + 8, rsdp_ptr, rsdp_v2 ? 36U : 20U);
        off += 48;
    }

    /* Tag 6: Memory Map (convert UEFI conventional/boot-services pages into MB2 E820 type=1) */
    uint32_t mmap_tag_off = off;
    *(uint32_t *)(mb + off + 0)  = 6U;
    *(uint32_t *)(mb + off + 8)  = 24U;
    *(uint32_t *)(mb + off + 12) = 0U;
    off += 16;

    uint64_t n_desc = (desc_sz > 0) ? (mmap_sz / desc_sz) : 0;
    uint32_t last_entry_off = 0;
    for (uint64_t i = 0; i < n_desc && off + 48 < 8 * 4096; ++i) {
        const EFI_MEMORY_DESCRIPTOR *d = (const EFI_MEMORY_DESCRIPTOR *)((const uint8_t *)mmap + i * desc_sz);
        uint64_t ds  = d->PhysicalStart;
        uint64_t dln = d->NumberOfPages << 12;
        uint64_t de  = ds + dln;
        uint32_t e820_type = 2U; /* Reserved (includes EfiLoaderData holding our GGUF model & kernel!) */
        if (d->Type == EfiConventionalMemory || d->Type == EfiBootServicesCode || d->Type == EfiBootServicesData) {
            uint64_t kguard_end = (max_paddr + 0x1FFFFFULL) & ~0x1FFFFFULL;
            if (ds < kguard_end) {
                if (de <= kguard_end) {
                    e820_type = 2U;
                } else {
                    ds  = kguard_end;
                    dln = de - ds;
                    if (!(de > mb_phys && ds < (mb_phys + 8ULL * 4096ULL))) {
                        e820_type = 1U;
                    }
                }
            } else if (!(de > mb_phys && ds < (mb_phys + 8ULL * 4096ULL))) {
                e820_type = 1U;
            }
        }
        /* Coalesce adjacent usable/reserved UEFI descriptors into contiguous spans for HugePage Arena! */
        if (last_entry_off != 0 &&
            *(uint32_t *)(mb + last_entry_off + 16) == e820_type &&
            (*(uint64_t *)(mb + last_entry_off + 0) + *(uint64_t *)(mb + last_entry_off + 8)) == ds) {
            *(uint64_t *)(mb + last_entry_off + 8) += dln;
        } else {
            last_entry_off = off;
            *(uint64_t *)(mb + off + 0)  = ds;
            *(uint64_t *)(mb + off + 8)  = dln;
            *(uint32_t *)(mb + off + 16) = e820_type;
            *(uint32_t *)(mb + off + 20) = 0U;
            off += 24;
        }
    }
    *(uint32_t *)(mb + mmap_tag_off + 4) = off - mmap_tag_off;

    /* Tag 0: End Tag */
    *(uint32_t *)(mb + off + 0) = 0U;
    *(uint32_t *)(mb + off + 4) = 8U;
    off += 8;
    *(uint32_t *)(mb + 0) = off;
    *(uint32_t *)(mb + 4) = 0U;

    /* 8. Jump straight into 64-bit Ring-0 `_start_uefi64(0x36D76289, mb_phys)`! */
    __asm__ volatile(
        "cli\n\t"
        "movl $0x36D76289, %%edi\n\t"
        "movq %0, %%rsi\n\t"
        "jmp  *%1\n\t"
        :
        : "r"(mb_phys), "r"(entry64)
        : "rdi", "rsi", "memory"
    );
    for (;;) __asm__ volatile("hlt");
}
