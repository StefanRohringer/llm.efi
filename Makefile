# llm.efi — Lean Bare-Metal UEFI USB + NVIDIA SM75 SASS LLM Engine
# Zero Linux | Zero Windows | Zero CUDA | Zero libc

CC         := gcc
CXX        := g++
LD         := ld
OBJCOPY    := objcopy
QEMU       := qemu-system-x86_64
SMP_CORES  ?= $(shell nproc 2>/dev/null || echo 4)
QEMU_ACCEL := $(shell [ -r /dev/kvm ] && [ -w /dev/kvm ] && echo "-enable-kvm -cpu host" || echo "-cpu max")
OVMF_BIOS  := $(shell [ -f /usr/share/ovmf/OVMF.fd ] && echo "/usr/share/ovmf/OVMF.fd" || echo "/usr/share/OVMF/OVMF_CODE.fd")

BUILD_DIR  := build
KERNEL64   := $(BUILD_DIR)/llmefi64.elf
KERNEL     := $(BUILD_DIR)/llmefi.elf
BOOT_EFI   := $(BUILD_DIR)/BOOTX64.EFI
NVFW_BIN   := $(BUILD_DIR)/nvfw.bin
USB_IMG    := $(BUILD_DIR)/llm_efi.img

MODEL      ?=
RAM        ?= 6G

COMMON_FLAGS := -O3 -g -Wall -Wextra -MMD -MP -ffreestanding -fno-stack-protector \
                -fno-pic -fno-pie -mno-red-zone -mcmodel=kernel -msse2 \
                -Iinclude

CFLAGS   := $(COMMON_FLAGS) -std=gnu17
CXXFLAGS := $(COMMON_FLAGS) -std=gnu++20 -fno-exceptions -fno-rtti \
            -fno-use-cxa-atexit -fno-threadsafe-statics
ASFLAGS  := -m64 -g
LDFLAGS  := -nostdlib -z max-page-size=0x1000 -T arch/x86_64/linker.ld

ASM_SRCS := arch/x86_64/boot.S arch/x86_64/isr.S arch/x86_64/ap_trampoline.S
C_SRCS   := arch/x86_64/cpu.c arch/x86_64/console.c arch/x86_64/gop_term.c \
            arch/x86_64/idt.c arch/x86_64/smp.c arch/x86_64/mouse.c \
            arch/x86_64/xhci_hid.c arch/x86_64/nv_direct.c \
            kernel/string.c kernel/memory.c kernel/sha256.c kernel/main.c \
            tensor/simd_kernels.c services/shell.c
CXX_SRCS := tensor/gguf_engine.cpp

OBJS := $(patsubst %.S,$(BUILD_DIR)/%.o,$(ASM_SRCS)) \
        $(patsubst %.c,$(BUILD_DIR)/%.o,$(C_SRCS)) \
        $(patsubst %.cpp,$(BUILD_DIR)/%.o,$(CXX_SRCS))
DEPS := $(OBJS:.o=.d)

.PHONY: all efi nvfw nvfw-tu10x usb-img test run-uefi run-headless clean

all: $(KERNEL) $(BOOT_EFI)

$(BUILD_DIR)/%.o: %.S
	@mkdir -p $(dir $@)
	$(CC) $(ASFLAGS) -c $< -o $@

$(BUILD_DIR)/%.o: %.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/%.o: %.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(KERNEL64): $(OBJS) arch/x86_64/linker.ld
	$(LD) $(LDFLAGS) $(OBJS) -o $@

$(KERNEL): $(KERNEL64)
	$(OBJCOPY) -O elf32-i386 $< $@
	@echo "[OK] Built kernel: $@ ($(shell du -h $(KERNEL64) | cut -f1) ELF64)"

$(BOOT_EFI): arch/x86_64/uefi_boot.c tools/build_uefi_loader.py
	python3 tools/build_uefi_loader.py $@

efi: $(BOOT_EFI)

# Pack locally installed NVIDIA firmware from /lib/firmware/nvidia (never committed!)
nvfw-tu10x:
	@mkdir -p $(BUILD_DIR)
	python3 tools/pack_nvidia_fw.py --tu10x-only $(NVFW_BIN)

nvfw:
	@mkdir -p $(BUILD_DIR)
	python3 tools/pack_nvidia_fw.py $(NVFW_BIN)

# Build a bootable GPT+FAT32 UEFI USB image (splits >4 GiB GGUF models into 2 GiB chunks automatically)
usb-img: $(KERNEL64) $(BOOT_EFI)
	@if [ -z "$(MODEL)" ] || [ ! -f "$(MODEL)" ]; then \
		echo "Usage: make usb-img MODEL=/path/to/model.gguf"; \
		exit 1; \
	fi
	python3 tools/make_standalone_usb.py $(BUILD_DIR) "$(MODEL)" $(USB_IMG)

# Smoke-test kernel boot + SMP + SIMD bench + GMMU v2 + SASS QMD self-check in headless QEMU
test: $(KERNEL)
	$(QEMU) $(QEMU_ACCEL) -smp $(SMP_CORES) -m 512M -nographic -no-reboot \
		-kernel $(KERNEL) \
		-append "nogop autorun=smp;mem;bench;nvgpu_gmmu;nvgpu_sass;poweroff"

# Boot the UEFI USB image in QEMU/OVMF
run-uefi: $(USB_IMG)
	$(QEMU) $(QEMU_ACCEL) -machine q35 -smp $(SMP_CORES) -m $(RAM) -bios $(OVMF_BIOS) \
		-vga std -serial stdio -no-reboot \
		-drive id=hd0,if=none,format=raw,file=$(USB_IMG) -device virtio-blk-pci,drive=hd0,bootindex=0

# Run a GGUF model directly in headless QEMU (CPU AVX2/SSE2 fallback path)
run-headless: $(KERNEL)
	@if [ -z "$(MODEL)" ] || [ ! -f "$(MODEL)" ]; then \
		echo "Usage: make run-headless MODEL=/path/to/model.gguf"; \
		exit 1; \
	fi
	$(QEMU) $(QEMU_ACCEL) -smp $(SMP_CORES) -m $(RAM) -nographic -no-reboot \
		-kernel $(KERNEL) -initrd "$(MODEL)" -append "nogop"

clean:
	rm -rf $(BUILD_DIR)

-include $(DEPS)
