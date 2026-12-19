#pragma once

#include "types.h"

#ifdef __cplusplus
extern "C" {
#endif

#define XHCI_MAX_USB_DEVS 16U

typedef struct {
    uint8_t  slot_id;
    uint8_t  root_port;
    uint8_t  speed;
    uint8_t  dev_class;
    uint8_t  if_class;
    uint16_t vendor_id;
    uint16_t product_id;
    bool     is_wifi;
    bool     is_usb_net;
    uint32_t chip_info;
    char     name[56];
    char     driver_tag[28];
} xhci_usb_dev_t;

typedef struct {
    bool     present;
    bool     online;
    uint8_t  pci_bus;
    uint8_t  pci_slot;
    uint8_t  pci_func;
    uint16_t vendor_id;
    uint16_t device_id;
    uint64_t mmio_phys;
    uint32_t max_ports;
    uint32_t max_slots;
    uint32_t ctx_size;
    uint32_t keyboards_found;
    uint32_t mice_found;
    uint32_t hubs_found;
    uint32_t wifi_found;
    uint32_t usb_net_found;
    uint32_t usb_dev_count;
    uint64_t irq_events;
    xhci_usb_dev_t usb_devs[XHCI_MAX_USB_DEVS];
} xhci_hid_info_t;

/* Discover PCIe xHCI USB 3.x Controller, perform BIOS->OS Handoff & enumerate USB devices */
void xhci_hid_init(void);

/* Hot-plug rescan for newly attached USB devices (e.g. Smartphone USB-Tethering or Wi-Fi stick) */
void xhci_usb_rescan_ports(void);

/* Non-blocking Event Ring poll (called automatically from console_try_getc, mouse_poll & net_http_poll) */
void xhci_hid_poll(void);

/* Native Ring-0 USB Network Transport (USB RNDIS Smartphone Wi-Fi Tethering & CDC-ECM USB-Ethernet) */
bool     xhci_usb_net_is_online(char *out_name, size_t cap, uint8_t out_mac[6]);
int      xhci_usb_net_tx(const void *eth_frame, uint16_t eth_len);
uint16_t xhci_usb_net_poll_rx(uint8_t *out_eth_buf, uint16_t max_len);

/* Format live USB 3.x bus inventory & Wi-Fi / USB-Tethering status */
void xhci_format_usb_report(char *out_buf, size_t out_cap);

/* USB Mass Storage (Bulk-Only Transport, SCSI READ/WRITE(10)), block-level access */
uint32_t usb_msc_get_count(void);
bool     usb_msc_open(uint32_t idx, uint32_t *out_block_size, uint64_t *out_blocks,
                      char *out_name, size_t name_cap);
int      usb_msc_read(uint32_t idx, uint64_t lba, uint32_t count, void *buf);
int      usb_msc_write(uint32_t idx, uint64_t lba, uint32_t count, const void *buf);
int      usb_msc_flush(uint32_t idx);

/* Controlled Ring-0 USB EP0 32-bit Control/Vendor Register Read for .ndrv drivers (-1 if absent) */
int64_t  xhci_usb_ctrl_read32(uint16_t vid, uint16_t pid, uint8_t bm_req, uint8_t b_req,
                              uint16_t w_val, uint16_t w_idx);

/* Query active xHCI USB 3.x controller & HID/USB device status */
const xhci_hid_info_t *xhci_hid_get_info(void);

#ifdef __cplusplus
}
#endif
