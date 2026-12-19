/*
 * llm.efi - Native Bare-Metal Ring-0 PCIe xHCI USB 3.0/3.1 HID Driver
 * - Zero Linux | Zero UEFI Runtime Services | Direct Silicon xHCI 1.x MMIO + DMA Rings
 * - Supports Intel PCH xHCI (`8086:a36d`, 64B contexts, Scratchpad Array, BIOS->OS Handoff),
 *   AMD/ASMedia xHCI, QEMU `qemu-xhci` (32B contexts), and 1-level USB 2.0/3.0 Hubs!
 * - Enumerates USB HID Boot Keyboards (German QWERTZ + US QWERTY + AltGr + Key Repeat)
 *   and USB HID Mice / Tablets via Lock-Free Transfer & Event Rings!
 */

#include "xhci_hid.h"
#include "console.h"
#include "cpu.h"
#include "memory.h"
#include "mouse.h"

extern uint64_t boot_pd0[32768];

/* xHCI TRB Types */
#define TRB_NORMAL            1U
#define TRB_SETUP_STAGE       2U
#define TRB_DATA_STAGE        3U
#define TRB_STATUS_STAGE      4U
#define TRB_LINK              6U
#define TRB_ENABLE_SLOT       9U
#define TRB_ADDRESS_DEVICE    11U
#define TRB_CONFIG_ENDPOINT   12U
#define TRB_EVALUATE_CONTEXT  13U
#define TRB_TRANSFER_EVENT    32U
#define TRB_CMD_COMPLETION    33U
#define TRB_PORT_STATUS_CHG   34U
#define TRB_RESET_ENDPOINT    14U
#define TRB_SET_TR_DEQUEUE    16U

#define RING_TRBS             64U
#define EVT_RING_TRBS         128U
#define MAX_HID_ENDPOINTS     8U
#define INTR_BUFS_PER_EP      16U

typedef struct PACKED {
    uint64_t param;
    uint32_t status;
    uint32_t control;
} xhci_trb_t;

typedef struct PACKED {
    uint64_t ring_base;
    uint32_t ring_size;
    uint32_t reserved;
} xhci_erst_entry_t;

typedef struct {
    xhci_trb_t *trbs;
    uint64_t    phys;
    uint32_t    enq;
    uint32_t    cycle;
} xhci_ring_t;

typedef struct {
    bool        active;
    bool        is_keyboard;
    bool        is_abs_tablet;
    uint8_t     slot_id;
    uint8_t     dci;
    uint16_t    mps;
    xhci_ring_t ring;
    uint8_t    *bufs; /* INTR_BUFS_PER_EP * 64 bytes */
    uint32_t    next_buf;
    uint8_t     prev_keys[6];
    uint8_t     held_usage;
    uint8_t     held_mods;
    uint64_t    repeat_next_ms;
} hid_ep_t;

static xhci_hid_info_t    g_info;
static volatile uint8_t  *g_cap_base = NULL;
static volatile uint8_t  *g_op_base  = NULL;
static volatile uint8_t  *g_rt_base  = NULL;
static volatile uint32_t *g_db_base  = NULL;

static uint64_t          *g_dcbaa    = NULL;
static xhci_ring_t        g_cmd_ring;
static xhci_trb_t        *g_evt_trbs = NULL;
static xhci_erst_entry_t *g_erst     = NULL;
static uint32_t           g_evt_deq  = 0;
static uint32_t           g_evt_ccs  = 1;

static uint8_t           *g_slot_dev_ctx[33];
static xhci_ring_t        g_slot_ep0_ring[33];
static hid_ep_t           g_hid_eps[MAX_HID_ENDPOINTS];
static uint32_t           g_num_hid_eps = 0;
static uint32_t           g_port_enum_mask = 0;
static volatile bool      g_in_poll     = false;

#define USB_NET_RX_SLOTS  4U
#define USB_NET_BUF_BYTES 2048U
#define USB_NET_FIFO_CAP  4U

typedef struct {
    bool        online;
    bool        is_rndis;
    uint8_t     slot_id;
    uint8_t     ctrl_if;
    uint8_t     in_dci;
    uint8_t     out_dci;
    uint16_t    in_mps;
    uint16_t    out_mps;
    xhci_ring_t in_ring;
    xhci_ring_t out_ring;
    uint8_t    *rx_dma; /* USB_NET_RX_SLOTS * USB_NET_BUF_BYTES */
    uint8_t    *tx_dma; /* 2 * USB_NET_BUF_BYTES */
    uint32_t    tx_idx;
    uint8_t     mac[6];
    char        name[48];
    uint8_t     fifo_pkt[USB_NET_FIFO_CAP][1536];
    uint16_t    fifo_len[USB_NET_FIFO_CAP];
    uint32_t    fifo_head;
    uint32_t    fifo_tail;
} usb_net_state_t;

static usb_net_state_t    g_usb_net;

/* --- USB Mass Storage (Bulk-Only Transport + SCSI transparent command set) --- */
#define USB_MSC_MAX        2U
#define USB_MSC_BOUNCE     65536U

typedef struct {
    bool        online;     /* Bulk endpoints configured */
    bool        opened;     /* TEST UNIT READY + READ CAPACITY succeeded */
    bool        failed;     /* Unrecoverable transport error (timeout) */
    uint8_t     slot_id;
    uint8_t     iface;
    uint8_t     in_ep;
    uint8_t     out_ep;
    uint8_t     in_dci;
    uint8_t     out_dci;
    xhci_ring_t in_ring;
    xhci_ring_t out_ring;
    uint8_t    *cbw;        /* 64 B DMA */
    uint8_t    *csw;        /* 64 B DMA */
    uint8_t    *bounce;     /* 64 KiB DMA, 64 KiB aligned (never crosses a TRB 64K boundary) */
    uint32_t    tag;
    uint32_t    block_size;
    uint64_t    blocks;
    uint16_t    vid;
    uint16_t    pid;
    char        name[40];
} usb_msc_dev_t;

static usb_msc_dev_t      g_msc[USB_MSC_MAX];
static uint32_t           g_num_msc = 0;

/* --- PCI Configuration Helpers --- */
static uint32_t pci_cfg_read32(uint8_t bus, uint8_t slot, uint8_t func, uint8_t off) {
    uint32_t addr = (1U << 31) | ((uint32_t)bus << 16) |
                    ((uint32_t)slot << 11) | ((uint32_t)func << 8) | (off & 0xFCU);
    __asm__ volatile("outl %0, %1" : : "a"(addr), "Nd"((uint16_t)0xCF8));
    uint32_t val;
    __asm__ volatile("inl %1, %0" : "=a"(val) : "Nd"((uint16_t)0xCFC));
    return val;
}

static void pci_cfg_write32(uint8_t bus, uint8_t slot, uint8_t func, uint8_t off, uint32_t val) {
    uint32_t addr = (1U << 31) | ((uint32_t)bus << 16) |
                    ((uint32_t)slot << 11) | ((uint32_t)func << 8) | (off & 0xFCU);
    __asm__ volatile("outl %0, %1" : : "a"(addr), "Nd"((uint16_t)0xCF8));
    __asm__ volatile("outl %0, %1" : : "a"(val),  "Nd"((uint16_t)0xCFC));
}

/* --- MMIO & Microsecond/Millisecond Delay Helpers --- */
static inline uint32_t mmio_r32(volatile uint8_t *base, uint32_t off) {
    return *(volatile uint32_t *)(base + off);
}

static inline void mmio_w32(volatile uint8_t *base, uint32_t off, uint32_t v) {
    *(volatile uint32_t *)(base + off) = v;
}

static inline void mmio_w64(volatile uint8_t *base, uint32_t off, uint64_t v) {
    *(volatile uint32_t *)(base + off)     = (uint32_t)(v & 0xFFFFFFFFULL);
    *(volatile uint32_t *)(base + off + 4) = (uint32_t)(v >> 32);
}

static void spin_delay_us(uint64_t us) {
    uint64_t khz = cpu_get_features()->tsc_khz;
    if (khz == 0) khz = 2500000ULL;
    uint64_t cycles = (khz * us) / 1000ULL;
    uint64_t t0 = rdtsc_ordered();
    while ((rdtsc_ordered() - t0) < cycles) {
        __asm__ volatile("pause");
    }
}

static void spin_delay_ms(uint64_t ms) {
    for (uint64_t i = 0; i < ms; ++i) spin_delay_us(1000);
}

/* --- Ring Allocation & TRB Enqueue --- */
static bool init_trb_ring(xhci_ring_t *r) {
    r->trbs = (xhci_trb_t *)kmalloc_aligned(RING_TRBS * sizeof(xhci_trb_t), 1024);
    if (!r->trbs) return false;
    kmemset(r->trbs, 0, RING_TRBS * sizeof(xhci_trb_t));
    r->phys  = (uint64_t)(uintptr_t)r->trbs;
    r->enq   = 0;
    r->cycle = 1;
    /* Pre-configure final slot as Link TRB pointing back to base with Toggle Cycle */
    r->trbs[RING_TRBS - 1].param   = r->phys;
    r->trbs[RING_TRBS - 1].status  = 0;
    r->trbs[RING_TRBS - 1].control = (TRB_LINK << 10) | (1U << 1);
    return true;
}

static uint64_t ring_enqueue(xhci_ring_t *r, uint64_t param, uint32_t status, uint32_t ctrl_no_cycle) {
    if (r->enq >= RING_TRBS - 1) {
        xhci_trb_t *lnk = &r->trbs[RING_TRBS - 1];
        lnk->param   = r->phys;
        lnk->status  = 0;
        __asm__ volatile("" : : : "memory");
        lnk->control = (TRB_LINK << 10) | (1U << 1) | r->cycle;
        r->enq    = 0;
        r->cycle ^= 1U;
    }
    uint64_t trb_phys = r->phys + (uint64_t)r->enq * sizeof(xhci_trb_t);
    xhci_trb_t *t = &r->trbs[r->enq++];
    t->param  = param;
    t->status = status;
    __asm__ volatile("mfence" : : : "memory");
    t->control = (ctrl_no_cycle & ~1U) | r->cycle;
    __asm__ volatile("mfence" : : : "memory");
    return trb_phys;
}

static inline void ring_doorbell(uint8_t slot_id, uint32_t target) {
    __asm__ volatile("mfence" : : : "memory");
    g_db_base[slot_id] = target;
    (void)mmio_r32(g_op_base, 0x04); /* Flush posted PCIe MMIO write */
}

/* --- Poll One Event from Interrupter 0 Event Ring --- */
static bool pop_raw_event(xhci_trb_t *out_ev) {
    xhci_trb_t *ev = &g_evt_trbs[g_evt_deq];
    uint32_t ctrl = ev->control;
    if ((ctrl & 1U) != g_evt_ccs) return false;

    *out_ev = *ev;
    g_evt_deq++;
    if (g_evt_deq >= EVT_RING_TRBS) {
        g_evt_deq = 0;
        g_evt_ccs ^= 1U;
    }
    uint64_t erdp = (uint64_t)(uintptr_t)&g_evt_trbs[g_evt_deq];
    mmio_w64(g_rt_base, 0x20 + 0x18, erdp | (1ULL << 3)); /* EHB = bit 3 */
    g_info.irq_events++;
    return true;
}

static void dispatch_transfer_event(const xhci_trb_t *ev);

static bool wait_for_event(uint32_t want_type, uint64_t match_trb_phys,
                           uint32_t timeout_ms, xhci_trb_t *out_ev) {
    uint32_t loops = timeout_ms * 20U;
    while (loops--) {
        xhci_trb_t ev;
        while (pop_raw_event(&ev)) {
            uint32_t etype = (ev.control >> 10) & 0x3FU;
            if (etype == want_type) {
                if (match_trb_phys == 0 || ev.param == match_trb_phys) {
                    uint32_t cc = (ev.status >> 24) & 0xFFU;
                    if (out_ev) *out_ev = ev;
                    /* CC 1 = Success, CC 13 = Short Packet */
                    return (cc == 1U || cc == 13U);
                }
            }
            /* Never drop unrelated transfer events (HID mouse/keyboard, USB net RX):
             * they must be handled so their rings are re-armed. */
            if (etype == TRB_TRANSFER_EVENT) dispatch_transfer_event(&ev);
        }
        spin_delay_us(50);
    }
    return false;
}

static bool submit_cmd_sync(uint64_t param, uint32_t ctrl_no_cycle, xhci_trb_t *out_ev) {
    uint64_t tphys = ring_enqueue(&g_cmd_ring, param, 0, ctrl_no_cycle);
    ring_doorbell(0, 0);
    return wait_for_event(TRB_CMD_COMPLETION, tphys, 120, out_ev);
}

/* --- Control Pipe EP0 Setup/Data/Status Transfer --- */
static bool ep0_control_transfer(uint8_t slot_id, uint8_t bmReq, uint8_t bReq,
                                 uint16_t wVal, uint16_t wIdx,
                                 void *data_buf, uint16_t wLen) {
    xhci_ring_t *r = &g_slot_ep0_ring[slot_id];
    if (!r->trbs) return false;

    uint64_t setup_pkt = (uint64_t)bmReq
                       | ((uint64_t)bReq << 8)
                       | ((uint64_t)wVal << 16)
                       | ((uint64_t)wIdx << 32)
                       | ((uint64_t)wLen << 48);

    bool dir_in = (bmReq & 0x80U) != 0;
    uint32_t trt = (wLen == 0) ? 0U : (dir_in ? 3U : 2U);

    /* 1. Setup Stage TRB (IDT = bit 6, TRB Length = 8) */
    ring_enqueue(r, setup_pkt, 8U, (TRB_SETUP_STAGE << 10) | (1U << 6) | (trt << 16));

    /* 2. Optional Data Stage TRB */
    if (wLen > 0 && data_buf) {
        uint32_t dctrl = (TRB_DATA_STAGE << 10) | (dir_in ? (1U << 16) : 0U);
        ring_enqueue(r, (uint64_t)(uintptr_t)data_buf, (uint32_t)wLen, dctrl);
    }

    /* 3. Status Stage TRB (IOC = bit 5; DIR = 1 if no data or OUT data, else 0) */
    bool stat_in = (wLen == 0 || !dir_in);
    uint64_t st_phys = ring_enqueue(r, 0, 0,
                                    (TRB_STATUS_STAGE << 10) | (1U << 5) | (stat_in ? (1U << 16) : 0U));
    ring_doorbell(slot_id, 1U);

    xhci_trb_t ev;
    return wait_for_event(TRB_TRANSFER_EVENT, st_phys, 150, &ev);
}

static inline uint32_t *ctx_ptr(uint8_t *base, uint32_t index) {
    return (uint32_t *)(base + index * g_info.ctx_size);
}

static uint32_t initial_ep0_mps_for_speed(uint32_t speed) {
    if (speed == 2U) return 8U;    /* Low-Speed 1.5 Mbps */
    if (speed == 1U) return 8U;    /* Full-Speed 12 Mbps (updated after 8-byte DevDesc) */
    if (speed == 3U) return 64U;   /* High-Speed 480 Mbps */
    return 512U;                   /* SuperSpeed 5/10 Gbps */
}

static uint32_t compute_xhci_interval(uint32_t speed, uint8_t bInterval) {
    if (speed <= 2U) {
        /* Low/Full-speed bInterval is in 1ms frames -> convert to 125us microframes (2^interval) */
        uint32_t uframes = (uint32_t)(bInterval ? bInterval : 10U) * 8U;
        uint32_t exp = 3U;
        while (exp < 10U && (1U << (exp + 1U)) <= uframes) exp++;
        return exp;
    }
    if (bInterval < 1U) return 3U;
    if (bInterval > 16U) return 15U;
    return (uint32_t)(bInterval - 1U);
}

/* Forward declaration for 1-level USB Hub child enumeration */
static void enumerate_usb_device(uint8_t root_port_1based, uint32_t route_str,
                                 uint32_t speed, uint8_t parent_hub_slot, uint8_t parent_hub_port);

static void enumerate_hub_children(uint8_t hub_slot, uint8_t root_port_1based,
                                   uint32_t hub_route, uint32_t hub_speed) {
    if (hub_route != 0) return; /* 1-level Hub depth guard keeps boot fast & bounded */

    uint8_t *hub_desc = (uint8_t *)kmalloc_aligned(64, 64);
    uint8_t *pstat    = (uint8_t *)kmalloc_aligned(16, 64);
    uint8_t *in_ctx   = (uint8_t *)kmalloc_aligned(33U * g_info.ctx_size, 64);
    if (!hub_desc || !pstat || !in_ctx) return;

    uint16_t desc_type = (hub_speed >= 4U) ? 0x2A00U : 0x2900U;
    if (!ep0_control_transfer(hub_slot, 0xA0U, 0x06U, desc_type, 0, hub_desc, 8)) return;
    uint8_t n_ports = hub_desc[2];
    if (n_ports == 0 || n_ports > 12) return;

    /* Update Hub's Slot Context (Hub bit 26 + Number of Ports in dw1[31:24]) */
    kmemset(in_ctx, 0, 33U * g_info.ctx_size);
    uint32_t *icc  = ctx_ptr(in_ctx, 0);
    uint32_t *sctx = ctx_ptr(in_ctx, 1);
    const uint32_t *cur_sctx = ctx_ptr(g_slot_dev_ctx[hub_slot], 0);
    icc[1]  = 0x01U; /* A0 = Slot Context */
    sctx[0] = cur_sctx[0] | (1U << 26); /* Hub = 1 */
    sctx[1] = (cur_sctx[1] & 0x00FFFFFFU) | ((uint32_t)n_ports << 24);
    sctx[2] = cur_sctx[2];
    if (hub_speed == 3U) sctx[2] |= (2U << 16); /* TT Think Time */
    xhci_trb_t cev;
    (void)submit_cmd_sync((uint64_t)(uintptr_t)in_ctx,
                          (TRB_CONFIG_ENDPOINT << 10) | ((uint32_t)hub_slot << 24), &cev);
    g_info.hubs_found++;

    /* Power on all downstream Hub ports */
    for (uint8_t hp = 1; hp <= n_ports; ++hp) {
        (void)ep0_control_transfer(hub_slot, 0x23U, 0x03U, 8U /* PORT_POWER */, hp, NULL, 0);
    }
    spin_delay_ms(35);

    for (uint8_t hp = 1; hp <= n_ports; ++hp) {
        kmemset(pstat, 0, 4);
        if (!ep0_control_transfer(hub_slot, 0xA3U, 0x00U, 0, hp, pstat, 4)) continue;
        uint16_t st = (uint16_t)pstat[0] | ((uint16_t)pstat[1] << 8);
        if ((st & 0x0001U) == 0) continue; /* Not connected */

        /* Reset downstream port */
        (void)ep0_control_transfer(hub_slot, 0x23U, 0x03U, 4U /* PORT_RESET */, hp, NULL, 0);
        spin_delay_ms(30);
        kmemset(pstat, 0, 4);
        if (!ep0_control_transfer(hub_slot, 0xA3U, 0x00U, 0, hp, pstat, 4)) continue;
        st = (uint16_t)pstat[0] | ((uint16_t)pstat[1] << 8);
        if ((st & 0x0003U) != 0x0003U) continue; /* Must be connected & enabled */

        uint32_t cspeed = (hub_speed >= 4U) ? 4U
                        : (st & (1U << 9))  ? 2U  /* Low-speed */
                        : (st & (1U << 10)) ? 3U  /* High-speed */
                        : 1U;                     /* Full-speed */
        enumerate_usb_device(root_port_1based, (uint32_t)(hp & 0xFU), cspeed, hub_slot, hp);
    }
}

static void register_hid_interrupt_ep(uint8_t slot_id, uint32_t speed,
                                      uint8_t ep_addr, uint16_t mps, uint8_t bInterval,
                                      bool is_kbd, bool is_abs_tablet) {
    if (g_num_hid_eps >= MAX_HID_ENDPOINTS) return;
    uint8_t ep_num = ep_addr & 0x0FU;
    if (ep_num == 0 || (ep_addr & 0x80U) == 0) return; /* Must be Interrupt IN */
    uint8_t dci = (uint8_t)(ep_num * 2U + 1U);
    if (mps == 0) mps = 8;
    if (mps > 64) mps = 64;

    hid_ep_t *hep = &g_hid_eps[g_num_hid_eps];
    kmemset(hep, 0, sizeof(*hep));
    if (!init_trb_ring(&hep->ring)) return;
    hep->bufs = (uint8_t *)kmalloc_aligned(INTR_BUFS_PER_EP * 64U, 64);
    uint8_t *in_ctx = (uint8_t *)kmalloc_aligned(33U * g_info.ctx_size, 64);
    if (!hep->bufs || !in_ctx) return;
    kmemset(hep->bufs, 0, INTR_BUFS_PER_EP * 64U);
    kmemset(in_ctx, 0, 33U * g_info.ctx_size);

    const uint32_t *cur_slot = ctx_ptr(g_slot_dev_ctx[slot_id], 0);
    uint32_t cur_entries = (cur_slot[0] >> 27) & 0x1FU;
    uint32_t new_entries = (dci > cur_entries) ? dci : cur_entries;

    uint32_t *icc  = ctx_ptr(in_ctx, 0);
    uint32_t *sctx = ctx_ptr(in_ctx, 1);
    uint32_t *ectx = ctx_ptr(in_ctx, 1U + dci);

    icc[1]  = (1U << 0) | (1U << dci); /* Add Slot + Endpoint DCI */
    sctx[0] = (cur_slot[0] & ~(0x1FU << 27)) | (new_entries << 27);
    sctx[1] = cur_slot[1];
    sctx[2] = cur_slot[2];

    uint32_t interval = compute_xhci_interval(speed, bInterval);
    ectx[0] = (interval << 16);
    ectx[1] = (3U << 1) /* CErr=3 */ | (7U << 3) /* Interrupt IN */ | ((uint32_t)mps << 16);
    ectx[2] = (uint32_t)((hep->ring.phys | 1ULL) & 0xFFFFFFFFULL);
    ectx[3] = (uint32_t)((hep->ring.phys | 1ULL) >> 32);
    ectx[4] = ((uint32_t)mps << 16) | (uint32_t)mps;

    xhci_trb_t cev;
    if (!submit_cmd_sync((uint64_t)(uintptr_t)in_ctx,
                         (TRB_CONFIG_ENDPOINT << 10) | ((uint32_t)slot_id << 24), &cev)) {
        return;
    }

    hep->active        = true;
    hep->is_keyboard   = is_kbd;
    hep->is_abs_tablet = is_abs_tablet;
    hep->slot_id       = slot_id;
    hep->dci           = dci;
    hep->mps           = mps;
    hep->next_buf      = 0;
    g_num_hid_eps++;

    if (is_kbd) g_info.keyboards_found++;
    else        g_info.mice_found++;

    /* Pre-queue 16 Interrupt IN Normal TRBs and ring endpoint doorbell! */
    for (uint32_t i = 0; i < INTR_BUFS_PER_EP; ++i) {
        uint64_t bphys = (uint64_t)(uintptr_t)(hep->bufs + i * 64U);
        ring_enqueue(&hep->ring, bphys, mps, (TRB_NORMAL << 10) | (1U << 5) /* IOC */);
    }
    ring_doorbell(slot_id, dci);
}

/* Configure a Bulk IN + Bulk OUT endpoint pair on an addressed device slot (Configure Endpoint cmd) */
static bool configure_bulk_pair(uint8_t slot_id, uint8_t in_ep, uint16_t in_mps,
                                uint8_t out_ep, uint16_t out_mps,
                                xhci_ring_t *in_ring, xhci_ring_t *out_ring,
                                uint8_t *out_in_dci, uint8_t *out_out_dci) {
    uint8_t in_num  = in_ep & 0x0FU;
    uint8_t out_num = out_ep & 0x0FU;
    if (in_num == 0 || out_num == 0) return false;
    uint8_t in_dci  = (uint8_t)(in_num * 2U + 1U);
    uint8_t out_dci = (uint8_t)(out_num * 2U);
    uint8_t max_dci = (in_dci > out_dci) ? in_dci : out_dci;

    if (!init_trb_ring(in_ring) || !init_trb_ring(out_ring)) return false;
    uint8_t *ctx = (uint8_t *)kmalloc_aligned(33U * g_info.ctx_size, 64);
    if (!ctx) return false;
    kmemset(ctx, 0, 33U * g_info.ctx_size);

    const uint32_t *cur_s = ctx_ptr(g_slot_dev_ctx[slot_id], 0);
    uint32_t entries = (cur_s[0] >> 27) & 0x1FU;
    if (max_dci > entries) entries = max_dci;

    uint32_t *icc   = ctx_ptr(ctx, 0);
    uint32_t *sctx  = ctx_ptr(ctx, 1);
    uint32_t *e_in  = ctx_ptr(ctx, 1U + in_dci);
    uint32_t *e_out = ctx_ptr(ctx, 1U + out_dci);
    icc[1]  = (1U << 0) | (1U << in_dci) | (1U << out_dci);
    sctx[0] = (cur_s[0] & ~(0x1FU << 27)) | (entries << 27);
    sctx[1] = cur_s[1];
    sctx[2] = cur_s[2];

    e_in[1]  = (3U << 1) | (6U << 3) /* Bulk IN */  | ((uint32_t)in_mps << 16);
    e_in[2]  = (uint32_t)((in_ring->phys | 1ULL) & 0xFFFFFFFFULL);
    e_in[3]  = (uint32_t)((in_ring->phys | 1ULL) >> 32);
    e_in[4]  = 3072U; /* Average TRB length (bulk) */
    e_out[1] = (3U << 1) | (2U << 3) /* Bulk OUT */ | ((uint32_t)out_mps << 16);
    e_out[2] = (uint32_t)((out_ring->phys | 1ULL) & 0xFFFFFFFFULL);
    e_out[3] = (uint32_t)((out_ring->phys | 1ULL) >> 32);
    e_out[4] = 3072U;

    xhci_trb_t cev;
    if (!submit_cmd_sync((uint64_t)(uintptr_t)ctx,
                         (TRB_CONFIG_ENDPOINT << 10) | ((uint32_t)slot_id << 24), &cev)) {
        return false;
    }
    *out_in_dci  = in_dci;
    *out_out_dci = out_dci;
    return true;
}

static void enumerate_usb_device(uint8_t root_port_1based, uint32_t route_str,
                                 uint32_t speed, uint8_t parent_hub_slot, uint8_t parent_hub_port) {
    xhci_trb_t ev;
    if (!submit_cmd_sync(0, (TRB_ENABLE_SLOT << 10), &ev)) return;
    uint8_t slot_id = (uint8_t)((ev.control >> 24) & 0xFFU);
    if (slot_id == 0 || slot_id > 32) return;

    uint8_t *dev_ctx = (uint8_t *)kmalloc_aligned(32U * g_info.ctx_size, 64);
    uint8_t *in_ctx  = (uint8_t *)kmalloc_aligned(33U * g_info.ctx_size, 64);
    uint8_t *dbuf    = (uint8_t *)kmalloc_aligned(256, 64);
    if (!dev_ctx || !in_ctx || !dbuf || !init_trb_ring(&g_slot_ep0_ring[slot_id])) return;

    kmemset(dev_ctx, 0, 32U * g_info.ctx_size);
    kmemset(in_ctx,  0, 33U * g_info.ctx_size);
    g_slot_dev_ctx[slot_id] = dev_ctx;
    g_dcbaa[slot_id]        = (uint64_t)(uintptr_t)dev_ctx;

    uint32_t ep0_mps = initial_ep0_mps_for_speed(speed);
    uint32_t *icc    = ctx_ptr(in_ctx, 0);
    uint32_t *sctx   = ctx_ptr(in_ctx, 1);
    uint32_t *ep0    = ctx_ptr(in_ctx, 2);

    icc[1]  = 0x03U; /* A0 (Slot) + A1 (EP0) */
    sctx[0] = (1U << 27) | (speed << 20) | (route_str & 0xFFFFFU);
    sctx[1] = ((uint32_t)root_port_1based << 16);
    if (parent_hub_slot != 0 && speed <= 2U) {
        /* Split-Transaction TT fields when Low/Full-Speed HID sits behind a High-Speed USB 2.0 Hub! */
        const uint32_t *hs = ctx_ptr(g_slot_dev_ctx[parent_hub_slot], 0);
        uint32_t hspeed = (hs[0] >> 20) & 0xFU;
        if (hspeed == 3U) {
            sctx[2] = (uint32_t)parent_hub_slot | ((uint32_t)parent_hub_port << 8);
        }
    }

    uint64_t ep0_deq = g_slot_ep0_ring[slot_id].phys | 1ULL;
    ep0[1] = (3U << 1) | (4U << 3) /* Control BiDir */ | (ep0_mps << 16);
    ep0[2] = (uint32_t)(ep0_deq & 0xFFFFFFFFULL);
    ep0[3] = (uint32_t)(ep0_deq >> 32);
    ep0[4] = 8U;

    if (!submit_cmd_sync((uint64_t)(uintptr_t)in_ctx,
                         (TRB_ADDRESS_DEVICE << 10) | ((uint32_t)slot_id << 24), &ev)) {
        return;
    }
    spin_delay_ms(5);

    /* Read first 8 bytes of Device Descriptor to check real bMaxPacketSize0 */
    kmemset(dbuf, 0, 64);
    if (!ep0_control_transfer(slot_id, 0x80U, 0x06U, 0x0100U, 0, dbuf, 8)) return;
    uint32_t real_mps = dbuf[7];
    if (speed >= 4U) real_mps = 512U;
    else if (real_mps != 8U && real_mps != 16U && real_mps != 32U && real_mps != 64U) real_mps = ep0_mps;

    if (real_mps != ep0_mps) {
        const uint32_t *cur_ep0 = ctx_ptr(g_slot_dev_ctx[slot_id], 1);
        kmemset(in_ctx, 0, 33U * g_info.ctx_size);
        icc[1] = 0x02U; /* Evaluate EP0 only */
        ep0[0] = cur_ep0[0];
        ep0[1] = (cur_ep0[1] & 0x0000FFFFU) | (real_mps << 16);
        ep0[2] = cur_ep0[2];
        ep0[3] = cur_ep0[3];
        ep0[4] = cur_ep0[4];
        (void)submit_cmd_sync((uint64_t)(uintptr_t)in_ctx,
                              (TRB_EVALUATE_CONTEXT << 10) | ((uint32_t)slot_id << 24), &ev);
    }

    /* Read full 18-byte Device Descriptor */
    kmemset(dbuf, 0, 32);
    if (!ep0_control_transfer(slot_id, 0x80U, 0x06U, 0x0100U, 0, dbuf, 18)) return;
    uint8_t  dev_class = dbuf[4];
    uint8_t  dev_sub   = dbuf[5];
    uint8_t  dev_proto = dbuf[6];
    uint16_t dev_vid   = (uint16_t)dbuf[8]  | ((uint16_t)dbuf[9]  << 8);
    uint16_t dev_pid   = (uint16_t)dbuf[10] | ((uint16_t)dbuf[11] << 8);
    uint8_t  idx_mfg   = dbuf[14];
    uint8_t  idx_prod  = dbuf[15];

    /* Read optional USB Product/Manufacturer String Descriptors (UTF-16LE -> ASCII) */
    char mfg_str[28];
    char prod_str[40];
    mfg_str[0]  = '\0';
    prod_str[0] = '\0';
    uint8_t *sbuf = (uint8_t *)kmalloc_aligned(64, 64);
    if (sbuf) {
        if (idx_mfg != 0) {
            kmemset(sbuf, 0, 64);
            if (ep0_control_transfer(slot_id, 0x80U, 0x06U, (uint16_t)(0x0300U | idx_mfg), 0x0409U, sbuf, 64) &&
                sbuf[1] == 3U && sbuf[0] >= 4U) {
                uint8_t slen = sbuf[0];
                if (slen > 64U) slen = 64U;
                size_t sp = 0;
                for (uint8_t b = 2; b + 1 < slen && sp + 1 < sizeof(mfg_str); b += 2) {
                    if (sbuf[b + 1] == 0 && sbuf[b] >= 32U && sbuf[b] < 127U) {
                        mfg_str[sp++] = (char)sbuf[b];
                    }
                }
                mfg_str[sp] = '\0';
            }
        }
        if (idx_prod != 0) {
            kmemset(sbuf, 0, 64);
            if (ep0_control_transfer(slot_id, 0x80U, 0x06U, (uint16_t)(0x0300U | idx_prod), 0x0409U, sbuf, 64) &&
                sbuf[1] == 3U && sbuf[0] >= 4U) {
                uint8_t slen = sbuf[0];
                if (slen > 64U) slen = 64U;
                size_t sp = 0;
                for (uint8_t b = 2; b + 1 < slen && sp + 1 < sizeof(prod_str); b += 2) {
                    if (sbuf[b + 1] == 0 && sbuf[b] >= 32U && sbuf[b] < 127U) {
                        prod_str[sp++] = (char)sbuf[b];
                    }
                }
                prod_str[sp] = '\0';
            }
        }
    }

    /* Read Configuration Descriptor header (9 bytes), then full descriptor */
    kmemset(dbuf, 0, 256);
    if (!ep0_control_transfer(slot_id, 0x80U, 0x06U, 0x0200U, 0, dbuf, 9)) return;
    uint16_t total_len = (uint16_t)dbuf[2] | ((uint16_t)dbuf[3] << 8);
    uint8_t  cfg_val   = dbuf[5];
    if (total_len > 256) total_len = 256;
    if (total_len < 9) return;
    if (!ep0_control_transfer(slot_id, 0x80U, 0x06U, 0x0200U, 0, dbuf, total_len)) return;

    /* Activate device configuration (`SET_CONFIGURATION`) */
    if (!ep0_control_transfer(slot_id, 0x00U, 0x09U, cfg_val, 0, NULL, 0)) return;
    spin_delay_ms(3);

    /* Record device in live xHCI USB inventory */
    xhci_usb_dev_t *udev = NULL;
    if (g_info.usb_dev_count < XHCI_MAX_USB_DEVS) {
        udev = &g_info.usb_devs[g_info.usb_dev_count++];
        kmemset(udev, 0, sizeof(*udev));
        udev->slot_id    = slot_id;
        udev->root_port  = root_port_1based;
        udev->speed      = (uint8_t)speed;
        udev->dev_class  = dev_class;
        udev->vendor_id  = dev_vid;
        udev->product_id = dev_pid;
    }

    if (dev_class == 9U) {
        if (udev) {
            kstrcpy(udev->name, prod_str[0] ? prod_str : "USB High/SuperSpeed Hub");
            kstrcpy(udev->driver_tag, "BOUND: xhci_hub");
        }
        enumerate_hub_children(slot_id, root_port_1based, route_str, speed);
        return;
    }

    /* Walk Interface & Endpoint Descriptors to attach HID Keyboards/Mice AND USB RNDIS/CDC-ECM Network! */
    uint8_t cur_if_num     = 0;
    uint8_t cur_if_alt     = 0;
    uint8_t cur_if_class   = 0;
    uint8_t cur_if_sub     = 0;
    uint8_t cur_if_proto   = 0;
    uint8_t first_if_class = dev_class;
    bool    cur_if_claimed = false;
    bool    claimed_hid    = false;

    bool     cur_is_msc    = false;
    bool     cand_msc      = false;
    uint8_t  msc_if        = 0;
    uint8_t  msc_in_ep     = 0;
    uint16_t msc_in_mps    = 0;
    uint8_t  msc_out_ep    = 0;
    uint16_t msc_out_mps   = 0;

    bool     cand_net      = false;
    bool     cand_rndis    = false;
    uint8_t  net_ctrl_if   = 0;
    uint8_t  net_data_if   = 0;
    uint8_t  net_data_alt  = 0;
    uint8_t  net_in_ep     = 0;
    uint16_t net_in_mps    = 0;
    uint8_t  net_out_ep    = 0;
    uint16_t net_out_mps   = 0;

    if ((dev_class == 0xE0U && dev_sub == 0x01U && dev_proto == 0x03U) ||
        (dev_class == 0xEFU && dev_sub == 0x04U && dev_proto == 0x01U) ||
        (dev_class == 0x02U)) {
        cand_net   = true;
        cand_rndis = (dev_class != 0x02U);
    }

    size_t off = 0;
    while (off + 2 <= total_len) {
        uint8_t dlen  = dbuf[off];
        uint8_t dtype = dbuf[off + 1];
        if (dlen < 2 || off + dlen > total_len) break;

        if (dtype == 4U && dlen >= 9U) { /* Interface Descriptor */
            cur_if_num     = dbuf[off + 2];
            cur_if_alt     = dbuf[off + 3];
            cur_if_class   = dbuf[off + 5];
            cur_if_sub     = dbuf[off + 6];
            cur_if_proto   = dbuf[off + 7];
            cur_if_claimed = false;
            if (first_if_class == 0U) first_if_class = cur_if_class;
            /* USB Mass Storage, SCSI transparent, Bulk-Only Transport (alt 0 only; skip UAS alts) */
            cur_is_msc = (cur_if_class == 0x08U && cur_if_sub == 0x06U && cur_if_proto == 0x50U && cur_if_alt == 0U);
            if (cur_is_msc && !cand_msc) {
                cand_msc = true;
                msc_if   = cur_if_num;
            }

            if (cur_if_class == 9U && route_str == 0) {
                if (udev) {
                    kstrcpy(udev->name, prod_str[0] ? prod_str : "USB Root/Downstream Hub");
                    kstrcpy(udev->driver_tag, "BOUND: xhci_hub");
                }
                enumerate_hub_children(slot_id, root_port_1based, route_str, speed);
                return;
            }
            /* Detect USB RNDIS (Android Wi-Fi USB-Tethering) & USB CDC-ECM (USB-Ethernet / iOS) */
            if ((cur_if_class == 0xE0U && cur_if_sub == 0x01U && cur_if_proto == 0x03U) ||
                (cur_if_class == 0x02U && cur_if_sub == 0x02U && cur_if_proto == 0xFFU) ||
                (cur_if_class == 0xEFU && cur_if_sub == 0x04U && cur_if_proto == 0x01U)) {
                cand_net    = true;
                cand_rndis  = true;
                net_ctrl_if = cur_if_num;
            } else if (cur_if_class == 0x02U && (cur_if_sub == 0x06U || cur_if_sub == 0x0DU)) {
                cand_net    = true;
                cand_rndis  = false;
                net_ctrl_if = cur_if_num;
            }
        } else if (dtype == 5U && dlen >= 7U) {
            uint8_t  ep_addr    = dbuf[off + 2];
            uint8_t  ep_attr    = dbuf[off + 3];
            uint16_t ep_mps     = (uint16_t)(dbuf[off + 4] | ((uint16_t)dbuf[off + 5] << 8)) & 0x07FFU;
            uint8_t  ep_intv    = dbuf[off + 6];
            bool     is_intr_in = ((ep_addr & 0x80U) != 0) && ((ep_attr & 0x03U) == 0x03U);
            bool     is_bulk    = ((ep_attr & 0x03U) == 0x02U);

            if (cur_if_class == 3U && !cur_if_claimed && is_intr_in) {
                bool is_kbd   = (cur_if_proto == 1U);
                bool is_mouse = (cur_if_proto == 2U);
                bool is_abs   = (!is_kbd && !is_mouse && dev_vid == 0x0627U); /* QEMU usb-tablet */
                if (!is_kbd && !is_mouse && !is_abs && cur_if_sub == 0U && ep_mps >= 3U && ep_mps <= 8U) {
                    is_mouse = true;
                }

                if (is_kbd || is_mouse || is_abs) {
                    if (cur_if_sub == 1U) {
                        (void)ep0_control_transfer(slot_id, 0x21U, 0x0BU, 0U, cur_if_num, NULL, 0);
                    }
                    (void)ep0_control_transfer(slot_id, 0x21U, 0x0AU, 0U, cur_if_num, NULL, 0);
                    register_hid_interrupt_ep(slot_id, speed, ep_addr, ep_mps, ep_intv, is_kbd, is_abs);
                    cur_if_claimed = true;
                    claimed_hid    = true;
                }
            } else if (cur_is_msc && is_bulk && cur_if_num == msc_if) {
                if (ep_addr & 0x80U) {
                    if (msc_in_ep == 0) { msc_in_ep = ep_addr; msc_in_mps = ep_mps; }
                } else {
                    if (msc_out_ep == 0) { msc_out_ep = ep_addr; msc_out_mps = ep_mps; }
                }
            } else if (cand_net && is_bulk && (cur_if_class == 0x0AU || cur_if_class == 0xFFU || cur_if_class == 0x02U)) {
                if (ep_addr & 0x80U) {
                    net_in_ep    = ep_addr;
                    net_in_mps   = ep_mps ? ep_mps : ((speed >= 4U) ? 1024U : 512U);
                    net_data_if  = cur_if_num;
                    net_data_alt = cur_if_alt;
                } else {
                    net_out_ep   = ep_addr;
                    net_out_mps  = ep_mps ? ep_mps : ((speed >= 4U) ? 1024U : 512U);
                    net_data_if  = cur_if_num;
                    net_data_alt = cur_if_alt;
                }
            }
        }
        off += dlen;
    }

    /* Configure USB Mass Storage (Bulk-Only) endpoints if present */
    bool attached_msc = false;
    if (cand_msc && msc_in_ep != 0 && msc_out_ep != 0 && g_num_msc < USB_MSC_MAX) {
        usb_msc_dev_t *md = &g_msc[g_num_msc];
        kmemset(md, 0, sizeof(*md));
        uint16_t def_mps = (speed >= 4U) ? 1024U : ((speed == 3U) ? 512U : 64U);
        if (msc_in_mps == 0)  msc_in_mps  = def_mps;
        if (msc_out_mps == 0) msc_out_mps = def_mps;
        md->cbw    = (uint8_t *)kmalloc_aligned(64, 64);
        md->csw    = (uint8_t *)kmalloc_aligned(64, 64);
        md->bounce = (uint8_t *)kmalloc_aligned(USB_MSC_BOUNCE, USB_MSC_BOUNCE);
        if (md->cbw && md->csw && md->bounce &&
            configure_bulk_pair(slot_id, msc_in_ep, msc_in_mps, msc_out_ep, msc_out_mps,
                                &md->in_ring, &md->out_ring, &md->in_dci, &md->out_dci)) {
            md->online  = true;
            md->slot_id = slot_id;
            md->iface   = msc_if;
            md->in_ep   = msc_in_ep;
            md->out_ep  = msc_out_ep;
            md->tag     = 0x4F530001U;
            md->vid     = dev_vid;
            md->pid     = dev_pid;
            kstrcpy(md->name, prod_str[0] ? prod_str : "USB Mass Storage");
            g_num_msc++;
            attached_msc = true;
        }
    }

    /* Configure Native Ring-0 USB RNDIS / CDC-ECM Ethernet Transport if present! */
    bool attached_usb_net = false;
    if (!g_usb_net.online && cand_net && net_in_ep != 0 && net_out_ep != 0) {
        uint8_t in_num  = net_in_ep & 0x0FU;
        uint8_t out_num = net_out_ep & 0x0FU;
        if (in_num > 0 && out_num > 0) {
            if (net_data_alt > 0) {
                (void)ep0_control_transfer(slot_id, 0x01U, 0x0BU, net_data_alt, net_data_if, NULL, 0);
            }
            uint8_t in_dci  = (uint8_t)(in_num * 2U + 1U);
            uint8_t out_dci = (uint8_t)(out_num * 2U);
            uint8_t max_dci = (in_dci > out_dci) ? in_dci : out_dci;

            kmemset(&g_usb_net, 0, sizeof(g_usb_net));
            g_usb_net.rx_dma = (uint8_t *)kmalloc_aligned(USB_NET_RX_SLOTS * USB_NET_BUF_BYTES, 64);
            g_usb_net.tx_dma = (uint8_t *)kmalloc_aligned(2U * USB_NET_BUF_BYTES, 64);
            uint8_t *nc_ctx  = (uint8_t *)kmalloc_aligned(33U * g_info.ctx_size, 64);
            if (g_usb_net.rx_dma && g_usb_net.tx_dma && nc_ctx &&
                init_trb_ring(&g_usb_net.in_ring) && init_trb_ring(&g_usb_net.out_ring)) {
                kmemset(nc_ctx, 0, 33U * g_info.ctx_size);
                const uint32_t *cur_s = ctx_ptr(g_slot_dev_ctx[slot_id], 0);
                uint32_t cur_ent = (cur_s[0] >> 27) & 0x1FU;
                if (max_dci > cur_ent) cur_ent = max_dci;

                uint32_t *nicc = ctx_ptr(nc_ctx, 0);
                uint32_t *nslt = ctx_ptr(nc_ctx, 1);
                uint32_t *ne_in  = ctx_ptr(nc_ctx, 1U + in_dci);
                uint32_t *ne_out = ctx_ptr(nc_ctx, 1U + out_dci);

                nicc[1] = (1U << 0) | (1U << in_dci) | (1U << out_dci);
                nslt[0] = (cur_s[0] & ~(0x1FU << 27)) | (cur_ent << 27);
                nslt[1] = cur_s[1];
                nslt[2] = cur_s[2];

                ne_in[1]  = (3U << 1) | (6U << 3) /* Bulk IN */  | ((uint32_t)net_in_mps << 16);
                ne_in[2]  = (uint32_t)((g_usb_net.in_ring.phys | 1ULL) & 0xFFFFFFFFULL);
                ne_in[3]  = (uint32_t)((g_usb_net.in_ring.phys | 1ULL) >> 32);
                ne_in[4]  = 1024U;

                ne_out[1] = (3U << 1) | (2U << 3) /* Bulk OUT */ | ((uint32_t)net_out_mps << 16);
                ne_out[2] = (uint32_t)((g_usb_net.out_ring.phys | 1ULL) & 0xFFFFFFFFULL);
                ne_out[3] = (uint32_t)((g_usb_net.out_ring.phys | 1ULL) >> 32);
                ne_out[4] = 1024U;

                xhci_trb_t cev;
                if (submit_cmd_sync((uint64_t)(uintptr_t)nc_ctx,
                                    (TRB_CONFIG_ENDPOINT << 10) | ((uint32_t)slot_id << 24), &cev)) {
                    if (cand_rndis && sbuf) {
                        /* RNDIS_INITIALIZE_MSG (0x02) + RNDIS_SET_MSG(PACKET_FILTER=0x0B) */
                        uint32_t *rm = (uint32_t *)sbuf;
                        kmemset(sbuf, 0, 64);
                        rm[0] = 0x00000002U; rm[1] = 24U; rm[2] = 1U;
                        rm[3] = 1U; rm[4] = 0U; rm[5] = USB_NET_BUF_BYTES;
                        (void)ep0_control_transfer(slot_id, 0x21U, 0x00U, 0, net_ctrl_if, sbuf, 24);
                        spin_delay_ms(5);
                        (void)ep0_control_transfer(slot_id, 0xA1U, 0x01U, 0, net_ctrl_if, sbuf, 64);

                        kmemset(sbuf, 0, 64);
                        rm[0] = 0x00000005U; rm[1] = 32U; rm[2] = 2U;
                        rm[3] = 0x0001010EU; rm[4] = 4U; rm[5] = 20U; rm[6] = 0U; rm[7] = 0x0000000BU;
                        (void)ep0_control_transfer(slot_id, 0x21U, 0x00U, 0, net_ctrl_if, sbuf, 32);
                        spin_delay_ms(3);
                        (void)ep0_control_transfer(slot_id, 0xA1U, 0x01U, 0, net_ctrl_if, sbuf, 64);
                    }
                    g_usb_net.online   = true;
                    g_usb_net.is_rndis = cand_rndis;
                    g_usb_net.slot_id  = slot_id;
                    g_usb_net.ctrl_if  = net_ctrl_if;
                    g_usb_net.in_dci   = in_dci;
                    g_usb_net.out_dci  = out_dci;
                    g_usb_net.in_mps   = net_in_mps;
                    g_usb_net.out_mps  = net_out_mps;
                    g_usb_net.mac[0]   = 0x02U;
                    g_usb_net.mac[1]   = 0x4FU;
                    g_usb_net.mac[2]   = 0x53U;
                    g_usb_net.mac[3]   = (uint8_t)(slot_id & 0xFFU);
                    g_usb_net.mac[4]   = (uint8_t)(dev_vid & 0xFFU);
                    g_usb_net.mac[5]   = (uint8_t)(dev_pid & 0xFFU);
                    kstrcpy(g_usb_net.name, cand_rndis ? "USB RNDIS Wi-Fi Tethering NIC"
                                                       : "USB CDC-ECM Ethernet NIC");
                    for (uint32_t r = 0; r < USB_NET_RX_SLOTS; ++r) {
                        uint64_t rphys = (uint64_t)(uintptr_t)(g_usb_net.rx_dma + r * USB_NET_BUF_BYTES);
                        ring_enqueue(&g_usb_net.in_ring, rphys, USB_NET_BUF_BYTES,
                                     (TRB_NORMAL << 10) | (1U << 5));
                    }
                    ring_doorbell(slot_id, in_dci);
                    g_info.usb_net_found++;
                    attached_usb_net = true;
                }
            }
        }
    }

    /* Classify USB Device (specifically detecting Realtek RTL88x2BU 0bda:b812 & 802.11ac Wi-Fi sticks!) */
    if (udev) {
        udev->if_class   = first_if_class;
        udev->is_usb_net = attached_usb_net;

        bool is_wifi = false;
        if (dev_vid == 0x0BDAU &&
            (dev_pid == 0xB812U || dev_pid == 0xB82CU || dev_pid == 0xC811U || dev_pid == 0xC812U ||
             dev_pid == 0xC820U || dev_pid == 0x8812U || dev_pid == 0x881AU || dev_pid == 0x8179U ||
             dev_pid == 0x818BU || dev_pid == 0xB711U)) {
            is_wifi = true;
        } else if (dev_vid == 0x0E8DU || dev_vid == 0x148FU || dev_vid == 0x0CF3U || dev_vid == 0x2357U) {
            if (first_if_class == 0xFFU) is_wifi = true;
        }
        if (prod_str[0] && (kstrstr_ci(prod_str, "802.11") != NULL ||
                            kstrstr_ci(prod_str, "WLAN")   != NULL ||
                            kstrstr_ci(prod_str, "Wi-Fi")  != NULL ||
                            kstrstr_ci(prod_str, "Wireless") != NULL)) {
            is_wifi = true;
        }

        if (is_wifi) {
            udev->is_wifi = true;
            g_info.wifi_found++;
            if (dev_vid == 0x0BDAU && sbuf) {
                /* Read Realtek rtw88 Silicon REG_SYS_CFG1 (0x00F0) via USB Vendor Control 0xC0/0x05! */
                kmemset(sbuf, 0, 16);
                if (ep0_control_transfer(slot_id, 0xC0U, 0x05U, 0x00F0U, 0x0100U, sbuf, 4)) {
                    udev->chip_info = (uint32_t)sbuf[0] | ((uint32_t)sbuf[1] << 8)
                                    | ((uint32_t)sbuf[2] << 16) | ((uint32_t)sbuf[3] << 24);
                }
            }
            if (dev_vid == 0x0BDAU && dev_pid == 0xB812U) {
                kstrcpy(udev->name, "Realtek RTL88x2BU 802.11ac Wi-Fi NIC");
            } else if (prod_str[0]) {
                kstrcpy(udev->name, prod_str);
            } else {
                kstrcpy(udev->name, "USB 802.11ac Wireless Adapter");
            }
            kstrcpy(udev->driver_tag, "USB-WLAN (needs WPA2 FW)");
        } else if (attached_usb_net) {
            kstrcpy(udev->name, prod_str[0] ? prod_str : g_usb_net.name);
            kstrcpy(udev->driver_tag, cand_rndis ? "BOUND: usb_rndis_net" : "BOUND: usb_cdc_ecm");
        } else if (claimed_hid) {
            if (prod_str[0]) {
                kstrcpy(udev->name, prod_str);
            } else if (dev_vid == 0x093AU) {
                kstrcpy(udev->name, "PixArt USB Optical Mouse");
            } else {
                kstrcpy(udev->name, "USB HID Input Device");
            }
            kstrcpy(udev->driver_tag, "BOUND: xhci_hid_1khz");
        } else if (first_if_class == 0x08U) {
            kstrcpy(udev->name, prod_str[0] ? prod_str : "USB 3.x Mass Storage Drive");
            kstrcpy(udev->driver_tag, attached_msc ? "BOUND: usb_msc_bot" : "DETECTED: usb_storage");
        } else if (first_if_class == 0x0EU) {
            kstrcpy(udev->name, prod_str[0] ? prod_str : "USB UVC Video Camera");
            kstrcpy(udev->driver_tag, "DETECTED: usb_uvc_cam");
        } else {
            if (prod_str[0])      kstrcpy(udev->name, prod_str);
            else if (mfg_str[0])  kstrcpy(udev->name, mfg_str);
            else                  kstrcpy(udev->name, "USB Composite Peripheral");
            kstrcpy(udev->driver_tag, "ENUMERATED: xhci_ep0");
        }
    }
}

/* =========================================================================
 * USB HID Usage ID -> ASCII (German QWERTZ + US QWERTY + AltGr!)
 * ========================================================================= */
static char hid_usage_to_ascii(uint8_t u, uint8_t mods) {
    bool shift = (mods & 0x22U) != 0; /* Left or Right Shift */
    bool altgr = (mods & 0x40U) != 0; /* Right Alt (AltGr on German QWERTZ!) */
    bool de    = console_is_qwertz();

    if (u >= 0x04U && u <= 0x1DU) {
        char ch = (char)('a' + (u - 0x04U));
        if (de) {
            if (ch == 'y') ch = 'z';
            else if (ch == 'z') ch = 'y';
            if (altgr) {
                if (ch == 'q') return '@';
                if (ch == 'm') return 'u';
            }
        }
        if (shift) ch = (char)(ch - 32);
        return ch;
    }

    if (u >= 0x1EU && u <= 0x27U) { /* Top row 1..9, 0 */
        static const char kUsNum[10]  = {'1','2','3','4','5','6','7','8','9','0'};
        static const char kUsShf[10]  = {'!','@','#','$','%','^','&','*','(',')'};
        static const char kDeShf[10]  = {'!','"','#','$','%','&','/','(',')','='};
        uint8_t idx = (uint8_t)(u - 0x1EU);
        if (de && altgr) {
            if (idx == 6) return '{';
            if (idx == 7) return '[';
            if (idx == 8) return ']';
            if (idx == 9) return '}';
        }
        if (!shift) return kUsNum[idx];
        return de ? kDeShf[idx] : kUsShf[idx];
    }

    /* Keypad digits & operators */
    if (u == 0x54U) return '/';
    if (u == 0x55U) return '*';
    if (u == 0x56U) return '-';
    if (u == 0x57U) return '+';
    if (u == 0x58U) return '\n';
    if (u >= 0x59U && u <= 0x61U) return (char)('1' + (u - 0x59U));
    if (u == 0x62U) return '0';
    if (u == 0x63U) return '.';

    switch (u) {
        case 0x28U: return '\n'; /* Enter */
        case 0x29U: return 27;   /* ESC */
        case 0x2AU: return '\b'; /* Backspace */
        case 0x2BU: return '\t'; /* Tab */
        case 0x2CU: return ' ';  /* Space */
        case 0x2DU: return de ? (altgr ? '\\' : (shift ? '?' : 's')) : (shift ? '_' : '-');
        case 0x2EU: return de ? (shift ? '`' : '\'') : (shift ? '+' : '=');
        case 0x2FU: return de ? (shift ? 'U' : 'u')  : (shift ? '{' : '[');
        case 0x30U: return de ? (altgr ? '~' : (shift ? '*' : '+')) : (shift ? '}' : ']');
        case 0x31U:
        case 0x32U: return de ? (shift ? '\'' : '#') : (shift ? '|' : '\\');
        case 0x33U: return de ? (shift ? 'O' : 'o')  : (shift ? ':' : ';');
        case 0x34U: return de ? (shift ? 'A' : 'a')  : (shift ? '"' : '\'');
        case 0x35U: return de ? (shift ? '~' : '^')  : (shift ? '~' : '`');
        case 0x36U: return de ? (shift ? ';' : ',')  : (shift ? '<' : ',');
        case 0x37U: return de ? (shift ? ':' : '.')  : (shift ? '>' : '.');
        case 0x38U: return de ? (shift ? '_' : '-')  : (shift ? '?' : '/');
        case 0x64U: return altgr ? '|' : (shift ? '>' : '<'); /* ISO 102nd key `< > |` on German QWERTZ! */
        default:    return 0;
    }
}

static bool usage_in_list(uint8_t u, const uint8_t list[6]) {
    for (int i = 0; i < 6; ++i) {
        if (list[i] == u) return true;
    }
    return false;
}

static void handle_hid_report(hid_ep_t *hep, const uint8_t *rep, uint32_t actual_len) {
    if (actual_len == 0) return;

    if (hep->is_keyboard) {
        if (actual_len < 8) return;
        /* Ignore Phantom/Rollover error report (all 0x01) */
        if (rep[2] == 0x01U && rep[3] == 0x01U) return;

        uint8_t mods = rep[0];
        uint64_t now = timer_get_ticks_ms();
        bool held_still_down = false;

        for (int i = 0; i < 6; ++i) {
            uint8_t u = rep[2 + i];
            if (u < 4U) continue;
            if (u == hep->held_usage) held_still_down = true;
            if (!usage_in_list(u, hep->prev_keys)) {
                char c = hid_usage_to_ascii(u, mods);
                if (c != 0) {
                    console_inject_char(c);
                    hep->held_usage     = u;
                    hep->held_mods      = mods;
                    hep->repeat_next_ms = now + 420ULL;
                    held_still_down     = true;
                }
            }
        }
        if (!held_still_down) {
            hep->held_usage = 0;
        }
        for (int i = 0; i < 6; ++i) hep->prev_keys[i] = rep[2 + i];
        return;
    }

    if (hep->is_abs_tablet && actual_len >= 5) {
        uint8_t  btns = rep[0] & 0x07U;
        uint32_t ax   = (uint32_t)rep[1] | ((uint32_t)rep[2] << 8);
        uint32_t ay   = (uint32_t)rep[3] | ((uint32_t)rep[4] << 8);
        mouse_inject_usb_abs(ax, ay, btns);
        return;
    }

    if (actual_len >= 3) {
        uint8_t btns = rep[0] & 0x07U;
        int32_t dx   = (int8_t)rep[1];
        int32_t dy   = (int8_t)rep[2];
        /* Some 12-bit/16-bit non-boot composite mice put ReportID in rep[0] and 16-bit dx/dy in [2..5] */
        if (actual_len >= 6 && hep->mps > 4 && (rep[0] == 1U || rep[0] == 2U) && rep[2] == 0 && rep[4] == 0) {
            /* Standard small delta works identically */
        }
        mouse_inject_usb_rel(dx, dy, btns);
    }
}

static void dispatch_transfer_event(const xhci_trb_t *ev) {
    uint8_t  slot_id = (uint8_t)((ev->control >> 24) & 0xFFU);
    uint8_t  dci     = (uint8_t)((ev->control >> 16) & 0x1FU);
    uint32_t cc      = (ev->status >> 24) & 0xFFU;
    uint32_t rem     = ev->status & 0xFFFFFFU;

    if (g_usb_net.online && slot_id == g_usb_net.slot_id) {
        if (dci == g_usb_net.in_dci) {
            uint64_t trb_off = (ev->param - g_usb_net.in_ring.phys) / sizeof(xhci_trb_t);
            uint8_t *rp = (trb_off < RING_TRBS - 1)
                        ? (uint8_t *)(uintptr_t)g_usb_net.in_ring.trbs[trb_off].param
                        : NULL;
            if ((cc == 1U || cc == 13U) && rp != NULL && USB_NET_BUF_BYTES > rem) {
                uint32_t got = USB_NET_BUF_BYTES - rem;
                const uint8_t *eth_ptr = NULL;
                uint16_t       eth_len = 0;
                if (g_usb_net.is_rndis) {
                    if (got >= 58U && *(const uint32_t *)rp == 1U) {
                        uint32_t doff = 8U + *(const uint32_t *)(rp + 8);
                        uint32_t dlen = *(const uint32_t *)(rp + 12);
                        if (doff + dlen <= got && dlen >= 14U && dlen <= 1536U) {
                            eth_ptr = rp + doff;
                            eth_len = (uint16_t)dlen;
                        }
                    }
                } else if (got >= 14U && got <= 1536U) {
                    eth_ptr = rp;
                    eth_len = (uint16_t)got;
                }
                if (eth_ptr && ((g_usb_net.fifo_head - g_usb_net.fifo_tail) < USB_NET_FIFO_CAP)) {
                    uint32_t fslot = g_usb_net.fifo_head % USB_NET_FIFO_CAP;
                    kmemcpy(g_usb_net.fifo_pkt[fslot], eth_ptr, eth_len);
                    g_usb_net.fifo_len[fslot] = eth_len;
                    g_usb_net.fifo_head++;
                }
            }
            if (rp != NULL) {
                ring_enqueue(&g_usb_net.in_ring, (uint64_t)(uintptr_t)rp, USB_NET_BUF_BYTES,
                             (TRB_NORMAL << 10) | (1U << 5));
                ring_doorbell(g_usb_net.slot_id, g_usb_net.in_dci);
            }
            return;
        } else if (dci == g_usb_net.out_dci) {
            return;
        }
    }

    for (uint32_t i = 0; i < g_num_hid_eps; ++i) {
        hid_ep_t *hep = &g_hid_eps[i];
        if (!hep->active || hep->slot_id != slot_id || hep->dci != dci) continue;

        if ((cc == 1U || cc == 13U) && ev->param != 0) {
            /* Lookup buffer matching completed Normal TRB */
            uint64_t trb_off = (ev->param - hep->ring.phys) / sizeof(xhci_trb_t);
            if (trb_off < RING_TRBS - 1) {
                const uint8_t *rp = (const uint8_t *)(uintptr_t)hep->ring.trbs[trb_off].param;
                uint32_t got = (hep->mps > rem) ? (hep->mps - rem) : hep->mps;
                if (rp) handle_hid_report(hep, rp, got);
            }
        }

        /* Re-arm Interrupt IN ring with fresh buffer TRB */
        uint32_t bidx = hep->next_buf++ % INTR_BUFS_PER_EP;
        uint8_t *nbuf = hep->bufs + bidx * 64U;
        kmemset(nbuf, 0, 64);
        ring_enqueue(&hep->ring, (uint64_t)(uintptr_t)nbuf, hep->mps,
                     (TRB_NORMAL << 10) | (1U << 5));
        ring_doorbell(hep->slot_id, hep->dci);
        break;
    }
}

void xhci_hid_poll(void) {
    if (!g_info.online || g_in_poll) return;
    g_in_poll = true;

    xhci_trb_t ev;
    int budget = 32;
    while (budget-- > 0 && pop_raw_event(&ev)) {
        uint32_t etype = (ev.control >> 10) & 0x3FU;
        if (etype != TRB_TRANSFER_EVENT) continue;
        dispatch_transfer_event(&ev);
    }

    /* Key auto-repeat for held USB keyboard key */
    uint64_t now = timer_get_ticks_ms();
    for (uint32_t i = 0; i < g_num_hid_eps; ++i) {
        hid_ep_t *hep = &g_hid_eps[i];
        if (hep->active && hep->is_keyboard && hep->held_usage != 0 && now >= hep->repeat_next_ms) {
            char c = hid_usage_to_ascii(hep->held_usage, hep->held_mods);
            if (c != 0) console_inject_char(c);
            hep->repeat_next_ms = now + 55ULL;
        }
    }

    g_in_poll = false;
}

/* =========================================================================
 * PCIe xHCI Controller Discovery, BIOS->OS Handoff & Root Hub Bring-Up
 * ========================================================================= */
void xhci_hid_init(void) {
    kmemset(&g_info, 0, sizeof(g_info));
    kmemset(&g_usb_net, 0, sizeof(g_usb_net));
    kmemset(g_msc, 0, sizeof(g_msc));
    g_num_msc = 0;
    kmemset(g_slot_dev_ctx, 0, sizeof(g_slot_dev_ctx));
    kmemset(g_slot_ep0_ring, 0, sizeof(g_slot_ep0_ring));
    kmemset(g_hid_eps, 0, sizeof(g_hid_eps));
    g_num_hid_eps    = 0;
    g_port_enum_mask = 0;

    /* 1. Scan PCI Buses 0..7 for xHCI Controller (Class 0x0C, Sub 0x03, ProgIF 0x30)
     * Prefer Intel/AMD chipset xHCI on Bus 0 over GPU Type-C xHCI on Bus 1+! */
    bool found = false;
    for (uint8_t bus = 0; bus < 8 && !found; ++bus) {
        for (uint8_t slot = 0; slot < 32 && !found; ++slot) {
            uint32_t id0 = pci_cfg_read32(bus, slot, 0, 0x00);
            if (id0 == 0xFFFFFFFFU || id0 == 0) continue;
            uint8_t hdr = (uint8_t)((pci_cfg_read32(bus, slot, 0, 0x0C) >> 16) & 0xFFU);
            uint8_t max_fn = (hdr & 0x80U) ? 8 : 1;
            for (uint8_t fn = 0; fn < max_fn; ++fn) {
                uint32_t id = pci_cfg_read32(bus, slot, fn, 0x00);
                if (id == 0xFFFFFFFFU || id == 0) continue;
                uint32_t cls = pci_cfg_read32(bus, slot, fn, 0x08);
                if (((cls >> 24) & 0xFFU) == 0x0CU &&
                    ((cls >> 16) & 0xFFU) == 0x03U &&
                    ((cls >>  8) & 0xFFU) == 0x30U) {
                    g_info.present   = true;
                    g_info.pci_bus   = bus;
                    g_info.pci_slot  = slot;
                    g_info.pci_func  = fn;
                    g_info.vendor_id = (uint16_t)(id & 0xFFFFU);
                    g_info.device_id = (uint16_t)(id >> 16);
                    found = true;
                    break;
                }
            }
        }
    }
    if (!found) return;

    /* Enable PCI Memory Space + Bus Master DMA */
    uint32_t pcmd = pci_cfg_read32(g_info.pci_bus, g_info.pci_slot, g_info.pci_func, 0x04);
    pci_cfg_write32(g_info.pci_bus, g_info.pci_slot, g_info.pci_func, 0x04, pcmd | 0x0006U);

    uint32_t bar0 = pci_cfg_read32(g_info.pci_bus, g_info.pci_slot, g_info.pci_func, 0x10);
    if (bar0 & 0x01U) return; /* Must be MMIO BAR */
    uint64_t mmio_phys = (uint64_t)(bar0 & 0xFFFFFFF0U);
    if ((bar0 & 0x06U) == 0x04U) {
        uint32_t bar1 = pci_cfg_read32(g_info.pci_bus, g_info.pci_slot, g_info.pci_func, 0x14);
        mmio_phys |= ((uint64_t)bar1 << 32);
    }
    if (mmio_phys < 0x100000ULL) return;
    if (!memory_map_mmio_2m(mmio_phys, 4ULL * 1024ULL * 1024ULL, false)) return;
    g_info.mmio_phys = mmio_phys;

    g_cap_base = (volatile uint8_t *)(uintptr_t)mmio_phys;
    uint32_t cap0 = mmio_r32(g_cap_base, 0x00);
    if (cap0 == 0xFFFFFFFFU) return;
    uint8_t  cap_len = (uint8_t)(cap0 & 0xFFU);
    uint32_t hcs1    = mmio_r32(g_cap_base, 0x04);
    uint32_t hcs2    = mmio_r32(g_cap_base, 0x08);
    uint32_t hcc1    = mmio_r32(g_cap_base, 0x10);
    uint32_t dboff   = mmio_r32(g_cap_base, 0x14) & ~0x3U;
    uint32_t rtsoff  = mmio_r32(g_cap_base, 0x18) & ~0x1FU;

    g_op_base = g_cap_base + cap_len;
    g_rt_base = g_cap_base + rtsoff;
    g_db_base = (volatile uint32_t *)(g_cap_base + dboff);

    g_info.max_slots = hcs1 & 0xFFU;
    if (g_info.max_slots > 32) g_info.max_slots = 32;
    g_info.max_ports = (hcs1 >> 24) & 0xFFU;
    if (g_info.max_ports > 32) g_info.max_ports = 32;
    g_info.ctx_size  = (hcc1 & (1U << 2)) ? 64U : 32U;

    /* 2. BIOS -> OS Ownership Handoff (USBLEGSUP Extended Capability ID 1) */
    uint32_t xecp = (hcc1 >> 16) & 0xFFFFU;
    if (xecp != 0) {
        uint32_t ext_off = xecp << 2;
        for (int guard = 0; guard < 32 && ext_off != 0; ++guard) {
            uint32_t cap = mmio_r32(g_cap_base, ext_off);
            if (cap == 0xFFFFFFFFU) break;
            if ((cap & 0xFFU) == 1U) {
                /* Set OS Owned Semaphore (bit 24) and wait for BIOS Owned (bit 16) to clear */
                mmio_w32(g_cap_base, ext_off, cap | (1U << 24));
                for (int w = 0; w < 250; ++w) {
                    if ((mmio_r32(g_cap_base, ext_off) & (1U << 16)) == 0) break;
                    spin_delay_ms(2);
                }
                /* Disable all legacy USB SMIs */
                uint32_t legctl = mmio_r32(g_cap_base, ext_off + 4);
                legctl &= ~0x0000E011U;
                legctl |=  0xE0000000U;
                mmio_w32(g_cap_base, ext_off + 4, legctl);
                break;
            }
            uint32_t next_dw = (cap >> 8) & 0xFFU;
            if (next_dw == 0) break;
            ext_off += (next_dw << 2);
        }
    }

    /* 3. Halt & Hardware-Reset xHCI Controller */
    mmio_w32(g_op_base, 0x00, mmio_r32(g_op_base, 0x00) & ~1U); /* USBCMD.RS = 0 */
    for (int w = 0; w < 50; ++w) {
        if (mmio_r32(g_op_base, 0x04) & 1U) break; /* USBSTS.HCH == 1 */
        spin_delay_ms(1);
    }

    mmio_w32(g_op_base, 0x00, 1U << 1); /* USBCMD.HCRST = 1 */
    for (int w = 0; w < 250; ++w) {
        uint32_t cmd = mmio_r32(g_op_base, 0x00);
        uint32_t sts = mmio_r32(g_op_base, 0x04);
        if ((cmd & (1U << 1)) == 0 && (sts & (1U << 11)) == 0) break;
        spin_delay_ms(1);
    }

    /* 4. Allocate DCBAA + Mandatory Intel Scratchpad Buffer Array + Command/Event Rings */
    g_dcbaa = (uint64_t *)kmalloc_aligned(2048, 64);
    g_evt_trbs = (xhci_trb_t *)kmalloc_aligned(EVT_RING_TRBS * sizeof(xhci_trb_t), 1024);
    g_erst     = (xhci_erst_entry_t *)kmalloc_aligned(64, 64);
    if (!g_dcbaa || !g_evt_trbs || !g_erst || !init_trb_ring(&g_cmd_ring)) return;

    kmemset(g_dcbaa, 0, 2048);
    kmemset(g_evt_trbs, 0, EVT_RING_TRBS * sizeof(xhci_trb_t));
    kmemset(g_erst, 0, 64);

    uint32_t sp_hi = (hcs2 >> 21) & 0x1FU;
    uint32_t sp_lo = (hcs2 >> 27) & 0x1FU;
    uint32_t num_sp = (sp_hi << 5) | sp_lo;
    if (num_sp > 0 && num_sp <= 64) {
        uint64_t *sp_arr = (uint64_t *)kmalloc_aligned(num_sp * sizeof(uint64_t), 64);
        if (!sp_arr) return;
        for (uint32_t s = 0; s < num_sp; ++s) {
            void *page = kmalloc_aligned(4096, 4096);
            if (!page) return;
            kmemset(page, 0, 4096);
            sp_arr[s] = (uint64_t)(uintptr_t)page;
        }
        g_dcbaa[0] = (uint64_t)(uintptr_t)sp_arr;
    }

    g_evt_deq = 0;
    g_evt_ccs = 1;
    g_erst[0].ring_base = (uint64_t)(uintptr_t)g_evt_trbs;
    g_erst[0].ring_size = EVT_RING_TRBS;
    g_erst[0].reserved  = 0;

    mmio_w32(g_op_base, 0x38, g_info.max_slots);                         /* CONFIG */
    mmio_w64(g_op_base, 0x30, (uint64_t)(uintptr_t)g_dcbaa);             /* DCBAAP */
    mmio_w64(g_op_base, 0x18, g_cmd_ring.phys | 1ULL);                   /* CRCR (RCS=1) */

    /* Program Interrupter 0 (rt_base + 0x20): ERSTSZ before ERSTBA! */
    mmio_w32(g_rt_base, 0x20 + 0x04, 0);                                 /* IMOD = 0 */
    mmio_w32(g_rt_base, 0x20 + 0x08, 1);                                 /* ERSTSZ = 1 */
    mmio_w64(g_rt_base, 0x20 + 0x18, (uint64_t)(uintptr_t)g_evt_trbs);   /* ERDP */
    mmio_w64(g_rt_base, 0x20 + 0x10, (uint64_t)(uintptr_t)g_erst);       /* ERSTBA */
    mmio_w32(g_rt_base, 0x20 + 0x00, mmio_r32(g_rt_base, 0x20) | 0x02U); /* IMAN.IE */

    /* Start Controller (`USBCMD.RS = 1`) */
    mmio_w32(g_op_base, 0x00, 0x00000001U);
    for (int w = 0; w < 50; ++w) {
        if ((mmio_r32(g_op_base, 0x04) & 1U) == 0) break;
        spin_delay_ms(1);
    }

    /* 5. Power & Enumerate Connected Root Hub Ports */
    for (uint32_t p = 0; p < g_info.max_ports; ++p) {
        uint32_t p_off = 0x400U + p * 0x10U;
        uint32_t psc   = mmio_r32(g_op_base, p_off);
        if ((psc & (1U << 9)) == 0) {
            mmio_w32(g_op_base, p_off, (psc & 0x0E000EC0U) | (1U << 9));
        }
    }
    spin_delay_ms(25);

    for (uint32_t p = 0; p < g_info.max_ports; ++p) {
        uint32_t p_off = 0x400U + p * 0x10U;
        uint32_t psc   = mmio_r32(g_op_base, p_off);
        if ((psc & 1U) == 0) continue; /* CCS == 0: nothing plugged into this port */

        /* Clear stale RW1C change bits */
        mmio_w32(g_op_base, p_off, ((psc & 0x0E000EC0U) | (1U << 9)) | 0x00FE0000U);

        /* Reset port if not yet enabled (USB 2.0 ports require PR=1 to enter Enabled state!) */
        psc = mmio_r32(g_op_base, p_off);
        if ((psc & (1U << 1)) == 0) {
            mmio_w32(g_op_base, p_off, ((psc & 0x0E000EC0U) | (1U << 9)) | (1U << 4));
            for (int w = 0; w < 120; ++w) {
                psc = mmio_r32(g_op_base, p_off);
                if ((psc & (1U << 4)) == 0 && (psc & (1U << 1)) != 0) break;
                spin_delay_ms(1);
            }
            spin_delay_ms(10);
        }

        psc = mmio_r32(g_op_base, p_off);
        /* Clear Port Reset Change (PRC) & status change bits */
        mmio_w32(g_op_base, p_off, ((psc & 0x0E000EC0U) | (1U << 9)) | 0x00FE0000U);
        psc = mmio_r32(g_op_base, p_off);
        if ((psc & 0x03U) != 0x03U) continue; /* Must have CCS=1 and PED=1 */

        uint32_t speed = (psc >> 10) & 0xFU;
        if (speed == 0) continue;

        g_port_enum_mask |= (1U << p);
        enumerate_usb_device((uint8_t)(p + 1U), 0U, speed, 0U, 0U);
    }

    g_info.online = true;
}

void xhci_usb_rescan_ports(void) {
    if (!g_info.online || !g_op_base) return;
    for (uint32_t p = 0; p < g_info.max_ports && p < 32U; ++p) {
        uint32_t p_off = 0x400U + p * 0x10U;
        uint32_t psc   = mmio_r32(g_op_base, p_off);
        if ((psc & 1U) == 0) {
            g_port_enum_mask &= ~(1U << p);
            continue;
        }
        if (g_port_enum_mask & (1U << p)) continue;

        mmio_w32(g_op_base, p_off, ((psc & 0x0E000EC0U) | (1U << 9)) | 0x00FE0000U);
        psc = mmio_r32(g_op_base, p_off);
        if ((psc & (1U << 1)) == 0) {
            mmio_w32(g_op_base, p_off, ((psc & 0x0E000EC0U) | (1U << 9)) | (1U << 4));
            for (int w = 0; w < 120; ++w) {
                psc = mmio_r32(g_op_base, p_off);
                if ((psc & (1U << 4)) == 0 && (psc & (1U << 1)) != 0) break;
                spin_delay_ms(1);
            }
            spin_delay_ms(10);
        }
        psc = mmio_r32(g_op_base, p_off);
        mmio_w32(g_op_base, p_off, ((psc & 0x0E000EC0U) | (1U << 9)) | 0x00FE0000U);
        psc = mmio_r32(g_op_base, p_off);
        if ((psc & 0x03U) != 0x03U) continue;
        uint32_t speed = (psc >> 10) & 0xFU;
        if (speed == 0) continue;

        g_port_enum_mask |= (1U << p);
        enumerate_usb_device((uint8_t)(p + 1U), 0U, speed, 0U, 0U);
    }
}

bool xhci_usb_net_is_online(char *out_name, size_t cap, uint8_t out_mac[6]) {
    if (!g_usb_net.online) return false;
    if (out_name && cap > 0) {
        size_t i = 0;
        while (g_usb_net.name[i] && i + 1 < cap) { out_name[i] = g_usb_net.name[i]; i++; }
        out_name[i] = '\0';
    }
    if (out_mac) {
        kmemcpy(out_mac, g_usb_net.mac, 6);
    }
    return true;
}

int xhci_usb_net_tx(const void *eth_frame, uint16_t eth_len) {
    if (!g_usb_net.online || !eth_frame || eth_len < 14U || eth_len > 1536U) return -1;
    uint32_t bidx = (g_usb_net.tx_idx++) & 1U;
    uint8_t *tbuf = g_usb_net.tx_dma + bidx * USB_NET_BUF_BYTES;
    uint32_t send_len = 0;

    if (g_usb_net.is_rndis) {
        uint32_t *hdr = (uint32_t *)tbuf;
        kmemset(tbuf, 0, 44U);
        hdr[0] = 1U;                     /* RNDIS_PACKET_MSG */
        hdr[1] = 44U + (uint32_t)eth_len;
        hdr[2] = 36U;                    /* DataOffset from byte 8 */
        hdr[3] = (uint32_t)eth_len;      /* DataLength */
        kmemcpy(tbuf + 44U, eth_frame, eth_len);
        send_len = 44U + (uint32_t)eth_len;
    } else {
        kmemcpy(tbuf, eth_frame, eth_len);
        send_len = (uint32_t)eth_len;
    }

    ring_enqueue(&g_usb_net.out_ring, (uint64_t)(uintptr_t)tbuf, send_len,
                 (TRB_NORMAL << 10) | (1U << 5));
    ring_doorbell(g_usb_net.slot_id, g_usb_net.out_dci);
    return 0;
}

uint16_t xhci_usb_net_poll_rx(uint8_t *out_eth_buf, uint16_t max_len) {
    xhci_hid_poll();
    if (!g_usb_net.online || g_usb_net.fifo_tail == g_usb_net.fifo_head) return 0;
    uint32_t fslot = g_usb_net.fifo_tail % USB_NET_FIFO_CAP;
    uint16_t plen  = g_usb_net.fifo_len[fslot];
    g_usb_net.fifo_tail++;
    if (plen > max_len) plen = max_len;
    kmemcpy(out_eth_buf, g_usb_net.fifo_pkt[fslot], plen);
    return plen;
}

static void u_put(char *dst, size_t cap, size_t *p, const char *s) {
    if (!s) return;
    while (*s && *p + 1 < cap) dst[(*p)++] = *s++;
    dst[*p] = '\0';
}

static void u_put_u64(char *dst, size_t cap, size_t *p, uint64_t v) {
    char tmp[24];
    int n = 0;
    if (v == 0) tmp[n++] = '0';
    else while (v > 0) { tmp[n++] = (char)('0' + (v % 10ULL)); v /= 10ULL; }
    while (n > 0 && *p + 1 < cap) dst[(*p)++] = tmp[--n];
    dst[*p] = '\0';
}

static void u_put_hex(char *dst, size_t cap, size_t *p, uint32_t v, int digits) {
    static const char kH[] = "0123456789abcdef";
    for (int i = digits - 1; i >= 0 && *p + 1 < cap; --i) {
        dst[(*p)++] = kH[(v >> (i * 4)) & 0xFU];
    }
    dst[*p] = '\0';
}

void xhci_format_usb_report(char *out_buf, size_t out_cap) {
    if (!out_buf || out_cap == 0) return;
    out_buf[0] = '\0';
    size_t p = 0;

    if (!g_info.present || !g_info.online) {
        u_put(out_buf, out_cap, &p, "[xHCI USB 3.x] No active xHCI USB controller mapped.\n");
        return;
    }

    xhci_usb_rescan_ports();
    u_put(out_buf, out_cap, &p, "[llm.efi Bare-Metal xHCI USB 3.x Status]\n");
    u_put(out_buf, out_cap, &p, "  Controller : PCI ");
    u_put_hex(out_buf, out_cap, &p, g_info.pci_bus, 2);
    u_put(out_buf, out_cap, &p, ":");
    u_put_hex(out_buf, out_cap, &p, g_info.pci_slot, 2);
    u_put(out_buf, out_cap, &p, ".");
    u_put_u64(out_buf, out_cap, &p, g_info.pci_func);
    u_put(out_buf, out_cap, &p, " [");
    u_put_hex(out_buf, out_cap, &p, g_info.vendor_id, 4);
    u_put(out_buf, out_cap, &p, ":");
    u_put_hex(out_buf, out_cap, &p, g_info.device_id, 4);
    u_put(out_buf, out_cap, &p, "] | Ports: ");
    u_put_u64(out_buf, out_cap, &p, g_info.max_ports);
    u_put(out_buf, out_cap, &p, " | USB Devs: ");
    u_put_u64(out_buf, out_cap, &p, g_info.usb_dev_count);
    u_put(out_buf, out_cap, &p, "\n");

    for (uint32_t i = 0; i < g_info.usb_dev_count; ++i) {
        const xhci_usb_dev_t *d = &g_info.usb_devs[i];
        u_put(out_buf, out_cap, &p, "  - Port #");
        u_put_u64(out_buf, out_cap, &p, d->root_port);
        u_put(out_buf, out_cap, &p, " [");
        u_put_hex(out_buf, out_cap, &p, d->vendor_id, 4);
        u_put(out_buf, out_cap, &p, ":");
        u_put_hex(out_buf, out_cap, &p, d->product_id, 4);
        u_put(out_buf, out_cap, &p, "] ");
        u_put(out_buf, out_cap, &p, d->name);
        u_put(out_buf, out_cap, &p, " -> ");
        u_put(out_buf, out_cap, &p, d->driver_tag);
        if (d->is_wifi && d->chip_info != 0) {
            u_put(out_buf, out_cap, &p, " (CFG=0x");
            u_put_hex(out_buf, out_cap, &p, d->chip_info, 8);
            u_put(out_buf, out_cap, &p, ")");
        }
        u_put(out_buf, out_cap, &p, "\n");
    }

    if (g_usb_net.online) {
        u_put(out_buf, out_cap, &p, "  Internet   : ACTIVE via ");
        u_put(out_buf, out_cap, &p, g_usb_net.name);
        u_put(out_buf, out_cap, &p, " (Live Ring-0 Bulk DMA + DHCPv4)!\n");
    } else if (g_info.wifi_found > 0) {
        u_put(out_buf, out_cap, &p,
              "  Wi-Fi Note : USB 802.11ac Stick hardware detected on xHCI! Proprietary WPA2-CCMP RF\n"
              "               firmware is not active in Ring 0 yet. For instant live Internet right now:\n"
              "               [Option 1] Plug your Smartphone via USB & enable 'USB-Tethering' (native RNDIS!), or\n"
              "               [Option 2] Plug a LAN cable into onboard Intel Gigabit Ethernet, then run 'net dhcp'!\n");
    }
}

/* =========================================================================
 * USB Mass Storage: Bulk-Only Transport (BOT) + SCSI READ/WRITE(10)
 * ========================================================================= */
static void msc_recover_endpoint(usb_msc_dev_t *d, bool in) {
    xhci_ring_t *r  = in ? &d->in_ring : &d->out_ring;
    uint8_t     dci = in ? d->in_dci : d->out_dci;
    uint8_t     ep  = in ? d->in_ep : d->out_ep;
    xhci_trb_t  ev;
    (void)submit_cmd_sync(0, (TRB_RESET_ENDPOINT << 10) | ((uint32_t)d->slot_id << 24) | ((uint32_t)dci << 16), &ev);
    uint64_t deq = (r->phys + (uint64_t)r->enq * sizeof(xhci_trb_t)) | (uint64_t)(r->cycle & 1U);
    (void)submit_cmd_sync(deq, (TRB_SET_TR_DEQUEUE << 10) | ((uint32_t)d->slot_id << 24) | ((uint32_t)dci << 16), &ev);
    /* CLEAR_FEATURE(ENDPOINT_HALT) on the device side */
    (void)ep0_control_transfer(d->slot_id, 0x02U, 0x01U, 0U, ep, NULL, 0);
}

/* Returns 0 = ok, -2 = stalled (recovered), -1 = timeout/transport error */
static int msc_bulk(usb_msc_dev_t *d, bool in, const void *buf, uint32_t len,
                    uint32_t timeout_ms, uint32_t *out_actual) {
    xhci_ring_t *r  = in ? &d->in_ring : &d->out_ring;
    uint8_t     dci = in ? d->in_dci : d->out_dci;
    uint32_t ctrl = (TRB_NORMAL << 10) | (1U << 5) /* IOC */ | (in ? (1U << 2) /* ISP */ : 0U);
    uint64_t tphys = ring_enqueue(r, (uint64_t)(uintptr_t)buf, len, ctrl);
    ring_doorbell(d->slot_id, dci);

    xhci_trb_t ev;
    kmemset(&ev, 0, sizeof(ev));
    bool ok = wait_for_event(TRB_TRANSFER_EVENT, tphys, timeout_ms, &ev);
    uint32_t residue = ev.status & 0xFFFFFFU;
    if (out_actual) *out_actual = (residue <= len) ? (len - residue) : 0U;
    if (ok) return 0;
    if (ev.control == 0) {
        d->failed = true; /* Timeout: device unresponsive */
        return -1;
    }
    uint32_t cc = (ev.status >> 24) & 0xFFU;
    if (cc == 6U) { /* Stall */
        msc_recover_endpoint(d, in);
        return -2;
    }
    return -1;
}

/* Execute one SCSI command via BOT. Data (if any) lives in d->bounce.
 * Returns 0 = good status, 1 = SCSI check condition, -1 = transport failure */
static int msc_scsi(usb_msc_dev_t *d, const uint8_t *cdb, uint8_t cdb_len,
                    bool data_in, uint32_t data_len, uint32_t timeout_ms) {
    if (!d->online || d->failed) return -1;
    uint8_t *c = d->cbw;
    kmemset(c, 0, 31);
    uint32_t tag = ++d->tag;
    *(uint32_t *)(c + 0)  = 0x43425355U; /* 'USBC' */
    *(uint32_t *)(c + 4)  = tag;
    *(uint32_t *)(c + 8)  = data_len;
    c[12] = data_in ? 0x80U : 0x00U;
    c[13] = 0; /* LUN 0 */
    c[14] = cdb_len;
    for (uint8_t i = 0; i < cdb_len && i < 16U; ++i) c[15 + i] = cdb[i];

    if (msc_bulk(d, false, c, 31U, 2000U, NULL) != 0) return -1;

    if (data_len > 0) {
        int rc = msc_bulk(d, data_in, d->bounce, data_len, timeout_ms, NULL);
        if (rc == -1) return -1;
        /* rc == -2: stalled data phase -> still read CSW */
    }

    kmemset(d->csw, 0, 16);
    int rc = msc_bulk(d, true, d->csw, 13U, 2000U, NULL);
    if (rc == -2) rc = msc_bulk(d, true, d->csw, 13U, 2000U, NULL);
    if (rc != 0) return -1;
    if (*(uint32_t *)(d->csw + 0) != 0x53425355U || *(uint32_t *)(d->csw + 4) != tag) return -1;
    return (d->csw[12] == 0) ? 0 : 1;
}

uint32_t usb_msc_get_count(void) {
    return g_num_msc;
}

bool usb_msc_open(uint32_t idx, uint32_t *out_block_size, uint64_t *out_blocks,
                  char *out_name, size_t name_cap) {
    if (idx >= g_num_msc) return false;
    usb_msc_dev_t *d = &g_msc[idx];
    if (out_name && name_cap > 0) {
        size_t i = 0;
        while (d->name[i] && i + 1 < name_cap) { out_name[i] = d->name[i]; i++; }
        out_name[i] = '\0';
    }
    if (!d->opened && d->online && !d->failed) {
        /* Spin up: TEST UNIT READY with REQUEST SENSE between retries */
        for (int attempt = 0; attempt < 12; ++attempt) {
            uint8_t tur[6] = { 0x00, 0, 0, 0, 0, 0 };
            int rc = msc_scsi(d, tur, 6, false, 0, 1000U);
            if (rc == 0) break;
            if (rc < 0) return false;
            uint8_t rs[6] = { 0x03, 0, 0, 0, 18, 0 };
            (void)msc_scsi(d, rs, 6, true, 18U, 1000U);
            spin_delay_ms(60);
        }
        uint8_t rc10[10] = { 0x25, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
        kmemset(d->bounce, 0, 8);
        if (msc_scsi(d, rc10, 10, true, 8U, 2000U) != 0) return false;
        const uint8_t *b = d->bounce;
        uint32_t last_lba = ((uint32_t)b[0] << 24) | ((uint32_t)b[1] << 16) | ((uint32_t)b[2] << 8) | b[3];
        uint32_t blen     = ((uint32_t)b[4] << 24) | ((uint32_t)b[5] << 16) | ((uint32_t)b[6] << 8) | b[7];
        if (blen < 512U || blen > 4096U || (blen & (blen - 1U)) != 0) return false;
        d->block_size = blen;
        d->blocks     = (uint64_t)last_lba + 1ULL;
        d->opened     = true;
    }
    if (!d->opened) return false;
    if (out_block_size) *out_block_size = d->block_size;
    if (out_blocks)     *out_blocks     = d->blocks;
    return true;
}

static int msc_rw10(usb_msc_dev_t *d, bool write, uint64_t lba, uint32_t count, uint8_t *buf) {
    if (!d->opened || d->failed) return -1;
    uint32_t per = USB_MSC_BOUNCE / d->block_size;
    while (count > 0) {
        uint32_t n = (count > per) ? per : count;
        uint32_t bytes = n * d->block_size;
        if (lba + n > 0xFFFFFFFFULL) return -1;
        uint8_t cdb[10] = { write ? 0x2AU : 0x28U, 0,
                            (uint8_t)(lba >> 24), (uint8_t)(lba >> 16), (uint8_t)(lba >> 8), (uint8_t)lba,
                            0, (uint8_t)(n >> 8), (uint8_t)n, 0 };
        if (write) kmemcpy(d->bounce, buf, bytes);
        int rc = msc_scsi(d, cdb, 10, !write, bytes, 5000U);
        if (rc != 0) {
            /* Clear latched SCSI sense state (e.g. UNIT ATTENTION) before retrying */
            if (rc < 0) return -1;
            uint8_t rs[6] = { 0x03, 0, 0, 0, 18, 0 };
            (void)msc_scsi(d, rs, 6, true, 18U, 1000U);
            if (write) kmemcpy(d->bounce, buf, bytes);
            rc = msc_scsi(d, cdb, 10, !write, bytes, 5000U);
            if (rc != 0) return -1;
        }
        if (!write) kmemcpy(buf, d->bounce, bytes);
        buf   += bytes;
        lba   += n;
        count -= n;
    }
    return 0;
}

int usb_msc_read(uint32_t idx, uint64_t lba, uint32_t count, void *buf) {
    if (idx >= g_num_msc || !buf) return -1;
    return msc_rw10(&g_msc[idx], false, lba, count, (uint8_t *)buf);
}

int usb_msc_write(uint32_t idx, uint64_t lba, uint32_t count, const void *buf) {
    if (idx >= g_num_msc || !buf) return -1;
    return msc_rw10(&g_msc[idx], true, lba, count, (uint8_t *)(uintptr_t)buf);
}

int usb_msc_flush(uint32_t idx) {
    if (idx >= g_num_msc) return -1;
    uint8_t cdb[10] = { 0x35, 0, 0, 0, 0, 0, 0, 0, 0, 0 }; /* SYNCHRONIZE CACHE(10) */
    return (msc_scsi(&g_msc[idx], cdb, 10, false, 0, 5000U) < 0) ? -1 : 0;
}

int64_t xhci_usb_ctrl_read32(uint16_t vid, uint16_t pid, uint8_t bm_req, uint8_t b_req,
                             uint16_t w_val, uint16_t w_idx) {
    if (!g_info.online || (bm_req & 0x80U) == 0U) return -1;
    static uint8_t s_ctrl_dma[64] __attribute__((aligned(64)));
    for (uint32_t i = 0; i < g_info.usb_dev_count; ++i) {
        const xhci_usb_dev_t *d = &g_info.usb_devs[i];
        if (d->vendor_id == vid && (pid == 0xFFFFU || d->product_id == pid) && d->slot_id > 0) {
            kmemset(s_ctrl_dma, 0, 16);
            if (!ep0_control_transfer(d->slot_id, bm_req, b_req, w_val, w_idx, s_ctrl_dma, 4)) {
                return -2;
            }
            uint32_t v = (uint32_t)s_ctrl_dma[0] | ((uint32_t)s_ctrl_dma[1] << 8)
                       | ((uint32_t)s_ctrl_dma[2] << 16) | ((uint32_t)s_ctrl_dma[3] << 24);
            return (int64_t)v;
        }
    }
    return -1;
}

const xhci_hid_info_t *xhci_hid_get_info(void) {
    return &g_info;
}
