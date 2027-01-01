// Asynchronous copies between system memory and VRAM on the DMA queue, concurrent with compute.
//
// Two ways in:
//  - upload(): memcpy into a ring of staging slots, for data that lives in ordinary memory;
//  - copy():   straight from a staging or imported Buffer (for instance a disk read target),
//              no CPU copy.
// Copies are batched into the current slot; flush() submits them and returns the ticket to wait
// for, on the CPU or in a compute submit. A Transfers object belongs to one thread.
#pragma once
#include "vk/device.h"

namespace eng::vk {

class Transfers {
public:
    // Memory used: slots * slot_bytes of system memory for uploads, the same for downloads
    // (allocated on the first download).
    static Result<Transfers> create(Device& dev, uint32_t slots = 4, uint64_t slot_bytes = 8ull << 20);
    Transfers(Transfers&&) noexcept = default;
    Transfers& operator=(Transfers&&) = delete;
    ~Transfers();   // waits for its own copies

    // Returns when the source may be reused. Blocks only if every slot is in flight.
    Status upload(Buffer& dst, uint64_t dst_off, const void* src, uint64_t bytes);
    // Both buffers must stay alive and unchanged until the ticket of the next flush() is done.
    Status copy(const Buffer& src, uint64_t src_off, Buffer& dst, uint64_t dst_off, uint64_t bytes);
    // Submits what is pending. The ticket covers every copy issued so far.
    Result<Ticket> flush();
    // Blocking read back; `after` is waited for on the GPU first.
    Status download(void* dst, const Buffer& src, uint64_t src_off, uint64_t bytes, Ticket after = {});

private:
    struct Slot {
        Cmd cmd;
        Buffer staging;
        Ticket ticket;
    };
    explicit Transfers(Device& d) : dev_(&d) {}
    Status open();

    Device* dev_;
    uint64_t slot_bytes_ = 0;
    std::vector<Slot> up_, down_;
    uint32_t cur_ = 0;
    bool recording_ = false;
    uint64_t used_ = 0;
    Ticket last_;
};

}  // namespace eng::vk
