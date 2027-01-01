#include "vk/transfer.h"

#include <algorithm>
#include <cstring>

namespace eng::vk {

Result<Transfers> Transfers::create(Device& dev, uint32_t slots, uint64_t slot_bytes) {
    if (slots == 0 || slot_bytes < 4096) return Status{Err::InvalidArgument, "Transfers: at least one slot of 4096 bytes"};
    Transfers t(dev);
    t.slot_bytes_ = slot_bytes;
    for (uint32_t i = 0; i < slots; ++i) {
        Slot s;
        auto c = dev.cmd(dev.transfer_queue());
        if (!c.ok()) return c.status();
        s.cmd = std::move(*c);
        auto b = dev.buffer(slot_bytes, Memory::Upload, "upload staging");
        if (!b.ok()) return b.status();
        s.staging = std::move(*b);
        t.up_.push_back(std::move(s));
    }
    return t;
}

Transfers::~Transfers() {
    // Empty after a move. An unsubmitted recording is simply dropped.
    for (auto* v : {&up_, &down_})
        for (Slot& s : *v)
            if (s.ticket.value) (void)dev_->wait(s.ticket);
}

Status Transfers::open() {
    if (recording_) return {};
    Slot& s = up_[cur_];
    if (Status st = dev_->wait(s.ticket); !st.ok()) return st;
    if (Status st = s.cmd.begin(); !st.ok()) return st;
    recording_ = true;
    used_ = 0;
    return {};
}

Status Transfers::upload(Buffer& dst, uint64_t dst_off, const void* src, uint64_t bytes) {
    if (dst_off > dst.size() || bytes > dst.size() - dst_off) return {Err::InvalidArgument, "upload out of bounds"};
    const char* p = static_cast<const char*>(src);
    while (bytes) {
        if (Status st = open(); !st.ok()) return st;
        const uint64_t n = std::min(bytes, slot_bytes_ - used_);
        Slot& s = up_[cur_];
        std::memcpy(static_cast<char*>(s.staging.mapped()) + used_, p, n);
        s.cmd.copy(s.staging, used_, dst, dst_off, n);
        used_ = std::min(slot_bytes_, (used_ + n + 63) & ~63ull);
        p += n; dst_off += n; bytes -= n;
        if (used_ == slot_bytes_)
            if (auto t = flush(); !t.ok()) return t.status();
    }
    return {};
}

Status Transfers::copy(const Buffer& src, uint64_t src_off, Buffer& dst, uint64_t dst_off, uint64_t bytes) {
    if (src_off > src.size() || bytes > src.size() - src_off || dst_off > dst.size() || bytes > dst.size() - dst_off)
        return {Err::InvalidArgument, "copy out of bounds"};
    if (!bytes) return {};
    if (Status st = open(); !st.ok()) return st;
    up_[cur_].cmd.copy(src, src_off, dst, dst_off, bytes);
    return {};
}

Result<Ticket> Transfers::flush() {
    if (!recording_) return last_;
    Slot& s = up_[cur_];
    recording_ = false;
    if (Status st = s.cmd.end(); !st.ok()) return st;
    auto t = dev_->submit(dev_->transfer_queue(), s.cmd);
    if (!t.ok()) return t.status();
    s.ticket = last_ = *t;
    cur_ = (cur_ + 1) % static_cast<uint32_t>(up_.size());
    return last_;
}

Status Transfers::download(void* dst, const Buffer& src, uint64_t src_off, uint64_t bytes, Ticket after) {
    if (src_off > src.size() || bytes > src.size() - src_off) return {Err::InvalidArgument, "download out of bounds"};
    while (down_.size() < up_.size()) {
        Slot s;
        auto c = dev_->cmd(dev_->transfer_queue());
        if (!c.ok()) return c.status();
        s.cmd = std::move(*c);
        auto b = dev_->buffer(slot_bytes_, Memory::Readback, "download staging");
        if (!b.ok()) return b.status();
        s.staging = std::move(*b);
        down_.push_back(std::move(s));
    }
    // Slots are filled in order and emptied in order; the DMA keeps running during the memcpy.
    const uint64_t n = down_.size();
    const uint64_t pieces = (bytes + slot_bytes_ - 1) / slot_bytes_;
    uint64_t sent = 0, got = 0;
    while (got < pieces) {
        while (sent < pieces && sent - got < n) {
            Slot& s = down_[sent % n];
            const uint64_t off = sent * slot_bytes_;
            if (Status st = s.cmd.begin(); !st.ok()) return st;
            s.cmd.copy(src, src_off + off, s.staging, 0, std::min(slot_bytes_, bytes - off));
            s.cmd.barrier();
            if (Status st = s.cmd.end(); !st.ok()) return st;
            auto t = dev_->submit(dev_->transfer_queue(), s.cmd, {&after, 1});
            if (!t.ok()) return t.status();
            s.ticket = *t;
            ++sent;
        }
        Slot& s = down_[got % n];
        if (Status st = dev_->wait(s.ticket); !st.ok()) return st;
        const uint64_t off = got * slot_bytes_;
        std::memcpy(static_cast<char*>(dst) + off, s.staging.mapped(), std::min(slot_bytes_, bytes - off));
        ++got;
    }
    return {};
}

}  // namespace eng::vk
