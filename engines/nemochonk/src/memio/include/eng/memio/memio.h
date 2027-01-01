#pragma once
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "eng/gguf/model.h"
#include "eng/io/io.h"
#include "eng/mem/expert_store.h"
#include "eng/model/sources.h"
#include "vk/transfer.h"

namespace eng::memio {

// RAM slot bytes that let the three matrices of any expert of a layer be read directly.
std::uint32_t expert_slot_bytes(const gguf::Model& model, int layer);

// mem::Disk over eng_io. Opens the shards itself, without a cached handle.
class ExpertDisk final : public mem::Disk {
public:
    ExpertDisk(io::IoEngine& engine, const gguf::Model& model);   // throws std::runtime_error
    ~ExpertDisk() override;                                       // cancels and waits
    void read(std::uint64_t id, cache::ExpertId expert, std::byte* slot, std::size_t capacity, mem::Urgency urgency) override;
    void set_urgency(std::uint64_t id, mem::Urgency urgency) override;
    void cancel(std::uint64_t id) override;
    bool next(mem::Completion& out, std::uint32_t timeout_ms) override;
    void wake() override;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// mem::Gpu over eng_vk. Owns the VRAM of the expert slots.
class ExpertGpu final : public mem::Gpu {
public:
    // Allocates every VRAM slot of `config`. Throws std::runtime_error, also when VRAM is short.
    ExpertGpu(vk::Device& device, const cache::Config& config, std::uint64_t staging_bytes = 64ull << 20);
    ~ExpertGpu() override;                                        // waits for its copies
    void copy(const cache::Slot& destination, const std::byte* source, const mem::Layout& from, const mem::Layout& to) override;
    mem::Fence flush() override;
    mem::Fence completed() override;
    void wait(mem::Fence fence) override;

    // Gives a compute submission a place in the same sequence of fences.
    mem::Fence note(vk::Ticket ticket);
    std::uint64_t address(const cache::Slot& slot) const;         // GPU address of a VRAM slot
    std::uint64_t vram_bytes() const;
    // The last finished copies. A compute submission that reads slots waits for this ticket on the GPU:
    // already reached, it costs nothing, and it makes the copied bytes visible to that queue.
    vk::Ticket visible() const;
    // For copies out of a slot: the buffer that holds this GPU address, and the offset inside it.
    const vk::Buffer& buffer_of(std::uint64_t address) const;
    std::uint64_t offset_of(std::uint64_t address) const { return address - buffer_of(address).address(); }

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Rows of the Engram table (per_layer_token_embd.weight, IQ4_NL, 256 values in 144 bytes per row).
class EngramReader final : public model::EngramProvider {
public:
    struct Stats { std::uint64_t rows = 0, ram_hits = 0, disk_reads = 0; double wait_ms = 0; };

    EngramReader(io::IoEngine& engine, const gguf::Model& model, std::uint64_t ram_bytes = 256ull << 20);
    ~EngramReader() override;
    // Starts reading rows that will probably be needed. Never blocks; may be ignored under load.
    void prefetch(std::span<const std::uint64_t> rows);
    // Decoded rows, in order, repeated ones included. Throws std::runtime_error on a read error.
    void read(std::span<const std::uint64_t> rows, float* out) override;
    Stats stats() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace eng::memio
