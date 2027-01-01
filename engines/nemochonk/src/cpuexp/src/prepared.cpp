#include "eng/cpuexp/prepared.h"

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <new>
#include <semaphore>
#include <stdexcept>
#include <thread>
#include <vector>

#include "kernels.h"
#include "quant/quant.h"

namespace eng::cpuexp {

void detail::iq1_s_prepare(const uint8_t* src, int64_t rows, int64_t blocks, uint8_t* dst) {
    // The codebook with 1 added to every value: 8 numbers from 0 to 2.
    static const auto grid = [] {
        std::array<std::uint64_t, 2048> t{};
        for (std::size_t i = 0; i < t.size(); ++i)
            for (int k = 0; k < 8; ++k)
                t[i] |= static_cast<std::uint64_t>(static_cast<std::uint8_t>((quant::iq1_grid[i] >> (8 * k) & 255) + 1)) << (8 * k);
        return t;
    }();
    const int64_t stride = iq1_s_ready_stride(blocks);
    for (int64_t r = 0; r < rows; ++r, dst += stride)
        for (int64_t b = 0; b < blocks; ++b, src += 50) {
            std::uint16_t h[8];
            std::memcpy(h, src + 34, 16);
            std::uint64_t codes[8] = {};
            for (int q = 0; q < 32; ++q)
                codes[q % 8] |= grid[src[2 + q] | static_cast<std::size_t>(h[q / 4] >> 3 * (q % 4) & 7) << 8] << 2 * (q / 8);
            std::memcpy(dst + 64 * b, codes, 64);
            std::uint8_t* meta = dst + 64 * blocks + 10 * b;
            for (int g = 0; g < 8; ++g) {
                const int m = 2 * (h[g] >> 12 & 7) + 1;
                meta[g] = static_cast<std::uint8_t>(h[g] >> 15 ? -m : m);
            }
            std::memcpy(meta + 8, src, 2);
        }
}

struct Prepared::Impl {
    enum State : int { Idle, Working, Done };
    static constexpr double kGrowth = 1 / 0.95;    // a need counts 5 % less at each pass
    static constexpr double kMargin = 1.1;         // how much more useful a newcomer must be

    const Config cfg;
    const std::uint64_t each;
    std::uint8_t* memory = nullptr;
    std::vector<int> slot_of;                      // [layers][experts], -1: none
    std::vector<int> owner;                        // [slots], -1: free
    std::vector<double> need;                      // [layers][experts], in units of `unit`
    double unit = 1, weakest = 0;
    int weakest_slot = -1, left = 0;
    std::uint32_t used = 0;
    std::uint64_t made = 0;

    // The copy being made. Written by the caller while Idle, read by the thread while Working.
    int key = -1, slot = -1;
    Source source;
    std::atomic<int> state{Idle};
    std::atomic<bool> stop{false};
    std::binary_semaphore work{0};
    std::thread thread;

    explicit Impl(const Config& c) : cfg(c), each(expert_bytes(c.dim, c.ffn)) {
        if (!c.dim || !c.ffn || c.dim % 256 || c.ffn % 256 || c.layers < 1 || c.experts < 1 || c.bytes < each) throw std::invalid_argument("Prepared: bad configuration");
        const auto cells = static_cast<std::size_t>(c.layers) * static_cast<std::size_t>(c.experts);
        const std::size_t slots = std::min<std::size_t>(static_cast<std::size_t>(c.bytes / each), cells);
        slot_of.assign(cells, -1), need.assign(cells, 0), owner.assign(slots, -1);
        left = c.per_pass;
        look();
        memory = static_cast<std::uint8_t*>(VirtualAlloc(nullptr, slots * each, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
        if (!memory) throw std::bad_alloc();
        thread = std::thread([this] { loop(); });
        SetThreadPriority(thread.native_handle(), THREAD_PRIORITY_BELOW_NORMAL);
    }
    ~Impl() {
        if (thread.joinable()) {
            stop = true;
            work.release();
            thread.join();
        }
        VirtualFree(memory, 0, MEM_RELEASE);
    }
    std::size_t cell(int layer, int expert) const { return static_cast<std::size_t>(layer) * static_cast<std::size_t>(cfg.experts) + static_cast<std::size_t>(expert); }
    std::uint8_t* at(int s) const { return memory + static_cast<std::uint64_t>(s) * each; }
    void look() {                                  // the slot to give away next
        weakest_slot = -1, weakest = 0;
        for (std::size_t s = 0; s < owner.size(); ++s) {
            if (owner[s] < 0) { weakest_slot = static_cast<int>(s), weakest = 0; return; }
            const double v = need[static_cast<std::size_t>(owner[s])];
            if (weakest_slot < 0 || v < weakest) weakest_slot = static_cast<int>(s), weakest = v;
        }
    }
    void loop() {
        for (;;) {
            work.acquire();
            if (stop) return;
            std::uint8_t* to = at(slot);
            const std::int64_t wide = cfg.dim / 256, narrow = cfg.ffn / 256, plane = detail::iq1_s_ready_stride(wide) * cfg.ffn;
            detail::iq1_s_prepare(source.gate, cfg.ffn, wide, to);
            detail::iq1_s_prepare(source.up, cfg.ffn, wide, to + plane);
            detail::iq1_s_prepare(source.down, cfg.dim, narrow, to + 2 * plane);
            state.store(Done, std::memory_order_release);
        }
    }
};

bool Prepared::supported() { return quant::best_isa() == quant::Isa::Avx512; }
std::uint64_t Prepared::expert_bytes(std::uint32_t dim, std::uint32_t ffn) {
    const auto stride = [](std::uint32_t cols) { return static_cast<std::uint64_t>(detail::iq1_s_ready_stride(cols / 256)); };
    return (2 * stride(dim) * ffn + stride(ffn) * dim + 4095) / 4096 * 4096;
}

Prepared::Prepared(const Config& config) : impl_(std::make_unique<Impl>(config)) {}
Prepared::~Prepared() = default;

const std::uint8_t* Prepared::find(int layer, int expert) const {
    const int s = impl_->slot_of[impl_->cell(layer, expert)];
    return s < 0 ? nullptr : impl_->at(s);
}
std::uint64_t Prepared::plane(int k) const {
    return static_cast<std::uint64_t>(k) * static_cast<std::uint64_t>(detail::iq1_s_ready_stride(impl_->cfg.dim / 256)) * impl_->cfg.ffn;
}

void Prepared::pass() {
    Impl& d = *impl_;
    d.unit *= Impl::kGrowth, d.left = d.cfg.per_pass;
    if (d.unit > 1e100) {
        for (double& v : d.need) v /= d.unit;
        d.unit = 1;
    }
    if (d.state.load(std::memory_order_acquire) == Impl::Idle) d.look();
}
void Prepared::needed(int layer, int expert) { impl_->need[impl_->cell(layer, expert)] += impl_->unit; }
bool Prepared::wants(int layer, int expert) const {
    const Impl& d = *impl_;
    const std::size_t c = d.cell(layer, expert);
    if (d.state.load(std::memory_order_acquire) != Impl::Idle || d.left <= 0 || d.slot_of[c] >= 0 || d.weakest_slot < 0) return false;
    return d.owner[static_cast<std::size_t>(d.weakest_slot)] < 0 || d.need[c] > Impl::kMargin * d.weakest;
}
void Prepared::prepare(int layer, int expert, const Source& source) {
    Impl& d = *impl_;
    if (d.state.load(std::memory_order_acquire) != Impl::Idle || d.weakest_slot < 0) return;
    d.slot = d.weakest_slot, d.key = static_cast<int>(d.cell(layer, expert)), d.source = source;
    int& owner = d.owner[static_cast<std::size_t>(d.slot)];
    if (owner >= 0) d.slot_of[static_cast<std::size_t>(owner)] = -1, --d.used;
    owner = -1;
    d.weakest_slot = -1;                           // chosen again once this copy is over
    --d.left;
    d.state.store(Impl::Working, std::memory_order_release);
    d.work.release();
}
bool Prepared::finished(int& layer, int& expert, Source& source) const {
    const Impl& d = *impl_;
    if (d.state.load(std::memory_order_acquire) != Impl::Done) return false;
    layer = d.key / d.cfg.experts, expert = d.key % d.cfg.experts, source = d.source;
    return true;
}
void Prepared::accept(bool still_there) {
    Impl& d = *impl_;
    if (d.state.load(std::memory_order_acquire) != Impl::Done) return;
    if (still_there) d.owner[static_cast<std::size_t>(d.slot)] = d.key, d.slot_of[static_cast<std::size_t>(d.key)] = d.slot, ++d.used, ++d.made;
    d.state.store(Impl::Idle, std::memory_order_release);
    d.look();
}
std::uint32_t Prepared::count() const { return impl_->used; }
std::uint64_t Prepared::made() const { return impl_->made; }

}  // namespace eng::cpuexp
