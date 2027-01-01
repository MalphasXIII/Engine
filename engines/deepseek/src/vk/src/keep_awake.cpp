#include "vk/keep_awake.h"

#include "shaders_embedded.h"

namespace eng::vk {

Result<std::unique_ptr<KeepAwake>> KeepAwake::create(Device& device) {
    std::unique_ptr<KeepAwake> k(new KeepAwake(device));
    if (device.compute_queues() < 2) return k;
    auto p = device.pipeline({spirv_spin, 12, {}, 64, "spin"});
    if (!p.ok()) return p.status();
    auto b = device.buffer(4096, Memory::Device, "keep awake");
    if (!b.ok()) return b.status();
    k->spin_ = std::move(*p), k->out_ = std::move(*b);
    for (Cmd& c : k->cmds_) {
        auto made = device.cmd(1);
        if (!made.ok()) return made.status();
        c = std::move(*made);
    }
    k->on_ = true;
    return k;
}

KeepAwake::~KeepAwake() {
    for (const Ticket t : tickets_) if (t.value) (void)device_.wait(t);
}

void KeepAwake::tick() {
    if (!on_) return;
    // Two pieces of about 10 ms at full clock: one running, one behind it.
    int queued = 0;
    for (const Ticket t : tickets_) queued += t.value && !device_.done(t);
    for (; queued < 2; ++queued) {
        struct { std::uint64_t dst; std::uint32_t rounds; } push{out_.address(), 600'000};
        Cmd& c = cmds_[next_];
        if (!c.begin().ok()) return;
        c.dispatch(spin_, &push, 12, 1);
        if (!c.end().ok()) return;
        auto t = device_.submit(1, c);
        if (!t.ok()) return;                      // the work that matters will report a lost card
        tickets_[next_] = *t;
        next_ = (next_ + 1) % tickets_.size();
    }
}

}  // namespace eng::vk
