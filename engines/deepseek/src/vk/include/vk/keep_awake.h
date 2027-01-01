#pragma once
#include <array>
#include <memory>

#include "vk/device.h"

namespace eng::vk {

// The driver halves the shader clock as soon as the card is idle for about half a millisecond between two
// pieces of work, and keeps it there. One small workgroup that counts on the second compute queue, 1 of the
// some 160 waves the card runs at once, prevents that (vk_bench clock).
class KeepAwake {
public:
    static Result<std::unique_ptr<KeepAwake>> create(Device& device);
    ~KeepAwake();
    // Call it often while working: about 20 ms of counting stay queued. Costs nothing when they already are.
    // Does nothing on a card with a single compute queue.
    void tick();

private:
    explicit KeepAwake(Device& d) : device_(d) {}
    Device& device_;
    Pipeline spin_;
    Buffer out_;
    std::array<Cmd, 3> cmds_;
    std::array<Ticket, 3> tickets_{};
    std::size_t next_ = 0;
    bool on_ = false;
};

}  // namespace eng::vk
