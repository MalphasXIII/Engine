// Private to eng_gattn; the tests use it too.
#pragma once
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

#include "shaders_embedded.h"
#include "vk/kernels.h"

namespace eng::gattn {

vk::Status make_pipeline(vk::Device& dev, vk::Pipeline& out, std::span<const std::uint32_t> code, std::uint32_t push, const char* name,
                         std::vector<std::pair<std::uint32_t, std::uint32_t>> constants = {});

enum RowKind : std::uint32_t { kFp8, kKv, kKey, kQuery, kRowKinds };
struct RowQuantPush {
    std::uint64_t src, dst, rope;
    std::uint32_t dst_first, dst_rows, rows_per_rope;
};
constexpr std::uint32_t kRowQuantPush = 36;
constexpr std::uint32_t kKvBytes = 288, kKeyBytes = 68, kQueryBytes = 144;
constexpr std::uint32_t kSelStride = 512, kCandStride = 2048;

// Exact choice of the k largest sort keys, for up to 8 positions.
class TopK {
public:
    struct Call {
        std::uint64_t keys = 0;                   // uint32 [npos][stride], 0 = excluded
        std::uint32_t n = 0, stride = 0, npos = 1, k = 512;
        std::uint64_t ids = 0, counts = 0;        // uint32 [npos][id_stride] ascending, [npos]
        std::uint32_t id_stride = kSelStride;
        std::uint64_t blocks = 0;                 // candidate blocks: index r stands for blocks[r / size] * size + r % size
        std::uint32_t block_size = 1;
    };
    static std::uint64_t bytes(std::uint32_t max_n);
    vk::Status create(vk::Device& dev, std::uint32_t max_n);
    void record(vk::Cmd& c, const Call& a);       // ends with a barrier

private:
    vk::Pipeline hist_, pick_, count_, scan_, write_;
    vk::Buffer state_;
    bool cleared_ = false;
};

}  // namespace eng::gattn
