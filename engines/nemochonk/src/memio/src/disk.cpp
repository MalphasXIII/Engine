#include <algorithm>
#include <array>
#include <atomic>
#include <stdexcept>

#include "eng/memio/memio.h"

namespace eng::memio {

namespace {
constexpr const char* kParts[3] = {"gate", "up", "down"};

const gguf::Tensor& part(const gguf::Model& model, int layer, int p) {
    return model.at("blk." + std::to_string(layer) + ".ffn_" + kParts[p] + "_exps.weight");
}
int layer_count(const gguf::Model& model) {
    int n = 0;
    while (model.find("blk." + std::to_string(n) + ".ffn_gate_exps.weight")) ++n;
    return n;
}
std::string path_text(const std::filesystem::path& p) {
    const auto u = p.u8string();
    return {u.begin(), u.end()};
}
}  // namespace

std::uint32_t expert_slot_bytes(const gguf::Model& model, int layer) {
    std::uint64_t bytes = 0;
    for (int p = 0; p < 3; ++p) bytes += io::slot_size(part(model, layer, p).expert_size);
    return static_cast<std::uint32_t>(bytes);
}

struct ExpertDisk::Impl {
    struct Active {
        std::uint64_t id;
        io::Group group;
        std::byte* slot;
    };
    io::IoEngine& engine;
    const gguf::Model& model;
    std::vector<io::FileId> files;                 // by index in model.files()
    std::vector<std::array<const gguf::Tensor*, 3>> layers;
    std::shared_ptr<io::Bell> bell = std::make_shared<io::Bell>();
    std::vector<Active> active;
    std::atomic<bool> woken{false};

    Impl(io::IoEngine& e, const gguf::Model& m) : engine(e), model(m) {
        const int n = layer_count(m);
        std::vector<char> used(m.files().size(), 0);
        for (int l = 0; l < n; ++l) {
            layers.push_back({&part(m, l, 0), &part(m, l, 1), &part(m, l, 2)});
            for (const auto* t : layers.back()) used[t->file] = 1;
        }
        files.resize(used.size());
        for (std::size_t f = 0; f < used.size(); ++f) {
            if (!used[f]) continue;
            const auto r = engine.open_file(m.files()[f].path);
            files[f] = r.id;
            if (r.error) {
                for (std::size_t g = 0; g <= f; ++g) if (used[g]) engine.close_file(files[g]);
                throw std::runtime_error("cannot open " + path_text(m.files()[f].path) + " (Windows error " + std::to_string(r.error) + ")");
            }
        }
        active.reserve(256);
        opened = std::move(used);
    }
    std::vector<char> opened;
    auto find(std::uint64_t id) {
        return std::find_if(active.begin(), active.end(), [&](const Active& a) { return a.id == id; });
    }
};

ExpertDisk::ExpertDisk(io::IoEngine& engine, const gguf::Model& model) : impl_(std::make_unique<Impl>(engine, model)) {}

ExpertDisk::~ExpertDisk() {
    for (auto& a : impl_->active) impl_->engine.cancel(a.group);
    for (auto& a : impl_->active) a.group.wait();
    for (std::size_t f = 0; f < impl_->files.size(); ++f)
        if (impl_->opened[f]) impl_->engine.close_file(impl_->files[f]);
}

void ExpertDisk::read(std::uint64_t id, cache::ExpertId expert, std::byte* slot, std::size_t capacity, mem::Urgency urgency) {
    Impl& d = *impl_;
    if (expert.layer >= d.layers.size()) throw std::invalid_argument("no such layer");
    std::array<io::ReadDesc, 3> reads;
    std::uint64_t at = 0;
    for (int p = 0; p < 3; ++p) {
        const auto range = gguf::Model::expert(*d.layers[expert.layer][p], expert.expert);
        const auto room = io::slot_size(range.size);
        if (at + room > capacity) throw std::invalid_argument("expert slot too small");
        reads[p].file = d.files[range.file];
        reads[p].offset = range.offset;
        reads[p].size = range.size;
        reads[p].dst = slot + at;
        reads[p].dst_capacity = room;
        at += room;
    }
    d.active.push_back({id, d.engine.submit(reads, static_cast<io::Priority>(urgency), 3, d.bell), slot});
}

void ExpertDisk::set_urgency(std::uint64_t id, mem::Urgency urgency) {
    if (const auto it = impl_->find(id); it != impl_->active.end()) impl_->engine.set_priority(it->group, static_cast<io::Priority>(urgency));
}

void ExpertDisk::cancel(std::uint64_t id) {
    if (const auto it = impl_->find(id); it != impl_->active.end()) impl_->engine.cancel(it->group);
}

bool ExpertDisk::next(mem::Completion& out, std::uint32_t timeout_ms) {
    Impl& d = *impl_;
    for (;;) {
        const std::uint64_t seen = d.bell->count();
        for (std::size_t i = 0; i < d.active.size(); ++i) {
            const Impl::Active& a = d.active[i];
            if (!a.group.done()) continue;
            out.id = a.id;
            out.error.clear();
            std::uint32_t at[3] = {}, size[3] = {};
            out.ok = true;
            for (std::uint32_t p = 0; p < 3; ++p) {
                const io::Result& r = a.group.result(p);
                if (!r.ok()) {
                    out.ok = false;
                    if (out.error.empty())
                        out.error = std::string("expert read failed: ") + kParts[p] + " matrix, Windows error " + std::to_string(r.error);
                    continue;
                }
                at[p] = static_cast<std::uint32_t>(r.payload - a.slot);
                size[p] = static_cast<std::uint32_t>(r.size);
            }
            out.layout = {at[0], at[1], at[2], size[0], size[1], size[2]};
            if (i + 1 < d.active.size()) d.active[i] = std::move(d.active.back());
            d.active.pop_back();
            return true;
        }
        if (!timeout_ms) return false;
        if (d.woken.exchange(false)) return false;
        if (!d.bell->wait(seen, timeout_ms)) return false;
    }
}

void ExpertDisk::wake() {
    impl_->woken = true;
    impl_->bell->ring();
}

}  // namespace eng::memio
