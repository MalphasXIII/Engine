// Records which experts real answers ask for, to compare placements offline.
//   gmodel_trace <first shard> <engram file> <output folder> [--new n] [--vram-gb x] [--ram-gb x] <question file>...
// One ERT1 trace (src/cache/README.md) and one text per question. Exact mode, so that every chosen expert is
// seen. Temperature 1. The question is read in passes of 8 tokens, the answer written one token per pass.
#include <algorithm>
#include <cmath>
#include <fstream>
#include <random>

#include "../src/access.h"
#include "eng/cache/trace.h"
#include "eng/tok/chat.h"
#include "eng/tok/tokenizer.h"
#include "rig.h"

using namespace eng;
using namespace eng::gmodel;

namespace {
int run(int argc, char** argv) {
    const vkt::Args args(argc, argv);
    std::vector<std::string> files;
    for (std::size_t i = 0; i < args.rest.size(); ++i)
        if (args.rest[i].starts_with("--")) ++i; else files.push_back(args.rest[i]);
    if (files.size() < 4) return std::fprintf(stderr, "usage: gmodel_trace <first shard> <engram file> <output folder> [options] <question file>...\n"), 2;
    const auto file = gguf::Model::open(files[0], {}, std::filesystem::path(files[1]));
    const tok::Tokenizer tokenizer(file.metadata());
    const std::filesystem::path folder = files[2];
    std::filesystem::create_directories(folder);
    const std::size_t fresh = std::stoul(args.value("--new", "300"));

    vk::DeviceOptions device;
    device.vram_cap = 15500ull << 20;
    auto dev = vkt::must(vk::Device::create(device), "device");
    RigOptions o;
    o.vram_experts = static_cast<std::uint64_t>(std::stod(args.value("--vram-gb", "7.2")) * 1e9);
    o.ram_experts = static_cast<std::uint64_t>(std::stod(args.value("--ram-gb", "36")) * 1e9);
    o.model.context_max = 32768;
    Rig rig(*dev, file, o);
    rig.store.warm_up();
    GpuModel& m = *rig.model;
    {
        std::ofstream sizes(folder / "sizes.txt");
        for (int l = 0; l < rig.cfg.n_layers; ++l) sizes << memio::expert_slot_bytes(file, l) << '\n';
    }
    cache::Trace trace;
    std::uint32_t pass = 0, width = 0;
    Access::set_applied(m, [&](const Applied& a) {
        // Experts computed by the processor may be reported after the next layer has started.
        auto r = trace.records.rbegin();
        while (r != trace.records.rend() && r->pass == pass && r->layer != a.layer) ++r;
        if (r == trace.records.rend() || r->pass != pass) {
            trace.records.push_back({pass, static_cast<std::uint16_t>(a.layer), static_cast<std::uint16_t>(width), {}});
            r = trace.records.rbegin();
        }
        for (std::uint8_t p = 0; p < 8; ++p)
            if (a.mask >> p & 1) r->selections.push_back({a.expert, p, a.weight[p]});
    });
    std::vector<float> logits(m.vocab());
    std::mt19937_64 random(7);
    for (std::size_t f = 3; f < files.size(); ++f) {
        std::ifstream in(files[f], std::ios::binary);
        if (!in) throw std::runtime_error("cannot read " + files[f]);
        tok::Message question;
        question.role = tok::Role::User;
        question.content.assign(std::istreambuf_iterator<char>(in), {});
        tok::ChatOptions chat;
        chat.thinking = false, chat.add_bos = false;
        const auto prompt = tok::tokenize(tokenizer, tok::render_chat({&question, 1}, chat));
        trace = {static_cast<std::uint32_t>(rig.cfg.n_layers), static_cast<std::uint32_t>(rig.cfg.n_experts), static_cast<std::uint32_t>(rig.cfg.n_active), {}};
        pass = 0;
        m.truncate(0);
        for (std::size_t at = 0; at < prompt.size(); at += 8, ++pass) {
            width = static_cast<std::uint32_t>(std::min<std::size_t>(8, prompt.size() - at));
            const bool last = at + width == prompt.size();
            m.forward({&prompt[at], width}, last, last ? std::span<float>(logits) : std::span<float>());
        }
        width = 1;
        std::vector<std::int32_t> out;
        while (out.size() < fresh) {
            const float top = *std::max_element(logits.begin(), logits.end());
            double sum = 0;
            for (const float v : logits) sum += std::exp(static_cast<double>(v - top));
            double at = std::uniform_real_distribution<double>(0, sum)(random);
            std::int32_t next = 0;
            for (std::size_t i = 0; i < logits.size(); ++i)
                if ((at -= std::exp(static_cast<double>(logits[i] - top))) <= 0) { next = static_cast<std::int32_t>(i); break; }
            if (next == tokenizer.eos()) break;
            out.push_back(next);
            m.forward({&next, 1}, 1, logits);
            ++pass;
        }
        const std::string name = std::filesystem::path(files[f]).stem().string();
        for (auto& r : trace.records)
            std::sort(r.selections.begin(), r.selections.end(), [](const auto& a, const auto& b) { return a.position == b.position ? a.expert < b.expert : a.position < b.position; });
        cache::write_trace(folder / (name + ".ert1"), trace);
        std::ofstream(folder / (name + ".answer.txt"), std::ios::binary) << tokenizer.decode(out);
        std::printf("%s: %zu tokens read, %zu written, %zu records\n", name.c_str(), prompt.size(), out.size(), trace.records.size());
    }
    return 0;
}
}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    try { return run(argc, argv); }
    catch (const std::exception& e) { std::printf("FATAL %s\n", e.what()); return 1; }
}
