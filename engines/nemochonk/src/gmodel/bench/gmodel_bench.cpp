// Speed of a real generation, and where the time goes. Greedy, one token per pass.
//   gmodel_bench <first shard> <engram file> [--vram-gb x] [--ram-gb x] [--context n] [--new n]
//                [--skip share] [--gap score] [--parts] <prompt, or @UTF-8 file>
// Also counts the different experts a reading pass of 8, 64, 256 or 512 tokens needs.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <set>

#include "../src/access.h"
#include "eng/tok/tokenizer.h"
#include "../tools/rig.h"

using namespace eng;
using namespace eng::gmodel;
using Clock = std::chrono::steady_clock;

namespace {
double since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

struct Meter {
    Rig& rig;
    Clock::time_point start = Clock::now();
    explicit Meter(Rig& r) : rig(r) {
        rig.model->reset_timing();
        rig.store.reset_stats();
        rig.chooser.reset_stats();
    }
    void print(const char* what) const {
        const double s = since(start);
        const Timing t = rig.model->timing();
        const auto c = rig.store.cache_stats();
        const auto m = rig.store.timing();
        const double n = static_cast<double>(std::max<std::uint64_t>(t.passes, 1)), pairs = static_cast<double>(std::max<std::uint64_t>(c.selections, 1));
        std::printf("%s: %llu tokens in %llu passes, %.2f s, %.2f tokens/s\n", what, static_cast<unsigned long long>(t.positions), static_cast<unsigned long long>(t.passes), s, static_cast<double>(t.positions) / s);
        std::printf("  ms per pass: total %.1f = router %.1f, disk %.1f, CPU experts %.1f, logits %.1f, recording %.1f, store %.1f, GPU tickets %.1f; %.0f submissions\n", t.total / n, t.wait_route / n,
                    t.wait_disk / n, t.wait_cpu_experts / n, t.wait_logits / n, t.record / n, m.bookkeeping_ms / n, m.ticket_wait_ms / n, static_cast<double>(t.submissions) / n);
        std::printf("  experts: %.1f %% VRAM, %.1f %% RAM, %.1f %% SSD, %.1f %% skipped (%.1f %% of the weight), %.1f reads per pass; %.0f MB prefetched, %.0f MB moved to VRAM per pass\n", 100 * static_cast<double>(c.vram_hits) / pairs,
                    100 * static_cast<double>(c.ram_hits) / pairs, 100 * static_cast<double>(c.misses) / pairs, 100 * static_cast<double>(c.skipped) / pairs,
                    100 * c.skipped_weight / std::max(c.selected_weight, 1e-9), static_cast<double>(m.demand_reads) / n, static_cast<double>(c.prefetch_bytes) / 1e6 / n, static_cast<double>(c.promoted_bytes) / 1e6 / n);
    }
};

int run(int argc, char** argv) {
    const vkt::Args args(argc, argv);
    if (args.rest.size() < 3) {
        std::fprintf(stderr, "usage: gmodel_bench <first shard> <engram file> [options] <prompt>\n");
        return 2;
    }
    const auto file = gguf::Model::open(args.rest[0], {}, std::filesystem::path(args.rest[1]));
    const tok::Tokenizer tokenizer(file.metadata());
    std::vector<std::int32_t> prompt = {tokenizer.bos()};
    std::string text = args.rest.back();
    if (text.starts_with('@')) {
        std::ifstream in(text.substr(1), std::ios::binary);
        if (!in) throw std::runtime_error("cannot read " + text.substr(1));
        text.assign(std::istreambuf_iterator<char>(in), {});
    }
    for (std::int32_t t : tokenizer.encode(text, false)) prompt.push_back(t);
    if (args.has("--tokens")) prompt.resize(std::min(prompt.size(), static_cast<std::size_t>(std::stoul(args.value("--tokens")))));
    const int fresh = std::stoi(args.value("--new", "48"));

    vk::DeviceOptions device;
    device.vram_cap = 15500ull << 20;
    auto dev = vkt::must(vk::Device::create(device), "device");
    RigOptions o;
    o.vram_experts = static_cast<std::uint64_t>(std::stod(args.value("--vram-gb", "7.5")) * 1e9);
    o.ram_experts = static_cast<std::uint64_t>(std::stod(args.value("--ram-gb", "36")) * 1e9);
    o.model.context_max = static_cast<std::uint32_t>(std::stoul(args.value("--context", "32768")));
    o.threads = std::stoi(args.value("--threads", "0"));
    o.half_life = std::stod(args.value("--half-life", "0"));
    o.chooser.max_score_gap = std::stof(args.value("--gap", "0"));
    std::printf("GpuModel needs %.2f GB of VRAM besides the experts\n", static_cast<double>(GpuModel::vram_bytes(file, o.model)) / 1e9);
    auto t = Clock::now();
    Rig rig(*dev, file, o);
    std::printf("shared weights loaded in %.1f s\n", since(t));
    t = Clock::now();
    rig.store.warm_up();
    const auto b = dev->budget();
    std::printf("experts loaded in %.1f s: %.2f GB in VRAM, %.2f GB in RAM; VRAM used %.2f of %.2f GB\n", since(t), static_cast<double>(rig.gpu.vram_bytes()) / 1e9, static_cast<double>(rig.store.ram_reserved_bytes()) / 1e9,
                static_cast<double>(b.usage) / 1e9, static_cast<double>(b.budget) / 1e9);

    GpuModel& m = *rig.model;
    const std::size_t vocab = m.vocab();
    std::vector<float> logits(vocab);
    const auto generate = [&](const char* name) {
        m.truncate(0);
        std::printf("\n== %s\n", name);
        {
            const Meter meter(rig);
            for (std::size_t at = 0; at < prompt.size(); at += 8) {
                const std::size_t n = std::min<std::size_t>(8, prompt.size() - at);
                const bool last = at + n == prompt.size();
                m.forward({&prompt[at], n}, last, last ? std::span<float>(logits) : std::span<float>());
            }
            meter.print("prompt");
        }
        std::vector<std::int32_t> out;
        const Meter meter(rig);
        for (int i = 0; i < fresh; ++i) {
            const auto next = static_cast<std::int32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
            out.push_back(next);
            if (next == tokenizer.eos()) break;
            m.forward({&next, 1}, 1, logits);
        }
        meter.print("generation");
        std::printf("  text: %s\n", tokenizer.decode(out).c_str());
    };
    std::set<std::uint64_t> needed;
    std::size_t reading = 0;
    Access::set_applied(m, [&](const Applied& a) { needed.insert(std::uint64_t{reading} << 32 | static_cast<std::uint64_t>(a.layer) << 16 | a.expert); });
    m.truncate(0);
    {
        const Meter meter(rig);
        for (std::size_t at = 0; at < prompt.size(); at += 8, ++reading) m.forward({&prompt[at], std::min<std::size_t>(8, prompt.size() - at)}, 0, {});
        std::printf("\n== reading only\n");
        meter.print("prompt");
    }
    Access::set_applied(m, {});
    for (const std::size_t size : {8u, 64u, 256u, 512u}) {
        std::set<std::uint64_t> pass;
        for (const std::uint64_t k : needed)
            if ((k >> 32) < prompt.size() / size * size / 8) pass.insert((k >> 32) / (size / 8) << 32 | (k & 0xffffffffu));
        const std::size_t read = prompt.size() / size * size;
        if (read) std::printf("  passes of %3zu tokens: %.0f different experts per pass, %.1f per token\n", size, static_cast<double>(pass.size()) * static_cast<double>(size) / static_cast<double>(read), static_cast<double>(pass.size()) / static_cast<double>(read));
    }
    generate("exact, first time");
    generate("exact, same text again (experts already in memory)");
    m.set_mode(core::Mode::Approx, std::stof(args.value("--skip", "0.35")));
    rig.store.set_ram_skip(std::stof(args.value("--ram-skip", "0")));
    generate("approximate");
    if (args.has("--parts")) {
        Access::measure_parts(m, true);
        generate("approximate, GPU parts measured (slower)");
        const auto p = Access::parts(m);
        const double n = static_cast<double>(m.timing().passes);
        const char* names[] = {"experts", "Engram", "attention", "router", "shared expert", "output"};
        for (int i = 0; i < Access::kParts; ++i) std::printf("  %-14s %.2f ms per pass\n", names[i], p[static_cast<std::size_t>(i)] / n);
        Access::measure_parts(m, false);
        dev->profile(true);
        generate("approximate, every shader timed (slower)");
        double all = 0;
        for (const auto& s : dev->profile()) {
            all += s.ms;
            std::printf("  %8.3f ms %6.1f times %7.1f us  %s\n", s.ms / n, static_cast<double>(s.count) / n, 1e3 * s.ms / static_cast<double>(s.count), s.name.c_str());
        }
        std::printf("  %8.3f ms per pass in all\n", all / n);
        dev->profile(false);
    }
    return 0;
}
}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    try { return run(argc, argv); }
    catch (const std::exception& e) { std::printf("FATAL %s\n", e.what()); return 1; }
}
