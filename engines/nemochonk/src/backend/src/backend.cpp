// Assembles the engine: file, card, reads, threads, memory, model. See README.md for the order.
#include <windows.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <optional>
#include <unordered_set>

#include "eng/dspark/drafter.h"
#include "eng/backend/budget.h"
#include "eng/gmodel/gpu_model.h"
#include "eng/par/pool.h"
#include "eng/prof/monitor.h"
#include "access.h"
#include "text.h"

namespace eng::backend {

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

namespace {

fs::path path(eng_str s) { return fs::path(std::u8string(reinterpret_cast<const char8_t*>(s.data), s.size)); }
std::string utf8(const fs::path& p) {
    const auto s = p.u8string();
    return {reinterpret_cast<const char*>(s.data()), s.size()};
}
void must(const vk::Status& s, const char* what) {
    if (!s.ok()) throw core::Error(s.err == vk::Err::BudgetExceeded || s.err == vk::Err::OutOfDeviceMemory ? ENG_E_MEMORY : ENG_E_GPU, std::string(what) + ": " + s.msg);
}
template <class T>
T must(vk::Result<T> r, const char* what) {
    must(r.status(), what);
    return std::move(*r);
}
// Everything a part may throw becomes a core::Error with this code.
template <class F>
auto guarded(std::int32_t code, const char* what, F&& f) {
    try {
        return f();
    } catch (const core::Error&) {
        throw;
    } catch (const std::bad_alloc&) {
        throw core::Error(ENG_E_MEMORY, std::string(what) + ": not enough memory");
    } catch (const std::exception& e) {
        throw core::Error(code, std::string(what) + ": " + e.what());
    }
}

gguf::Model open_model(const eng_options& o) {
    const fs::path first = path(o.model);
    if (!o.engram.size) throw core::Error(ENG_E_FILE, "the Engram table is required: this model does not work without it");
    const fs::path engram = path(o.engram);
    std::vector<fs::path> dirs;
    for (std::size_t i = 0; i < o.search_dir_count; ++i) dirs.push_back(path(o.search_dirs[i]));
    return guarded(ENG_E_FILE, "opening the model", [&] { return gguf::Model::open(first, dirs, engram); });
}

std::string dashed(const gguf::Model& m) {
    const gguf::Value* v = m.metadata().find("general.name");
    std::string name = v ? v->as_string() : m.arch(), out;
    for (char c : name) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
        if (c == ' ' || c == '_') c = '-';
        out += c;
    }
    return out;
}

std::uint64_t fingerprint(const gguf::Model& m) {
    std::uint64_t h = 14695981039346656037ull;
    const auto add = [&](std::string_view s) { for (const char c : s) h = (h ^ static_cast<unsigned char>(c)) * 1099511628211ull; };
    add(dashed(m));
    for (const gguf::Tensor& t : m.tensors()) add(t.name), add(std::to_string(t.size));
    return h;
}

struct UsageFile {
    fs::path file;
    explicit UsageFile(const gguf::Model& m) {
        wchar_t base[MAX_PATH];
        const DWORD n = GetEnvironmentVariableW(L"LOCALAPPDATA", base, MAX_PATH);
        if (!n || n >= MAX_PATH) return;
        char name[48];
        std::snprintf(name, sizeof name, "usage-%016llx.bin", static_cast<unsigned long long>(fingerprint(m)));
        file = fs::path(base) / "KrollEngine" / name;
    }
    std::vector<std::uint8_t> load() const {
        std::vector<std::uint8_t> b;
        std::error_code e;
        const auto size = file.empty() ? 0 : fs::file_size(file, e);
        if (file.empty() || e || size > (64u << 20)) return b;
        b.resize(static_cast<std::size_t>(size));
        std::ifstream in(file, std::ios::binary);
        if (!in.read(reinterpret_cast<char*>(b.data()), static_cast<std::streamsize>(b.size()))) b.clear();
        return b;
    }
    void save(const std::vector<std::uint8_t>& b) const {   // best effort: only a speed hint
        if (file.empty()) return;
        std::error_code e;
        fs::create_directories(file.parent_path(), e);
        fs::path temporary = file;
        temporary += ".tmp";
        {
            std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
            if (!out.write(reinterpret_cast<const char*>(b.data()), static_cast<std::streamsize>(b.size()))) return;
        }
        fs::rename(temporary, file, e);
    }
};

// What real use asks of each expert, added up over the sessions. Counts only, no text.
struct CensusFile {
    fs::path file;
    std::vector<cache::Census> before;
    CensusFile(const fs::path& usage, std::size_t experts) : before(experts) {
        if (usage.empty()) return;
        file = usage;
        file.replace_filename("experts-" + usage.stem().string().substr(6) + ".csv");
        std::ifstream in(file);
        std::string line;
        std::getline(in, line);
        for (cache::Census& c : before) {
            unsigned layer = 0, expert = 0;
            unsigned long long v[4]{};
            if (!std::getline(in, line) || std::sscanf(line.c_str(), "%u,%u,%llu,%llu,%llu,%llu", &layer, &expert, v, v + 1, v + 2, v + 3) != 6) {
                std::fill(before.begin(), before.end(), cache::Census{});
                break;
            }
            c = {v[0], v[1], v[2], v[3]};
        }
    }
    void save(const std::vector<cache::Census>& now, unsigned per_layer) const {   // best effort
        if (file.empty() || now.size() != before.size()) return;
        std::string text = "layer,expert,card,ram,ssd,skipped\n";
        for (std::size_t i = 0; i < now.size(); ++i) {
            const cache::Census &a = before[i], &b = now[i];
            text += std::to_string(i / per_layer) + ',' + std::to_string(i % per_layer) + ',' + std::to_string(a.vram + b.vram) + ',' + std::to_string(a.ram + b.ram) + ',' +
                    std::to_string(a.disk + b.disk) + ',' + std::to_string(a.skipped + b.skipped) + '\n';
        }
        std::error_code e;
        fs::create_directories(file.parent_path(), e);
        fs::path temporary = file;
        temporary += ".tmp";
        {
            std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
            if (!out.write(text.data(), static_cast<std::streamsize>(text.size()))) return;
        }
        fs::rename(temporary, file, e);
    }
};

Machine machine(const vk::Device& dev) {
    Machine m;
    // Windows lowers the budget by about 515 MiB once a process uses most of the card (15315 to 14800 MiB
    // measured here), so the first figure cannot be used in full.
    constexpr std::uint64_t kBudgetDrop = 640ull << 20;
    const std::uint64_t budget = dev.budget().budget;
    m.vram_budget = budget > kBudgetDrop ? budget - kBudgetDrop : 0;
    MEMORYSTATUSEX s{};
    s.dwLength = sizeof s;
    if (GlobalMemoryStatusEx(&s)) m.ram_available = s.ullAvailPhys;
    std::unordered_set<int> cores;
    for (const par::LogicalCpu& c : par::topology()) cores.insert(c.core);
    m.physical_cores = static_cast<std::uint32_t>(cores.size());
    return m;
}

constexpr std::uint64_t kEngramRam = 256ull << 20, kStaging = 64ull << 20;

// The numbers other threads may read while a pass runs.
struct Published {
    std::uint64_t in_vram = ENG_U64_UNKNOWN, in_ram = ENG_U64_UNKNOWN, loaded = 0;
    double hit_rate = std::numeric_limits<double>::quiet_NaN(), skipped = 0;
};

struct Engine;

// The model as the generator sees it: publishes the figures and saves the learned usage.
struct Watched final : core::Model {
    Engine& e;
    explicit Watched(Engine& engine) : e(engine) {}
    std::size_t vocab() const override;
    std::int64_t context_max() const override;
    int max_batch() const override;
    std::int64_t size() const override;
    std::int64_t min_size() const override;
    void truncate(std::int64_t size) override;
    void set_mode(core::Mode mode, float max_skipped_weight) override;
    void forward(std::span<const core::Token> tokens, int rows, std::span<float> logits) override;
};

struct Engine final : core::Backend {
    gguf::Model file;
    ChatText words;
    model::Config cfg;
    UsageFile usage;
    CensusFile census;
    std::string id;
    // In the order of creation: destroyed the other way round.
    std::unique_ptr<vk::Device> device;
    std::unique_ptr<vk::Kernels> kernels;
    std::unique_ptr<gops::StreamOps> stream;
    std::unique_ptr<gops::DenseRunner> dense;
    std::unique_ptr<gattn::AttentionCore> core;
    std::unique_ptr<io::IoEngine> io;
    std::unique_ptr<par::Pool> pool;
    std::unique_ptr<memio::ExpertDisk> disk;
    std::unique_ptr<memio::ExpertGpu> gpu;
    std::unique_ptr<memio::EngramReader> engram;
    std::unique_ptr<cpuexp::CpuExperts> cpu;
    std::unique_ptr<mem::ExpertStore> store;
    std::unique_ptr<approx::Chooser> chooser;
    std::unique_ptr<gmodel::GpuModel> graph;
    std::optional<gguf::Model> draft_file;
    std::unique_ptr<dspark::Drafter> draft;       // null when absent, or when it would not fit
    std::unique_ptr<prof::Monitor> monitor;
    Watched watched{*this};

    mutable std::mutex mu;
    Published shown;                               // under mu
    std::vector<cache::Tier> tiers;
    Clock::time_point counted{}, saved = Clock::now();
    bool ready = false;

    Engine(const eng_options& o, const core::Progress& progress)
        : file(open_model(o)), words(file.metadata()), cfg(guarded(ENG_E_FILE, "model configuration", [&] { return model::Config::from_gguf(file); })), usage(file), census(usage.file, static_cast<std::size_t>(cfg.n_layers) * static_cast<std::size_t>(cfg.n_experts)), id(dashed(file)) {
        // ---- Card and budget ----
        vk::DeviceOptions d;
        d.vram_reserve = 128ull << 20;             // plan() already keeps a margin
        d.vram_cap = o.vram_limit_bytes ? o.vram_limit_bytes : 1ull << 40;
        device = must(vk::Device::create(d), "graphics card");
        Needs needs;
        gmodel::Options mo;
        mo.context_max = kLargestContext;
        needs.vram_fixed_model = gmodel::GpuModel::vram_bytes(file, mo);
        mo.context_max = kLargestContext / 2;
        needs.vram_per_token = (needs.vram_fixed_model - gmodel::GpuModel::vram_bytes(file, mo)) / (kLargestContext / 2);
        // Experts copied to the card one layer early.
        mo.ahead = 6, mo.direct_ram_bytes = ~0ull;
        constexpr std::uint64_t kDense = 3 * (8ull << 20);
        needs.vram_fixed_model += kDense + (64ull << 20);   // activation records, small buffers and rounding
        needs.ram_fixed = file.at("token_embd.weight").size + kEngramRam + kStaging + (256ull << 20);
        const dspark::Options drafting;
        if (o.draft.size && o.speculation) {
            draft_file = guarded(ENG_E_FILE, "opening the draft model", [&] { return gguf::Model::open(path(o.draft)); });
            needs.vram_draft = dspark::Drafter::vram_bytes(*draft_file, drafting), needs.ram_draft = dspark::Drafter::ram_bytes(*draft_file, drafting);
        }
        cache::Config c;
        c.layers = static_cast<std::uint16_t>(cfg.n_layers), c.experts = static_cast<std::uint16_t>(cfg.n_experts);
        for (int l = 0; l < cfg.n_layers; ++l) {
            c.expert_bytes.push_back(guarded(ENG_E_FILE, "expert tensors", [&] { return memio::expert_slot_bytes(file, l); }));
            needs.experts_total += std::uint64_t{c.expert_bytes.back()} * c.experts;
        }
        needs.vram_fixed_model += 2ull * mo.ahead * (*std::max_element(c.expert_bytes.begin(), c.expert_bytes.end()) + 1280ull);
        const Budget b = plan(machine(*device), needs, {o.vram_limit_bytes, o.ram_limit_bytes, o.context_max, o.cpu_threads});
        for (const std::string& n : b.notes) std::fprintf(stderr, "%s\n", n.c_str());
        c.policy = cache::Policy::Adaptive, c.max_open_tickets = 2;
        c.vram_bytes = b.vram_experts, c.ram_bytes = b.ram_experts;
        const std::uint64_t small = b.draft ? needs.vram_draft + needs.ram_draft : 0;
        const std::uint64_t shared = needs.vram_fixed_model, total = shared + small + b.vram_experts + b.ram_experts;
        std::uint64_t shown_bytes = 0;
        const auto report = [&](std::uint64_t base, std::uint64_t span, std::uint64_t done, std::uint64_t of) {
            const double share = of ? static_cast<double>(done) / static_cast<double>(of) : 1.0;
            shown_bytes = std::max(shown_bytes, base + static_cast<std::uint64_t>(share * static_cast<double>(span)));
            return !progress || progress(std::min(shown_bytes, total), total);
        };
        if (!report(0, 0, 0, 1)) throw core::Error(ENG_E_CANCELLED, "loading cancelled");

        const auto vram_note = [&](const char* when) {
            if (!GetEnvironmentVariableW(L"ENG_VERBOSE", nullptr, 0)) return;
            const vk::MemoryBudget v = device->budget();
            std::fprintf(stderr, "VRAM, %s: OS budget %.0f MiB, in use %.0f, allocated here %.0f; planned: shared %.0f, experts %.0f\n", when, v.budget / 1048576.0, v.usage / 1048576.0, v.ours / 1048576.0,
                         shared / 1048576.0, b.vram_experts / 1048576.0);
        };
        vram_note("planned");
        // ---- Parts ----
        kernels = must(vk::Kernels::create(*device), "shaders");
        gops::Shape shape{static_cast<std::uint32_t>(cfg.dim), static_cast<std::uint32_t>(cfg.hc), static_cast<std::uint32_t>(cfg.n_experts), static_cast<std::uint32_t>(cfg.sinkhorn_iters), cfg.norm_eps, cfg.hc_eps};
        stream = must(gops::StreamOps::create(*kernels, shape), "shaders");
        dense = must(gops::DenseRunner::create(*kernels, {40, kDense / 3, 3}), "shaders");
        core = must(gattn::AttentionCore::create(*kernels), "shaders");
        guarded(ENG_E_INTERNAL, "engine parts", [&] {
            io = std::make_unique<io::IoEngine>();
            par::Config pc;
            pc.threads = static_cast<int>(b.threads);
            pool = std::make_unique<par::Pool>(pc);
        });
        guarded(ENG_E_FILE, "expert files", [&] { disk = std::make_unique<memio::ExpertDisk>(*io, file); });
        guarded(ENG_E_MEMORY, "expert memory", [&] { gpu = std::make_unique<memio::ExpertGpu>(*device, c, kStaging); });
        guarded(ENG_E_FILE, "Engram table", [&] { engram = std::make_unique<memio::EngramReader>(*io, file, kEngramRam); });
        guarded(ENG_E_MEMORY, "CPU experts", [&] {
            cpu = std::make_unique<cpuexp::CpuExperts>(*pool, cpuexp::Shape{static_cast<std::uint32_t>(cfg.dim), static_cast<std::uint32_t>(cfg.ffn_dim), 48, 10.0f});
        });
        guarded(ENG_E_MEMORY, "expert memory", [&] {
            mem::Config mc;
            mc.cache = c;
            store = std::make_unique<mem::ExpertStore>(mc, *disk, *gpu);
        });
        approx::Config ac;
        ac.active = static_cast<std::uint8_t>(cfg.n_active), ac.route_scale = cfg.route_scale;
        chooser = std::make_unique<approx::Chooser>(ac);

        vram_note("parts created");
        // ---- Loading ----
        mo.context_max = b.context;
        graph = std::make_unique<gmodel::GpuModel>(gmodel::Parts{*device, *kernels, *stream, *dense, *core, file, *io, *store, *gpu, *cpu, *engram, *chooser}, mo,
                                                   [&](std::uint64_t done, std::uint64_t of) { return report(0, shared, done, of); });
        if (b.draft) {
            draft = std::make_unique<dspark::Drafter>(*device, *kernels, *stream, *dense, *core, *io, *pool, *draft_file, *graph, drafting,
                                                      [&](std::uint64_t done, std::uint64_t of) { return report(shared, small, done, of); });
            draft->set_floor(0.25f);
            draft->set_skip(0.33f);
            graph->set_listener(draft.get());
        }
        const auto learned = usage.load();
        if (!learned.empty()) (void)store->load_usage(learned);
        bool cancelled = false;
        guarded(ENG_E_FILE, "loading the experts", [&] {
            store->warm_up([&](std::uint64_t done, std::uint64_t of) { return !(cancelled = !report(shared + small, total - shared - small, done, of)); });
        });
        if (cancelled || !report(total, 0, 1, 1)) throw core::Error(ENG_E_CANCELLED, "loading cancelled");
        vram_note("loaded");
        tiers.resize(c.experts);
        ready = true;
        publish(true);

        const std::string card = device->info().name;
        for (const prof::Adapter& a : prof::adapters())
            if (!monitor && (a.name == card || a.name.find(card) != std::string::npos || card.find(a.name) != std::string::npos)) monitor = std::make_unique<prof::Monitor>(a.luid);
    }
    ~Engine() override {
        if (graph) graph->set_listener(nullptr);
        if (ready) save_usage();
    }

    void save_usage() {
        try { usage.save(store->save_usage()), census.save(store->census(), static_cast<unsigned>(cfg.n_experts)); } catch (const std::exception&) {}
    }
    void publish(bool places) {
        const cache::Stats s = store->cache_stats();
        const mem::Timing t = store->timing();
        std::uint64_t vram = 0, ram = 0;
        if (places)
            for (int l = 0; l < cfg.n_layers; ++l) {
                store->tiers(static_cast<std::uint16_t>(l), tiers);
                for (const cache::Tier x : tiers) vram += x == cache::Tier::Vram, ram += x == cache::Tier::Ram;
            }
        const approx::Stats a = chooser->stats();
        std::lock_guard lock(mu);
        if (a.positions) shown.skipped = a.skipped_weight / static_cast<double>(a.positions);
        if (places) shown.in_vram = vram, shown.in_ram = ram;
        shown.loaded = t.demand_reads + t.prefetch_reads;
        const std::uint64_t asked = s.vram_hits + s.ram_hits + s.misses + s.skipped;
        if (asked) shown.hit_rate = static_cast<double>(s.vram_hits + s.ram_hits) / static_cast<double>(asked);
    }
    void after_pass() {
        const auto now = Clock::now();
        const bool places = now - counted > std::chrono::milliseconds(500);
        if (places) counted = now;
        publish(places);
        if (now - saved > std::chrono::minutes(2)) saved = now, save_usage();
    }

    core::Model& model() override { return watched; }
    core::Drafter* drafter() override { return draft.get(); }
    const core::Text& text() const override { return words; }
    std::string model_id() const override { return id; }
    void fill_metrics(eng_metrics& m) const override {
        {
            std::lock_guard lock(mu);
            m.experts_vram = shown.in_vram, m.experts_ram = shown.in_ram, m.experts_loaded_from_ssd = shown.loaded;
            m.cache_hit_rate = shown.hit_rate, m.skipped_weight = shown.skipped;
        }
        if (!monitor) return;
        const prof::Sample s = monitor->latest();
        if (s.cpu_percent) m.cpu_percent = *s.cpu_percent;
        if (s.gpu_percent) m.gpu_percent = *s.gpu_percent;
        if (s.vram_used) m.vram_used = *s.vram_used;
        if (s.vram_total) m.vram_total = *s.vram_total;
        if (s.ram_used) m.ram_used = *s.ram_used;
        if (s.ram_total) m.ram_total = *s.ram_total;
        if (s.process_read_bytes_per_s) m.ssd_read_bytes_per_s = *s.process_read_bytes_per_s;
    }
};

std::size_t Watched::vocab() const { return e.graph->vocab(); }
std::int64_t Watched::context_max() const { return e.graph->context_max(); }
int Watched::max_batch() const { return e.graph->max_batch(); }
std::int64_t Watched::size() const { return e.graph->size(); }
std::int64_t Watched::min_size() const { return e.graph->min_size(); }
void Watched::truncate(std::int64_t size) { e.graph->truncate(size); }
void Watched::set_mode(core::Mode mode, float w) { e.graph->set_mode(mode, w); }
void Watched::forward(std::span<const core::Token> tokens, int rows, std::span<float> logits) {
    e.graph->forward(tokens, rows, logits);
    e.after_pass();
}

}  // namespace

void tune(core::Backend& b, float gap, bool renormalise, float ram_skip) {
    Engine& e = static_cast<Engine&>(b);
    e.store->set_ram_skip(ram_skip);
    approx::Config c;
    c.active = static_cast<std::uint8_t>(e.cfg.n_active), c.route_scale = e.cfg.route_scale;
    c.max_score_gap = gap, c.renormalise = renormalise;
    e.chooser->set_config(c);
    e.chooser->reset_stats();
}
approx::Stats approx_stats(core::Backend& b) { return static_cast<Engine&>(b).chooser->stats(); }
const tok::Tokenizer& tokenizer(core::Backend& b) { return static_cast<Engine&>(b).words.tokenizer(); }

}  // namespace eng::backend

std::unique_ptr<eng::core::Backend> eng::core::make_backend(const eng_options& options, const Progress& progress) {
    return std::make_unique<eng::backend::Engine>(options, progress);
}
