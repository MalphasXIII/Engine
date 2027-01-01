#include "eng/gmodel/gpu_model.h"

#include "foresight.h"
#include "vk/keep_awake.h"
#include <immintrin.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "access.h"
#include "eng/cpuexp/prepared.h"
#include "eng/prof/timeline.h"
#include "weights.h"

namespace eng::gmodel {

namespace {

using Clock = std::chrono::steady_clock;
constexpr std::uint32_t kBatch = vk::kMaxBatch, kUses = 48;
constexpr std::size_t kCmds = 8;

double ms(Clock::time_point from) { return std::chrono::duration<double, std::milli>(Clock::now() - from).count(); }

[[noreturn]] void fail(std::int32_t code, const std::string& m) { throw core::Error(code, m); }
void must(const vk::Status& s, const char* what) {
    if (!s.ok()) fail(ENG_E_GPU, std::string(what) + ": " + s.msg);
}
template <class T>
T must(vk::Result<T> r, const char* what) {
    must(r.status(), what);
    return std::move(*r);
}

// Byte offsets of the arrays that live in VRAM during a pass.
struct Scratch {
    std::uint64_t stream, pre[2], post, comb, x, y, logits, top, sg, su, shared, inputs, hidden, engram, last, out, bytes;
    explicit Scratch(const model::Config& c) {
        std::uint64_t at = 0;
        const auto take = [&](std::uint64_t floats) {
            const std::uint64_t r = at;
            at += (kBatch * floats * 4 + 255) / 256 * 256;
            return r;
        };
        const std::uint64_t dim = static_cast<std::uint64_t>(c.dim), hc = static_cast<std::uint64_t>(c.hc), ffn = static_cast<std::uint64_t>(c.ffn_dim);
        stream = take(hc * dim), pre[0] = take(hc), pre[1] = take(hc), post = take(hc), comb = take(hc * hc);
        x = take(dim), y = take(dim), logits = take(static_cast<std::uint64_t>(c.n_experts)), top = take(gops::kRouteTop * 3);
        sg = take(ffn), su = take(ffn), shared = take(dim);
        inputs = take(3 * dim), hidden = take(3 * dim);
        engram = take((hc + 1) * dim), last = take(dim), out = take(static_cast<std::uint64_t>(c.vocab));
        bytes = at;
    }
};

struct Names {
    prof::NameId pass = prof::name("pass"), record = prof::name("record layer"), wait_route = prof::name("wait for the router"),
                 experts = prof::name("choose and place experts"), wait_disk = prof::name("wait for the disk"), cpu = prof::name("finish CPU experts"),
                 wait_logits = prof::name("wait for the logits");
};

}  // namespace

struct GpuModel::Impl {
    Parts p;
    Options opt;
    model::Config cfg;
    Scratch at;
    Weights w;
    std::unique_ptr<gattn::Attention> att;
    std::unique_ptr<vk::ExpertRunner> runner;
    std::unique_ptr<vk::KeepAwake> awake;
    vk::Buffer scratch;
    // CPU writes, GPU reads. Every array is written once per pass, or once per layer after the previous
    // use is over: embeddings, Engram rows of each Engram layer, contribution of the CPU experts, injection.
    vk::Buffer up;
    std::uint64_t up_engram = 0, up_cpu = 0, up_inject = 0;
    vk::Buffer down;                               // top candidates, expert inputs, then logits
    std::uint64_t down_x = 0, down_logits = 0;

    struct Load { double units = 0, mb = 0; int layer = -1; };
    struct Frame {
        vk::Cmd cmd;
        vk::Ticket ticket;
        Load load;                                 // experts timed by the last two stamps
        std::uint32_t stamps = 0;
        std::array<Access::Part, vk::Cmd::kTimestamps> part{};
    };
    std::array<Frame, kCmds> frames;
    std::size_t frame = 0;

    core::Mode mode = core::Mode::Exact;
    std::vector<core::Token> history;
    bool broken = false;
    PassListener* listener = nullptr;
    gattn::Tap tap;
    Access::Inject inject;
    std::function<void(const Applied&)> applied;
    bool stamping = false;
    std::array<double, Access::kParts> part_ms{};
    Timing time;
    Names names;

    // The layer being computed.
    bool store_open = false, cpu_running = false;
    mem::Fence slots_read = 0;                     // submission that reads the slots of the open layer
    std::vector<vk::ExpertUse> uses;               // in VRAM, not recorded yet
    bool cpu_used = false;
    int cpu_layer = 0;
    std::vector<cache::Tier> tiers;
    std::vector<cache::Selection> chosen;
    static constexpr std::uint64_t kGuess = kBatch * sizeof(gops::RouteEntry) * gops::kRouteTop;
    std::uint64_t down_guess = 0;                  // [8][kRouteTop]: the next layer's router, one layer early
    // Landing area: two groups of `ahead` slots, for even and odd layers. The group of layer l is written
    // during layer l - 1, once the experts of layer l - 2 have been computed.
    struct Landing {
        vk::Cmd cmd;
        vk::Ticket copy;
        int layer = -1;
        std::uint16_t expert = 0;
        const std::byte* source = nullptr;
        std::uint32_t generation = 0;
        mem::Layout to;
        Clock::time_point due;                     // when the copy should be finished
    };
    vk::Buffer landing;
    std::uint64_t landing_stride = 0;
    std::vector<Landing> landings;
    vk::Ticket landing_wait;                       // for the submission that reads `uses`
    Clock::time_point link_free{};
    double link_rate = 6.4;                        // bytes per nanosecond, learned
    std::vector<float> weight_of;                  // [experts][8]
    std::vector<cpuexp::Job> jobs;
    std::vector<float> cpu_out;                    // [8][dim]
    // Expert RAM the card can read. Released before the store frees it: the store outlives the model.
    struct Window { const std::byte *begin, *end; vk::Buffer buffer; };
    std::vector<Window> windows;
    struct Movable { vk::ExpertUse use; double cpu_ms = 0, units = 0, mb = 0; };
    // Learned: processor time over the estimate, card time per unit of work and per megabyte read in place.
    double cpu_scale = 1, unit_ms = 0.04, mb_ms = 0.18, layer_ms = 4.5;
    double direct_mb = 0, cpu_estimate = 0;        // of the experts being prepared
    int probe = 0;
    std::array<double, 64> cpu_took{};             // last pass, by layer
    Clock::time_point cpu_started{}, layer_started{};
    static double units(int positions) { return 1 + 0.3 * (positions - 1); }
    void learn_card(const Load& x, double took) {
        // One step towards the plane through this measurement (normalised least mean squares).
        const double scaled = x.mb / 4, wrong = took - (unit_ms * x.units + mb_ms * x.mb), step = 0.05 * wrong / (x.units * x.units + scaled * scaled + 1);
        unit_ms = std::clamp(unit_ms + step * x.units, 0.005, 0.5);
        if (x.mb > 0) mb_ms = std::clamp(mb_ms + step * scaled / 4, 0.1, 2.0);
        time.layer_card[static_cast<std::size_t>(x.layer)] += static_cast<float>(took);
        const double cpu = cpu_took[static_cast<std::size_t>(x.layer)];
        (cpu > took ? time.card_idle : time.cpu_idle) += std::abs(cpu - took);
    }
    std::vector<Movable> movable;                  // one per job; use.gate == 0: only the processor can
    std::vector<std::uint64_t> rows;               // [engram layers][8][columns]

    Impl(const Parts& parts, const Options& o, const core::Progress& progress)
        : p(parts), opt(o), cfg(config(parts.file)), at(cfg), w(parts.device, parts.io, parts.file, cfg, progress) {
        for (int l = 0; l < cfg.n_layers; ++l)
            if (cfg.clamp_expert[l] != 10.0f) fail(ENG_E_FILE, "layer " + std::to_string(l) + ": only an expert clamp of 10 is supported");
        gattn::Options ao;
        ao.context_max = opt.context_max, ao.act = opt.exact_act;
        att = must(gattn::Attention::create(p.kernels, p.stream, p.dense, p.core, cfg, w.attention, ao), "attention");
        const auto dim = static_cast<std::uint32_t>(cfg.dim), ffn = static_cast<std::uint32_t>(cfg.ffn_dim);
        runner = must(vk::ExpertRunner::create(p.kernels, {dim, ffn, kUses, kUses}), "expert runner");
        scratch = must(p.device.buffer(at.bytes, vk::Memory::Device, "pass scratch"), "pass scratch");

        const std::uint64_t vec = kBatch * 4ull * dim, engram = kBatch * 4ull * static_cast<std::uint64_t>(cfg.engram.columns()) * static_cast<std::uint64_t>(cfg.engram.head_dim);
        up_engram = vec;
        up_cpu = up_engram + engram * cfg.engram.layers.size();
        up_inject = up_cpu + vec;
        up = must(p.device.buffer(up_inject + vec * static_cast<std::uint64_t>(cfg.hc) + kBatch * 4ull * static_cast<std::uint64_t>(cfg.hc), vk::Memory::Upload, "pass inputs"), "pass inputs");
        down_x = kBatch * sizeof(gops::RouteEntry) * gops::kRouteTop;
        down_logits = down_x + vec;
        down_guess = down_logits + kBatch * 4ull * static_cast<std::uint64_t>(cfg.vocab);
        down = must(p.device.buffer(down_guess + kGuess, vk::Memory::Readback, "pass results"), "pass results");
        if (opt.keep_awake) awake = must(vk::KeepAwake::create(p.device), "keep awake");
        for (Frame& f : frames) f.cmd = must(p.device.cmd(0), "command buffer");

        tiers.resize(static_cast<std::size_t>(cfg.n_experts));
        weight_of.resize(tiers.size() * kBatch);
        cpu_out.resize(static_cast<std::size_t>(kBatch) * dim);
        rows.resize(cfg.engram.layers.size() * kBatch * static_cast<std::size_t>(cfg.engram.columns()));
        uses.reserve(kUses), jobs.reserve(kUses), chosen.reserve(kUses);
        history.reserve(opt.context_max);
        part_types();
        compile();
        open_windows();
        open_landing();
        if (opt.prepared_bytes >= cpuexp::Prepared::expert_bytes(dim, ffn) && cpuexp::Prepared::supported())
            prepared = std::make_unique<cpuexp::Prepared>(cpuexp::Prepared::Config{dim, ffn, cfg.n_layers, cfg.n_experts, opt.prepared_bytes});
    }

    static model::Config config(const gguf::Model& file) {
        try {
            return model::Config::from_gguf(file);
        } catch (const std::exception& e) {
            fail(ENG_E_FILE, e.what());
        }
    }

    // Weight types of the experts for the processor, checked against its kernels once.
    std::vector<std::array<quant::Type, 3>> cpu_types;
    void part_types() {
        for (const LayerParts& y : w.layers) {
            const auto q = [](vk::WType t) { return static_cast<quant::Type>(static_cast<std::uint32_t>(t)); };
            cpu_types.push_back({q(y.expert_gate), q(y.expert_up), q(y.expert_down)});
        }
    }

    // The driver compiles a pipeline in up to a tenth of a second: all of them now, none during a prompt.
    void compile() {
        const auto product = [&](vk::WType t, vk::Act a) {
            if (t == vk::WType::BF16) a = vk::Act::F32;
            for (std::uint32_t b = 1; b <= kBatch; ++b) must(p.kernels.matvec_pipeline({t, a, b, 64, false}).status(), "shaders");
        };
        const auto shared = [&](const gops::Matrix& m) {
            if (m.rows) product(m.type, opt.exact_act), product(m.type, opt.fast_act);
        };
        for (std::size_t l = 0; l < w.layers.size(); ++l) {
            const LayerParts& y = w.layers[l];
            const gattn::LayerWeights& a = w.attention[l];
            for (const gops::Matrix* m : {&y.engram_kv, &y.gate, &y.shared_gate, &y.shared_up, &y.shared_down, &a.q_a, &a.q_b, &a.kv, &a.o_a, &a.o_b, &a.comp_kv, &a.comp_gate,
                                          &a.index_k, &a.index_q, &a.index_weight})
                shared(*m);
            for (std::uint32_t b = 1; b <= kBatch; ++b) must(p.kernels.hidden_pipeline(y.expert_gate, y.expert_up, opt.expert_act, b).status(), "shaders");
            product(y.expert_down, opt.expert_act);
        }
        shared(w.head);
    }

    void open_windows() {
        const auto blocks = p.store.ram_blocks();
        std::uint64_t all = 0;
        for (const auto& b : blocks) all += b.bytes;
        if (!opt.direct_ram_bytes || !all) return;
        // The driver may refuse part of it (40 GB of 64 were accepted on the target machine). Every size class gets the same
        // share: a layer without any would leave all its RAM experts to the processor.
        const double share = std::min(1.0, static_cast<double>(opt.direct_ram_bytes) / static_cast<double>(all));
        for (const mem::ExpertStore::RamBlock& b : blocks) {
            const std::uint64_t most = std::min<std::uint64_t>({p.device.info().max_buffer, p.device.info().max_allocation, 1ull << 30}) / b.slot_bytes * b.slot_bytes;
            const std::uint64_t wanted = static_cast<std::uint64_t>(share * static_cast<double>(b.bytes / b.slot_bytes)) * b.slot_bytes;
            for (std::uint64_t from = 0; most && from < wanted;) {
                const std::uint64_t size = std::min(most, wanted - from);
                auto r = p.device.import_host(b.data + from, size);
                if (!r.ok()) return;
                windows.push_back({b.data + from, b.data + from + size, std::move(*r)});
                from += size;
            }
        }
    }
    void open_landing() {
        if (!opt.ahead || windows.empty()) return;
        for (const mem::ExpertStore::RamBlock& b : p.store.ram_blocks()) landing_stride = std::max(landing_stride, b.slot_bytes + 1024);
        landing_stride = (landing_stride + 255) / 256 * 256;
        landing = must(p.device.buffer(2 * opt.ahead * landing_stride, vk::Memory::Device, "landing area"), "landing area");
        landings.resize(std::size_t{2} * opt.ahead);
        for (Landing& a : landings) a.cmd = must(p.device.cmd(p.device.transfer_queue()), "command buffer");
    }
    std::uint64_t card_address(const std::byte* q) const {
        for (const Window& v : windows)
            if (q >= v.begin && q < v.end) return v.buffer.address() + static_cast<std::uint64_t>(q - v.begin);
        return 0;
    }

    // ---- Submissions ----

    std::uint64_t s(std::uint64_t offset) const { return scratch.address() + offset; }

    void collect(Frame& f) {
        if (f.load.layer >= 0) {
            const std::uint32_t slot = vk::Cmd::kTimestamps - 2;
            if (auto t = f.cmd.seconds(slot, slot + 1); t.ok()) learn_card(f.load, *t * 1e3);
            f.load.layer = -1;
        }
        for (std::uint32_t i = 1; i < f.stamps; ++i)
            if (auto t = f.cmd.seconds(i - 1, i); t.ok()) part_ms[f.part[i]] += *t * 1e3;
        f.stamps = 0;
    }
    vk::Cmd& open() {
        frame = (frame + 1) % kCmds;
        Frame& f = frames[frame];
        if (f.ticket.value) must(p.device.wait(f.ticket, 60'000'000'000ull), "waiting for the GPU");
        f.ticket = {};
        collect(f);
        must(f.cmd.begin(), "command buffer");
        if (stamping) f.cmd.timestamp(f.stamps++);
        return f.cmd;
    }
    void stamp(vk::Cmd& c, Access::Part part) {
        if (!stamping) return;
        Frame& f = frames[frame];
        f.part[f.stamps] = part;
        c.timestamp(f.stamps++);
    }
    vk::Ticket submit(vk::Cmd& c, bool reads_slots) {
        if (awake && opt.keep_awake) awake->tick();
        must(c.end(), "command buffer");
        const vk::Ticket copies = p.gpu.visible();
        const bool wait = reads_slots && copies.value;
        vk::Ticket after[2];
        std::size_t waits = 0;
        if (wait) after[waits++] = copies;
        if (reads_slots && landing_wait.value) after[waits++] = std::exchange(landing_wait, {});
        const vk::Ticket t = must(p.device.submit(0, c, {after, waits}), "submission");
        frames[frame].ticket = t;
        if (reads_slots) slots_read = p.gpu.note(t);
        ++time.submissions;
        return t;
    }
    void wait_all() {
        for (Frame& f : frames) {
            if (!f.ticket.value) continue;
            (void)p.device.wait(f.ticket);
            f.ticket = {};
        }
    }

    void emit(vk::Cmd& c, const char* name, int l, std::uint64_t offset, std::uint32_t n, std::uint32_t width) {
        if (!tap) return;
        tap(c, {name, l, &scratch, offset, n, width});
        c.barrier();
    }

    void dense(vk::Cmd& c, std::uint32_t n, std::span<const gops::DenseRunner::Step> steps) {
        must(p.dense.record(c, act(), n, steps), "matrix products");
    }
    vk::Act act() const { return mode == core::Mode::Approx ? opt.fast_act : opt.exact_act; }

    // ---- Experts ----

    struct Lap {                                   // adds the time since the last call to a step
        Timing& to;
        Clock::time_point from = Clock::now();
        void operator()(Timing::Step s) {
            const auto now = Clock::now();
            to.step[s] += std::chrono::duration<double, std::milli>(now - from).count();
            from = now;
        }
    };

    void start_cpu(std::uint32_t n) {
        if (jobs.empty()) return;
        if (cpu_running) finish_cpu();
        const auto converting = Clock::now();
        if (!cpu_used) {
            p.cpu.set_input(reinterpret_cast<const float*>(static_cast<const std::byte*>(down.mapped()) + down_x), n);
            std::fill_n(cpu_out.begin(), n * static_cast<std::size_t>(cfg.dim), 0.0f);
            cpu_used = true;
            time.step[Timing::Convert] += ms(converting);   // part of StartCpu
        }
        cpu_started = Clock::now();
        p.cpu.start(jobs);
        jobs.clear();
        cpu_running = true;
    }
    // Moves experts from the processor to the card while that shortens the slower of the two.
    void share_out() {
        double cpu = 0, card = 0.15;
        direct_mb = 0;
        for (const vk::ExpertUse& u : uses) card += unit_ms * units(static_cast<int>(u.count));
        for (const Movable& m : movable) cpu += cpu_scale * m.cpu_ms;
        // Now and then one expert goes to the card whatever the costs say: otherwise a bad guess stays for ever.
        bool forced = opt.balance && ++probe % 97 == 0;
        while (opt.balance && !windows.empty() && uses.size() < kUses) {
            std::size_t best = jobs.size();
            double gain = 0;
            for (std::size_t i = 0; i < jobs.size(); ++i) {
                const Movable& m = movable[i];
                const double here = cpu_scale * m.cpu_ms, there = unit_ms * m.units + mb_ms * m.mb;
                if (!m.use.gate || (!forced && std::max(cpu - here, card + there) >= std::max(cpu, card))) continue;
                if (here / there > gain) gain = here / there, best = i;
            }
            if (best == jobs.size()) break;
            forced = false;
            cpu -= cpu_scale * movable[best].cpu_ms, card += unit_ms * movable[best].units + mb_ms * movable[best].mb;
            direct_mb += movable[best].mb;
            uses.push_back(movable[best].use);
            jobs[best] = jobs.back(), jobs.pop_back();
            movable[best] = movable.back(), movable.pop_back();
            ++time.direct_experts;
        }
        time.cpu_experts += jobs.size();
        for (const cpuexp::Job& j : jobs) time.ready_used += j.ready[0] != nullptr;
        for (const Movable& m : movable) cpu_estimate += m.cpu_ms;
    }
    // ENG_LAYER_LOG=FILE: one line per layer and pass. Milliseconds since the start, positions, wanted logits, layer,
    // wait for the router, for the disk, for the processor, time of the processor, its estimate, its experts, those
    // read from RAM by the card, those from VRAM; then one line per pass with layer -1 and its whole time.
    struct LayerLine { double route, disk, wait, took, estimate; std::uint64_t cpu, direct, card; };
    std::array<LayerLine, 64> lines{};
    std::FILE* layer_log = [] { const char* e = std::getenv("ENG_LAYER_LOG"); return e ? std::fopen(e, "w") : nullptr; }();
    Clock::time_point log_origin = Clock::now(), log_pass{};
    void write_lines(std::uint32_t n, std::size_t want) {
        const double when = ms(log_origin), whole = ms(log_pass);
        for (int l = 0; l < cfg.n_layers; ++l) {
            const LayerLine& x = lines[static_cast<std::size_t>(l)];
            std::fprintf(layer_log, "%.1f %u %zu %d %.3f %.3f %.3f %.3f %.3f %llu %llu %llu\n", when, n, want, l, x.route, x.disk, x.wait, x.took, x.estimate,
                         static_cast<unsigned long long>(x.cpu), static_cast<unsigned long long>(x.direct), static_cast<unsigned long long>(x.card));
        }
        std::fprintf(layer_log, "%.1f %u %zu -1 %.3f\n", when, n, want, whole);
        std::fflush(layer_log);
    }

    // Milliseconds on four cores of one matrix, from cpuexp_bench: a fixed part and one per position.
    static double cpu_cost(quant::Type t, int positions) {
        const bool plain = t == quant::Type::Q1_0;
        return ((plain ? 0.17 : 0.43) + (plain ? 0.05 : 0.14) * positions) / 3;
    }
    void finish_cpu() {
        const prof::Scope scope(names.cpu);
        const auto t = Clock::now();
        cpu_running = false;
        p.cpu.finish(cpu_out.data());
        time.wait_cpu_experts += ms(t);
        const double took = ms(cpu_started);
        LayerLine& line = lines[static_cast<std::size_t>(cpu_layer)];
        line.wait += ms(t), line.took += took, line.estimate += cpu_scale * cpu_estimate;
        if (cpu_estimate > 0) cpu_scale += 0.03 * (std::clamp(took / cpu_estimate, 0.2, 5.0) - cpu_scale);
        cpu_estimate = 0;
        cpu_took[static_cast<std::size_t>(cpu_layer)] += took;
        time.layer_cpu[static_cast<std::size_t>(cpu_layer)] += static_cast<float>(took);
    }

    // The router's candidates are in `down`: places every expert. VRAM ones end up in `uses`, or in a
    // submission of their own when something else is slower.
    void place_experts(int l, std::uint32_t n) {
        const prof::Scope scope(names.experts, static_cast<std::uint64_t>(l));
        if (prepared && prepared_on && !cpu_running) {
            renew_prepared(cpu_layer);             // `computed` still describes the layer before
            if (l == 0) prepared->pass();
        }
        Lap lap{time};
        cpu_layer = l, cpu_estimate = 0, cpu_took[static_cast<std::size_t>(l)] = 0;
        const auto layer = static_cast<std::uint16_t>(l);
        const std::span top(reinterpret_cast<const gops::RouteEntry*>(down.mapped()), n * std::size_t{gops::kRouteTop});
        p.store.tiers(layer, tiers);
        p.chooser.choose(mode == core::Mode::Approx, top, n, tiers, chosen);
        lap(Timing::Choose);
        p.store.begin(layer, chosen);
        store_open = true;
        slots_read = 0;
        float factor[kBatch];
        p.chooser.settle(chosen, p.store.skipped(), factor);
        for (const cache::Selection& c : chosen) weight_of[std::size_t{c.expert} * kBatch + c.position] = c.weight * factor[c.position];

        lap(Timing::Open);
        uses.clear();
        jobs.clear();
        movable.clear();
        cpu_used = false;
        const auto type = cpu_types[static_cast<std::size_t>(l)];
        computed.fill(0);
        const auto take = [&](const mem::Ready& r) {
            if (r.expert < computed.size()) computed[r.expert] = r.compute_mask | std::uint32_t{r.on_gpu} << 31;
            const float* weight = &weight_of[std::size_t{r.expert} * kBatch];
            if (applied) {
                Applied a{l, r.expert, r.on_gpu, r.compute_mask, {}};
                for (std::uint32_t i = 0; i < n; ++i) if (r.compute_mask >> i & 1) a.weight[i] = weight[i];
                applied(a);
            }
            if (r.on_gpu) {
                const std::uint64_t base = p.gpu.address(r.slot);
                vk::ExpertUse u;
                u.gate = base + r.layout.gate, u.up = base + r.layout.up, u.down = base + r.layout.down;
                for (std::uint32_t i = 0; i < n; ++i)
                    if (r.compute_mask >> i & 1) u.pos[u.count] = static_cast<std::uint8_t>(i), u.weight[u.count++] = weight[i];
                uses.push_back(u);
            } else if (const Landing* a = landed(l, r)) {
                const std::uint64_t base = landing.address() + static_cast<std::uint64_t>(a - landings.data()) * landing_stride;
                vk::ExpertUse u;
                u.gate = base + a->to.gate, u.up = base + a->to.up, u.down = base + a->to.down;
                for (std::uint32_t i = 0; i < n; ++i)
                    if (r.compute_mask >> i & 1) u.pos[u.count] = static_cast<std::uint8_t>(i), u.weight[u.count++] = weight[i];
                uses.push_back(u);
                if (a->copy.value > landing_wait.value) landing_wait = a->copy;
                ++time.ahead_used;
            } else {
                cpuexp::Job j;
                const auto* base = reinterpret_cast<const std::uint8_t*>(r.data);
                j.gate = {type[0], base + r.layout.gate}, j.up = {type[1], base + r.layout.up}, j.down = {type[2], base + r.layout.down};
                j.mask = r.compute_mask;
                for (std::uint32_t i = 0; i < n; ++i) if (j.mask >> i & 1) j.weight[i] = weight[i];
                jobs.push_back(j);
                Movable m;
                if (const std::uint64_t card = card_address(r.data)) {
                    m.use.gate = card + r.layout.gate, m.use.up = card + r.layout.up, m.use.down = card + r.layout.down;
                    for (std::uint32_t i = 0; i < n; ++i)
                        if (j.mask >> i & 1) m.use.pos[m.use.count] = static_cast<std::uint8_t>(i), m.use.weight[m.use.count++] = weight[i];
                }
                const std::uint8_t* ready = prepared && prepared_on ? prepared->find(l, r.expert) : nullptr;
                if (ready) {
                    for (int k = 0; k < 3; ++k) jobs.back().ready[k] = ready + prepared->plane(k);
                    m.cpu_ms = 0.27 + 0.115 * std::popcount(static_cast<unsigned>(j.mask));
                } else {
                    for (const quant::Type k : type) m.cpu_ms += cpu_cost(k, std::popcount(static_cast<unsigned>(j.mask)));
                }
                m.units = units(std::popcount(static_cast<unsigned>(j.mask)));
                m.mb = (static_cast<double>(r.layout.gate_bytes) + r.layout.up_bytes + r.layout.down_bytes) / 1e6;
                movable.push_back(m);
            }
        };
        mem::Ready r;
        for (;;) {
            const bool blocked = p.store.next_would_block();
            if (!blocked && next(r)) { take(r); continue; }
            // Either everything has been handed out, or only the disk is left.
            lap(Timing::HandOut);
            share_out();
            lap(Timing::Share);
            const bool send = !uses.empty() && (blocked || !jobs.empty());
            if (cpu_first) {                       // it is most often the last to finish
                start_cpu(n);
                lap(Timing::StartCpu);
            }
            if (send) {
                Load load{0, direct_mb, l};
                for (const vk::ExpertUse& u : uses) load.units += units(static_cast<int>(u.count));
                vk::Cmd& c = open();
                const std::uint32_t slot = vk::Cmd::kTimestamps - 2;
                c.timestamp(slot);
                record_uses(c, l, n);
                c.timestamp(slot + 1);
                submit(c, true);
                frames[frame].load = load;
            }
            lap(Timing::SubmitExperts);
            if (!cpu_first) start_cpu(n);
            lap(Timing::StartCpu);
            movable.clear();
            if (!blocked) break;
            const prof::Scope wait(names.wait_disk);
            const auto t = Clock::now();
            const bool got = next(r);
            time.wait_disk += ms(t);
            lap.from = Clock::now();
            if (got) take(r);
        }
    }
    bool next(mem::Ready& r) {
        try {
            return p.store.next(r);
        } catch (const std::exception& e) {
            fail(p.device.lost() ? ENG_E_GPU : ENG_E_FILE, e.what());
        }
    }
    void record_uses(vk::Cmd& c, int l, std::uint32_t n) {
        const LayerParts& y = w.layers[static_cast<std::size_t>(l)];
        must(runner->record(c, y.expert_gate, y.expert_up, y.expert_down, opt.expert_act, uses, s(at.x), n, s(at.y), true), "experts");
        uses.clear();
    }

    // Start of the submission after the experts of layer l: what is left of them, then the new stream.
    // Returns true when it reads expert slots.
    bool close_layer(vk::Cmd& c, int l, std::uint32_t n) {
        const bool reads = !uses.empty();
        if (reads) record_uses(c, l, n);
        const auto dim = static_cast<std::uint32_t>(cfg.dim), hc = static_cast<std::uint32_t>(cfg.hc);
        const bool joined = cpu_used && !tap && p.stream.overlap();   // added inside hc_expand
        if (cpu_used && !joined) must(p.stream.add(c, up.address() + up_cpu, n * dim, s(at.y)), "CPU experts");
        emit(c, "ffn_out", l, at.y, n, dim);
        emit(c, "hc_ffn_pre", l, at.pre[pre], n, hc);
        emit(c, "hc_ffn_comb", l, at.comb, n, hc * hc);
        must(p.stream.hc_expand(c, s(at.stream), s(at.y), s(at.post), s(at.comb), n, joined ? up.address() + up_cpu : 0), "stream");
        emit(c, "layer_out", l, at.stream, n, hc * dim);
        stamp(c, Access::Experts);
        return reads;
    }
    // After that submission.
    void end_experts(int next_layer) {
        if (!store_open) return;
        store_open = false;
        Lap lap{time};
        p.store.end(slots_read);
        p.store.background(static_cast<std::uint16_t>(next_layer));
        lap(Timing::Close);
    }
    void ready_cpu(std::uint32_t n) {
        if (cpu_running) finish_cpu();
        if (cpu_used) std::memcpy(static_cast<std::byte*>(up.mapped()) + up_cpu, cpu_out.data(), n * static_cast<std::size_t>(cfg.dim) * 4);
    }

    // Copies the experts that the next layer will probably use. Its router has run on the stream as it was
    // before the experts of this layer: close to the truth, not equal to it.
    void copy_ahead(int l, std::uint32_t n) {
        // What became of the candidates named for this layer: the mask of an expert is set when it was handed out.
        if (guess_layer == l) foresight.settle(l, computed);
        if (trace && guess_layer == l) {
            std::uint32_t m = 0;
            for (const std::uint32_t mask : computed) m += mask != 0;
            std::fwrite(&m, 4, 1, trace);
            for (std::uint32_t e = 0; e < computed.size(); ++e)
                if (computed[e]) { const std::uint32_t pair[2] = {e, computed[e]}; std::fwrite(pair, 8, 1, trace); }
        }
        guess_layer = -1;
        if (landings.empty() || l + 1 >= cfg.n_layers) return;
        const auto layer = static_cast<std::uint16_t>(l + 1);
        const auto* g = reinterpret_cast<const gops::RouteEntry*>(static_cast<const std::byte*>(down.mapped()) + down_guess);
        // Chance that a candidate of this rank is computed: the light ones are often skipped.
        static constexpr double chance[10] = {0.9, 0.85, 0.75, 0.65, 0.5, 0.4, 0.25, 0.2, 0.15, 0.1};
        guess_layer = l + 1;
        foresight.begin(l + 1);
        if (trace) {
            const std::uint32_t head[4] = {0x31415926, static_cast<std::uint32_t>(time.passes), static_cast<std::uint32_t>(l + 1), n};
            std::fwrite(head, sizeof head, 1, trace);
            for (std::uint32_t i = 0; i < n * gops::kRouteTop; ++i) {
                mem::ExpertStore::InRam r;
                std::fwrite(&g[i], sizeof g[i], 1, trace);
                const std::uint32_t in_ram = p.store.in_ram(layer, static_cast<std::uint16_t>(g[i].expert), r);
                std::fwrite(&in_ram, 4, 1, trace);
            }
        }
        wishes.clear();
        for (std::uint32_t i = 0; i < n; ++i) {
            const gops::RouteEntry* row = g + i * gops::kRouteTop;
            for (std::uint32_t k = 0; k < gops::kRouteTop; ++k) {
                const auto e = static_cast<std::uint16_t>(row[k].expert);
                mem::ExpertStore::InRam r;
                if (!p.store.in_ram(layer, e, r)) continue;
                const double q = foresight.chance(row, static_cast<int>(k), static_cast<int>(i));
                if (!opt.ahead_learned) continue;
                auto it = std::find_if(wishes.begin(), wishes.end(), [&](const Wish& x) { return x.expert == e; });
                if (it == wishes.end()) it = wishes.insert(wishes.end(), {e, 1, 0});
                it->unused *= 1 - q, it->positions += q;
            }
        }
        for (std::uint32_t i = 0; i < n && !opt.ahead_learned; ++i)
            for (std::uint32_t k = 0; k < 10; ++k) {
                const auto e = static_cast<std::uint16_t>(g[i * gops::kRouteTop + k].expert);
                auto it = std::find_if(wishes.begin(), wishes.end(), [&](const Wish& x) { return x.expert == e; });
                if (it == wishes.end()) it = wishes.insert(wishes.end(), {e, 1, 0});
                it->unused *= 1 - chance[k], it->positions += chance[k];
            }
        // Processor time spared, by the same costs as in place_experts.
        const auto value = [&](const Wish& w) {
            return prepared && prepared_on && prepared->find(l + 1, w.expert) ? 0.27 * (1 - w.unused) + 0.115 * w.positions : 0.43 * (1 - w.unused) + 0.14 * w.positions;
        };
        std::sort(wishes.begin(), wishes.end(), [&](const Wish& a, const Wish& b) { return value(a) > value(b); });
        const std::size_t group = landings.size() / 2, base = static_cast<std::size_t>(layer % 2) * group;
        std::size_t used = 0;
        const auto now = Clock::now();
        if (l > 0) layer_ms += 0.05 * (std::min(std::chrono::duration<double, std::milli>(now - layer_started).count(), 20.0) - layer_ms);
        layer_started = now;
        for (const Wish& x : wishes) {
            // The next layer places its experts one layer time from now, and can wait a little.
            if (std::chrono::duration<double, std::milli>(link_free - now).count() > layer_ms - 0.4) break;
            if (used == group || used == group_of.size() || value(x) < 0.2) break;
            mem::ExpertStore::InRam r;
            if (!p.store.in_ram(layer, x.expert, r)) continue;
            const Window* from = nullptr;
            for (const Window& v : windows) if (r.data >= v.begin && r.data < v.end) from = &v;
            if (!from) continue;
            Landing& a = landings[base + used];
            if (a.copy.value && !p.device.done(a.copy)) break;   // the link is behind
            const std::uint64_t source = static_cast<std::uint64_t>(r.data - from->begin), to = (base + used) * landing_stride;
            const auto up256 = [](std::uint32_t b) { return (b + 255) / 256 * 256; };
            a.to = r.layout;
            a.to.gate = 0, a.to.up = up256(r.layout.gate_bytes), a.to.down = a.to.up + up256(r.layout.up_bytes);
            must(a.cmd.begin(), "command buffer");
            a.cmd.copy(from->buffer, source + r.layout.gate, landing, to + a.to.gate, r.layout.gate_bytes);
            a.cmd.copy(from->buffer, source + r.layout.up, landing, to + a.to.up, r.layout.up_bytes);
            a.cmd.copy(from->buffer, source + r.layout.down, landing, to + a.to.down, r.layout.down_bytes);
            must(a.cmd.end(), "command buffer");
            if (group_copies) group_of[used] = &a.cmd;
            else a.copy = must(p.device.submit(p.device.transfer_queue(), a.cmd), "copy to the card");
            a.layer = layer, a.expert = x.expert, a.source = r.data, a.generation = r.generation;
            const double bytes = static_cast<double>(r.layout.gate_bytes) + r.layout.up_bytes + r.layout.down_bytes;
            link_free = std::max(link_free, Clock::now()) + std::chrono::nanoseconds(static_cast<std::int64_t>(bytes / link_rate));
            a.due = link_free;
            ++used, ++time.ahead_copied;
        }
        if (group_copies && used) {
            const vk::Ticket sent = must(p.device.submit_each(p.device.transfer_queue(), std::span(group_of).first(used)), "copies to the card");
            for (std::size_t i = 0; i < used; ++i) landings[base + i].copy = {sent.queue, sent.value + i};
        }
        for (std::size_t i = used; i < group; ++i) landings[base + i].layer = -1;
    }
    std::array<vk::Cmd*, 32> group_of{};
    bool group_copies = false;
    struct Wish { std::uint16_t expert; double unused, positions; };
    std::vector<Wish> wishes;
    Foresight foresight{cfg.n_layers, cfg.n_experts};
    std::FILE* trace = nullptr;
    std::unique_ptr<cpuexp::Prepared> prepared;
    bool prepared_on = true, record_early = true, cpu_first = false;
    std::uint32_t poll_us = 0;
    // The processor is at rest: takes the copy that was being made, and starts one for an expert of this layer.
    void renew_prepared(int l) {
        int layer = 0, expert = 0;
        cpuexp::Prepared::Source s;
        mem::ExpertStore::InRam now;
        if (prepared->finished(layer, expert, s))
            prepared->accept(p.store.in_ram(static_cast<std::uint16_t>(layer), static_cast<std::uint16_t>(expert), now) && now.data == s.data && now.generation == s.generation), ++time.ready_made;
        const auto type = cpu_types[static_cast<std::size_t>(l)];
        if (type[0] != quant::Type::IQ1_S || type[1] != quant::Type::IQ1_S || type[2] != quant::Type::IQ1_S) return;
        for (std::size_t e = 0; e < computed.size(); ++e) {
            if (!computed[e] || computed[e] >> 31) continue;
            prepared->needed(l, static_cast<int>(e));
            if (!prepared->wants(l, static_cast<int>(e)) || !p.store.in_ram(static_cast<std::uint16_t>(l), static_cast<std::uint16_t>(e), now)) continue;
            const auto* from = reinterpret_cast<const std::uint8_t*>(now.data);
            prepared->prepare(l, static_cast<int>(e), {from + now.layout.gate, from + now.layout.up, from + now.layout.down, now.data, now.generation});
        }
    }
    int guess_layer = -1;
    std::array<std::uint32_t, 1024> computed{};    // by expert: positions computed in the current layer
    // The copy of an expert found in RAM, when it holds these very bytes and arrives soon enough.
    const Landing* landed(int l, const mem::Ready& r) {
        for (const Landing& a : landings) {
            if (a.layer != l || a.expert != r.expert || a.source != r.data) continue;
            mem::ExpertStore::InRam now;
            if (!p.store.in_ram(static_cast<std::uint16_t>(l), r.expert, now) || now.data != a.source || now.generation != a.generation) return nullptr;
            // Too late: the link is slower than thought. Done early: faster.
            const bool done = p.device.done(a.copy), due = Clock::now() >= a.due;
            if (done != due) link_rate = std::clamp(link_rate * (done ? 1.002 : 0.99), 2.0, 14.0);
            if (!done && a.due - Clock::now() > std::chrono::microseconds(900)) {
                ++time.ahead_late;
                return nullptr;
            }
            return &a;
        }
        return nullptr;
    }

    // ---- One pass ----

    int pre = 0;                                   // which of at.pre is current
    bool first_sublayer = true;

    // Collapse weights and mixing coefficients of a sublayer; the collapse itself uses the previous ones.
    void coefficients(vk::Cmd& c, const gops::HcWeights& weights, std::uint32_t n) {
        must(p.stream.hc_coefficients(c, s(at.stream), weights, n, s(at.pre[1 - pre]), s(at.post), s(at.comb)), "hyper-connections");
    }
    // coefficients then collapse: they do not depend on each other.
    void enter(vk::Cmd& c, const gops::HcWeights& weights, std::uint64_t norm, std::uint32_t n) {
        if (!p.stream.overlap()) return coefficients(c, weights, n), collapse(c, norm, n);
        const auto dim = static_cast<std::uint32_t>(cfg.dim);
        std::uint64_t dots = 0;
        must(p.stream.hc_dots(c, s(at.stream), weights, n, dots), "hyper-connections");
        must(p.stream.hc_collapse(c, s(at.stream), first_sublayer ? 0 : s(at.pre[pre]), n, s(at.x)), "stream");
        must(p.stream.hc_mix(c, dots, weights, n, s(at.pre[1 - pre]), s(at.post), s(at.comb)), "hyper-connections");
        must(p.stream.rms_norm(c, s(at.x), norm, dim, n, s(at.x)), "norm");
        first_sublayer = false;
    }
    void collapse(vk::Cmd& c, std::uint64_t norm, std::uint32_t n) {
        const auto dim = static_cast<std::uint32_t>(cfg.dim);
        must(p.stream.hc_collapse(c, s(at.stream), first_sublayer ? 0 : s(at.pre[pre]), n, s(at.x)), "stream");
        must(p.stream.rms_norm(c, s(at.x), norm, dim, n, s(at.x)), "norm");
        first_sublayer = false;
    }

    void add_engram(vk::Cmd& c, int l, int e, std::uint32_t n) {
        const auto cols = static_cast<std::size_t>(cfg.engram.columns()), width = static_cast<std::size_t>(cfg.engram.head_dim);
        const auto dim = static_cast<std::uint32_t>(cfg.dim), hc = static_cast<std::uint32_t>(cfg.hc);
        const std::uint64_t offset = up_engram + static_cast<std::uint64_t>(e) * kBatch * 4 * cols * width;
        if (tap) {
            tap(c, {"engram_rows", l, &up, offset, n, static_cast<std::uint32_t>(cols * width)});
            c.barrier();
        }
        const LayerParts& y = w.layers[static_cast<std::size_t>(l)];
        const gops::DenseRunner::Step step{y.engram_kv, up.address() + offset, s(at.engram)};
        dense(c, n, {&step, 1});
        must(p.stream.engram(c, s(at.stream), s(at.engram), y.engram_gate, n), "Engram");
        emit(c, "engram_out", l, at.stream, n, hc * dim);
        stamp(c, Access::Engram);
    }
    void read_engram(int e, std::uint32_t n) {
        const std::size_t cols = static_cast<std::size_t>(cfg.engram.columns()), width = static_cast<std::size_t>(cfg.engram.head_dim), count = n * cols;
        std::vector<float>& found = engram_values;
        found.resize(kBatch * cols * width);
        const auto t = Clock::now();
        try {
            p.engram.read({&rows[static_cast<std::size_t>(e) * kBatch * cols], count}, found.data());
        } catch (const std::exception& x) {
            fail(ENG_E_FILE, x.what());
        }
        time.wait_disk += ms(t);
        std::memcpy(static_cast<std::byte*>(up.mapped()) + up_engram + static_cast<std::size_t>(e) * kBatch * 4 * cols * width, found.data(), count * width * 4);
    }
    std::vector<float> engram_values;

    void pass(std::span<const core::Token> tokens, int want, std::span<float> logits) {
        const prof::Scope scope(names.pass, tokens.size());
        const auto n = static_cast<std::uint32_t>(tokens.size()), dim = static_cast<std::uint32_t>(cfg.dim), hc = static_cast<std::uint32_t>(cfg.hc);
        const auto first = static_cast<std::int64_t>(history.size());
        history.insert(history.end(), tokens.begin(), tokens.end());

        if (!cfg.engram.layers.empty()) {
            const std::size_t cols = static_cast<std::size_t>(cfg.engram.columns());
            for (std::size_t e = 0; e < cfg.engram.layers.size(); ++e) {
                std::uint64_t* r = &rows[e * kBatch * cols];
                for (std::uint32_t i = 0; i < n; ++i) model::engram_rows(cfg.engram, static_cast<int>(e), history, first + i, r + i * cols);
                p.engram.prefetch({r, n * cols});
            }
        }
        for (std::uint32_t i = 0; i < n; ++i) embed(tokens[i], cpu_out.data() + std::size_t{i} * dim);
        std::memcpy(up.mapped(), cpu_out.data(), std::size_t{n} * dim * 4);
        must(att->begin_pass(n), "attention");
        pre = 0, first_sublayer = true;
        // Without logits, the last experts and the output change nothing.
        const bool whole = want > 0 || tap || applied;
        const int captured = cfg.n_layers - 3;

        log_pass = Clock::now();
        double route_before = 0;
        for (int l = 0; l < cfg.n_layers; ++l) {
            const LayerParts& y = w.layers[static_cast<std::size_t>(l)];
            if (l > 0 && !record_early) ready_cpu(n);
            const int e = cfg.engram_index(l);
            if (e >= 0) read_engram(e, n);
            auto t = Clock::now();
            bool reads = false;
            {
                const prof::Scope recording(names.record, static_cast<std::uint64_t>(l));
                p.dense.begin();
                vk::Cmd& a = open();
                if (l == 0) must(p.stream.init(a, up.address(), n, s(at.stream)), "stream");
                else reads = close_layer(a, l - 1, n);
                if (inject) {
                    auto* host = reinterpret_cast<float*>(static_cast<std::byte*>(up.mapped()) + up_inject);
                    const std::uint64_t stream_bytes = std::uint64_t{n} * hc * dim * 4;
                    if (inject(l, n, host, host + std::size_t{n} * hc * dim)) {
                        a.copy(up, up_inject, scratch, at.stream, stream_bytes);
                        a.copy(up, up_inject + stream_bytes, scratch, at.pre[pre], std::uint64_t{n} * hc * 4);
                        a.barrier();
                        first_sublayer = false;
                    }
                }
                if (e >= 0) add_engram(a, l, e, n);
                emit(a, "layer_in", l, at.stream, n, hc * dim);
                if (listener && l >= captured) must(p.stream.mean(a, s(at.stream), n, s(at.inputs) + std::uint64_t(l - captured) * kBatch * dim * 4), "captured input");

                // Attention, between its hyper-connections.
                enter(a, y.mix[0], y.attn_norm, n);
                emit(a, "attn_in", l, at.x, n, dim);
                must(att->record(a, l, s(at.x), s(at.y)), "attention");
                emit(a, "attn_out", l, at.y, n, dim);
                pre = 1 - pre;
                emit(a, "hc_attn_pre", l, at.pre[pre], n, hc);
                emit(a, "hc_attn_comb", l, at.comb, n, hc * hc);
                must(p.stream.hc_expand(a, s(at.stream), s(at.y), s(at.post), s(at.comb), n), "stream");
                stamp(a, Access::AttentionPart);

                const bool experts = whole || l + 1 < cfg.n_layers;
                if (experts) {
                    const bool early = !landings.empty() && l + 1 < cfg.n_layers;
                    gops::DenseRunner::Step gate[2] = {{y.gate, s(at.x), s(at.logits)}};
                    const LayerParts& y1 = w.layers[static_cast<std::size_t>(early ? l + 1 : l)];
                    const std::uint64_t early_top = at.out + std::uint64_t{kBatch} * static_cast<std::uint64_t>(cfg.n_experts) * 4;
                    if (early) {                   // the buffers of the output are free until the last layer
                        must(p.stream.hc_collapse(a, s(at.stream), first_sublayer ? 0 : s(at.pre[pre]), n, s(at.x), false), "stream");
                        must(p.stream.hc_collapse(a, s(at.stream), s(at.pre[pre]), n, s(at.last)), "stream");
                        must(p.stream.rms_norm(a, s(at.x), y.ffn_norm, dim, n, s(at.x), false), "norm");
                        must(p.stream.rms_norm(a, s(at.last), y1.ffn_norm, dim, n, s(at.last)), "norm");
                        first_sublayer = false;
                        gate[1] = {y1.gate, s(at.last), s(at.out)};
                    } else {
                        collapse(a, y.ffn_norm, n);
                    }
                    emit(a, "ffn_in", l, at.x, n, dim);
                    dense(a, n, {gate, early ? 2u : 1u});
                    emit(a, "gate_logits", l, at.logits, n, static_cast<std::uint32_t>(cfg.n_experts));
                    if (early) must(p.stream.route(a, s(at.out), y1.gate_bias, static_cast<std::uint32_t>(cfg.n_experts), n, s(early_top), false), "router");
                    must(p.stream.route(a, s(at.logits), y.gate_bias, static_cast<std::uint32_t>(cfg.n_experts), n, s(at.top)), "router");
                    a.copy(scratch, at.top, down, 0, n * sizeof(gops::RouteEntry) * gops::kRouteTop);
                    a.copy(scratch, at.x, down, down_x, std::uint64_t{n} * dim * 4);
                    if (early) a.copy(scratch, early_top, down, down_guess, n * sizeof(gops::RouteEntry) * gops::kRouteTop);
                    a.barrier();
                    stamp(a, Access::Router);
                } else {
                    listen(a, first, n);
                }
                // Only the submission needs the results of the processor: the commands were recorded while it worked.
                if (l > 0 && record_early) {
                    time.record += ms(t);
                    ready_cpu(n);
                    t = Clock::now();
                }
                const vk::Ticket routed = submit(a, reads);
                if (!experts) {
                    time.record += ms(t);
                    end_experts(0);
                    wait(routed, names.wait_logits, time.wait_logits, l);
                    return finish(n);
                }

                // The shared expert runs while the processor decides.
                vk::Cmd& b = open();
                const gops::DenseRunner::Step hidden[2] = {{y.shared_gate, s(at.x), s(at.sg)}, {y.shared_up, s(at.x), s(at.su)}};
                const bool beside = p.stream.overlap();   // the coefficients are computed beside the shared expert
                std::uint64_t dots = 0;
                if (beside) must(p.stream.hc_dots(b, s(at.stream), y.mix[1], n, dots), "hyper-connections");
                dense(b, n, hidden);
                if (beside) must(p.stream.hc_mix(b, dots, y.mix[1], n, s(at.pre[1 - pre]), s(at.post), s(at.comb)), "hyper-connections");
                const auto ffn = static_cast<std::uint32_t>(cfg.ffn_dim);
                must(p.stream.swiglu(b, s(at.sg), s(at.su), ffn, n, cfg.clamp_shared[static_cast<std::size_t>(l)], s(at.sg)), "shared expert");
                const gops::DenseRunner::Step project{y.shared_down, s(at.sg), s(at.y)};
                dense(b, n, {&project, 1});
                emit(b, "shared_expert", l, at.y, n, dim);
                if (!beside) coefficients(b, y.mix[1], n);
                pre = 1 - pre;
                stamp(b, Access::Shared);
                submit(b, false);
                time.record += ms(t);
                end_experts(l);
                route_before = time.wait_route;
                wait(routed, names.wait_route, time.wait_route, l);
            }
            const Timing before = layer_log ? time : Timing{};
            lines[static_cast<std::size_t>(l)] = {};
            place_experts(l, n);
            if (layer_log) {
                LayerLine& line = lines[static_cast<std::size_t>(l)];
                line.disk = time.wait_disk - before.wait_disk, line.cpu = time.cpu_experts - before.cpu_experts, line.direct = time.direct_experts - before.direct_experts;
                line.route = time.wait_route - route_before;
                for (const std::uint32_t mask : computed) line.card += mask != 0;
                line.card -= std::min(line.card, line.cpu + line.direct);
            }
            Lap lap{time};
            copy_ahead(l, n);
            lap(Timing::Ahead);
        }

        // ---- Output ----
        if (!record_early) ready_cpu(n);
        auto t = Clock::now();
        p.dense.begin();
        vk::Cmd& c = open();
        const bool reads = close_layer(c, cfg.n_layers - 1, n);
        const auto k = static_cast<std::uint32_t>(want);
        if (k) {
            const std::uint64_t from = n - k;
            must(p.stream.hc_collapse(c, s(at.stream) + from * hc * dim * 4, s(at.pre[pre]) + from * hc * 4, k, s(at.last)), "stream");
            must(p.stream.rms_norm(c, s(at.last), w.out_norm, dim, k, s(at.last)), "norm");
            emit(c, "final_norm", -1, at.last, k, dim);
            const gops::DenseRunner::Step head{w.head, s(at.last), s(at.out)};
            dense(c, k, {&head, 1});
            c.copy(scratch, at.out, down, down_logits, std::uint64_t{k} * static_cast<std::uint64_t>(cfg.vocab) * 4);
            c.barrier();
        }
        listen(c, first, n);
        stamp(c, Access::Output);
        if (record_early) {
            time.record += ms(t);
            ready_cpu(n);
            t = Clock::now();
        }
        const vk::Ticket last = submit(c, reads);
        time.record += ms(t);
        end_experts(0);
        wait(last, names.wait_logits, time.wait_logits, cfg.n_layers);
        if (layer_log) write_lines(n, want);
        if (k) std::memcpy(logits.data(), static_cast<const std::byte*>(down.mapped()) + down_logits, std::size_t{k} * static_cast<std::size_t>(cfg.vocab) * 4);
        finish(n);
    }
    void finish(std::uint32_t n) {
        wait_all();
        att->end_pass(true);
        ++time.passes;
        time.positions += n;
    }
    void wait(vk::Ticket t, prof::NameId name, double& sum, int l) {
        const prof::Scope scope(name, static_cast<std::uint64_t>(l));
        const auto start = Clock::now();
        while (!p.device.done(t) && std::chrono::duration<double, std::micro>(Clock::now() - start).count() < poll_us) _mm_pause();
        must(p.device.wait(t, 60'000'000'000ull), "waiting for the GPU");   // another program may hold the card
        sum += ms(start);
    }
    void listen(vk::Cmd& c, std::int64_t first, std::uint32_t n) {
        if (!listener) return;
        const std::uint64_t vec = std::uint64_t(cfg.dim) * 4;
        for (std::uint64_t k = 0; k < 3; ++k)
            for (std::uint64_t i = 0; i < n; ++i) c.copy(scratch, at.inputs + (k * kBatch + i) * vec, scratch, at.hidden + (i * 3 + k) * vec, vec);
        c.barrier();
        must(listener->observe(c, first, n, s(at.hidden)), "draft model");
    }

    void embed(core::Token t, float* out) const {
        quant::decode_row(w.embedding_type, w.embedding.data() + static_cast<std::uint64_t>(t) * w.embedding_row, out, cfg.dim);
    }

    // After an error: nothing of the pass is running any more, only truncate(0) is allowed.
    void recover() {
        broken = true;
        if (cpu_running) {
            cpu_running = false;
            p.cpu.finish(cpu_out.data());
        }
        wait_all();
        if (store_open) {
            store_open = false;
            try { p.store.abort(slots_read); } catch (const std::exception&) {}
        }
        att->end_pass(false);
    }
};

std::uint64_t GpuModel::vram_bytes(const gguf::Model& file, const Options& options) {
    const model::Config cfg = Impl::config(file);
    const std::uint64_t runner = vk::act_bytes(vk::Act::F32, static_cast<std::uint64_t>(cfg.dim), kBatch) + vk::act_bytes(vk::Act::F32, static_cast<std::uint64_t>(cfg.ffn_dim), kUses) +
                                 std::uint64_t{kUses} * static_cast<std::uint64_t>(cfg.dim) * 4;
    return Weights::vram_bytes(file, cfg) + gattn::Attention::state_bytes(cfg, options.context_max) + Scratch(cfg).bytes + runner;
}

GpuModel::GpuModel(const Parts& parts, const Options& options, const core::Progress& progress) {
    try {
        impl_ = std::make_unique<Impl>(parts, options, progress);
    } catch (const core::Error&) {
        throw;
    } catch (const std::bad_alloc&) {
        fail(ENG_E_MEMORY, "not enough memory for the model");
    } catch (const std::exception& e) {
        fail(ENG_E_INTERNAL, e.what());
    }
}
GpuModel::~GpuModel() { if (impl_) impl_->wait_all(); }

void GpuModel::keep_awake() { if (impl_->awake && impl_->opt.keep_awake) impl_->awake->tick(); }
void GpuModel::trace_ahead(std::FILE* file) { impl_->trace = file; }
void GpuModel::set_group_copies(bool on) { impl_->group_copies = on; }
void GpuModel::set_cpu_first(bool on) { impl_->cpu_first = on; }
void GpuModel::set_poll(std::uint32_t us) { impl_->poll_us = us; }
void GpuModel::set_record_early(bool on) { impl_->record_early = on; }
void GpuModel::set_prepared(bool on) { impl_->prepared_on = on; }
void GpuModel::set_ahead_learned(bool on) { impl_->opt.ahead_learned = on; }
void GpuModel::set_keep_awake(bool on) { impl_->opt.keep_awake = on; }
std::size_t GpuModel::vocab() const { return static_cast<std::size_t>(impl_->cfg.vocab); }
std::int64_t GpuModel::context_max() const { return impl_->opt.context_max; }
int GpuModel::max_batch() const { return static_cast<int>(kBatch); }
std::uint64_t GpuModel::direct_ram_bytes() const {
    std::uint64_t n = 0;
    for (const auto& v : impl_->windows) n += v.buffer.size();
    return n;
}
std::int64_t GpuModel::size() const { return impl_->att->size(); }
std::int64_t GpuModel::min_size() const { return impl_->att->min_size(); }

void GpuModel::truncate(std::int64_t size) {
    Impl& d = *impl_;
    if (d.broken && size != 0) fail(ENG_E_INVALID, "after an error only truncate(0) is allowed");
    if (auto s = d.att->truncate(size); !s.ok()) fail(ENG_E_INVALID, s.msg);
    d.broken = false;
    d.history.resize(static_cast<std::size_t>(size));
    if (d.listener) d.listener->truncated(size);
}

void GpuModel::set_mode(core::Mode mode, float max_skipped_weight) {
    Impl& d = *impl_;
    const bool fast = mode == core::Mode::Approx;
    d.p.store.set_mode(fast ? cache::Mode::Approximate : cache::Mode::Exact, fast ? max_skipped_weight : 0.0f);
    // Experts the processor would have to compute are worth skipping only when they matter little: at 15 % of
    // the weight of a position the most probable token stayed the same as often as without it, at 20 % no more.
    static const float asked = [] { const char* e = std::getenv("ENG_RAM_SKIP"); return e ? static_cast<float>(std::atof(e)) : -1.0f; }();   // for trials
    d.p.store.set_ram_skip(!fast ? 0.0f : asked >= 0 ? asked : std::min(max_skipped_weight, 0.15f));
    d.mode = mode;
    d.att->set_act(d.act());
}

void GpuModel::forward(std::span<const core::Token> tokens, int rows, std::span<float> logits) {
    Impl& d = *impl_;
    if (d.broken) fail(ENG_E_INVALID, "after an error only truncate(0) is allowed");
    const auto n = tokens.size();
    if (n < 1 || n > kBatch || rows < 0 || static_cast<std::size_t>(rows) > n || logits.size() < static_cast<std::size_t>(rows) * vocab())
        fail(ENG_E_INVALID, "forward: 1 to 8 tokens, at most as many rows");
    if (size() + static_cast<std::int64_t>(n) > context_max()) fail(ENG_E_CONTEXT, "the context is full");
    for (core::Token t : tokens)
        if (static_cast<std::int64_t>(t) < 0 || static_cast<std::int64_t>(t) >= d.cfg.vocab) fail(ENG_E_INVALID, "token " + std::to_string(t) + " is outside the vocabulary");
    const auto start = Clock::now();
    try {
        d.pass(tokens, rows, logits);
    } catch (const core::Error&) {
        d.recover();
        throw;
    } catch (const std::exception& e) {
        d.recover();
        fail(d.p.device.lost() ? ENG_E_GPU : ENG_E_INTERNAL, e.what());
    }
    d.time.total += ms(start);
}

void GpuModel::set_listener(PassListener* listener) { impl_->listener = listener; }
void GpuModel::set_tap(gattn::Tap tap) {
    impl_->att->set_tap(tap);
    impl_->tap = std::move(tap);
}
void GpuModel::embedding(core::Token token, std::span<float> out) const {
    if (static_cast<std::int64_t>(token) < 0 || static_cast<std::int64_t>(token) >= impl_->cfg.vocab || out.size() < static_cast<std::size_t>(impl_->cfg.dim))
        fail(ENG_E_INVALID, "embedding: bad token or size");
    impl_->embed(token, out.data());
}
gops::Matrix GpuModel::output_matrix() const { return impl_->w.head; }
Timing GpuModel::timing() const {
    Timing t = impl_->time;
    t.cpu_scale = impl_->cpu_scale, t.unit_ms = impl_->unit_ms, t.link_gb_per_s = impl_->link_rate;
    return t;
}
void GpuModel::reset_timing() {
    impl_->time = {};
    impl_->part_ms = {};
}

void Access::set_inject(GpuModel& m, Inject f) { m.impl_->inject = std::move(f); }
void Access::set_applied(GpuModel& m, std::function<void(const Applied&)> f) { m.impl_->applied = std::move(f); }
void Access::measure_parts(GpuModel& m, bool on) { m.impl_->stamping = on; }
std::array<double, Access::kParts> Access::parts(const GpuModel& m) {
    for (auto& f : m.impl_->frames) m.impl_->collect(f);
    return m.impl_->part_ms;
}

}  // namespace eng::gmodel
