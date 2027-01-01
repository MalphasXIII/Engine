// What NemoChonk's work costs here, before its model is written. Weights are random blocks with the real shapes.
//   nemo_bench cpu              one MXFP4 expert on the Xeon, weights spread over RAM
//   nemo_bench gpu              one MXFP4 expert on the card
//   nemo_bench token PROFILE    the matrix work of whole passes: experts drawn from the usage counts in PROFILE,
//                               the most used ones in VRAM, the others on the Xeon, with the exchanges between both.
//                               Not in it: SSM recurrence, reading of the KV, norms, hyper-connections, sampling.
#include <windows.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <fstream>
#include <immintrin.h>

#include "../../vk/tests/util.h"
#include "eng/cpuexp/cpu_experts.h"
#include "eng/gops/dense.h"
#include "eng/par/pool.h"
#include "vk/keep_awake.h"

using namespace vkt;
using namespace eng;
using Clock = std::chrono::steady_clock;

namespace {

constexpr uint32_t kLat = 768, kFfn = 4096, kDim = 3072, kExperts = 512, kActive = 10, kVocab = 262144;
constexpr uint64_t kUp = kLat / 32 * 17ull * kFfn, kExpert = 2 * kUp;   // up and down have the same size
double ms(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }
double med(std::vector<double> v, double q = .5) { std::sort(v.begin(), v.end()); return v[static_cast<size_t>(q * static_cast<double>(v.size() - 1) + .5)]; }

struct Ram {
    uint8_t* p;
    uint64_t count;
    explicit Ram(uint64_t bytes) : p(static_cast<uint8_t*>(VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE))), count(bytes / kExpert) {
        if (!p) { std::printf("FATAL VirtualAlloc\n"); std::exit(1); }
        Rng r(1);
        std::vector<uint8_t> w(kExpert * 4);
        random_weights(WType::MXFP4, w.data(), w.size(), r);
        for (uint64_t i = 0; i < count; ++i) std::memcpy(p + i * kExpert, w.data() + (i % 4) * kExpert, kExpert);
    }
    ~Ram() { VirtualFree(p, 0, MEM_RELEASE); }
    const uint8_t* at(uint64_t i) const { return p + i % count * kExpert; }
};

// Experts without a gate: down(max(0, up x)^2). The activation is a guess; its cost is negligible.
class Latent {
public:
    static constexpr int kMaxJobs = 48, kMaxPos = 4;
    struct Job { const uint8_t* w; uint32_t mask; };
    explicit Latent(par::Pool& p) : pool_(p), xq_(kMaxPos), hq_(kMaxJobs * kMaxPos), h_(size_t{kMaxJobs} * kMaxPos * kFfn), y_(size_t{kMaxJobs} * kMaxPos * kLat), work_(kMaxJobs) {}
    void start(const float* x, uint32_t npos, const std::vector<Job>& jobs) {
        n_ = static_cast<int64_t>(jobs.size()), npos_ = npos;
        for (uint32_t v = 0; v < npos; ++v) xq_[v].quantize(x + v * kLat, kLat);
        for (int64_t j = 0; j < n_; ++j) {
            Work& w = work_[j];
            w.w = jobs[j].w, w.count = 0;
            for (uint32_t v = 0; v < npos; ++v) if (jobs[j].mask >> v & 1) w.x[w.count] = xq_[v].view(), w.pos[w.count++] = v;
            w.left.store(kUpBands), w.ready.store(false);
        }
        next_.store(0), left_.store(n_ * kDownBands);
        pool_.start(n_ * (kUpBands + kDownBands), [](void* s, int64_t, int) { static_cast<Latent*>(s)->step(); }, this);
    }
    void finish(float* out) {
        pool_.finish();
        std::fill_n(out, npos_ * kLat, 0.0f);
        for (int64_t j = 0; j < n_; ++j)
            for (int v = 0; v < work_[j].count; ++v)
                for (uint32_t i = 0; i < kLat; ++i) out[work_[j].pos[v] * kLat + i] += 0.1f * y_[(j * kMaxPos + v) * kLat + i];
    }

private:
    static constexpr int64_t kUpBands = 16, kDownBands = 6;
    struct Work {
        const uint8_t* w = nullptr;
        int count = 0;
        uint32_t pos[kMaxPos] = {};
        quant::ActivationView x[kMaxPos], h[kMaxPos];
        std::atomic<int64_t> left{0};
        std::atomic<bool> ready{false};
    };
    void step() {
        const int64_t t = next_.fetch_add(1);
        const bool up = t < n_ * kUpBands;
        const int64_t d = up ? t : t - n_ * kUpBands, per = up ? kUpBands : kDownBands, j = d / per, band = d % per;
        Work& w = work_[j];
        float* y[kMaxPos];
        if (up) {
            constexpr int64_t rows = kFfn / kUpBands;
            for (int v = 0; v < w.count; ++v) y[v] = &h_[(j * kMaxPos + v) * kFfn + band * rows];
            fn_(w.w + band * rows * (kLat / 32 * 17), rows, w.x, w.count, y);
            if (w.left.fetch_sub(1) != 1) return;
            for (int v = 0; v < w.count; ++v) {
                float* h = &h_[(j * kMaxPos + v) * kFfn];
                for (uint32_t i = 0; i < kFfn; ++i) h[i] = h[i] > 0 ? h[i] * h[i] : 0;
                hq_[j * kMaxPos + v].quantize(h, kFfn);
                w.h[v] = hq_[j * kMaxPos + v].view();
            }
            w.ready.store(true);
        } else {
            while (!w.ready.load(std::memory_order_acquire)) _mm_pause();
            constexpr int64_t rows = kLat / kDownBands;
            for (int v = 0; v < w.count; ++v) y[v] = &y_[(j * kMaxPos + v) * kLat + band * rows];
            fn_(w.w + kUp + band * rows * (kFfn / 32 * 17), rows, w.h, w.count, y);
        }
    }
    par::Pool& pool_;
    quant::MatVecI8Fn fn_ = cpuexp::kernel(quant::Type::MXFP4, quant::best_isa());
    std::vector<quant::Activation> xq_, hq_;
    std::vector<float> h_, y_;
    std::vector<Work> work_;
    std::atomic<int64_t> next_{0}, left_{0};
    int64_t n_ = 0;
    uint32_t npos_ = 0;
};

int bench_cpu() {
    const Ram ram(6ull << 30);
    std::vector<float> x(size_t{Latent::kMaxPos} * kLat), out(x.size());
    Rng r(2);
    for (float& v : x) v = r.normal();
    std::printf("expert %.3f MB\nthreads experts positions  ms/expert  [p10 .. p90]  GB/s\n", kExpert / 1e6);
    for (int threads : {4, 8, 1}) {
        par::Pool pool({threads});
        pool.set_spin(2000);
        Latent cpu(pool);
        uint64_t at = 0;
        for (int experts : {1, 2, 3, 5, 10})
            for (uint32_t npos : {1u, 2u, 4u}) {
                std::vector<double> t;
                for (int k = 0; k < 300; ++k) {
                    std::vector<Latent::Job> jobs;
                    for (int e = 0; e < experts; ++e) jobs.push_back({ram.at(at += 7), (1u << npos) - 1});
                    const auto t0 = Clock::now();
                    cpu.start(x.data(), npos, jobs);
                    cpu.finish(out.data());
                    if (k > 10) t.push_back(ms(t0) / experts);
                }
                std::printf("%7d %7d %9u  %9.3f  [%.3f .. %.3f]  %.1f\n", threads, experts, npos, med(t), med(t, .1), med(t, .9), kExpert / 1e6 / med(t));
            }
    }
    return 0;
}

struct Card {
    std::unique_ptr<Device> d;
    std::unique_ptr<Kernels> k;
    std::unique_ptr<KeepAwake> awake;
    std::unique_ptr<gops::DenseRunner> run;
    std::vector<Buffer> pages;
    uint64_t used = 0;
    Buffer pattern, x, sink;
    uint64_t sunk = 0;
    static constexpr uint64_t kPage = 256ull << 20, kSink = 64ull << 20, kPattern = 64ull << 20;

    Card() {
        DeviceOptions o;
        o.vram_cap = 15ull << 30;
        o.vram_reserve = 256ull << 20;
        d = must(Device::create(o), "device");
        k = must(Kernels::create(*d), "kernels");
        awake = must(KeepAwake::create(*d), "awake");
        run = must(gops::DenseRunner::create(*k, {128, 32ull << 20, 4}), "dense");
        x = must(d->buffer(8 * 12288 * 4, Memory::Device, "x"), "x");
        sink = must(d->buffer(kSink, Memory::Device, "sink"), "sink");
        pattern = must(d->buffer(kPattern, Memory::Upload, "pattern"), "pattern");
        Rng r(3);
        std::vector<float> h(8 * 12288);
        for (float& v : h) v = r.normal();
        std::memcpy(pattern.mapped(), h.data(), h.size() * 4);
        once([&](Cmd& c) { c.copy(pattern, 0, x, 0, h.size() * 4); });
    }
    template <class F> void once(F&& f) {
        Cmd c = must(d->cmd(0), "cmd");
        must(c.begin(), "begin"); f(c); c.barrier(); must(c.end(), "end");
        must(d->wait(must(d->submit(0, c), "submit")), "wait");
    }
    // Room for a matrix; every byte is written, with valid blocks of its type.
    gops::Matrix matrix(WType t, uint32_t rows, uint32_t cols) {
        const uint64_t row = wtype_row_bytes(t, cols), bytes = row * rows;
        if (pages.empty() || used + bytes > pages.back().size()) pages.push_back(must(d->buffer(std::max(kPage, bytes), Memory::Device, "weights"), "weights")), used = 0;
        const uint64_t n = kPattern / 4352 * 4352;       // a whole number of blocks of every type used here
        if (filled_ != t) {
            std::vector<uint8_t> w(n);
            Rng r(4);
            random_weights(t, w.data(), n, r);
            std::memcpy(pattern.mapped(), w.data(), n);
            filled_ = t;
        }
        once([&](Cmd& c) { for (uint64_t o = 0; o < bytes; o += n) c.copy(pattern, 0, pages.back(), used + o, std::min(n, bytes - o)); });
        const gops::Matrix m{pages.back().address() + used, t, rows, cols};
        used += (bytes + 255) & ~255ull;
        return m;
    }
    uint64_t out(uint32_t floats) {
        const uint64_t bytes = (uint64_t{floats} * 4 + 255) & ~255ull;
        if (sunk + bytes > kSink) sunk = 0;
        return sink.address() + std::exchange(sunk, sunk + bytes);
    }
    void wave(Cmd& c, uint32_t npos, const std::vector<gops::Matrix>& m) {
        if (m.empty()) return;
        std::vector<gops::DenseRunner::Step> s;
        for (const auto& w : m) s.push_back({w, x.address(), out(w.rows * npos)});
        must(run->record(c, Act::I8, npos, s), "record");
    }

private:
    WType filled_ = WType::Q1_0;
};

int bench_gpu() {
    Card g;
    std::vector<gops::Matrix> up, down;
    for (int i = 0; i < 600; ++i) up.push_back(g.matrix(WType::MXFP4, kFfn, kLat)), down.push_back(g.matrix(WType::MXFP4, kLat, kFfn));
    std::printf("experts positions   ms/expert (card time)  [p10 .. p90]  GB/s\n");
    Cmd c = must(g.d->cmd(0), "cmd");
    size_t at = 0;
    for (int experts : {1, 3, 7, 10, 20})
        for (uint32_t npos : {1u, 2u, 4u}) {
            std::vector<double> t;
            for (int k = 0; k < 200; ++k) {
                g.awake->tick();
                std::vector<gops::Matrix> a, b;
                for (int e = 0; e < experts; ++e) a.push_back(up[(at += 7) % up.size()]), b.push_back(down[at % up.size()]);
                g.run->begin();
                must(c.begin(), "begin");
                c.timestamp(0); g.wave(c, npos, a); g.wave(c, npos, b); c.timestamp(1);
                must(c.end(), "end");
                must(g.d->wait(must(g.d->submit(0, c), "submit")), "wait");
                if (k > 20) t.push_back(must(c.seconds(0, 1), "time") * 1e3 / experts);
            }
            std::printf("%7d %9u  %9.4f  [%.4f .. %.4f]  %.0f\n", experts, npos, med(t), med(t, .1), med(t, .9), kExpert / 1e6 / med(t));
        }
    return finish(*g.d, Args(0, nullptr));
}

// Experts that stay in RAM and are read by the card through PCIe, alone and with the Xeon at work on others.
int bench_pcie() {
    Card g;
    const Ram ram(6ull << 30);
    const uint64_t bytes = 3ull << 30, count = bytes / kExpert;
    Buffer seen = must(g.d->import_host(ram.p, bytes), "import");
    par::Pool pool({8});
    pool.set_spin(2000);
    Latent cpu(pool);
    std::vector<float> x(size_t{Latent::kMaxPos} * kLat), out(x.size());
    Rng r(2);
    for (float& v : x) v = r.normal();
    Cmd c = must(g.d->cmd(0), "cmd");
    uint64_t at = 0;
    std::printf("card  xeon  positions  card: ms/expert  GB/s   xeon: ms/expert\n");
    for (int card : {0, 1, 2, 4})
        for (int xeon : {0, 4, 8})
            for (uint32_t npos : {1u, 3u}) {
                std::vector<double> t, tx;
                for (int k = 0; k < 150 && card + xeon; ++k) {
                    g.awake->tick();
                    std::vector<gops::Matrix> a, b;
                    for (int e = 0; e < card; ++e) {
                        const uint64_t w = seen.address() + (at += 7) % count * kExpert;
                        a.push_back({w, WType::MXFP4, kFfn, kLat}), b.push_back({w + kUp, WType::MXFP4, kLat, kFfn});
                    }
                    std::vector<Latent::Job> jobs;
                    for (int e = 0; e < xeon; ++e) jobs.push_back({ram.at(at += 7), (1u << npos) - 1});
                    Ticket ticket;
                    if (card) {
                        g.run->begin();
                        must(c.begin(), "begin");
                        c.timestamp(0); g.wave(c, npos, a); g.wave(c, npos, b); c.timestamp(1);
                        must(c.end(), "end");
                        ticket = must(g.d->submit(0, c), "submit");
                    }
                    const auto t0 = Clock::now();
                    if (xeon) { cpu.start(x.data(), npos, jobs); cpu.finish(out.data()); if (k > 20) tx.push_back(ms(t0) / xeon); }
                    if (card) { must(g.d->wait(ticket), "wait"); if (k > 20) t.push_back(must(c.seconds(0, 1), "time") * 1e3 / card); }
                }
                if (card + xeon) std::printf("%4d  %4d  %9u  %15.3f  %4.1f   %15.3f\n", card, xeon, npos, card ? med(t) : 0, card ? kExpert / 1e6 / med(t) : 0, xeon ? med(tx) : 0);
            }
    seen = {};
    return 0;
}

struct Layer {
    std::vector<gops::Matrix> mix1, mix2, ffn1, ffn2;   // waves
    gops::Matrix router, lat_down, lat_up, sh_up, sh_down;
    bool moe = false;
};

int bench_token(const Args& args) {
    std::ifstream f(args.rest.at(1), std::ios::binary);
    std::vector<char> raw((std::istreambuf_iterator<char>(f)), {});
    if (raw.size() != 20 + 41 * kExperts * 8) { std::printf("unexpected profile\n"); return 1; }
    std::vector<uint64_t> use(41 * kExperts);
    std::memcpy(use.data(), raw.data() + 20, use.size() * 8);
    const double vram_gib = std::stod(args.value("--vram", "9")), ram_gib = std::stod(args.value("--ram", "16"));
    const int passes = std::stoi(args.value("--passes", "150"));

    Card g;
    const auto q8 = [&](uint32_t cols, uint32_t rows) { return g.matrix(WType::Q8_0, rows, cols); };
    std::vector<Layer> layers(41);                       // 40 is the draft layer
    uint64_t shared = 0;
    for (int l = 0; l < 41; ++l) {
        Layer& y = layers[l];
        uint64_t sum = 0;
        for (uint32_t e = 0; e < kExperts; ++e) sum += use[l * kExperts + e];
        y.moe = sum > 0;
        static const int kv[] = {3, 7, 12, 17, 22, 27, 32, 36, 40};
        if (std::find(std::begin(kv), std::end(kv), l) != std::end(kv)) {
            y.mix1 = {q8(kDim, 4096), q8(kDim, 256), q8(kDim, 256), q8(kDim, 128), q8(kDim, 512)};
            y.mix2 = {q8(4096, kDim)};
        } else {
            y.mix1 = {q8(kDim, 3072), q8(kDim, 9216), q8(kDim, 4608), q8(kDim, 1536), q8(kDim, 24), q8(kDim, 72)};
            y.mix2 = {q8(1536, kDim)};
        }
        if (l < 2 || l == 38 || l == 39) y.ffn1 = {q8(kDim, 12288)}, y.ffn2 = {q8(12288, kDim)};
        if (y.moe) {
            y.router = g.matrix(WType::BF16, kExperts, kDim);
            y.lat_down = q8(kDim, kLat), y.lat_up = q8(kLat, kDim), y.sh_up = q8(kDim, kFfn), y.sh_down = q8(kFfn, kDim);
        }
    }
    const gops::Matrix head = q8(kDim, kVocab);
    for (const Buffer& b : g.pages) shared += b.size();
    std::printf("shared matrices: %.2f GiB of pages\n", static_cast<double>(shared) / (1 << 30));

    // The most used experts of the 28 main layers and of the draft layer go to VRAM.
    std::vector<uint32_t> order;
    for (uint32_t i = 0; i < use.size(); ++i) if (layers[i / kExperts].moe) order.push_back(i);
    std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return use[a] > use[b]; });
    std::vector<std::pair<gops::Matrix, gops::Matrix>> slot;
    std::vector<int> where(use.size(), -1);
    const auto room = static_cast<size_t>(vram_gib * (1ull << 30) / static_cast<double>(kExpert));
    for (size_t i = 0; i < room; ++i) {
        where[order[i]] = static_cast<int>(i);
        slot.push_back({g.matrix(WType::MXFP4, kFfn, kLat), g.matrix(WType::MXFP4, kLat, kFfn)});
    }
    const auto mb = g.d->budget();
    std::printf("%zu experts in VRAM, %.2f GiB allocated of a budget of %.2f\n", room, static_cast<double>(mb.ours) / (1 << 30), static_cast<double>(mb.budget) / (1 << 30));
    const Ram ram(static_cast<uint64_t>(ram_gib * (1ull << 30)));

    par::Pool pool({std::stoi(args.value("--threads", "4"))});
    pool.set_spin(2000);
    Latent cpu(pool);
    Buffer back = must(g.d->buffer(kVocab * 4 * 4 + 65536, Memory::Readback, "back"), "back"), up = must(g.d->buffer(1 << 20, Memory::Upload, "up"), "up");
    std::vector<Cmd> cmds;
    for (int i = 0; i < 8; ++i) cmds.push_back(must(g.d->cmd(0), "cmd"));
    size_t next = 0;
    std::vector<Ticket> last(4);
    // Every command buffer takes a frame of the dense runner: the one used four before must be done.
    const auto open = [&]() -> Cmd& {
        must(g.d->wait(last[next % 4]), "wait");
        g.awake->tick();
        g.run->begin();
        Cmd& c = cmds[next % 4];
        must(c.begin(), "begin");
        return c;
    };
    const auto send = [&](Cmd& c) { c.barrier(); must(c.end(), "end"); return last[next++ % 4] = must(g.d->submit(0, c), "submit"); };
    double wait_card = 0, wait_xeon = 0;
    const auto poll = [&](Ticket t) { const auto t0 = Clock::now(); while (!g.d->done(t)) _mm_pause(); wait_card += ms(t0); };

    Rng r(11);
    std::vector<double> cum(use.size());
    for (int l = 0; l < 41; ++l) { double s = 0; for (uint32_t e = 0; e < kExperts; ++e) cum[l * kExperts + e] = s += static_cast<double>(use[l * kExperts + e]); }
    const auto draw = [&](int l) {                       // 10 distinct experts, in proportion to their use
        std::vector<uint32_t> v;
        while (v.size() < kActive) {
            const double* c = &cum[l * kExperts];
            const double u = c[kExperts - 1] * static_cast<double>(r.bits() >> 11) * 0x1p-53;
            const auto e = static_cast<uint32_t>(std::upper_bound(c, c + kExperts, u) - c);
            if (std::find(v.begin(), v.end(), e) == v.end()) v.push_back(e);
        }
        return v;
    };
    uint64_t on_card = 0, on_xeon = 0, cursor = 0;
    std::vector<float> out(4 * kLat);
    // One pass over layers [from, to), then the output matrix and the copy of the logits.
    const auto pass = [&](int from, int to, uint32_t npos) {
        Cmd* c = &open();
        const auto mixer = [&](const Layer& y) { g.wave(*c, npos, y.mix1); g.wave(*c, npos, y.mix2); g.wave(*c, npos, y.ffn1); g.wave(*c, npos, y.ffn2); };
        for (int l = from; l < to; ++l) {
            const Layer& y = layers[l];
            mixer(y);
            if (!y.moe) continue;
            g.wave(*c, npos, {y.router, y.lat_down});
            c->copy(g.sink, 0, back, 0, npos * (kExperts + kLat) * 4);
            const Ticket t = send(*c);
            poll(t);
            std::vector<uint32_t> mask(kExperts);
            for (uint32_t p = 0; p < npos; ++p) for (uint32_t e : draw(l)) mask[e] |= 1u << p;
            std::vector<gops::Matrix> a[5], b[5];
            std::vector<Latent::Job> jobs;
            for (uint32_t e = 0; e < kExperts; ++e) {
                if (!mask[e]) continue;
                const int s = where[l * kExperts + e];
                const int n = std::popcount(mask[e]);
                if (s < 0) jobs.push_back({ram.at(cursor += 13), mask[e]}), ++on_xeon;
                else a[n].push_back(slot[s].first), b[n].push_back(slot[s].second), ++on_card;
            }
            const float* x = reinterpret_cast<const float*>(static_cast<const char*>(back.mapped()));
            std::vector<float> in(npos * kLat);
            for (size_t i = 0; i < in.size(); ++i) in[i] = std::isfinite(x[i]) && std::fabs(x[i]) < 1e6f ? x[i] : 1.0f;
            if (!jobs.empty()) cpu.start(in.data(), npos, jobs);
            c = &open();                                 // the card's experts and the shared one meanwhile
            g.wave(*c, npos, {y.sh_up});
            for (uint32_t n = 1; n <= npos; ++n) g.wave(*c, n, a[n]);
            g.wave(*c, npos, {y.sh_down});
            for (uint32_t n = 1; n <= npos; ++n) g.wave(*c, n, b[n]);
            send(*c);
            if (!jobs.empty()) { const auto t0 = Clock::now(); cpu.finish(out.data()); wait_xeon += ms(t0); std::memcpy(up.mapped(), out.data(), npos * kLat * 4); }
            c = &open();
            c->copy(up, 0, g.sink, 0, npos * kLat * 4);
            c->barrier();
            g.wave(*c, npos, {y.lat_up});
        }
        g.sunk = 0;
        g.wave(*c, npos, {head});
        c->copy(g.sink, 0, back, 0, uint64_t{npos} * kVocab * 4);
        poll(send(*c));
    };
    for (int round = 0; round < 2; ++round)
        for (uint32_t npos : {1u, 2u, 3u, 4u}) {
            std::vector<double> main, draft;
            for (int k = 0; k < passes + 10; ++k) {
                if (k == 10) on_card = on_xeon = 0, wait_card = wait_xeon = 0;
                auto t0 = Clock::now();
                for (uint32_t i = 1; i < npos; ++i) pass(40, 41, 1);
                const double a = ms(t0);
                t0 = Clock::now();
                pass(0, 40, npos);
                if (k >= 10) draft.push_back(a), main.push_back(ms(t0));
            }
            std::printf("%u position(s): drafts %5.1f ms, pass %5.1f ms [%.1f .. %.1f]; experts on card %.0f, on Xeon %.0f; waiting for the card %.1f ms, for the Xeon %.1f\n", npos,
                        med(draft), med(main), med(main, .1), med(main, .9), double(on_card) / passes, double(on_xeon) / passes, wait_card / passes, wait_xeon / passes);
        }
    return finish(*g.d, Args(0, nullptr));
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const Args a(argc, argv);
    if (a.has("cpu")) return bench_cpu();
    if (a.has("gpu")) return bench_gpu();
    if (a.has("pcie")) return bench_pcie();
    if (a.has("token")) return bench_token(a);
    std::printf("usage: nemo_bench cpu | gpu | pcie | token PROFILE [--vram GiB] [--ram GiB] [--passes N]\n");
    return 1;
}
