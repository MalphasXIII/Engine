#include "eng/nemo/fast.h"

#include <windows.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <deque>
#include <fstream>
#include <immintrin.h>
#include <functional>
#include <map>
#include <tuple>
#include <numeric>
#include <stdexcept>
#include <string>

#include "eng/gops/dense.h"
#include "eng/gops/stream_ops.h"
#include "eng/model/sources.h"
#include "block.h"
#include "dflash.h"
#include "internal.h"
#include "columns.h"
#include "latent.h"
#include "screen.h"
#include "shaders_embedded.h"
#include "vk/keep_awake.h"
#include "vk/transfer.h"

namespace eng::nemo {
namespace {

using Clock = std::chrono::steady_clock;
using u32 = std::uint32_t;
using u64 = std::uint64_t;

// The shaders are written for these sizes.
constexpr u32 kDim = 3072, kHeads = 16, kHead = 256, kIndexHeads = 4, kIndex = 128, kTop = 2048, kGroups = 24, kKey = 128, kValue = 64;
constexpr u32 kInner = kGroups * kValue, kConv = 16896, kLat = Latent::kIn, kFfn = Latent::kHidden, kExperts = 512, kVocab = 262144;
constexpr u32 kSections = DFlash::kFeatures, kFinal = kSections - 1;   // rows kept for the drafters; the last kind is the final hidden row
constexpr u32 kSlots = Fast::kMaxBatch + 1, kRing = 16, kFrames = 8, kUses = Fast::kMaxBatch * Fast::kActive;
constexpr u32 kStages = 16;                              // experts on their way to the card
constexpr u64 kPage = 256ull << 20, kUpBytes = kLat / 32 * 17ull * kFfn, kExpert = 2 * kUpBytes;

double ms(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }
void must(const vk::Status& s, const char* what) {
    if (!s.ok()) throw std::runtime_error(std::string("nemochonk, ") + what + ": " + vk::err_name(s.err) + " " + s.msg);
}
template <class T>
T must(vk::Result<T> r, const char* what) {
    must(r.status(), what);
    return std::move(*r);
}

constexpr std::size_t kReadBytes = 1u << 20;
constexpr u64 kGroupBytes = columns::kGroup * columns::kRowBytes;
constexpr std::int64_t kRowGroups = columns::kRows / columns::kGroup;

// A file of the model seen as memory: the system keeps in RAM what is used, across runs of the program.
class Mapping {
public:
    explicit Mapping(const std::filesystem::path& p) : path(p) {
        file_ = CreateFileW(p.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (file_ != INVALID_HANDLE_VALUE) map_ = CreateFileMappingW(file_, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (map_) data_ = static_cast<const std::uint8_t*>(MapViewOfFile(map_, FILE_MAP_READ, 0, 0, 0));
        if (!data_) { close(); throw std::runtime_error("cannot map " + p.string()); }
    }
    Mapping(Mapping&& o) noexcept : path(std::move(o.path)), file_(std::exchange(o.file_, INVALID_HANDLE_VALUE)), map_(std::exchange(o.map_, nullptr)), data_(std::exchange(o.data_, nullptr)) {}
    Mapping& operator=(Mapping&&) = delete;
    ~Mapping() { close(); }
    const std::uint8_t* data() const { return data_; }
    std::filesystem::path path;
    u64 size() const { LARGE_INTEGER n{}; GetFileSizeEx(file_, &n); return static_cast<u64>(n.QuadPart); }
    void read_through(u64 at, u64 bytes) const {
        thread_local std::vector<char> b(kReadBytes);
        for (u64 end = at + bytes; at < end;) {
            OVERLAPPED o{};
            o.Offset = static_cast<DWORD>(at), o.OffsetHigh = static_cast<DWORD>(at >> 32);
            DWORD n = 0;
            if (!ReadFile(file_, b.data(), static_cast<DWORD>(std::min<u64>(b.size(), end - at)), &n, &o) || !n) throw std::runtime_error("cannot read the model");
            at += n;
        }
    }

private:
    void close() {
        if (data_) UnmapViewOfFile(data_);
        if (map_) CloseHandle(map_);
        if (file_ != INVALID_HANDLE_VALUE) CloseHandle(file_);
    }
    HANDLE file_ = INVALID_HANDLE_VALUE, map_ = nullptr;
    const std::uint8_t* data_ = nullptr;
};

struct Mixer { float read[3], mix[9], write[3]; };
struct Layer {
    bool attention = false, moe = false, dense = false;
    Mixer attn{}, ffn{};
    float moe_read[3] = {};
    u64 norm = 0, ffn_norm = 0, pre_norm = 0, routed_norm = 0;
    gops::Matrix q, k, v, o, gate, alpha, beta, ik, iq, iw, up, down, router, lat_down, lat_up;
    u64 conv = 0, a = 0, dt = 0, out_norm = 0, ik_w = 0, ik_b = 0, iq_w = 0, iq_b = 0;
    u64 state = 0, ring = 0;                               // recurrent
    u64 keys = 0, values = 0, index = 0;                   // attention
    std::vector<float> bias;
    const std::uint8_t *up_exps = nullptr, *down_exps = nullptr;
    const std::uint8_t* columns = nullptr;                 // the second matrices as in columns.h; down_exps is then not read again
};

struct Term { u64 src; float weight; u32 pad; };           // as in accumulate.comp
struct Sum { Term terms[kUses + Fast::kMaxBatch]; u32 ranges[Fast::kMaxBatch + 1], pad[3]; };

enum SmallOp : u32 { kActivate, kAdd, kCopies, kConcat, kSmallOps };

}  // namespace

struct Fast::Impl {
    Config c;
    FastOptions opt;
    std::vector<Mapping> files;
    std::unique_ptr<vk::Device> dev;
    std::unique_ptr<vk::Kernels> kernels;
    std::unique_ptr<vk::KeepAwake> awake;
    std::unique_ptr<gops::DenseRunner> dense, dense_kept;
    gops::DenseRunner* runner = nullptr;                  // the one mul() records with
    std::unique_ptr<gops::StreamOps> ops;
    gattn::TopK top;
    vk::Pipeline hc_read, hc_sum, hc_write, small[kSmallOps], conv, delta, ssm_out, layer_norm, kv_put, index_score, attn_score, attn_sum;
    std::vector<vk::Buffer> pages;
    u64 page_used = 0;
    vk::Buffer state, scratch, taps, sums, feed, back;
    std::vector<Layer> layers;
    gops::Matrix head, head_few, eh;
    std::unique_ptr<Screen> screen;
    static constexpr u32 kDraftScreen = 96;                // tokens of a proposal computed with the true weights
    u64 out_norm = 0, enorm = 0, hnorm = 0, shared_norm = 0;
    float head_read[3] = {};
    const std::uint8_t* embed = nullptr;
    quant::Type embed_type{};

    // Experts: where[layer * 512 + expert] is a slot of the card, or -1.
    std::vector<vk::Buffer> expert_pages;
    std::vector<u64> slots;
    std::vector<std::int32_t> where;
    u64 per_page = 0;
    std::vector<u32> owner;                                // expert of each slot, the one arriving included
    struct Move { u32 expert = 0, slot = 0; u64 copied = 0; bool sent = false; vk::Ticket ticket; vk::Cmd cmd; };
    std::array<Move, kStages> stages;
    std::vector<u32> free_stages;
    std::deque<u32> moving;                                // stages in use, oldest first
    vk::Buffer staging;
    // Rolling counter.
    using Uses = std::vector<u32>;                         // experts of one token
    std::deque<Uses> recent;
    std::vector<Uses> last_pass;                           // of each position of the last pass, not counted yet
    u32 last_first = 0;
    std::vector<u32> used, candidates;
    std::vector<float> prior, score;

    std::unique_ptr<par::Pool> pool;
    std::unique_ptr<Latent> xeon;
    std::unique_ptr<DFlash> drafter;
    DFlash::Shape drafts;                                  // of the drafter, known before it is loaded
    u32 drafted = 0;                                       // positions the drafter has read
    std::array<vk::Cmd, kFrames> cmds;
    std::array<vk::Ticket, kFrames> tickets{};
    std::size_t next = 0;
    vk::Act act = vk::Act::I8;
    u32 size = 0, last_batch = 0;
    Watch watch;
    FastStats stats;

    // Scratch areas, all for 8 positions.
    u64 streams = 0, x = 0, u = 0, r = 0, m[6] = {}, mixed = 0, inner = 0, y = 0, h = 0, shared = 0, router = 0, latent = 0, routed = 0, raised = 0;
    u64 xn = 0, scores = 0, sort_keys = 0, ids = 0, counts = 0, exp_h = 0, exp_y = 0, base = 0, both = 0, features = 0, projected = 0;

    // ---- loading ----

    const std::uint8_t* bytes(const gguf::Tensor& t) const { return files[t.file].data() + t.offset; }

    Impl(const gguf::Model& model, const FastOptions& o) : c(Config::from_gguf(model)), opt(o) {
        const bool known = c.dim == kDim && c.streams == 3 && c.heads == kHeads && c.head_dim == kHead && c.index_heads == kIndexHeads && c.index_dim == kIndex &&
                           c.index_top_k == kTop && c.groups == kGroups && c.key_dim == kKey && c.value_dim == kValue && c.steps == 3 && c.taps == 4 &&
                           c.conv_channels() == kConv && c.latent == kLat && c.experts == kExperts && c.active == kActive && c.vocab == kVocab && c.draft;
        if (!known) throw gguf::Error("nemochonk: sizes the fast version is not written for");
        opt.context = (std::max(opt.context, 256u) + 63) / 64 * 64;
        if (!opt.dflash.empty()) drafts = DFlash::shape_of(opt.dflash);
        act = o.exact_inputs ? vk::Act::F32 : vk::Act::I8;
        for (const auto& f : model.files()) files.emplace_back(f.path);

        vk::DeviceOptions d;
        d.validation = o.validation;
        d.vram_cap = 15ull << 30, d.vram_reserve = 200ull << 20;
        dev = must(vk::Device::create(d), "device");
        kernels = must(vk::Kernels::create(*dev), "kernels");
        awake = must(vk::KeepAwake::create(*dev), "clock");
        dense = must(gops::DenseRunner::create(*kernels, {192, 8ull << 20, kFrames}), "products"), runner = dense.get();
        gops::Shape shape;
        shape.dim = kDim, shape.norm_eps = c.rms_eps;
        ops = must(gops::StreamOps::create(*kernels, shape), "norms");
        must(top.create(*dev, opt.context + kMaxBatch), "selection");
        const auto make = [&](vk::Pipeline& p, std::span<const u32> code, u32 push, const char* name, std::vector<std::pair<u32, u32>> k = {}) {
            p = must(dev->pipeline({code, push, std::move(k), 64, name}), name);
        };
        make(hc_read, spirv_hc_read, 40, "hc_read"), make(hc_sum, spirv_hc_sum, 40, "hc_sum"), make(hc_write, spirv_hc_write, 64, "hc_write");
        for (u32 i = 0; i < kSmallOps; ++i) make(small[i], spirv_small, 32, "small", {{0, i}});
        make(conv, spirv_conv, 56, "conv"), make(delta, spirv_delta, 72, "delta"), make(ssm_out, spirv_ssm_out, 36, "ssm_out");
        make(layer_norm, spirv_layer_norm, 40, "layer_norm"), make(kv_put, spirv_kv_put, 28, "kv_put"), make(index_score, spirv_index_score, 44, "index_score");
        make(attn_score, spirv_attn_score, 44, "attn_score"), make(attn_sum, spirv_attn_sum, 44, "attn_sum");
        for (auto& k : cmds) k = must(dev->cmd(0), "commands");

        pool = std::make_unique<par::Pool>(par::Config{o.threads});
        const auto t0 = Clock::now();
        find_experts(model);
        find_items(model);
        touch(true);
        plan();
        memory();
        weights(model);
        if (!opt.dflash.empty()) drafter = std::make_unique<DFlash>(opt.dflash, drafts, *kernels, *dense, opt.dflash_exact), loaded(FastOptions::kDraft, ~0ull);
        stats.load_shared = ms(t0);
        experts();
        stats.load_experts = ms(t0) - stats.load_shared;
        opt.progress = {}, items.clear();
        pool->set_spin(2000);
        xeon = std::make_unique<Latent>(*pool);
    }
    ~Impl() {
        if (last_sent.value) (void)dev->wait(last_sent);
        for (const auto& t : tickets) if (t.value) (void)dev->wait(t);
        for (const Move& v : stages) if (v.ticket.value) (void)dev->wait(v.ticket);
    }

    // The pass between two choices of experts is two command buffers: `head`, the end of the experts of the layer
    // before, the layers without experts and the router; `side`, the mixer and the shared expert. Most do not depend on
    // the position (it is read from memory), only on how many are read: they are recorded once and sent again.
    struct Kept { std::array<vk::Cmd, kMaxBatch> head, side; bool keep_head = false, keep_side = false; };
    std::vector<int> chosen_layers;                        // those with experts
    std::vector<Kept> kept;
    vk::Ticket last_sent;
    std::unique_ptr<vk::Transfers> saver;
    bool fixed(int l) const { return !c.attention[static_cast<std::size_t>(l)] && !(taps_of(l)); }
    // Which of the rows kept for the drafter layer l gives, -1 = none; c.n_layers: the final hidden row.
    int section_of(int l) const {
        const auto at = std::find(drafts.taps.begin(), drafts.taps.end(), static_cast<u32>(l));
        return opt.dflash.empty() || at == drafts.taps.end() ? -1 : static_cast<int>(at - drafts.taps.begin());
    }
    bool taps_of(int l) const { return section_of(l) >= 0; }
    bool keeps_final() const { return opt.dflash.empty() || section_of(c.n_layers) >= 0; }
    void plan() {
        for (int l = 0; l < c.n_layers; ++l) if (c.expert_ffn[static_cast<std::size_t>(l)]) chosen_layers.push_back(l);
        kept.resize(chosen_layers.size());
        for (std::size_t i = 0; i < kept.size(); ++i) {
            kept[i].keep_side = fixed(chosen_layers[i]), kept[i].keep_head = i > 0;
            for (int l = i ? chosen_layers[i - 1] + 1 : 0; l < chosen_layers[i]; ++l) kept[i].keep_head &= fixed(l);
        }
        if (opt.reuse) dense_kept = must(gops::DenseRunner::create(*kernels, {16, 8ull << 20, static_cast<u32>(2 * kept.size() * kMaxBatch), true}), "products");
    }
    template <class F>
    vk::Cmd& once(vk::Cmd& k, F&& record) {
        if (k) return k;
        k = must(dev->cmd(0), "commands");
        dense_kept->begin();
        must(k.begin(), "commands");
        runner = dense_kept.get();
        record(k);
        runner = dense.get();
        k.barrier();
        must(k.end(), "commands");
        return k;
    }

    static constexpr u64 kFeed = u64{DFlash::kMaxRows} * kDim * 4;   // what the processor sends to one command buffer
    u64 now() const { return feed.address() + (kFrames + kept.size()) * kFeed; }   // the position, for the kept commands
    void at_position(u32 first) { std::memcpy(static_cast<char*>(feed.mapped()) + (kFrames + kept.size()) * kFeed, &first, 4); }
    void memory() {
        u64 n = 0;
        std::vector<std::pair<u64*, u64>> areas;
        const auto want = [&](u64& at, u64 floats) { areas.push_back({&at, n}), n += (floats * 4 + 255) & ~255ull; };
        const u64 b = kMaxBatch;
        want(streams, b * 3 * kDim), want(x, b * kDim), want(u, b * kDim), want(r, b * kDim);
        for (const auto [i, w] : {std::pair{0, 4096u}, {1, 9216u}, {2, 4608u}, {3, 1536u}, {4, 512u}, {5, 128u}}) want(m[i], b * w);
        want(mixed, b * kConv), want(inner, b * 4096), want(y, b * kDim), want(h, b * 12288), want(shared, b * kDim);
        want(router, b * kExperts), want(latent, b * kLat), want(routed, b * kLat), want(raised, b * kDim), want(xn, b * kDim);
        want(scores, b * kHeads * kTop), want(sort_keys, b * opt.context), want(ids, b * kTop), want(counts, b);
        want(exp_h, u64{kUses} * kFfn), want(exp_y, u64{kUses} * kLat), want(base, b * kDim), want(both, b * 2 * kDim);
        if (!opt.dflash.empty()) want(features, b * kSections * kDim), want(projected, DFlash::kMaxRows * DFlash::kRank);
        scratch = must(dev->buffer(n, vk::Memory::Device, "scratch"), "scratch");
        for (auto [at, off] : areas) *at = scratch.address() + off;
        taps = must(dev->buffer(u64{kSections} * kRing * kDim * 4, vk::Memory::Device, "hidden rows"), "hidden rows");
        sums = must(dev->buffer((kFrames + kept.size()) * sizeof(Sum), vk::Memory::DeviceMapped, "sums"), "sums");
        feed = must(dev->buffer((kFrames + kept.size()) * kFeed + 256, vk::Memory::Upload, "to the card"), "to the card");
        back = must(dev->buffer(u64{kMaxBatch} * (kVocab + kExperts + kLat + DFlash::kRank + kDim) * 4, vk::Memory::Readback, "from the card"), "from the card");
    }

    // The experts almost fill the RAM. Read in order, a model whose end is still in the cache of the system would push
    // it out to make room for its beginning: what is there already is claimed first, the rest is read after.
    std::vector<std::pair<const std::uint8_t*, bool>> parts;   // 512 KiB pieces of the experts; whether it is mapped yet
    static constexpr u64 kPiece = 512ull << 10;
    void find_experts(const gguf::Model& model) {
        for (int l = 0; l < c.n_layers + (opt.mtp ? 1 : 0); ++l)
            if (c.expert_ffn[static_cast<std::size_t>(l)])
                for (const char* n : {".ffn_down_exps.weight", ".ffn_up_exps.weight"}) {
                    if (by_columns && n[5] == 'd') continue;
                    const gguf::Tensor& t = model.at("blk." + std::to_string(l) + n);
                    expert_starts.push_back({bytes(t), l});
                    for (u64 o = 0; o + kPiece <= t.size; o += kPiece) parts.push_back({bytes(t) + o, false});
                }
    }
    // How far the loading is, for opt.progress.
    std::vector<FastOptions::Loaded> items;
    Clock::time_point told{};
    void find_items(const gguf::Model& model) {
        if (!opt.progress) return;
        const int blocks = c.n_layers + (opt.mtp ? 1 : 0);
        for (int l = 0; l < blocks; ++l) items.push_back({l});
        items.push_back({FastOptions::kOutput});
        for (const gguf::Tensor& t : model.tensors()) {
            if (t.name.starts_with("output")) items.back().total += t.size;
            else if (t.name.starts_with("blk."))
                if (const int l = std::atoi(t.name.c_str() + 4); l < blocks) items[static_cast<std::size_t>(l)].total += t.size;
        }
        if (!opt.dflash.empty()) items.push_back({FastOptions::kDraft, 0, std::filesystem::file_size(opt.dflash)});
        tell(true);
    }
    void tell(bool now) {
        if (!opt.progress || (!now && ms(told) < 100)) return;
        told = Clock::now();
        if (opt.progress(items)) throw std::runtime_error("loading given up");
    }
    void loaded(int layer, u64 bytes_) {
        for (auto& i : items) if (i.layer == layer) i.done = i.total - i.done > bytes_ ? i.done + bytes_ : i.total;
        tell(false);
    }
    int layer_of(const std::uint8_t* at) const {           // of a piece of experts
        for (const auto& [from, l] : expert_starts) if (at >= from && at < from + kExperts * kUpBytes) return l;
        return -100;
    }
    std::vector<std::pair<const std::uint8_t*, int>> expert_starts;
    // The pieces of one layer that are not there yet, by all the threads: the disk is faster with several reads at once.
    void touch(const Layer& a) {
        std::vector<std::size_t> missing;
        for (std::size_t i = 0; i < parts.size(); ++i)
            for (const std::uint8_t* from : {a.up_exps, a.columns ? nullptr : a.down_exps})
                if (from && !parts[i].second && parts[i].first >= from && parts[i].first < from + kExperts * kUpBytes) missing.push_back(i);
        pool->for_each(static_cast<std::int64_t>(missing.size()), [&](std::int64_t t, int) {
            const std::uint8_t* at = parts[missing[static_cast<std::size_t>(t)]].first;
            const Mapping& f = *std::find_if(files.begin(), files.end(), [&](const Mapping& m_) { return at >= m_.data() && at < m_.data() + m_.size(); });
            f.read_through(static_cast<u64>(at - f.data()), kPiece);
            volatile std::uint8_t sink = 0;
            for (u64 i = 0; i < kPiece; i += 4096) sink = sink + at[i];
        });
        for (std::size_t i : missing) parts[i].second = true, stats.load_read += static_cast<double>(kPiece) / 1e9, loaded(layer_of(parts[i].first), kPiece);
    }
    void touch(bool cached_only) {
        volatile std::uint8_t sink = 0;
        for (auto& [at, mapped] : parts) {
            if (mapped) continue;
            if (cached_only) {
                const auto t0 = Clock::now();
                sink = sink + at[kPiece / 2];
                if (ms(t0) > 0.04) continue;
            } else {
                const Mapping& f = *std::find_if(files.begin(), files.end(), [&, p = at](const Mapping& m_) { return p >= m_.data() && p < m_.data() + m_.size(); });
                f.read_through(static_cast<u64>(at - f.data()), kPiece);
            }
            for (u64 i = 0; i < kPiece; i += 4096) sink = sink + at[i];
            mapped = true, (cached_only ? stats.load_cached : stats.load_read) += static_cast<double>(kPiece) / 1e9;
            loaded(layer_of(at), kPiece);
        }
    }

    // The second matrices, turned into columns in memory of our own. Ordinary reads: the system may forget those pages.
    struct Release { void operator()(void* p) const { VirtualFree(p, 0, MEM_RELEASE); } };
    std::unique_ptr<std::uint8_t, Release> columns_memory;
    const bool by_columns = !std::getenv("ROWS") && columns::supported();
    void read_columns() {
        if (!by_columns) { touch(false); return; }
        static_assert(columns::kBytes == static_cast<std::int64_t>(kUpBytes));
        std::vector<Layer*> moe;
        for (Layer& a : layers) if (a.moe) moe.push_back(&a);
        columns_memory.reset(static_cast<std::uint8_t*>(VirtualAlloc(nullptr, moe.size() * kExperts * kUpBytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE)));
        if (!columns_memory) throw std::runtime_error("not enough memory for the experts");
        struct Worker { std::vector<std::uint8_t> rows; std::vector<std::ifstream> files; };
        std::vector<Worker> workers(static_cast<std::size_t>(pool->size()));
        std::atomic<bool> bad{false};
        for (std::size_t l = 0; l < moe.size(); ++l) {
        moe[l]->columns = columns_memory.get() + l * kExperts * kUpBytes;
        pool->for_each(kExperts, [&](std::int64_t e_, int w_) {
            const std::int64_t t = static_cast<std::int64_t>(l * kExperts) + e_;
            Worker& w = workers[static_cast<std::size_t>(w_)];
            if (w.files.empty()) {
                w.rows.resize(kUpBytes);
                for (const Mapping& f : files) w.files.emplace_back(f.path, std::ios::binary);
            }
            const std::uint8_t* at = moe[static_cast<std::size_t>(t) / kExperts]->down_exps + static_cast<u64>(t) % kExperts * kUpBytes;
            for (std::size_t i = 0; i < files.size(); ++i) {
                if (at < files[i].data() || at >= files[i].data() + files[i].size()) continue;
                w.files[i].seekg(at - files[i].data());
                if (!w.files[i].read(reinterpret_cast<char*>(w.rows.data()), static_cast<std::streamsize>(kUpBytes))) bad = true;
            }
            columns::from_rows(w.rows.data(), columns_memory.get() + static_cast<u64>(t) * kUpBytes);
        });
        touch(*moe[l]);
        loaded(static_cast<int>(moe[l] - layers.data()), kExperts * kUpBytes);
        }
        if (bad) throw std::runtime_error("cannot read the model");
    }

    // One command buffer, waited for.
    template <class F>
    void once(F&& f) {
        vk::Cmd& k = open();
        f(k);
        must(dev->wait(send(k)), "loading");
    }

    void weights(const gguf::Model& model) {
        vk::Transfers copy = must(vk::Transfers::create(*dev, 4, 16ull << 20), "transfers");
        const auto place = [&](const void* from, u64 n) {
            if (pages.empty() || page_used + n > pages.back().size()) pages.push_back(must(dev->buffer(std::max(kPage, n), vk::Memory::Device, "weights"), "weights")), page_used = 0;
            must(copy.upload(pages.back(), page_used, from, n), "weights");
            const u64 at = pages.back().address() + page_used;
            page_used = std::min(pages.back().size(), (page_used + n + 255) & ~255ull);
            return at;
        };
        const auto check = [](const gguf::Tensor& t, bool ok) { if (!ok) throw gguf::Error(t.name + ": unexpected type or shape"); };
        const auto host = [&](const std::string& name, u64 n) {
            const gguf::Tensor& t = model.at(name);
            std::vector<float> f(n);
            check(t, t.size == n * (t.type == gguf::Type::F32 ? 4 : 2) && (t.type == gguf::Type::F32 || t.type == gguf::Type::F16));
            if (t.type == gguf::Type::F32) std::memcpy(f.data(), bytes(t), t.size);
            else for (u64 i = 0; i < n; ++i) { std::uint16_t v; std::memcpy(&v, bytes(t) + 2 * i, 2); f[i] = quant::half_to_float(v); }
            return f;
        };
        const auto floats = [&](const std::string& name, u64 n) { const auto f = host(name, n); return place(f.data(), n * 4); };
        const auto matrix = [&](const std::string& name, u32 cols, u32 rows) {
            const gguf::Tensor& t = model.at(name);
            const auto type = static_cast<vk::WType>(t.type);
            check(t, t.dims.at(0) == cols && (type == vk::WType::Q8_0 || type == vk::WType::F32) && t.size == vk::wtype_row_bytes(type, cols) * rows);
            return gops::Matrix{place(bytes(t), t.size), type, rows, cols};
        };
        const gguf::Tensor& e = model.at("token_embd.weight");
        embed = bytes(e), embed_type = model::quant_type(e);
        check(e, e.size == static_cast<u64>(quant::row_bytes(embed_type, kDim)) * kVocab);
        if (opt.screen > 0) {
            const gguf::Tensor& t = model.at("output.weight");
            check(t, t.dims.at(0) == kDim && static_cast<vk::WType>(t.type) == vk::WType::Q8_0 && t.size == vk::wtype_row_bytes(vk::WType::Q8_0, kDim) * kVocab);
            screen = std::make_unique<Screen>(bytes(t), kVocab, kDim, *pool);
            head = {place(screen->copy.data(), screen->copy.size()), vk::WType::S2, kVocab, kDim};
            if (auto& list = opt.draft_words; !list.empty()) {   // those rows side by side
                while (list.size() % 64) list.push_back(list.back());
                const u64 row = Screen::row_bytes(kDim);
                std::vector<std::uint8_t> some(list.size() * row);
                for (std::size_t i = 0; i < list.size(); ++i) {
                    if (list[i] < 0 || list[i] >= kVocab) throw std::invalid_argument("draft_words: not a token");
                    std::memcpy(&some[i * row], screen->copy.data() + static_cast<u64>(list[i]) * row, row);
                }
                head_few = {place(some.data(), some.size()), vk::WType::S2, static_cast<u32>(list.size()), kDim};
            }
        } else head = matrix("output.weight", kDim, kVocab);
        loaded(FastOptions::kOutput, ~0ull);
        out_norm = floats("output_norm.weight", kDim);
        const auto small_floats = [&](const std::string& name, u64 n, float* to) { const auto f = host(name, n); std::copy(f.begin(), f.end(), to); };
        small_floats("hc_head_read.weight", 3, head_read);

        u64 bytes_state = 0;
        const u64 recurrent = (u64{kSlots} * kGroups * kKey * kValue + u64{kRing} * kConv) * 4, kv = u64{opt.context} * (2 * kHead + kIndex) * 2;
        const int blocks = c.n_layers + (opt.mtp ? 1 : 0);
        for (int l = 0; l < blocks; ++l) bytes_state += c.attention[l] ? kv : recurrent;
        state = must(dev->buffer(bytes_state, vk::Memory::Device, "conversation"), "conversation");
        u64 at = state.address();
        for (int l = 0; l < blocks; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            const bool trunk = l < c.n_layers;
            Layer a;
            const auto mixer = [&](const char* n, Mixer& to) {
                small_floats(p + "hc_" + n + "_read.weight", 3, to.read), small_floats(p + "hc_" + n + "_mix.weight", 9, to.mix);
                small_floats(p + "hc_" + n + "_write.weight", 3, to.write);
            };
            a.attention = c.attention[l], a.moe = c.expert_ffn[l] > 0, a.dense = c.dense_ffn[l] > 0;
            a.norm = floats(p + "attn_norm.weight", kDim);
            if (trunk) mixer("attn", a.attn);
            if (a.attention) {
                a.q = matrix(p + "attn_q.weight", kDim, 4096), a.k = matrix(p + "attn_k.weight", kDim, kHead), a.v = matrix(p + "attn_v.weight", kDim, kHead);
                a.o = matrix(p + "attn_output.weight", 4096, kDim), a.ik = matrix(p + "indexer.attn_k.weight", kDim, kIndex);
                a.iq = matrix(p + "indexer.attn_q_b.weight", kDim, kIndex * kIndexHeads), a.iw = matrix(p + "indexer.proj.weight", kDim, kIndexHeads);
                a.ik_w = floats(p + "indexer.k_norm.weight", kIndex), a.ik_b = floats(p + "indexer.k_norm.bias", kIndex);
                a.iq_w = floats(p + "indexer.q_norm.weight", kDim), a.iq_b = floats(p + "indexer.q_norm.bias", kDim);
                a.keys = at, a.values = a.keys + u64{opt.context} * kHead * 2, a.index = a.values + u64{opt.context} * kHead * 2;
                at += kv;
            } else {
                a.q = matrix(p + "attn_q.weight", kDim, kGroups * kKey), a.k = matrix(p + "attn_k.weight", kDim, 3 * kGroups * kKey);
                a.v = matrix(p + "attn_v.weight", kDim, 3 * kInner), a.gate = matrix(p + "attn_gate.weight", kDim, kInner), a.o = matrix(p + "attn_output.weight", kInner, kDim);
                a.alpha = matrix(p + "ssm_alpha.weight", kDim, kGroups), a.beta = matrix(p + "ssm_beta.weight", kDim, 3 * kGroups);
                a.a = floats(p + "ssm_a.weight", kGroups), a.dt = floats(p + "ssm_dt.bias", kGroups), a.out_norm = floats(p + "ssm_norm.weight", kInner);
                a.conv = floats(p + "ssm_conv1d.weight", 4ull * kConv);
                a.state = at, a.ring = at + u64{kSlots} * kGroups * kKey * kValue * 4;
                at += recurrent;
            }
            if (a.dense || a.moe) {
                a.ffn_norm = floats(p + "ffn_norm.weight", kDim);
                if (trunk) mixer("ffn", a.ffn);
                const std::string s = a.moe ? "_shexp.weight" : ".weight";
                const u32 f = static_cast<u32>(a.moe ? c.expert_ffn[l] : c.dense_ffn[l]);
                if (f != (a.moe ? kFfn : 12288u)) throw gguf::Error("nemochonk: unexpected network size");
                a.up = matrix(p + "ffn_up" + s, kDim, f), a.down = matrix(p + "ffn_down" + s, f, kDim);
            }
            if (a.moe) {
                a.router = matrix(p + "ffn_gate_inp.weight", kDim, kExperts), a.bias = host(p + "exp_probs_b.bias", kExperts);
                a.lat_down = matrix(p + "ffn_latent_down.weight", kDim, kLat), a.lat_up = matrix(p + "ffn_latent_up.weight", kLat, kDim);
                a.pre_norm = floats(p + "ffn_pre_exp_norm.weight", kDim), a.routed_norm = floats(p + "ffn_routed_norm.weight", kLat);
                if (trunk) small_floats(p + "hc_moe_read.weight", 3, a.moe_read);
                const auto part = [&](const char* n) {
                    const gguf::Tensor& t = model.at(p + n);
                    check(t, t.type == static_cast<gguf::Type>(vk::WType::MXFP4) && t.size == kUpBytes * kExperts);
                    return bytes(t);
                };
                a.up_exps = part("ffn_up_exps.weight"), a.down_exps = part("ffn_down_exps.weight");
            }
            if (!trunk) {
                eh = matrix(p + "nextn.eh_proj.weight", 2 * kDim, kDim), enorm = floats(p + "nextn.enorm.weight", kDim);
                hnorm = floats(p + "nextn.hnorm.weight", kDim), shared_norm = floats(p + "nextn.shared_head_norm.weight", kDim);
            }
            layers.push_back(std::move(a));
            if (!items.empty()) loaded(l, items[static_cast<std::size_t>(l)].total - (layers.back().moe ? 2 * kExperts * kUpBytes : 0));
        }
        must(dev->wait(must(copy.flush(), "weights"), ~0ull), "weights");
    }

    // The most used experts go to the card, the others are read into RAM.
    void experts() {
        const std::size_t all = layers.size() * kExperts;
        std::vector<u64> use(all);
        if (!opt.usage.empty()) {
            std::ifstream f(opt.usage, std::ios::binary);
            f.seekg(20);
            if (!f.read(reinterpret_cast<char*>(use.data()), static_cast<std::streamsize>(all * 8))) throw std::runtime_error("bad file of expert counts");
        }
        std::vector<u32> order;
        for (std::size_t l = 0; l < layers.size(); ++l) if (layers[l].moe) for (u32 e = 0; e < kExperts; ++e) order.push_back(static_cast<u32>(l * kExperts + e));
        std::stable_sort(order.begin(), order.end(), [&](u32 a, u32 b) { return use[a] > use[b]; });
        where.assign(all, -1);

        per_page = kPage / kExpert;
        const u64 page = per_page * kExpert;
        const auto b = dev->budget();
        const u64 free = std::min(b.budget - std::min(b.budget, b.usage), b.cap - b.ours), margin = u64{opt.margin_mib} << 20;
        u64 count = opt.expert_gib > 0 ? static_cast<u64>(opt.expert_gib * (1ull << 30) / static_cast<double>(kExpert)) : (free > margin ? free - margin : 0) / page * per_page;
        count = std::min<u64>(count, order.size());
        read_columns();
        std::vector<std::uint8_t> rows(kUpBytes);
        vk::Transfers copy = must(vk::Transfers::create(*dev, 4, 16ull << 20), "transfers");
        while (slots.size() < count) {
            auto b2 = dev->buffer(page, vk::Memory::Device, "experts");
            if (!b2.ok()) { if (slots.empty()) must(b2.status(), "experts"); break; }
            expert_pages.push_back(std::move(*b2));
            for (u64 i = 0; i < per_page && slots.size() < count; ++i) slots.push_back(expert_pages.back().address() + i * kExpert);
        }
        for (u32 s = 0; s < slots.size(); ++s) {
            const u32 e = order[s];
            const Layer& a = layers[e / kExperts];
            vk::Buffer& to = expert_pages[s / per_page];
            must(copy.upload(to, s % per_page * kExpert, a.up_exps + (e % kExperts) * kUpBytes, kUpBytes), "experts");
            const std::uint8_t* down = a.down_exps + (e % kExperts) * kUpBytes;
            if (a.columns) {
                pool->for_each(kRowGroups, [&](std::int64_t g, int) { columns::to_rows(a.columns + (e % kExperts) * kUpBytes, g, &rows[static_cast<u64>(g) * kGroupBytes]); });
                down = rows.data();
            }
            must(copy.upload(to, s % per_page * kExpert + kUpBytes, down, kUpBytes), "experts");
            where[e] = static_cast<std::int32_t>(s);
        }
        must(dev->wait(must(copy.flush(), "experts"), ~0ull), "experts");
        const double total = static_cast<double>(std::accumulate(use.begin(), use.end(), u64{0})) / static_cast<double>(kActive) / static_cast<double>(std::max<std::size_t>(1, order.size() / kExperts));
        prior.assign(all, 0), score.assign(all, 0), used.assign(all, 0), candidates = order;
        if (total > 0) for (std::size_t e = 0; e < all; ++e) prior[e] = 0.1f * static_cast<float>(static_cast<double>(use[e]) / total);
        owner.assign(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(slots.size()));
        if (opt.moves && opt.window) {
            staging = must(dev->buffer(kStages * kExpert, vk::Memory::Upload, "arriving experts"), "arriving experts");
            for (u32 i = 0; i < kStages; ++i) stages[i].cmd = must(dev->cmd(dev->transfer_queue()), "commands"), free_stages.push_back(i);
        }
    }

    // ---- which experts are on the card ----

    // Between two passes: counts the tokens kept from the last one, then replaces the experts of the card that are
    // used least by those used more. Nothing runs on the card, so a slot can be given away at once.
    void rebalance() {
        if (!opt.moves || !opt.window) return;
        u32 kept_ = 0;
        for (; kept_ < last_pass.size() && last_first + kept_ < size; ++kept_) {
            for (u32 e : last_pass[kept_]) ++used[e];
            recent.push_back(std::move(last_pass[kept_]));
            while (recent.size() > opt.window) { for (u32 e : recent.front()) --used[e]; recent.pop_front(); }
        }
        last_pass.clear();
        settle();
        const std::size_t budget = std::min<std::size_t>(std::size_t{opt.moves} * kept_, free_stages.size());
        if (!budget) return;
        const auto seen = static_cast<u32>(recent.size());
        const float unit = 1.0f / static_cast<float>(opt.early ? std::min(opt.window, std::max(opt.early, seen)) : opt.window);
        // The first layers with experts keep the card waiting longest: a use there can count for more.
        const u32 last = chosen_layers.size() > 3 ? static_cast<u32>(chosen_layers[2] + 1) * kExperts : 0;
        for (u32 e : candidates) score[e] = (static_cast<float>(used[e]) * unit + prior[e]) * (e < last ? opt.first_layers : 1.0f);
        std::vector<char> here(where.size());
        for (u32 e : owner) here[e] = 1;
        std::vector<u32> in, out;
        for (u32 e : candidates) if (!here[e] && used[e]) in.push_back(e);
        for (u32 i = 0; i < owner.size(); ++i) if (where[owner[i]] >= 0) out.push_back(i);   // not those still arriving
        const std::size_t n = std::min({budget, in.size(), out.size()});
        std::partial_sort(in.begin(), in.begin() + static_cast<std::ptrdiff_t>(n), in.end(), [&](u32 a, u32 b) { return score[a] > score[b]; });
        std::partial_sort(out.begin(), out.begin() + static_cast<std::ptrdiff_t>(n), out.end(), [&](u32 a, u32 b) { return score[owner[a]] < score[owner[b]]; });
        for (std::size_t i = 0; i < n && score[in[i]] > score[owner[out[i]]] + opt.move_margin; ++i) {
            const u32 slot = out[i], g = free_stages.back();
            free_stages.pop_back(), moving.push_back(g);
            where[owner[slot]] = -1, owner[slot] = in[i];
            stages[g].expert = in[i], stages[g].slot = slot, stages[g].copied = 0, stages[g].sent = false;
            ++stats.moves;
        }
    }
    // Experts that have arrived can be used.
    void settle() {
        while (!moving.empty()) {
            Move& v = stages[moving.front()];
            if (!v.sent || !dev->done(v.ticket)) return;
            where[v.expert] = static_cast<std::int32_t>(v.slot);
            free_stages.push_back(moving.front()), moving.pop_front();
        }
    }
    // A short piece of the copies under way, done while there is nothing else to do. False: nothing left.
    std::vector<std::uint8_t> group = std::vector<std::uint8_t>(kGroupBytes);
    bool carry() {
        for (u32 g : moving) {
            Move& v = stages[g];
            if (v.sent) continue;
            constexpr u64 piece = kGroupBytes;
            const Layer& a = layers[v.expert / kExperts];
            const u64 at = v.copied % kUpBytes, n = std::min(piece, kUpBytes - at);
            const std::uint8_t* from = (v.copied < kUpBytes ? a.up_exps : a.down_exps) + (v.expert % kExperts) * kUpBytes + at;
            if (v.copied >= kUpBytes && a.columns) columns::to_rows(a.columns + (v.expert % kExperts) * kUpBytes, static_cast<std::int64_t>(at / piece), group.data()), from = group.data();
            std::memcpy(static_cast<char*>(staging.mapped()) + g * kExpert + v.copied, from, n);
            if ((v.copied += n) == kExpert) {
                must(v.cmd.begin(), "commands");
                v.cmd.tag("move experts"), v.cmd.note(0, 0, kExpert);
                v.cmd.copy(staging, g * kExpert, expert_pages[v.slot / per_page], v.slot % per_page * kExpert, kExpert);
                must(v.cmd.end(), "commands");
                v.ticket = must(dev->submit(dev->transfer_queue(), v.cmd), "copy of an expert"), v.sent = true;
            }
            return true;
        }
        return false;
    }

    // ---- recording ----

    // Every command buffer takes a frame of the product runner: the one used kFrames before must be done.
    vk::Cmd& open() {
        const std::size_t f = next++ % kFrames;
        if (tickets[f].value) must(dev->wait(tickets[f]), "wait");
        awake->tick();
        dense->begin();
        must(cmds[f].begin(), "commands");
        return cmds[f];
    }
    std::size_t frame(const vk::Cmd& k) const { return static_cast<std::size_t>(&k - cmds.data()); }
    vk::Ticket send(vk::Cmd& k) {
        k.barrier();
        must(k.end(), "commands");
        const auto t0 = Clock::now();
        const vk::Ticket t = last_sent = tickets[frame(k)] = must(dev->submit(0, k), "submit");
        stats.submit += ms(t0);
        note("submit", t0);
        return t;
    }
    // One after the other; done: whether each is complete already (kept commands).
    vk::Ticket send(vk::Cmd& a, bool done_a, vk::Cmd& b, bool done_b) {
        if (!done_a) a.barrier(), must(a.end(), "commands");
        if (!done_b) b.barrier(), must(b.end(), "commands");
        vk::Cmd* const both_[2] = {&a, &b};
        const auto t0 = Clock::now();
        const vk::Ticket t = must(dev->submit_each(0, both_), "submit");
        stats.submit += ms(t0);
        note("submit", t0);
        last_sent = {t.queue, t.value + 1};
        if (!done_a) tickets[frame(a)] = t;
        if (!done_b) tickets[frame(b)] = last_sent;
        return t;
    }
    // Timeline of the thread that drives the pass.
    bool tracing = false, profiling = false;
    std::vector<Fast::Event> events;
    static double us(Clock::time_point t) { return std::chrono::duration<double, std::micro>(t.time_since_epoch()).count(); }
    void note(const char* what, Clock::time_point from, u64 ram = 0) { if (tracing) events.push_back({"driver", what, us(from), us(Clock::now()), 0, ram, 0, 0}); }

    void poll(vk::Ticket t) {
        const auto t0 = Clock::now();
        auto from = t0;
        while (!dev->done(t)) {
            const auto t1 = tracing ? Clock::now() : t0;
            if (!carry()) { _mm_pause(); continue; }
            if (tracing) note("wait card", from), events.back().end = us(t1), note("move experts", t1, kGroupBytes), from = Clock::now();
        }
        note("wait card", from);
        stats.wait_card += ms(t0);
        if (dev->lost()) throw std::runtime_error("the card stopped answering");
    }

    using Step = gops::DenseRunner::Step;
    void mul(vk::Cmd& k, u32 n, std::initializer_list<Step> s) { must(runner->record(k, act, n, std::span(s.begin(), s.size())), "products"); }
    template <class P>
    void run(vk::Cmd& k, const vk::Pipeline& p, const P& push, u32 bytes_, u32 gx, u32 gy = 1) { k.dispatch(p, &push, bytes_, gx, gy); }
    void norm(vk::Cmd& k, u64 from, u64 w, u32 width, u32 rows, u64 to, bool barrier = true) { must(ops->rms_norm(k, from, w, width, rows, to, barrier), "norm"); }
    void element(vk::Cmd& k, SmallOp op, u64 a, u64 b, u64 o, u32 count, u32 dim) {
        const struct { u64 a, b, o; u32 count, dim; } p{a, b, o, count, dim};
        run(k, small[op], p, 32, (count + 63) / 64);
    }
    void read(vk::Cmd& k, const float* w, u64 scale, u32 n, u64 to, bool barrier = true) {
        const struct { u64 s, w, o; float r[3], eps; } p{streams, scale, to, {w[0], w[1], w[2]}, c.rms_eps};
        run(k, hc_read, p, 40, n);
        if (barrier) k.barrier();
    }
    void sum_streams(vk::Cmd& k, u64 from, const float* w, u32 n, u64 to, u32 first, u32 ring, u32 stride) {
        const struct { u64 s, o; float r[3]; u32 first, ring, stride; } p{from, to, {w[0], w[1], w[2]}, first, ring, stride};
        run(k, hc_sum, p, 40, n);
    }
    void write(vk::Cmd& k, const Mixer& w, u64 from, u32 n) {
        struct { u64 s, y; float mix[9], w[3]; } p{streams, from, {}, {}};
        std::copy_n(w.mix, 9, p.mix), std::copy_n(w.write, 3, p.w);
        run(k, hc_write, p, 64, 12 * n);
        k.barrier();
    }

    // in: normalised input, out: y.
    void recurrent(vk::Cmd& k, const Layer& a, u64 in, u32 n) {
        mul(k, n, {{a.q, in, m[0]}, {a.k, in, m[1]}, {a.v, in, m[2]}, {a.gate, in, m[3]}, {a.alpha, in, m[4]}, {a.beta, in, m[5]}});
        const struct { u64 q, k, v, taps, ring, o, first; } p{m[0], m[1], m[2], a.conv, a.ring, mixed, now()};
        run(k, conv, p, 56, kConv / 64, n);
        k.barrier();
        const struct { u64 mixed, alpha, beta, a, dt, state, o, first; u32 npos, slots; } q{mixed, m[4], m[5], a.a, a.dt, a.state, inner, now(), n, kSlots};
        run(k, delta, q, 72, kGroups, 4);
        k.barrier();
        const struct { u64 r, gate, scale, o; float eps; } s{inner, m[3], a.out_norm, h, c.rms_eps};
        run(k, ssm_out, s, 36, kGroups * n);
        k.barrier();
        mul(k, n, {{a.o, h, y}});
    }

    void attention(vk::Cmd& k, const Layer& a, u64 in, u32 first, u32 n) {
        const bool choose = first + n > kTop;
        const auto layer_norm_ = [&](u64 from, u64 w, u64 b, u64 to, u32 width) {
            const struct { u64 x, w, b, o; u32 width; float eps; } p{from, w, b, to, width, c.norm_eps};
            run(k, layer_norm, p, 40, n);
        };
        if (choose) {
            layer_norm_(in, a.iq_w, a.iq_b, xn, kDim);
            k.barrier();
            mul(k, n, {{a.q, in, m[0]}, {a.k, in, m[1]}, {a.v, in, m[2]}, {a.ik, in, m[3]}, {a.iq, xn, m[4]}, {a.iw, in, m[5]}});
        } else mul(k, n, {{a.q, in, m[0]}, {a.k, in, m[1]}, {a.v, in, m[2]}, {a.ik, in, m[3]}});
        layer_norm_(m[3], a.ik_w, a.ik_b, xn, kIndex);
        k.barrier();
        const auto put = [&](u64 from, u64 table, u32 width) {
            const struct { u64 x, t; u32 first, width, count; } p{from, table, first, width, n * width};
            run(k, kv_put, p, 28, (n * width / 4 + 63) / 64);
        };
        put(m[1], a.keys, kHead), put(m[2], a.values, kHead), put(xn, a.index, kIndex);
        k.barrier();
        u64 list = 0;
        if (choose) {
            const u32 seen = first + n;
            const struct { u64 keys, q, w, o; u32 n, stride, first; } p{a.index, m[4], m[5], sort_keys, seen, opt.context, first};
            run(k, index_score, p, 44, (seen + 63) / 64, n);
            k.barrier();
            gattn::TopK::Call t;
            t.keys = sort_keys, t.n = seen, t.stride = opt.context, t.npos = n, t.k = kTop, t.ids = ids, t.counts = counts, t.id_stride = kTop;
            top.record(k, t);
            list = ids;
        }
        const struct { u64 q, keys, ids, counts, o; u32 first; } p{m[0], a.keys, list, counts, scores, first};
        run(k, attn_score, p, 44, (std::min(first + n, kTop) + 63) / 64, n * kHeads);
        k.barrier();
        const struct { u64 s, values, ids, counts, o; u32 first; } q{scores, a.values, list, counts, inner, first};
        run(k, attn_sum, q, 44, n * kHeads);
        k.barrier();
        mul(k, n, {{a.o, inner, y}});
    }

    void network(vk::Cmd& k, const Layer& a, u64 in, u32 n, u64 to) {
        k.tag("shared expert");
        mul(k, n, {{a.up, in, h}});
        element(k, kActivate, h, 0, h, n * a.up.rows, 0);
        k.barrier();
        mul(k, n, {{a.down, h, to}});
    }

    void mixer(vk::Cmd& k, const Layer& a, u32 first, u32 n) {
        k.tag(a.attention ? "attention" : "recurrent");
        read(k, a.attn.read, a.norm, n, x);
        if (const int s = section_of(static_cast<int>(&a - layers.data())); s >= 0) {
            if (drafts.raw) sum_streams(k, streams, a.attn.read, n, taps.address() + tap(static_cast<u32>(s), 0), first, kRing, kDim / 4);
            else keep_rows(k, x, static_cast<u32>(s), first, n);
        }
        if (a.attention) attention(k, a, x, first, n);
        else recurrent(k, a, x, n);
        write(k, a.attn, y, n);
    }

    // The router and the inputs of the experts, from r, sent to the processor.
    void route(vk::Cmd& k, const Layer& a, u32 n) {
        k.tag("router");
        mul(k, n, {{a.router, r, router}, {a.lat_down, r, latent}});
        k.note(0, u64{n} * (kExperts + kLat) * 4);
        k.copy(scratch, router - scratch.address(), back, 0, u64{n} * kExperts * 4);
        k.copy(scratch, latent - scratch.address(), back, u64{kMaxBatch} * kExperts * 4, u64{n} * kLat * 4);
    }

    struct Pending {                                       // experts of a layer under way
        u32 n = 0, terms = 0;
        Term term[kUses];
        u32 of[kUses];                                     // position of each term
        bool xeon = false;
    };

    Pending start(int l, vk::Ticket routed_, u32 n) {
        poll(routed_);
        settle();
        const auto t0 = Clock::now();
        if (tracing) events.push_back({"layer", std::to_string(l), us(t0), us(t0)});
        const Layer& a = layers[static_cast<std::size_t>(l)];
        const auto* logits = static_cast<const float*>(back.mapped());
        Pending w;
        w.n = n;
        std::array<std::uint16_t, kUses> chosen;
        std::array<Latent::Job, kUses> jobs;
        std::array<std::int16_t, kExperts> job_of;
        job_of.fill(-1);
        u32 count = 0;
        std::vector<Step> up, down;
        struct Use { u32 slot, count; std::array<std::uint8_t, kMaxBatch> pos; std::array<float, kMaxBatch> weight; };
        std::array<Use, kUses> on_card;
        std::array<std::int16_t, kExperts> card_of;
        card_of.fill(-1);
        u32 uses = 0;
        for (u32 p = 0; p < n; ++p) {
            std::array<float, kExperts> prob, rank;
            for (u32 e = 0; e < kExperts; ++e) prob[e] = 1.0f / (1.0f + std::exp(-logits[p * kExperts + e])), rank[e] = prob[e] + a.bias[e];
            std::array<std::uint16_t, kExperts> order;
            std::iota(order.begin(), order.end(), std::uint16_t{0});
            std::partial_sort(order.begin(), order.begin() + kActive, order.end(),
                              [&](std::uint16_t i, std::uint16_t j) { return rank[i] != rank[j] ? rank[i] > rank[j] : i < j; });
            float total = 0;
            for (u32 i = 0; i < kActive; ++i) total += prob[order[i]];
            for (u32 i = 0; i < kActive; ++i) {
                const u32 e = order[i];
                const float weight = prob[e] / total * c.route_scale;
                chosen[p * kActive + i] = static_cast<std::uint16_t>(e);
                if (const std::int32_t s = where[static_cast<std::size_t>(l) * kExperts + e]; s >= 0) {
                    if (card_of[e] < 0 || !opt.share) card_of[e] = static_cast<std::int16_t>(uses), on_card[uses++] = {static_cast<u32>(s), 0, {}, {}};
                    Use& v = on_card[static_cast<std::size_t>(card_of[e])];
                    v.pos[v.count] = static_cast<std::uint8_t>(p), v.weight[v.count++] = weight;
                } else {
                    if (job_of[e] < 0) job_of[e] = static_cast<std::int16_t>(count), jobs[count++] = {a.up_exps + e * kUpBytes, a.down_exps + e * kUpBytes, a.columns ? a.columns + e * kUpBytes : nullptr};
                    Latent::Job& j = jobs[static_cast<std::size_t>(job_of[e])];
                    j.mask |= 1u << p, j.weight[p] = weight;
                    ++stats.processor;
                }
            }
        }
        for (u32 i = 0; i < uses; ++i) {                   // the results of an expert follow each other
            const Use& v = on_card[i];
            const u64 hidden_ = exp_h + u64{w.terms} * kFfn * 4, out = exp_y + u64{w.terms} * kLat * 4, at = slots[v.slot];
            u32 from = 0;
            for (u32 j = 0; j < v.count; ++j) from |= u32{v.pos[j]} << (4 * j), w.term[w.terms] = {out + u64{j} * kLat * 4, v.weight[j], 0}, w.of[w.terms++] = v.pos[j];
            up.push_back({{at, vk::WType::MXFP4, kFfn, kLat}, latent, hidden_, 0, n, v.count, from});
            down.push_back({{at + kUpBytes, vk::WType::MXFP4, kLat, kFfn}, hidden_, out, 0, v.count});
        }
        stats.card += w.terms;
        stats.route += ms(t0);
        note("route", t0);
        if (count) xeon->split(opt.split), xeon->start(logits + kMaxBatch * kExperts, n, std::span(jobs.data(), count)), w.xeon = true;
        if (w.terms) {
            vk::Cmd& k = open();
            k.tag("experts");
            must(dense->record(k, act, 1, up), "experts");
            element(k, kActivate, exp_h, 0, exp_h, w.terms * kFfn, 0);
            k.barrier();
            must(dense->record(k, act, 1, down), "experts");
            send(k);
        }
        if (l < c.n_layers) for (u32 i = 0; i < n * kActive; ++i) last_pass[i / kActive].push_back(static_cast<u32>(l) * kExperts + chosen[i]);
        if (watch) watch(l, n, std::span(chosen.data(), std::size_t{n} * kActive));
        return w;
    }

    // Records the end of the experts: their sum, brought back to the width of the model, in `raised`. What to add is
    // read from place `f` of `sums`, written by gather_terms(): a frame, or kFrames + i for the kept commands.
    void gather(vk::Cmd& k, const Layer& a, u32 n, std::size_t f) {
        k.tag("gather");
        const u64 at = sums.address() + f * sizeof(Sum);
        must(kernels->record_accumulate(k, at, at + offsetof(Sum, ranges), n, kLat, routed, false), "sum of the experts");
        k.barrier();
        norm(k, routed, a.routed_norm, kLat, n, routed);
        mul(k, n, {{a.lat_up, routed, raised}});
    }
    void gather_terms(const Pending& w, std::size_t f) {
        Sum s{};
        u32 n = 0;
        for (u32 p = 0; p < w.n; ++p) {
            for (u32 t = 0; t < w.terms; ++t) if (w.of[t] == p) s.terms[n++] = w.term[t];
            if (w.xeon) s.terms[n++] = {feed.address() + f * kFeed + u64{p} * kLat * 4, 1.0f, 0};
            s.ranges[p + 1] = n;
        }
        std::memcpy(static_cast<Sum*>(sums.mapped()) + f, &s, sizeof s);
    }
    float* feed_of(std::size_t f) { return reinterpret_cast<float*>(static_cast<char*>(feed.mapped()) + f * kFeed); }
    // Waits for the processor's share; its sum goes where gather() reads it for place f.
    void collect(const Pending& w, std::size_t f) {
        if (!w.xeon) return;
        std::array<float, std::size_t{kMaxBatch} * kLat> out;
        const auto t0 = Clock::now();
        xeon->finish(out.data());
        stats.wait_processor += ms(t0);
        note("wait xeon", t0);
        std::memcpy(feed_of(f), out.data(), std::size_t{w.n} * kLat * 4);
    }

    void embedding(std::span<const std::int32_t> tokens, float* to) const {
        std::array<float, kDim> row;
        const std::int64_t bytes_ = quant::row_bytes(embed_type, kDim);
        for (std::size_t i = 0; i < tokens.size(); ++i) {
            if (tokens[i] < 0 || tokens[i] >= c.vocab) throw std::invalid_argument("token out of range");
            quant::decode_row(embed_type, embed + tokens[i] * bytes_, row.data(), kDim);
            std::memcpy(to + i * kDim, row.data(), sizeof row);
        }
    }
    static u64 tap(u32 section, u32 position) { return (u64{section} * kRing + position % kRing) * kDim * 4; }
    void keep_rows(vk::Cmd& k, u64 from, u32 section, u32 first, u32 n) {   // rows of the scratch
        for (u32 p = 0; p < n; ++p) k.copy(scratch, from - scratch.address() + u64{p} * kDim * 4, taps, tap(section, first + p), kDim * 4);
    }
    static constexpr u64 kLogitsAt = u64{kMaxBatch} * (kExperts + kLat) * 4;
    std::span<const float> logits_back(vk::Ticket t, u32 rows) {
        poll(t);
        return {reinterpret_cast<const float*>(static_cast<const char*>(back.mapped()) + kLogitsAt), std::size_t{rows} * kVocab};
    }
    // Logits of rows of the scratch; the output matrix writes straight to system memory.
    void output(vk::Cmd& k, u64 from, u32 rows, bool few = false) {
        const gops::Matrix& of = few ? head_few : head;
        k.tag("output"), k.note(0, u64{rows} * of.rows * 4);
        if (screen) k.copy(scratch, from - scratch.address(), back, kRowsAt, u64{rows} * kDim * 4);
        mul(k, rows, {{of, from, back.address() + kLogitsAt}});
    }
    static constexpr u64 kRowsAt = kLogitsAt + u64{kMaxBatch} * (kVocab + DFlash::kRank) * 4;   // what the output matrix read
    // With the screen, the logits come from the copy: makes the best of each position right.
    void settle(u32 rows) {
        if (!screen) return;
        auto* logits = reinterpret_cast<float*>(static_cast<char*>(back.mapped()) + kLogitsAt);
        const auto* h_ = reinterpret_cast<const float*>(static_cast<const char*>(back.mapped()) + kRowsAt);
        const auto t0 = Clock::now();
        std::vector<float> before;
        if (opt.screen_audit) before.assign(logits, logits + std::size_t{rows} * kVocab);
        std::array<u32, kMaxBatch> count{};
        pool->for_each(rows, [&](std::int64_t p, int) { count[static_cast<std::size_t>(p)] = screen->settle(logits + p * kVocab, h_ + p * kDim, opt.screen, opt.screen_below); });
        for (u32 p = 0; p < rows; ++p) {
            ++stats.screened, stats.reopened += count[p];
            if (!opt.screen_audit) continue;
            const float* l = logits + std::size_t{p} * kVocab;
            const auto a = screen->audit(&before[std::size_t{p} * kVocab], h_ + p * kDim, static_cast<std::int32_t>(std::max_element(l, l + kVocab) - l), *pool);
            stats.missed += a.missed, stats.screen_card = std::max(stats.screen_card, double{a.card}), stats.worst = std::max(stats.worst, double{a.worst}), stats.spread = std::max(stats.spread, double{a.spread});
        }
        note("choose", t0);
    }

    std::span<const float> forward(std::span<const std::int32_t> tokens, u32 rows) {
        const u32 n = static_cast<u32>(tokens.size()), first = size;
        if (n < 1 || n > kMaxBatch || rows < 1 || rows > n) throw std::invalid_argument("forward: 1 to 8 tokens");
        if (first + n > opt.context) throw std::length_error("the context is full");
        ++stats.passes;
        if (drafter && drafted + 1 <= size && size + n - drafted > kRing) { vk::Cmd& d = open(); catch_up(d); send(d); }   // its rows are about to go
        const auto t0 = Clock::now();
        rebalance();
        stats.balance += ms(t0);
        last_pass.assign(n, {}), last_first = first;
        at_position(first);
        const bool reuse = opt.reuse && !tracing && !profiling;
        Pending w;
        // The experts of the layer before chosen_layers[i], then the layers without experts up to it.
        const auto between = [&](vk::Cmd& k, std::size_t i, std::size_t place) {
            if (i) {
                const Layer& a = layers[static_cast<std::size_t>(chosen_layers[i - 1])];
                gather(k, a, n, place);
                element(k, kAdd, shared, raised, y, n * kDim, 0);
                k.barrier();
                write(k, a.ffn, y, n);
            }
            for (int l = i ? chosen_layers[i - 1] + 1 : 0; l < (i < chosen_layers.size() ? chosen_layers[i] : c.n_layers); ++l) {
                const Layer& a = layers[static_cast<std::size_t>(l)];
                mixer(k, a, first, n);
                if (!a.dense) continue;
                read(k, a.ffn.read, a.ffn_norm, n, u);
                network(k, a, u, n, y);
                write(k, a.ffn, y, n);
            }
        };
        for (std::size_t i = 0; i < chosen_layers.size(); ++i) {
            const int l = chosen_layers[i];
            const Layer& a = layers[static_cast<std::size_t>(l)];
            // The router reads the streams before the mixer writes them: the processor works on the experts
            // while the card runs the mixer and the shared expert of the same layer.
            const auto head_ = [&](vk::Cmd& k, std::size_t place) {
                between(k, i, place);
                read(k, a.moe_read, a.pre_norm, n, r);
                route(k, a, n);
            };
            const auto side_ = [&](vk::Cmd& k) {
                mixer(k, a, first, n);
                read(k, a.ffn.read, a.ffn_norm, n, u);
                network(k, a, u, n, shared);
            };
            const bool keep_head = reuse && kept[i].keep_head, keep_side = reuse && kept[i].keep_side;
            std::size_t place = kFrames + i;
            vk::Cmd* k = nullptr;
            if (keep_head) k = &once(kept[i].head[n - 1], [&](vk::Cmd& to) { head_(to, place); });
            else {
                k = &open(), place = frame(*k);
                if (!i) {
                    embedding(tokens, feed_of(place));
                    element(*k, kCopies, feed.address() + place * kFeed, 0, streams, n * 3 * kDim, kDim);
                    k->barrier();
                }
                head_(*k, place);
            }
            vk::Cmd* side = nullptr;
            if (keep_side) side = &once(kept[i].side[n - 1], side_);
            else side = &open(), side_(*side);
            if (i) gather_terms(w, place), collect(w, place);
            w = start(l, send(*k, keep_head, *side, keep_side), n);
        }
        vk::Cmd& k = open();
        between(k, chosen_layers.size(), frame(k));
        read(k, head_read, out_norm, n, x);
        if (keeps_final()) keep_rows(k, x, kFinal, first, n);
        output(k, x + u64{n - rows} * kDim * 4, rows);
        gather_terms(w, frame(k)), collect(w, frame(k));
        const vk::Ticket t = send(k);
        size = first + n, last_batch = n;
        const auto logits = logits_back(t, rows);
        settle(rows);
        return logits;
    }

    // Gives the drafter the positions read since its last block.
    void catch_up(vk::Cmd& k) {
        while (drafted < size) {
            const u32 n = std::min(size - drafted, kMaxBatch);
            for (u32 p = 0; p < n; ++p)
                for (u32 s = 0; s < kSections; ++s) k.copy(taps, tap(s, drafted + p), scratch, features - scratch.address() + (u64{p} * kSections + s) * kDim * 4, kDim * 4);
            k.barrier();
            drafter->read(k, features, drafted, n);
            drafted += n;
        }
    }

#include "bulk.inc"

    std::vector<Proposal> propose(std::int32_t last, u32 count, std::vector<Fast::Choices>* all, const Fast::Draw& draw) {
        if (!drafter) throw std::logic_error("propose: DFlash 2 is not loaded");
        const u32 silent = drafts.anchor ? 0 : 1;          // rows of the block that propose nothing
        count = std::min({count, kMaxDraft, drafts.block - silent, opt.context - std::min(opt.context, size + (drafts.causal ? 1 : drafts.block))});
        if (!drafts.causal) count = std::min(count, DFlash::kRows);
        if (!count) return {};
        const auto t0 = Clock::now();
        std::vector<Proposal> result;
        for (u32 from = 0; result.size() < count; from += DFlash::kRows) {   // rows of the block, the first one being `last`
            const u32 skip = from ? 0 : silent, rows = drafts.causal ? std::min(count + silent - from, DFlash::kRows) : drafts.block, n = drafts.causal ? rows - skip : count;
            vk::Cmd& k = open();
            std::array<std::int32_t, DFlash::kMaxRows> tokens;
            tokens.fill(drafts.mask);
            if (!from) tokens[0] = last;
            embedding(std::span(tokens.data(), rows), feed_of(frame(k)));
            if (!drafts.mask_row.empty()) for (u32 r_ = from ? 0 : 1; r_ < rows; ++r_) std::copy(drafts.mask_row.begin(), drafts.mask_row.end(), feed_of(frame(k)) + std::size_t{r_} * kDim);
            k.tag("dflash");
            catch_up(k);
            const u64 out = drafter->block(k, feed.address() + frame(k) * kFeed, size + from, rows, projected, from > 0);
            const bool few = opt.few_words && head_few.rows;
            const u32 vocab = few ? head_few.rows : kVocab;
            output(k, out + u64{skip} * kDim * 4, n, few);
            k.copy(scratch, projected - scratch.address() + u64{skip} * DFlash::kRank * 4, back, kLogitsAt + u64{kMaxBatch} * kVocab * 4, u64{n} * DFlash::kRank * 4);
            const auto logits = logits_back(send(k), n);
            const float* inner_ = logits.data() + u64{kMaxBatch} * kVocab;
            const auto t1 = Clock::now();
            const u32 m_ = drafts.choices;                 // candidates of a place
            std::array<Fast::Choices, DFlash::kRows> found;
            pool->for_each(n, [&](std::int64_t r_, int) {
                std::vector<std::pair<float, std::int32_t>> kept;
                const auto p = static_cast<std::size_t>(r_);
                largest(&logits[p * vocab], vocab, screen ? kDraftScreen : m_, kept);
                if (few) for (auto& [v, token] : kept) token = opt.draft_words[static_cast<std::size_t>(token)];
                if (screen) {
                    const auto* h_ = reinterpret_cast<const float*>(static_cast<const char*>(back.mapped()) + kRowsAt) + p * kDim;
                    for (auto& [v, token] : kept) v = screen->exact(static_cast<u32>(token), h_);
                    std::nth_element(kept.begin(), kept.begin() + m_ - 1, kept.end(), std::greater<>());
                }
                for (u32 i = 0; i < DFlash::kChoices; ++i) found[p].score[i] = i >= m_ ? -INFINITY : drafts.cap > 0 ? drafts.cap * std::tanh(kept[i].first / drafts.cap) : kept[i].first, found[p].token[i] = kept[std::min(i, m_ - 1)].second;
            });
            for (u32 r_ = 0; r_ < n; ++r_) {
                Fast::Choices& f = found[r_];
                drafter->rescore(last, inner_ + r_ * DFlash::kRank, f.token, f.score.data());
                const std::size_t b = static_cast<std::size_t>(std::max_element(f.score.begin(), f.score.end()) - f.score.begin());
                const float cold = draw.temperature > 0 ? 1 / draw.temperature : 1;
                float total = 0;
                for (u32 i = 0; i < DFlash::kChoices; ++i) total += f.chance[i] = std::exp((f.score[i] - f.score[b]) * cold);
                for (float& w : f.chance) w /= total;
                std::size_t taken = b;
                if (draw.temperature > 0) {
                    double left = draw.number() * std::accumulate(f.chance.begin(), f.chance.end(), 0.0);
                    for (std::size_t i = 0; i < DFlash::kChoices; ++i) if (f.chance[i] > 0) { taken = i; if ((left -= f.chance[i]) < 0) break; }
                }
                result.push_back({last = f.token[taken], f.chance[b]});
                if (all) all->push_back(f);
            }
            stats.choose += ms(t1);
            note("choose", t1);
        }
        stats.propose += ms(t0);
        return result;
    }
    std::span<const float> draft(u32 first, std::span<const std::int32_t> tokens) {
        const u32 n = static_cast<u32>(tokens.size());
        if (!opt.mtp) throw std::logic_error("draft: the draft layer is not loaded");
        const Layer& a = layers.back();
        if (n < 1 || n > kMaxBatch) throw std::invalid_argument("draft: 1 to 8 pairs");
        if (first + n > opt.context) throw std::length_error("the context is full");
        vk::Cmd& k = open();
        embedding(tokens, feed_of(frame(k)));
        for (u32 p = 0; p < n; ++p) k.copy(taps, tap(kFinal, first + p), scratch, xn - scratch.address() + u64{p} * kDim * 4, kDim * 4);
        k.barrier();
        norm(k, feed.address() + frame(k) * kFeed, enorm, kDim, n, x, false);
        norm(k, xn, hnorm, kDim, n, u);
        element(k, kConcat, x, u, both, n * 2 * kDim, kDim);
        k.barrier();
        mul(k, n, {{eh, both, base}});
        norm(k, base, a.pre_norm, kDim, n, r, false);
        norm(k, base, a.norm, kDim, n, x);
        route(k, a, n);
        vk::Cmd& side = open();
        attention(side, a, x, first, n);
        element(side, kAdd, base, y, base, n * kDim, 0);
        side.barrier();
        norm(side, base, a.ffn_norm, kDim, n, u);
        network(side, a, u, n, shared);
        element(side, kAdd, base, shared, base, n * kDim, 0);
        const Pending w = start(c.n_layers, send(k, false, side, false), n);
        vk::Cmd& e = open();
        gather(e, a, n, frame(e)), gather_terms(w, frame(e));
        const u64 skip = u64{n - 1} * kDim * 4;
        element(e, kAdd, base + skip, raised + skip, y, kDim, 0);
        e.barrier();
        norm(e, y, shared_norm, kDim, 1, x);
        keep_rows(e, x, kFinal, first + n, 1);
        output(e, x, 1);
        collect(w, frame(e));
        return logits_back(send(e), 1);
    }
};

Fast::Fast(const gguf::Model& model, const FastOptions& options) : impl_(std::make_unique<Impl>(model, options)) {}
Fast::~Fast() = default;
const Config& Fast::config() const { return impl_->c; }
std::uint32_t Fast::size() const { return impl_->size; }
std::uint32_t Fast::experts_on_card() const { return static_cast<u32>(impl_->slots.size()); }
void Fast::truncate(std::uint32_t n) {
    if (n > impl_->size || (n && impl_->size - n > impl_->last_batch)) throw std::invalid_argument("truncate: too far back");
    impl_->last_batch -= std::min(impl_->last_batch, impl_->size - n), impl_->size = n;
    impl_->drafted = std::min(impl_->drafted, n);
}
std::vector<Fast::Proposal> Fast::propose(std::int32_t last, std::uint32_t count, std::vector<Choices>* all, const Draw& draw) { return impl_->propose(last, count, all, draw); }
std::span<const float> Fast::forward(std::span<const std::int32_t> tokens, std::uint32_t rows) { return impl_->forward(tokens, rows); }
std::span<const float> Fast::draft(std::uint32_t first, std::span<const std::int32_t> next) { return impl_->draft(first, next); }
std::vector<float> Fast::hidden(std::uint32_t first, std::uint32_t count) {
    std::vector<float> out(std::size_t{count} * kDim);
    vk::Transfers t = must(vk::Transfers::create(*impl_->dev, 2, 1ull << 20), "transfers");
    for (u32 p = 0; p < count; ++p) must(t.download(&out[std::size_t{p} * kDim], impl_->taps, Impl::tap(kFinal, first + p), kDim * 4), "hidden");
    return out;
}
// What changes with the positions read: of each recurrent layer the state in use and the last three rows of its
// convolution, the rows kept for the drafter, and what the drafter remembers.
template <class Impl>
static std::vector<std::tuple<vk::Buffer*, u64, u64>> places(Impl& d) {
    std::vector<std::tuple<vk::Buffer*, u64, u64>> out;
    constexpr u64 slot = u64{kGroups} * kKey * kValue * 4, row = u64{kConv} * 4;
    for (int l = 0; l < d.c.n_layers; ++l) {
        const Layer& a = d.layers[static_cast<std::size_t>(l)];
        if (a.attention) continue;
        out.push_back({&d.state, a.state - d.state.address() + d.size % kSlots * slot, slot});
        for (u32 back = 1; back <= std::min(d.size, 3u); ++back) out.push_back({&d.state, a.ring - d.state.address() + (d.size - back) % kRing * row, row});
    }
    out.push_back({&d.taps, 0, d.taps.size()});
    if (d.drafter) for (const auto& [at, n] : d.drafter->remembered()) out.push_back({&d.drafter->memory(), at, n});
    return out;
}
Fast::Saved Fast::save() {
    Impl& d = *impl_;
    Saved s;
    s.size = d.size;
    if (d.drafter && d.drafted < d.size) { vk::Cmd& k = d.open(); d.catch_up(k); d.send(k); }
    if (d.last_sent.value) must(d.dev->wait(d.last_sent), "wait");
    if (!d.saver) d.saver = std::make_unique<vk::Transfers>(must(vk::Transfers::create(*d.dev, 2, 8ull << 20), "transfers"));
    u64 n = 0;
    const auto all = places(d);
    for (const auto& [b, at, bytes_] : all) n += bytes_;
    s.data.resize(n), n = 0;
    for (const auto& [b, at, bytes_] : all) must(d.saver->download(&s.data[n], *b, at, bytes_), "save"), n += bytes_;
    return s;
}
void Fast::restore(const Saved& s) {
    Impl& d = *impl_;
    if (d.last_sent.value) must(d.dev->wait(d.last_sent), "wait");
    d.size = d.drafted = s.size, d.last_batch = 0, d.last_pass.clear();
    if (!d.saver) d.saver = std::make_unique<vk::Transfers>(must(vk::Transfers::create(*d.dev, 2, 8ull << 20), "transfers"));
    u64 n = 0;
    for (const auto& [b, at, bytes_] : places(d)) {
        if (n + bytes_ > s.data.size()) throw std::invalid_argument("restore: not a state of this model");
        must(d.saver->upload(*b, at, &s.data[n], bytes_), "restore"), n += bytes_;
    }
    must(d.dev->wait(must(d.saver->flush(), "restore")), "restore");
}
// Of each attention layer the keys, the values and the index of the first n positions.
template <class Impl, class F>
static void histories(Impl& d, u32 n, F&& f) {
    u64 at = 0;
    for (int l = 0; l < d.c.n_layers; ++l) {
        const Layer& a = d.layers[static_cast<std::size_t>(l)];
        if (!a.attention) continue;
        for (const auto& [from, width] : {std::pair{a.keys, kHead}, {a.values, kHead}, {a.index, kIndex}}) f(from - d.state.address(), at, u64{n} * width * 2), at += u64{n} * width * 2;
    }
}
std::vector<std::uint8_t> Fast::history(std::uint32_t n) {
    Impl& d = *impl_;
    if (n > d.size) throw std::invalid_argument("history: more positions than read");
    if (d.last_sent.value) must(d.dev->wait(d.last_sent), "wait");
    if (!d.saver) d.saver = std::make_unique<vk::Transfers>(must(vk::Transfers::create(*d.dev, 2, 8ull << 20), "transfers"));
    std::vector<std::uint8_t> out;
    u64 total = 0;
    histories(d, n, [&](u64, u64, u64 bytes_) { total += bytes_; });
    out.resize(total);
    histories(d, n, [&](u64 from, u64 at, u64 bytes_) { if (bytes_) must(d.saver->download(&out[at], d.state, from, bytes_), "history"); });
    return out;
}
void Fast::put_history(std::span<const std::uint8_t> data, std::uint32_t n) {
    Impl& d = *impl_;
    u64 total = 0;
    histories(d, n, [&](u64, u64, u64 bytes_) { total += bytes_; });
    if (n > d.opt.context || total != data.size()) throw std::invalid_argument("put_history: not a history of this length");
    if (d.last_sent.value) must(d.dev->wait(d.last_sent), "wait");
    if (!d.saver) d.saver = std::make_unique<vk::Transfers>(must(vk::Transfers::create(*d.dev, 2, 8ull << 20), "transfers"));
    histories(d, n, [&](u64 to, u64 at, u64 bytes_) { if (bytes_) must(d.saver->upload(d.state, to, &data[at], bytes_), "history"); });
    must(d.dev->wait(must(d.saver->flush(), "history")), "history");
}
Fast::Memory Fast::video_memory() const { const auto b = impl_->dev->budget(); return {b.usage, impl_->dev->info().vram_bytes}; }
bool Fast::read(std::span<const std::int32_t> tokens, std::uint32_t group, const std::function<bool()>& stop) { return impl_->read_many(tokens, group, stop); }
Fast::BulkStats Fast::bulk_stats() const { return impl_->bulk_stats; }
float Fast::draft_cut() const { return impl_->drafts.cut; }
std::uint64_t Fast::draft_memory() const { return impl_->drafter ? impl_->drafter->bytes() : 0; }
void Fast::watch(Watch w) { impl_->watch = std::move(w); }
FastOptions& Fast::tuning() { return impl_->opt; }
FastStats Fast::stats() const { return impl_->stats; }
void Fast::reset_stats() { impl_->stats = {}; }
void Fast::profile(bool on) { impl_->dev->profile(on), impl_->profiling = on; }
std::vector<std::pair<std::string, double>> Fast::profile() const {
    std::vector<std::pair<std::string, double>> out;
    for (const auto& s : impl_->dev->profile()) out.push_back({s.name + " x" + std::to_string(s.count), s.ms});
    return out;
}
std::vector<std::string> Fast::validation_messages() const { return impl_->dev->validation_messages(); }

bool Fast::timeline(bool on) {
    Impl& d = *impl_;
    d.events.clear();
    d.xeon->trace(on);
    return (d.tracing = d.dev->trace(on) && on) || !on;
}
std::vector<Fast::Event> Fast::timeline() {
    Impl& d = *impl_;
    for (std::size_t f = 0; f < kFrames; ++f) if (d.tickets[f].value) must(d.dev->wait(d.tickets[f]), "wait"), d.cmds[f].harvest();
    for (auto& v : d.stages) if (v.sent && d.dev->done(v.ticket)) v.cmd.harvest();
    std::vector<Event> out = std::move(d.events);
    d.events.clear();
    for (const auto& s : d.dev->spans()) out.push_back({s.transfer ? "copies" : "card", s.tag, s.begin, s.end, s.vram, 0, s.from_ram, s.to_ram});
    for (const auto& s : d.xeon->spans()) out.push_back({"xeon " + std::to_string(s.worker), s.half ? "expert, second half" : "expert, first half", s.begin, s.end, 0, s.bytes, 0, 0});
    return out;
}

}  // namespace eng::nemo
