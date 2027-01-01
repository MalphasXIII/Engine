#include "eng/dspark/drafter.h"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstring>

#include "eng/model/ops.h"
#include "eng/par/pool.h"
#include "weights.h"

namespace eng::dspark {

namespace {
using Clock = std::chrono::steady_clock;
double ms(Clock::time_point from) { return std::chrono::duration<double, std::milli>(Clock::now() - from).count(); }

constexpr std::uint32_t kBatch = 8, kRing = 160, kRopeFloats = 64;   // cos and sin of 32 pairs
constexpr std::uint32_t uDim = kDim, uBlock = kBlock, uWidth = kWidth, uHeads = kHeads;

// Byte offsets of the arrays that live in VRAM.
struct Scratch {
    std::uint64_t stream, pre[2], post, comb, x, y, logits, qr, kv, q, values, parts, low, sg, su, last, base, bias, joined, seen, bytes = 0;
    explicit Scratch(std::uint64_t vocab) {
        const auto take = [&](std::uint64_t floats) {
            const std::uint64_t r = bytes;
            bytes += (floats * 4 + 255) / 256 * 256;
            return r;
        };
        constexpr std::uint64_t n = kBlock;
        stream = take(n * kHc * kDim), pre[0] = take(n * kHc), pre[1] = take(n * kHc), post = take(n * kHc), comb = take(n * kHc * kHc);
        x = take(n * kDim), y = take(n * kDim), logits = take(n * kExperts), qr = take(n * kRank), kv = take(n * kWidth);
        q = take(n * kHeads * kWidth), values = take(n * kHeads * kWidth), parts = take(n * kLow), low = take(n * kLow);
        sg = take(n * kFfn), su = take(n * kFfn), last = take(n * kDim), base = take(n * vocab), bias = take(vocab);
        joined = take(std::uint64_t{kBatch} * kDim), seen = take(std::uint64_t{kLayers} * kBatch * kWidth);
    }
};

// Written by the processor, read by the card.
struct Params {
    float observe_rope[kBatch][kRopeFloats];
    float block_rope[kBlock][kRopeFloats];
    std::uint32_t ranges[kBlock][2];
    float markov[kMarkov];
};
struct Upload {
    float embedding[kBlock][kDim];
    float experts[kBlock][kDim];
};
struct Results {
    float x[kBlock][kDim];                        // inputs of the experts, then the states before output_norm
    float gate[kBlock][kExperts];
    float logits[1];                              // [vocab]
};
}  // namespace

struct Drafter::Impl {
    vk::Device& device;
    vk::Kernels& kernels;
    gops::StreamOps& stream;
    gops::DenseRunner& dense;
    gattn::AttentionCore& core;
    gmodel::GpuModel& target;
    const std::size_t vocab;
    Weights w;
    Scratch at;
    vk::Buffer scratch, rings, params, up, down;  // rings: F32 [layers][160][512]
    std::array<vk::Cmd, 4> cmds;
    std::array<vk::Ticket, 4> tickets{};
    std::size_t next_cmd = 0;
    model::Rope rope;
    cpuexp::CpuExperts cpu;
    std::vector<float> scores, sum;
    spec::Sampler sampler;
    Timing time;
    float floor = 0, skip = 0, skip_step = 0;

    // Positions first .. size - 1 were observed; rows older than longest - 160 have been overwritten.
    std::int64_t first = 0, size = 0, longest = 0;

    Impl(vk::Device& d, vk::Kernels& k, gops::StreamOps& s, gops::DenseRunner& r, gattn::AttentionCore& c, io::IoEngine& io, par::Pool& pool,
         const gguf::Model& file, gmodel::GpuModel& t, const Options& o, const core::Progress& progress)
        : device(d), kernels(k), stream(s), dense(r), core(c), target(t), vocab(t.vocab()),
          w(d, io, pool, file, static_cast<std::int64_t>(t.vocab()), o.compact_weights, progress), at(vocab), rope(kRopeFloats, 10000.0f, 0, 1, 0, 0),
          cpu(pool, {uDim, kFfn, kActive * kBlock, 10.0f}), sum(std::size_t{kBlock} * kDim), sampler(vocab) {
        scratch = must(device.buffer(at.bytes, vk::Memory::Device, "draft scratch"), "VRAM");
        rings = must(device.buffer(std::uint64_t{kLayers} * kRing * kWidth * 4, vk::Memory::Device, "draft window"), "VRAM");
        params = must(device.buffer(sizeof(Params), vk::Memory::DeviceMapped, "draft parameters"), "VRAM");
        up = must(device.buffer(sizeof(Upload), vk::Memory::Upload, "draft inputs"), "RAM");
        down = must(device.buffer(sizeof(Results) + vocab * 4, vk::Memory::Readback, "draft results"), "RAM");
        for (vk::Cmd& x : cmds) x = must(device.cmd(0), "command buffer");
        for (std::uint32_t n = 1; n <= kBatch; ++n)
            for (const vk::MatvecKind& kind : {vk::MatvecKind{vk::WType::BF16, vk::Act::F32, n, 64, false}, vk::MatvecKind{vk::WType::Q8_0, vk::Act::I8, n, 64, false}})
                must(kernels.matvec_pipeline(kind).status(), "shaders");
    }
    ~Impl() { finish(); }

    std::uint64_t s(std::uint64_t offset) const { return scratch.address() + offset; }
    std::uint64_t param(std::size_t offset) const { return params.address() + offset; }
    Params& host() { return *static_cast<Params*>(params.mapped()); }
    Upload& input() { return *static_cast<Upload*>(up.mapped()); }
    const Results& result() const { return *static_cast<const Results*>(down.mapped()); }
    float* out_logits() const { return const_cast<float*>(result().logits); }

    vk::Cmd& open() {
        next_cmd = (next_cmd + 1) % cmds.size();
        if (tickets[next_cmd].value) must(device.wait(tickets[next_cmd], 60'000'000'000ull), "waiting for the GPU");
        tickets[next_cmd] = {};
        must(cmds[next_cmd].begin(), "command buffer");
        return cmds[next_cmd];
    }
    vk::Ticket submit(vk::Cmd& c) {
        target.keep_awake();
        must(c.end(), "command buffer");
        return tickets[next_cmd] = must(device.submit(0, c), "submission");
    }
    void wait(vk::Ticket t, double& sum_ms) {
        const auto start = Clock::now();
        must(device.wait(t, 60'000'000'000ull), "waiting for the GPU");
        sum_ms += ms(start);
    }
    void finish() {
        for (vk::Ticket& t : tickets) {
            if (t.value) (void)device.wait(t, 60'000'000'000ull);
            t = {};
        }
    }

    // ---- Following the large model ----

    vk::Status observe(vk::Cmd& c, std::int64_t from, std::uint32_t n, std::uint64_t hidden) {
        if (n < 1 || n > kBatch) return {vk::Err::InvalidArgument, "draft model: 1 to 8 positions"};
        if (from != size) first = from;           // something was missed: start again from here
        gattn::rope_table(rope, from, n, host().observe_rope[0]);
        const gops::DenseRunner::Step join{w.join, hidden, s(at.joined)};
        if (auto e = dense.record(c, vk::Act::I8, n, {&join, 1}); !e.ok()) return e;
        if (auto e = stream.rms_norm(c, s(at.joined), w.join_norm, uDim, n, s(at.joined)); !e.ok()) return e;
        gops::DenseRunner::Step steps[kLayers];
        const auto rows = [&](int l) { return at.seen + static_cast<std::uint64_t>(l) * kBatch * kWidth * 4; };
        for (int l = 0; l < kLayers; ++l) steps[l] = {w.layers[l].kv, s(at.joined), s(rows(l))};
        if (auto e = dense.record(c, vk::Act::I8, n, steps); !e.ok()) return e;
        const std::uint64_t slot = static_cast<std::uint64_t>(from % kRing), whole = std::min<std::uint64_t>(n, kRing - slot);
        for (int l = 0; l < kLayers; ++l) {
            if (auto e = stream.rms_norm(c, s(rows(l)), w.layers[l].kv_norm, uWidth, n, s(rows(l))); !e.ok()) return e;
            if (auto e = core.rotate_fp8(c, s(rows(l)), n, param(offsetof(Params, observe_rope))); !e.ok()) return e;
            const std::uint64_t ring = static_cast<std::uint64_t>(l) * kRing * kWidth * 4;
            c.copy(scratch, rows(l), rings, ring + slot * kWidth * 4, whole * kWidth * 4);
            if (whole < n) c.copy(scratch, rows(l) + whole * kWidth * 4, rings, ring, (n - whole) * kWidth * 4);
        }
        c.barrier();
        size = from + n;
        longest = std::max(longest, size);
        return {};
    }
    void truncated(std::int64_t to) {
        if (to == 0) first = size = longest = 0;
        else size = std::min(size, to);
        first = std::min(first, size);
    }

    // ---- The block ----

    int pre = 0;
    bool first_sublayer = true;

    void product(vk::Cmd& c, std::span<const gops::DenseRunner::Step> steps, std::uint32_t n = kBlock) { must(dense.record(c, vk::Act::I8, n, steps), "matrix products"); }
    void collapse(vk::Cmd& c, std::uint64_t norm) {
        must(stream.hc_collapse(c, s(at.stream), first_sublayer ? 0 : s(at.pre[pre]), uBlock, s(at.x)), "stream");
        must(stream.rms_norm(c, s(at.x), norm, uDim, uBlock, s(at.x)), "norm");
        first_sublayer = false;
    }
    // Coefficients of a sublayer; the collapse before it uses those of the previous one.
    void coefficients(vk::Cmd& c, const gops::HcWeights& mix) {
        must(stream.hc_coefficients(c, s(at.stream), mix, uBlock, s(at.pre[1 - pre]), s(at.post), s(at.comb)), "hyper-connections");
    }
    void expand(vk::Cmd& c) { must(stream.hc_expand(c, s(at.stream), s(at.y), s(at.post), s(at.comb), uBlock), "stream"); }

    void attention(vk::Cmd& c, int l) {
        const Layer& y = w.layers[l];
        const gops::DenseRunner::Step in[2] = {{y.q_a, s(at.x), s(at.qr)}, {y.kv, s(at.x), s(at.kv)}};
        product(c, in);
        must(stream.rms_norm(c, s(at.qr), y.q_norm, kRank, uBlock, s(at.qr)), "norm");
        must(stream.rms_norm(c, s(at.kv), y.kv_norm, uWidth, uBlock, s(at.kv)), "norm");
        const gops::DenseRunner::Step query{y.q_b, s(at.qr), s(at.q)};
        product(c, {&query, 1});
        const std::uint64_t turn = param(offsetof(Params, block_rope));
        must(core.rotate_fp8(c, s(at.kv), uBlock, turn), "attention");
        gattn::CoreCall a;
        a.npos = uBlock, a.q = s(at.q), a.rope = turn, a.sink = y.sink;
        a.ring = rings.address() + static_cast<std::uint64_t>(l) * kRing * kWidth * 4, a.ring_rows = kRing, a.ranges = param(offsetof(Params, ranges));
        a.extra = s(at.kv), a.extra_rows = uBlock;   // the block sees itself, later positions included
        a.out = s(at.values);
        must(core.record(c, a), "attention");
        constexpr std::uint32_t groups = 8, rank = kLow / groups, width = kHeads / groups * kWidth;
        gops::DenseRunner::Step steps[groups];
        const std::uint64_t bytes = vk::wtype_row_bytes(y.o_a.type, width) * rank;
        for (std::uint32_t g = 0; g < groups; ++g)
            steps[g] = {{y.o_a.address + g * bytes, y.o_a.type, rank, width}, s(at.values) + std::uint64_t{g} * width * 4, s(at.parts) + std::uint64_t{g} * uBlock * rank * 4, uHeads * uWidth};
        product(c, steps);
        // [group][position] becomes [position][group].
        for (std::uint64_t g = 0; g < groups; ++g)
            for (std::uint64_t p = 0; p < uBlock; ++p) c.copy(scratch, at.parts + (g * uBlock + p) * rank * 4, scratch, at.low + (p * groups + g) * rank * 4, rank * 4);
        c.barrier();
        const gops::DenseRunner::Step out{y.o_b, s(at.low), s(at.y)};
        product(c, {&out, 1});
    }

    // Chooses the experts of the block and computes them on the processor, into `up`.
    void experts(int l) {
        const Layer& y = w.layers[l];
        std::array<int, kExperts> job;
        job.fill(-1);
        std::vector<cpuexp::Job> jobs;
        jobs.reserve(kActive * kBlock);
        std::array<model::Route, kBlock> routes;
        std::array<float, kExperts> share{};
        for (int p = 0; p < kBlock; ++p) {
            routes[p] = model::route(std::span(result().gate[p]), y.gate_bias.data(), kActive, 1.5f);
            float all = 0;
            for (int i = 0; i < kActive; ++i) all += routes[p].weights[static_cast<std::size_t>(i)];
            for (int i = 0; i < kActive; ++i) {
                float& s = share[static_cast<std::size_t>(routes[p].experts[static_cast<std::size_t>(i)])];
                s = std::max(s, routes[p].weights[static_cast<std::size_t>(i)] / all - skip_step * static_cast<float>(p));
            }
        }
        for (int p = 0; p < kBlock; ++p) {
            const model::Route& r = routes[p];
            for (int i = 0; i < kActive; ++i) {
                const auto e = static_cast<std::size_t>(r.experts[static_cast<std::size_t>(i)]);
                if (skip > 0 && share[e] < skip) continue;
                if (job[e] < 0) {
                    job[e] = static_cast<int>(jobs.size());
                    jobs.push_back({{y.gate_experts.type, y.gate_experts.data + e * w.expert_bytes[0]}, {y.up_experts.type, y.up_experts.data + e * w.expert_bytes[1]},
                                    {y.down_experts.type, y.down_experts.data + e * w.expert_bytes[2]}});
                }
                cpuexp::Job& j = jobs[static_cast<std::size_t>(job[e])];
                j.mask |= static_cast<std::uint8_t>(1u << p), j.weight[p] = r.weights[static_cast<std::size_t>(i)];
            }
        }
        time.experts += jobs.size();
        const auto t = Clock::now();
        std::fill(sum.begin(), sum.end(), 0.0f);
        cpu.set_input(result().x[0], uBlock);
        cpu.start(jobs);
        cpu.finish(sum.data());
        std::memcpy(input().experts, sum.data(), sum.size() * 4);
        time.wait_experts += ms(t);
    }
    void add_experts(vk::Cmd& c) {
        must(stream.add(c, up.address() + offsetof(Upload, experts), uBlock * uDim, s(at.y)), "experts");
        expand(c);
    }

    void markov_row(core::Token t) {
        const std::uint8_t* row = w.markov_in.data() + static_cast<std::size_t>(t) * kMarkov * 2;
        for (std::size_t i = 0; i < kMarkov; ++i) {
            std::uint16_t v;
            std::memcpy(&v, row + 2 * i, 2);
            markov[i] = std::bit_cast<float>(static_cast<std::uint32_t>(v) << 16);
        }
        std::memcpy(host().markov, markov, sizeof markov);
    }
    float markov[kMarkov] = {};
    // Logits of row i, for the token before it, on their way to `down`.
    void row(vk::Cmd& c, int i) {
        const gops::DenseRunner::Step bias{w.markov_out, param(offsetof(Params, markov)), s(at.bias)};
        product(c, {&bias, 1}, 1);
        must(stream.add(c, s(at.base) + static_cast<std::uint64_t>(i) * vocab * 4, static_cast<std::uint32_t>(vocab), s(at.bias)), "logits");
        c.copy(scratch, at.bias, down, offsetof(Results, logits), vocab * 4);
        c.barrier();
    }
    // Of the first token, once its state has come down.
    double confidence_ready(vk::Ticket t) {
        double ignored = 0;
        wait(t, ignored);
        return confidence(0);
    }
    float confidence(int i) const {
        double z = 0;
        for (std::size_t k = 0; k < kDim; ++k) z += static_cast<double>(w.confidence[k]) * result().x[i][k];
        for (std::size_t k = 0; k < kMarkov; ++k) z += static_cast<double>(w.confidence[kDim + k]) * markov[k];
        return static_cast<float>(1 / (1 + std::exp(-z)));
    }

    void propose(core::Token last, int most, const spec::SamplingParams& sampling, spec::Rng& rng, spec::Draft& out) {
        most = std::min(most, kBlock);
        const std::int64_t begin = std::max({first, longest - kRing, size - kWindow, std::int64_t{0}}), base = size;
        if (most <= 0 || base <= 0 || begin >= base || base != target.size()) return;
        if (last < 0 || static_cast<std::size_t>(last) >= vocab) throw std::invalid_argument("draft model: token outside the vocabulary");
        const auto start = Clock::now();
        for (int p = 0; p < kBlock; ++p) target.embedding(p ? w.mask : last, std::span(input().embedding[p]));
        gattn::rope_table(rope, base, uBlock, host().block_rope[0]);
        for (auto& r : host().ranges) r[0] = static_cast<std::uint32_t>(begin), r[1] = static_cast<std::uint32_t>(base - begin);

        pre = 0, first_sublayer = true;
        for (int l = 0; l < kLayers; ++l) {
            const Layer& y = w.layers[l];
            dense.begin();
            vk::Cmd& a = open();
            if (l == 0) must(stream.init(a, up.address() + offsetof(Upload, embedding), uBlock, s(at.stream)), "stream");
            else add_experts(a);
            if (stream.overlap()) {                     // the two do not depend on each other
                std::uint64_t dots = 0;
                must(stream.hc_dots(a, s(at.stream), y.mix[0], uBlock, dots), "hyper-connections");
                must(stream.hc_collapse(a, s(at.stream), first_sublayer ? 0 : s(at.pre[pre]), uBlock, s(at.x)), "stream");
                must(stream.hc_mix(a, dots, y.mix[0], uBlock, s(at.pre[1 - pre]), s(at.post), s(at.comb)), "hyper-connections");
                must(stream.rms_norm(a, s(at.x), y.attn_norm, uDim, uBlock, s(at.x)), "norm");
                first_sublayer = false;
            } else {
                coefficients(a, y.mix[0]);
                collapse(a, y.attn_norm);
            }
            attention(a, l);
            pre = 1 - pre;
            expand(a);
            collapse(a, y.ffn_norm);
            const gops::DenseRunner::Step gate{y.gate, s(at.x), s(at.logits)};
            product(a, {&gate, 1});
            a.copy(scratch, at.x, down, offsetof(Results, x), sizeof(Results::x));
            a.copy(scratch, at.logits, down, offsetof(Results, gate), sizeof(Results::gate));
            a.barrier();
            const vk::Ticket ready = submit(a);
            // The shared expert runs while the processor computes the others.
            vk::Cmd& b = open();
            const gops::DenseRunner::Step hidden[2] = {{y.shared_gate, s(at.x), s(at.sg)}, {y.shared_up, s(at.x), s(at.su)}};
            product(b, hidden);
            must(stream.swiglu(b, s(at.sg), s(at.su), kFfn, uBlock, 10.0f, s(at.sg)), "shared expert");
            const gops::DenseRunner::Step project{y.shared_down, s(at.sg), s(at.y)};
            product(b, {&project, 1});
            coefficients(b, y.mix[1]);
            pre = 1 - pre;
            submit(b);
            wait(ready, time.wait_gpu);
            experts(l);
        }

        // ---- Token after token ----
        const auto head_start = Clock::now();
        dense.begin();
        vk::Cmd& c = open();
        add_experts(c);
        must(stream.hc_collapse(c, s(at.stream), s(at.pre[pre]), uBlock, s(at.x)), "stream");
        c.copy(scratch, at.x, down, offsetof(Results, x), sizeof(Results::x));
        must(stream.rms_norm(c, s(at.x), w.out_norm, uDim, uBlock, s(at.last)), "norm");
        const gops::DenseRunner::Step head{target.output_matrix(), s(at.last), s(at.base)};
        product(c, {&head, 1}, static_cast<std::uint32_t>(most));
        markov_row(last);
        row(c, 0);
        vk::Ticket t = submit(c);
        double ignored = 0, chance = confidence_ready(t);
        time.base += ms(head_start);
        if (chance < floor) most = 0;
        for (int i = 0; i < most; ++i) {
            wait(t, ignored);
            const auto drawing = Clock::now();
            const std::span<const float> logits(out_logits(), vocab);
            core::Token token;
            if (sampling.temperature <= 0) {
                token = static_cast<core::Token>(std::max_element(logits.begin(), logits.end()) - logits.begin());
            } else {
                const std::size_t before = out.q.size();
                out.q.resize(before + vocab);
                const std::span<float> q(out.q.data() + before, vocab);
                sampler.probabilities(logits, sampling, q);
                token = draw(q, rng);
            }
            out.tokens.push_back({token, confidence(i), spec::Source::Model});
            time.sampling += ms(drawing);
            if (i + 1 == most) break;
            markov_row(token);
            chance *= confidence(i + 1);
            if (chance < floor) break;
            dense.begin();
            vk::Cmd& d = open();
            row(d, i + 1);
            t = submit(d);
        }
        finish();                                 // the large model starts from an idle card
        time.head += ms(head_start);
        ++time.proposals;
        time.total += ms(start);
    }
    // From exactly the row given to the verification: this is what keeps the law of the large model.
    static core::Token draw(std::span<const float> q, spec::Rng& rng) {
        double total = 0;
        for (const float v : q) total += v;
        double u = rng.uniform() * total;
        std::size_t chosen = q.size();
        for (std::size_t i = 0; i < q.size(); ++i) {
            if (q[i] <= 0) continue;
            chosen = i;
            if ((u -= q[i]) < 0) break;
        }
        if (chosen == q.size()) throw core::Error(ENG_E_INTERNAL, "draft model: empty distribution");
        return static_cast<core::Token>(chosen);
    }
};

std::uint64_t Drafter::vram_bytes(const gguf::Model& file, const Options& o) {
    const std::uint64_t vocab = file.at("markov_w1.weight").dims.at(1);
    return Weights::vram_bytes(file, o.compact_weights) + Scratch(vocab).bytes + std::uint64_t{kLayers} * kRing * kWidth * 4 + (4ull << 20);
}
std::uint64_t Drafter::ram_bytes(const gguf::Model& file, const Options&) { return Weights::ram_bytes(file) + (16ull << 20); }

Drafter::Drafter(vk::Device& device, vk::Kernels& kernels, gops::StreamOps& stream, gops::DenseRunner& dense, gattn::AttentionCore& core, io::IoEngine& io,
                 par::Pool& pool, const gguf::Model& file, gmodel::GpuModel& target, const Options& options, const core::Progress& progress)
    : impl_(std::make_unique<Impl>(device, kernels, stream, dense, core, io, pool, file, target, options, progress)) {}
Drafter::~Drafter() = default;

int Drafter::max_tokens() const { return kBlock; }
void Drafter::propose(core::Token last, int most, const spec::SamplingParams& params, spec::Rng& rng, spec::Draft& out) { impl_->propose(last, most, params, rng, out); }
vk::Status Drafter::observe(vk::Cmd& c, std::int64_t first, std::uint32_t n, std::uint64_t hidden) { return impl_->observe(c, first, n, hidden); }
void Drafter::truncated(std::int64_t size) { impl_->truncated(size); }
float Drafter::floor() const { return impl_->floor; }
void Drafter::set_skip(float share, float per_place) { impl_->skip = share, impl_->skip_step = per_place; }
void Drafter::set_floor(float chance) { impl_->floor = chance; }
double Drafter::conversion_error() const { return impl_->w.conversion_error; }
Timing Drafter::timing() const { return impl_->time; }
void Drafter::reset_timing() { impl_->time = {}; }

}  // namespace eng::dspark
