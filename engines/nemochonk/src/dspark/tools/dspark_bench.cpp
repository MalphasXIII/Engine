// dspark_bench <first shard> <engram file> <dspark file> [--vram-gb n] [--ram-gb n] [--tokens n] [--new n]
//              [--window 4..7] [--skip share] [--ram-skip share] <prompt, or @UTF-8 file>
// Writes the same answer without and with the draft model, both greedy and in fast mode. Prints the share of
// drafted tokens accepted at each place of the block, the time of each part and the real speed.
#include <windows.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "../../gmodel/src/access.h"
#include "../../gmodel/tools/rig.h"
#include "eng/dspark/drafter.h"
#include "eng/tok/tokenizer.h"
#include "util.h"

using namespace eng;
using namespace eng::gmodel;
using Clock = std::chrono::steady_clock;

namespace {
double since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

int run(int argc, char** argv) {
    const vkt::Args args(argc, argv);
    if (args.rest.size() < 4) {
        std::fprintf(stderr, "usage: dspark_bench <first shard> <engram file> <dspark file> [options] <prompt>\n");
        return 2;
    }
    const auto file = gguf::Model::open(args.rest[0], {}, std::filesystem::path(args.rest[1]));
    const auto small = gguf::Model::open(args.rest[2]);
    const tok::Tokenizer tokenizer(file.metadata());
    std::string text = args.rest.back();
    if (text.starts_with('@')) {
        std::ifstream in(text.substr(1), std::ios::binary);
        if (!in) throw std::runtime_error("cannot read " + text.substr(1));
        text.assign(std::istreambuf_iterator<char>(in), {});
    }
    std::vector<std::int32_t> prompt = tokenizer.encode(text, true);
    if (args.has("--tokens")) prompt.resize(std::min(prompt.size(), static_cast<std::size_t>(std::stoul(args.value("--tokens")))));
    const std::size_t fresh = std::stoul(args.value("--new", "120"));
    const int window = std::stoi(args.value("--window", "5"));

    vk::DeviceOptions device;
    device.vram_cap = 15500ull << 20;
    device.vram_reserve = 128ull << 20;
    auto dev = vkt::must(vk::Device::create(device), "device");
    RigOptions o;
    o.vram_experts = static_cast<std::uint64_t>(std::stod(args.value("--vram-gb", "7.8")) * 1e9);
    o.ram_experts = static_cast<std::uint64_t>(std::stod(args.value("--ram-gb", "40")) * 1e9);
    o.model.context_max = 32768;
    o.half_life = 5120;
    o.model.ahead = static_cast<std::uint32_t>(std::stoul(args.value("--ahead", "0")));
    o.threads = std::stoi(args.value("--threads", "0"));
    o.model.direct_ram_bytes = static_cast<std::uint64_t>(std::stod(args.value("--direct-gb", "0")) * 1e9);
    o.model.prepared_bytes = static_cast<std::uint64_t>(std::stod(args.value("--prepared-gb", "0")) * 1e9);
    o.model.balance = !args.has("--no-balance");
    o.model.keep_awake = !args.has("--no-awake");
    std::printf("draft model: %.2f GB of VRAM, %.2f GB of RAM\n", static_cast<double>(dspark::Drafter::vram_bytes(small, {})) / 1e9, static_cast<double>(dspark::Drafter::ram_bytes(small, {})) / 1e9);
    Rig rig(*dev, file, o);
    GpuModel& m = *rig.model;
    std::printf("RAM the card can read: %.2f GB\n", static_cast<double>(m.direct_ram_bytes()) / 1e9);
    auto t = Clock::now();
    dspark::Drafter draft(*dev, *rig.kernels, *rig.stream, *rig.dense, *rig.core, rig.io, rig.pool, small, m, {});
    std::printf("draft model loaded in %.1f s, largest conversion error of a row %.4f\n", since(t), draft.conversion_error());
    draft.set_floor(std::stof(args.value("--floor", "0")));
    draft.set_skip(std::stof(args.value("--draft-skip", "0")), std::stof(args.value("--draft-step", "0")));
    rig.store.warm_up();
    m.set_mode(core::Mode::Approx, std::stof(args.value("--skip", "0.35")));
    rig.store.set_ram_skip(std::stof(args.value("--ram-skip", "0.15")));

    const std::size_t vocab = m.vocab();
    std::vector<float> logits(8 * vocab);
    const auto best = [&](std::size_t row) {
        const float* p = logits.data() + row * vocab;
        return static_cast<std::int32_t>(std::max_element(p, p + vocab) - p);
    };
    const auto read = [&] {
        m.truncate(0);
        for (std::size_t at = 0; at < prompt.size(); at += 8) {
            const std::size_t n = std::min<std::size_t>(8, prompt.size() - at);
            const bool last = at + n == prompt.size();
            m.forward({&prompt[at], n}, last, last ? std::span<float>(logits).first(vocab) : std::span<float>());
        }
        return best(0);
    };
    (void)read();                                 // brings the experts of the prompt in
    // --quality: the given text read 8 tokens at a time, exactly, then with several shares of skipped RAM experts.
    // Against the exact pass: how often the most likely token is the same, and the divergence of the two laws.
    if (args.has("--quality")) {
        std::vector<std::vector<float>> exact;      // log-probabilities, one row per position
        const auto log_law = [&](const float* p, std::vector<float>& out) {
            const double top = *std::max_element(p, p + vocab);
            double sum = 0;
            for (std::size_t i = 0; i < vocab; ++i) sum += std::exp(p[i] - top);
            const double base = top + std::log(sum);
            out.resize(vocab);
            for (std::size_t i = 0; i < vocab; ++i) out[i] = static_cast<float>(p[i] - base);
        };
        const float shares[] = {-1, -1, 0.15f, 0.25f, 0.30f, 0.35f, 0.40f, 0.50f, 0.60f};
        std::printf("%-10s %8s %10s %12s %12s %10s\n", "RAM skip", "tokens", "same top", "divergence", "mean loss", "skipped");
        for (const float share : shares) {
            if (share < 0) m.set_mode(core::Mode::Exact, 0);
            else m.set_mode(core::Mode::Approx, std::max(0.35f, share)), rig.store.set_ram_skip(share);
            rig.store.reset_stats();
            m.truncate(0);
            std::vector<float> law;
            double same = 0, divergence = 0, loss = 0;
            std::size_t count = 0;
            const bool first = exact.empty();
            for (std::size_t at = 0; at + 8 < prompt.size(); at += 8) {
                m.forward({&prompt[at], 8}, 8, std::span<float>(logits).first(8 * vocab));
                for (std::size_t i = 0; i < 8; ++i) {
                    log_law(logits.data() + i * vocab, law);
                    loss -= law[static_cast<std::size_t>(prompt[at + i + 1])];
                    if (first) { exact.push_back(law); ++count; continue; }
                    const std::vector<float>& e = exact[at + i];
                    same += std::max_element(e.begin(), e.end()) - e.begin() == std::max_element(law.begin(), law.end()) - law.begin();
                    for (std::size_t v = 0; v < vocab; ++v) divergence += std::exp(static_cast<double>(e[v])) * (static_cast<double>(e[v]) - law[v]);
                    ++count;
                }
            }
            const auto c = rig.store.cache_stats();
            const double n = static_cast<double>(count);
            std::printf("%-10s %8zu %8.1f %% %12.4f %12.4f %8.1f %%\n", share < 0 ? "exact" : std::to_string(share).substr(0, 4).c_str(), count, first ? 100.0 : 100 * same / n, divergence / n, loss / n,
                        100 * static_cast<double>(c.skipped) / static_cast<double>(std::max<std::uint64_t>(c.selections, 1)));
        }
        return 0;
    }
    m.set_listener(&draft);
    if (args.has("--parts")) dev->profile(true);

    const auto spin = static_cast<std::uint32_t>(std::stoul(args.value("--spin", "50"))), poll = static_cast<std::uint32_t>(std::stoul(args.value("--poll", "0")));
    rig.pool.set_spin(spin), m.set_poll(poll);
    const par::LogicalCpu mine = par::topology().front();
    const auto pin = [&](bool on) {               // this thread on the processor the workers leave free
        GROUP_AFFINITY where{}, before{};
        GetThreadGroupAffinity(GetCurrentThread(), &before);
        static const GROUP_AFFINITY all = before;
        where.Group = mine.group, where.Mask = KAFFINITY{1} << mine.number;
        SetThreadGroupAffinity(GetCurrentThread(), on ? &where : &all, nullptr);
    };
    pin(args.has("--pin"));

    // --abba NAME: the same text, imposed after a first run, written 12 times in the order ABBAABBAABBA with one
    // setting off (A) and on (B). Everything else, memory included, stays as it is.
    const std::string studied = args.value("--abba", "");
    std::vector<int> order{0, 1, 0, 1};           // 0: without the draft model, 1: with it, 2: A, 3: B
    if (!studied.empty()) order = {1, 1, 2, 3, 3, 2, 2, 3, 3, 2, 2, 3, 3, 2};
    // --abba sweep --list S:T,S:T,...: each value once, then again in reverse order, to choose what to compare.
    std::vector<std::string> sweep;
    std::size_t turn = 0;
    if (studied == "sweep") {
        std::string all = args.value("--list");
        for (std::size_t at = 0; at <= all.size();) {
            const std::size_t end = std::min(all.find(',', at), all.size());
            sweep.push_back(all.substr(at, end - at)), at = end + 1;
        }
        order = {1, 1};
        order.insert(order.end(), 2 * sweep.size(), 3);
    }
    std::vector<std::int32_t> reference;
    struct Run { double per_second, pass, per_pass, route, cpu, proposal, copied, used; };
    std::array<std::vector<Run>, 2> compared;

    for (const int kind : order) {
        const bool on = kind != 0;
        if (kind >= 2) {
            if (studied == "awake") m.set_keep_awake(kind == 3);
            else if (studied == "learned") m.set_ahead_learned(kind == 3);
            else if (studied == "early") m.set_record_early(kind == 3);
            else if (studied == "prepared") m.set_prepared(kind == 3);
            else if (studied == "waves") gops::DenseRunner::set_waves(static_cast<std::uint32_t>(std::stoul(args.value(kind == 3 ? "--b" : "--a"))));
            else if (studied == "cpu-first") m.set_cpu_first(kind == 3);
            else if (studied == "group") m.set_group_copies(kind == 3);
            else if (studied == "wake") rig.pool.set_cascade(kind == 3), m.set_cpu_first(kind == 3);
            else if (studied == "cascade") rig.pool.set_cascade(kind == 3);
            else if (studied == "spin") rig.pool.set_spin(static_cast<std::uint32_t>(std::stoul(args.value(kind == 3 ? "--b" : "--a"))));
            else if (studied == "poll") m.set_poll(static_cast<std::uint32_t>(std::stoul(args.value(kind == 3 ? "--b" : "--a"))));
            else if (studied == "pin") pin(kind == 3);
            else if (studied == "overlap") rig.stream->set_overlap(kind == 3);
            else if (studied == "tonight") {      // A: the version installed on the evening of 30 December, shaders apart
                m.set_ahead_learned(kind == 3), m.set_record_early(kind == 3), m.set_poll(kind == 3 ? poll : 0), rig.pool.set_spin(kind == 3 ? spin : 50);
            }
            else if (studied == "ram-skip") rig.store.set_ram_skip(std::stof(args.value(kind == 3 ? "--b" : "--a")));
            else if (studied == "floor") draft.set_floor(std::stof(args.value(kind == 3 ? "--b" : "--a")));
            else if (studied == "draft-skip" || studied == "sweep") {   // SHARE or SHARE:STEP
                const std::string v = studied == "sweep" ? sweep[turn < sweep.size() ? turn : 2 * sweep.size() - 1 - turn] : args.value(kind == 3 ? "--b" : "--a");
                const auto colon = v.find(':');
                draft.set_skip(std::stof(v), colon == std::string::npos ? 0.f : std::stof(v.substr(colon + 1)));
                if (studied == "sweep") std::printf("%-10s ", v.c_str()), ++turn;
            }
            else throw std::invalid_argument("--abba: awake, learned, prepared, early, waves, cpu-first, cascade, wake, group, spin, poll, pin, tonight, ram-skip, floor or draft-skip");
        }
        const bool imposed = !studied.empty() && !reference.empty();
        std::int32_t last = read();
        std::vector<std::int32_t> out{last};
        Access::measure_parts(m, args.has("--output"));
        m.reset_timing();
        rig.store.reset_stats();
        draft.reset_timing();
        std::vector<std::uint64_t> accepted(8), proposed(8);
        double sure = 0;
        std::uint64_t passes = 0;
        double drawing = 0;
        spec::Sampler sampler(vocab);
        std::vector<float> law(vocab);
        spec::Rng rng(1);
        if (args.has("--parts")) dev->profile(true);
        std::FILE* trace = on && args.value("--trace", "").size() ? std::fopen(args.value("--trace", "").c_str(), "ab") : nullptr;
        m.trace_ahead(trace);
        // --pace FILE: one line per pass: tokens verified, tokens accepted, ms of the pass, ms of the proposal, then the
        // confidence of each token. --vary: 0 to 5 tokens at random, so that the cost of one more can be told apart.
        std::FILE* pace = on && args.value("--pace", "").size() ? std::fopen(args.value("--pace", "").c_str(), "a") : nullptr;
        if (pace) std::fprintf(pace, "# %s\n", args.has("--vary") ? "varied" : "full");
        spec::Rng lengths(7);
        t = Clock::now();
        while (out.size() < fresh && last != tokenizer.eos()) {
            spec::Draft d;
            const auto before = Clock::now();
            const int most = args.has("--vary") ? std::min(5, static_cast<int>(lengths.uniform() * 6)) : std::min(window, 5);
            if (on) draft.propose(last, most, {0.f, 1.f, 0.f, 0}, rng, d);
            const double proposal_s = since(before);
            std::vector<std::int32_t> input{last};
            for (const auto& x : d.tokens) input.push_back(x.id), sure += x.confidence;
            const std::int64_t base = m.size();
            const auto verifying = Clock::now();
            m.forward(input, static_cast<int>(input.size()), std::span<float>(logits).first(input.size() * vocab));
            const double pass_s = since(verifying);
            if (args.has("--temperature")) {      // what a real answer pays on the processor, not used here
                const auto from = Clock::now();
                for (std::size_t i = 0; i < input.size(); ++i) sampler.probabilities(std::span<const float>(logits).subspan(i * vocab, vocab), {std::stof(args.value("--temperature")), 0.95f, 0.f, 0}, law);
                drawing += since(from);
            }
            std::size_t kept = 0;
            for (std::size_t i = 0; i < d.tokens.size(); ++i) ++proposed[i];
            const auto next = [&](std::size_t row) {   // hides the free choice when the text is imposed
                if (imposed && out.size() < reference.size()) return reference[out.size()];
                const float* p = logits.data() + row * vocab;
                return static_cast<std::int32_t>(std::max_element(p, p + vocab) - p);
            };
            while (kept < d.tokens.size() && next(kept) == d.tokens[kept].id && d.tokens[kept].id != tokenizer.eos()) ++accepted[kept], out.push_back(d.tokens[kept++].id);
            last = next(kept);
            out.push_back(last);
            if (pace) {
                std::fprintf(pace, "%zu %zu %.3f %.3f", d.tokens.size(), kept, 1e3 * pass_s, 1e3 * proposal_s);
                for (const auto& x : d.tokens) std::fprintf(pace, " %.4f", x.confidence);
                std::fprintf(pace, "\n");
            }
            if (kept < d.tokens.size()) m.truncate(base + 1 + static_cast<std::int64_t>(kept));
            ++passes;
        }
        const double s = since(t), n = static_cast<double>(passes);
        m.trace_ahead(nullptr);
        if (trace) std::fclose(trace);
        if (pace) std::fclose(pace);
        const gmodel::Timing g = m.timing();
        const auto c = rig.store.cache_stats();
        if (!studied.empty() && reference.empty()) reference = out;
        if (kind >= 2) {
            const dspark::Timing q = draft.timing();
            const Run r{static_cast<double>(out.size() - 1) / s, g.total / n, static_cast<double>(out.size() - 1) / n, g.wait_route / n, g.wait_cpu_experts / n, q.total / static_cast<double>(std::max<std::uint64_t>(q.proposals, 1)),
                        static_cast<double>(g.ahead_copied) / n, static_cast<double>(g.ahead_used) / n};
            compared[static_cast<std::size_t>(kind - 2)].push_back(r);
            std::printf("%c %6.2f tokens/s, %5.2f tokens per pass, pass %6.1f ms (router %5.1f, CPU experts %5.1f), proposal %5.1f ms, draft experts %4.1f, base %4.1f, head %4.1f, ahead %5.1f copied %5.1f used, processor %5.1f experts\n", kind == 3 ? 'B' : 'A', r.per_second, r.per_pass, r.pass, r.route, r.cpu, r.proposal, static_cast<double>(q.experts) / static_cast<double>(std::max<std::uint64_t>(q.proposals, 1)), q.base / static_cast<double>(std::max<std::uint64_t>(q.proposals, 1)), q.head / static_cast<double>(std::max<std::uint64_t>(q.proposals, 1)), r.copied, r.used,
                        static_cast<double>(g.cpu_experts) / n);
            std::fflush(stdout);
            continue;
        }
        const double pairs = static_cast<double>(std::max<std::uint64_t>(c.selections, 1));
        std::printf("\n== %s: %zu tokens in %llu passes, %.2f s, %.2f tokens/s, %.2f tokens per pass\n", on ? "with the draft model" : "without", out.size(), static_cast<unsigned long long>(passes), s,
                    static_cast<double>(out.size() - 1) / s, static_cast<double>(out.size() - 1) / n);
        std::printf("  large model, ms per pass: total %.1f = router %.1f, disk %.1f, CPU experts %.1f, logits %.1f, recording %.1f\n", g.total / n, g.wait_route / n, g.wait_disk / n, g.wait_cpu_experts / n, g.wait_logits / n, g.record / n);
        std::printf("  steps, ms per pass: choose %.2f, open %.2f, hand out %.2f, share %.2f, submit %.2f, start processor %.2f, ahead %.2f, close %.2f; converting the inputs %.2f\n", g.step[0] / n, g.step[1] / n, g.step[2] / n,
                    g.step[3] / n, g.step[4] / n, g.step[5] / n, g.step[6] / n, g.step[7] / n, g.step[8] / n);
        std::printf("  experts from RAM per pass: %.1f by the processor, %.1f by the card\n", static_cast<double>(g.cpu_experts) / n, static_cast<double>(g.direct_experts) / n);
        std::printf("  copied ahead per pass: %.1f, used %.1f, right but late %.1f\n", static_cast<double>(g.ahead_copied) / n, static_cast<double>(g.ahead_used) / n, static_cast<double>(g.ahead_late) / n);
        double cpu_all = 0, card_all = 0;
        for (std::size_t l = 0; l < 40; ++l) cpu_all += g.layer_cpu[l], card_all += g.layer_card[l];
        std::printf("  expert time per pass: processor %.1f ms, card %.1f; card idle %.1f, processor idle %.1f; learned: processor x%.2f, card %.3f ms per expert, link %.1f GB/s\n", cpu_all / n, card_all / n,
                    g.card_idle / n, g.cpu_idle / n, g.cpu_scale, g.unit_ms, g.link_gb_per_s);
        if (args.has("--layers")) {
            std::printf("  by layer, processor/card, ms:");
            for (std::size_t l = 0; l < 40; ++l) std::printf(" %.1f/%.1f", g.layer_cpu[l] / n, g.layer_card[l] / n);
            std::printf("\n");
        }
        if (args.has("--temperature")) std::printf("  sampling the %.1f rows of a pass on the processor: %.2f ms per pass\n", static_cast<double>(m.timing().positions) / n, 1e3 * drawing / n);
        if (args.has("--output")) std::printf("  output part on the card: %.2f ms per pass\n", Access::parts(m)[Access::Output] / n);
        std::printf("  experts: %.1f %% VRAM, %.1f %% RAM, %.1f %% SSD, %.1f %% skipped\n", 100 * static_cast<double>(c.vram_hits) / pairs, 100 * static_cast<double>(c.ram_hits) / pairs, 100 * static_cast<double>(c.misses) / pairs, 100 * static_cast<double>(c.skipped) / pairs);
        if (on) {
            const dspark::Timing q = draft.timing();
            const double k = static_cast<double>(std::max<std::uint64_t>(q.proposals, 1));
            std::printf("  draft model, ms per proposal: total %.1f = card %.1f, experts %.1f (%.1f of them), head %.1f (sampling %.1f)\n", q.total / k, q.wait_gpu / k, q.wait_experts / k, static_cast<double>(q.experts) / k, q.head / k, q.sampling / k);
            std::uint64_t all = 0;
            std::printf("  accepted at place 1..5:");
            for (std::size_t i = 0; i < 5; ++i) std::printf(" %.0f %%", 100.0 * static_cast<double>(accepted[i]) / static_cast<double>(std::max<std::uint64_t>(proposed[i], 1))), all += proposed[i];
            std::printf("; mean confidence %.2f\n", sure / static_cast<double>(std::max<std::uint64_t>(all, 1)));
        }
        std::printf("  text: %.300s\n", tokenizer.decode(out).c_str());
    }
    if (!studied.empty() && studied != "sweep") {
        std::printf("== %s: the pairs, B compared with A\n", studied.c_str());
        double sum = 0, squares = 0;
        const std::size_t pairs = compared[0].size();
        for (std::size_t i = 0; i < pairs; ++i) {
            const double gain = 100 * (compared[1][i].per_second / compared[0][i].per_second - 1);
            sum += gain, squares += gain * gain;
            std::printf(" %+.1f %%", gain);
        }
        const double mean = sum / static_cast<double>(pairs);
        std::printf("; mean %+.1f %%, standard error %.1f\n", mean, std::sqrt(std::max(0.0, squares / static_cast<double>(pairs) - mean * mean) / static_cast<double>(pairs - 1)));
    }
    if (args.has("--parts"))
        for (const auto& x : dev->profile()) std::printf("  part %-60s %9.1f ms %7llu times, %.3f ms each\n", x.name.c_str(), x.ms, static_cast<unsigned long long>(x.count), x.ms / static_cast<double>(x.count));
    m.set_listener(nullptr);
    return 0;
}
}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    try { return run(argc, argv); }
    catch (const std::exception& e) { std::printf("FATAL %s\n", e.what()); return 1; }
}
