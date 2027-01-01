// nemo_window TRACE USAGE [--slots N] [--wait US] : replay of the choices of experts of real conversations (nemo_chat --trace), to
// weigh what the copies of the rolling counter cost against what they save, for each window. No model, no card.
// --cold [--learn TRACE2]: only the first 300 tokens after a start, from many places of TRACE, with the counts of USAGE alone or
// mixed with those of the conversations of TRACE2.
// wait: what the card waits longer for one more expert on the processor, measured on the timeline (154 us).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <fstream>
#include <map>
#include <numeric>
#include <string>
#include <vector>

using u32 = std::uint32_t;
struct Rule { u32 window = 200; float margin = 0.01f; double low = 0, high = 0; bool fixed = false; u32 moves = 8; double slow = 0; u32 early = 0, pass = ~0u; };   // pass: copies a pass can have under way (16 in the engine); early: tokens the scores are divided by at least while the window fills (0 = the window); slow: share of the score from the last 1,024 tokens
struct Result { std::vector<double> copies, absent; double window = 0; std::vector<double> blocks; };   // blocks: net cost of each 150 tokens, in ms

int main(int argc, char** argv) {
    std::vector<std::string> names;
    std::size_t slots = 2640;
    double wait = 0.154;
    bool cold = false;
    std::string learn;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--slots") slots = std::stoul(argv[++i]);
        else if (a == "--wait") wait = std::stod(argv[++i]) / 1000;
        else if (a == "--cold") cold = true;
        else if (a == "--learn") learn = argv[++i];
        else names.push_back(a);
    }
    if (names.size() != 2) { std::printf("two files expected\n"); return 1; }
    std::vector<u32> layers;
    const auto trace = [&](const std::string& name) {
    std::ifstream f(name, std::ios::binary);
    std::map<u32, std::vector<u32>> per;                   // of one pass: layer -> experts, ten per position
    std::vector<std::vector<u32>> tokens;
    const auto flush = [&] {
        if (per.empty()) return;
        if (layers.empty()) for (const auto& [l, v] : per) layers.push_back(l);
        std::size_t n = ~std::size_t{0};
        for (const auto& [l, v] : per) n = std::min(n, v.size() / 10);
        for (std::size_t p = 0; p < n; ++p) {
            std::vector<u32> t;
            u32 k = 0;
            for (const auto& [l, v] : per) { for (u32 j = 0; j < 10; ++j) t.push_back(k * 512 + v[p * 10 + j]); ++k; }
            tokens.push_back(std::move(t));
        }
        per.clear();
    };
    for (std::uint16_t r[11]; f.read(reinterpret_cast<char*>(r), 2);) {
        if (r[0] == 0xffff) { f.seekg(20, std::ios::cur); flush(); continue; }
        if (!f.read(reinterpret_cast<char*>(r + 1), 20)) break;
        auto& v = per[r[0]];
        v.insert(v.end(), r + 1, r + 11);
    }
    flush();
    return tokens;
    };
    const std::vector<std::vector<u32>> every = trace(names[0]);
    std::vector<std::vector<u32>> tokens = every;
    const u32 L = static_cast<u32>(layers.size()), E = L * 512;
    std::vector<std::uint64_t> all(41 * 512);
    std::ifstream u(names[1], std::ios::binary);
    u.seekg(20), u.read(reinterpret_cast<char*>(all.data()), static_cast<std::streamsize>(all.size() * 8));
    std::vector<double> count(E);
    for (u32 e = 0; e < E; ++e) count[e] = static_cast<double>(all[layers[e / 512] * 512 + e % 512]);
    double total = std::accumulate(count.begin(), count.end(), 0.0) / 10 / L;
    std::vector<u32> order(E);
    std::iota(order.begin(), order.end(), 0u);
    std::stable_sort(order.begin(), order.end(), [&](u32 a, u32 b) { return count[a] > count[b]; });
    std::printf("%zu tokens, %u layers with experts\n", tokens.size(), L);

    const auto play = [&](const Rule& rule) {
        Result r{std::vector<double>(L), std::vector<double>(L)};
        std::vector<char> here(E);
        for (std::size_t i = 0; i < slots; ++i) here[order[i]] = 1;
        std::vector<int> used(E), seen(E, -1), long_(E);
        std::vector<float> score(E);
        u32 w = rule.window;
        std::size_t start = 0;
        double moved = 0;
        for (std::size_t i = 0; i + 3 <= tokens.size(); i += 3) {   // about three tokens a pass with the drafts
            for (std::size_t t = i; t < i + 3; ++t) for (u32 e : tokens[t]) { if (!here[e] && seen[e] != static_cast<int>(i)) ++r.absent[e / 512]; seen[e] = static_cast<int>(i); }
            if (i % 150 == 0) r.blocks.push_back(0);
            for (std::size_t t = i; t < i + 3; ++t) for (u32 e : tokens[t]) if (seen[e] == static_cast<int>(i)) { r.blocks.back() += here[e] ? 0 : wait; seen[e] = -2; }
            if (rule.fixed) continue;
            for (std::size_t t = i; t < i + 3; ++t) { for (u32 e : tokens[t]) ++long_[e]; if (t >= 1024) for (u32 e : tokens[t - 1024]) --long_[e]; }
            for (std::size_t t = i; t < i + 3; ++t) for (u32 e : tokens[t]) ++used[e];
            const std::size_t from = i + 3 > w ? i + 3 - w : 0;
            for (; start < from; ++start) for (u32 e : tokens[start]) --used[e];
            while (start > from) { --start; for (u32 e : tokens[start]) ++used[e]; }
            std::vector<u32> in, out;
            for (u32 e = 0; e < E; ++e) {
                score[e] = (static_cast<float>((1 - rule.slow) * used[e] / (rule.early ? std::clamp<double>(static_cast<double>(i + 3), rule.early, std::max(w, rule.early)) : w) + rule.slow * long_[e] / 1024) + 0.1f * static_cast<float>(count[e] / total)) * (e < 3 * 512 ? 1.3f : 1.0f);
                if (here[e]) out.push_back(e); else if (used[e]) in.push_back(e);
            }
            const std::size_t k = std::min<std::size_t>({std::size_t{rule.moves} * 3, std::size_t{rule.pass}, in.size(), out.size()});
            std::partial_sort(in.begin(), in.begin() + static_cast<std::ptrdiff_t>(k), in.end(), [&](u32 a, u32 b) { return score[a] > score[b]; });
            std::partial_sort(out.begin(), out.begin() + static_cast<std::ptrdiff_t>(k), out.end(), [&](u32 a, u32 b) { return score[a] < score[b]; });
            std::size_t n = 0;
            for (; n < k && score[in[n]] > score[out[n]] + rule.margin; ++n) here[in[n]] = 1, here[out[n]] = 0, ++r.copies[in[n] / 512];
            r.blocks.back() += 0.1 * static_cast<double>(n);
            moved = 0.9 * moved + 0.1 * static_cast<double>(n) / 3;
            if (rule.high > 0 && i / 3 % 20 == 19) {
                if (moved > rule.high && w > 64) w /= 2;
                else if (moved < rule.low && w < 2048) w *= 2;
            }
            r.window += w * 3.0;
        }
        const auto n = static_cast<double>(tokens.size() / 3 * 3);
        for (auto* v : {&r.copies, &r.absent}) for (double& x : *v) x /= n;
        r.window /= n;
        return r;
    };
    if (cold) {
        // Starts of the same place are compared two by two: cost per token of the first 99 tokens and of the 300.
        struct Way { std::string name; Rule rule; double learned; };
        std::vector<Way> ways{{"as now", {.pass = 16}, 0}};
        for (u32 e : {16u, 32u, 64u, 128u}) ways.push_back({"early " + std::to_string(e), {.early = e, .pass = 16}, 0});
        for (u32 m : {32u, 64u}) for (u32 e : {32u, 64u}) ways.push_back({"early " + std::to_string(e) + ", " + std::to_string(m) + " a pass", {.moves = m, .early = e, .pass = m}, 0});
        std::vector<double> known = count, mine(E);
        const double all_known = total;
        double all_mine = 0;
        if (!learn.empty()) {
            for (const auto& t : trace(learn)) { ++all_mine; for (u32 e : t) ++mine[e]; }
            if (!all_mine) { std::printf("nothing in %s\n", learn.c_str()); return 1; }
            for (double s : {0.3, 0.5, 0.8, 1.0}) for (u32 e : {0u, 32u, 64u}) ways.push_back({"learned " + std::to_string(s).substr(0, 3) + ", early " + std::to_string(e), {.early = e, .pass = 16}, s});
        }
        std::vector<std::vector<std::pair<double, double>>> costs(ways.size());
        for (std::size_t at = 0; at + 300 <= every.size(); at += 600) {
            tokens.assign(every.begin() + static_cast<std::ptrdiff_t>(at), every.begin() + static_cast<std::ptrdiff_t>(at + 300));
            for (std::size_t k = 0; k < ways.size(); ++k) {
                const double s = ways[k].learned;
                total = 1;
                for (u32 e = 0; e < E; ++e) count[e] = (1 - s) * known[e] / all_known + (s > 0 ? s * mine[e] / all_mine : 0);
                std::stable_sort(order.begin(), order.end(), [&](u32 a, u32 b) { return count[a] > count[b]; });
                const Result r = play(ways[k].rule);
                costs[k].push_back({r.blocks[0] / 150, (r.blocks[0] + r.blocks[1]) / 300});
            }
        }
        const auto n = static_cast<double>(costs[0].size());
        if (n < 2) { std::printf("trace too short\n"); return 1; }
        std::printf("%.0f starts; ms per token of the first 150 tokens and of the first 300, then the gain on the present way, 95 %%\n", n);
        for (std::size_t k = 0; k < ways.size(); ++k) {
            std::printf("%-28s", ways[k].name.c_str());
            for (int part = 0; part < 2; ++part) {
                double mean = 0, gain = 0, square = 0;
                for (std::size_t i = 0; i < costs[k].size(); ++i) {
                    const auto value = [&](std::size_t w) { return part ? costs[w][i].second : costs[w][i].first; };
                    const double d = value(0) - value(k);
                    mean += value(k) / n, gain += d / n, square += d * d / n;
                }
                std::printf("  %6.2f  gain %+5.2f +- %.2f", mean, gain, 1.96 * std::sqrt(std::max(0.0, square - gain * gain) / (n - 1)));
            }
            std::printf("\n");
        }
        return 0;
    }
    const Result base = play({.fixed = true});
    const auto sum = [](const std::vector<double>& v, u32 a, u32 b) { return std::accumulate(v.begin() + a, v.begin() + b, 0.0); };
    std::printf("no copies: %.1f experts of the processor per token\n", sum(base.absent, 0, L));
    const auto show = [&](const std::string& name, const Rule& rule) {
        const Result r = play(rule);
        const double c = sum(r.copies, 0, L), g = (sum(base.absent, 0, L) - sum(r.absent, 0, L)) * wait;
        std::printf("%-22s window %5.0f  copies/token %5.2f (PCIe %5.2f ms)  absent %5.1f  saves %5.2f ms, less copies at 0.07 ms %5.2f, at 0.15 ms %5.2f |", name.c_str(), r.window, c, c * .51,
                    sum(r.absent, 0, L), g, g - .07 * c, g - .15 * c);
        for (const auto& [a, b] : {std::pair{0u, 3u}, {3u, 14u}, {14u, L}}) std::printf(" layers %u-%u: %.2f copies, saves %.2f;", a, b - 1, sum(r.copies, a, b), (sum(base.absent, a, b) - sum(r.absent, a, b)) * wait);
        std::printf("\n"), std::fflush(stdout);
    };
    for (u32 w : {64u, 128u, 200u, 256u, 512u, 1024u, 2048u}) show("fixed " + std::to_string(w), {.window = w});
    for (float m : {0.0f, 0.02f, 0.03f, 0.05f}) for (u32 w : {128u, 256u}) show("fixed " + std::to_string(w) + ", margin " + std::to_string(m).substr(0, 4), {.window = w, .margin = m});
    for (u32 m : {2u, 4u, 6u, 12u, 16u, 24u}) for (u32 w : {128u, 256u}) show("fixed " + std::to_string(w) + ", at most " + std::to_string(m), {.window = w, .moves = m});
    for (double s : {0.2, 0.35, 0.5, 0.65}) for (u32 w : {64u, 128u}) show(std::to_string(w) + " and 1024, share " + std::to_string(s).substr(0, 4), {.window = w, .slow = s});
    {   // the best that a changing window could do: for each 150 tokens, the best of the fixed ones
        std::vector<std::vector<double>> b;
        for (u32 w : {64u, 128u, 256u, 512u, 1024u, 2048u}) b.push_back(play({.window = w}).blocks);
        double least = 0;
        for (std::size_t i = 0; i < b[0].size(); ++i) { double m = b[0][i]; for (const auto& v : b) m = std::min(m, v[i]); least += m; }
        for (const auto& v : b) std::printf("%.2f ", std::accumulate(v.begin(), v.end(), 0.0) / static_cast<double>(tokens.size()));
        std::printf("ms per token for 64 to 2048; best window of each 150 tokens: %.2f\n", least / static_cast<double>(tokens.size()));
    }
    for (const auto& [a, b] : {std::pair{0.3, 1.0}, {0.5, 2.0}, {1.0, 3.0}, {2.0, 4.0}}) show("steps " + std::to_string(a).substr(0, 3) + " to " + std::to_string(b).substr(0, 3), {.window = 128, .low = a, .high = b});
    return 0;
}
