// nemo_replay TRACE PROFILE [--slots N] : replays the experts used in real conversations (nemo_chat --trace) against
// several ways of choosing which ones stay on the card. Hit rate over every use, and copies per token.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <string>
#include <vector>

namespace {
constexpr int kExperts = 512, kIds = 41 * kExperts;
std::vector<char> load(const char* p) { std::ifstream f(p, std::ios::binary); return {std::istreambuf_iterator<char>(f), {}}; }
}

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc < 3) return std::printf("usage: nemo_replay TRACE PROFILE [--slots N]\n"), 1;
    std::size_t slots = 2800;
    for (int i = 3; i + 1 < argc; ++i) if (!std::strcmp(argv[i], "--slots")) slots = std::stoul(argv[i + 1]);
    const auto raw = load(argv[1]), prof = load(argv[2]);
    std::vector<std::vector<int>> tokens;                  // experts of each token, all conversations in a row
    {
        const auto* r = reinterpret_cast<const std::uint16_t*>(raw.data());
        std::map<int, std::vector<int>> per;
        const auto flush = [&] {
            if (per.empty()) return;
            std::size_t n = ~std::size_t{0};
            for (auto& [l, v] : per) n = std::min(n, v.size() / 10);
            for (std::size_t i = 0; i < n; ++i) {
                tokens.emplace_back();
                for (auto& [l, v] : per) tokens.back().insert(tokens.back().end(), v.begin() + static_cast<std::ptrdiff_t>(i * 10), v.begin() + static_cast<std::ptrdiff_t>(i * 10 + 10));
            }
            per.clear();
        };
        for (std::size_t i = 0; i + 22 <= raw.size(); i += 22, r += 11) {
            if (r[0] == 0xffff) { flush(); continue; }
            for (int k = 1; k < 11; ++k) per[r[0]].push_back(r[0] * kExperts + r[k]);
        }
        flush();
    }
    const int n = static_cast<int>(tokens.size());
    const double uses = static_cast<double>(tokens[0].size());
    std::vector<std::uint64_t> count(kIds);
    std::memcpy(count.data(), prof.data() + 20, sizeof(std::uint64_t) * kIds);
    std::vector<int> ids;
    std::vector<char> layer(41);
    for (int e : tokens[0]) layer[static_cast<std::size_t>(e / kExperts)] = 1;
    for (int e = 0; e < kIds; ++e) if (layer[static_cast<std::size_t>(e / kExperts)]) ids.push_back(e);
    std::vector<float> prior(kIds);
    for (int e : ids) prior[e] = static_cast<float>(static_cast<double>(count[e]) / 1e5);
    std::vector<int> order = ids;
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return prior[a] > prior[b]; });
    std::vector<char> fixed(kIds);
    for (std::size_t i = 0; i < slots; ++i) fixed[order[i]] = 1;
    std::printf("%d tokens, %.0f uses each, %zu experts, %zu on the card\n", n, uses, ids.size(), slots);

    for (int w : {1, 3, 16, 64, 200}) {
        std::vector<int> last(kIds, -1000000);
        double again = 0;
        for (int i = 0; i < n; ++i) { for (int e : tokens[i]) again += i - last[e] <= w; for (int e : tokens[i]) last[e] = i; }
        std::printf("used again within %3d tokens: %.1f %%\n", w, 100 * again / uses / n);
    }

    // value(i): scores after token i. At most `budget` exchanges per token, each worth more than `margin`.
    std::vector<float> s(kIds);
    const auto play = [&](const char* name, double a, const std::function<void(int)>& begin, std::size_t budget, float margin) {
        std::vector<char> in = fixed;
        double hit = 0, moved = 0;
        std::vector<int> out_, in_;
        for (int i = 0; i < n; ++i) {
            for (int e : tokens[i]) hit += in[e];
            begin(i);
            out_.clear(), in_.clear();
            for (int e : ids) (in[e] ? in_ : out_).push_back(e);
            const std::size_t b = std::min({budget, in_.size(), out_.size()});
            std::partial_sort(out_.begin(), out_.begin() + static_cast<std::ptrdiff_t>(b), out_.end(), [&](int x, int y) { return s[x] > s[y]; });
            std::partial_sort(in_.begin(), in_.begin() + static_cast<std::ptrdiff_t>(b), in_.end(), [&](int x, int y) { return s[x] < s[y]; });
            for (std::size_t k = 0; k < b && s[out_[k]] > s[in_[k]] + margin; ++k) in[out_[k]] = 1, in[in_[k]] = 0, ++moved;
        }
        std::printf("%-8s %4.0f  at most %2zu copies, margin %.3f: %.1f %% on the card, %.1f copies per token\n", name, a, budget, margin, 100 * hit / uses / n, moved / n);
    };
    play("fixed", 0, [](int) {}, 0, 0);
    std::vector<float> sum(kIds);
    const auto window = [&](int w, float p) {
        std::fill(sum.begin(), sum.end(), 0.0f);
        return [&, w, p](int i) {
            for (int e : tokens[i]) sum[e] += 1;
            if (i >= w) for (int e : tokens[i - w]) sum[e] -= 1;
            for (int e : ids) s[e] = sum[e] / static_cast<float>(w) + p * prior[e];
        };
    };
    for (int w : {25, 50, 100, 200, 400})
        for (auto [b, m] : {std::pair<std::size_t, float>{2, .01f}, {4, .01f}, {8, .01f}, {16, .01f}, {64, 0.f}}) play("window", w, window(w, .1f), b, m);
    for (float p : {0.f, .03f, .3f, 1.f}) std::printf("prior %.2f: ", p), play("window", 200, window(200, p), 8, .01f);
    for (float m : {.005f, .02f, .04f}) play("window", 200, window(200, .1f), 8, m);
    const auto decay = [&](float tau) {
        std::fill(sum.begin(), sum.end(), 0.0f);
        return [&, tau](int i) {
            for (int e : ids) sum[e] *= 1 - 1 / tau;
            for (int e : tokens[i]) sum[e] += 1 / tau;
            for (int e : ids) s[e] = sum[e] + .1f * prior[e];
        };
    };
    for (float t : {25.f, 50.f, 100.f, 200.f}) for (std::size_t b : {4u, 8u}) play("decay", t, decay(t), b, .01f);
    // Perfect knowledge of the next h tokens, then the counter for the rest.
    for (int h : {1, 3, 10, 30, 100, 200})
        for (std::size_t b : {4u, 8u, 16u, 64u}) {
            const auto w = window(200, .1f);
            play("future", h, [&, h](int i) {
                w(i);
                for (int e : ids) s[e] *= .05f;
                for (int j = i + 1; j <= std::min(n - 1, i + h); ++j) for (int e : tokens[j]) s[e] += 1.0f / static_cast<float>(h);
            }, b, 0);
        }
    return 0;
}
