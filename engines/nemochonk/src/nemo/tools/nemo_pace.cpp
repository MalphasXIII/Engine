// nemo_pace FILE.gguf CALLS [--usage FILE] [--dflash FILE] [--screen S] [--rounds N] [--try K=V,...]...
// Times again the calls recorded by nemo_chat --record: same tokens, same passes, whatever the answers. The settings
// take turns, A B C C B A, on the same loaded model; one first round is not counted. The first is the plain one. Settings:
// share, reuse, moves, window, first, margin, screen. Differences: from the median of each call, 95 % uncertainty over the calls.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>

#include "eng/nemo/fast.h"
#include "eng/nemo/words.h"

using namespace eng;
using Clock = std::chrono::steady_clock;

namespace {
double ms(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }
void set(nemo::FastOptions& o, const std::string& text) {
    std::istringstream all(text);
    for (std::string one; std::getline(all, one, ',');) {
        const auto at = one.find('=');
        if (at == std::string::npos) throw std::runtime_error("setting without a value: " + one);
        const std::string k = one.substr(0, at);
        const float v = std::stof(one.substr(at + 1));
        if (k == "reuse") o.reuse = v != 0;
        else if (k == "split") o.split = static_cast<int>(v);
        else if (k == "few") o.few_words = v != 0;
        else if (k == "share") o.share = v != 0;
        else if (k == "moves") o.moves = static_cast<std::uint32_t>(v);
        else if (k == "window") o.window = static_cast<std::uint32_t>(v);
        else if (k == "first") o.first_layers = v;
        else if (k == "margin") o.move_margin = v;
        else if (k == "screen") o.screen = v;
        else throw std::runtime_error("unknown setting: " + k);
    }
}
struct Call { char what; std::vector<std::int32_t> v; };
struct Talk { std::vector<Call> calls; std::size_t read = 0, written = 0; };
}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::string path, script;
    std::vector<std::string> set_{""};
    nemo::FastOptions o;
    int rounds = 6;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--usage") o.usage = argv[++i];
        else if (a == "--dflash") o.dflash = argv[++i];
        else if (a == "--screen") o.screen = std::stof(argv[++i]);
        else if (a == "--rounds") rounds = std::stoi(argv[++i]);
        else if (a == "--try") set_.push_back(argv[++i]);
        else if (path.empty()) path = a;
        else script = a;
    }
    try {
        std::vector<Talk> talks;
        std::ifstream f(script);
        for (std::string line; std::getline(f, line);) {
            std::istringstream s(line);
            Call c;
            s >> c.what;
            for (std::int32_t x; s >> x;) c.v.push_back(x);
            if (c.what == 'r') talks.emplace_back(), talks.back().read = c.v.size();
            if (talks.empty()) throw std::runtime_error("not a file of calls: " + script);
            if (c.what == 'k') talks.back().written += static_cast<std::size_t>(c.v.at(0));
            talks.back().calls.push_back(std::move(c));
        }
        const auto model = gguf::Model::open(path, {}, std::nullopt, {.keep_cached = true});
        if (o.screen > 0) o.draft_words = nemo::draft_words(tok::Tokenizer(model.metadata())), std::printf("%zu tokens for the draft\n", o.draft_words.size());
        nemo::Fast fast(model, o);
        const nemo::FastOptions base = fast.tuning();
        std::printf("%zu conversations, %u experts on the card\n", talks.size(), fast.experts_on_card());
        struct Time { double reading = 0, writing = 0, card = 0, processor = 0; };
        std::vector<double> clock;                         // of each propose() and forward() of the writing
        const auto play = [&](const Talk& t) {
            Time r;
            auto t0 = Clock::now();
            std::uint32_t first = 0;
            for (const Call& c : t.calls) {
                const auto t1 = Clock::now();
                if (c.what == 'r') {
                    fast.truncate(0);
                    for (std::size_t i = 0; i < c.v.size(); i += 8) fast.forward(std::span(c.v).subspan(i, std::min<std::size_t>(8, c.v.size() - i)));
                    r.reading = ms(t0), fast.reset_stats(), t0 = Clock::now();
                } else if (c.what == 'p') fast.propose(c.v[0], static_cast<std::uint32_t>(c.v[1]));
                else if (c.what == 'f') first = fast.size(), fast.forward(c.v, static_cast<std::uint32_t>(c.v.size()));
                else if (c.what == 'k') fast.truncate(first + static_cast<std::uint32_t>(c.v[0]));
                if (c.what == 'p' || c.what == 'f') clock.push_back(ms(t1));
            }
            r.writing = ms(t0);
            const auto s = fast.stats();
            r.card = s.wait_card, r.processor = s.wait_processor;
            return r;
        };
        // [setting][round][call]: the median of each call over the rounds leaves out what other programs disturb.
        std::vector<std::vector<std::vector<double>>> each(set_.size());
        std::vector<Time> sum(set_.size());
        for (int i = -1; i < rounds; ++i)
            for (std::size_t j = 0; j < (i < 0 ? 1 : set_.size()); ++j) {
                const std::size_t x = i % 2 ? set_.size() - 1 - j : j;                 // A B C, C B A, ...
                fast.tuning() = base, set(fast.tuning(), i < 0 ? "" : set_[x]);
                clock.clear();
                Time all;
                for (const Talk& t : talks) { const Time r = play(t); all.reading += r.reading, all.writing += r.writing, all.card += r.card, all.processor += r.processor; }
                if (i < 0) continue;
                each[x].push_back(clock);
                sum[x].reading += all.reading, sum[x].writing += all.writing, sum[x].card += all.card, sum[x].processor += all.processor;
            }
        double read = 0, written = 0;
        for (const Talk& t : talks) read += static_cast<double>(t.read), written += static_cast<double>(t.written);
        std::vector<std::vector<double>> middle(set_.size(), std::vector<double>(clock.size()));
        const double m = rounds;
        for (std::size_t x = 0; x < set_.size(); ++x) {
            double total = 0, gap = 0, square = 0;
            for (std::size_t c = 0; c < clock.size(); ++c) {
                std::vector<double> v;
                for (const auto& r : each[x]) v.push_back(r[c]);
                std::sort(v.begin(), v.end());
                middle[x][c] = (v[(v.size() - 1) / 2] + v[v.size() / 2]) / 2;
                total += middle[x][c];
                const double g = middle[0][c] - middle[x][c];
                gap += g, square += g * g;
            }
            const double n = static_cast<double>(clock.size()), spread = std::sqrt(std::max(0.0, square - gap * gap / n));
            std::printf("[%s]: reading %.1f tok/s; writing %.2f tok/s as timed, %.2f by medians; waits per token: card %.2f ms, processor %.2f", set_[x].c_str(),
                        1e3 * read * m / sum[x].reading, 1e3 * written * m / sum[x].writing, 1e3 * written / total, sum[x].card / written / m, sum[x].processor / written / m);
            if (x) std::printf("; against the first %+.2f %% +- %.2f", 100 * gap / total, 196 * spread / total);
            std::printf("\n");
        }
    } catch (const std::exception& e) {
        std::printf("error: %s\n", e.what());
        return 1;
    }
    return 0;
}
