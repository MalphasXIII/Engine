// Checks the JSON of the Live page on cycles recorded by nemo_chat --timeline. No card, no model.
#include <cstdio>
#include <fstream>
#include <iostream>
#include <sstream>

#include "../capi/live.h"

int main(int argc, char** argv) {
    using eng::nemo::Fast;
    using eng::nemo::Live;
    if (argc < 2) return std::puts("nemo_live TIMELINE.csv [CYCLE]"), 2;
    const std::size_t skip = argc > 2 ? std::stoul(argv[2]) : 10;
    std::ifstream f(argv[1]);
    std::vector<Fast::Event> events;
    std::vector<Live::Cycle> cycles;
    const auto at = [](const std::string& s) { return Live::Clock::time_point(std::chrono::duration_cast<Live::Clock::duration>(std::chrono::duration<double, std::micro>(std::stod(s)))); };
    for (std::string line; std::getline(f, line);) {
        const auto q = line.find('"');                     // the only quoted field holds a comma
        std::string what;
        if (q != line.npos) { const auto e = line.find('"', q + 1); what = line.substr(q + 1, e - q - 1), line.erase(q, e - q + 1); }
        std::vector<std::string> c;
        std::stringstream s(line);
        for (std::string v; std::getline(s, v, ',');) c.push_back(v);
        if (c.size() < 9 || c[0] != "0") continue;
        if (what.empty()) what = c[2];
        if (c[1] == "cycle") cycles.push_back({at(c[3]), at(c[3]), at(c[3]), at(c[3]), at(c[4])});
        else if (c[1] == "stage" && !cycles.empty()) {
            auto& v = cycles.back();
            (what == "proposals" || what == "pruning" ? v.drafted : what == "check" ? v.verified : v.picked) = at(c[4]);
        } else events.push_back({c[1], what, std::stod(c[3]), std::stod(c[4]), std::stoull(c[5]), std::stoull(c[6]), std::stoull(c[7]), std::stoull(c[8])});
    }
    if (cycles.size() < skip + 2) return std::puts("not enough cycles"), 1;
    std::cout << Live::json(events, {cycles.begin() + static_cast<std::ptrdiff_t>(skip), cycles.begin() + static_cast<std::ptrdiff_t>(skip) + 2}, 8) << '\n';
}
