// Measures what the approximate mode loses. The same text is read with imposed tokens in exact mode, then
// with every setting; the logits are compared at each position.
//   quality <first shard> --engram <file> --text <file> [--tokens n] [--skip a,b] [--gap a,b] [--renormalise] [--json <file>]
//           [--vram-gib x] [--ram-gib x] [--ram-skip a,b] [--batch n]
// --batch 1 measures what happens while an answer is written: with 8 positions, an expert skipped by one is
// often computed for another.
// What the approximate mode skips depends on the experts in memory. A text just read has its experts there,
// which would flatter the result, so another part of the file is read in exact mode before each measure.
#include <windows.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "access.h"

using namespace eng;

namespace {
std::string utf8(const wchar_t* w) {
    const int n = WideCharToMultiByte(CP_UTF8, 0, w, -1, nullptr, 0, nullptr, nullptr);
    std::string s(static_cast<std::size_t>(n), '\0');
    WideCharToMultiByte(CP_UTF8, 0, w, -1, s.data(), n, nullptr, nullptr);
    s.pop_back();
    return s;
}
std::vector<float> list(const std::string& s) {
    std::vector<float> v;
    std::stringstream in(s);
    for (std::string x; std::getline(in, x, ',');) v.push_back(std::stof(x));
    return v;
}
void log_softmax(std::span<float> x) {
    const float top = *std::max_element(x.begin(), x.end());
    double sum = 0;
    for (const float v : x) sum += std::exp(static_cast<double>(v - top));
    const double shift = top + std::log(sum);
    for (float& v : x) v = static_cast<float>(v - shift);
}
struct TempFile {
    std::filesystem::path path;
    std::fstream f;
    TempFile() {
        path = std::filesystem::temp_directory_path() / ("kroll-quality-" + std::to_string(GetCurrentProcessId()) + ".bin");
        f.open(path, std::ios::binary | std::ios::in | std::ios::out | std::ios::trunc);
        if (!f) throw std::runtime_error("cannot create " + path.string());
    }
    ~TempFile() {
        f.close();
        std::error_code e;
        std::filesystem::remove(path, e);
    }
};
struct Setting { std::string name; bool approx = false; float skip = 0, gap = 0, ram = 0; bool renormalise = false; };
struct Result { Setting s; double perplexity = 0, kl = 0, kl99 = 0, agree = 0, skipped = 0, replaced = 0, seconds = 0; };
}  // namespace

int wmain(int argc, wchar_t** argv) {
    SetConsoleOutputCP(CP_UTF8);
    try {
        eng_options o{};
        o.struct_size = sizeof o, o.default_mode = ENG_MODE_EXACT;
        std::string model, engram, text, json;
        std::size_t count = 256;
        std::vector<float> skips{.1f, .35f}, gaps{0.f}, rams{0.f};
        std::size_t step = 8;
        bool renormalise = false;
        for (int i = 1; i < argc; ++i) {
            const std::string a = utf8(argv[i]);
            const auto value = [&] {
                if (i + 1 >= argc) throw std::invalid_argument(a + " needs a value");
                return utf8(argv[++i]);
            };
            if (a == "--engram") engram = value();
            else if (a == "--text") text = value();
            else if (a == "--json") json = value();
            else if (a == "--tokens") count = std::stoul(value());
            else if (a == "--skip") skips = list(value());
            else if (a == "--gap") gaps = list(value());
            else if (a == "--ram-skip") rams = list(value());
            else if (a == "--batch") step = std::stoul(value());
            else if (a == "--renormalise") renormalise = true;
            else if (a == "--vram-gib") o.vram_limit_bytes = static_cast<std::uint64_t>(std::stod(value()) * 1073741824.0);
            else if (a == "--ram-gib") o.ram_limit_bytes = static_cast<std::uint64_t>(std::stod(value()) * 1073741824.0);
            else if (model.empty() && !a.starts_with("--")) model = a;
            else throw std::invalid_argument("unknown option " + a);
        }
        if (model.empty() || text.empty() || count < 2) throw std::invalid_argument("usage: quality <first shard> --engram <file> --text <file> [--tokens n] [--skip a,b] [--gap a,b] [--renormalise] [--json <file>]");
        std::ifstream in(std::filesystem::path(std::u8string(text.begin(), text.end())), std::ios::binary);
        if (!in) throw std::runtime_error("cannot read " + text);
        const std::string content((std::istreambuf_iterator<char>(in)), {});
        o.model = {model.data(), model.size()}, o.engram = {engram.data(), engram.size()};
        auto b = core::make_backend(o, [](auto, auto) { return true; });
        const tok::Tokenizer& tok = backend::tokenizer(*b);
        std::vector<core::Token> all = tok.encode(content, false);
        if (all.size() < 2 * count) throw std::invalid_argument("the text has " + std::to_string(all.size()) + " tokens, " + std::to_string(2 * count) + " are needed (half is read between the measures)");
        std::vector<core::Token> measured, between;
        measured.insert(measured.end(), all.begin(), all.begin() + static_cast<std::ptrdiff_t>(count));
        between.insert(between.end(), all.begin() + static_cast<std::ptrdiff_t>(count), all.begin() + static_cast<std::ptrdiff_t>(2 * count));

        std::vector<Setting> settings{{"exact", false}, {"exact again", false}};
        for (const float s : skips)
            for (const float g : gaps) for (const float ram : rams) {
                char name[96];
                std::snprintf(name, sizeof name, "skip %.2f, gap %.2f, RAM %.2f%s", s, g, ram, renormalise ? ", renormalised" : "");
                settings.push_back({name, true, s, g, ram, renormalise});
            }
        core::Model& m = b->model();
        const std::size_t vocab = m.vocab(), batch = static_cast<std::size_t>(m.max_batch());
        std::vector<float> rows(batch * vocab), reference(batch * vocab);
        TempFile store;
        const auto read = [&](const std::vector<core::Token>& t, const std::function<void(std::size_t, std::size_t)>& each) {
            m.truncate(0);
            const std::size_t most = each ? std::min(step, batch) : batch;
            for (std::size_t p = 0; p < t.size(); p += most) {
                const std::size_t n = std::min(most, t.size() - p);
                m.forward(std::span(t).subspan(p, n), each ? static_cast<int>(n) : 0, each ? std::span<float>(rows).first(n * vocab) : std::span<float>());
                if (each) each(p, n);
            }
        };
        std::vector<Result> results;
        for (std::size_t k = 0; k < settings.size(); ++k) {
            const Setting& s = settings[k];
            std::fprintf(stderr, "%s...\n", s.name.c_str());
            m.set_mode(core::Mode::Exact, 0);
            backend::tune(*b, 0, false, 0);
            read(between, {});
            m.set_mode(s.approx ? core::Mode::Approx : core::Mode::Exact, s.skip);
            backend::tune(*b, s.gap, s.renormalise, s.ram);
            Result r{s};
            double nll = 0;
            std::vector<double> kl;
            double seconds = 0;
            auto start = std::chrono::steady_clock::now();
            read(measured, [&](std::size_t p, std::size_t n) {
                seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
                const auto at = static_cast<std::streamoff>(p * vocab * sizeof(float));
                const auto bytes = static_cast<std::streamsize>(n * vocab * sizeof(float));
                for (std::size_t i = 0; i < n; ++i) log_softmax(std::span(rows).subspan(i * vocab, vocab));
                if (k == 0) {
                    store.f.seekp(at);
                    if (!store.f.write(reinterpret_cast<const char*>(rows.data()), bytes)) throw std::runtime_error("cannot write the temporary file");
                    reference = rows;
                } else {
                    store.f.seekg(at);
                    if (!store.f.read(reinterpret_cast<char*>(reference.data()), bytes)) throw std::runtime_error("cannot read the temporary file");
                }
                for (std::size_t i = 0; i < n; ++i) {
                    const float *a = rows.data() + i * vocab, *e = reference.data() + i * vocab;
                    double d = 0;
                    for (std::size_t v = 0; v < vocab; ++v) d += std::exp(static_cast<double>(e[v])) * (static_cast<double>(e[v]) - a[v]);
                    kl.push_back(d);
                    r.agree += std::max_element(a, a + vocab) - a == std::max_element(e, e + vocab) - e;
                    if (p + i + 1 < measured.size()) nll -= a[measured[p + i + 1]];
                }
                start = std::chrono::steady_clock::now();
            });
            const double n = static_cast<double>(measured.size());
            const approx::Stats st = backend::approx_stats(*b);
            r.perplexity = std::exp(nll / (n - 1));
            for (const double d : kl) r.kl += d / n;
            std::sort(kl.begin(), kl.end());
            r.kl99 = kl[std::min(kl.size() - 1, static_cast<std::size_t>(.99 * n))];
            r.agree /= n, r.seconds = seconds;
            if (st.positions) r.skipped = st.skipped_weight / static_cast<double>(st.positions), r.replaced = st.replaced_weight / static_cast<double>(st.positions);
            results.push_back(r);
        }
        std::printf("%zu positions\n%-34s %10s %10s %10s %9s %9s %9s %8s\n", measured.size(), "setting", "perplexity", "mean KL", "KL p99", "same 1st", "skipped", "replaced", "tokens/s");
        for (const Result& r : results)
            std::printf("%-34s %10.3f %10.5f %10.5f %8.1f%% %8.2f%% %8.2f%% %8.2f\n", r.s.name.c_str(), r.perplexity, r.kl, r.kl99, 100 * r.agree, 100 * r.skipped, 100 * r.replaced, static_cast<double>(measured.size()) / r.seconds);
        if (!json.empty()) {
            std::ofstream out(std::filesystem::path(std::u8string(json.begin(), json.end())));
            out << "{\"positions\":" << measured.size() << ",\"results\":[";
            for (std::size_t i = 0; i < results.size(); ++i) {
                const Result& r = results[i];
                out << (i ? "," : "") << "{\"setting\":\"" << r.s.name << "\",\"perplexity\":" << r.perplexity << ",\"kl_mean\":" << r.kl << ",\"kl_p99\":" << r.kl99 << ",\"same_first\":" << r.agree
                    << ",\"skipped_weight\":" << r.skipped << ",\"replaced_weight\":" << r.replaced << ",\"seconds\":" << r.seconds << "}";
            }
            out << "]}\n";
            if (!out) throw std::runtime_error("cannot write " + json);
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
