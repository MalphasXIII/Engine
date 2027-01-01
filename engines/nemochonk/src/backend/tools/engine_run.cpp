// Answers one question in the console with the real engine, then prints what was measured.
//   engine_run <first shard> --engram <file> [--draft <file>] [--mode exact|performance|approx] [--max-tokens n] [--effort n]
//              [--temperature x] [--seed n] [--vram-gib x] [--ram-gib x] [--context n] [--trace <file>] <question>
#include <windows.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <string>

#include "eng/core/generator.h"
#include "eng/prof/timeline.h"

using namespace eng;

namespace {
core::Generator* running = nullptr;
std::atomic<bool> stop{false};
BOOL WINAPI on_break(DWORD) {
    if (stop.exchange(true)) ExitProcess(130);
    if (running) running->cancel();
    return TRUE;
}
std::string utf8(const wchar_t* w) {
    const int n = WideCharToMultiByte(CP_UTF8, 0, w, -1, nullptr, 0, nullptr, nullptr);
    std::string s(static_cast<std::size_t>(n), '\0');
    WideCharToMultiByte(CP_UTF8, 0, w, -1, s.data(), n, nullptr, nullptr);
    s.pop_back();
    return s;
}
void show(const char* name, double v, const char* unit) {
    if (std::isfinite(v)) std::fprintf(stderr, "  %-34s %.2f %s\n", name, v, unit);
    else std::fprintf(stderr, "  %-34s not measured\n", name);
}
}  // namespace

int wmain(int argc, wchar_t** argv) {
    SetConsoleOutputCP(CP_UTF8);
    std::string model, engram, draft, trace, question;
    eng_options o{};
    o.struct_size = sizeof o, o.default_mode = ENG_MODE_APPROX, o.max_skipped_weight = .35f, o.speculation = 1;
    core::Request r;
    r.max_tokens = 256, r.effort = 0;
    core::Mode mode = core::Mode::Approx;
    try {
        for (int i = 1; i < argc; ++i) {
            const std::string a = utf8(argv[i]);
            const auto value = [&] {
                if (i + 1 >= argc) throw std::invalid_argument(a + " needs a value");
                return utf8(argv[++i]);
            };
            const auto gib = [&] { return static_cast<std::uint64_t>(std::stod(value()) * 1073741824.0); };
            if (a == "--engram") engram = value();
            else if (a == "--draft") draft = value();
            else if (a == "--mode") {
                const std::string m = value();
                if (m != "exact" && m != "performance" && m != "approx") throw std::invalid_argument("unknown mode " + m);
                mode = m == "exact" ? core::Mode::Exact : m == "performance" ? core::Mode::Performance : core::Mode::Approx;
            } else if (a == "--max-tokens") r.max_tokens = static_cast<std::uint32_t>(std::stoul(value()));
            else if (a == "--effort") r.effort = std::stoi(value());
            else if (a == "--temperature") r.temperature = std::stof(value());
            else if (a == "--seed") r.seed = std::stoull(value());
            else if (a == "--vram-gib") o.vram_limit_bytes = gib();
            else if (a == "--ram-gib") o.ram_limit_bytes = gib();
            else if (a == "--context") o.context_max = static_cast<std::uint32_t>(std::stoul(value()));
            else if (a == "--trace") trace = value();
            else if (a.starts_with("--")) throw std::invalid_argument("unknown option " + a);
            else if (model.empty()) model = a;
            else question = a;
        }
        if (model.empty() || question.empty()) throw std::invalid_argument("usage: engine_run <first shard> --engram <file> [options] <question>");
        o.model = {model.data(), model.size()}, o.engram = {engram.data(), engram.size()}, o.draft = {draft.data(), draft.size()};
        SetConsoleCtrlHandler(on_break, TRUE);

        const auto start = std::chrono::steady_clock::now();
        int last = -1;
        auto backend = core::make_backend(o, [&](std::uint64_t done, std::uint64_t total) {
            const int percent = static_cast<int>(100 * done / std::max<std::uint64_t>(total, 1));
            if (percent / 5 != last / 5 || last < 0) std::fprintf(stderr, "\rloading %3d %%", last = percent);
            return !stop;
        });
        std::fprintf(stderr, "\rloaded in %.1f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
        core::Generator g(*backend, {mode, o.max_skipped_weight, true});
        running = &g;
        r.messages.push_back({ENG_ROLE_USER, question, {}});
        r.mode = mode;
        if (!trace.empty()) prof::start();
        core::Finish f;
        bool thinking = false;
        g.generate(r, [&](std::int32_t kind, std::string_view text) {
            if ((kind == ENG_TEXT_REASONING) != thinking) thinking = !thinking, std::fputs(thinking ? "[reflexion] " : "\n[reponse] ", stdout);
            std::fwrite(text.data(), 1, text.size(), stdout);
            std::fflush(stdout);
            return !stop.load();
        }, f);
        running = nullptr;
        if (!trace.empty()) prof::stop(), prof::export_trace(trace);
        eng_metrics m{};
        m.struct_size = sizeof m;
        g.metrics(m);
        std::fprintf(stderr, "\n\n%u prompt tokens, %u generated\n", f.prompt_tokens, f.completion_tokens);
        show("first token", m.ttft_ms / 1000, "s");
        show("prompt", m.prefill_tps, "tokens/s");
        show("generation", m.decode_tps, "tokens/s");
        show("experts found in memory", 100 * m.cache_hit_rate, "%");
        show("weight skipped", 100 * m.skipped_weight, "%");
        show("drafted tokens accepted", 100 * m.speculative_accept_rate, "%");
        std::fprintf(stderr, "  experts now: %llu in VRAM, %llu in RAM; %llu read from the SSD since loading\n", static_cast<unsigned long long>(m.experts_vram), static_cast<unsigned long long>(m.experts_ram),
                     static_cast<unsigned long long>(m.experts_loaded_from_ssd));
        return stop ? 130 : 0;
    } catch (const core::Error& e) {
        running = nullptr;
        std::fprintf(stderr, "\nerror %d: %s\n", e.code(), e.what());
        return stop ? 130 : 1;
    } catch (const std::exception& e) {
        running = nullptr;
        std::fprintf(stderr, "\n%s\n", e.what());
        return 2;
    }
}
