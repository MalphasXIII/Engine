// nemo_run FILE.gguf [--chat] [--tokens N] [--draft N] TEXT : greedy text of the reference model.
// --draft N measures how often the next 1..N tokens proposed by the draft layer are the model's own.
#include <chrono>
#include <cstdio>
#include <string>

#include <windows.h>

#include "eng/nemo/reference.h"
#include "eng/tok/tokenizer.h"

using namespace eng;

int wmain(int argc, wchar_t** argv) {
    SetConsoleOutputCP(CP_UTF8);
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::filesystem::path path;
    std::string text;
    bool chat = false;
    int count = 24, drafts = 0;
    for (int i = 1; i < argc; ++i) {
        const std::wstring a = argv[i];
        if (a == L"--chat") chat = true;
        else if (a == L"--tokens") count = std::stoi(argv[++i]);
        else if (a == L"--draft") drafts = std::stoi(argv[++i]);
        else if (path.empty()) path = a;
        else {
            const int n = WideCharToMultiByte(CP_UTF8, 0, a.c_str(), static_cast<int>(a.size()), nullptr, 0, nullptr, nullptr);
            text.resize(static_cast<std::size_t>(n));
            WideCharToMultiByte(CP_UTF8, 0, a.c_str(), static_cast<int>(a.size()), text.data(), n, nullptr, nullptr);
        }
    }
    try {
        const auto model = gguf::Model::open(path, {}, std::nullopt, {.keep_cached = true});
        const tok::Tokenizer words(model.metadata());
        std::vector<std::int32_t> tokens{words.bos()};
        const auto add = [&](std::string_view s, bool special) { for (auto t : words.encode(s, special)) tokens.push_back(t); };
        if (chat) add("[MODEL_SETTINGS]", true), add("{\"reasoning_effort\": \"low\"}", false), add("[/MODEL_SETTINGS][INST]", true), add(text, false), add("[/INST]", true);
        else add(text, false);
        std::printf("tokens:");
        for (auto t : tokens) std::printf(" %d", t);
        std::printf("\n");
        nemo::Reference ref(model);
        nemo::State s = ref.new_state();
        const auto best = [](const std::vector<float>& l) { return static_cast<std::int32_t>(std::max_element(l.end() - 262144, l.end()) - (l.end() - 262144)); };
        const std::size_t dim = static_cast<std::size_t>(ref.config().dim);
        std::vector<float> hidden;                       // of every position not given to the draft layer yet
        std::vector<std::vector<std::int32_t>> guesses;  // guesses[i]: proposals made once i tokens were written
        std::vector<std::int32_t> written, in = tokens;
        std::string out;
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < count; ++i) {
            const auto o = ref.forward(s, in);
            const std::int32_t t = best(o.logits);
            written.push_back(t);
            std::printf("%s", words.bytes(t).c_str());
            if (drafts) {
                std::vector<std::int32_t> next(in.begin() + 1, in.end());
                next.push_back(t);
                auto g = ref.draft(s, o.hidden, next);
                std::vector<std::int32_t> list{best(g.logits)};
                nemo::State branch;
                branch.layers.resize(s.layers.size());
                branch.layers.back() = s.layers.back();   // proposals must not stay in the draft layer's state
                while (static_cast<int>(list.size()) < drafts) {
                    const std::vector<float> h(g.hidden.end() - static_cast<std::ptrdiff_t>(dim), g.hidden.end());
                    g = ref.draft(branch, h, std::span(&list.back(), 1));
                    list.push_back(best(g.logits));
                }
                guesses.push_back(list);
            }
            in = {t};
            if (t == words.eos()) break;
        }
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("\n%zu tokens, %.1f s\n", written.size(), sec);
        for (int k = 1; k <= drafts; ++k) {              // the first k proposals all right
            int ok = 0, all = 0;
            for (std::size_t i = 0; i + static_cast<std::size_t>(k) < written.size(); ++i, ++all) {
                bool same = true;
                for (int j = 0; j < k; ++j) same = same && guesses[i][j] == written[i + 1 + j];
                ok += same;
            }
            std::printf("first %d proposals right: %d of %d\n", k, ok, all);
        }
    } catch (const std::exception& e) {
        std::printf("error: %s\n", e.what());
        return 1;
    }
    return 0;
}
