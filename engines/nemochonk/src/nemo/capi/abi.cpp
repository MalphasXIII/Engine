// The exports of eng_core.h (version 1) and of eng_segments.h, for NemoChonk.
#include <cstdio>
#include <cstring>
#include <mutex>
#include <new>

#include "engine.h"
#include "utf8.h"

using eng::nemo::Engine;
using eng::nemo::Failure;
struct eng_engine { Engine engine; };

// What the eng_create under way has loaded, for eng_probe(NULL, "loading"). One engine at a time.
static std::mutex loading_lock;
static std::string loading;

namespace {
void require(bool ok, const char* what) { if (!ok) throw Failure(ENG_E_INVALID, what); }
std::string_view text_of(const eng_str& s) {
    require(!s.size || s.data, "texte absent");
    const std::string_view t = s.size ? std::string_view(s.data, s.size) : std::string_view{};
    require(t.find('\0') == t.npos && eng::core::utf8::valid(t), "texte UTF-8 invalide");
    return t;
}
std::filesystem::path path_of(const eng_str& s) { const auto t = text_of(s); return std::filesystem::path(std::u8string(t.begin(), t.end())); }
void put(char* to, size_t size, std::string_view t) noexcept {
    if (!to || !size) return;
    const auto n = eng::core::utf8::prefix(t, size - 1);
    if (n) std::memcpy(to, t.data(), n);
    to[n] = 0;
}
template <class F>
int32_t guard(char* error, size_t size, F&& f) noexcept {
    put(error, size, {});
    try { f(); return ENG_OK; }
    catch (const Failure& e) { put(error, size, e.what()); return e.code; }
    catch (const std::bad_alloc&) { put(error, size, "mémoire insuffisante"); return ENG_E_MEMORY; }
    catch (const eng::gguf::Error& e) { put(error, size, e.what()); return ENG_E_FILE; }
    catch (const std::exception& e) { put(error, size, e.what()); return ENG_E_INTERNAL; }
    catch (...) { put(error, size, "erreur inconnue"); return ENG_E_INTERNAL; }
}
int32_t write(eng_engine* e, const eng_request* r, std::span<const Engine::Piece> prompt, bool calls, eng_text_fn text, void* user, eng_finish* finish) {
    const uint32_t size = finish->struct_size;
    *finish = {};
    finish->struct_size = size;
    Engine::Ask ask{r->temperature, r->top_p, r->max_tokens, {}, calls};
    if (r->has_seed) ask.seed = r->seed;
    e->engine.generate(prompt, ask, [&](int kind, std::string_view t) { return text(user, kind, t.data(), t.size()) == 0; }, *finish);
    return ENG_OK;
}
void check(const eng_engine* e, const eng_request* r, eng_text_fn text, const eng_finish* finish) {
    require(e && text && r && r->struct_size >= sizeof *r && finish && finish->struct_size >= sizeof *finish, "appel invalide");
}
}  // namespace

extern "C" {
uint32_t eng_abi_version(void) { return ENG_ABI_VERSION; }

int32_t eng_create(const eng_options* o, eng_progress_fn progress, void* user, eng_engine** out, char* error, size_t error_size) {
    return guard(error, error_size, [&] {
        require(out && o && o->struct_size >= sizeof *o, "appel invalide");
        *out = nullptr;
        const auto model = path_of(o->model);
        require(!model.empty(), "fichier du modèle absent");
        std::vector<std::filesystem::path> dirs;
        for (size_t i = 0; i < o->search_dir_count; ++i) dirs.push_back(path_of(o->search_dirs[i]));
        eng::nemo::FastOptions f;
        f.context = o->context_max ? std::min(o->context_max, 1048576u) : 131072;
        f.threads = o->cpu_threads ? static_cast<int>(o->cpu_threads) : 8;
        f.screen = 12;
        bool stopped = false;
        struct Clear { ~Clear() { const std::scoped_lock hold(loading_lock); loading.clear(); } } clear;
        f.progress = [&](std::span<const eng::nemo::FastOptions::Loaded> items) {
            using eng::nemo::FastOptions;
            std::uint64_t done = 0, total = 0;
            std::string s = "{\"items\":[";
            char b[120];
            for (const auto& i : items) {
                done += i.done, total += i.total;
                const char* id = i.layer == FastOptions::kOutput ? "output" : i.layer == FastOptions::kDraft ? "draft" : "layer";
                std::snprintf(b, sizeof b, "%s{\"id\":\"%s\",", s.back() == '[' ? "" : ",", id), s += b;
                if (i.layer >= 0) s += "\"n\":" + std::to_string(i.layer) + ",";
                std::snprintf(b, sizeof b, "\"done\":%llu,\"total\":%llu}", static_cast<unsigned long long>(i.done), static_cast<unsigned long long>(i.total)), s += b;
            }
            { const std::scoped_lock hold(loading_lock); loading = s + "]}"; }
            return stopped = stopped || (progress && progress(user, done, total) != 0);
        };
        try {
        *out = new eng_engine{Engine(model, dirs, path_of(o->draft), f, o->speculation != 0)};
        } catch (...) { if (stopped) throw Failure(ENG_E_CANCELLED, "chargement annulé"); throw; }
    });
}
void eng_destroy(eng_engine* e) { (void)guard(nullptr, 0, [&] { delete e; }); }

int32_t eng_generate_segments(eng_engine* e, const eng_request* r, const eng_segment* s, size_t count, eng_text_fn text, void* user, eng_finish* finish, char* error, size_t error_size) {
    return guard(error, error_size, [&] {
        check(e, r, text, finish);
        require(s && count, "conversation vide");
        std::vector<Engine::Piece> prompt;
        for (size_t i = 0; i < count; ++i) { require(s[i].control <= 1, "morceau invalide"); prompt.push_back({text_of(s[i].text), s[i].control == 1}); }
        write(e, r, prompt, true, text, user, finish);
    });
}
int32_t eng_generate(eng_engine* e, const eng_request* r, eng_text_fn text, void* user, eng_finish* finish, char* error, size_t error_size) {
    return guard(error, error_size, [&] {
        check(e, r, text, finish);
        require(r->messages && r->message_count, "conversation vide");
        std::vector<Engine::Piece> prompt{{"<s>", true}};
        bool settings = false;
        for (size_t i = 0; i < r->message_count; ++i) {
            const eng_message& m = r->messages[i];
            const auto wrap = [&](const char* a, const eng_str& t, const char* b) { prompt.push_back({a, true}), prompt.push_back({text_of(t), false}), prompt.push_back({b, true}); };
            if (m.role == ENG_ROLE_SYSTEM) wrap("[SYSTEM_PROMPT]", m.content, "[/SYSTEM_PROMPT]");
            else if (m.role == ENG_ROLE_USER) {
                if (!settings) {
                    settings = true;
                    prompt.push_back({"[MODEL_SETTINGS]", true});
                    prompt.push_back({r->reasoning_effort > 75 ? "{\"reasoning_effort\": \"max\"}" : r->reasoning_effort > 50 ? "{\"reasoning_effort\": \"high\"}" : "{\"reasoning_effort\": \"low\"}", false});
                    prompt.push_back({"[/MODEL_SETTINGS]", true});
                }
                wrap("[INST]", m.content, "[/INST]");
            } else {
                if (m.has_reasoning && m.reasoning.size) wrap("[THINK]", m.reasoning, "[/THINK]");
                prompt.push_back({text_of(m.content), false}), prompt.push_back({"</s>", true});
            }
        }
        write(e, r, prompt, false, text, user, finish);
    });
}
void eng_cancel(eng_engine* e) { if (e) e->engine.cancel(); }
int32_t eng_get_metrics(eng_engine* e, eng_metrics* out) {
    return guard(nullptr, 0, [&] { require(e && out && out->struct_size >= sizeof *out, "appel invalide"); e->engine.metrics(*out); });
}
size_t eng_model_id(eng_engine* e, char* buffer, size_t size) {
    static constexpr std::string_view id = "nemochonk-nano-95b";
    put(buffer, size, e ? id : std::string_view{});
    return e ? id.size() : 0;
}
size_t eng_probe(eng_engine* e, const char* name, char* buffer, size_t size) {
    std::string s;
    (void)guard(nullptr, 0, [&] {
        const std::string_view n = name ? name : "";
        if (n == "tools") s = "{\"format\":\"nemochonk\"}";
        else if (n == "about") s = "{\"name\":\"NemoChonk\",\"modes\":[\"exact\"]}";
        else if (n == "probes") s = "{\"has\":[\"cycles\",\"timeline\",\"loading\"],\"lacks\":[\"ssd_read_bytes_per_s\",\"cache_hit_rate\",\"skipped_weight\",\"experts_loaded_from_ssd\"]}";
        else if (n == "cycles" && e) s = e->engine.cycles();
        else if (n == "timeline" && e) s = e->engine.timeline();
        else if (n == "loading") { const std::scoped_lock hold(loading_lock); s = loading; }
    });
    put(buffer, size, s);
    return s.size();
}
}
