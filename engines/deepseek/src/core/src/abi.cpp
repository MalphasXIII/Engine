#include "eng/core/generator.h"
#include "utf8.h"

#include <cstdio>
#include <cstring>
#include <limits>
#include <new>
#include <type_traits>
#include <utility>

using namespace eng::core;

struct eng_engine {
    std::unique_ptr<Backend> backend;
    Generator generator;
    std::string id;
    eng_engine(std::unique_ptr<Backend> impl, const GeneratorOptions& options)
        : backend(std::move(impl)), generator(*backend, options), id(backend->model_id()) {}
};
namespace {
void require(bool valid, const char* message) {
    if (!valid) throw Error(ENG_E_INVALID, message);
}
template<class T> void structure(const T* value) {
    require(value && reinterpret_cast<std::uintptr_t>(value) % alignof(T) == 0 &&
            value->struct_size >= sizeof(T), "invalid ABI structure");
}
template<class T> void array(const T* values, std::size_t count) {
    require(!count || (values && reinterpret_cast<std::uintptr_t>(values) % alignof(T) == 0 &&
            count <= static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max()) / sizeof(T)),
            "invalid ABI array");
}
std::string_view checked(eng_str s) {
    array(s.data, s.size);
    const std::string_view text = s.size ? std::string_view(s.data, s.size) : std::string_view{};
    require(text.find('\0') == std::string_view::npos && utf8::valid(text), "invalid UTF-8 argument");
    return text;
}
Mode convert(std::int32_t value) {
    require(value >= ENG_MODE_EXACT && value <= ENG_MODE_APPROX, "invalid inference mode");
    return static_cast<Mode>(value - 1);
}
void error_text(char* destination, std::size_t capacity, std::string_view text) noexcept {
    if (!destination || !capacity) return;
    const auto count = utf8::prefix(text, capacity - 1);
    if (count) std::memcpy(destination, text.data(), count);
    destination[count] = 0;
}
template<class F> std::int32_t guard(char* error, std::size_t size, F&& call) noexcept {
    error_text(error, size, {});
    try { call(); return ENG_OK; }
    catch (const Error& e) {
        error_text(error, size, e.what());
        return e.code() >= ENG_E_INVALID && e.code() <= ENG_E_INTERNAL ? e.code() : ENG_E_INTERNAL;
    } catch (const std::bad_alloc&) {
        error_text(error, size, "out of memory");
        return ENG_E_MEMORY;
    } catch (const std::invalid_argument& e) {
        error_text(error, size, e.what());
        return ENG_E_INVALID;
    } catch (const std::exception& e) {
        error_text(error, size, e.what());
        return ENG_E_INTERNAL;
    } catch (...) {
        error_text(error, size, "unknown engine failure");
        return ENG_E_INTERNAL;
    }
}
}
extern "C" uint32_t eng_abi_version() { return ENG_ABI_VERSION; }
extern "C" int32_t eng_create(const eng_options* options, eng_progress_fn progress, void* user,
                              eng_engine** out, char* error, size_t error_size) {
    return guard(error, error_size, [&] {
        require(out && reinterpret_cast<std::uintptr_t>(out) % alignof(eng_engine*) == 0, "output handle required");
        *out = nullptr;
        structure(options);
        require(!checked(options->model).empty(), "model path required");
        static_cast<void>(checked(options->engram));
        static_cast<void>(checked(options->draft));
        array(options->search_dirs, options->search_dir_count);
        for (std::size_t i = 0; i < options->search_dir_count; ++i)
            require(!checked(options->search_dirs[i]).empty(), "empty search directory");
        require(options->speculation <= 1 && options->max_skipped_weight >= 0.f &&
                options->max_skipped_weight <= 1.f, "invalid engine options");
        const GeneratorOptions settings{convert(options->default_mode), options->max_skipped_weight, options->speculation != 0};
        bool cancelled = false;
        auto backend = make_backend(*options, [&](auto done, auto total) {
            cancelled |= progress && progress(user, done, total) != 0;
            return !cancelled;
        });
        if (cancelled) throw Error(ENG_E_CANCELLED, "loading cancelled");
        if (!backend) throw Error(ENG_E_INTERNAL, "backend is null");
        *out = new eng_engine(std::move(backend), settings);
    });
}
extern "C" void eng_destroy(eng_engine* engine) { static_cast<void>(guard(nullptr, 0, [&] { delete engine; })); }
extern "C" int32_t eng_generate(eng_engine* engine, const eng_request* request, eng_text_fn text,
                                void* user, eng_finish* finish, char* error, size_t error_size) {
    return guard(error, error_size, [&] {
        require(engine && text, "missing engine or text callback");
        structure(request);
        structure(finish);
        const auto size = finish->struct_size;
        *finish = {};
        finish->struct_size = size;
        require(request->has_seed <= 1 && request->reasoning_effort <= 100 && request->reserved == 0 &&
                request->message_count > 0, "invalid generation options");
        array(request->messages, request->message_count);
        Request decoded;
        if (request->mode != ENG_MODE_DEFAULT) decoded.mode = convert(request->mode);
        if (request->has_seed) decoded.seed = request->seed;
        decoded.max_tokens = request->max_tokens;
        decoded.temperature = request->temperature;
        decoded.top_p = request->top_p;
        decoded.effort = static_cast<int>(request->reasoning_effort);
        decoded.messages.reserve(request->message_count);
        for (std::size_t i = 0; i < request->message_count; ++i) {
            const auto& m = request->messages[i];
            require(m.role >= ENG_ROLE_SYSTEM && m.role <= ENG_ROLE_ASSISTANT && m.has_reasoning <= 1,
                    "invalid chat message");
            const auto reasoning = checked(m.reasoning);
            decoded.messages.push_back({m.role, std::string(checked(m.content)),
                                        m.has_reasoning ? std::string(reasoning) : std::string{}});
        }
        Finish result;
        const auto copy = [&] {
            finish->reason = result.reason;
            finish->prompt_tokens = result.prompt_tokens;
            finish->completion_tokens = result.completion_tokens;
            eng_metrics metrics{};
            engine->generator.metrics(metrics);
            finish->context_max = metrics.context_max;
        };
        try {
            engine->generator.generate(decoded, [&](auto kind, auto piece) {
                return text(user, kind, piece.data(), piece.size()) == 0;
            }, result);
        } catch (...) { copy(); throw; }
        copy();
    });
}
extern "C" void eng_cancel(eng_engine* engine) {
    if (engine) static_cast<void>(guard(nullptr, 0, [&] { engine->generator.cancel(); }));
}
extern "C" int32_t eng_get_metrics(eng_engine* engine, eng_metrics* out) {
    return guard(nullptr, 0, [&] {
        require(engine != nullptr, "missing engine");
        structure(out);
        const auto size = out->struct_size;
        engine->generator.metrics(*out);
        out->struct_size = size;
    });
}
extern "C" size_t eng_model_id(eng_engine* engine, char* buffer, size_t size) {
    if (!engine) { error_text(buffer, size, {}); return 0; }
    error_text(buffer, size, engine->id);
    return engine->id.size();
}
// Optional export, looked up by name: see docs/contracts/MOTEURS.md of the application with two engines.
extern "C" ENG_API size_t eng_probe(eng_engine* engine, const char* name, char* buffer, size_t size) {
    std::string s;
    static_cast<void>(guard(nullptr, 0, [&] {
        const std::string_view n = name ? name : "";
        if (n == "probes") s = "{\"has\":[\"cycles\"],\"lacks\":[]}";
        else if (n == "about") s = "{\"name\":\"DeepSeek\",\"modes\":[\"approx\",\"performance\",\"exact\"]}";
        else if (n == "cycles" && engine) {
            s = "[";
            for (const auto& c : engine->generator.cycles()) {
                char b[128];
                std::snprintf(b, sizeof b, "%s{\"n\":%llu,\"ms\":%.1f,\"rows\":%u,\"kept\":%u}", s.size() > 1 ? "," : "", static_cast<unsigned long long>(c.n), c.ms, c.rows, c.kept);
                s += b;
            }
            s += "]";
        }
    }));
    error_text(buffer, size, s);
    return s.size();
}
