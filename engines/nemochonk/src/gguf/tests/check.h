// Minimal test helpers.
#pragma once
#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>

inline int g_checks = 0, g_failures = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        ++g_checks;                                                              \
        if (!(cond)) {                                                           \
            ++g_failures;                                                        \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);          \
        }                                                                        \
    } while (0)

// The expression must throw an exception of the given type whose message contains `text`.
#define CHECK_THROWS(expr, type, message_part)                                                        \
    do {                                                                                              \
        ++g_checks;                                                                                   \
        std::string got_ = "no exception";                                                            \
        bool ok_ = false;                                                                             \
        try {                                                                                         \
            (void)(expr);                                                                             \
        } catch (const type& e_) {                                                                    \
            got_ = e_.what();                                                                         \
            ok_ = got_.find(message_part) != std::string::npos;                                       \
        }                                                                                             \
        if (!ok_) {                                                                                   \
            ++g_failures;                                                                             \
            std::printf("FAIL %s:%d: %s\n  got: %s\n", __FILE__, __LINE__, #expr, got_.c_str());      \
        }                                                                                             \
    } while (0)

inline std::string read_file(const std::filesystem::path& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + p.string());
    return {std::istreambuf_iterator<char>(f), {}};
}

inline int run_tests(void (*body)()) {
    try {
        body();
    } catch (const std::exception& e) {
        ++g_failures;
        std::printf("FAIL: unexpected exception: %s\n", e.what());
    }
    std::printf("%d checks, %d failures\n", g_checks, g_failures);
    return g_failures ? 1 : 0;
}
