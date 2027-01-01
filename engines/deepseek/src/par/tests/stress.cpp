// Independent stress: lost wake-ups around the spin time, memory visibility, exceptions, split start/finish.
#include "eng/par/pool.h"
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <random>
#include <stdexcept>
#include <thread>
#include <vector>
using namespace eng::par;
static std::atomic<long> allocations{0};
void* operator new(std::size_t n) { ++allocations; if (auto* p = std::malloc(n ? n : 1)) return p; throw std::bad_alloc(); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
#define CHECK(x) do { if (!(x)) { std::printf("FAILED line %d: %s\n", __LINE__, #x); std::exit(1); } } while (0)
int main() {
    std::atomic<long long> beat{0};
    std::thread([&] { long long old = -1; for (;;) { std::this_thread::sleep_for(std::chrono::seconds(10)); if (beat == old) { std::puts("FAILED: blocked"); std::_Exit(2); } old = beat; } }).detach();
    std::mt19937 r(1);
    for (int threads : {2, 4, 8}) for (Pin pin : {Pin::None, Pin::Cores}) {
        Pool a({threads, pin, 20}), b({3, Pin::None, 0});
        std::vector<int> data(500, 0);
        const long before = allocations;
        for (int job = 1; job <= 60000; ++job) {
            ++beat;
            const int n = static_cast<int>(r() % 40);
            auto f = [&](std::int64_t t, int w) { if (w < 0 || w >= threads) std::abort(); if (data[static_cast<std::size_t>(t)] != job - 1) std::abort(); data[static_cast<std::size_t>(t)] = job; };
            using F = decltype(f);
            a.start(500, [](void* c, std::int64_t t, int w) { (*static_cast<F*>(c))(t, w); }, &f, 1 + n);
            if (job % 7 == 0) b.for_each(5, [](auto, auto) {});
            if (job % 3 == 0) { const auto until = std::chrono::steady_clock::now() + std::chrono::microseconds(r() % 45); while (std::chrono::steady_clock::now() < until) {} }
            a.finish(); CHECK(a.finished());
            if (job % 11 == 0) a.rest();
            if (job % 5 == 0) { const auto until = std::chrono::steady_clock::now() + std::chrono::microseconds(10 + r() % 25); while (std::chrono::steady_clock::now() < until) {} }
        }
        CHECK(allocations == before);
        for (int i = 0; i < 300; ++i) { ++beat; bool caught = false; try { a.for_each(100, [&](auto t, auto) { if (t % 9 == 4) throw std::runtime_error("x"); }); } catch (const std::runtime_error&) { caught = true; } CHECK(caught); std::atomic<int> n{0}; a.for_each(100, [&](auto, auto) { ++n; }); CHECK(n == 100); }
    }
    for (int i = 0; i < 1000; ++i) { ++beat; Pool p({4, Pin::Cores, 5}); if (i % 2) p.for_each(4, [](auto, auto) {}); if (i % 3 == 0) p.rest(); }
    Pool idle({4, Pin::Cores, 50}); idle.for_each(8, [](auto, auto) {});
    const auto c = std::clock(); (void)c; std::puts("par stress OK");
}
