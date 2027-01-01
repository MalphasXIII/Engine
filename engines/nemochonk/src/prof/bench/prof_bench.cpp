#include "eng/prof/monitor.h"
#include "eng/prof/timeline.h"
#include <chrono>
#include <ctime>
#include <iostream>
#include <thread>
int main() {
    using namespace eng::prof;
    constexpr int count = 1000000;
    const auto event = name("trace benchmark");
    start(count + 1);
    span(event, 0, 1);
    auto time = now_ns();
    for (int i = 0; i < count; ++i) span(event, 0, 1);
    std::cout << "span ns " << static_cast<double>(now_ns() - time) / count << '\n';
    stop();
    time = now_ns();
    for (int i = 0; i < count; ++i) { Scope scope(event); }
    std::cout << "stopped scope ns " << static_cast<double>(now_ns() - time) / count << '\n';
    const auto all = adapters();
    Monitor monitor(all.empty() ? Luid{} : all.front().luid);
    const auto beginning = std::clock();
    const auto wall = now_ns();
    std::this_thread::sleep_for(std::chrono::seconds(5));
    std::cout << "monitor process CPU percentage of one core "
              << 100. * static_cast<double>(std::clock() - beginning) / CLOCKS_PER_SEC /
                 (static_cast<double>(now_ns() - wall) / 1e9) << '\n';
}
