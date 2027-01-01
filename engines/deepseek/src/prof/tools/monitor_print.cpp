#include "eng/prof/monitor.h"
#include <chrono>
#include <iostream>
#include <thread>
int main() {
    using namespace eng::prof;
    const auto found = adapters();
    Monitor monitor(found.empty() ? Luid{} : found.front().luid);
    const auto print = [](auto field) {
        if (field) std::cout << *field; else std::cout << "non mesuré";
    };
    for (;;) {
        const auto s = monitor.latest();
        std::cout << "CPU "; print(s.cpu_percent);
        std::cout << " Process CPU "; print(s.process_cpu_percent);
        std::cout << " RAM "; print(s.ram_used);
        std::cout << " VRAM "; print(s.vram_used);
        std::cout << " GPU "; print(s.gpu_percent);
        std::cout << " Read B/s "; print(s.process_read_bytes_per_s);
        std::cout << std::endl;
        std::this_thread::sleep_for(std::chrono::seconds(1));
    }
}
