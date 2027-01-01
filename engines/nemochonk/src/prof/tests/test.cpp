#include "eng/prof/monitor.h"
#include "eng/prof/timeline.h"
#include <array>
#include <chrono>
#include <fstream>
#include <iterator>
#include <thread>
int main() {
    using namespace eng::prof;
    const auto id = name("a\"\\é\x01");
    if (id == 0 || name("a\"\\é\x01") != id) return 1;
    start(100000);
    std::array<std::thread, 8> workers;
    for (auto& worker : workers)
        worker = std::thread([=] { for (std::int64_t i = 0; i < 100000; ++i) span(id, i, i + 2000, static_cast<std::uint64_t>(i)); });
    for (auto& worker : workers) worker.join();
    stop();
    const auto summary = summarize();
    if (summary.size() != 1 || summary[0].count != 800000 || summary[0].mean_us != 2. || dropped() != 0) return 2;
    start(3);
    for (int i = 0; i < 11; ++i) span(id, 0, 1000);
    if (dropped() != 8 || summarize()[0].count != 3) return 3;
    stop();
    const auto path = std::filesystem::temp_directory_path() / "eng-prof-fixture.json";
    export_trace(path);
    std::ifstream file(path, std::ios::binary);
    const std::string json{std::istreambuf_iterator<char>(file), {}};
    file.close();
    std::filesystem::remove(path);
    if (json.find("a\\\"\\\\é\\u0001") == std::string::npos || json.find("\"ph\":\"X\"") == std::string::npos) return 4;
    Monitor monitor({0xffffffff, -1}, 100);
    std::this_thread::sleep_for(std::chrono::milliseconds(125));
    if (monitor.latest().vram_total || monitor.problems().empty()) return 5;
    return 0;
}
