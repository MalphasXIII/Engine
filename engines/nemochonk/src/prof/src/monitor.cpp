#include "eng/prof/monitor.h"
#include "eng/prof/timeline.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cwchar>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string_view>

#include <thread>
#ifdef _WIN32
#include <windows.h>
#include <dxgi1_4.h>
#include <pdh.h>
#include <pdhmsg.h>
#include <psapi.h>
#include <wrl/client.h>
#endif

namespace eng::prof {
#ifdef _WIN32
namespace {
using Microsoft::WRL::ComPtr;
ComPtr<IDXGIFactory1> factory() {
    ComPtr<IDXGIFactory1> value;
    static_cast<void>(CreateDXGIFactory1(IID_PPV_ARGS(value.GetAddressOf())));
    return value;
}
std::string utf8(const wchar_t* wide) {
    const auto size = WideCharToMultiByte(CP_UTF8, 0, wide, -1, nullptr, 0, nullptr, nullptr);
    if (size <= 1) return {};
    std::string output(static_cast<std::size_t>(size), '\0');
    WideCharToMultiByte(CP_UTF8, 0, wide, -1, output.data(), size, nullptr, nullptr);
    output.pop_back();
    return output;
}
Luid identity(LUID value) { return {value.LowPart, value.HighPart}; }
std::uint64_t ticks(FILETIME value) {
    return (static_cast<std::uint64_t>(value.dwHighDateTime) << 32) | value.dwLowDateTime;
}
struct Query {
    PDH_HQUERY value = nullptr;
    ~Query() { if (value) PdhCloseQuery(value); }
};
template<class F> void instances(PDH_HCOUNTER counter, DWORD format, F consume) {
    if (!counter) return;
    DWORD bytes = 0, count = 0;
    if (PdhGetFormattedCounterArrayW(counter, format, &bytes, &count, nullptr) != PDH_MORE_DATA || !bytes) return;
    std::vector<std::uint64_t> memory((static_cast<std::size_t>(bytes) + 7) / 8);
    auto* items = reinterpret_cast<PDH_FMT_COUNTERVALUE_ITEM_W*>(memory.data());
    if (PdhGetFormattedCounterArrayW(counter, format, &bytes, &count, items) != ERROR_SUCCESS) return;
    for (DWORD i = 0; i < count; ++i)
        if (items[i].FmtValue.CStatus <= 1 && items[i].szName)
            consume(std::wstring_view(items[i].szName), items[i].FmtValue);
}
bool matches(std::wstring_view instance, Luid luid) {
    const auto offset = instance.find(L"luid_0x");
    if (offset == std::wstring_view::npos) return false;
    unsigned long high = 0, low = 0;
    return swscanf_s(instance.data() + offset, L"luid_0x%lx_0x%lx", &high, &low) == 2 &&
           low == luid.low && high == static_cast<std::uint32_t>(luid.high);
}
}
#endif
std::vector<Adapter> adapters() {
    std::vector<Adapter> result;
#ifdef _WIN32
    const auto dxgi = factory();
    if (!dxgi) return result;
    for (UINT i = 0;; ++i) {
        ComPtr<IDXGIAdapter1> adapter;
        if (FAILED(dxgi->EnumAdapters1(i, adapter.GetAddressOf()))) break;
        DXGI_ADAPTER_DESC1 desc{};
        if (SUCCEEDED(adapter->GetDesc1(&desc)) && !(desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE))
            result.push_back({identity(desc.AdapterLuid), utf8(desc.Description), desc.DedicatedVideoMemory});
    }
#endif
    return result;
}
struct Monitor::Impl {
    Luid luid;
    std::chrono::milliseconds period;
    mutable std::mutex mutex;
    mutable std::mutex sample_mutex;
    Sample value;
    std::vector<std::string> errors;
    std::jthread worker;
    std::mutex sleep_mutex;
    std::condition_variable_any wake;
    Impl(Luid adapter, std::uint32_t ms) : luid(adapter), period(ms) {}
    ~Impl() {
        worker.request_stop();
        wake.notify_all();
        if (worker.joinable()) worker.join();
    }
    void problem(std::string text) {
        std::lock_guard lock(mutex);
        if (std::find(errors.begin(), errors.end(), text) == errors.end()) errors.push_back(std::move(text));
    }
    void run(std::stop_token stop) {
#ifdef _WIN32
        ComPtr<IDXGIAdapter3> adapter;
        std::optional<std::uint64_t> vram;
        if (const auto dxgi = factory()) {
            for (UINT i = 0;; ++i) {
                ComPtr<IDXGIAdapter1> current;
                if (FAILED(dxgi->EnumAdapters1(i, current.GetAddressOf()))) break;
                DXGI_ADAPTER_DESC1 desc{};
                if (SUCCEEDED(current->GetDesc1(&desc)) && identity(desc.AdapterLuid) == luid &&
                    !(desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE)) {
                    vram = desc.DedicatedVideoMemory;
                    static_cast<void>(current.As(&adapter));
                    break;
                }
            }
        }
        if (!vram) problem("Unknown hardware adapter LUID");
        else if (!adapter) problem("DXGI video memory budget unavailable");
        Query query;
        PDH_HCOUNTER engine = nullptr, memory = nullptr;
        if (vram && PdhOpenQueryW(nullptr, 0, &query.value) == ERROR_SUCCESS) {
            if (PdhAddEnglishCounterW(query.value, L"\\GPU Engine(*)\\Utilization Percentage", 0, &engine) != ERROR_SUCCESS)
                problem("GPU Engine PDH counter unavailable");
            if (PdhAddEnglishCounterW(query.value, L"\\GPU Adapter Memory(*)\\Dedicated Usage", 0, &memory) != ERROR_SUCCESS)
                problem("GPU Adapter Memory PDH counter unavailable");
        } else if (vram) problem("Could not open GPU PDH query");
        struct Previous {
            std::uint64_t sys = 0, idle = 0, process = 0, read = 0;
            std::int64_t time = 0;
            bool cpu = false, proc = false, io = false;
        } prev;
        bool pdh_ready = false;
        const auto processors = std::max<DWORD>(1, GetActiveProcessorCount(ALL_PROCESSOR_GROUPS));
#else
        problem("Windows hardware counters are unavailable on this platform");
#endif
        while (!stop.stop_requested()) {
            auto next = std::make_shared<Sample>();
            next->time_ns = now_ns();
#ifdef _WIN32
            FILETIME idle{}, kernel{}, user{}, created{}, exited{}, pk{}, pu{};
            const bool sys_ok = GetSystemTimes(&idle, &kernel, &user) != FALSE;
            const bool proc_ok = GetProcessTimes(GetCurrentProcess(), &created, &exited, &pk, &pu) != FALSE;
            IO_COUNTERS io{};
            const bool io_ok = GetProcessIoCounters(GetCurrentProcess(), &io) != FALSE;
            const auto total = ticks(kernel) + ticks(user);
            const auto sleep = ticks(idle);
            const auto process = ticks(pk) + ticks(pu);
            const double elapsed = static_cast<double>(next->time_ns - prev.time);
            if (sys_ok && prev.cpu && total > prev.sys && sleep >= prev.idle) {
                next->cpu_percent = std::clamp(100. - 100. * static_cast<double>(sleep - prev.idle) /
                                                   static_cast<double>(total - prev.sys), 0., 100.);
            }
            if (proc_ok && prev.proc && elapsed > 0 && process >= prev.process)
                next->process_cpu_percent = std::clamp(10000. * static_cast<double>(process - prev.process) /
                    (elapsed * processors), 0., 100.);
            if (io_ok && prev.io && elapsed > 0 && io.ReadTransferCount >= prev.read)
                next->process_read_bytes_per_s = static_cast<double>(io.ReadTransferCount - prev.read) * 1e9 / elapsed;
            if (!sys_ok) problem("GetSystemTimes failed");
            if (!proc_ok) problem("GetProcessTimes failed");
            if (!io_ok) problem("GetProcessIoCounters failed");
            prev = {total, sleep, process, io.ReadTransferCount, next->time_ns, sys_ok, proc_ok, io_ok};

            MEMORYSTATUSEX ram{};
            ram.dwLength = static_cast<DWORD>(sizeof(ram));
            if (GlobalMemoryStatusEx(&ram)) {
                next->ram_total = ram.ullTotalPhys;
                next->ram_used = ram.ullTotalPhys - ram.ullAvailPhys;
            } else problem("GlobalMemoryStatusEx failed");
            PROCESS_MEMORY_COUNTERS_EX proc{};
            if (GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&proc),
                                     static_cast<DWORD>(sizeof(proc)))) next->process_private_bytes = proc.PrivateUsage;
            else problem("GetProcessMemoryInfo failed");
            next->vram_total = vram;
            if (adapter) {
                DXGI_QUERY_VIDEO_MEMORY_INFO info{};
                if (SUCCEEDED(adapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &info))) {
                    next->process_vram_used = info.CurrentUsage;
                    next->process_vram_budget = info.Budget;
                } else problem("DXGI QueryVideoMemoryInfo failed");
            }
            if (query.value && PdhCollectQueryData(query.value) == ERROR_SUCCESS) {
                instances(memory, PDH_FMT_LARGE, [&](auto name, const auto& sample) {
                    if (matches(name, luid) && sample.largeValue >= 0)
                        next->vram_used = next->vram_used.value_or(0) + static_cast<std::uint64_t>(sample.largeValue);
                });
                if (pdh_ready) {
                    std::map<std::wstring, double> utilization;
                    instances(engine, PDH_FMT_DOUBLE | PDH_FMT_NOCAP100, [&](auto name, const auto& sample) {
                        if (!matches(name, luid)) return;
                        const auto engine_at = name.find(L"_eng_");
                        if (engine_at != std::wstring_view::npos)
                            utilization[std::wstring(name.substr(engine_at))] += std::max(0., sample.doubleValue);
                    });
                    for (const auto& [name, raw] : utilization) {
                        const auto percent = std::min(raw, 100.);
                        next->gpu_percent = std::max(next->gpu_percent.value_or(0.), percent);
                        if (name.find(L"Compute") != std::wstring::npos)
                            next->gpu_compute_percent = std::max(next->gpu_compute_percent.value_or(0.), percent);
                        if (name.find(L"Copy") != std::wstring::npos)
                            next->gpu_copy_percent = std::max(next->gpu_copy_percent.value_or(0.), percent);
                    }
                    if (!next->gpu_percent) problem("No GPU Engine samples for the selected LUID");
                }
                if (!next->vram_used) problem("No dedicated memory samples for the selected LUID");
                pdh_ready = true;
            } else if (query.value) problem("GPU PDH collection failed");
#endif
            {
                std::lock_guard lock(sample_mutex);
                value = *next;
            }
            std::unique_lock lock(sleep_mutex);
            wake.wait_for(lock, stop, period, [] { return false; });
        }
    }
};
Monitor::Monitor(Luid adapter, std::uint32_t period_ms) {
    if (period_ms < 100 || period_ms > 10000) throw std::invalid_argument("monitor period must be 100..10000 ms");
    impl_ = std::make_unique<Impl>(adapter, period_ms);
    impl_->worker = std::jthread([p = impl_.get()](std::stop_token stop) { p->run(stop); });
}
Monitor::~Monitor() = default;
Sample Monitor::latest() const {
    std::lock_guard lock(impl_->sample_mutex);
    return impl_->value;
}
std::vector<std::string> Monitor::problems() const {
    std::lock_guard lock(impl_->mutex);
    return impl_->errors;
}
}
