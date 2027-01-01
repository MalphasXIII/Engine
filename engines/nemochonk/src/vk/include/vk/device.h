// eng_vk device layer: one AMD discrete GPU, buffers, command recording, queues, timeline tickets.
// vulkan-1.dll is loaded at run time; no Vulkan header is needed to use this interface.
//
// Every call that can fail returns a Status or a Result. After VK_ERROR_DEVICE_LOST the Device
// is dead: lost() is true, every later call returns DeviceLost, waits return at once, and
// destroying the objects is still safe.
//
// Threads: Device and Queue may be used from several threads. A Cmd or a Buffer belongs to one
// thread at a time. Everything created from a Device must be destroyed before it.
#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace eng::vk {

enum class Err {
    Ok,
    NoLoader,         // vulkan-1.dll missing or too old
    NoDevice,         // no discrete AMD GPU
    Unsupported,      // a required feature is missing, or an optional one was requested
    BudgetExceeded,   // refused by our own cap or by the VRAM budget; nothing was allocated
    OutOfDeviceMemory,
    OutOfHostMemory,
    DeviceLost,
    Timeout,
    InvalidArgument,
    Other,
};
const char* err_name(Err e);

struct [[nodiscard]] Status {
    Err err = Err::Ok;
    std::string msg;
    bool ok() const { return err == Err::Ok; }
};

template <class T>
class [[nodiscard]] Result {
public:
    Result(T v) : value_(std::move(v)) {}
    Result(Status s) : status_(std::move(s)) {}
    bool ok() const { return value_.has_value(); }
    const Status& status() const { return status_; }
    T& operator*() { return *value_; }
    T* operator->() { return &*value_; }

private:
    std::optional<T> value_;
    Status status_;
};

class Device;
class Cmd;
struct DeviceImpl;

enum class Memory {
    Device,       // VRAM, not mapped
    DeviceMapped, // VRAM seen by the CPU: small (256 MiB in all without Resizable BAR), write-only use
    Upload,       // system memory, write-combined: CPU writes, GPU reads
    Readback,     // system memory, cached: GPU writes, CPU reads (also fine as a disk read target)
};

class Buffer {
public:
    Buffer() = default;
    Buffer(Buffer&& o) noexcept { *this = std::move(o); }
    Buffer& operator=(Buffer&& o) noexcept;
    ~Buffer() { reset(); }
    void reset();   // the GPU must be done with it

    explicit operator bool() const { return buffer_ != 0; }
    uint64_t size() const { return size_; }
    uint64_t address() const { return address_; }   // GPU address, used by the shaders
    void* mapped() const { return mapped_; }        // nullptr for Memory::Device

private:
    friend class Device;
    friend struct DeviceImpl;
    friend class Cmd;
    DeviceImpl* dev_ = nullptr;
    uint64_t buffer_ = 0, memory_ = 0;   // VkBuffer, VkDeviceMemory
    uint64_t size_ = 0, address_ = 0, charged_ = 0;
    void* mapped_ = nullptr;
};

class Pipeline {
public:
    Pipeline() = default;
    Pipeline(Pipeline&& o) noexcept { *this = std::move(o); }
    Pipeline& operator=(Pipeline&& o) noexcept;
    ~Pipeline() { reset(); }
    void reset();
    explicit operator bool() const { return pipeline_ != 0; }

private:
    friend class Device;
    friend struct DeviceImpl;
    friend class Cmd;
    DeviceImpl* dev_ = nullptr;
    uint64_t pipeline_ = 0, layout_ = 0;
    std::string name_;
};

struct PipelineDesc {
    std::span<const uint32_t> spirv;
    uint32_t push_bytes = 0;
    std::vector<std::pair<uint32_t, uint32_t>> constants;   // specialization: id, value
    uint32_t subgroup = 0;                                   // 0, 32 or 64
    const char* name = "";
};

// A point on a queue's timeline.
struct Ticket {
    uint32_t queue = 0;
    uint64_t value = 0;   // 0: nothing to wait for
};

// Command buffer with its own pool and 64 timestamp slots. Reusable once its ticket is done.
class Cmd {
public:
    static constexpr uint32_t kTimestamps = 64;   // for timestamp(); as many again serve the profile
    Cmd() = default;
    Cmd(Cmd&& o) noexcept { *this = std::move(o); }
    Cmd& operator=(Cmd&& o) noexcept;
    ~Cmd() { reset(); }
    void reset();
    explicit operator bool() const { return cmd_ != nullptr; }

    Status begin();
    Status end();
    void copy(const Buffer& src, uint64_t src_off, const Buffer& dst, uint64_t dst_off, uint64_t bytes);
    void fill(const Buffer& dst, uint64_t off, uint64_t bytes, uint32_t value);
    void dispatch(const Pipeline& p, const void* push, uint32_t push_bytes, uint32_t x, uint32_t y = 1, uint32_t z = 1);
    // Makes shader and copy writes visible to later shaders, copies and host reads.
    void barrier();
    // For Device::trace(): what the work recorded from here to the next barrier belongs to, and the bytes it moves.
    // Call it after a barrier: the trace has one step for all the work under the same name.
    void tag(const char* name);
    void note(uint64_t vram, uint64_t to_ram = 0, uint64_t from_ram = 0) { moved_[0] += vram, moved_[1] += to_ram, moved_[2] += from_ram; }
    void harvest();                  // gives its times to the device now; begin() does it otherwise. Its work must be done
    void timestamp(uint32_t slot);   // waits for all previous commands (a full barrier), then stamps
    // Seconds between two timestamps of the last completed execution.
    Result<double> seconds(uint32_t from, uint32_t to) const;

private:
    friend class Device;
    friend struct DeviceImpl;
    DeviceImpl* dev_ = nullptr;
    void* cmd_ = nullptr;                 // VkCommandBuffer
    uint64_t pool_ = 0, queries_ = 0;
    std::vector<std::string> steps_;      // profile: what ran before each automatic stamp
    std::string since_;
    const char* tag_ = "";
    bool pending_ = false;               // trace: work since the last stamp
    uint64_t moved_[3] = {};
    struct Kept { const char* tag; uint64_t moved[3]; };
    std::vector<Kept> kept_;             // trace: of each step
    void stamp();
    uint32_t family_ = 0;
};

struct DeviceInfo {
    std::string name, driver;
    uint32_t api_version = 0;
    uint64_t vram_bytes = 0, vram_mapped_bytes = 0;
    uint64_t max_buffer = 0, max_allocation = 0;
    uint32_t min_subgroup = 0, max_subgroup = 0;
    double timestamp_ns = 0;
    uint32_t compute_queues = 0;
    bool dedicated_transfer = false, dot8_accelerated = false;
    bool host_import = false, memory_priority = false, pipeline_stats = false;
    uint64_t host_import_alignment = 0;
    // Cooperative matrices of a subgroup, [m][k] by [k][n]; types are VkComponentTypeKHR. Empty: not available.
    struct Matrix { uint32_t m, n, k, a, b, c, result; bool saturating; };
    std::vector<Matrix> matrices;
    std::vector<std::string> notes;       // optional features that are absent
};

struct MemoryBudget {
    uint64_t budget = 0;   // what the OS lets this process use in VRAM now
    uint64_t usage = 0;    // what this process uses according to the OS
    uint64_t ours = 0;     // allocated through this Device
    uint64_t cap = 0;      // our hard cap
};

struct DeviceOptions {
    bool validation = false;                  // VK_LAYER_KHRONOS_validation, if the loader finds it
    bool validation_sync = false;             // synchronization validation on top
    bool pipeline_stats = false;              // keep ISA and statistics for disassembly
    uint64_t vram_cap = 12ull << 30;          // never allocate more than this in VRAM
    uint64_t vram_reserve = 512ull << 20;     // always left unused in the OS budget
    uint32_t compute_queues = 2;
};

class Device {
public:
    static Result<std::unique_ptr<Device>> create(const DeviceOptions& opt = {});
    ~Device();
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;

    const DeviceInfo& info() const;
    MemoryBudget budget() const;
    bool lost() const;

    Result<Buffer> buffer(uint64_t bytes, Memory where, const char* name = "");
    // Wraps existing host memory (pointer and size multiples of info().host_import_alignment).
    // The memory must outlive the buffer.
    Result<Buffer> import_host(void* p, uint64_t bytes);
    Result<Pipeline> pipeline(const PipelineDesc& d);
    // Driver statistics and disassembly; needs DeviceOptions::pipeline_stats.
    std::string pipeline_report(const Pipeline& p, bool disassembly) const;

    // Queue indices: 0 .. compute_queues()-1 compute, transfer_queue() the DMA queue.
    uint32_t compute_queues() const;
    uint32_t transfer_queue() const;
    Result<Cmd> cmd(uint32_t queue);
    // Runs a recorded Cmd after every ticket in `after` is done.
    Result<Ticket> submit(uint32_t queue, Cmd& c, std::span<const Ticket> after = {});
    // One call for several command buffers without dependencies, run in order. Each has its own ticket: the value of
    // the returned one, the first, plus its rank.
    Result<Ticket> submit_each(uint32_t queue, std::span<Cmd* const> cmds);
    Status wait(Ticket t, uint64_t timeout_ns = 10'000'000'000ull);
    bool done(Ticket t);

    // Profile: when on, every barrier is timed, under the names of the shaders recorded since the previous
    // one. A command buffer is counted when it is reused. Slows everything down a little.
    struct Step { std::string name; double ms = 0; uint64_t count = 0; };
    void profile(bool on);                // clears
    std::vector<Step> profile() const;    // longest first
    // Instead of the profile, and lighter: the work under each Cmd::tag with its times on the clock of the processor, in microseconds of
    // std::chrono::steady_clock. False: the driver cannot relate the clocks.
    struct Span { std::string name; const char* tag = ""; bool transfer = false; double begin = 0, end = 0; uint64_t vram = 0, to_ram = 0, from_ram = 0; };
    bool trace(bool on);
    std::vector<Span> spans();            // and forgets them

    // Validation layer messages (warnings and errors) received so far.
    std::vector<std::string> validation_messages() const;
    bool validation_active() const;

    // Tests only: makes the next submit behave as if the driver had returned this error.
    void inject_submit_error(Err e);

private:
    explicit Device(std::unique_ptr<DeviceImpl> i);
    std::unique_ptr<DeviceImpl> impl_;
};

}  // namespace eng::vk
