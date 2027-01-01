// eng_io: asynchronous, unbuffered (FILE_FLAG_NO_BUFFERING) reads over IOCP.
//
// Threading: every method of IoEngine and Group may be called from any thread.
//
// Buffer contract
//   A destination buffer belongs to the module from submit() until that read is reported
//   finished (done / wait / next_unit), cancelled reads included. Dropping a Group does not
//   cancel its reads.
//
//   Direct read (no copy): the disk writes the whole aligned envelope into the buffer when
//     - dst is aligned to kAlign,
//     - dst_capacity >= envelope_size(offset, size) (slot_size(size) fits any offset),
//     - placement is may_shift, or offset is a multiple of kAlign.
//   The payload then starts at Result::payload = dst + offset % kAlign, and the other bytes of
//   the envelope are overwritten with neighbouring file data.
//   Otherwise the read goes through a bounce buffer: the payload starts at dst and nothing
//   outside [dst, dst + size) is written.
//   Always use Result::payload.
//
// Buffered handles
//   Do not keep a normal (cached) handle or a memory mapping open on a file read through this
//   module. Measured on this machine with 48 random 4 KiB reads submitted together, plain Win32:
//   0.6 to 0.9 ms normally, 4.7 to 8.2 ms while such a handle or mapping exists, even an idle one.
//   After closing it the slowdown was gone when measured again 3 s later.
#pragma once
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <vector>

namespace eng::io {

inline constexpr uint64_t kAlign = 4096;
constexpr uint64_t align_down(uint64_t v) { return v & ~(kAlign - 1); }
constexpr uint64_t align_up(uint64_t v) { return align_down(v + kAlign - 1); }
// Bytes needed for a direct read of this exact range.
constexpr uint64_t envelope_size(uint64_t offset, uint64_t size) { return align_up(offset + size) - align_down(offset); }
// Bytes that are enough for a direct read of `size` bytes at any offset.
constexpr uint64_t slot_size(uint64_t size) { return align_up(size + kAlign - 1); }

enum class Priority : uint8_t { demand = 0, prefetch = 1, background = 2 };
enum class Placement : uint8_t { may_shift, exact };
using FileId = uint32_t;

struct ReadDesc {
    FileId file = 0;
    uint64_t offset = 0;
    uint64_t size = 0;
    void* dst = nullptr;
    uint64_t dst_capacity = 0;
    Placement placement = Placement::may_shift;
    // Attach to a queued or in-flight read whose range contains this one, instead of reading
    // again. The data is copied to dst, or shared without a copy when dst is the same buffer.
    bool allow_join = true;
};

struct Result {
    uint32_t error = 0;  // Windows error code, 0 = success, ERROR_OPERATION_ABORTED (995) = cancelled
    std::byte* payload = nullptr;  // valid only when error == 0
    uint64_t size = 0;
    bool direct = false;  // read without a bounce buffer (false for a joined copy)
    bool joined = false;
    double latency_us = 0;  // submit to completion
    bool ok() const { return error == 0; }
};

// Consulted on a worker thread just before each device read, without any lock held. It may block,
// which holds that read "in flight" (tests); shutdown waits for it to return.
struct FaultPoint { FileId file; uint64_t offset; uint32_t size; Priority priority; };
struct Fault {
    uint32_t error = 0;                 // non-zero: do not read, fail with this code
    uint32_t max_bytes = UINT32_MAX;    // simulate a short read
};
using FaultHook = std::function<Fault(const FaultPoint&)>;

struct DiskLimits {
    uint32_t depth = 32;                    // device reads in flight, at most kMaxDepth
    uint64_t bytes = 16ull << 20;           // bytes in flight (one read is always allowed)
    uint32_t low_depth = 16;                // share of the above usable by prefetch + background
    uint64_t low_bytes = 8ull << 20;
};
inline constexpr uint32_t kMaxDepth = 64;

struct Config {
    uint32_t workers = 2;
    uint32_t max_transfer = 4u << 20;       // larger reads are split, so demand can overtake them
    uint32_t large_bounce_buffers = 4;      // per disk, max_transfer bytes each, allocated on first use
    uint32_t max_pending = 65536;           // reads beyond this fail with ERROR_NOT_ENOUGH_QUOTA
    DiskLimits limits;
    FaultHook fault_hook;
};

struct OpenResult {
    FileId id = 0;       // always usable: reads on a file that failed to open report `error`
    uint32_t error = 0;
    uint64_t size = 0;
};

enum class Next : uint8_t { unit, timeout, drained };
inline constexpr uint32_t kForever = UINT32_MAX;

namespace detail { struct GroupState; struct EngineImpl; }

// Counts finished units of all the groups it is given to: one thread can wait for many groups.
// Read count(), look at the groups, then wait(count) if nothing was ready.
class Bell {
public:
    void ring() {
        { std::lock_guard l(mu_); ++count_; }
        cv_.notify_all();
    }
    uint64_t count() const {
        std::lock_guard l(mu_);
        return count_;
    }
    // False on a timeout. Returns at once if it rang since `seen` was read.
    bool wait(uint64_t seen, uint32_t timeout_ms = kForever) {
        std::unique_lock l(mu_);
        const auto rang = [&] { return count_ != seen; };
        if (timeout_ms == kForever) { cv_.wait(l, rang); return true; }
        return cv_.wait_for(l, std::chrono::milliseconds(timeout_ms), rang);
    }
private:
    mutable std::mutex mu_;
    std::condition_variable cv_;
    uint64_t count_ = 0;
};

// A set of reads submitted together. Consecutive reads form units of reads_per_unit (an expert =
// gate, up, down), and units are handed out in the order in which they finish.
class Group {
public:
    Group() = default;
    uint32_t size() const;
    uint32_t units() const;
    bool done() const;                              // all reads finished
    bool done(uint32_t read) const;
    bool wait(uint32_t timeout_ms = kForever) const;
    bool wait(uint32_t read, uint32_t timeout_ms) const;
    // Next finished unit not yet handed out; each unit is returned once. timeout_ms = 0 polls.
    Next next_unit(uint32_t& unit, uint32_t timeout_ms = kForever);
    uint32_t unit_error(uint32_t unit) const;       // first error of a finished unit
    const Result& result(uint32_t read) const;      // only once that read is done
private:
    friend class IoEngine;
    friend struct detail::EngineImpl;
    std::shared_ptr<detail::GroupState> s_;
};

struct Percentiles { uint64_t count = 0; double mean = 0, p50 = 0, p90 = 0, p99 = 0, max = 0; };  // microseconds

struct ClassStats {  // by priority at completion
    uint64_t completed = 0, failed = 0, cancelled = 0;
    uint64_t payload_bytes = 0;
    Percentiles latency;  // successful reads, submit to completion; buckets are 6.25 % wide or less
};

struct DiskStats {
    std::string name;
    ClassStats cls[3];
    uint64_t joined = 0, direct = 0, bounced = 0;
    uint64_t device_reads = 0, device_bytes = 0;
    Percentiles device_latency;                     // issue to completion of one device read
    uint32_t queued = 0, in_flight = 0;             // now
    uint32_t max_queued = 0, max_in_flight = 0;
    double busy_seconds = 0;                        // at least one device read in flight
    double mean_in_flight = 0;                      // average over busy time
    double demand_wait_seconds = 0;                 // wall time with at least one demand read unfinished
};

struct Stats {
    std::vector<DiskStats> disks;
    uint64_t rejected = 0;                          // refused at submit (bad range, closed file, quota...)
    double demand_wait_seconds = 0;                 // same as per disk, union over all disks
};

class IoEngine {
public:
    explicit IoEngine(Config config = {});          // throws std::system_error
    ~IoEngine();                                    // shutdown()
    IoEngine(const IoEngine&) = delete;
    IoEngine& operator=(const IoEngine&) = delete;

    OpenResult open_file(const std::filesystem::path& path);
    void close_file(FileId file);                   // cancels its reads and waits for them
    void set_limits(FileId file, const DiskLimits& limits);  // for the disk holding this file

    Group submit(std::span<const ReadDesc> reads, Priority priority, uint32_t reads_per_unit = 1);
    // The same; `bell` rings each time a unit finishes, failed and cancelled ones included.
    Group submit(std::span<const ReadDesc> reads, Priority priority, uint32_t reads_per_unit, std::shared_ptr<Bell> bell);
    Group submit(const ReadDesc& read, Priority priority) { return submit({&read, 1}, priority); }

    // Raise or lower the priority. Returns false / skips reads that are already finishing.
    bool set_priority(const Group& group, uint32_t read, Priority priority);
    uint32_t set_priority(const Group& group, Priority priority);

    // true: the read will finish with ERROR_OPERATION_ABORTED. A queued read finishes at once, an
    // in-flight one when the device lets go of the buffer. false: too late, normal result.
    bool cancel(const Group& group, uint32_t read);
    uint32_t cancel(const Group& group);

    // Cancels everything, waits until no buffer is in use, stops the workers. Idempotent.
    // Later submissions fail with ERROR_SHUTDOWN_IN_PROGRESS.
    void shutdown();

    Stats stats() const;
    void reset_stats();

private:
    std::unique_ptr<detail::EngineImpl> impl_;
};

}  // namespace eng::io
