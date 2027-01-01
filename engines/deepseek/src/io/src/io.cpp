#include "eng/io/io.h"

#include <windows.h>
#include <winioctl.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <list>
#include <map>
#include <mutex>
#include <shared_mutex>
#include <system_error>
#include <thread>

namespace eng::io {
namespace detail {

static int64_t ticks() { LARGE_INTEGER c; QueryPerformanceCounter(&c); return c.QuadPart; }
static double tick_seconds() {
    static const double s = [] { LARGE_INTEGER f; QueryPerformanceFrequency(&f); return 1.0 / double(f.QuadPart); }();
    return s;
}
static double us(int64_t t) { return double(t) * tick_seconds() * 1e6; }

// Fixed-size latency histogram in nanoseconds: 16 linear steps per power of two.
class Histogram {
public:
    void add(int64_t dt) {
        const uint64_t ns = uint64_t(std::max(0.0, us(dt) * 1e3));
        ++n_[index(ns)]; ++count_; sum_ += double(ns); max_ = std::max(max_, ns);
    }
    Percentiles summary() const {
        Percentiles p;
        p.count = count_;
        if (!count_) return p;
        p.mean = sum_ / double(count_) / 1e3; p.max = double(max_) / 1e3;
        p.p50 = at(0.50); p.p90 = at(0.90); p.p99 = at(0.99);
        return p;
    }
private:
    static size_t index(uint64_t v) {
        if (v < 16) return size_t(v);
        const int e = std::bit_width(v) - 5;  // v >> e is in [16, 32)
        return size_t(e) * 16 + size_t(v >> e);
    }
    static double upper(size_t i) {
        if (i < 32) return double(i + 1);
        const size_t e = i / 16 - 1;
        return std::ldexp(double(i - e * 16 + 1), int(e));
    }
    double at(double q) const {
        const uint64_t rank = std::max<uint64_t>(1, uint64_t(std::ceil(q * double(count_))));
        uint64_t seen = 0;
        for (size_t i = 0; i < n_.size(); ++i)
            if ((seen += n_[i]) >= rank) return std::min(upper(i), double(max_)) / 1e3;
        return double(max_) / 1e3;
    }
    std::array<uint64_t, 61 * 16> n_{};
    uint64_t count_ = 0, max_ = 0;
    double sum_ = 0;
};

// Wall time during which a counter is above zero.
struct BusyClock {
    uint32_t count = 0; int64_t since = 0, total = 0;
    void add(int64_t now) { if (count++ == 0) since = now; }
    void remove(int64_t now) { if (--count == 0) total += now - since; }
    double seconds(int64_t now) const { return double(total + (count ? now - since : 0)) * tick_seconds(); }
    void reset(int64_t now) { total = 0; since = now; }
};

struct File; struct Op; struct Disk;

struct Request {
    ReadDesc d;
    File* file = nullptr;
    Op* op = nullptr;            // disk lock; null once finishing or finished
    Priority prio = Priority::background;
    bool cancelled = false, joined = false;
    int64_t t_submit = 0;
    Result result;               // written before done
    std::atomic<bool> done{false};
};

struct GroupState {
    GroupState(std::span<const ReadDesc> descs, uint32_t k, std::shared_ptr<Bell> b)
        : bell(std::move(b)), n(uint32_t(descs.size())), per_unit(k), unit_count((n + k - 1) / k),
          reqs(std::make_unique<Request[]>(n)), left(n) {
        for (uint32_t i = 0; i < n; ++i) reqs[i].d = descs[i];
        unit_left.resize(unit_count);
        for (uint32_t u = 0; u < unit_count; ++u) unit_left[u] = std::min(k, n - u * k);
        finished.reserve(unit_count);
    }
    const std::shared_ptr<Bell> bell;
    const uint32_t n, per_unit, unit_count;
    std::unique_ptr<Request[]> reqs;
    std::mutex mu;               // leaf lock
    std::condition_variable cv;
    std::atomic<uint32_t> left;
    std::vector<uint32_t> unit_left, finished;
    size_t handed_out = 0;

    void signal(uint32_t i) {
        bool unit = false;
        {
            std::lock_guard l(mu);
            reqs[i].done.store(true, std::memory_order_release);
            left.fetch_sub(1, std::memory_order_release);
            unit = --unit_left[i / per_unit] == 0;
            if (unit) finished.push_back(i / per_unit);
        }
        cv.notify_all();
        if (unit && bell) bell->ring();
    }
};

struct Ref {
    std::shared_ptr<GroupState> g;
    uint32_t i = 0;
    Request& operator*() const { return g->reqs[i]; }
    Request* operator->() const { return &g->reqs[i]; }
};

struct Chunk {
    OVERLAPPED ov;               // first member: the completion packet points here
    std::shared_ptr<Op> op;
    uint64_t off = 0;
    uint32_t len = 0;
    std::byte* buf = nullptr;
    int bounce = 0;              // 0 direct, 1 small, 2 large
    bool low = false;
    uint32_t max_bytes = UINT32_MAX;
    int64_t t_issue = 0;
};

using OpList = std::list<std::shared_ptr<Op>>;
using OpIndex = std::multimap<uint64_t, std::shared_ptr<Op>>;

// One physical read, possibly serving several requests. The owner's buffer receives the data.
// off, end, owner and base never change once the first chunk has been picked.
struct Op {
    File* file = nullptr;
    uint64_t off = 0, end = 0, env_end = 0, next = 0;
    Ref owner;
    std::vector<Ref> followers;
    Priority prio = Priority::background;
    std::byte* base = nullptr;   // direct only: address of the envelope start
    std::byte* payload = nullptr;
    std::vector<Chunk*> in_flight;
    bool started = false, abort = false;
    uint32_t error = 0;
    bool queued = false, indexed = false;
    OpList::iterator qpos;
    OpIndex::iterator ipos;
};

struct File {
    HANDLE h = INVALID_HANDLE_VALUE;
    FileId id = 0;
    uint32_t error = 0;          // disk lock when disk != null, constant otherwise
    uint64_t size = 0;
    Disk* disk = nullptr;
    OpIndex index;               // joinable ops by payload offset
    uint32_t ops = 0;
};

struct Disk {
    std::string name;
    DiskLimits lim;
    mutable std::mutex mu;
    std::condition_variable idle;
    bool stopping = false;
    std::atomic<bool> pump_posted{false};
    OpList queue[3];
    uint32_t ops = 0;

    std::unique_ptr<Chunk[]> chunks = std::make_unique<Chunk[]>(kMaxDepth);
    std::vector<Chunk*> free_chunks;
    std::byte* small_block = nullptr;
    std::vector<std::byte*> small_free, large_free, large_all;

    uint32_t n = 0, low_n = 0;
    uint64_t bytes = 0, low_bytes = 0;

    // Counters.
    struct Cls { uint64_t completed = 0, failed = 0, cancelled = 0, bytes = 0; Histogram lat; } cls[3];
    Histogram dev;
    uint64_t joined = 0, direct = 0, bounced = 0, dev_bytes = 0, dev_reads = 0;
    uint32_t queued = 0, max_queued = 0, max_n = 0;
    BusyClock demand;
    int64_t depth_t = 0, busy = 0;
    double depth_area = 0;

    void depth_tick(int64_t now) {
        if (n) { busy += now - depth_t; depth_area += double(n) * double(now - depth_t); }
        depth_t = now;
    }
    ~Disk() {
        if (small_block) VirtualFree(small_block, 0, MEM_RELEASE);
        for (auto* p : large_all) VirtualFree(p, 0, MEM_RELEASE);
    }
};

static constexpr uint32_t kSmallBounce = 2 * uint32_t(kAlign);
static constexpr int kQueueScan = 64;   // how far to look past reads that lack a bounce buffer
static constexpr int kJoinScan = 16;

struct EngineImpl {
    Config cfg;
    HANDLE port = nullptr;
    std::vector<std::thread> workers;
    std::shared_mutex files_mu;  // taken before a disk lock
    std::vector<std::unique_ptr<File>> files;
    std::vector<std::unique_ptr<Disk>> disks;
    bool stopping = false;       // files_mu
    std::mutex shutdown_mu;
    bool stopped = false;
    std::atomic<uint32_t> pending{0};
    std::atomic<uint64_t> rejected{0};
    mutable std::mutex demand_mu;  // leaf lock
    BusyClock demand;

    explicit EngineImpl(Config c) : cfg(std::move(c)) {
        cfg.workers = std::max(1u, cfg.workers);
        cfg.large_bounce_buffers = std::max(1u, cfg.large_bounce_buffers);
        cfg.max_transfer = uint32_t(std::clamp<uint64_t>(align_down(cfg.max_transfer), kSmallBounce, 1ull << 30));
        port = CreateIoCompletionPort(INVALID_HANDLE_VALUE, nullptr, 0, cfg.workers);
        if (!port) throw std::system_error(int(GetLastError()), std::system_category(), "CreateIoCompletionPort");
        try {
            for (uint32_t i = 0; i < cfg.workers; ++i) workers.emplace_back([this] { run(); });
        } catch (...) { stop_workers(); CloseHandle(port); throw; }
    }
    ~EngineImpl() { shutdown(); CloseHandle(port); }

    // ---- files and disks ----------------------------------------------------------------------

    static std::string disk_name(HANDLE file) {
        // The final path resolves links, substituted drives and mounted folders.
        std::wstring path(1024, L'\0');
        DWORD len = GetFinalPathNameByHandleW(file, path.data(), DWORD(path.size()), VOLUME_NAME_GUID);
        if (len > path.size()) { path.resize(len); len = GetFinalPathNameByHandleW(file, path.data(), len, VOLUME_NAME_GUID); }
        path.resize(std::min<size_t>(len, path.size()));
        const size_t brace = path.find(L'}');
        if (brace != std::wstring::npos) {
            HANDLE v = CreateFileW(path.substr(0, brace + 1).c_str(), 0, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, 0, nullptr);
            if (v != INVALID_HANDLE_VALUE) {
                alignas(VOLUME_DISK_EXTENTS) std::byte raw[sizeof(VOLUME_DISK_EXTENTS) + 31 * sizeof(DISK_EXTENT)];
                DWORD got = 0;
                const BOOL ok = DeviceIoControl(v, IOCTL_VOLUME_GET_VOLUME_DISK_EXTENTS, nullptr, 0, raw, sizeof raw, &got, nullptr);
                CloseHandle(v);
                if (ok) {
                    auto* e = reinterpret_cast<const VOLUME_DISK_EXTENTS*>(raw);
                    std::vector<DWORD> ids;
                    for (DWORD i = 0; i < e->NumberOfDiskExtents; ++i) ids.push_back(e->Extents[i].DiskNumber);
                    std::sort(ids.begin(), ids.end());
                    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
                    std::string name = "disk";
                    for (DWORD id : ids) name += " " + std::to_string(id);
                    if (!ids.empty()) return name;
                }
            }
        }
        BY_HANDLE_FILE_INFORMATION info{};
        GetFileInformationByHandle(file, &info);
        return "volume " + std::to_string(info.dwVolumeSerialNumber);
    }

    static DiskLimits sane(DiskLimits l) {
        l.depth = std::clamp(l.depth, 1u, kMaxDepth);
        l.low_depth = std::clamp(l.low_depth, 1u, l.depth);
        l.low_bytes = std::min(l.low_bytes, l.bytes);
        return l;
    }

    Disk* disk_for(HANDLE h) {  // files_mu held exclusively
        std::string name = disk_name(h);
        for (auto& d : disks) if (d->name == name) return d.get();
        auto d = std::make_unique<Disk>();
        d->name = std::move(name);
        d->lim = sane(cfg.limits);
        d->small_block = static_cast<std::byte*>(VirtualAlloc(nullptr, size_t(kSmallBounce) * kMaxDepth, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
        if (!d->small_block) return nullptr;
        for (uint32_t i = 0; i < kMaxDepth; ++i) {
            d->free_chunks.push_back(&d->chunks[i]);
            d->small_free.push_back(d->small_block + size_t(i) * kSmallBounce);
        }
        d->depth_t = ticks();
        disks.push_back(std::move(d));
        return disks.back().get();
    }

    OpenResult open(const std::filesystem::path& path) {
        auto f = std::make_unique<File>();
        f->h = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
                           FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, nullptr);
        if (f->h == INVALID_HANDLE_VALUE) f->error = GetLastError();
        std::unique_lock l(files_mu);
        if (!f->error) {
            LARGE_INTEGER size{};
            FILE_STORAGE_INFO si{};
            if (stopping) f->error = ERROR_SHUTDOWN_IN_PROGRESS;
            else if (!GetFileSizeEx(f->h, &size)) f->error = GetLastError();
            else if (GetFileInformationByHandleEx(f->h, FileStorageInfo, &si, sizeof si) && si.LogicalBytesPerSector > kAlign) f->error = ERROR_NOT_SUPPORTED;
            else if (Disk* d = disk_for(f->h); !d) f->error = ERROR_NOT_ENOUGH_MEMORY;
            else if (!CreateIoCompletionPort(f->h, port, reinterpret_cast<ULONG_PTR>(d), 0)) f->error = GetLastError();
            else { f->disk = d; f->size = uint64_t(size.QuadPart); }
            if (f->error) { CloseHandle(f->h); f->h = INVALID_HANDLE_VALUE; }
            else SetFileCompletionNotificationModes(f->h, FILE_SKIP_SET_EVENT_ON_HANDLE);
        }
        f->id = FileId(files.size());
        files.push_back(std::move(f));
        const File& r = *files.back();
        return {r.id, r.error, r.size};
    }

    File* file(FileId id) {
        std::shared_lock l(files_mu);
        return id < files.size() ? files[id].get() : nullptr;
    }

    void cancel_all_locked(Disk& d, File& f) {
        std::vector<Ref> refs;
        for (auto& [off, op] : f.index) {
            refs.push_back(op->owner);
            refs.insert(refs.end(), op->followers.begin(), op->followers.end());
        }
        for (auto& r : refs) cancel_locked(d, r);
    }

    void close(FileId id) {
        File* f = file(id);
        if (!f || !f->disk) return;
        Disk& d = *f->disk;
        std::unique_lock l(d.mu);
        if (f->error) return;
        f->error = ERROR_INVALID_HANDLE;
        cancel_all_locked(d, *f);
        d.idle.wait(l, [&] { return f->ops == 0; });
        if (f->h != INVALID_HANDLE_VALUE) { CloseHandle(f->h); f->h = INVALID_HANDLE_VALUE; }
    }

    // ---- requests (functions named *_locked need the disk lock) ---------------------------------

    void demand_add(Disk& d, int64_t now) { d.demand.add(now); std::lock_guard l(demand_mu); demand.add(now); }
    void demand_remove(Disk& d, int64_t now) { d.demand.remove(now); std::lock_guard l(demand_mu); demand.remove(now); }

    void reject(const Ref& r, uint32_t error) {
        rejected.fetch_add(1, std::memory_order_relaxed);
        r->result.error = error;
        r.g->signal(r.i);
    }

    // Reports one admitted request. The caller has already detached it from its op.
    void finish_locked(Disk& d, const Ref& r, uint32_t error, std::byte* payload, bool direct) {
        const int64_t now = ticks();
        Request& q = *r;
        if (q.cancelled) error = ERROR_OPERATION_ABORTED;
        auto& c = d.cls[size_t(q.prio)];
        if (q.prio == Priority::demand) demand_remove(d, now);
        if (!error) {
            ++c.completed; c.bytes += q.d.size; c.lat.add(now - q.t_submit);
            if (!q.joined) ++(direct ? d.direct : d.bounced);
        } else if (q.cancelled) ++c.cancelled;
        else ++c.failed;
        q.op = nullptr;
        q.result = {error, error ? nullptr : payload, q.d.size, direct && !q.joined, q.joined, us(now - q.t_submit)};
        pending.fetch_sub(1, std::memory_order_relaxed);
        r.g->signal(r.i);
    }

    void enqueue_locked(Disk& d, const std::shared_ptr<Op>& op) {
        auto& q = d.queue[size_t(op->prio)];
        op->qpos = q.insert(q.end(), op);
        op->queued = true;
        d.max_queued = std::max(d.max_queued, ++d.queued);
    }
    void dequeue_locked(Disk& d, Op& op) {
        if (!op.queued) return;
        op.queued = false; --d.queued;
        d.queue[size_t(op.prio)].erase(op.qpos);
    }
    void unindex_locked(Op& op) {
        if (!op.indexed) return;
        op.indexed = false;
        op.file->index.erase(op.ipos);
    }

    void reprioritize_locked(Disk& d, Op& op) {
        Priority p = Priority::background;
        if (!op.owner->cancelled) p = op.owner->prio;
        for (auto& f : op.followers) p = std::min(p, f->prio);
        if (p == op.prio) return;
        if (op.queued) {
            auto& to = d.queue[size_t(p)];
            to.splice(to.end(), d.queue[size_t(op.prio)], op.qpos);
        }
        op.prio = p;
    }

    static bool fits_direct(const ReadDesc& r) {
        return reinterpret_cast<uintptr_t>(r.dst) % kAlign == 0 && r.dst_capacity >= envelope_size(r.offset, r.size) &&
               (r.placement == Placement::may_shift || r.offset % kAlign == 0);
    }

    std::shared_ptr<Op> find_join_locked(File& f, const ReadDesc& r) {
        auto it = f.index.upper_bound(r.offset);
        for (int k = 0; k < kJoinScan && it != f.index.begin(); ++k) {
            --it;
            Op& op = *it->second;
            if (op.end < r.offset + r.size) continue;
            // Same buffer: only possible when the data lands where this request wants it.
            if (r.dst == op.owner->d.dst && r.placement == Placement::exact && op.payload + (r.offset - op.off) != r.dst) continue;
            return it->second;
        }
        return nullptr;
    }

    void admit_locked(Disk& d, const Ref& r) {
        Request& q = *r;
        File& f = *q.file;
        if (q.d.allow_join) {
            if (auto op = find_join_locked(f, q.d)) {
                op->followers.push_back(r);
                q.op = op.get();
                q.joined = true;
                ++d.joined;
                reprioritize_locked(d, *op);
                return;
            }
        }
        auto op = std::make_shared<Op>();
        op->file = &f;
        op->off = q.d.offset; op->end = q.d.offset + q.d.size;
        op->next = align_down(op->off); op->env_end = align_up(op->end);
        op->owner = r;
        op->prio = q.prio;
        op->payload = static_cast<std::byte*>(q.d.dst);
        if (fits_direct(q.d)) { op->base = op->payload; op->payload += op->off - op->next; }
        q.op = op.get();
        q.joined = false;
        ++f.ops; ++d.ops;
        op->ipos = f.index.emplace(op->off, op);
        op->indexed = true;
        enqueue_locked(d, op);
    }

    void op_gone_locked(Disk& d, File& f) {
        --f.ops; --d.ops;
        if (f.ops == 0) d.idle.notify_all();
    }

    bool cancel_locked(Disk& d, const Ref& r) {
        Request& q = *r;
        if (!q.op || q.cancelled) return false;
        std::shared_ptr<Op> op = hold(*q.op);
        q.cancelled = true;
        const bool is_owner = &*op->owner == &q;
        if (!is_owner) {  // its buffer is only written while finishing
            std::erase_if(op->followers, [&](const Ref& x) { return &*x == &q; });
            finish_locked(d, r, ERROR_OPERATION_ABORTED, nullptr, false);
        } else if (!op->started) {
            dequeue_locked(d, *op);
            unindex_locked(*op);
            auto orphans = std::move(op->followers);
            finish_locked(d, r, ERROR_OPERATION_ABORTED, nullptr, false);
            for (auto& o : orphans) admit_locked(d, o);
            op_gone_locked(d, *op->file);
            return true;
        }
        if (op->owner->cancelled && op->followers.empty()) {
            op->abort = true;
            dequeue_locked(d, *op);
            unindex_locked(*op);
            for (Chunk* c : op->in_flight) CancelIoEx(op->file->h, &c->ov);
            if (op->in_flight.empty()) {
                finish_locked(d, op->owner, ERROR_OPERATION_ABORTED, nullptr, false);
                op_gone_locked(d, *op->file);
            }
        } else {
            reprioritize_locked(d, *op);
        }
        return true;
    }
    // An op reachable from a request is always in the index, the queue or a chunk.
    static std::shared_ptr<Op> hold(Op& op) {
        if (op.indexed) return op.ipos->second;
        if (op.queued) return *op.qpos;
        return op.in_flight.front()->op;
    }

    bool cancel(const std::shared_ptr<GroupState>& g, uint32_t i) {
        if (!g || i >= g->n || !g->reqs[i].file) return false;
        Disk& d = *g->reqs[i].file->disk;
        bool ok;
        { std::lock_guard l(d.mu); ok = cancel_locked(d, {g, i}); }
        if (ok) wake(d);
        return ok;
    }

    bool set_priority(const std::shared_ptr<GroupState>& g, uint32_t i, Priority p) {
        if (!g || i >= g->n || !g->reqs[i].file) return false;
        Disk& d = *g->reqs[i].file->disk;
        {
            std::lock_guard l(d.mu);
            Request& q = g->reqs[i];
            if (!q.op || q.cancelled) return false;
            if (q.prio == p) return true;
            const int64_t now = ticks();
            if (p == Priority::demand) demand_add(d, now);
            else if (q.prio == Priority::demand) demand_remove(d, now);
            q.prio = p;
            reprioritize_locked(d, *q.op);
        }
        wake(d);
        return true;
    }

    Group submit(std::span<const ReadDesc> descs, Priority prio, uint32_t per_unit, std::shared_ptr<Bell> bell) {
        Group out;
        out.s_ = std::make_shared<GroupState>(descs, std::max(1u, per_unit), std::move(bell));
        auto& g = out.s_;
        const int64_t now = ticks();
        std::vector<Disk*> touched;
        {
            std::shared_lock l(files_mu);
            for (uint32_t i = 0; i < g->n; ++i) {
                Request& q = g->reqs[i];
                const ReadDesc& r = q.d;
                q.prio = prio; q.t_submit = now;
                const Ref ref{g, i};
                if (r.file >= files.size()) { reject(ref, ERROR_INVALID_HANDLE); continue; }
                File* f = files[r.file].get();
                if (!f->disk) { reject(ref, f->error); continue; }
                if (r.offset > f->size || r.size > f->size - r.offset) { reject(ref, ERROR_HANDLE_EOF); continue; }
                if (r.size == 0) { q.result.payload = static_cast<std::byte*>(r.dst); g->signal(i); continue; }
                if (!r.dst) { reject(ref, ERROR_INVALID_PARAMETER); continue; }
                if (r.dst_capacity < r.size) { reject(ref, ERROR_INSUFFICIENT_BUFFER); continue; }
                q.file = f;
                if (std::find(touched.begin(), touched.end(), f->disk) == touched.end()) touched.push_back(f->disk);
            }
        }
        for (Disk* d : touched) {
            {
                std::lock_guard l(d->mu);
                for (uint32_t i = 0; i < g->n; ++i) {
                    Request& q = g->reqs[i];
                    if (!q.file || q.file->disk != d) continue;
                    const Ref ref{g, i};
                    if (d->stopping) { reject(ref, ERROR_SHUTDOWN_IN_PROGRESS); continue; }
                    if (q.file->error) { reject(ref, q.file->error); continue; }
                    if (pending.fetch_add(1, std::memory_order_relaxed) >= cfg.max_pending) {
                        pending.fetch_sub(1, std::memory_order_relaxed);
                        reject(ref, ERROR_NOT_ENOUGH_QUOTA);
                        continue;
                    }
                    if (prio == Priority::demand) demand_add(*d, now);
                    admit_locked(*d, ref);
                }
            }
            wake(*d);
        }
        return out;
    }

    // ---- device side ------------------------------------------------------------------------------

    void wake(Disk& d) {
        if (!d.pump_posted.exchange(true) && !PostQueuedCompletionStatus(port, 0, reinterpret_cast<ULONG_PTR>(&d), nullptr)) {
            d.pump_posted = false;
            pump(d);
        }
    }

    // Chooses the next device read and reserves everything it needs, or returns null.
    Chunk* pick_locked(Disk& d) {
        for (size_t p = 0; p < 3; ++p) {
            const bool low = p != size_t(Priority::demand);
            int scanned = 0;
            for (auto it = d.queue[p].begin(); it != d.queue[p].end() && scanned < kQueueScan; ++it, ++scanned) {
                const std::shared_ptr<Op> op = *it;
                const uint32_t len = uint32_t(std::min<uint64_t>(cfg.max_transfer, op->env_end - op->next));
                // No bypass here: letting smaller or less urgent reads through could starve this one.
                if (d.free_chunks.empty() || d.n >= d.lim.depth || (d.n && d.bytes + len > d.lim.bytes)) return nullptr;
                if (low && (d.low_n >= d.lim.low_depth || (d.low_n && d.low_bytes + len > d.lim.low_bytes))) return nullptr;
                std::byte* buf = nullptr;
                int bounce = 0;
                if (op->base) buf = op->base + (op->next - align_down(op->off));
                else if (len <= kSmallBounce) { bounce = 1; buf = d.small_free.back(); d.small_free.pop_back(); }  // one per chunk
                else {
                    bounce = 2;
                    if (d.large_free.empty()) {
                        if (d.large_all.size() >= cfg.large_bounce_buffers) continue;  // a direct read may still go
                        auto* m = static_cast<std::byte*>(VirtualAlloc(nullptr, cfg.max_transfer, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
                        if (m) { d.large_all.push_back(m); d.large_free.push_back(m); }
                        else if (!d.large_all.empty()) continue;  // wait for one of the existing ones
                    }
                    if (!d.large_free.empty()) { buf = d.large_free.back(); d.large_free.pop_back(); }
                }
                Chunk* c = d.free_chunks.back(); d.free_chunks.pop_back();
                std::memset(&c->ov, 0, sizeof c->ov);
                c->op = op; c->off = op->next; c->len = len; c->buf = buf; c->bounce = bounce; c->low = low;
                c->max_bytes = UINT32_MAX;
                c->ov.Offset = DWORD(c->off); c->ov.OffsetHigh = DWORD(c->off >> 32);
                op->started = true;
                op->next += len;
                op->in_flight.push_back(c);
                if (op->next == op->env_end) dequeue_locked(d, *op);
                const int64_t now = ticks();
                d.depth_tick(now);
                c->t_issue = now;
                d.max_n = std::max(d.max_n, ++d.n);
                d.bytes += len;
                if (low) { ++d.low_n; d.low_bytes += len; }
                return c;
            }
        }
        return nullptr;
    }

    void pump(Disk& d) {
        for (;;) {
            Chunk* c;
            FaultPoint fp{};
            HANDLE h = nullptr;
            {
                std::lock_guard l(d.mu);
                c = pick_locked(d);
                if (!c) return;
                h = c->op->file->h;
                fp = {c->op->file->id, c->off, c->len, c->op->prio};
            }
            uint32_t error = c->buf ? 0 : ERROR_NOT_ENOUGH_MEMORY;
            if (!error && cfg.fault_hook) {
                const Fault x = cfg.fault_hook(fp);
                error = x.error;
                c->max_bytes = x.max_bytes;
            }
            // Once ReadFile has accepted the request, c belongs to whichever worker completes it.
            if (!error && !ReadFile(h, c->buf, c->len, nullptr, &c->ov)) {
                const DWORD e = GetLastError();
                if (e != ERROR_IO_PENDING) error = e;
            }
            if (error) chunk_done(d, c, 0, error);
        }
    }

    void chunk_done(Disk& d, Chunk* c, uint32_t got, uint32_t error) {
        const int64_t t_done = ticks();
        const std::shared_ptr<Op> op = std::move(c->op);
        got = std::min(got, c->max_bytes);
        const uint64_t need_end = std::min(c->off + c->len, op->end);
        if (!error && c->off + got < need_end) error = ERROR_HANDLE_EOF;  // short read
        if (!error && c->bounce) {
            const uint64_t from = std::max(c->off, op->off);
            std::memcpy(op->payload + (from - op->off), c->buf + (from - c->off), size_t(need_end - from));
        }
        {
            std::lock_guard l(d.mu);
            std::erase(op->in_flight, c);
            const int64_t now = ticks();
            d.depth_tick(now);
            --d.n; d.bytes -= c->len;
            if (c->low) { --d.low_n; d.low_bytes -= c->len; }
            ++d.dev_reads; d.dev_bytes += got;
            if (!error) d.dev.add(t_done - c->t_issue);
            if (c->bounce == 1) d.small_free.push_back(c->buf);
            else if (c->bounce == 2 && c->buf) d.large_free.push_back(c->buf);
            d.free_chunks.push_back(c);
            if (error && !op->error) { op->error = error; dequeue_locked(d, *op); unindex_locked(*op); }
            if (!op->in_flight.empty() || (!op->error && !op->abort && op->next != op->env_end)) return;
            unindex_locked(*op);  // no more joins; clearing op makes cancel and set_priority too late
            op->owner->op = nullptr;
            for (auto& f : op->followers) f->op = nullptr;
        }
        const uint32_t err = op->error;
        if (!err)
            for (auto& f : op->followers)
                if (f->d.dst != op->owner->d.dst) std::memcpy(f->d.dst, op->payload + (f->d.offset - op->off), size_t(f->d.size));
        std::lock_guard l(d.mu);
        finish_locked(d, op->owner, err, op->payload, op->base != nullptr);
        for (auto& f : op->followers)
            finish_locked(d, f, err, f->d.dst == op->owner->d.dst ? op->payload + (f->d.offset - op->off) : static_cast<std::byte*>(f->d.dst), false);
        op_gone_locked(d, *op->file);
    }

    void run() {
        for (;;) {
            DWORD got = 0; ULONG_PTR key = 0; OVERLAPPED* ov = nullptr;
            const BOOL ok = GetQueuedCompletionStatus(port, &got, &key, &ov, INFINITE);
            const DWORD e = ok ? 0 : GetLastError();
            if (!key) return;  // stop packet, or the port itself failed
            Disk& d = *reinterpret_cast<Disk*>(key);
            if (ov) chunk_done(d, reinterpret_cast<Chunk*>(ov), got, e);
            else d.pump_posted = false;
            pump(d);
        }
    }

    void stop_workers() {
        for (size_t i = 0; i < workers.size(); ++i) PostQueuedCompletionStatus(port, 0, 0, nullptr);
        for (auto& w : workers) w.join();
        workers.clear();
    }

    void shutdown() {
        std::lock_guard once(shutdown_mu);
        if (stopped) return;
        { std::unique_lock l(files_mu); stopping = true; }  // files and disks no longer change
        for (auto& d : disks) { std::lock_guard l(d->mu); d->stopping = true; }
        for (auto& f : files) {
            if (!f->disk) continue;
            std::lock_guard l(f->disk->mu);
            cancel_all_locked(*f->disk, *f);
        }
        for (auto& f : files) {
            if (!f->disk) continue;
            std::unique_lock l(f->disk->mu);
            f->disk->idle.wait(l, [&] { return f->ops == 0; });
        }
        stop_workers();  // the port stays open until destruction: other threads may still call wake()
        for (auto& f : files) {
            if (!f->disk) continue;
            std::lock_guard l(f->disk->mu);
            if (f->h != INVALID_HANDLE_VALUE) { CloseHandle(f->h); f->h = INVALID_HANDLE_VALUE; }
        }
        stopped = true;
    }

    // ---- counters ---------------------------------------------------------------------------------

    Stats stats() {
        Stats s;
        std::shared_lock fl(files_mu);
        const int64_t now0 = ticks();
        for (auto& d : disks) {
            std::lock_guard l(d->mu);
            const int64_t now = std::max(now0, ticks());
            d->depth_tick(now);
            DiskStats o;
            o.name = d->name;
            for (size_t i = 0; i < 3; ++i) {
                const auto& c = d->cls[i];
                o.cls[i] = {c.completed, c.failed, c.cancelled, c.bytes, c.lat.summary()};
            }
            o.joined = d->joined; o.direct = d->direct; o.bounced = d->bounced;
            o.device_reads = d->dev_reads; o.device_bytes = d->dev_bytes; o.device_latency = d->dev.summary();
            o.queued = d->queued; o.in_flight = d->n; o.max_queued = d->max_queued; o.max_in_flight = d->max_n;
            o.busy_seconds = double(d->busy) * tick_seconds();
            o.mean_in_flight = d->busy ? d->depth_area / double(d->busy) : 0;
            o.demand_wait_seconds = d->demand.seconds(now);
            s.disks.push_back(std::move(o));
        }
        s.rejected = rejected.load();
        std::lock_guard l(demand_mu);
        s.demand_wait_seconds = demand.seconds(ticks());
        return s;
    }

    void reset_stats() {
        std::shared_lock fl(files_mu);
        for (auto& d : disks) {
            std::lock_guard l(d->mu);
            const int64_t now = ticks();
            for (auto& c : d->cls) c = {};
            d->dev = {};
            d->joined = d->direct = d->bounced = d->dev_bytes = d->dev_reads = 0;
            d->max_queued = d->queued; d->max_n = d->n;
            d->demand.reset(now);
            d->depth_t = now; d->busy = 0; d->depth_area = 0;
        }
        rejected = 0;
        std::lock_guard l(demand_mu);
        demand.reset(ticks());
    }
};

}  // namespace detail

// ---- Group ------------------------------------------------------------------------------------------

template <class Pred>
static bool wait_for(detail::GroupState& s, std::unique_lock<std::mutex>& l, uint32_t ms, Pred pred) {
    if (ms == kForever) { s.cv.wait(l, pred); return true; }
    return s.cv.wait_for(l, std::chrono::milliseconds(ms), pred);
}
uint32_t Group::size() const { return s_ ? s_->n : 0; }
uint32_t Group::units() const { return s_ ? s_->unit_count : 0; }
bool Group::done() const { return !s_ || s_->left.load(std::memory_order_acquire) == 0; }
bool Group::done(uint32_t i) const { return s_->reqs[i].done.load(std::memory_order_acquire); }
bool Group::wait(uint32_t ms) const {
    if (!s_) return true;
    std::unique_lock l(s_->mu);
    return wait_for(*s_, l, ms, [&] { return s_->left.load() == 0; });
}
bool Group::wait(uint32_t i, uint32_t ms) const {
    std::unique_lock l(s_->mu);
    return wait_for(*s_, l, ms, [&] { return s_->reqs[i].done.load(); });
}
Next Group::next_unit(uint32_t& unit, uint32_t ms) {
    if (!s_) return Next::drained;
    std::unique_lock l(s_->mu);
    auto ready = [&] { return s_->handed_out < s_->finished.size() || s_->handed_out == s_->unit_count; };
    if (!wait_for(*s_, l, ms, ready)) return Next::timeout;
    if (s_->handed_out == s_->unit_count) return Next::drained;
    unit = s_->finished[s_->handed_out++];
    if (s_->handed_out == s_->unit_count) s_->cv.notify_all();  // other consumers: nothing left
    return Next::unit;
}
uint32_t Group::unit_error(uint32_t u) const {
    for (uint32_t i = u * s_->per_unit; i < std::min(s_->n, (u + 1) * s_->per_unit); ++i)
        if (s_->reqs[i].result.error) return s_->reqs[i].result.error;
    return 0;
}
const Result& Group::result(uint32_t i) const { return s_->reqs[i].result; }

// ---- IoEngine ---------------------------------------------------------------------------------------

IoEngine::IoEngine(Config c) : impl_(std::make_unique<detail::EngineImpl>(std::move(c))) {}
IoEngine::~IoEngine() = default;
OpenResult IoEngine::open_file(const std::filesystem::path& p) { return impl_->open(p); }
void IoEngine::close_file(FileId f) { impl_->close(f); }
void IoEngine::set_limits(FileId id, const DiskLimits& lim) {
    detail::File* f = impl_->file(id);
    if (!f || !f->disk) return;
    { std::lock_guard l(f->disk->mu); f->disk->lim = detail::EngineImpl::sane(lim); }
    impl_->wake(*f->disk);
}
Group IoEngine::submit(std::span<const ReadDesc> r, Priority p, uint32_t per_unit) { return impl_->submit(r, p, per_unit, nullptr); }
Group IoEngine::submit(std::span<const ReadDesc> r, Priority p, uint32_t per_unit, std::shared_ptr<Bell> bell) {
    return impl_->submit(r, p, per_unit, std::move(bell));
}
bool IoEngine::set_priority(const Group& g, uint32_t i, Priority p) { return impl_->set_priority(g.s_, i, p); }
uint32_t IoEngine::set_priority(const Group& g, Priority p) {
    uint32_t n = 0;
    for (uint32_t i = 0; i < g.size(); ++i) n += impl_->set_priority(g.s_, i, p);
    return n;
}
bool IoEngine::cancel(const Group& g, uint32_t i) { return impl_->cancel(g.s_, i); }
uint32_t IoEngine::cancel(const Group& g) {
    uint32_t n = 0;
    for (uint32_t i = g.size(); i-- > 0;) n += impl_->cancel(g.s_, i);
    return n;
}
void IoEngine::shutdown() { impl_->shutdown(); }
Stats IoEngine::stats() const { return impl_->stats(); }
void IoEngine::reset_stats() { impl_->reset_stats(); }

}  // namespace eng::io
