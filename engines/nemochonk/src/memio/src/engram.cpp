#include <algorithm>
#include <chrono>
#include <cstring>
#include <mutex>
#include <new>
#include <stdexcept>

#include "eng/memio/memio.h"

namespace eng::memio {

namespace {
constexpr std::uint32_t kWays = 8, kJobs = 1024, kRowsPerJob = 8, kNone = 0xffffffffu;
constexpr std::size_t kBuffer = 2 * io::kAlign;    // a row can straddle two sectors
enum State : std::uint8_t { Free, Loading, Ready, Failed };
}  // namespace

struct EngramReader::Impl {
    struct Entry {
        std::uint64_t row = 0;
        std::uint32_t job = 0;                     // while Loading
        State state = Free;
    };
    struct Job {
        io::Group group;
        std::uint32_t read = 0;                    // index inside the group
        std::uint32_t count = 0;
        std::uint32_t entry[kRowsPerJob] = {};
        std::uint32_t at[kRowsPerJob] = {};        // byte offset of each row in the payload
        bool demand = false;
    };
    io::IoEngine& engine;
    io::FileId file = 0;
    std::uint64_t base = 0, row_bytes = 0, rows = 0;
    std::int64_t cols = 0;
    quant::Type type;
    std::uint32_t sets = 0;
    std::vector<Entry> entries;                    // [sets][kWays]
    std::vector<std::uint8_t> turn;                // next victim of each set
    std::unique_ptr<std::uint8_t[]> data;          // packed rows, same order as entries
    std::byte* buffers = nullptr;                  // [kJobs][kBuffer]
    std::vector<Job> jobs;
    std::vector<std::uint32_t> free_jobs, active;
    std::shared_ptr<io::Bell> bell = std::make_shared<io::Bell>();
    mutable std::mutex mu;
    Stats stats;

    explicit Impl(io::IoEngine& e) : engine(e) {}
    ~Impl() { ::operator delete(buffers, std::align_val_t(io::kAlign)); }

    std::uint32_t set_of(std::uint64_t row) const {
        return static_cast<std::uint32_t>(((row * 0x9E3779B97F4A7C15ull) >> 32) * sets >> 32);
    }
    std::uint32_t find(std::uint64_t row) const {
        const std::uint32_t s = set_of(row) * kWays;
        for (std::uint32_t i = s; i < s + kWays; ++i)
            if (entries[i].state != Free && entries[i].row == row) return i;
        return kNone;
    }
    std::uint32_t claim(std::uint64_t row) {
        const std::uint32_t set = set_of(row);
        for (std::uint32_t k = 0; k < kWays; ++k) {
            const std::uint32_t i = set * kWays + (turn[set] + k) % kWays;
            if (entries[i].state == Loading) continue;
            turn[set] = static_cast<std::uint8_t>((i + 1) % kWays);
            entries[i] = {row, 0, Loading};
            return i;
        }
        return kNone;
    }

    // Starts reading `missing` (sorted, distinct, absent from memory). Returns how many were started.
    std::size_t launch(std::span<const std::uint64_t> missing, io::Priority priority, std::size_t keep_free) {
        std::vector<io::ReadDesc> reads;
        std::vector<std::uint32_t> started;
        std::uint64_t first = 0, end = 0;
        std::size_t done = 0;
        for (const std::uint64_t row : missing) {
            const std::uint64_t off = base + row * row_bytes, low = io::align_down(off), high = io::align_up(off + row_bytes);
            Job* j = started.empty() ? nullptr : &jobs[started.back()];
            const bool join = j && j->count < kRowsPerJob && low >= first && high <= end;
            if (!join && free_jobs.size() <= keep_free) break;
            const std::uint32_t e = claim(row);
            if (e == kNone) continue;                // the whole set is loading: tried again later
            if (!join) {
                started.push_back(free_jobs.back());
                free_jobs.pop_back();
                j = &jobs[started.back()];
                j->read = static_cast<std::uint32_t>(reads.size());
                j->count = 0;
                j->demand = priority == io::Priority::demand;
                first = low, end = high;
                io::ReadDesc r;
                r.file = file, r.offset = off, r.size = row_bytes;
                r.dst = buffers + started.back() * kBuffer, r.dst_capacity = kBuffer;
                r.allow_join = false;
                reads.push_back(r);
            }
            // One read covers every row of the job: from the first row to the end of the last.
            io::ReadDesc& r = reads.back();
            r.size = off + row_bytes - r.offset;
            j->entry[j->count] = e;
            j->at[j->count++] = static_cast<std::uint32_t>(off - r.offset);
            entries[e].job = started.back();
            ++done;
        }
        if (reads.empty()) return done;
        const io::Group g = engine.submit(reads, priority, 1, bell);
        for (const std::uint32_t k : started) jobs[k].group = g, active.push_back(k);
        stats.disk_reads += reads.size();
        return done;
    }

    void harvest() {
        for (std::size_t i = 0; i < active.size();) {
            Job& j = jobs[active[i]];
            if (!j.group.done(j.read)) { ++i; continue; }
            const io::Result& r = j.group.result(j.read);
            for (std::uint32_t k = 0; k < j.count; ++k) {
                Entry& e = entries[j.entry[k]];
                e.state = r.ok() ? Ready : Failed;
                if (r.ok()) std::memcpy(&data[j.entry[k] * row_bytes], r.payload + j.at[k], row_bytes);
            }
            j.group = {};
            free_jobs.push_back(active[i]);
            active[i] = active.back();
            active.pop_back();
        }
    }
};

EngramReader::EngramReader(io::IoEngine& engine, const gguf::Model& model, std::uint64_t ram_bytes) : impl_(std::make_unique<Impl>(engine)) {
    Impl& d = *impl_;
    const gguf::Tensor& t = model.at("per_layer_token_embd.weight");
    d.type = model::quant_type(t);
    d.cols = static_cast<std::int64_t>(t.dims[0]);
    d.rows = t.dims[1];
    d.base = t.offset;
    d.row_bytes = static_cast<std::uint64_t>(quant::row_bytes(d.type, d.cols));
    if (d.row_bytes > io::kAlign) throw std::runtime_error("Engram rows are too long");
    d.sets = static_cast<std::uint32_t>(std::max<std::uint64_t>(ram_bytes / (kWays * (d.row_bytes + sizeof(Impl::Entry))), 1));
    d.entries.resize(std::size_t{d.sets} * kWays);
    d.turn.resize(d.sets);
    d.data = std::make_unique<std::uint8_t[]>(d.entries.size() * d.row_bytes);
    d.buffers = static_cast<std::byte*>(::operator new(kJobs * kBuffer, std::align_val_t(io::kAlign)));
    d.jobs.resize(kJobs);
    d.active.reserve(kJobs);
    for (std::uint32_t i = kJobs; i-- > 0;) d.free_jobs.push_back(i);
    const auto r = engine.open_file(model.files()[t.file].path);
    d.file = r.id;
    if (r.error) throw std::runtime_error("cannot open the Engram table (Windows error " + std::to_string(r.error) + ")");
}

EngramReader::~EngramReader() {
    if (impl_) impl_->engine.close_file(impl_->file);   // cancels its reads and waits for them
}

void EngramReader::prefetch(std::span<const std::uint64_t> rows) {
    Impl& d = *impl_;
    std::vector<std::uint64_t> missing(rows.begin(), rows.end());
    std::sort(missing.begin(), missing.end());
    missing.erase(std::unique(missing.begin(), missing.end()), missing.end());
    std::lock_guard l(d.mu);
    d.harvest();
    std::erase_if(missing, [&](std::uint64_t r) { return r >= d.rows || d.find(r) != kNone; });
    d.launch(missing, io::Priority::prefetch, kJobs / 4);
}

void EngramReader::read(std::span<const std::uint64_t> rows, float* out) {
    Impl& d = *impl_;
    struct Want {
        std::uint64_t row;
        std::uint32_t at;                          // index in `rows`
        std::uint8_t tries = 0;
        bool done = false;
    };
    std::vector<Want> want;
    want.reserve(rows.size());
    for (std::size_t i = 0; i < rows.size(); ++i) {
        if (rows[i] >= d.rows) throw std::runtime_error("Engram row out of range");
        want.push_back({rows[i], static_cast<std::uint32_t>(i)});
    }
    std::sort(want.begin(), want.end(), [](const Want& a, const Want& b) { return a.row < b.row; });
    std::vector<std::uint8_t> packed(rows.size() * d.row_bytes);
    std::vector<std::uint64_t> missing;
    std::size_t left = want.size();
    bool first = true;
    double waited = 0;
    while (left) {
        const std::uint64_t seen = d.bell->count();
        {
            std::lock_guard l(d.mu);
            d.harvest();
            missing.clear();
            for (Want& w : want) {
                if (w.done) continue;
                const std::uint32_t e = d.find(w.row);
                const State s = e == kNone ? Free : d.entries[e].state;
                if (s == Ready) {
                    std::memcpy(&packed[w.at * d.row_bytes], &d.data[e * d.row_bytes], d.row_bytes);
                    w.done = true;
                    --left;
                    if (first) ++d.stats.ram_hits;
                } else if (s == Loading) {
                    auto& j = d.jobs[d.entries[e].job];
                    if (!j.demand) d.engine.set_priority(j.group, j.read, io::Priority::demand), j.demand = true;
                } else {
                    if (s == Failed) {
                        d.entries[e].state = Free;
                        if (w.tries++ == 2) throw std::runtime_error("Engram read failed");
                    }
                    if (missing.empty() || missing.back() != w.row) missing.push_back(w.row);
                }
            }
            if (first) d.stats.rows += rows.size();
            first = false;
            if (!missing.empty()) d.launch(missing, io::Priority::demand, 0);
            if (left && d.active.empty() && !missing.empty()) continue;
        }
        if (!left) break;
        const auto t = std::chrono::steady_clock::now();
        d.bell->wait(seen, 1000);
        waited += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
    }
    for (std::size_t i = 0; i < rows.size(); ++i) quant::decode_row(d.type, &packed[i * d.row_bytes], out + i * d.cols, d.cols);
    std::lock_guard l(d.mu);
    d.stats.wait_ms += waited;
}

EngramReader::Stats EngramReader::stats() const {
    std::lock_guard l(impl_->mu);
    return impl_->stats;
}

}  // namespace eng::memio
