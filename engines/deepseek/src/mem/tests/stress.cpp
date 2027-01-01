// Independent checks of the expert store: hostile simulated disk and GPU that verify the buffer rules
// themselves, full content comparison, allocation count, bookkeeping time.
#include "eng/mem/expert_store.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <new>
#include <random>
#include <set>
#include <stdexcept>
#include <vector>

using namespace eng;
using mem::Fence;
using mem::Layout;

#define CHECK(x) \
    do { \
        if (!(x)) { std::printf("FAILED line %d: %s\n", __LINE__, #x); std::exit(1); } \
    } while (0)

static bool counting = false;
static std::size_t allocations = 0;
void* operator new(std::size_t n) {
    if (counting) ++allocations;
    if (void* p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

static std::mt19937_64 rng(1);
static unsigned pick(unsigned n) { return static_cast<unsigned>(rng() % n); }

static std::uint32_t value(cache::ExpertId e, unsigned part, std::size_t i) {
    return (e.layer * 7919u + e.expert) * 2654435761u + part * 77777u + static_cast<std::uint32_t>(i) * 31u;
}
static void fill(std::byte* p, cache::ExpertId e, unsigned part, std::uint32_t bytes) {
    for (std::size_t i = 0; i < bytes / 4; ++i) {
        const auto v = value(e, part, i);
        std::memcpy(p + i * 4, &v, 4);
    }
}
static bool same(const std::byte* p, cache::ExpertId e, unsigned part, std::uint32_t bytes) {
    for (std::size_t i = 0; i < bytes / 4; ++i) {
        const auto v = value(e, part, i);
        if (std::memcmp(p + i * 4, &v, 4)) return false;
    }
    return true;
}
static bool holds(const std::byte* p, const Layout& l, cache::ExpertId e) {
    return same(p + l.gate, e, 0, l.gate_bytes) && same(p + l.up, e, 1, l.up_bytes) && same(p + l.down, e, 2, l.down_bytes);
}
static Layout parts(std::size_t capacity) {
    const auto n = static_cast<std::uint32_t>((capacity - 1024) / 3 / 4 * 4);
    return {0, 0, 0, n, n, n};
}

struct Disk final : mem::Disk {
    struct Job { std::uint64_t id; cache::ExpertId e; std::byte* p; std::size_t cap; mem::Urgency u; bool cancelled; };
    std::vector<Job> jobs;
    double error_rate = 0;
    bool hold = false;                  // poll returns nothing
    std::map<std::uint32_t, int> fail;  // layer * 1000 + expert -> remaining forced failures
    std::uint64_t raised = 0;
    void read(std::uint64_t id, cache::ExpertId e, std::byte* p, std::size_t cap, mem::Urgency u) override {
        CHECK(reinterpret_cast<std::uintptr_t>(p) % 4096 == 0);
        for (const auto& j : jobs) CHECK(j.id != id && j.p != p);
        jobs.push_back({id, e, p, cap, u, false});
    }
    void set_urgency(std::uint64_t id, mem::Urgency u) override {
        for (auto& j : jobs) if (j.id == id) { j.u = u; ++raised; }
    }
    void cancel(std::uint64_t id) override {
        for (auto& j : jobs) if (j.id == id) j.cancelled = true;
    }
    bool next(mem::Completion& out, std::uint32_t timeout) override {
        if (jobs.empty() || (!timeout && (hold || pick(4)))) return false;
        if (timeout && pick(5) == 0) return false;
        const auto at = pick(static_cast<unsigned>(jobs.size()));
        const auto j = jobs[at];
        jobs.erase(jobs.begin() + at);
        out.id = j.id;
        out.error.clear();
        auto f = fail.find(j.e.layer * 1000u + j.e.expert);
        const bool forced = f != fail.end() && f->second > 0;
        if (forced) --f->second;
        out.ok = !forced && !(j.cancelled && pick(2)) && (error_rate == 0 || static_cast<double>(pick(10000)) / 10000 >= error_rate);
        auto l = parts(j.cap);
        // As an unbuffered read does: the payload starts anywhere, in any order, garbage around it.
        const auto shift = 4 * pick(64);
        if (pick(2)) { l.gate = shift; l.up = l.gate + l.gate_bytes + 4 * pick(32); l.down = l.up + l.up_bytes + 4 * pick(32); }
        else { l.down = shift; l.gate = l.down + l.down_bytes + 4 * pick(32); l.up = l.gate + l.gate_bytes + 4 * pick(32); }
        std::memset(j.p, 0xEE, j.cap);
        if (out.ok) {
            fill(j.p + l.gate, j.e, 0, l.gate_bytes);
            fill(j.p + l.up, j.e, 1, l.up_bytes);
            fill(j.p + l.down, j.e, 2, l.down_bytes);
        }
        out.layout = l;
        return true;
    }
    void wake() override {}
};

struct Gpu final : mem::Gpu {
    using Key = std::pair<std::uint16_t, std::uint32_t>;
    struct Copy { Key to; const std::byte* from; Layout a, b; cache::ExpertId e; };
    struct Use { Key slot; Layout l; cache::ExpertId e; };
    struct Host { const std::byte* p; Layout l; cache::ExpertId e; };
    std::map<Key, std::vector<std::byte>> memory;
    std::vector<Copy> open;
    std::map<Fence, std::vector<Copy>> copies;
    std::map<Fence, std::vector<Use>> uses;       // slots read until the fence
    std::map<Fence, std::vector<Host>> ram;
    Fence issued = 0, done = 0;
    bool frozen = false;
    std::uint64_t waits = 0;
    static cache::ExpertId owner(const std::byte* p, const Layout& l) {   // identify the expert by content
        for (std::uint16_t a = 0; a < 6; ++a)
            for (std::uint16_t b = 0; b < 64; ++b) {
                const auto v = value({a, b}, 0, 0);
                if (!std::memcmp(p + l.gate, &v, 4)) return {a, b};
            }
        std::printf("FAILED: copy from a slot without an expert\n");
        std::exit(1);
    }
    void copy(const cache::Slot& to, const std::byte* from, const Layout& a, const Layout& b) override {
        CHECK(to.tier == cache::Tier::Vram && b.gate % 256 == 0 && b.up % 256 == 0 && b.down % 256 == 0);
        const Key key{to.size_class, to.index};
        for (const auto& [f, list] : uses) if (f > done) for (const auto& u : list) CHECK(u.slot != key);
        for (const auto& [f, list] : copies) for (const auto& c : list) CHECK(c.to != key);
        const auto e = owner(from, a);
        CHECK(holds(from, a, e));
        open.push_back({key, from, a, b, e});
    }
    Fence flush() override { copies[++issued] = std::move(open); open.clear(); return issued; }
    void reach(Fence f) {
        while (done < f) {
            ++done;
            for (const auto& c : copies[done]) {
                CHECK(holds(c.from, c.a, c.e));   // source intact until the fence
                auto& m = memory[c.to];
                m.resize(16384);
                std::memcpy(m.data() + c.b.gate, c.from + c.a.gate, c.a.gate_bytes);
                std::memcpy(m.data() + c.b.up, c.from + c.a.up, c.a.up_bytes);
                std::memcpy(m.data() + c.b.down, c.from + c.a.down, c.a.down_bytes);
            }
            copies.erase(done);
            for (const auto& u : uses[done]) CHECK(holds(memory.at(u.slot).data(), u.l, u.e));
            uses.erase(done);
            for (const auto& r : ram[done]) CHECK(holds(r.p, r.l, r.e));
            ram.erase(done);
        }
    }
    Fence completed() override {
        if (!frozen && done < issued && pick(3) == 0) reach(done + 1 + pick(static_cast<unsigned>(issued - done)));
        return done;
    }
    void wait(Fence f) override { CHECK(f <= issued); ++waits; reach(f); }
};

static mem::Config config(std::uint16_t tickets = 2) {
    mem::Config c;
    c.cache.layers = 6;
    c.cache.experts = 64;
    c.cache.max_open_tickets = tickets;
    c.cache.expert_bytes = {8192, 8192, 12288, 8192, 12288, 12288};
    c.cache.vram_bytes = 400 * 1024;
    c.cache.ram_bytes = 12288ull * (tickets * 96 + 80);
    c.cache.half_life_passes = 30;
    return c;
}
static std::vector<cache::Selection> choose(unsigned positions, unsigned focus) {
    std::vector<cache::Selection> s;
    for (unsigned p = 0; p < positions; ++p) {
        std::set<unsigned> set;
        while (set.size() < 6) set.insert((pick(4) ? pick(14) + focus : pick(64)) % 64);
        for (const auto e : set) s.push_back({static_cast<std::uint16_t>(e), static_cast<std::uint8_t>(p), 0.01f + static_cast<float>(pick(1000)) / 1000});
    }
    return s;
}

struct Totals { unsigned long long layers = 0, gpu = 0, ram = 0, skipped = 0, broken = 0; };

static void one_layer(mem::ExpertStore& store, Gpu& gpu, std::uint16_t layer, const std::vector<cache::Selection>& s, bool exact, Totals& t) {
    std::map<unsigned, unsigned> wanted, got;
    for (const auto& x : s) wanted[x.expert] |= 1u << x.position;
    static std::vector<cache::Tier> before(64), now(64);
    store.tiers(layer, before);
    store.begin(layer, s);
    std::vector<Gpu::Use> used;
    std::vector<Gpu::Host> used_ram;
    mem::Ready r;
    bool broken = false, seen_cpu = false;
    const bool stop_early = pick(200) == 0;
    try {
        while (store.next(r)) {
            const cache::ExpertId e{layer, r.expert};
            store.tiers(layer, now);
            CHECK(now[r.expert] == cache::Tier::Vram || (!r.on_gpu && now[r.expert] == cache::Tier::Ram));
            CHECK(before[r.expert] != cache::Tier::Vram || r.on_gpu);
            if (r.on_gpu) {
                CHECK(!seen_cpu);
                CHECK(holds(gpu.memory.at({r.slot.size_class, r.slot.index}).data(), r.layout, e));
                used.push_back({{r.slot.size_class, r.slot.index}, r.layout, e});
                ++t.gpu;
            } else {
                seen_cpu = true;
                CHECK(holds(r.data, r.layout, e));
                used_ram.push_back({r.data, r.layout, e});
                ++t.ram;
            }
            for (const auto& u : used_ram) CHECK(holds(u.p, u.l, u.e));   // stays intact while the layer is open
            CHECK((got[r.expert] & r.compute_mask) == 0);
            got[r.expert] |= r.compute_mask;
            if (stop_early) { broken = true; break; }
        }
    } catch (const std::runtime_error&) { broken = true; }
    for (const auto& k : store.skipped()) {
        CHECK(!exact);
        CHECK((got[k.expert] & k.skip_mask) == 0);
        got[k.expert] |= k.skip_mask;
        ++t.skipped;
    }
    if (!broken) CHECK(got == wanted);
    Fence f = 0;
    if (pick(8)) { f = gpu.flush(); gpu.uses[f] = used; gpu.ram[f] = used_ram; }
    if (broken) { store.abort(f); ++t.broken; } else store.end(f);
    ++t.layers;
}

static void random_run(unsigned seed, bool exact, std::uint16_t tickets, double errors, unsigned layers) {
    rng.seed(seed);
    Disk disk;
    Gpu gpu;
    Totals t;
    auto c = config(tickets);
    c.read_retries = seed % 3;
    if (!exact) c.cache.mode = cache::Mode::Approximate;
    if (seed % 5 == 4) c.cache.vram_bytes = 0;
    c.cache.policy = static_cast<cache::Policy>(seed % 4);
    c.background_bytes_per_layer = 64 * 1024;
    {
        mem::ExpertStore store(c, disk, gpu);
        disk.error_rate = errors;
        if (seed % 2) store.warm_up();
        for (unsigned i = 0; i < layers; ++i) {
            const auto layer = static_cast<std::uint16_t>(i % 6);
            one_layer(store, gpu, layer, choose(1 + pick(8), i / 3000 * 9 % 64), exact, t);
            if (pick(10)) store.background(static_cast<std::uint16_t>((layer + 1) % 6));
        }
        const auto s = store.cache_stats();
        const auto m = store.timing();
        std::printf("seed %u: layers %llu gpu %llu ram %llu skipped %llu aborted %llu | demand %llu prefetch %llu promoted %llu retries %llu failed %llu evicted from vram %llu raised %llu\n",
            seed, t.layers, t.gpu, t.ram, t.skipped, t.broken, static_cast<unsigned long long>(m.demand_reads),
            static_cast<unsigned long long>(m.prefetch_reads), static_cast<unsigned long long>(m.promotions),
            static_cast<unsigned long long>(m.retries), static_cast<unsigned long long>(m.failed),
            static_cast<unsigned long long>(s.evictions_vram), static_cast<unsigned long long>(disk.raised));
        CHECK(m.layers == layers);
    }
    CHECK(disk.jobs.empty());     // nothing in use after destruction
    for (const auto& [f, list] : gpu.copies) CHECK(list.empty());
}

template <class E, class F> static bool throws(F f) {
    try { f(); } catch (const E&) { return true; }
    return false;
}

static void directed() {
    rng.seed(5);
    const std::vector<cache::Selection> s{{50, 0, .5f}, {51, 0, .3f}, {52, 1, .2f}};
    mem::Ready r;
    const auto consume = [&](mem::ExpertStore& st) { int n = 0; while (st.next(r)) ++n; return n; };
    {   // wrong order leaves the store usable
        Disk d; Gpu g; mem::ExpertStore st(config(), d, g);
        CHECK(throws<std::logic_error>([&] { st.next(r); }));
        CHECK(throws<std::logic_error>([&] { st.end(0); }));
        CHECK(throws<std::logic_error>([&] { st.abort(0); }));
        st.begin(0, s);
        CHECK(throws<std::logic_error>([&] { st.begin(0, s); }));
        CHECK(consume(st) == 3);
        st.end(0);
    }
    {   // retries within the limit are invisible, past it the layer aborts and the next one works
        Disk d; Gpu g; auto c = config(); c.read_retries = 2;
        mem::ExpertStore st(c, d, g);
        d.fail[51] = 2;
        st.begin(0, s);
        CHECK(consume(st) == 3);
        st.end(0);
        d.fail[1051] = 3;
        st.begin(1, s);
        CHECK(throws<std::runtime_error>([&] { consume(st); }));
        st.abort(0);
        st.begin(1, s);
        CHECK(consume(st) == 3);
        st.end(0);
    }
    {   // no ticket left: begin waits for the oldest layer only
        Disk d; Gpu g; mem::ExpertStore st(config(2), d, g);
        g.frozen = true;
        Fence first = 0;
        for (int i = 0; i < 3; ++i) {
            st.begin(0, s);
            CHECK(g.waits == (i == 2 ? 1u : 0u));
            if (i == 2) CHECK(g.done == first);
            consume(st);
            const auto f = g.flush();
            if (i == 0) first = f;
            st.end(f);
        }
    }
    {   // next_would_block follows the disk
        Disk d; Gpu g; mem::ExpertStore st(config(), d, g);
        d.hold = true;
        st.begin(0, s);
        CHECK(st.next_would_block());
        CHECK(st.next(r));                 // blocks, then delivers
        d.hold = false;
        consume(st);
        CHECK(!st.next_would_block());
        st.end(0);
    }
    for (int cut : {0, 1, 40, 1 << 30}) {  // warm-up, stopped at various points
        Disk d; Gpu g; mem::ExpertStore st(config(), d, g);
        std::uint64_t last = 0, total = 0;
        int calls = 0;
        st.warm_up([&](std::uint64_t a, std::uint64_t b) { CHECK(a >= last && a <= b); last = a; total = b; return calls++ < cut; });
        if (cut == 1 << 30) CHECK(last == total);
        Totals t;
        for (int i = 0; i < 300; ++i) one_layer(st, g, static_cast<std::uint16_t>(i % 6), choose(4, 0), true, t);
        if (cut > 100) CHECK(t.gpu > 0);
    }
    {   // exception from the progress callback
        Disk d; Gpu g; mem::ExpertStore st(config(), d, g);
        CHECK(throws<int>([&] { int k = 0; st.warm_up([&](auto, auto) { if (++k == 20) throw 1; return true; }); }));
        Totals t;
        for (int i = 0; i < 300; ++i) one_layer(st, g, static_cast<std::uint16_t>(i % 6), choose(4, 0), true, t);
    }
    for (int i = 0; i < 200; ++i) {        // destruction at any moment, open layer included
        Disk d; Gpu g;
        {
            mem::ExpertStore st(config(), d, g);
            Totals t;
            const auto n = pick(30);
            for (unsigned k = 0; k < n; ++k) {
                one_layer(st, g, static_cast<std::uint16_t>(k % 6), choose(4, 0), true, t);
                st.background(static_cast<std::uint16_t>((k + 1) % 6));
            }
            if (pick(2)) { st.begin(static_cast<std::uint16_t>(n % 6), choose(8, 30)); if (pick(2)) st.next(r); }
        }
        CHECK(d.jobs.empty());
        for (const auto& [f, list] : g.copies) CHECK(list.empty());
    }
    std::printf("directed cases OK\n");
}

// Real numbers of layers and slots, no content work: own time per layer and allocations.
struct NullDisk final : mem::Disk {
    std::vector<std::pair<std::uint64_t, std::size_t>> q;
    NullDisk() { q.reserve(20000); }
    void read(std::uint64_t id, cache::ExpertId, std::byte*, std::size_t cap, mem::Urgency) override { q.push_back({id, cap}); }
    void set_urgency(std::uint64_t, mem::Urgency) override {}
    void cancel(std::uint64_t) override {}
    bool next(mem::Completion& o, std::uint32_t) override {
        if (q.empty()) return false;
        o.id = q.back().first;
        o.ok = true;
        o.layout = parts(q.back().second);
        o.layout.up = o.layout.gate_bytes;
        o.layout.down = o.layout.up + o.layout.up_bytes;
        q.pop_back();
        return true;
    }
    void wake() override {}
};
struct NullGpu final : mem::Gpu {
    Fence f = 0;
    void copy(const cache::Slot&, const std::byte*, const Layout&, const Layout&) override {}
    Fence flush() override { return ++f; }
    Fence completed() override { return f; }
    void wait(Fence) override {}
};
static void timing(cache::Policy policy, const char* name, unsigned hot) {
    NullDisk d;
    NullGpu g;
    mem::Config c;
    c.cache.layers = 40;
    c.cache.experts = 384;
    c.cache.expert_bytes.assign(40, 4096);
    c.cache.vram_bytes = 4096ull * 1500;
    c.cache.ram_bytes = 4096ull * 7500;
    c.cache.policy = policy;
    mem::ExpertStore st(c, d, g);
    st.warm_up();
    rng.seed(9);
    std::vector<std::vector<cache::Selection>> lists(4000);
    for (auto& l : lists)
        for (unsigned p = 0; p < 4; ++p) {
            std::set<unsigned> set;
            while (set.size() < 6) set.insert(pick(hot));
            for (const auto e : set) l.push_back({static_cast<std::uint16_t>(e), static_cast<std::uint8_t>(p), .2f});
        }
    mem::Ready r;
    const auto run = [&](unsigned from, unsigned to) {
        for (unsigned i = from; i < to; ++i) {
            st.begin(static_cast<std::uint16_t>(i % 40), lists[i % lists.size()]);
            while (st.next(r)) {}
            st.end(g.flush());
            st.background(static_cast<std::uint16_t>((i + 1) % 40));
        }
    };
    run(0, 20000);
    st.reset_stats();
    allocations = 0;
    counting = true;
    run(20000, 40000);
    counting = false;
    const auto t = st.timing();
    const auto s = st.cache_stats();
    std::printf("%s, %u experts in use: own time %.1f us per layer, %zu allocations in %llu layers, misses %.2f %%\n", name, hot,
                t.bookkeeping_ms * 1000 / static_cast<double>(t.layers), allocations, static_cast<unsigned long long>(t.layers),
                100.0 * static_cast<double>(s.misses) / static_cast<double>(s.selections));
}

int main() {
    directed();
    unsigned seed = 0;
    for (const bool exact : {true, false})
        for (const std::uint16_t tickets : {std::uint16_t{1}, std::uint16_t{2}, std::uint16_t{4}})
            for (const double errors : {0.0, 0.01, 0.2}) random_run(seed++, exact, tickets, errors, 12000);
    timing(cache::Policy::Adaptive, "adaptive", 100);
    timing(cache::Policy::Adaptive, "adaptive", 384);
    timing(cache::Policy::Predictive, "predictive", 100);
}
