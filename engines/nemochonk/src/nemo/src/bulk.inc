// Part of Fast::Impl: reading many tokens at once, layer after layer.
//
// A group of tokens goes through a layer together. The card reads it by slices; the tokens of the group are sorted by
// expert, so that an expert is read once for all of them. Three places compute experts: the card for those it holds,
// the card again for those copied over PCIe for the occasion, the most used of the others, and the processor for the
// rare ones. The room for all this is taken from the experts of the card, which come back at the end.

static constexpr u32 kSlice = 256, kArriving = 32, kWave = 8, kUnpacked = 16, kHiddenRows = 4096;
static constexpr u32 kAlphaRow = 64, kBetaRow = 128, kWeightRow = 64;   // small results, padded to whole tiles
static constexpr u32 kColumnsType = 103;
struct Want { u32 row; float weight; };                    // as in sum_rows.comp
struct Bulk {
    std::map<std::tuple<u32, u32, u32>, vk::Pipeline> product;   // positions, rows, what comes out
    std::map<u32, vk::Pipeline> unpack;
    vk::Pipeline panels, pick, sum, conv, delta, index_score;
    std::array<vk::Cmd, 64> cmds;
    std::array<vk::Ticket, 64> tickets{};
    std::size_t next = 0;
    std::array<vk::Cmd, kArriving / kWave> copies;
    std::array<vk::Ticket, kArriving / kWave> arrived{}, used{};
    vk::Buffer staging, to_card, from_card;
    u32 group = 0;
    // On the card.
    u64 streams = 0, shared = 0, routed = 0, latent = 0, rows = 0, features = 0, dense = 0, experts = 0, hidden = 0, picked = 0, arriving = 0;
    u64 x = 0, xh = 0, m[6] = {}, mixed = 0, inner = 0, y = 0, h = 0, r = 0, raised = 0;
    vk::Buffer* streams_page = nullptr, *arriving_page = nullptr, *mid_page = nullptr;
    // In to_card.
    u64 embeddings_at = 0, terms_at = 0, lists_at = 0, sums_at = 0, first_at = 0;
    std::unique_ptr<par::Pool> carriers;                   // copies to the staging memory while the others compute
    std::vector<block::Expert> workers;
    std::vector<std::vector<float>> partial;               // [worker][positions][768]
    std::vector<u32> lent;                                 // slots whose room is used
};
std::unique_ptr<Bulk> bulk;
Fast::BulkStats bulk_stats;

static int carriers_wanted() { const char* s = std::getenv("NEMO_CARRIERS"); return s ? std::atoi(s) : 3; }
// Past the caches: the staging memory is not cached, and nobody reads it here.
static void stream_copy(std::uint8_t* to, const std::uint8_t* from, u64 n) {
    u64 i = 0;
    for (; i + 32 <= n; i += 32) {
        if (i % 64 == 0) _mm_prefetch(reinterpret_cast<const char*>(from + i + 768), _MM_HINT_T0);
        _mm256_stream_si256(reinterpret_cast<__m256i*>(to + i), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(from + i)));
    }
    std::memcpy(to + i, from + i, n - i);
    _mm_sfence();
}
bool bulk_ready(u32 most) {
    if (bulk && bulk->group >= most) return true;
    if (dev->info().matrices.empty() || !columns::supported()) return false;
    for (const Layer& a : layers) if (a.moe && !a.columns) return false;
    if (!bulk) {
        bulk = std::make_unique<Bulk>();
        Bulk& b = *bulk;
        const auto make = [&](std::span<const u32> code, u32 push, const char* name, std::vector<std::pair<u32, u32>> k = {}) { return must(dev->pipeline({code, push, std::move(k), 64, name}), name); };
        for (const auto [p, rows_] : {std::pair{16u, 64u}, {32u, 64u}, {64u, 64u}, {128u, 64u}, {16u, 128u}, {32u, 128u}, {64u, 128u}})
            for (u32 out : {0u, 1u, 2u}) b.product.emplace(std::tuple{p, rows_, out}, make(spirv_product, 36, "product", {{1, p}, {2, rows_}, {3, out}, {4, 3}}));
        b.panels = make(spirv_to_panels, 20, "to_panels");
        for (u32 t : {0u, 8u, 39u, kColumnsType}) b.unpack.emplace(t, make(spirv_unpack, 28, "unpack", {{0, t}}));
        b.pick = make(spirv_pick_rows, 28, "pick_rows"), b.sum = make(spirv_sum_rows, 36, "sum_rows");
        b.conv = make(spirv_conv, 56, "conv", {{0, 0}}), b.delta = make(spirv_delta, 72, "delta", {{0, 1}, {1, kAlphaRow}, {2, kBetaRow}});
        b.index_score = make(spirv_index_score, 44, "index_score", {{0, kWeightRow}});
        for (auto& k : b.cmds) k = must(dev->cmd(0), "commands");
        for (auto& k : b.copies) k = must(dev->cmd(dev->transfer_queue()), "commands");
        b.staging = must(dev->buffer(kArriving * kExpert, vk::Memory::Upload, "experts to copy"), "experts to copy");
        b.carriers = std::make_unique<par::Pool>(par::Config{carriers_wanted()});
        b.workers.resize(static_cast<std::size_t>(pool->size())), b.partial.resize(b.workers.size());
    }
    Bulk& b = *bulk;
    b.group = most;
    const u64 g = most;
    u64 at = 0;
    const auto area = [&](u64 n) { const u64 a = at; at += (n + 255) & ~255ull; return a; };
    b.embeddings_at = area(g * kDim * 4), b.terms_at = area(g * kActive * sizeof(Want)), b.lists_at = area((g * kActive + 16 * kExperts) * 4 + kDim);
    b.sums_at = area(g * kLat * 4), b.first_at = area((g / kSlice + 2) * 4);
    b.to_card = must(dev->buffer(at, vk::Memory::Upload, "group to the card"), "group");
    b.from_card = must(dev->buffer(g * (kExperts + kLat) * 4, vk::Memory::Readback, "group from the card"), "group");
    for (auto& p : b.partial) p.assign(g * kLat, 0);
    return true;
}

// Takes the room of whole pages of experts. False: there are not enough of them.
bool borrow() {
    Bulk& b = *bulk;
    const u64 g = b.group, s = kSlice, page = per_page * kExpert;
    std::vector<std::tuple<u64*, u64, vk::Buffer**>> areas;
    const auto want = [&](u64& to, u64 bytes_, vk::Buffer** holder = nullptr) { areas.push_back({&to, (bytes_ + 255) & ~255ull, holder}); };
    want(b.arriving, kArriving * kExpert, &b.arriving_page);
    want(b.experts, u64{kUnpacked} * 2 * kLat * kFfn * 2);
    want(b.dense, 192ull << 20);
    want(b.streams, g * 3 * kDim * 4, &b.streams_page), want(b.shared, g * kDim * 4), want(b.routed, g * kLat * 4), want(b.latent, g * kLat * 2);
    want(b.rows, (g * kActive + 16 * kExperts) * kLat * 2), want(b.hidden, u64{kHiddenRows} * kFfn * 2), want(b.picked, u64{kHiddenRows} * kLat * 2);
    if (drafter) want(b.features, g * kSections * kDim * 4);
    // Everything a slice needs, in one buffer.
    static_assert(kSlice % 128 == 0);
    u64 mid = 0;
    std::vector<std::pair<u64*, u64>> inside;
    const auto part = [&](u64& to, u64 bytes_) { inside.push_back({&to, mid}), mid += (bytes_ + 255) & ~255ull; };
    part(b.x, s * kDim * 4), part(b.xh, s * kDim * 2), part(b.r, s * kDim * 4), part(b.y, s * kDim * 4), part(b.raised, s * kDim * 4), part(b.h, s * 12288 * 2);
    for (const auto [i, w] : {std::pair{0, 4096u}, {1, 9216u}, {2, 4608u}, {3, 1536u}, {4, 512u}, {5, 128u}}) part(b.m[i], s * w * 4);
    part(b.mixed, s * kConv * 4), part(b.inner, s * 4096 * 4);
    u64 middle = 0;
    want(middle, mid, &b.mid_page);
    std::sort(areas.begin(), areas.end(), [](const auto& p, const auto& q) { return std::get<1>(p) > std::get<1>(q); });
    std::vector<u64> filled;                               // of the last pages, from the end
    for (auto& [to, bytes_, holder] : areas) {
        std::size_t i = 0;
        while (i < filled.size() && filled[i] + bytes_ > page) ++i;
        if (i == filled.size()) filled.push_back(0);
        if (bytes_ > page || i >= expert_pages.size() || (i + 1 == expert_pages.size() && slots.size() % per_page)) return false;
        vk::Buffer& p = expert_pages[expert_pages.size() - 1 - i];
        *to = p.address() + filled[i], filled[i] += bytes_;
        if (holder) *holder = &p;
    }
    for (auto [to, off] : inside) *to = middle + off;
    for (u32 v = static_cast<u32>((expert_pages.size() - filled.size()) * per_page); v < slots.size(); ++v) {
        b.lent.push_back(v);
        if (where[owner[v]] == static_cast<std::int32_t>(v)) where[owner[v]] = -1;
    }
    return true;
}

// Gives the room back, to the experts the counter puts first.
void give_back() {
    Bulk& b = *bulk;
    if (last_sent.value) must(dev->wait(last_sent), "wait");
    const float unit = 1.0f / static_cast<float>(std::max<u32>(opt.window, 1));
    for (u32 e : candidates) score[e] = static_cast<float>(used[e]) * unit + prior[e];
    std::vector<u32> out;
    for (u32 e : candidates) if (where[e] < 0) out.push_back(e);
    std::partial_sort(out.begin(), out.begin() + static_cast<std::ptrdiff_t>(b.lent.size()), out.end(), [&](u32 p, u32 q) { return score[p] > score[q]; });
    for (std::size_t from = 0; from < b.lent.size(); from += kWave) {
        const std::size_t w = from / kWave % b.copies.size(), n = std::min<std::size_t>(kWave, b.lent.size() - from);
        if (b.arrived[w].value) must(dev->wait(b.arrived[w]), "wait");
        vk::Cmd& k = b.copies[w];
        must(k.begin(), "commands");
        pool->for_each(static_cast<std::int64_t>(n) * (kRowGroups + 1), [&](std::int64_t t, int) {
            const std::size_t i = static_cast<std::size_t>(t / (kRowGroups + 1));
            const std::int64_t g = t % (kRowGroups + 1);
            const u32 e = out[from + i];
            const Layer& a = layers[e / kExperts];
            auto* to = static_cast<std::uint8_t*>(b.staging.mapped()) + (w * kWave + i) * kExpert;
            if (g == kRowGroups) { std::memcpy(to, a.up_exps + (e % kExperts) * kUpBytes, kUpBytes); return; }
            alignas(64) thread_local std::uint8_t rows_[kGroupBytes];
            columns::to_rows(a.columns + (e % kExperts) * kUpBytes, g, rows_);
            std::memcpy(to + kUpBytes + static_cast<u64>(g) * kGroupBytes, rows_, kGroupBytes);
        });
        for (std::size_t i = 0; i < n; ++i) {
            const u32 v = b.lent[from + i];
            k.copy(b.staging, (w * kWave + i) * kExpert, expert_pages[v / per_page], v % per_page * kExpert, kExpert);
            owner[v] = out[from + i];
        }
        must(k.end(), "commands");
        b.arrived[w] = must(dev->submit(dev->transfer_queue(), k), "copy of experts");
    }
    for (auto& t : b.arrived) if (t.value) must(dev->wait(t), "wait"), t = {};
    for (u32 v : b.lent) where[owner[v]] = static_cast<std::int32_t>(v);
    b.lent.clear();
}

vk::Cmd& bulk_open() {
    Bulk& b = *bulk;
    const std::size_t f = b.next++ % b.cmds.size();
    if (b.tickets[f].value) must(dev->wait(b.tickets[f]), "wait");
    awake->tick();
    must(b.cmds[f].begin(), "commands");
    return b.cmds[f];
}
vk::Ticket bulk_send(vk::Cmd& k, std::span<const vk::Ticket> after = {}, u32 queue = 0) {
    k.barrier();
    must(k.end(), "commands");
    const vk::Ticket t = bulk->tickets[static_cast<std::size_t>(&k - bulk->cmds.data())] = must(dev->submit(queue, k, after), "submit");
    if (!queue) last_sent = t;
    return t;
}

static constexpr u32 tiles(u32 rows_) { return (rows_ + 63) / 64 * 64; }
void unpack(vk::Cmd& k, const gops::Matrix& w, u32 type, u64 to) {
    const struct { u64 w, o; u32 rows, cols, row_bytes; } p{w.address, to, w.rows, w.cols, static_cast<u32>(vk::wtype_row_bytes(type == kColumnsType ? vk::WType::MXFP4 : w.type, w.cols))};
    run(k, bulk->unpack.at(type), p, 28, (w.rows + 63) / 64, w.cols / 64);
}
// y [n][rows, padded to 64] = x [n][cols] W^T; w and x in F16, in panels, and y too when it is activated. Whole tiles of
// 16 positions are written.
enum Out : u32 { kFloats, kHalves, kActivated };
void product(vk::Cmd& k, u64 w, u32 rows_, u32 cols, u64 from, u32 n, u64 to, Out out) {
    const u32 high = tiles(rows_), size_ = out == kFloats ? 4 : 2, tall = high % 128 ? 64 : 128, most = tall == 128 ? 64 : 128;
    for (u32 at = 0; at < n;) {
        const u32 left = (n - at + 15) / 16 * 16, p = left >= most ? most : left >= 64 ? 64 : left >= 32 ? 32 : 16, count = left / p;
        const struct { u64 w, x, y; u32 rows, cols; float scale; } q{w, from + u64{at} * cols * 2, to + u64{at} * high * size_, high, cols, 1.0f};
        run(k, bulk->product.at({p, tall, out}), q, 36, high / tall, count);
        at += p * count;
    }
}
void to_halves(vk::Cmd& k, u64 from, u64 to, u32 width, u32 n) {
    const struct { u64 x, table; u32 first, width, count; } p{from, to, 0, width, n * width};
    run(k, kv_put, p, 28, (n * width / 4 + 63) / 64);
}
void to_panels(vk::Cmd& k, u64 from, u64 to, u32 width, u32 n) {
    const struct { u64 x, o; u32 width; } p{from, to, width};
    run(k, bulk->panels, p, 20, width / 8, (n + 15) / 16);
}
void bulk_read(vk::Cmd& k, u32 at, const float* w, u64 scale, u32 n, u64 to) {
    const struct { u64 s, w, o; float r[3], eps; } p{bulk->streams + u64{at} * 3 * kDim * 4, scale, to, {w[0], w[1], w[2]}, c.rms_eps};
    run(k, hc_read, p, 40, n);
    k.barrier();
}
void bulk_write(vk::Cmd& k, u32 at, const Mixer& w, u64 from, u32 n) {
    struct { u64 s, y; float mix[9], w[3]; } p{bulk->streams + u64{at} * 3 * kDim * 4, from, {}, {}};
    std::copy_n(w.mix, 9, p.mix), std::copy_n(w.write, 3, p.w);
    run(k, hc_write, p, 64, 12 * n);
    k.barrier();
}

// Matrices of a layer in F16, for all its slices.
struct Open {
    std::vector<std::pair<const gops::Matrix*, u64>> at;
    u64 end = 0;
    u64 of(const gops::Matrix& m_) const { for (const auto& [p, a] : at) if (p == &m_) return a; throw std::logic_error("matrix not unpacked"); }
};
void bulk_unpack(vk::Cmd& k, Open& o, std::initializer_list<const gops::Matrix*> list) {
    for (const gops::Matrix* w : list) {
        unpack(k, *w, static_cast<u32>(w->type), bulk->dense + o.end);
        o.at.push_back({w, bulk->dense + o.end}), o.end += u64{tiles(w->rows)} * w->cols * 2;
        if (o.end > 192ull << 20) throw std::logic_error("read: matrices of a layer too large");
    }
}
void bulk_mul(vk::Cmd& k, const Open& o, const gops::Matrix& w, u64 from, u32 n, u64 to, Out out = kFloats) { product(k, o.of(w), w.rows, w.cols, from, n, to, out); }

void bulk_recurrent(vk::Cmd& k, const Open& o, const Layer& a, u32 first, u32 n, u64 now_) {
    Bulk& b = *bulk;
    bulk_mul(k, o, a.q, b.xh, n, b.m[0]), bulk_mul(k, o, a.k, b.xh, n, b.m[1]), bulk_mul(k, o, a.v, b.xh, n, b.m[2]);
    bulk_mul(k, o, a.gate, b.xh, n, b.m[3]), bulk_mul(k, o, a.alpha, b.xh, n, b.m[4]), bulk_mul(k, o, a.beta, b.xh, n, b.m[5]);
    k.barrier();
    const struct { u64 q, k, v, taps, ring, o, first; } p{b.m[0], b.m[1], b.m[2], a.conv, a.ring, b.mixed, now_};
    run(k, b.conv, p, 56, kConv / 64, n);
    k.barrier();
    // The rows the next positions look back to.
    const u64 mid = b.mid_page->address(), ring = a.ring - state.address();
    for (u32 back_ = 1; back_ <= std::min(n, 3u); ++back_) {
        const u64 to = ring + u64{(first + n - back_) % kRing} * kConv * 4, row = n - back_;
        k.copy(*b.mid_page, b.m[0] - mid + row * 3072 * 4, state, to, 3072 * 4);
        k.copy(*b.mid_page, b.m[1] - mid + row * 9216 * 4, state, to + 3072 * 4, 9216 * 4);
        k.copy(*b.mid_page, b.m[2] - mid + row * 4608 * 4, state, to + 12288 * 4, 4608 * 4);
    }
    const struct { u64 mixed, alpha, beta, a, dt, state, o, first; u32 npos, slots; } q{b.mixed, b.m[4], b.m[5], a.a, a.dt, a.state, b.inner, now_, n, kSlots};
    run(k, b.delta, q, 72, kGroups, 4);
    k.barrier();
    const struct { u64 r, gate, scale, o; float eps; } s{b.inner, b.m[3], a.out_norm, b.mixed, c.rms_eps};
    run(k, ssm_out, s, 36, kGroups * n);
    k.barrier();
    to_panels(k, b.mixed, b.h, kInner, n);
    k.barrier();
    bulk_mul(k, o, a.o, b.h, n, b.y);
    k.barrier();
}

void bulk_attention(vk::Cmd& k, const Open& o, const Layer& a, u32 first, u32 n) {
    Bulk& b = *bulk;
    const bool choose = first + n > kTop;
    const auto layer_norm_ = [&](u64 from, u64 w, u64 bias_, u64 to, u32 width) {
        const struct { u64 x, w, b, o; u32 width; float eps; } p{from, w, bias_, to, width, c.norm_eps};
        run(k, layer_norm, p, 40, n);
    };
    if (choose) {
        layer_norm_(b.x, a.iq_w, a.iq_b, b.mixed, kDim);
        k.barrier();
        to_panels(k, b.mixed, b.h, kDim, n);
        k.barrier();
        bulk_mul(k, o, a.iq, b.h, n, b.m[4]), bulk_mul(k, o, a.iw, b.xh, n, b.m[5]);
    }
    bulk_mul(k, o, a.q, b.xh, n, b.m[0]), bulk_mul(k, o, a.k, b.xh, n, b.m[1]), bulk_mul(k, o, a.v, b.xh, n, b.m[2]), bulk_mul(k, o, a.ik, b.xh, n, b.m[3]);
    k.barrier();
    layer_norm_(b.m[3], a.ik_w, a.ik_b, b.mixed, kIndex);
    k.barrier();
    const auto put = [&](u64 from, u64 table, u32 width) {
        const struct { u64 x, t; u32 first, width, count; } p{from, table, first, width, n * width};
        run(k, kv_put, p, 28, (n * width / 4 + 63) / 64);
    };
    put(b.m[1], a.keys, kHead), put(b.m[2], a.values, kHead), put(b.mixed, a.index, kIndex);
    k.barrier();
    for (u32 at = 0; at < n; at += kMaxBatch) {            // a position only looks back, so the later ones do not matter
        const u32 m_ = std::min(kMaxBatch, n - at), f = first + at, seen = f + m_;
        u64 list = 0;
        if (seen > kTop) {
            const struct { u64 keys, q, w, o; u32 n, stride, first; } p{a.index, b.m[4] + u64{at} * 512 * 4, b.m[5] + u64{at} * kWeightRow * 4, sort_keys, seen, opt.context, f};
            run(k, b.index_score, p, 44, (seen + 63) / 64, m_);
            k.barrier();
            gattn::TopK::Call t;
            t.keys = sort_keys, t.n = seen, t.stride = opt.context, t.npos = m_, t.k = kTop, t.ids = ids, t.counts = counts, t.id_stride = kTop;
            top.record(k, t);
            list = ids;
        }
        const struct { u64 q, keys, ids, counts, o; u32 first; } p{b.m[0] + u64{at} * 4096 * 4, a.keys, list, counts, scores, f};
        run(k, attn_score, p, 44, (std::min(seen, kTop) + 63) / 64, m_ * kHeads);
        k.barrier();
        const struct { u64 s, values, ids, counts, o; u32 first; } q{scores, a.values, list, counts, b.inner + u64{at} * 4096 * 4, f};
        run(k, attn_sum, q, 44, m_ * kHeads);
        k.barrier();
    }
    to_panels(k, b.inner, b.h, 4096, n);
    k.barrier();
    bulk_mul(k, o, a.o, b.h, n, b.y);
    k.barrier();
}

void bulk_mixer(vk::Cmd& k, const Open& o, const Layer& a, u32 first, u32 at, u32 n) {
    Bulk& b = *bulk;
    k.tag(a.attention ? "attention" : "recurrent");
    bulk_read(k, at, a.attn.read, a.norm, n, b.x);
    if (const int s = section_of(static_cast<int>(&a - layers.data())); s >= 0) {
        if (drafts.raw) sum_streams(k, b.streams + u64{at} * 3 * kDim * 4, a.attn.read, n, b.features + u64{static_cast<u32>(s)} * kDim * 4, at, ~0u, kSections * kDim / 4);
        else bulk_features(k, static_cast<u32>(s), at, n);
    }
    to_panels(k, b.x, b.xh, kDim, n);
    k.barrier();
    if (a.attention) bulk_attention(k, o, a, first + at, n);
    else bulk_recurrent(k, o, a, first + at, n, b.to_card.address() + b.first_at + at / kSlice * 4);
    bulk_write(k, at, a.attn, b.y, n);
}
void bulk_features(vk::Cmd& k, u32 section, u32 at, u32 n) {
    Bulk& b = *bulk;
    const vk::Buffer& to = *page_of(b.features);
    for (u32 p = 0; p < n; ++p) k.copy(*b.mid_page, b.x - b.mid_page->address() + u64{p} * kDim * 4, to, b.features - to.address() + (u64{at + p} * kSections + section) * kDim * 4, kDim * 4);
}
const vk::Buffer* page_of(u64 address) const {
    for (const vk::Buffer& p : expert_pages) if (address >= p.address() && address < p.address() + p.size()) return &p;
    throw std::logic_error("not on the pages of the experts");
}
// The shared expert, or the network of a layer without experts, from the streams to `to`.
void bulk_network(vk::Cmd& k, const Open& o, const Layer& a, u32 at, u32 n, u64 to) {
    Bulk& b = *bulk;
    k.tag("shared expert");
    bulk_read(k, at, a.ffn.read, a.ffn_norm, n, b.x);
    to_panels(k, b.x, b.xh, kDim, n);
    k.barrier();
    bulk_mul(k, o, a.up, b.xh, n, b.h, kActivated);
    k.barrier();
    bulk_mul(k, o, a.down, b.h, n, b.mixed);               // whole tiles are written: not straight to `to`
    k.barrier();
    const vk::Buffer &from = *b.mid_page, &there = *page_of(to);
    k.copy(from, b.mixed - from.address(), there, to - there.address(), u64{n} * kDim * 4);
    k.barrier();
}

// The ten experts of each position and their weights.
void choose(const Layer& a, const float* logits, u32 n, std::uint16_t* chosen, float* weight) {
    pool->for_each((n + 31) / 32, [&](std::int64_t t, int) {
        for (u32 p = static_cast<u32>(t) * 32; p < std::min(n, static_cast<u32>(t + 1) * 32); ++p) {
            std::array<float, kExperts> prob, rank;
            for (u32 e = 0; e < kExperts; ++e) prob[e] = 1.0f / (1.0f + std::exp(-logits[p * kExperts + e])), rank[e] = prob[e] + a.bias[e];
            std::array<std::uint16_t, kExperts> order;
            std::iota(order.begin(), order.end(), std::uint16_t{0});
            std::partial_sort(order.begin(), order.begin() + kActive, order.end(), [&](std::uint16_t i, std::uint16_t j) { return rank[i] != rank[j] ? rank[i] > rank[j] : i < j; });
            float total = 0;
            for (u32 i = 0; i < kActive; ++i) total += prob[order[i]];
            for (u32 i = 0; i < kActive; ++i) chosen[p * kActive + i] = order[i], weight[p * kActive + i] = prob[order[i]] / total * c.route_scale;
        }
    });
}

struct Load { u32 expert = 0, first = 0, count = 0; u64 up = 0, down = 0; u32 down_type = 39; };   // first: its place in the lists
// Experts of the card, `up` and `down` being where their matrices are. row: where their first result goes.
void bulk_experts(vk::Cmd& k, std::span<const Load> list, u32& row, std::span<Want> terms, std::span<const u32> uses) {
    Bulk& b = *bulk;
    auto* picks = reinterpret_cast<u32*>(static_cast<char*>(b.to_card.mapped()) + b.lists_at);
    for (std::size_t from = 0; from < list.size();) {
        std::size_t to = from;
        u32 rows_ = 0;
        const u32 begin = row;
        while (to < list.size() && to - from < kUnpacked && rows_ + (list[to].count + 15) / 16 * 16 <= kHiddenRows) rows_ += (list[to].count + 15) / 16 * 16, ++to;
        const auto matrix_at = [&](std::size_t i, u32 half) { return b.experts + (2 * i + half) * u64{kLat} * kFfn * 2; };
        std::vector<u32> place;
        for (std::size_t i = from; i < to; ++i) {
            const Load& v = list[i];
            unpack(k, {v.up, vk::WType::MXFP4, kFfn, kLat}, 39, matrix_at(i - from, 0));
            unpack(k, {v.down, vk::WType::MXFP4, kLat, kFfn}, v.down_type, matrix_at(i - from, 1));
            place.push_back(row - begin);
            for (u32 u_ = 0; u_ < (v.count + 15) / 16 * 16; ++u_) {
                const u32 use = uses[v.first + std::min(u_, v.count - 1)];
                picks[row + u_] = use / kActive;
                if (u_ < v.count) terms[use].row = row + u_;
            }
            row += (v.count + 15) / 16 * 16;
        }
        const struct { u64 x, list, o; u32 width; } p{b.latent, b.to_card.address() + b.lists_at + u64{begin} * 4, b.picked, kLat};
        run(k, b.pick, p, 28, rows_ / 2);
        k.barrier();
        for (std::size_t i = from; i < to; ++i) product(k, matrix_at(i - from, 0), kFfn, kLat, b.picked + u64{place[i - from]} * kLat * 2, list[i].count, b.hidden + u64{place[i - from]} * kFfn * 2, kActivated);
        k.barrier();
        for (std::size_t i = from; i < to; ++i) product(k, matrix_at(i - from, 1), kLat, kFfn, b.hidden + u64{place[i - from]} * kFfn * 2, list[i].count, b.rows + u64{begin + place[i - from]} * kLat * 2, kHalves);
        k.barrier();
        from = to;
    }
}

// Costs of an expert that is not on the card, in ms: copied, or computed by the processor for `uses` positions.
static float copy_cost() { static const char* s = std::getenv("NEMO_COPY"); return s ? static_cast<float>(std::atof(s)) : 0.8f; }
static float xeon_cost(u32 uses) { return 0.08f + 0.032f * static_cast<float>(uses); }

void bulk_group(std::span<const std::int32_t> tokens, bool for_drafter, const std::function<bool()>& stop) {
    Bulk& b = *bulk;
    const u32 n = static_cast<u32>(tokens.size()), first = size;
    auto* up_ = static_cast<char*>(b.to_card.mapped());
    const u64 card_ = b.to_card.address();
    pool->for_each((n + 63) / 64, [&](std::int64_t t, int) {
        const u32 at = static_cast<u32>(t) * 64, m_ = std::min(64u, n - at);
        embedding(tokens.subspan(at, m_), reinterpret_cast<float*>(up_ + b.embeddings_at) + u64{at} * kDim);
    });
    for (u32 at = 0; at < n; at += kSlice) { const u32 v = first + at; std::memcpy(up_ + b.first_at + at / kSlice * 4, &v, 4); }
    const auto slices = [&](auto&& f) { for (u32 at = 0; at < n; at += kSlice) f(at, std::min(kSlice, n - at)); };

    std::vector<std::uint16_t> chosen(std::size_t{n} * kActive);
    std::vector<float> weight(std::size_t{n} * kActive);
    std::vector<u32> uses(std::size_t{n} * kActive);
    const std::size_t remembered = std::min<std::size_t>(n, std::max<u32>(opt.window, 1));
    std::vector<Uses> kept_uses(remembered);

    // Layers without experts, from one with experts to the next.
    const auto plain = [&](int from, int to) {
        for (int l = from; l < to; ++l) {
            const Layer& a = layers[static_cast<std::size_t>(l)];
            vk::Cmd& k = bulk_open();
            Open o;
            unpack_layer(k, o, a);
            slices([&](u32 at, u32 m_) { bulk_mixer(k, o, a, first, at, m_); });
            bulk_send(k);
            if (!a.dense) continue;
            vk::Cmd& f = bulk_open();
            Open d;
            bulk_unpack(f, d, {&a.up, &a.down});
            f.barrier();
            slices([&](u32 at, u32 m_) { bulk_network(f, d, a, at, m_, b.shared + u64{at} * kDim * 4), bulk_write(f, at, a.ffn, b.shared + u64{at} * kDim * 4, m_); });
            bulk_send(f);
        }
    };
    {
        vk::Cmd& k = bulk_open();
        element(k, kCopies, card_ + b.embeddings_at, 0, b.streams, n * 3 * kDim, kDim);
        bulk_send(k);
    }
    plain(0, chosen_layers.empty() ? c.n_layers : chosen_layers[0]);
    for (std::size_t i = 0; i < chosen_layers.size(); ++i) {
        const int l = chosen_layers[i];
        const Layer& a = layers[static_cast<std::size_t>(l)];
        if (stop && stop()) throw Stopped{};
        // The router and what the experts read.
        vk::Ticket routed_;
        {
            vk::Cmd& k = bulk_open();
            k.tag("router");
            Open o;
            bulk_unpack(k, o, {&a.router, &a.lat_down});
            k.barrier();
            slices([&](u32 at, u32 m_) {
                bulk_read(k, at, a.moe_read, a.pre_norm, m_, b.r);
                to_panels(k, b.r, b.xh, kDim, m_);
                k.barrier();
                bulk_mul(k, o, a.router, b.xh, m_, b.m[0]), bulk_mul(k, o, a.lat_down, b.xh, m_, b.m[1]);
                k.barrier();
                const u64 mid = b.mid_page->address();
                k.copy(*b.mid_page, b.m[0] - mid, b.from_card, u64{at} * kExperts * 4, u64{m_} * kExperts * 4);
                k.copy(*b.mid_page, b.m[1] - mid, b.from_card, u64{b.group} * kExperts * 4 + u64{at} * kLat * 4, u64{m_} * kLat * 4);
                to_halves(k, b.m[1], b.latent + u64{at} * kLat * 2, kLat, m_);
                k.barrier();
            });
            routed_ = bulk_send(k);
        }
        // The rest of the layer does not depend on the experts: the card does both at once, from two queues, and what one
        // leaves idle at its barriers serves the other.
        static const u32 other = std::getenv("NEMO_BOTH") ? 1 : 0;
        vk::Ticket experts_{};
        std::vector<std::function<void()>> pieces;
        std::size_t sent = 0;
        Open mix, net;
        slices([&](u32 at, u32 m_) {
            pieces.push_back([&, at, m_] {
                vk::Cmd& k = bulk_open();
                if (!at) unpack_layer(k, mix, a);
                bulk_mixer(k, mix, a, first, at, m_);
                bulk_send(k);
            });
        });
        slices([&](u32 at, u32 m_) {
            pieces.push_back([&, at, m_] {
                vk::Cmd& k = bulk_open();
                if (!at) bulk_unpack(k, net, {&a.up, &a.down}), k.barrier();
                bulk_network(k, net, a, at, m_, b.shared + u64{at} * kDim * 4);
                bulk_send(k);
            });
        });
        const auto send_to = [&](std::size_t n_) { while (sent < std::min(n_, pieces.size())) pieces[sent++](); };
        send_to(pieces.size());
        auto t0 = Clock::now();
        must(dev->wait(routed_), "wait");
        bulk_stats.wait_card += ms(t0), t0 = Clock::now();
        const float* logits = static_cast<const float*>(b.from_card.mapped());
        const float* latents = logits + u64{b.group} * kExperts;
        choose(a, logits, n, chosen.data(), weight.data());
        if (watch) for (u32 at = 0; at < n; at += kMaxBatch) { const u32 m_ = std::min(kMaxBatch, n - at); watch(l, m_, std::span(chosen).subspan(std::size_t{at} * kActive, std::size_t{m_} * kActive)); }
        for (std::size_t p = 0; p < remembered; ++p) for (u32 j = 0; j < kActive; ++j) kept_uses[p].push_back(static_cast<u32>(l) * kExperts + chosen[(n - remembered + p) * kActive + j]);
        // The uses of each expert side by side.
        std::array<u32, kExperts + 1> start_{};
        for (std::uint16_t e : chosen) ++start_[e + 1u];
        for (u32 e = 0; e < kExperts; ++e) start_[e + 1] += start_[e];
        {
            std::array<u32, kExperts> at;
            std::copy_n(start_.begin(), kExperts, at.begin());
            for (u32 u_ = 0; u_ < chosen.size(); ++u_) uses[at[chosen[u_]]++] = u_;
        }
        auto* terms = reinterpret_cast<Want*>(up_ + b.terms_at);
        std::vector<Want> term(chosen.size());
        for (std::size_t u_ = 0; u_ < chosen.size(); ++u_) term[u_] = {~0u, weight[u_]};
        std::vector<Load> here, away;
        for (u32 e = 0; e < kExperts; ++e) {
            const u32 count = start_[e + 1] - start_[e];
            if (!count) continue;
            Load v;
            v.expert = e, v.first = start_[e], v.count = count;
            if (const std::int32_t s = where[static_cast<std::size_t>(l) * kExperts + e]; s >= 0) v.up = slots[static_cast<std::size_t>(s)], v.down = v.up + kUpBytes, here.push_back(v), bulk_stats.card += count;
            else away.push_back(v);
        }
        // The most used of the others are copied, as long as the copies end before the processor would.
        std::stable_sort(away.begin(), away.end(), [](const Load& p, const Load& q) { return p.count > q.count; });
        float left = 0, best = 0;
        for (const Load& v : away) left += xeon_cost(v.count);
        best = left;
        std::size_t copied = 0;
        for (std::size_t j = 0; j < away.size(); ++j) {
            left -= xeon_cost(away[j].count);
            if (const float t = std::max(left, static_cast<float>(j + 1) * copy_cost()); t < best) best = t, copied = j + 1;
        }
        const std::span<const Load> by_card(away.data(), copied), by_xeon(away.data() + copied, away.size() - copied);
        bulk_stats.route += ms(t0), t0 = Clock::now();

        const auto task = [&](std::int64_t t, int w) {
            const Load& v = by_xeon[static_cast<std::size_t>(t)];
            thread_local std::vector<block::Use> list;
            list.clear();
            float* sums_ = b.partial[static_cast<std::size_t>(w)].data();
            for (u32 j = 0; j < v.count; ++j) { const u32 u_ = uses[v.first + j], p = u_ / kActive; list.push_back({latents + u64{p} * kLat, weight[u_], sums_ + u64{p} * kLat}); }
            b.workers[static_cast<std::size_t>(w)].run(a.up_exps + v.expert * kUpBytes, a.columns + v.expert * kUpBytes, list.data(), static_cast<int>(list.size()));
        };
        if (!by_xeon.empty()) pool->start(static_cast<std::int64_t>(by_xeon.size()), [](void* f, std::int64_t t, int w) { (*static_cast<decltype(&task)>(f))(t, w); }, const_cast<void*>(static_cast<const void*>(&task)));
        for (const Load& v : by_xeon) bulk_stats.processor += v.count;
        for (const Load& v : by_card) bulk_stats.copied += v.count;
        bulk_stats.copies += copied;
        u32 row = 0;
        for (std::size_t from = 0; from < here.size(); from += kUnpacked)
            pieces.push_back([&, from] {
                vk::Cmd& k = bulk_open();
                k.tag("experts");
                bulk_experts(k, std::span(here).subspan(from, std::min<std::size_t>(kUnpacked, here.size() - from)), row, term, uses);
                experts_ = bulk_send(k, {&routed_, 1}, other);
            });
        const std::size_t before_ = sent, waves = (copied + kWave - 1) / kWave;
        const auto t1 = Clock::now();
        for (std::size_t from = 0; from < copied; from += kWave) {
            const std::size_t w = from / kWave % b.copies.size(), m_ = std::min<std::size_t>(kWave, copied - from);
            send_to(before_ + ((pieces.size() - before_) * (from / kWave + 1) + waves - 1) / waves);
            const auto t3 = Clock::now();
            if (b.used[w].value) must(dev->wait(b.used[w]), "wait");
            bulk_stats.wait_slot += ms(t3);
            vk::Cmd& k = b.copies[w];
            must(k.begin(), "commands");
            std::vector<Load> wave;
            for (std::size_t j = 0; j < m_; ++j) {
                Load v = by_card[from + j];
                const u64 off = (w * kWave + j) * kExpert;
                v.up = b.arriving + off, v.down = v.up + kUpBytes, v.down_type = kColumnsType;
                wave.push_back(v);
            }
            const auto t4 = Clock::now();
            constexpr u64 kPart = kUpBytes / 4;
            b.carriers->for_each(static_cast<std::int64_t>(m_) * 8, [&](std::int64_t t, int) {
                const u32 e = wave[static_cast<std::size_t>(t / 8)].expert;
                const u64 half = static_cast<u64>(t) % 8 / 4, off = static_cast<u64>(t) % 4 * kPart;
                stream_copy(static_cast<std::uint8_t*>(b.staging.mapped()) + (w * kWave + static_cast<u64>(t / 8)) * kExpert + half * kUpBytes + off, (half ? a.columns : a.up_exps) + e * kUpBytes + off, kPart);
            });
            bulk_stats.carry += ms(t4);
            k.tag("copy experts"), k.note(0, 0, m_ * kExpert);
            k.copy(b.staging, w * kWave * kExpert, *b.arriving_page, b.arriving - b.arriving_page->address() + w * kWave * kExpert, m_ * kExpert);
            must(k.end(), "commands");
            b.arrived[w] = must(dev->submit(dev->transfer_queue(), k), "copy of experts");
            vk::Cmd& e = bulk_open();
            e.tag("experts");
            bulk_experts(e, wave, row, term, uses);
            const vk::Ticket needs[2] = {b.arrived[w], routed_};
            experts_ = b.used[w] = bulk_send(e, needs, other);
        }
        send_to(pieces.size());
        bulk_stats.stage += ms(t1);
        const auto t2 = Clock::now();
        if (!by_xeon.empty()) pool->finish();
        bulk_stats.wait_xeon += ms(t2), bulk_stats.xeon += ms(t0);
        auto* sums_ = reinterpret_cast<float*>(up_ + b.sums_at);
        pool->for_each((n + 63) / 64, [&](std::int64_t t, int) {   // and the partial sums are cleared for the next layer
            const u64 at = static_cast<u64>(t) * 64 * kLat, end = std::min<u64>(at + 64 * kLat, u64{n} * kLat);
            std::array<float, 64 * kLat> total{};
            for (auto& p : b.partial) { for (u64 j = at; j < end; ++j) total[j - at] += p[j]; std::fill(p.begin() + static_cast<std::ptrdiff_t>(at), p.begin() + static_cast<std::ptrdiff_t>(end), 0.0f); }
            std::memcpy(sums_ + at, total.data(), (end - at) * 4);
        });
        std::memcpy(terms, term.data(), term.size() * sizeof(Want));
        {
            vk::Cmd& k = bulk_open();
            k.tag("gather");
            Open o;
            bulk_unpack(k, o, {&a.lat_up});
            const struct { u64 terms, rows, more, o; u32 width; } p{card_ + b.terms_at, b.rows, by_xeon.empty() ? 0 : card_ + b.sums_at, b.routed, kLat};
            run(k, b.sum, p, 36, kLat / 128, n);
            k.barrier();
            slices([&](u32 at, u32 m_) {
                const u64 from = b.routed + u64{at} * kLat * 4;
                for (u32 q = 0; q < m_; q += 64) norm(k, from + u64{q} * kLat * 4, a.routed_norm, kLat, std::min(64u, m_ - q), from + u64{q} * kLat * 4, false);
                k.barrier();
                to_panels(k, from, b.xh, kLat, m_);
                k.barrier();
                bulk_mul(k, o, a.lat_up, b.xh, m_, b.raised);
                k.barrier();
                element(k, kAdd, b.shared + u64{at} * kDim * 4, b.raised, b.y, m_ * kDim, 0);
                k.barrier();
                bulk_write(k, at, a.ffn, b.y, m_);
            });
            bulk_send(k, {&experts_, experts_.value ? 1u : 0u});
        }
        plain(l + 1, i + 1 < chosen_layers.size() ? chosen_layers[i + 1] : c.n_layers);
        ++bulk_stats.layers;
    }
    {
        vk::Cmd& k = bulk_open();
        slices([&](u32 at, u32 m_) {
            bulk_read(k, at, head_read, out_norm, m_, b.x);
            if (drafter && keeps_final()) bulk_features(k, kFinal, at, m_);
            if (at + kSlice >= n && keeps_final())                        // the last rows, for hidden() and the draft layer
                for (u32 p = m_ - std::min(m_, kMaxBatch); p < m_; ++p) k.copy(*b.mid_page, b.x - b.mid_page->address() + u64{p} * kDim * 4, taps, tap(kFinal, first + at + p), kDim * 4);
            k.barrier();
        });
        bulk_send(k);
    }
    if (drafter) {
        if (for_drafter) {
            if (drafted < first) throw std::logic_error("read: the drafter is late");
            for (u32 at = 0; at < n;) {                    // a frame of the product runner holds a limited number of products
                vk::Cmd& k = open();
                k.tag("dflash");
                for (int turn = 0; turn < 4 && at < n; ++turn) {
                    const u32 m_ = std::min(DFlash::kReads, n - at);
                    drafter->read(k, b.features + u64{at} * kSections * kDim * 4, first + at, m_);
                    at += m_;
                }
                send(k);
            }
        }
        drafted = first + n;
    }
    size = first + n, last_batch = 0;
    for (Uses& u_ : kept_uses) {
        for (u32 e : u_) ++used[e];
        recent.push_back(std::move(u_));
        while (recent.size() > opt.window) { for (u32 e : recent.front()) --used[e]; recent.pop_front(); }
    }
}
void unpack_layer(vk::Cmd& k, Open& o, const Layer& a) {
    if (a.attention) bulk_unpack(k, o, {&a.q, &a.k, &a.v, &a.o, &a.ik, &a.iq, &a.iw});
    else bulk_unpack(k, o, {&a.q, &a.k, &a.v, &a.gate, &a.alpha, &a.beta, &a.o});
    k.barrier();
}
struct Stopped {};

bool read_many(std::span<const std::int32_t> tokens, u32 most, const std::function<bool()>& stop) {
    most = std::clamp(most / kSlice * kSlice, kSlice, 4096u);
    if (tokens.empty()) return true;
    if (size + tokens.size() > opt.context) throw std::length_error("the context is full");
    if (!bulk_ready(most)) return false;
    const auto t0 = Clock::now();
    if (opt.moves && opt.window) rebalance();              // counts the last pass
    while (!moving.empty()) { if (!carry()) _mm_pause(); settle(); }   // nothing arrives in the room borrowed
    if (drafter && drafted < size) { vk::Cmd& d = open(); catch_up(d); send(d); }
    if (last_sent.value) must(dev->wait(last_sent), "wait");
    if (!borrow()) return false;
    bool stopped = false;
    const u32 end = size + static_cast<u32>(tokens.size());
    try {
        for (std::size_t at = 0; at < tokens.size(); at += most) {
            const std::size_t n = std::min<std::size_t>(most, tokens.size() - at);
            bulk_group(tokens.subspan(at, n), size + n + 2112 > end, stop);
        }
    } catch (const Stopped&) { stopped = true; }
    if (last_sent.value) must(dev->wait(last_sent), "wait");
    give_back();
    last_pass.clear();
    if (stopped) size = drafted = last_batch = 0;
    bulk_stats.total += ms(t0), bulk_stats.tokens += tokens.size();
    return true;
}
