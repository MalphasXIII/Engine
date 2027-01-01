#include "eng/model/transformer.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <stdexcept>
#include <string>
#include <thread>

#include "linear.h"

namespace eng::model {

namespace {

using Floats = std::vector<float>;

struct Matrix {
    std::vector<std::uint8_t> bytes;
    MatrixView view;
};

struct Layer {
    // hyper-connections: [0] around the attention, [1] around the feed-forward
    struct Mix {
        Matrix fn;
        Floats base, scale;
    } mix[2];
    Floats attn_norm, ffn_norm;

    Matrix q_a, q_b, kv, o_a, o_b;
    Floats q_norm, kv_norm, sink;

    Matrix comp_kv, comp_gate, index_k;  // KV sources; comp_gate only when the ratio is above 1
    Floats comp_norm, index_k_norm;
    Matrix index_q, index_weight;  // index sources

    Matrix engram_kv;
    Floats engram_gate;

    Matrix gate;
    Floats gate_bias;
    Matrix shared_gate, shared_up, shared_down;
};

}  // namespace

// ---- State ----------------------------------------------------------------------------------

void State::Ring::reset(std::int64_t cap, std::int64_t w) {
    capacity = cap;
    width = w;
    rows.assign(static_cast<std::size_t>(cap * w), 0.0f);
}

void State::truncate(std::int64_t size) {
    if (size == 0) longest_ = 0;
    if (size < min_size() || size > this->size())
        throw std::out_of_range("cannot truncate a state of " + std::to_string(this->size()) + " positions to " +
                                std::to_string(size) + " (minimum " + std::to_string(min_size()) + ")");
    // Rows of forgotten positions are overwritten before they can be read; compressed groups are cut by
    // the next pass, which knows the ratios.
    tokens_.resize(static_cast<std::size_t>(size));
}

// ---- Transformer ----------------------------------------------------------------------------

struct Transformer::Impl {
    // What the layers hand down during one pass.
    struct Pass {
        State& state;
        std::int64_t first;  // position of the first new token
        std::int64_t n;
        std::vector<std::vector<std::int32_t>> selection;   // per position, from the last index source
        std::vector<std::vector<std::uint8_t>> candidates;  // per position, blocks kept by the candidate source
    };

    const gguf::Model& model;
    Options opt;
    Config cfg;
    int n_layers;  // layers to run
    ThreadPool pool;
    Hooks hooks;
    Rope window_rope, compress_rope;
    Matrix embed, head;
    Floats out_norm;
    std::vector<Layer> layers;

    Impl(const gguf::Model& m, Options o)
        : model(m),
          opt(std::move(o)),
          cfg(Config::from_gguf(m)),
          n_layers(opt.layers > 0 ? std::min(opt.layers, cfg.n_layers) : cfg.n_layers),
          pool(opt.threads > 0 ? opt.threads : std::max(1u, std::thread::hardware_concurrency())),
          window_rope(cfg.rope_dim, cfg.rope_base, 0, 1, 0, 0),
          compress_rope(cfg.rope_dim, cfg.compress_rope_base, cfg.yarn_original_ctx, cfg.yarn_factor, cfg.yarn_beta_fast,
                        cfg.yarn_beta_slow) {
        if (!opt.files) opt.files = std::make_shared<CachedFileReader>(model);
        if (!opt.experts) opt.experts = std::make_shared<FileExpertProvider>(model, opt.files);
        if (!opt.engram && !opt.skip_engram && !cfg.engram.layers.empty() && cfg.engram.layers.front() < n_layers)
            opt.engram = std::make_shared<FileEngramProvider>(model, opt.files);
        embed = matrix("token_embd.weight", cfg.vocab, cfg.dim);
        for (int l = 0; l < n_layers; ++l) layers.push_back(load_layer(l));
        if (n_layers == cfg.n_layers) {
            out_norm = vector("output_norm.weight", cfg.dim);
            head = matrix("output.weight", cfg.vocab, cfg.dim);
        }
    }

    // ---- Loading ----

    Matrix matrix(const std::string& name, std::int64_t rows, std::int64_t cols) {
        const gguf::Tensor& t = model.at(name);
        std::int64_t count = 1;
        for (std::uint64_t d : t.dims) count *= static_cast<std::int64_t>(d);
        if (static_cast<std::int64_t>(t.dims[0]) != cols || count != rows * cols)
            throw gguf::Error(name + ": expected " + std::to_string(rows) + " rows of " + std::to_string(cols));
        Matrix m;
        m.bytes.resize(static_cast<std::size_t>(t.size));
        opt.files->read({t.file, t.offset, t.size, m.bytes.data()});
        m.view = {quant_type(t), m.bytes.data(), rows, cols};
        return m;
    }

    // `rows` for the one tensor that is stored as several.
    Floats vector(const std::string& name, std::int64_t size, std::int64_t rows = 1) {
        const Matrix m = matrix(name, rows, size / rows);
        Floats v(static_cast<std::size_t>(size));
        quant::decode_row(m.view.type, m.view.data, v.data(), size);
        return v;
    }

    Layer load_layer(int l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        const std::int64_t dim = cfg.dim, hd = cfg.head_dim, hc = cfg.hc, mixes = (2 + hc) * hc;
        Layer y;
        const char* around[2] = {"hc_attn_", "hc_ffn_"};
        for (int s = 0; s < 2; ++s) {
            y.mix[s].fn = matrix(p + around[s] + "fn.weight", mixes, hc * dim);
            y.mix[s].base = vector(p + around[s] + "base.weight", mixes);
            y.mix[s].scale = vector(p + around[s] + "scale.weight", 3);
        }
        y.attn_norm = vector(p + "attn_norm.weight", dim);
        y.ffn_norm = vector(p + "ffn_norm.weight", dim);

        y.q_a = matrix(p + "attn_q_a.weight", cfg.q_rank, dim);
        y.q_norm = vector(p + "attn_q_a_norm.weight", cfg.q_rank);
        y.q_b = matrix(p + "attn_q_b.weight", cfg.n_heads * hd, cfg.q_rank);
        y.kv = matrix(p + "attn_kv.weight", hd, dim);
        y.kv_norm = vector(p + "attn_kv_a_norm.weight", hd);
        y.sink = vector(p + "attn_sinks.weight", cfg.n_heads);
        y.o_a = matrix(p + "attn_output_a.weight", cfg.o_groups * cfg.o_rank, cfg.n_heads / cfg.o_groups * hd);
        y.o_b = matrix(p + "attn_output_b.weight", dim, cfg.o_groups * cfg.o_rank);

        if (cfg.is_kv_source(l)) {
            y.comp_kv = matrix(p + "attn_compressor_kv.weight", hd, dim);
            if (cfg.ratio[l] > 1) y.comp_gate = matrix(p + "attn_compressor_gate.weight", hd, dim);
            y.comp_norm = vector(p + "attn_compressor_norm.weight", hd);
            y.index_k = matrix(p + "indexer.attn_k.weight", cfg.index_head_dim, hd);
            y.index_k_norm = vector(p + "indexer.k_norm.weight", cfg.index_head_dim);
        }
        if (cfg.is_index_source(l)) {
            y.index_q = matrix(p + "indexer.attn_q_b.weight", cfg.index_heads * cfg.index_head_dim, cfg.q_rank);
            y.index_weight = matrix(p + "indexer.proj.weight", cfg.index_heads, dim);
        }
        if (cfg.engram_index(l) >= 0 && !opt.skip_engram) {
            y.engram_kv = matrix(p + "engram_kv.weight", (hc + 1) * dim, cfg.engram.columns() * cfg.engram.head_dim);
            y.engram_gate = vector(p + "engram_gate.weight", hc * dim, hc);
        }

        y.gate = matrix(p + "ffn_gate_inp.weight", cfg.n_experts, dim);
        // Text only: exp_probs_b_vl.bias, the routing bias of image tokens, is deliberately not used.
        y.gate_bias = vector(p + "exp_probs_b.bias", cfg.n_experts);
        y.shared_gate = matrix(p + "ffn_gate_shexp.weight", cfg.ffn_dim, dim);
        y.shared_up = matrix(p + "ffn_up_shexp.weight", cfg.ffn_dim, dim);
        y.shared_down = matrix(p + "ffn_down_shexp.weight", dim, cfg.ffn_dim);
        return y;
    }

    // ---- Helpers ----

    // One row of n values per position, transformed in parallel.
    void each(std::int64_t n, const std::function<void(std::int64_t)>& fn) {
        pool.run(n, 1, [&](std::int64_t begin, std::int64_t end) {
            for (std::int64_t i = begin; i < end; ++i) fn(i);
        });
    }

    Floats times(const MatrixView& w, const Floats& x) {
        const std::int64_t n = static_cast<std::int64_t>(x.size()) / w.cols;
        Floats y(static_cast<std::size_t>(n * w.rows));
        multiply(pool, w, x.data(), n, y.data());
        return y;
    }

    // The input a matrix shipped in fp8 or fp4 receives in the reference.
    Floats fp8_input(Floats x) const {
        if (opt.act_quant == ActQuant::Full) act_quant_fp8(x.data(), static_cast<int>(x.size()));
        return x;
    }
    bool quantise_cache() const { return opt.act_quant != ActQuant::Off; }

    void normalise(Floats& x, const Floats& weight) {
        const std::int64_t w = static_cast<std::int64_t>(weight.size());
        each(static_cast<std::int64_t>(x.size()) / w, [&](std::int64_t i) {
            rms_norm(&x[i * w], weight.data(), static_cast<int>(w), cfg.norm_eps, &x[i * w]);
        });
    }

    void emit(const char* name, int layer, std::int64_t first, std::initializer_list<std::int64_t> shape, const Floats& data) const {
        if (hooks.tensor) hooks.tensor({name, layer, first, shape, data.data()});
    }

    const Rope& rope(int l) const { return cfg.ratio[l] > 0 ? compress_rope : window_rope; }

    // ---- Attention ----

    // Rows [first - history, first + n) of one layer's sliding-window KV; the new ones enter the ring.
    Floats window_kv(Pass& p, int l, const Floats& input, std::int64_t history) {
        const std::int64_t hd = cfg.head_dim;
        Floats fresh = times(layers[l].kv.view, input);
        normalise(fresh, layers[l].kv_norm);
        each(p.n, [&](std::int64_t i) {
            rope(l).apply(&fresh[(i + 1) * hd - cfg.rope_dim], p.first + i);
            if (quantise_cache()) act_quant_fp8(&fresh[i * hd], cfg.head_dim);
        });
        emit("window_kv", l, p.first, {p.n, hd}, fresh);

        State::Ring& ring = p.state.window_[l];
        Floats all;
        all.reserve(static_cast<std::size_t>((history + p.n) * hd));
        for (std::int64_t pos = p.first - history; pos < p.first; ++pos) all.insert(all.end(), ring.at(pos), ring.at(pos) + hd);
        all.insert(all.end(), fresh.begin(), fresh.end());
        store(ring, fresh, p.first, p.n);
        return all;
    }

    static void store(State::Ring& ring, const Floats& rows, std::int64_t first, std::int64_t n) {
        for (std::int64_t i = std::max<std::int64_t>(n - ring.capacity, 0); i < n; ++i)
            std::copy_n(&rows[i * ring.width], ring.width, ring.at(first + i));
    }

    // Appends the groups completed by this pass to the compressed KV and to the index keys.
    void compress(Pass& p, int l, const Floats& x) {
        const Layer& y = layers[l];
        State::Compressed& c = p.state.compressed_[l];
        const std::int64_t hd = cfg.head_dim, kd = cfg.index_head_dim, ratio = cfg.ratio[l];
        const std::int64_t done = p.first / ratio, total = (p.first + p.n) / ratio;
        // Also drops groups left over from before a truncation.
        c.kv.resize(static_cast<std::size_t>(done * hd));
        c.index_k.resize(static_cast<std::size_t>(done * kd));

        const Floats value = times(y.comp_kv.view, x);
        Floats latent;
        if (ratio == 1) {
            latent = value;
        } else {
            const Floats score = times(y.comp_gate.view, x);
            // Members before this pass come from the rings, the others from the rows just computed.
            const auto row = [&](State::Ring& ring, const Floats& fresh, std::int64_t pos) {
                return pos < p.first ? ring.at(pos) : &fresh[(pos - p.first) * hd];
            };
            latent.resize(static_cast<std::size_t>((total - done) * hd));
            for (std::int64_t g = done; g < total; ++g) {
                for (std::int64_t d = 0; d < hd; ++d) {
                    // softmax over the members, separately for each element
                    double top = -INFINITY, sum = 0, pooled = 0;
                    for (std::int64_t m = 0; m < ratio; ++m) top = std::max<double>(top, row(c.raw_score, score, g * ratio + m)[d]);
                    for (std::int64_t m = 0; m < ratio; ++m) {
                        const double w = std::exp(row(c.raw_score, score, g * ratio + m)[d] - top);
                        sum += w;
                        pooled += w * row(c.raw_kv, value, g * ratio + m)[d];
                    }
                    latent[(g - done) * hd + d] = static_cast<float>(pooled / sum);
                }
            }
            store(c.raw_kv, value, p.first, p.n);
            store(c.raw_score, score, p.first, p.n);
        }
        if (total == done) return;
        normalise(latent, y.comp_norm);
        emit("compressed_latent", l, done * ratio, {total - done, hd}, latent);

        // The index keys come from the latent before rotation. A group takes the position of its first token.
        Floats key = times(y.index_k.view, latent);
        normalise(key, y.index_k_norm);
        each(total - done, [&](std::int64_t g) {
            const std::int64_t position = (done + g) * ratio;
            rope(l).apply(&key[(g + 1) * kd - cfg.rope_dim], position);
            rope(l).apply(&latent[(g + 1) * hd - cfg.rope_dim], position);
            if (quantise_cache()) {
                act_quant_fp4_pow2(&key[g * kd], cfg.index_head_dim);
                act_quant_fp4_e4m3(&latent[g * hd], cfg.head_dim);
            }
        });
        emit("compressed_kv", l, done * ratio, {total - done, hd}, latent);
        emit("index_k", l, done * ratio, {total - done, kd}, key);
        c.kv.insert(c.kv.end(), latent.begin(), latent.end());
        c.index_k.insert(c.index_k.end(), key.begin(), key.end());
    }

    // Chooses, for every position, the compressed groups to attend to.
    void select(Pass& p, int l, const Floats& x, const Floats& qr) {
        const Layer& y = layers[l];
        const Floats& keys = p.state.compressed_[cfg.kv_source[l]].index_k;
        const std::int64_t heads = cfg.index_heads, kd = cfg.index_head_dim, ratio = cfg.ratio[l];
        Floats q = times(y.index_q.view, fp8_input(qr));
        const Floats weight = times(y.index_weight.view, x);
        const double scale = 1.0 / std::sqrt(static_cast<double>(kd * heads));
        const bool two_level = cfg.candidate_source >= 0 && l > cfg.candidate_source;

        p.selection.assign(static_cast<std::size_t>(p.n), {});
        if (l == cfg.candidate_source) p.candidates.assign(static_cast<std::size_t>(p.n), {});
        each(p.n, [&](std::int64_t i) {
            for (std::int64_t h = 0; h < heads; ++h) {
                float* head_q = &q[(i * heads + h) * kd];
                rope(l).apply(head_q + kd - cfg.rope_dim, p.first + i);
                if (quantise_cache()) act_quant_fp4_pow2(head_q, cfg.index_head_dim);
            }
            // A group is visible once its last token is reached.
            const std::int64_t visible = (p.first + i + 1) / ratio;
            Floats score(static_cast<std::size_t>(visible), -INFINITY);
            for (std::int64_t g = 0; g < visible; ++g) {
                if (two_level && !p.candidates[i][g / cfg.candidate_block_size]) continue;
                double sum = 0;
                for (std::int64_t h = 0; h < heads; ++h)
                    sum += std::max(dot(&q[(i * heads + h) * kd], &keys[g * kd], kd), 0.0) * weight[i * heads + h];
                score[g] = static_cast<float>(sum * scale);
            }
            if (l == cfg.candidate_source) p.candidates[i] = select_blocks(score, cfg.candidate_blocks, cfg.candidate_block_size);
            p.selection[i] = select_top_k(score, cfg.index_top_k);
        });
        emit("index_q", l, p.first, {p.n, heads, kd}, q);
        if (hooks.selection)
            for (std::int64_t i = 0; i < p.n; ++i) hooks.selection({l, p.first + i, p.selection[i]});
    }

    Floats attention(Pass& p, int l, const Floats& x) {
        const Layer& y = layers[l];
        const std::int64_t heads = cfg.n_heads, hd = cfg.head_dim, rd = cfg.rope_dim;
        const Floats input = fp8_input(x);
        Floats qr = times(y.q_a.view, input);
        normalise(qr, y.q_norm);
        Floats q = times(y.q_b.view, fp8_input(qr));

        const std::int64_t history = std::min<std::int64_t>(p.first, cfg.window - 1);
        const Floats window = window_kv(p, l, input, history);
        const float* compressed = nullptr;
        if (cfg.ratio[l] > 0) {
            if (cfg.is_kv_source(l)) compress(p, l, x);
            if (cfg.is_index_source(l)) select(p, l, x, qr);
            compressed = p.state.compressed_[cfg.kv_source[l]].kv.data();
        }

        // Keys and values are the same rows, shared by all heads.
        const double scale = 1.0 / std::sqrt(static_cast<double>(hd));
        Floats o(q.size());
        pool.run(p.n * heads, 4, [&](std::int64_t begin, std::int64_t end) {
            std::vector<const float*> rows;
            std::vector<double> weight, sum(static_cast<std::size_t>(hd));
            for (std::int64_t job = begin; job < end; ++job) {
                const std::int64_t i = job / heads, h = job % heads, position = p.first + i;
                float* query = &q[job * hd];
                rope(l).apply(query + hd - rd, position);

                rows.clear();
                const std::int64_t last = history + i;  // row of this position in `window`
                for (std::int64_t r = std::max<std::int64_t>(last - cfg.window + 1, 0); r <= last; ++r) rows.push_back(&window[r * hd]);
                if (compressed)
                    for (std::int32_t g : p.selection[i]) rows.push_back(compressed + g * hd);

                weight.resize(rows.size());
                double top = y.sink[h];
                for (std::size_t r = 0; r < rows.size(); ++r) top = std::max(top, weight[r] = dot(query, rows[r], hd) * scale);
                double total = std::exp(y.sink[h] - top);  // the sink takes weight but adds no value
                std::fill(sum.begin(), sum.end(), 0.0);
                for (std::size_t r = 0; r < rows.size(); ++r) {
                    const double w = std::exp(weight[r] - top);
                    total += w;
                    for (std::int64_t d = 0; d < hd; ++d) sum[d] += w * rows[r][d];
                }
                float* out = &o[job * hd];
                for (std::int64_t d = 0; d < hd; ++d) out[d] = static_cast<float>(sum[d] / total);
                // The values carry the rotation of their own position; undo the query's.
                rope(l).apply(out + hd - rd, position, true);
            }
        });
        emit("attn_q", l, p.first, {p.n, heads, hd}, q);
        emit("attn_values", l, p.first, {p.n, heads, hd}, o);

        // Each group projects its own heads.
        o = fp8_input(std::move(o));
        const std::int64_t groups = cfg.o_groups, rank = cfg.o_rank, width = heads / groups * hd;
        const std::int64_t group_bytes = quant::row_bytes(y.o_a.view.type, width) * rank;
        Floats low(static_cast<std::size_t>(p.n * groups * rank)), part(static_cast<std::size_t>(p.n * width)),
            projected(static_cast<std::size_t>(p.n * rank));
        for (std::int64_t g = 0; g < groups; ++g) {
            for (std::int64_t i = 0; i < p.n; ++i) std::copy_n(&o[(i * groups + g) * width], width, &part[i * width]);
            multiply(pool, {y.o_a.view.type, y.o_a.view.data + g * group_bytes, rank, width}, part.data(), p.n, projected.data());
            for (std::int64_t i = 0; i < p.n; ++i) std::copy_n(&projected[i * rank], rank, &low[(i * groups + g) * rank]);
        }
        return times(y.o_b.view, fp8_input(std::move(low)));
    }

    // ---- Feed-forward ----

    // `position_weight` (one per row of x, or null) scales the hidden values before the last matrix.
    Floats feed_forward(const MatrixView& gate, const MatrixView& up, const MatrixView& down, const Floats& input,
                        const Floats* position_weight, float limit) {
        Floats g = times(gate, input);
        const Floats u = times(up, input);
        const std::int64_t width = gate.rows;
        each(static_cast<std::int64_t>(g.size()) / width, [&](std::int64_t i) {
            swiglu(&g[i * width], &u[i * width], static_cast<int>(width), limit, &g[i * width]);
            if (position_weight)
                for (std::int64_t d = 0; d < width; ++d) g[i * width + d] *= (*position_weight)[i];
        });
        return times(down, fp8_input(std::move(g)));
    }

    Floats moe(Pass& p, int l, const Floats& x) {
        const Layer& y = layers[l];
        const std::int64_t dim = cfg.dim, ffn = cfg.ffn_dim, experts = cfg.n_experts;
        const Floats logits = times(y.gate.view, x);
        emit("gate_logits", l, p.first, {p.n, experts}, logits);

        struct Use {
            std::int64_t row;
            float weight;
        };
        std::vector<std::int32_t> chosen;
        Floats applied;
        std::vector<std::vector<Use>> uses(static_cast<std::size_t>(experts));
        for (std::int64_t i = 0; i < p.n; ++i) {
            const Route r = route({&logits[i * experts], static_cast<std::size_t>(experts)}, y.gate_bias.data(), cfg.n_active, cfg.route_scale);
            for (std::size_t k = 0; k < r.experts.size(); ++k) uses[r.experts[k]].push_back({i, r.weights[k]});
            chosen.insert(chosen.end(), r.experts.begin(), r.experts.end());
            applied.insert(applied.end(), r.weights.begin(), r.weights.end());
        }
        if (hooks.routing) hooks.routing({l, p.first, p.n, cfg.n_active, chosen, applied});
        std::vector<std::int32_t> needed;
        for (std::int32_t e = 0; e < experts; ++e)
            if (!uses[e].empty()) needed.push_back(e);
        opt.experts->request(l, needed);

        const Floats input = fp8_input(x);
        // Ascending expert order for every position, whatever the batch.
        std::vector<double> sum(x.size(), 0.0);
        for (std::int32_t e : needed) {
            Floats rows, weights;
            for (const Use& u : uses[e]) {
                rows.insert(rows.end(), &input[u.row * dim], &input[u.row * dim] + dim);
                weights.push_back(u.weight);
            }
            const ExpertWeights w = opt.experts->get(l, e);
            const Floats out = feed_forward({w.gate.type, w.gate.data, ffn, dim}, {w.up.type, w.up.data, ffn, dim},
                                            {w.down.type, w.down.data, dim, ffn}, rows, &weights, cfg.clamp_expert[l]);
            for (std::size_t k = 0; k < uses[e].size(); ++k)
                for (std::int64_t d = 0; d < dim; ++d) sum[uses[e][k].row * dim + d] += out[k * dim + d];
        }
        const Floats shared =
            feed_forward(y.shared_gate.view, y.shared_up.view, y.shared_down.view, input, nullptr, cfg.clamp_shared[l]);
        emit("shared_expert", l, p.first, {p.n, dim}, shared);
        Floats out(x.size());
        for (std::size_t i = 0; i < out.size(); ++i) out[i] = static_cast<float>(sum[i] + shared[i]);
        return out;
    }

    // ---- Engram ----

    void add_engram(Pass& p, int l, Floats& stream) {
        const Layer& y = layers[l];
        const int e = cfg.engram_index(l), cols = cfg.engram.columns();
        std::vector<std::uint64_t> rows(static_cast<std::size_t>(p.n * cols));
        for (std::int64_t i = 0; i < p.n; ++i) engram_rows(cfg.engram, e, p.state.tokens_, p.first + i, &rows[i * cols]);
        Floats found(rows.size() * cfg.engram.head_dim);
        opt.engram->read(rows, found.data());
        emit("engram_rows", l, p.first, {p.n, cols, cfg.engram.head_dim}, found);

        const Floats kv = times(y.engram_kv.view, fp8_input(std::move(found)));
        const std::int64_t dim = cfg.dim, hc = cfg.hc;
        each(p.n, [&](std::int64_t i) {
            const float* key = &kv[i * (hc + 1) * dim];
            engram_apply(&stream[i * hc * dim], key, key + hc * dim, y.engram_gate.data(), cfg.hc, cfg.dim, cfg.norm_eps);
        });
        emit("engram_out", l, p.first, {p.n, hc, dim}, stream);
    }

    // ---- Pass ----

    // One sublayer between its hyper-connections. `pre` holds the collapse weights computed by the
    // previous sublayer and receives the ones this sublayer computes for the next.
    void sublayer(Pass& p, int l, int which, Floats& stream, Floats& pre) {
        const Layer& y = layers[l];
        const Layer::Mix& mix = y.mix[which];
        const std::int64_t dim = cfg.dim, hc = cfg.hc, count = (2 + hc) * hc;
        Floats mixes = times(mix.fn.view, stream);
        Floats next(pre.size()), post(pre.size()), comb(pre.size() * hc), x(static_cast<std::size_t>(p.n * dim));
        each(p.n, [&](std::int64_t i) {
            const float* s = &stream[i * hc * dim];
            const double scale = 1.0 / std::sqrt(dot(s, s, hc * dim) / static_cast<double>(hc * dim) + cfg.norm_eps);
            for (std::int64_t k = 0; k < count; ++k) mixes[i * count + k] = static_cast<float>(mixes[i * count + k] * scale);
            hc_coefficients(&mixes[i * count], mix.scale.data(), mix.base.data(), cfg.hc, cfg.sinkhorn_iters, cfg.hc_eps, &next[i * hc],
                            &post[i * hc], &comb[i * hc * hc]);
            hc_collapse(s, &pre[i * hc], cfg.hc, cfg.dim, &x[i * dim]);
        });
        normalise(x, which == 0 ? y.attn_norm : y.ffn_norm);
        const char* const names[2][4] = {{"attn_in", "attn_out", "hc_attn_pre", "hc_attn_comb"}, {"ffn_in", "ffn_out", "hc_ffn_pre", "hc_ffn_comb"}};
        emit(names[which][0], l, p.first, {p.n, dim}, x);
        const Floats out = which == 0 ? attention(p, l, x) : moe(p, l, x);
        emit(names[which][1], l, p.first, {p.n, dim}, out);
        emit(names[which][2], l, p.first, {p.n, hc}, next);
        emit(names[which][3], l, p.first, {p.n, hc, hc}, comb);
        each(p.n, [&](std::int64_t i) {
            hc_expand(&stream[i * hc * dim], &out[i * dim], &post[i * hc], &comb[i * hc * hc], cfg.hc, cfg.dim);
        });
        pre = std::move(next);
    }

    Output forward(State& state, std::span<const std::int32_t> tokens, Logits want, std::span<const int> capture) {
        const std::int64_t n = static_cast<std::int64_t>(tokens.size()), dim = cfg.dim, hc = cfg.hc;
        if (n == 0) throw std::invalid_argument("no token to process");
        for (std::int32_t t : tokens)
            if (t < 0 || t >= cfg.vocab) throw std::out_of_range("token " + std::to_string(t) + " is outside the vocabulary");
        if (state.window_.size() != static_cast<std::size_t>(cfg.n_layers))
            throw std::invalid_argument("this state was not made by new_state()");
        for (int l : capture)
            if (l < 0 || l >= n_layers) throw std::out_of_range("no layer " + std::to_string(l) + " to capture");

        Pass p{state, state.size(), n, {}, {}};
        state.tokens_.insert(state.tokens_.end(), tokens.begin(), tokens.end());
        state.longest_ = std::max(state.longest_, state.size());

        // Every copy starts as the token embedding; the first sublayer reads copy 0.
        Floats stream(static_cast<std::size_t>(n * hc * dim)), pre(static_cast<std::size_t>(n * hc), 0.0f);
        const std::int64_t row = quant::row_bytes(embed.view.type, dim);
        for (std::int64_t i = 0; i < n; ++i) {
            float* s = &stream[i * hc * dim];
            quant::decode_row(embed.view.type, embed.view.data + tokens[i] * row, s, dim);
            for (std::int64_t j = 1; j < hc; ++j) std::copy_n(s, dim, s + j * dim);
            pre[i * hc] = 1.0f;
        }

        Output result;
        result.captured.resize(capture.size());
        for (int l = 0; l < n_layers; ++l) {
            if (cfg.engram_index(l) >= 0 && !opt.skip_engram) add_engram(p, l, stream);
            emit("layer_in", l, p.first, {n, hc, dim}, stream);
            for (std::size_t k = 0; k < capture.size(); ++k) {
                if (capture[k] != l) continue;
                const Floats mean(static_cast<std::size_t>(hc), 1.0f / static_cast<float>(hc));
                result.captured[k].resize(static_cast<std::size_t>(n * dim));
                for (std::int64_t i = 0; i < n; ++i) hc_collapse(&stream[i * hc * dim], mean.data(), cfg.hc, cfg.dim, &result.captured[k][i * dim]);
            }
            sublayer(p, l, 0, stream, pre);
            sublayer(p, l, 1, stream, pre);
            emit("layer_out", l, p.first, {n, hc, dim}, stream);
        }
        if (n_layers < cfg.n_layers || want == Logits::None) return result;

        const std::int64_t from = want == Logits::All ? 0 : n - 1;
        Floats h(static_cast<std::size_t>((n - from) * dim));
        for (std::int64_t i = from; i < n; ++i) hc_collapse(&stream[i * hc * dim], &pre[i * hc], cfg.hc, cfg.dim, &h[(i - from) * dim]);
        normalise(h, out_norm);
        emit("final_norm", -1, p.first + from, {n - from, dim}, h);
        result.logits = times(head.view, h);
        return result;
    }
};

Transformer::Transformer(const gguf::Model& model, Options options) : impl_(std::make_unique<Impl>(model, std::move(options))) {}
Transformer::~Transformer() = default;
const Config& Transformer::config() const { return impl_->cfg; }
Hooks& Transformer::hooks() { return impl_->hooks; }

State Transformer::new_state() const {
    const Config& c = impl_->cfg;
    State s;
    s.window_.resize(static_cast<std::size_t>(c.n_layers));
    s.compressed_.resize(static_cast<std::size_t>(c.n_layers));
    for (int l = 0; l < impl_->n_layers; ++l) {
        s.window_[l].reset(c.window - 1 + State::kRewind, c.head_dim);
        if (c.is_kv_source(l) && c.ratio[l] > 1) {
            s.compressed_[l].raw_kv.reset(c.ratio[l] - 1 + State::kRewind, c.head_dim);
            s.compressed_[l].raw_score.reset(c.ratio[l] - 1 + State::kRewind, c.head_dim);
        }
    }
    return s;
}

Output Transformer::forward(State& state, std::span<const std::int32_t> tokens, Logits logits, std::span<const int> capture) {
    return impl_->forward(state, tokens, logits, capture);
}

}  // namespace eng::model
