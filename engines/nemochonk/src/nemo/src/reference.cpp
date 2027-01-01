#include "eng/nemo/reference.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <string>
#include <thread>

#include "eng/model/sources.h"
#include "linear.h"

namespace eng::nemo {
namespace {

using Floats = std::vector<float>;

void rms_norm(const float* x, const float* w, int n, float eps, float* out) {
    double s = 0;
    for (int i = 0; i < n; ++i) s += double{x[i]} * x[i];
    const double k = 1.0 / std::sqrt(s / n + eps);
    for (int i = 0; i < n; ++i) out[i] = static_cast<float>(x[i] * k * (w ? w[i] : 1.0f));
}
void layer_norm(const float* x, const float* w, const float* b, int n, float eps, float* out) {
    double mean = 0, var = 0;
    for (int i = 0; i < n; ++i) mean += x[i];
    mean /= n;
    for (int i = 0; i < n; ++i) var += (x[i] - mean) * (x[i] - mean);
    const double k = 1.0 / std::sqrt(var / n + eps);
    for (int i = 0; i < n; ++i) out[i] = static_cast<float>((x[i] - mean) * k * w[i] + b[i]);
}
void l2_norm(float* x, int n) {
    double s = 0;
    for (int i = 0; i < n; ++i) s += double{x[i]} * x[i];
    const double k = 1.0 / std::max(std::sqrt(s), 1e-6);
    for (int i = 0; i < n; ++i) x[i] = static_cast<float>(x[i] * k);
}
double sigmoid(double x) { return 1.0 / (1.0 + std::exp(-x)); }
double softplus(double x) { return x > 30 ? x : std::log1p(std::exp(x)); }
float silu(float x) { return static_cast<float>(x * sigmoid(x)); }
// Squared ReLU with a soft ceiling at 16.
void activate(Floats& x) {
    for (float& v : x) { const double u = v > 0 ? 16.0 * std::tanh(v / 16.0) : 0.0; v = static_cast<float>(u * u); }
}

struct Matrix {
    std::vector<std::uint8_t> bytes;
    model::MatrixView view;
};
struct Mixer {                       // one hyper-connection step
    Floats read, mix, write;
};
struct Layer {
    Floats norm, ffn_norm, pre_norm, moe_read, routed_norm, bias;
    Mixer attn, ffn;
    Matrix q, k, v, o, gate, alpha, beta;                        // both kinds of mixer
    Floats conv, a, dt, out_norm;                                // recurrent
    Matrix ik, iq, iw;                                           // indexer
    Floats ik_w, ik_b, iq_w, iq_b;
    Matrix up, down;                                             // dense network, or shared expert
    Matrix router, lat_down, lat_up;
};

}  // namespace

struct Reference::Impl {
    const gguf::Model& file;
    Config c;
    model::CachedFileReader reader;
    model::ThreadPool pool;
    std::vector<Layer> layers;
    Matrix embed, output, eh;
    Floats out_norm, head_read, enorm, hnorm, shared_norm;

    Floats floats(const std::string& name, std::size_t n) {
        const gguf::Tensor& t = file.at(name);
        std::vector<std::uint8_t> raw(t.size);
        reader.read({t.file, t.offset, t.size, raw.data()});
        Floats f(n);
        if (t.type == gguf::Type::F32 && t.size == 4 * n) std::memcpy(f.data(), raw.data(), t.size);
        else if (t.type == gguf::Type::F16 && t.size == 2 * n)
            for (std::size_t i = 0; i < n; ++i) { std::uint16_t h; std::memcpy(&h, &raw[2 * i], 2); f[i] = quant::half_to_float(h); }
        else throw gguf::Error(name + ": unexpected type or size");
        return f;
    }
    Matrix matrix(const std::string& name, std::int64_t cols, std::int64_t rows) {
        const gguf::Tensor& t = file.at(name);
        Matrix m;
        m.view = {model::quant_type(t), nullptr, rows, cols};
        if (t.dims.at(0) != static_cast<std::uint64_t>(cols) || static_cast<std::int64_t>(t.size) != quant::row_bytes(m.view.type, cols) * rows)
            throw gguf::Error(name + ": unexpected shape");
        m.bytes.resize(t.size);
        reader.read({t.file, t.offset, t.size, m.bytes.data()});
        m.view.data = m.bytes.data();
        return m;
    }

    Impl(const gguf::Model& m, int threads)
        : file(m), c(Config::from_gguf(m)), reader(m), pool(threads > 0 ? threads : static_cast<int>(std::thread::hardware_concurrency())) {
        const std::size_t d = static_cast<std::size_t>(c.dim), s = static_cast<std::size_t>(c.streams);
        embed = matrix("token_embd.weight", c.dim, c.vocab), output = matrix("output.weight", c.dim, c.vocab);
        out_norm = floats("output_norm.weight", d), head_read = floats("hc_head_read.weight", s);
        const int blocks = c.n_layers + (c.draft ? 1 : 0);
        for (int l = 0; l < blocks; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            const bool trunk = l < c.n_layers;
            Layer y;
            const auto mixer = [&](const char* n) {
                return Mixer{floats(p + "hc_" + n + "_read.weight", s), floats(p + "hc_" + n + "_mix.weight", s * s), floats(p + "hc_" + n + "_write.weight", s)};
            };
            y.norm = floats(p + "attn_norm.weight", d);
            if (trunk) y.attn = mixer("attn");
            if (c.attention[l]) {
                y.q = matrix(p + "attn_q.weight", c.dim, c.heads * c.head_dim);
                y.k = matrix(p + "attn_k.weight", c.dim, c.head_dim), y.v = matrix(p + "attn_v.weight", c.dim, c.head_dim);
                y.o = matrix(p + "attn_output.weight", c.heads * c.head_dim, c.dim);
                y.ik = matrix(p + "indexer.attn_k.weight", c.dim, c.index_dim);
                y.iq = matrix(p + "indexer.attn_q_b.weight", c.dim, c.index_dim * c.index_heads);
                y.iw = matrix(p + "indexer.proj.weight", c.dim, c.index_heads);
                y.ik_w = floats(p + "indexer.k_norm.weight", c.index_dim), y.ik_b = floats(p + "indexer.k_norm.bias", c.index_dim);
                y.iq_w = floats(p + "indexer.q_norm.weight", d), y.iq_b = floats(p + "indexer.q_norm.bias", d);
            } else {
                const int inner = c.groups * c.value_dim;
                y.q = matrix(p + "attn_q.weight", c.dim, c.groups * c.key_dim);
                y.k = matrix(p + "attn_k.weight", c.dim, c.groups * c.key_dim * c.steps), y.v = matrix(p + "attn_v.weight", c.dim, inner * c.steps);
                y.gate = matrix(p + "attn_gate.weight", c.dim, inner), y.o = matrix(p + "attn_output.weight", inner, c.dim);
                y.alpha = matrix(p + "ssm_alpha.weight", c.dim, c.groups), y.beta = matrix(p + "ssm_beta.weight", c.dim, c.groups * c.steps);
                y.a = floats(p + "ssm_a.weight", c.groups), y.dt = floats(p + "ssm_dt.bias", c.groups);
                y.out_norm = floats(p + "ssm_norm.weight", inner);
                y.conv = floats(p + "ssm_conv1d.weight", static_cast<std::size_t>(c.taps) * c.conv_channels());
            }
            if (c.dense_ffn[l] || c.expert_ffn[l]) {
                y.ffn_norm = floats(p + "ffn_norm.weight", d);
                if (trunk) y.ffn = mixer("ffn");
            }
            if (const int f = c.dense_ffn[l]) y.up = matrix(p + "ffn_up.weight", c.dim, f), y.down = matrix(p + "ffn_down.weight", f, c.dim);
            if (const int f = c.expert_ffn[l]) {
                y.up = matrix(p + "ffn_up_shexp.weight", c.dim, f), y.down = matrix(p + "ffn_down_shexp.weight", f, c.dim);
                y.router = matrix(p + "ffn_gate_inp.weight", c.dim, c.experts), y.bias = floats(p + "exp_probs_b.bias", c.experts);
                y.lat_down = matrix(p + "ffn_latent_down.weight", c.dim, c.latent), y.lat_up = matrix(p + "ffn_latent_up.weight", c.latent, c.dim);
                y.pre_norm = floats(p + "ffn_pre_exp_norm.weight", d), y.routed_norm = floats(p + "ffn_routed_norm.weight", c.latent);
                if (trunk) y.moe_read = floats(p + "hc_moe_read.weight", s);
            }
            if (!trunk) {
                eh = matrix(p + "nextn.eh_proj.weight", 2 * c.dim, c.dim);
                enorm = floats(p + "nextn.enorm.weight", d), hnorm = floats(p + "nextn.hnorm.weight", d);
                shared_norm = floats(p + "nextn.shared_head_norm.weight", d);
            }
            layers.push_back(std::move(y));
        }
    }

    Floats mul(const Matrix& m, const Floats& x) {
        const std::int64_t n = static_cast<std::int64_t>(x.size()) / m.view.cols;
        Floats y(static_cast<std::size_t>(n * m.view.rows));
        model::multiply(pool, m.view, x.data(), n, y.data());
        return y;
    }
    Floats norm(const Floats& x, const Floats& w) const {
        const std::size_t d = w.size();
        Floats y(x.size());
        for (std::size_t i = 0; i < x.size(); i += d) rms_norm(&x[i], w.data(), static_cast<int>(d), c.rms_eps, &y[i]);
        return y;
    }
    // Streams: [position][stream][dim].
    Floats read(const Floats& s, const Floats& w, const Floats& scale) const {
        const std::size_t d = static_cast<std::size_t>(c.dim), h = static_cast<std::size_t>(c.streams), n = s.size() / d / h;
        Floats x(n * d);
        for (std::size_t p = 0; p < n; ++p)
            for (std::size_t i = 0; i < d; ++i)
                for (std::size_t j = 0; j < h; ++j) x[p * d + i] += w[j] * s[(p * h + j) * d + i];
        return norm(x, scale);
    }
    void write(Floats& s, const Mixer& m, const Floats& y) const {
        const std::size_t d = static_cast<std::size_t>(c.dim), h = static_cast<std::size_t>(c.streams), n = s.size() / d / h;
        Floats old(h);
        for (std::size_t p = 0; p < n; ++p)
            for (std::size_t i = 0; i < d; ++i) {
                for (std::size_t j = 0; j < h; ++j) old[j] = s[(p * h + j) * d + i];
                for (std::size_t j = 0; j < h; ++j) {
                    float v = m.write[j] * y[p * d + i];
                    for (std::size_t t = 0; t < h; ++t) v += m.mix[j * h + t] * old[t];
                    s[(p * h + j) * d + i] = v;
                }
            }
    }

    Floats recurrent(const Layer& y, State::Layer& s, const Floats& x) {
        const int n = static_cast<int>(x.size()) / c.dim, G = c.groups, K = c.key_dim, V = c.value_dim, R = c.steps, C = c.conv_channels();
        const Floats q = mul(y.q, x), k = mul(y.k, x), v = mul(y.v, x), gate = mul(y.gate, x), al = mul(y.alpha, x), be = mul(y.beta, x);
        Floats out(static_cast<std::size_t>(n) * G * V), mixed(C);
        for (int p = 0; p < n; ++p) {
            const std::size_t old = s.conv.size();
            s.conv.insert(s.conv.end(), &q[std::size_t(p) * G * K], &q[std::size_t(p) * G * K] + G * K);
            s.conv.insert(s.conv.end(), &k[std::size_t(p) * G * K * R], &k[std::size_t(p) * G * K * R] + G * K * R);
            s.conv.insert(s.conv.end(), &v[std::size_t(p) * G * V * R], &v[std::size_t(p) * G * V * R] + G * V * R);
            for (int ch = 0; ch < C; ++ch) {
                float a = 0;
                for (int t = 0; t < c.taps; ++t) a += y.conv[std::size_t(ch) * c.taps + t] * s.conv[std::size_t(t) * C + ch];
                mixed[ch] = silu(a);
            }
            s.conv.erase(s.conv.begin(), s.conv.begin() + static_cast<std::ptrdiff_t>(s.conv.size() - old));
            for (int g = 0; g < G; ++g) {
                float* m = &s.memory[std::size_t(g) * K * V];
                float* qq = &mixed[std::size_t(g) * K];
                l2_norm(qq, K);
                const float decay = static_cast<float>(std::exp(softplus(double{al[std::size_t(p) * G + g]} + y.dt[g]) * y.a[g]));
                for (int i = 0; i < K * V; ++i) m[i] *= decay;
                for (int r = 0; r < R; ++r) {
                    float* kk = &mixed[std::size_t(G) * K + (std::size_t(r) * G + g) * K];
                    const float* vv = &mixed[std::size_t(G) * K * (1 + R) + (std::size_t(r) * G + g) * V];
                    l2_norm(kk, K);
                    const float b = static_cast<float>(sigmoid(be[(std::size_t(p) * R + r) * G + g]));
                    Floats delta(vv, vv + V);
                    for (int i = 0; i < K; ++i) for (int j = 0; j < V; ++j) delta[j] -= m[i * V + j] * kk[i];
                    for (int i = 0; i < K; ++i) for (int j = 0; j < V; ++j) m[i * V + j] += kk[i] * b * delta[j];
                }
                float* o = &out[(std::size_t(p) * G + g) * V];
                for (int i = 0; i < K; ++i) for (int j = 0; j < V; ++j) o[j] += m[i * V + j] * qq[i];
                for (int j = 0; j < V; ++j) o[j] *= silu(gate[(std::size_t(p) * G + g) * V + j]) / std::sqrt(static_cast<float>(K));
                rms_norm(o, &y.out_norm[std::size_t(g) * V], V, c.rms_eps, o);
            }
        }
        return mul(y.o, out);
    }

    Floats attention(const Layer& y, State::Layer& s, const Floats& x) {
        const std::size_t n = x.size() / c.dim, H = c.heads, D = c.head_dim, I = c.index_dim, before = s.k.size() / D;
        const Floats q = mul(y.q, x), k = mul(y.k, x), v = mul(y.v, x);
        Floats ik = mul(y.ik, x), iq, iw;
        for (std::size_t p = 0; p < n; ++p) layer_norm(&ik[p * I], y.ik_w.data(), y.ik_b.data(), c.index_dim, c.norm_eps, &ik[p * I]);
        s.k.insert(s.k.end(), k.begin(), k.end()), s.v.insert(s.v.end(), v.begin(), v.end()), s.ik.insert(s.ik.end(), ik.begin(), ik.end());
        const std::size_t top = static_cast<std::size_t>(c.index_top_k);
        if (before + n > top) {
            Floats nx(x.size());
            for (std::size_t p = 0; p < n; ++p) layer_norm(&x[p * c.dim], y.iq_w.data(), y.iq_b.data(), c.dim, c.norm_eps, &nx[p * c.dim]);
            iq = mul(y.iq, nx), iw = mul(y.iw, x);
        }
        Floats out(n * H * D);
        pool.run(static_cast<std::int64_t>(n), 1, [&](std::int64_t from, std::int64_t to) {
            for (std::size_t p = static_cast<std::size_t>(from); p < static_cast<std::size_t>(to); ++p) {
                std::vector<std::size_t> seen(before + p + 1);
                std::iota(seen.begin(), seen.end(), std::size_t{0});
                if (seen.size() > top) {
                    std::vector<double> score(seen.size());
                    for (std::size_t j = 0; j < score.size(); ++j)
                        for (int h = 0; h < c.index_heads; ++h)   // the common factor 1 / sqrt(512) changes no choice
                            score[j] += std::max(model::dot(&iq[(p * c.index_heads + h) * I], &s.ik[j * I], c.index_dim), 0.0) * iw[p * c.index_heads + h];
                    std::nth_element(seen.begin(), seen.begin() + static_cast<std::ptrdiff_t>(top), seen.end(),
                                     [&](std::size_t a, std::size_t b) { return score[a] != score[b] ? score[a] > score[b] : a < b; });
                    seen.resize(top);
                }
                std::vector<double> w(seen.size());
                for (std::size_t h = 0; h < H; ++h) {
                    double peak = -1e300, sum = 0;
                    for (std::size_t j = 0; j < seen.size(); ++j)
                        peak = std::max(peak, w[j] = model::dot(&q[(p * H + h) * D], &s.k[seen[j] * D], c.head_dim) / std::sqrt(static_cast<double>(D)));
                    for (double& a : w) sum += a = std::exp(a - peak);
                    std::vector<double> o(D);
                    for (std::size_t j = 0; j < seen.size(); ++j) for (std::size_t i = 0; i < D; ++i) o[i] += w[j] / sum * s.v[seen[j] * D + i];
                    for (std::size_t i = 0; i < D; ++i) out[(p * H + h) * D + i] = static_cast<float>(o[i]);
                }
            }
        });
        return mul(y.o, out);
    }

    Floats network(const Layer& y, const Floats& x) {
        Floats h = mul(y.up, x);
        activate(h);
        return mul(y.down, h);
    }

    // x: input of the shared expert; r: input of the router and of the experts.
    Floats experts(int l, const Floats& x, const Floats& r) {
        const Layer& y = layers[l];
        const std::size_t n = r.size() / c.dim, E = c.experts, L = c.latent;
        const Floats logits = mul(y.router, r), in = mul(y.lat_down, r);
        Floats sum(n * L);
        std::vector<std::vector<std::pair<std::size_t, float>>> uses(E);
        for (std::size_t p = 0; p < n; ++p) {
            std::vector<double> prob(E);
            std::vector<std::size_t> order(E);
            for (std::size_t e = 0; e < E; ++e) prob[e] = sigmoid(logits[p * E + e]), order[e] = e;
            std::partial_sort(order.begin(), order.begin() + c.active, order.end(), [&](std::size_t a, std::size_t b) {
                const double u = prob[a] + y.bias[a], v = prob[b] + y.bias[b];
                return u != v ? u > v : a < b;
            });
            double total = 0;
            for (int i = 0; i < c.active; ++i) total += prob[order[i]];
            for (int i = 0; i < c.active; ++i) uses[order[i]].push_back({p, static_cast<float>(prob[order[i]] / total * c.route_scale)});
        }
        const std::string p = "blk." + std::to_string(l) + ".ffn_";
        const gguf::Tensor &up = file.at(p + "up_exps.weight"), &down = file.at(p + "down_exps.weight");
        for (std::size_t e = 0; e < E; ++e) {
            if (uses[e].empty()) continue;
            const auto part = [&](const gguf::Tensor& t, std::int64_t cols, std::int64_t rows) {
                const gguf::FileRange at = gguf::Model::expert(t, static_cast<std::uint32_t>(e));
                Matrix m;
                m.bytes.resize(at.size);
                reader.read({at.file, at.offset, at.size, m.bytes.data()});
                m.view = {model::quant_type(t), m.bytes.data(), rows, cols};
                return m;
            };
            Floats xe;
            for (const auto& u : uses[e]) xe.insert(xe.end(), &in[u.first * L], &in[u.first * L] + L);
            Floats h = mul(part(up, c.latent, c.expert_ffn[l]), xe);
            activate(h);
            const Floats o = mul(part(down, c.expert_ffn[l], c.latent), h);
            for (std::size_t i = 0; i < uses[e].size(); ++i)
                for (std::size_t j = 0; j < L; ++j) sum[uses[e][i].first * L + j] += uses[e][i].second * o[i * L + j];
        }
        Floats out = network(y, x);
        const Floats back = mul(y.lat_up, norm(sum, y.routed_norm));
        for (std::size_t i = 0; i < out.size(); ++i) out[i] += back[i];
        return out;
    }

    Floats embedding(std::span<const std::int32_t> tokens) const {
        Floats x(tokens.size() * c.dim);
        const std::int64_t row = quant::row_bytes(embed.view.type, c.dim);
        for (std::size_t i = 0; i < tokens.size(); ++i) {
            if (tokens[i] < 0 || tokens[i] >= c.vocab) throw gguf::Error("token out of range");
            quant::decode_row(embed.view.type, embed.view.data + tokens[i] * row, &x[i * c.dim], c.dim);
        }
        return x;
    }
};

Reference::Reference(const gguf::Model& model, int threads) : impl_(std::make_unique<Impl>(model, threads)) {}
Reference::~Reference() = default;
const Config& Reference::config() const { return impl_->c; }

State Reference::new_state() const {
    const Config& c = impl_->c;
    State s;
    s.layers.resize(impl_->layers.size());
    for (std::size_t l = 0; l < s.layers.size(); ++l)
        if (!c.attention[l]) {
            s.layers[l].conv.assign(static_cast<std::size_t>(c.taps - 1) * c.conv_channels(), 0.0f);
            s.layers[l].memory.assign(static_cast<std::size_t>(c.groups) * c.key_dim * c.value_dim, 0.0f);
        }
    return s;
}

Output Reference::forward(State& s, std::span<const std::int32_t> tokens, bool all_logits) {
    Impl& m = *impl_;
    const Config& c = m.c;
    const std::size_t d = static_cast<std::size_t>(c.dim), n = tokens.size();
    const Floats e = m.embedding(tokens);
    Floats streams;
    for (std::size_t p = 0; p < n; ++p) for (int j = 0; j < c.streams; ++j) streams.insert(streams.end(), &e[p * d], &e[p * d] + d);
    for (int l = 0; l < c.n_layers; ++l) {
        const Layer& y = m.layers[l];
        Floats routed;
        if (c.expert_ffn[l]) routed = m.read(streams, y.moe_read, y.pre_norm);   // before the mixer writes
        const Floats x = m.read(streams, y.attn.read, y.norm);
        m.write(streams, y.attn, c.attention[l] ? m.attention(y, s.layers[l], x) : m.recurrent(y, s.layers[l], x));
        if (y.ffn_norm.empty()) continue;
        const Floats u = m.read(streams, y.ffn.read, y.ffn_norm);
        m.write(streams, y.ffn, c.expert_ffn[l] ? m.experts(l, u, routed) : m.network(y, u));
    }
    Output o;
    o.hidden = m.read(streams, m.head_read, m.out_norm);
    o.logits = m.mul(m.output, all_logits ? o.hidden : Floats(o.hidden.end() - c.dim, o.hidden.end()));
    return o;
}

Output Reference::draft(State& s, std::span<const float> hidden, std::span<const std::int32_t> next) {
    Impl& m = *impl_;
    const Config& c = m.c;
    if (!c.draft || hidden.size() != next.size() * c.dim) throw gguf::Error("draft: no draft layer, or sizes do not match");
    const std::size_t d = static_cast<std::size_t>(c.dim);
    const Layer& y = m.layers[c.n_layers];
    const Floats e = m.norm(m.embedding(next), m.enorm), h = m.norm(Floats(hidden.begin(), hidden.end()), m.hnorm);
    Floats both;
    for (std::size_t p = 0; p < next.size(); ++p) both.insert(both.end(), &e[p * d], &e[p * d] + d), both.insert(both.end(), &h[p * d], &h[p * d] + d);
    const Floats x = m.mul(m.eh, both);
    Floats r = m.attention(y, s.layers[c.n_layers], m.norm(x, y.norm));
    for (std::size_t i = 0; i < r.size(); ++i) r[i] += x[i];
    const Floats f = m.experts(c.n_layers, m.norm(r, y.ffn_norm), m.norm(x, y.pre_norm));
    for (std::size_t i = 0; i < r.size(); ++i) r[i] += f[i];
    Output o;
    o.hidden = m.norm(r, m.shared_norm);
    o.logits = m.mul(m.output, o.hidden);
    return o;
}

}  // namespace eng::nemo
