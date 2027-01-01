// Second implementation of the forward pass, for tests only: whole sequence at once, no state, plain
// loops in double, one weight at a time from the synthetic tensors. It follows the prefill branch of
// DeepSeek's model.py and shares no code with eng_model, except that it takes the activation
// quantisers as parameters. It has the same author as the library, so a misreading of model.py could be common to both.
#pragma once
#include <algorithm>
#include <cmath>
#include <functional>
#include <numbers>

#include "synthetic.h"

struct Oracle {
    using Vec = std::vector<double>;
    using Rows = std::vector<Vec>;
    using Quantiser = std::function<void(Vec&)>;
    const Synthetic& s;
    Quantiser window_quant, kv_quant, index_quant;  // empty: none
    int n = 0;

    const std::vector<float>& t(const std::string& name) const { return s.tensors.at(name); }

    // y = W x with W = rows of x.size() columns, starting `skip` values into the tensor
    static Vec mul(const std::vector<float>& w, const Vec& x, std::size_t rows, std::size_t skip = 0) {
        Vec y(rows);
        for (std::size_t r = 0; r < rows; ++r)
            for (std::size_t c = 0; c < x.size(); ++c) y[r] += w[skip + r * x.size() + c] * x[c];
        return y;
    }
    static double inner(const Vec& a, const Vec& b) {
        double v = 0;
        for (std::size_t i = 0; i < a.size(); ++i) v += a[i] * b[i];
        return v;
    }
    static Vec norm(Vec x, const std::vector<float>& w) {
        const double m = std::sqrt(inner(x, x) / static_cast<double>(x.size()));
        for (std::size_t i = 0; i < x.size(); ++i) x[i] *= w[i] / m;
        return x;
    }
    static double sigmoid(double x) { return 1 / (1 + std::exp(-x)); }

    // Rotation of the tail of x, as a complex product.
    void rotate(Vec& x, int layer, double position, bool inverse = false) const {
        const bool yarn = s.ratios[layer] > 0;
        const double base = yarn ? s.compress_base : s.rope_base, d = s.rope_dim;
        const auto turns = [&](double beta) { return d * std::log(s.yarn_ctx / (beta * 2 * std::numbers::pi)) / (2 * std::log(base)); };
        const double low = std::max(std::floor(turns(s.beta_fast)), 0.0), high = std::min(std::ceil(turns(s.beta_slow)), d - 1);
        const std::size_t at = x.size() - s.rope_dim;
        for (int k = 0; k < s.rope_dim / 2; ++k) {
            double f = std::pow(base, -2.0 * k / d);
            if (yarn) {
                const double smooth = 1 - std::min(std::max((k - low) / std::max(high - low, 1e-3), 0.0), 1.0);
                f = f / s.yarn_factor * (1 - smooth) + f * smooth;
            }
            const double w = position * f * (inverse ? -1 : 1), a = x[at + 2 * k], b = x[at + 2 * k + 1];
            x[at + 2 * k] = a * std::cos(w) - b * std::sin(w);
            x[at + 2 * k + 1] = a * std::sin(w) + b * std::cos(w);
        }
    }

    struct Mix {
        Vec pre, post;
        Rows comb;
    };
    Mix mixes(const Rows& copies, const std::string& p) const {
        const int hc = s.hc;
        Vec flat;
        for (const Vec& c : copies) flat.insert(flat.end(), c.begin(), c.end());
        Vec m = mul(t(p + "fn.weight"), flat, (2 + hc) * hc);
        const double rms = std::sqrt(inner(flat, flat) / static_cast<double>(flat.size()));
        const auto &scale = t(p + "scale.weight"), &base = t(p + "base.weight");
        for (int i = 0; i < (2 + hc) * hc; ++i) m[i] = m[i] / rms * scale[i < hc ? 0 : i < 2 * hc ? 1 : 2] + base[i];
        Mix r;
        for (int j = 0; j < hc; ++j) r.pre.push_back(sigmoid(m[j]) + 1e-6), r.post.push_back(2 * sigmoid(m[hc + j]));
        for (int j = 0; j < hc; ++j) {
            Vec row;
            double sum = 0;
            for (int k = 0; k < hc; ++k) sum += std::exp(m[2 * hc + j * hc + k]);
            for (int k = 0; k < hc; ++k) row.push_back(std::exp(m[2 * hc + j * hc + k]) / sum + 1e-6);
            r.comb.push_back(row);
        }
        for (int it = 0; it < s.sinkhorn; ++it) {
            for (int j = 0; it > 0 && j < hc; ++j) {
                double sum = 1e-6;
                for (double v : r.comb[j]) sum += v;
                for (double& v : r.comb[j]) v /= sum;
            }
            for (int k = 0; k < hc; ++k) {
                double sum = 1e-6;
                for (int j = 0; j < hc; ++j) sum += r.comb[j][k];
                for (int j = 0; j < hc; ++j) r.comb[j][k] /= sum;
            }
        }
        return r;
    }

    Vec expert(const Vec& x, const std::string& p, const char* suffix, std::size_t index, double weight) const {
        const std::size_t D = s.dim, F = s.ffn;
        const Vec g = mul(t(p + "ffn_gate_" + suffix), x, F, index * D * F), u = mul(t(p + "ffn_up_" + suffix), x, F, index * D * F);
        Vec h(F);
        for (std::size_t i = 0; i < F; ++i) {
            const double a = std::min<double>(g[i], s.clamp), b = std::max<double>(std::min<double>(u[i], s.clamp), -s.clamp);
            h[i] = a * sigmoid(a) * b * weight;
        }
        return mul(t(p + "ffn_down_" + suffix), h, D, index * D * F);
    }

    Vec moe(const Vec& x, const std::string& p) const {
        Vec score = mul(t(p + "ffn_gate_inp.weight"), x, s.experts);
        for (double& v : score) v = std::sqrt(std::log(1 + std::exp(v)));
        std::vector<int> order;
        for (int e = 0; e < s.experts; ++e) order.push_back(e);
        const auto& bias = t(p + "exp_probs_b.bias");
        std::sort(order.begin(), order.end(), [&](int a, int b) { return score[a] + bias[a] > score[b] + bias[b]; });
        order.resize(s.active);
        double sum = 0;
        for (int e : order) sum += score[e];
        Vec y = expert(x, p, "shexp.weight", 0, 1);
        for (int e : order) {
            const Vec o = expert(x, p, "exps.weight", e, score[e] / sum * 1.5);
            for (std::size_t i = 0; i < y.size(); ++i) y[i] += o[i];
        }
        return y;
    }

    // What sources hand down: [group] rows, and [position][group] flags.
    Rows shared_kv, shared_index_k;
    std::vector<std::vector<bool>> chosen, candidate;

    Rows attention(const Rows& x, int l, const std::string& p) {
        const int ratio = static_cast<int>(s.ratios[l]);
        const auto listed = [&](const std::vector<std::uint32_t>& v) { return std::count(v.begin(), v.end(), static_cast<std::uint32_t>(l)) > 0; };
        Rows qr, kv;
        for (int i = 0; i < n; ++i) {
            qr.push_back(norm(mul(t(p + "attn_q_a.weight"), x[i], s.q_rank), t(p + "attn_q_a_norm.weight")));
            Vec k = norm(mul(t(p + "attn_kv.weight"), x[i], s.head_dim), t(p + "attn_kv_a_norm.weight"));
            rotate(k, l, i);
            if (window_quant) window_quant(k);
            kv.push_back(k);
        }
        if (listed(s.kv_sources)) {
            shared_kv.clear(), shared_index_k.clear();
            for (int g = 0; g < n / ratio; ++g) {
                Vec latent(s.head_dim), total(s.head_dim);
                for (int m = 0; m < ratio; ++m) {
                    const Vec v = mul(t(p + "attn_compressor_kv.weight"), x[g * ratio + m], s.head_dim);
                    const Vec w = ratio > 1 ? mul(t(p + "attn_compressor_gate.weight"), x[g * ratio + m], s.head_dim) : Vec(s.head_dim);
                    for (int d = 0; d < s.head_dim; ++d) latent[d] += std::exp(w[d]) * v[d], total[d] += std::exp(w[d]);
                }
                for (int d = 0; d < s.head_dim; ++d) latent[d] /= total[d];
                latent = norm(latent, t(p + "attn_compressor_norm.weight"));
                Vec key = norm(mul(t(p + "indexer.attn_k.weight"), latent, s.index_dim), t(p + "indexer.k_norm.weight"));
                rotate(key, l, g * ratio), rotate(latent, l, g * ratio);
                if (index_quant) index_quant(key);
                if (kv_quant) kv_quant(latent);
                shared_index_k.push_back(key), shared_kv.push_back(latent);
            }
        }
        if (listed(s.index_sources)) {
            const int groups = n / ratio;
            chosen.assign(n, std::vector<bool>(groups));
            if (l == s.candidate_source) candidate = chosen;
            for (int i = 0; i < n; ++i) {
                const Vec all = mul(t(p + "indexer.attn_q_b.weight"), qr[i], s.index_heads * s.index_dim), w = mul(t(p + "indexer.proj.weight"), x[i], s.index_heads);
                Vec score(groups);
                for (int h = 0; h < s.index_heads; ++h) {
                    Vec q(all.begin() + h * s.index_dim, all.begin() + (h + 1) * s.index_dim);
                    rotate(q, l, i);
                    if (index_quant) index_quant(q);
                    for (int g = 0; g < groups; ++g) score[g] += std::max(inner(q, shared_index_k[g]), 0.0) * w[h];
                }
                const int visible = (i + 1) / ratio;
                std::vector<int> order;
                for (int g = 0; g < visible; ++g)
                    if (l <= s.candidate_source || candidate[i][g]) order.push_back(g);
                std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return static_cast<float>(score[a]) > static_cast<float>(score[b]); });
                if (l == s.candidate_source && visible > 0) {
                    // Newest block first, then blocks in the order in which their best member appears.
                    std::vector<int> blocks = {(visible - 1) / s.block_size};
                    for (int g : order)
                        if (std::count(blocks.begin(), blocks.end(), g / s.block_size) == 0) blocks.push_back(g / s.block_size);
                    blocks.resize(std::min<std::size_t>(blocks.size(), s.candidate_blocks));
                    for (int g = 0; g < visible; ++g) candidate[i][g] = std::count(blocks.begin(), blocks.end(), g / s.block_size) > 0;
                }
                for (std::size_t k = 0; k < order.size() && k < static_cast<std::size_t>(s.top_k); ++k) chosen[i][order[k]] = true;
            }
        }
        Rows out;
        for (int i = 0; i < n; ++i) {
            const Vec all = mul(t(p + "attn_q_b.weight"), qr[i], s.heads * s.head_dim);
            Vec o;
            for (int h = 0; h < s.heads; ++h) {
                Vec q(all.begin() + h * s.head_dim, all.begin() + (h + 1) * s.head_dim);
                rotate(q, l, i);
                double total = std::exp(static_cast<double>(t(p + "attn_sinks.weight")[h]));
                Vec v(s.head_dim);
                const auto attend = [&](const Vec& row) {
                    const double w = std::exp(inner(q, row) / std::sqrt(static_cast<double>(s.head_dim)));
                    total += w;
                    for (int d = 0; d < s.head_dim; ++d) v[d] += w * row[d];
                };
                for (int j = std::max(0, i - s.window + 1); j <= i; ++j) attend(kv[j]);
                for (std::size_t g = 0; ratio > 0 && g < shared_kv.size(); ++g)
                    if (chosen[i][g]) attend(shared_kv[g]);
                for (double& e : v) e /= total;
                rotate(v, l, i, true);
                o.insert(o.end(), v.begin(), v.end());
            }
            const std::size_t width = o.size() / s.o_groups;
            Vec low;
            for (int g = 0; g < s.o_groups; ++g) {
                const Vec r = mul(t(p + "attn_output_a.weight"), Vec(o.begin() + g * width, o.begin() + (g + 1) * width), s.o_rank, g * width * s.o_rank);
                low.insert(low.end(), r.begin(), r.end());
            }
            out.push_back(mul(t(p + "attn_output_b.weight"), low, s.dim));
        }
        return out;
    }

    void engram(std::vector<Rows>& h, const std::vector<int>& tokens, int which, const std::string& p) const {
        const int cols = (s.ngram - 1) * s.ngram_heads;
        for (int i = 0; i < n; ++i) {
            Vec found;
            for (int order = 2; order <= s.ngram; ++order)
                for (int head = 0; head < s.ngram_heads; ++head) {
                    std::uint64_t hash = 0;
                    for (int back = 0; back < order; ++back)
                        hash ^= s.multipliers[which * s.ngram + back] * s.token_map[i >= back ? tokens[i - back] : s.pad_token];
                    const int col = which * cols + (order - 2) * s.ngram_heads + head;
                    std::uint64_t row = hash % s.moduli[col];
                    for (int c = 0; c < col; ++c) row += s.moduli[c];
                    const auto& table = t("per_layer_token_embd.weight");
                    found.insert(found.end(), table.begin() + row * s.engram_dim, table.begin() + (row + 1) * s.engram_dim);
                }
            const Vec kv = mul(t(p + "engram_kv.weight"), found, (s.hc + 1) * s.dim);
            for (int j = 0; j < s.hc; ++j) {
                double match = 0, hh = 0, kk = 0;
                for (int d = 0; d < s.dim; ++d) {
                    const double a = h[i][j][d], b = kv[j * s.dim + d];
                    match += a * b * t(p + "engram_gate.weight")[j * s.dim + d], hh += a * a, kk += b * b;
                }
                match /= std::sqrt(hh / s.dim) * std::sqrt(kk / s.dim) * std::sqrt(static_cast<double>(s.dim));
                const double root = std::sqrt(std::max(std::abs(match), 1e-6)), gate = sigmoid(match < 0 ? -root : root);
                for (int d = 0; d < s.dim; ++d) h[i][j][d] += gate * kv[s.hc * s.dim + d];
            }
        }
    }

    // Logits of every position.
    Rows run(const std::vector<int>& tokens) {
        n = static_cast<int>(tokens.size());
        std::vector<Rows> h;
        Rows pre(n, Vec(s.hc));
        for (int i = 0; i < n; ++i) {
            const auto& e = t("token_embd.weight");
            h.push_back(Rows(s.hc, Vec(e.begin() + tokens[i] * s.dim, e.begin() + (tokens[i] + 1) * s.dim)));
            pre[i][0] = 1;
        }
        const auto collapse = [&](int i) {
            Vec x(s.dim);
            for (int j = 0; j < s.hc; ++j)
                for (int d = 0; d < s.dim; ++d) x[d] += pre[i][j] * h[i][j][d];
            return x;
        };
        for (int l = 0; l < s.layers; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            for (std::size_t e = 0; e < s.engram_layers.size(); ++e)
                if (static_cast<int>(s.engram_layers[e]) == l) engram(h, tokens, static_cast<int>(e), p);
            for (const bool attn : {true, false}) {
                std::vector<Mix> m;
                Rows x, y;
                for (int i = 0; i < n; ++i) {
                    m.push_back(mixes(h[i], p + (attn ? "hc_attn_" : "hc_ffn_")));
                    x.push_back(norm(collapse(i), t(p + (attn ? "attn_norm.weight" : "ffn_norm.weight"))));
                }
                if (attn) y = attention(x, l, p);
                for (int i = 0; i < n; ++i) {
                    if (!attn) y.push_back(moe(x[i], p));
                    Rows next(s.hc, Vec(s.dim));
                    for (int k = 0; k < s.hc; ++k)
                        for (int d = 0; d < s.dim; ++d) {
                            next[k][d] = m[i].post[k] * y[i][d];
                            for (int j = 0; j < s.hc; ++j) next[k][d] += m[i].comb[j][k] * h[i][j][d];
                        }
                    h[i] = next;
                    pre[i] = m[i].pre;
                }
            }
        }
        Rows logits;
        for (int i = 0; i < n; ++i) logits.push_back(mul(t("output.weight"), norm(collapse(i), t("output_norm.weight")), s.vocab));
        return logits;
    }
};
