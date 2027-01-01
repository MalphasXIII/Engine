#include <limits>
#include <string>

#include "eng/nemo/reference.h"

namespace eng::nemo {

Config Config::from_gguf(const gguf::Model& m) {
    const auto require = [](bool ok, const std::string& what) { if (!ok) throw gguf::Error("nemochonk config: " + what); };
    require(m.arch() == "nemochonk", "unsupported architecture " + m.arch());
    const auto whole = [&](const char* key) {
        const std::uint64_t v = m.hparam(key).as_uint();
        require(v > 0 && v <= static_cast<std::uint64_t>(std::numeric_limits<int>::max()), std::string(key) + " is out of range");
        return static_cast<int>(v);
    };
    const auto real = [&](const char* key) { return static_cast<float>(m.hparam(key).as_float()); };
    Config c;
    const int blocks = whole("block_count");
    c.draft = m.metadata().contains("nemochonk.nextn_predict_layers") && m.hparam("nextn_predict_layers").as_uint() == 1;
    c.n_layers = blocks - (c.draft ? 1 : 0);
    c.dim = whole("embedding_length"), c.vocab = whole("vocab_size"), c.streams = whole("hyper_connection.count");
    c.rms_eps = real("attention.layer_norm_rms_epsilon"), c.norm_eps = real("attention.layer_norm_epsilon");
    c.heads = whole("attention.head_count"), c.head_dim = whole("attention.key_length");
    require(whole("attention.value_length") == c.head_dim, "keys and values of different lengths");
    c.index_heads = whole("attention.indexer.head_count"), c.index_dim = whole("attention.indexer.key_length");
    c.index_top_k = whole("attention.indexer.top_k");
    c.groups = whole("ssm.group_count"), c.key_dim = whole("ssm.state_size"), c.taps = whole("ssm.conv_kernel");
    require(whole("ssm.inner_size") % c.groups == 0, "bad ssm.inner_size");
    c.value_dim = whole("ssm.inner_size") / c.groups;
    require(whole("ssm.time_step_rank") == c.groups, "one decay per group expected");
    require(!m.metadata().contains("nemochonk.ssm.decay_min"), "a lower bound on the decay is not supported");
    c.experts = whole("expert_count"), c.active = whole("expert_used_count"), c.latent = whole("moe_latent_size");
    c.route_scale = real("expert_weights_scale");
    require(c.active <= c.experts, "more active experts than experts");
    require(m.hparam("expert_gating_func").as_uint() == 2, "the gate is not a sigmoid");
    require(m.hparam("expert_weights_norm").as_bool(), "gate weights are not normalised");
    require(m.hparam("expert_shared_count").as_uint() == 1, "one shared expert expected");
    require(m.hparam("router_bias_space").as_string() == "score", "the router bias is not added to the scores");
    const auto list = [&](const char* key) {
        const auto v = m.hparam(key).as_int_array();
        require(v.size() == static_cast<std::size_t>(blocks), std::string(key) + " does not have one value per block");
        return v;
    };
    for (const std::int64_t n : list("attention.head_count_kv")) require(n == 0 || n == 1, "more than one key head"), c.attention.push_back(n == 1);
    for (const std::int64_t n : list("feed_forward_length")) c.dense_ffn.push_back(static_cast<int>(n));
    for (const std::int64_t n : list("expert_feed_forward_length")) c.expert_ffn.push_back(static_cast<int>(n));
    require(!c.draft || (c.attention.back() && c.expert_ffn.back() > 0), "the draft layer is not attention and experts");
    return c;
}

}  // namespace eng::nemo
