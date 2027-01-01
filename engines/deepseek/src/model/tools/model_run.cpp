// Runs the reference model on a text and prints the most likely next tokens. Slow: for checking only.
//   model_run <shard directory> <engram file> <off|cache|full> <new tokens> <prompt> [--trace <file>]
// The prompt is plain text after BOS, no chat template. --trace writes the routing in the ERT1 format;
// the prompt is then processed 8 tokens at a time, which does not change the results.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <numeric>
#include <optional>
#include <string>

#include "eng/model/trace.h"
#include "eng/tok/tokenizer.h"

using namespace eng;

static int run(int argc, char** argv) {
    if (argc != 6 && !(argc == 8 && std::string(argv[6]) == "--trace")) {
        std::fprintf(stderr, "usage: model_run <shard directory> <engram file> <off|cache|full> <new tokens> <prompt> [--trace <file>]\n");
        return 2;
    }
    const std::string mode = argv[3];
    model::Options opt;
    if (mode == "off") opt.act_quant = model::ActQuant::Off;
    else if (mode == "cache") opt.act_quant = model::ActQuant::Cache;
    else if (mode == "full") opt.act_quant = model::ActQuant::Full;
    else throw std::invalid_argument("unknown quantisation mode " + mode);

    const auto gguf = gguf::Model::open(std::filesystem::path(argv[1]) / "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf",
                                        {}, std::filesystem::path(argv[2]));
    const tok::Tokenizer tokenizer(gguf.metadata());
    std::vector<std::int32_t> tokens = {tokenizer.bos()};
    for (std::int32_t t : tokenizer.encode(argv[5], false)) tokens.push_back(t);

    model::Transformer m(gguf, opt);
    std::optional<model::RoutingTrace> trace;
    if (argc > 7) {
        trace.emplace(argv[7], m.config());
        m.hooks().routing = [&](const model::RoutingEvent& e) { trace->add(e); };
    }
    model::State state = m.new_state();
    const std::int64_t wanted = std::stoll(argv[4]);
    for (std::int64_t made = 0; made < wanted; ++made) {
        const auto start = std::chrono::steady_clock::now();
        constexpr std::int64_t step = model::RoutingTrace::kMaxPositions;
        const auto left = [&] { return static_cast<std::int64_t>(tokens.size()) - state.size(); };
        while (trace && left() > step) m.forward(state, {tokens.data() + state.size(), step}, model::Logits::None);
        const model::Output out = m.forward(state, {tokens.data() + state.size(), static_cast<std::size_t>(left())});
        std::vector<std::int32_t> order(out.logits.size());
        std::iota(order.begin(), order.end(), 0);
        std::partial_sort(order.begin(), order.begin() + 5, order.end(), [&](int a, int b) { return out.logits[a] > out.logits[b]; });
        std::printf("%5.1f s |", std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
        for (int i = 0; i < 5; ++i) std::printf(" [%s] %.2f", tokenizer.bytes(order[i]).c_str(), out.logits[order[i]]);
        std::printf("\n");
        std::fflush(stdout);
        tokens.push_back(order[0]);
        if (order[0] == tokenizer.eos()) break;
    }
    if (trace) trace->close();
    std::printf("%s\n", tokenizer.decode(tokens).c_str());
    return 0;
}

int main(int argc, char** argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
