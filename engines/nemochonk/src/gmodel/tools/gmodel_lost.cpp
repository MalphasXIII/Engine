// Counts the words the model loses. A lost token has the output of the start token, or of the first token of the exchange: it became a
// second attention sink, and what follows is unrelated to the sentence.
//   gmodel_lost <first shard> <engram file> <exchanges> [--prefix file]... [--vram-gb x] [--ram-gb x]
// Exchanges: UTF-8, "question\n----\nanswer", separated by "\n====\n". Every exchange is read once with each
// prefix, whose {q} is replaced by the question. Tokens are imposed; losses and perplexity cover the answers.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>

#include "eng/tok/tokenizer.h"
#include "rig.h"

using namespace eng;
using namespace eng::gmodel;

namespace {
std::string read(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot read " + path);
    return {std::istreambuf_iterator<char>(in), {}};
}
double cosine(const float* a, const float* b, std::size_t n) {
    double ma = 0, mb = 0, ab = 0, aa = 0, bb = 0;
    for (std::size_t i = 0; i < n; ++i) ma += a[i], mb += b[i];
    ma /= static_cast<double>(n), mb /= static_cast<double>(n);
    for (std::size_t i = 0; i < n; ++i) ab += (a[i] - ma) * (b[i] - mb), aa += (a[i] - ma) * (a[i] - ma), bb += (b[i] - mb) * (b[i] - mb);
    return ab / std::sqrt(aa * bb);
}
int run(int argc, char** argv) {
    const vkt::Args args(argc, argv);
    if (args.rest.size() < 3) return std::fprintf(stderr, "usage: gmodel_lost <first shard> <engram file> <text file> [--prefix file]...\n"), 2;
    const auto file = gguf::Model::open(args.rest[0], {}, std::filesystem::path(args.rest[1]));
    const tok::Tokenizer tokenizer(file.metadata());
    std::vector<std::pair<std::string, std::string>> exchanges;
    for (std::string all = read(args.rest[2]) + "\n====\n"; !all.empty();) {
        const auto end = all.find("\n====\n");
        const std::string one = all.substr(0, end);
        const auto cut = one.find("\n----\n");
        if (cut == std::string::npos) throw std::runtime_error("an exchange has no answer");
        exchanges.push_back({one.substr(0, cut), one.substr(cut + 6)});
        all.erase(0, end + 6);
    }
    std::vector<std::string> prefixes;
    for (std::size_t i = 3; i + 1 < args.rest.size(); ++i)
        if (args.rest[i] == "--prefix") prefixes.push_back(args.rest[i + 1]);

    vk::DeviceOptions device;
    device.vram_cap = 15ull << 30;
    auto dev = vkt::must(vk::Device::create(device), "device");
    RigOptions o;
    o.vram_experts = static_cast<std::uint64_t>(std::stod(args.value("--vram-gb", "7")) * 1e9);
    o.ram_experts = static_cast<std::uint64_t>(std::stod(args.value("--ram-gb", "36")) * 1e9);
    o.model.context_max = 4096;
    Rig rig(*dev, file, o);
    rig.store.warm_up();
    GpuModel& m = *rig.model;
    const std::size_t vocab = static_cast<std::size_t>(rig.cfg.vocab);
    std::vector<float> first, start(vocab), logits(8 * vocab);
    const std::int32_t bos = tokenizer.bos();
    m.forward({&bos, 1}, 1, start);
    for (const std::string& name : prefixes) {
        double loss = 0;
        std::size_t lost = 0;
        std::string where;
        std::size_t counted = 0;
        const auto begin = std::chrono::steady_clock::now();
        for (const auto& [question, answer] : exchanges) {
        m.truncate(0);
        std::string opening = read(name);
        if (const auto at = opening.find("{q}"); at != std::string::npos) opening.replace(at, 3, question);
        auto tokens = tokenizer.encode(opening, true);
        const auto text = tokenizer.encode(answer, false);
        const std::size_t before = tokens.size();
        tokens.insert(tokens.end(), text.begin(), text.end());
        counted += text.size(), where += " |";
        for (std::size_t at = 0; at < tokens.size(); at += 8) {
            const std::size_t n = std::min<std::size_t>(8, tokens.size() - at);
            m.forward({&tokens[at], n}, static_cast<int>(n), {logits.data(), n * vocab});
            for (std::size_t i = 0; i < n; ++i) {
                const float* l = &logits[i * vocab];
                const std::size_t pos = at + i;
                if (pos == 0) first.assign(l, l + vocab);
                if (cosine(l, start.data(), vocab) > 0.9 || (pos && cosine(l, first.data(), vocab) > 0.9)) {
                    lost += pos >= before;
                    where += " " + std::to_string(pos) + "[" + tokenizer.bytes(tokens[pos]) + "]";
                }
                if (pos + 1 < before || pos + 1 >= tokens.size()) continue;
                const double top = *std::max_element(l, l + vocab);
                double sum = 0;
                for (std::size_t k = 0; k < vocab; ++k) sum += std::exp(l[k] - top);
                loss -= l[tokens[pos + 1]] - top - std::log(sum);
            }
        }
        }
        std::printf("%s: %zu lost of %zu, perplexity %.2f, %.1f s\n  lost:%s\n", name.c_str(), lost, counted, std::exp(loss / static_cast<double>(counted)),
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count(), where.c_str());
    }
    return 0;
}
}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    try { return run(argc, argv); }
    catch (const std::exception& e) { std::printf("FATAL %s\n", e.what()); return 1; }
}
