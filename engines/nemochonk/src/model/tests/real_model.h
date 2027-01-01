// Opens the released model although some of its files may still be missing.
#pragma once
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include "eng/gguf/model.h"

struct RealModel {
    eng::gguf::Model gguf;
    int layers = 0;       // leading layers whose tensors are all in complete files
    bool engram = false;  // the Engram table is complete
};

// `shards`: directory of the five shards. `headers`: directory with s1..s5.gguf and engram.gguf, cut after
// their header, which stand in for the files that are missing. `engram`: the real table, if any.
// Empty when a file is missing and has no stand-in.
inline std::optional<RealModel> open_real_model(const std::filesystem::path& shards, const std::filesystem::path& headers,
                                                const std::filesystem::path& engram) {
    namespace fs = std::filesystem;
    std::vector<fs::path> files;
    std::vector<bool> complete;
    for (int i = 1; i <= 5; ++i) {
        const std::string n = std::to_string(i);
        fs::path p = shards / ("DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-0000" + n + "-of-00005.gguf");
        complete.push_back(fs::exists(p));
        if (!complete.back()) p = headers / ("s" + n + ".gguf");
        if (!fs::exists(p)) return std::nullopt;
        files.push_back(p);
    }
    RealModel r;
    r.engram = !engram.empty() && fs::exists(engram);
    std::optional<fs::path> table = r.engram ? engram : headers / "engram.gguf";
    if (!fs::exists(*table)) table.reset();
    eng::gguf::Options cut;
    cut.header_only = true;  // the stand-ins hold no tensor data
    r.gguf = eng::gguf::Model::open_files(files, table, cut);
    r.layers = static_cast<int>(r.gguf.hparam("block_count").as_uint());
    for (const eng::gguf::Tensor& t : r.gguf.tensors()) {
        int layer = -1;
        if (t.file < complete.size() && !complete[t.file] && std::sscanf(t.name.c_str(), "blk.%d.", &layer) == 1)
            r.layers = std::min(r.layers, layer);
    }
    return r;
}
