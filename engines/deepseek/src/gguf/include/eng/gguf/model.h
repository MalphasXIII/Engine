// A model split over several GGUF files, which may sit in different directories or disks.
#pragma once
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "eng/gguf/header.h"

namespace eng::gguf {

enum class ExpertPart : std::uint8_t { None, Gate, Up, Down };

struct Tensor {
    std::string name;
    std::vector<std::uint64_t> dims;
    Type type = Type::F32;
    std::uint32_t file = 0;    // index into Model::files()
    std::uint64_t offset = 0;  // absolute position in that file
    std::uint64_t size = 0;    // bytes

    // Set for blk.N.ffn_{gate,up,down}_exps.weight only.
    ExpertPart part = ExpertPart::None;
    std::uint32_t layer = 0;
    std::uint32_t expert_count = 0;
    std::uint64_t expert_size = 0;  // bytes of one expert's slice
};

struct FileRange {
    std::uint32_t file = 0;
    std::uint64_t offset = 0;
    std::uint64_t size = 0;
};

class Model {
public:
    struct File {
        std::filesystem::path path;
        std::uint64_t size = 0;
        std::uint64_t data_offset = 0;
    };

    // `first` is shard 1 (…-00001-of-0000N.gguf) or an unsplit file: a path, or a name looked up in
    // `search_dirs`. Each other shard is taken from the directory of shard 1, then from `search_dirs`
    // in order; the first match wins. `engram` is a path or a name looked up the same way.
    static Model open(const std::filesystem::path& first, const std::vector<std::filesystem::path>& search_dirs = {},
                      const std::optional<std::filesystem::path>& engram = std::nullopt, const Options& opt = {});

    // Same, with the shards given explicitly and in order.
    static Model open_files(const std::vector<std::filesystem::path>& shards,
                            const std::optional<std::filesystem::path>& engram = std::nullopt, const Options& opt = {});

    const std::vector<File>& files() const { return files_; }
    const std::vector<Tensor>& tensors() const { return tensors_; }  // Engram tensors last
    const Tensor* find(std::string_view name) const;
    const Tensor& at(std::string_view name) const;

    const Metadata& metadata() const { return metadata_; }  // of shard 1
    const std::string& arch() const { return arch_; }
    // Value of "<arch>.<suffix>"; throws Error when absent.
    const Value& hparam(std::string_view suffix) const;

    // File range of one expert of an expert tensor. Throws Error on a bad index or another tensor.
    static FileRange expert(const Tensor& t, std::uint32_t index);

private:
    void add_file(const std::filesystem::path& path, const Header& h);

    std::vector<File> files_;
    std::vector<Tensor> tensors_;
    std::unordered_map<std::string, std::size_t> index_;
    Metadata metadata_;
    std::string arch_;
};

}  // namespace eng::gguf
