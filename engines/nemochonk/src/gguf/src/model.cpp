#include "eng/gguf/model.h"

#include <charconv>
#include <cstdio>

namespace eng::gguf {
namespace fs = std::filesystem;
namespace {

struct SplitInfo {
    std::uint64_t no = 0;
    std::uint64_t count = 1;
    std::optional<std::uint64_t> tensors;
};

std::optional<std::uint64_t> optional_uint(const Metadata& m, const char* key) {
    const Value* v = m.find(key);
    return v ? std::optional(v->as_uint()) : std::nullopt;
}

SplitInfo split_info(const Header& h) {
    SplitInfo s;
    s.no = optional_uint(h.metadata, "split.no").value_or(0);
    s.count = optional_uint(h.metadata, "split.count").value_or(1);
    s.tensors = optional_uint(h.metadata, "split.tensors.count");
    if (s.count == 0 || s.count > 99999) throw Error("invalid split.count " + std::to_string(s.count));
    if (s.no >= s.count) throw Error("split.no " + std::to_string(s.no) + " is not below split.count " + std::to_string(s.count));
    return s;
}

std::string shard_suffix(std::uint64_t no, std::uint64_t count) {
    char buf[64];
    std::snprintf(buf, sizeof buf, "-%05llu-of-%05llu.gguf", static_cast<unsigned long long>(no + 1), static_cast<unsigned long long>(count));
    return buf;
}

fs::path locate(const fs::path& name, const std::vector<fs::path>& dirs) {
    std::error_code ec;
    if (fs::is_regular_file(name, ec)) return name;
    std::string tried;
    for (const fs::path& d : dirs) {
        const fs::path p = d / name.filename();
        if (fs::is_regular_file(p, ec)) return p;
        tried += (tried.empty() ? "" : ", ") + path_text(d);
    }
    throw Error("file not found: " + path_text(name) + (tried.empty() ? "" : " (also searched: " + tried + ")"));
}

// Recognises blk.N.ffn_{gate,up,down}_exps.weight.
bool parse_expert_name(std::string_view s, std::uint32_t& layer, ExpertPart& part) {
    if (!s.starts_with("blk.")) return false;
    const char* end = s.data() + s.size();
    const auto r = std::from_chars(s.data() + 4, end, layer);
    if (r.ec != std::errc{}) return false;
    const std::string_view rest(r.ptr, static_cast<std::size_t>(end - r.ptr));
    if (rest == ".ffn_gate_exps.weight") part = ExpertPart::Gate;
    else if (rest == ".ffn_up_exps.weight") part = ExpertPart::Up;
    else if (rest == ".ffn_down_exps.weight") part = ExpertPart::Down;
    else return false;
    return true;
}

[[noreturn]] void fail(const fs::path& p, const std::string& m) { throw Error(path_text(p) + ": " + m); }

SplitInfo split_info_of(const fs::path& p, const Header& h) {
    try {
        return split_info(h);
    } catch (const Error& e) {
        fail(p, e.what());
    }
}

}  // namespace

void Model::add_file(const fs::path& path, const Header& h) {
    const auto file = static_cast<std::uint32_t>(files_.size());
    files_.push_back({path, h.file_size, h.data_offset});
    std::optional<std::uint64_t> expert_count;
    if (const Value* v = metadata_.find(arch_ + ".expert_count")) expert_count = v->as_uint();

    for (const TensorInfo& i : h.tensors) {
        Tensor t{i.name, i.dims, i.type, file, i.offset, i.size};
        if (parse_expert_name(t.name, t.layer, t.part)) {
            while (t.dims.size() > 3 && t.dims.back() == 1) t.dims.pop_back();   // some files write all four
            if (t.dims.size() != 3) fail(path, "expert tensor " + t.name + " does not have 3 dimensions");
            const std::uint64_t n = t.dims[2];
            if (n > UINT32_MAX || (expert_count && n != *expert_count))
                fail(path, "expert tensor " + t.name + " holds " + std::to_string(n) + " experts, metadata says " +
                               (expert_count ? std::to_string(*expert_count) : std::string("nothing")));
            t.expert_count = static_cast<std::uint32_t>(n);
            t.expert_size = t.size / n;  // exact: size is a product that includes dims[2]
        }
        if (!index_.emplace(t.name, tensors_.size()).second) fail(path, "tensor " + t.name + " already defined in another file");
        tensors_.push_back(std::move(t));
    }
}

Model Model::open_files(const std::vector<fs::path>& shards, const std::optional<fs::path>& engram, const Options& opt) {
    if (shards.empty()) throw Error("no model file given");
    Model m;
    std::optional<std::uint64_t> expected;
    for (std::size_t i = 0; i < shards.size(); ++i) {
        const Header h = read_header(shards[i], opt);
        const SplitInfo s = split_info_of(shards[i], h);
        if (s.count != shards.size()) fail(shards[i], "split.count is " + std::to_string(s.count) + " but " + std::to_string(shards.size()) + " files were given");
        if (s.no != i) fail(shards[i], "split.no is " + std::to_string(s.no) + ", expected " + std::to_string(i));
        if (i == 0) {
            m.metadata_ = h.metadata;
            m.arch_ = h.metadata.at("general.architecture").as_string();
            expected = s.tensors;
        } else if (s.tensors != expected) {
            fail(shards[i], "split.tensors.count differs from shard 1");
        }
        m.add_file(shards[i], h);
    }
    if (expected && m.tensors_.size() != *expected)
        fail(shards[0], "the shards hold " + std::to_string(m.tensors_.size()) + " tensors, split.tensors.count says " + std::to_string(*expected));

    if (engram) {
        const Header h = read_header(*engram, opt);
        // The Engram file is numbered as one more shard: no = N, count = N + 1, tensors = total with its own.
        if (h.metadata.contains("split.count")) {
            const SplitInfo s = split_info_of(*engram, h);
            if (s.count != shards.size() + 1 || s.no != shards.size())
                fail(*engram, "Engram file is split " + std::to_string(s.no) + " of " + std::to_string(s.count) + ", expected " +
                                  std::to_string(shards.size()) + " of " + std::to_string(shards.size() + 1));
            if (s.tensors && *s.tensors != m.tensors_.size() + h.tensors.size())
                fail(*engram, "split.tensors.count " + std::to_string(*s.tensors) + " does not match this model");
        }
        m.add_file(*engram, h);
    }
    return m;
}

Model Model::open(const fs::path& first, const std::vector<fs::path>& search_dirs, const std::optional<fs::path>& engram, const Options& opt) {
    const fs::path p0 = locate(first, search_dirs);
    const SplitInfo s = split_info_of(p0, read_header(p0, opt));
    std::vector<fs::path> dirs{p0.has_parent_path() ? p0.parent_path() : fs::path(".")};
    dirs.insert(dirs.end(), search_dirs.begin(), search_dirs.end());

    std::vector<fs::path> shards{p0};
    if (s.count > 1) {
        const std::u8string name = p0.filename().u8string();
        const std::string suffix = shard_suffix(0, s.count);
        const std::string plain(name.begin(), name.end());
        if (s.no != 0 || !plain.ends_with(suffix)) fail(p0, "expected the first shard, named *" + suffix);
        const std::u8string prefix = name.substr(0, name.size() - suffix.size());
        for (std::uint64_t i = 1; i < s.count; ++i) {
            const std::string sfx = shard_suffix(i, s.count);
            const fs::path file(prefix + std::u8string(sfx.begin(), sfx.end()));
            shards.push_back(locate(dirs.front() / file, dirs));
        }
    }
    return open_files(shards, engram ? std::optional(locate(*engram, dirs)) : std::nullopt, opt);
}

const Tensor* Model::find(std::string_view name) const {
    const auto it = index_.find(std::string(name));
    return it == index_.end() ? nullptr : &tensors_[it->second];
}

const Tensor& Model::at(std::string_view name) const {
    if (const Tensor* t = find(name)) return *t;
    throw Error("missing tensor " + std::string(name));
}

const Value& Model::hparam(std::string_view suffix) const { return metadata_.at(arch_ + "." + std::string(suffix)); }

FileRange Model::expert(const Tensor& t, std::uint32_t index) {
    if (t.part == ExpertPart::None) throw Error("tensor " + t.name + " is not an expert tensor");
    if (index >= t.expert_count) throw Error("expert " + std::to_string(index) + " out of range for " + t.name);
    return {t.file, t.offset + index * t.expert_size, t.expert_size};
}

}  // namespace eng::gguf
