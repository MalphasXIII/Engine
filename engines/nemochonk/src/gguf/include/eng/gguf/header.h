// GGUF v3 header parsing: metadata and tensor infos. Tensor data is never read.
#pragma once
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <variant>
#include <vector>

#include "eng/gguf/types.h"

namespace eng::gguf {

class Error : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

enum class ValueType : std::uint32_t {
    U8 = 0, I8 = 1, U16 = 2, I16 = 3, U32 = 4, I32 = 5, F32 = 6, Bool = 7, String = 8, Array = 9, U64 = 10, I64 = 11, F64 = 12,
};
const char* value_type_name(ValueType t) noexcept;

// One metadata value. Integers are widened to 64 bits and floats to double; `type` (and
// `elem_type` for arrays) keep the type stored in the file.
struct Value {
    using Data = std::variant<std::uint64_t, std::int64_t, double, bool, std::string,
                              std::vector<std::uint64_t>, std::vector<std::int64_t>, std::vector<double>,
                              std::vector<bool>, std::vector<std::string>>;
    ValueType type = ValueType::U8;
    ValueType elem_type = ValueType::U8;
    Data data;

    // Conversions throw Error on a type mismatch or an out-of-range integer.
    std::uint64_t as_uint() const;
    std::int64_t as_int() const;
    double as_float() const;  // F32 / F64 only
    bool as_bool() const;
    const std::string& as_string() const;
    std::vector<std::int64_t> as_int_array() const;
    const std::vector<double>& as_float_array() const;
    const std::vector<bool>& as_bool_array() const;
    const std::vector<std::string>& as_string_array() const;
    std::size_t array_size() const;
};

class Metadata {
public:
    const Value* find(std::string_view key) const;       // nullptr when absent
    const Value& at(std::string_view key) const;         // throws Error naming the key
    bool contains(std::string_view key) const { return find(key) != nullptr; }
    void add(std::string key, Value v);                  // throws Error on a duplicate key
    const std::vector<std::pair<std::string, Value>>& entries() const { return entries_; }

private:
    std::vector<std::pair<std::string, Value>> entries_;  // file order
    std::unordered_map<std::string, std::size_t> index_;
};

struct TensorInfo {
    std::string name;
    std::vector<std::uint64_t> dims;  // 1 to 4 entries, dim 0 is the contiguous one
    Type type = Type::F32;
    std::uint64_t offset = 0;  // absolute position in the file
    std::uint64_t size = 0;    // bytes, without alignment padding
};

struct Options {
    // Skips only the check that tensor data lies inside the file, for files cut after the header.
    bool header_only = false;
    // Opens the file the ordinary way. The default bypasses the cache of Windows, which then also forgets what it
    // held of the file: right for direct reads, minutes lost for a model used through a mapping.
    bool keep_cached = false;
    // Upper bound on the header, so that a corrupt length cannot trigger a huge allocation.
    std::uint64_t max_header_bytes = std::uint64_t{256} << 20;
};

struct Header {
    std::uint32_t version = 0;
    std::uint32_t alignment = 32;
    std::uint64_t data_offset = 0;
    std::uint64_t file_size = 0;
    Metadata metadata;
    std::vector<TensorInfo> tensors;
};

Header read_header(const std::filesystem::path& file, const Options& opt = {});
// Same parser on bytes in memory; the span is the whole file (or its beginning, with header_only).
Header parse_header(std::span<const std::byte> bytes, const Options& opt = {});

// Path as UTF-8, for messages.
std::string path_text(const std::filesystem::path& p);

}  // namespace eng::gguf
