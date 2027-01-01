#include "eng/gguf/header.h"

#include <windows.h>

#include <algorithm>
#include <bit>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <unordered_set>

namespace eng::gguf {

static_assert(std::endian::native == std::endian::little, "GGUF v3 little-endian files only");

namespace {

constexpr std::uint64_t kMaxKeyBytes = 65535;
constexpr std::uint64_t kMaxTensorNameBytes = 1024;
constexpr std::uint32_t kMaxDims = 4;

// Smallest encoding of an element, used to reject impossible counts before allocating.
std::uint64_t min_encoded_size(ValueType t) {
    switch (t) {
        case ValueType::U8: case ValueType::I8: case ValueType::Bool: return 1;
        case ValueType::U16: case ValueType::I16: return 2;
        case ValueType::U32: case ValueType::I32: case ValueType::F32: return 4;
        default: return 8;
    }
}

// Quotes untrusted text for an error message: printable ASCII only, bounded length.
std::string quote_text(std::string_view s) {
    std::string out = "'";
    for (char c : s.substr(0, 80)) out += (c >= 0x20 && c < 0x7F) ? c : '?';
    if (s.size() > 80) out += "...";
    return out + "'";
}

class Reader {
public:
    virtual ~Reader() = default;

    std::uint64_t position() const { return pos_; }
    std::uint64_t remaining() const { return limit_ - pos_; }

    void read(void* dst, std::uint64_t n, const char* what) {
        require(n, what);
        fetch(pos_, dst, static_cast<std::size_t>(n));
        pos_ += n;
    }

    template <class T>
    T get(const char* what) {
        T v;
        read(&v, sizeof v, what);
        return v;
    }

    std::string string(std::uint64_t max_len, const char* what) {
        const auto n = get<std::uint64_t>(what);
        if (n > max_len)
            throw Error(std::string(what) + ": length " + std::to_string(n) + " exceeds the limit of " + std::to_string(max_len));
        require(n, what);
        std::string s(static_cast<std::size_t>(n), '\0');
        read(s.data(), n, what);
        return s;
    }

    void require(std::uint64_t n, const char* what) const {
        if (n <= remaining()) return;
        const std::string where = " while reading " + std::string(what) + " at byte " + std::to_string(pos_) + " (needs " +
                                  std::to_string(n) + " bytes, " + std::to_string(remaining()) + " left)";
        throw Error((capped_ ? "header exceeds max_header_bytes" : "truncated file") + where);
    }

protected:
    Reader(std::uint64_t file_size, std::uint64_t cap) : limit_(std::min(file_size, cap)), capped_(cap < file_size) {}
    virtual void fetch(std::uint64_t at, void* dst, std::size_t n) = 0;

private:
    std::uint64_t pos_ = 0;
    std::uint64_t limit_;
    bool capped_;
};

class MemoryReader final : public Reader {
public:
    MemoryReader(std::span<const std::byte> b, std::uint64_t cap) : Reader(b.size(), cap), bytes_(b) {}

private:
    void fetch(std::uint64_t at, void* dst, std::size_t n) override {
        if (n) std::memcpy(dst, bytes_.data() + at, n);
    }
    std::span<const std::byte> bytes_;
};

// Reads forward only, through its own buffer, so that parsing many small fields stays cheap.
// It bypasses the Windows file cache: as long as the cache knows a file, Windows may serve the
// engine's own direct reads of that file one at a time (measured: 384 Engram rows in 220 ms, not 5).
class FileReader final : public Reader {
public:
    FileReader(const std::filesystem::path& p, std::uint64_t file_size, std::uint64_t cap, bool keep_cached)
        : Reader(file_size, cap),
          file_(CreateFileW(p.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                            (keep_cached ? 0 : FILE_FLAG_NO_BUFFERING) | FILE_FLAG_SEQUENTIAL_SCAN, nullptr)),
          buffer_(static_cast<char*>(::operator new(kBuffer, std::align_val_t(kSector)))) {
        if (file_.get() == INVALID_HANDLE_VALUE) throw Error("cannot open file");
    }

private:
    void fetch(std::uint64_t, void* dst, std::size_t n) override {
        auto* out = static_cast<char*>(dst);
        while (n > 0) {
            if (used_ == filled_) {
                DWORD got = 0;
                if (!ReadFile(file_.get(), buffer_.get(), kBuffer, &got, nullptr)) got = 0;
                filled_ = got;
                used_ = 0;
                if (filled_ == 0) throw Error("read error at byte " + std::to_string(position()));
            }
            const std::size_t k = std::min(n, filled_ - used_);
            std::memcpy(out, buffer_.get() + used_, k);
            used_ += k;
            out += k;
            n -= k;
        }
    }
    static constexpr DWORD kBuffer = 1 << 18;
    static constexpr std::size_t kSector = 4096;
    struct Close {
        void operator()(void* h) const { if (h != INVALID_HANDLE_VALUE) CloseHandle(h); }
    };
    struct Free {
        void operator()(char* b) const { ::operator delete(b, std::align_val_t(kSector)); }
    };
    std::unique_ptr<void, Close> file_;
    std::unique_ptr<char, Free> buffer_;
    std::size_t used_ = 0, filled_ = 0;
};

ValueType read_value_type(Reader& r) {
    const auto t = r.get<std::uint32_t>("value type");
    if (t > static_cast<std::uint32_t>(ValueType::F64)) throw Error("unknown metadata value type " + std::to_string(t));
    return static_cast<ValueType>(t);
}

bool read_bool(Reader& r) {
    const auto b = r.get<std::uint8_t>("bool");
    if (b > 1) throw Error("invalid bool byte " + std::to_string(b));
    return b != 0;
}

std::uint64_t read_unsigned(Reader& r, ValueType t) {
    switch (t) {
        case ValueType::U8: return r.get<std::uint8_t>("u8");
        case ValueType::U16: return r.get<std::uint16_t>("u16");
        case ValueType::U32: return r.get<std::uint32_t>("u32");
        default: return r.get<std::uint64_t>("u64");
    }
}

std::int64_t read_signed(Reader& r, ValueType t) {
    switch (t) {
        case ValueType::I8: return r.get<std::int8_t>("i8");
        case ValueType::I16: return r.get<std::int16_t>("i16");
        case ValueType::I32: return r.get<std::int32_t>("i32");
        default: return r.get<std::int64_t>("i64");
    }
}

double read_real(Reader& r, ValueType t) {
    return t == ValueType::F32 ? static_cast<double>(r.get<float>("f32")) : r.get<double>("f64");
}

enum class Kind { Unsigned, Signed, Real, Bool, String, Array };

Kind kind_of(ValueType t) {
    switch (t) {
        case ValueType::U8: case ValueType::U16: case ValueType::U32: case ValueType::U64: return Kind::Unsigned;
        case ValueType::I8: case ValueType::I16: case ValueType::I32: case ValueType::I64: return Kind::Signed;
        case ValueType::F32: case ValueType::F64: return Kind::Real;
        case ValueType::Bool: return Kind::Bool;
        case ValueType::String: return Kind::String;
        default: return Kind::Array;
    }
}

template <class T, class F>
std::vector<T> read_elements(std::uint64_t n, F&& one) {
    std::vector<T> v;
    v.reserve(static_cast<std::size_t>(std::min<std::uint64_t>(n, 1 << 20)));
    for (std::uint64_t i = 0; i < n; ++i) v.push_back(one());
    return v;
}

Value read_value(Reader& r) {
    Value v;
    v.type = read_value_type(r);
    constexpr std::uint64_t any = std::numeric_limits<std::uint64_t>::max();
    switch (kind_of(v.type)) {
        case Kind::Unsigned: v.data = read_unsigned(r, v.type); return v;
        case Kind::Signed: v.data = read_signed(r, v.type); return v;
        case Kind::Real: v.data = read_real(r, v.type); return v;
        case Kind::Bool: v.data = read_bool(r); return v;
        case Kind::String: v.data = r.string(any, "string value"); return v;
        case Kind::Array: break;
    }
    const ValueType e = v.elem_type = read_value_type(r);
    const auto n = r.get<std::uint64_t>("array length");
    if (n > r.remaining() / min_encoded_size(e))
        throw Error("array of " + std::to_string(n) + " " + value_type_name(e) + " does not fit in the remaining " +
                    std::to_string(r.remaining()) + " header bytes (truncated or corrupt file)");
    switch (kind_of(e)) {
        case Kind::Unsigned: v.data = read_elements<std::uint64_t>(n, [&] { return read_unsigned(r, e); }); break;
        case Kind::Signed: v.data = read_elements<std::int64_t>(n, [&] { return read_signed(r, e); }); break;
        case Kind::Real: v.data = read_elements<double>(n, [&] { return read_real(r, e); }); break;
        case Kind::Bool: v.data = read_elements<bool>(n, [&] { return read_bool(r); }); break;
        case Kind::String: v.data = read_elements<std::string>(n, [&] { return r.string(any, "string element"); }); break;
        case Kind::Array: throw Error("nested arrays are not supported");
    }
    return v;
}

TensorInfo read_tensor_info(Reader& r) {
    TensorInfo t;
    t.name = r.string(kMaxTensorNameBytes, "tensor name");
    if (t.name.empty()) throw Error("empty tensor name");
    const auto fail = [&](const std::string& m) -> Error { return Error("tensor " + quote_text(t.name) + ": " + m); };
    const auto n_dims = r.get<std::uint32_t>("dimension count");
    if (n_dims == 0 || n_dims > kMaxDims) throw fail("invalid dimension count " + std::to_string(n_dims));
    for (std::uint32_t i = 0; i < n_dims; ++i) {
        t.dims.push_back(r.get<std::uint64_t>("dimension"));
        if (t.dims.back() == 0) throw fail("dimension " + std::to_string(i) + " is zero");
    }
    const auto id = r.get<std::uint32_t>("tensor type");
    const TypeTraits* tr = type_traits(id);
    if (!tr) throw fail("unknown tensor type id " + std::to_string(id));
    t.type = tr->type;
    if (t.dims[0] % tr->block_elems != 0)
        throw fail("first dimension " + std::to_string(t.dims[0]) + " is not a multiple of the " + tr->name + " block size " +
                   std::to_string(tr->block_elems));
    const auto size = tensor_bytes(t.type, t.dims);
    if (!size) throw fail("byte size overflows 64 bits");
    t.size = *size;
    t.offset = r.get<std::uint64_t>("tensor offset");  // relative here, made absolute once the header ends
    return t;
}

void place_tensors(Header& h, bool header_only) {
    std::vector<const TensorInfo*> order;
    order.reserve(h.tensors.size());
    for (TensorInfo& t : h.tensors) {
        const auto fail = [&](const std::string& m) -> Error { return Error("tensor " + quote_text(t.name) + ": " + m); };
        if (t.offset % h.alignment != 0) throw fail("offset " + std::to_string(t.offset) + " is not aligned to " + std::to_string(h.alignment));
        const auto begin = checked_add(h.data_offset, t.offset);
        const auto end = begin ? checked_add(*begin, t.size) : std::nullopt;
        if (!end) throw fail("offset overflows 64 bits");
        if (!header_only && *end > h.file_size)
            throw fail("data ends at byte " + std::to_string(*end) + " but the file has " + std::to_string(h.file_size) + " bytes (truncated file)");
        t.offset = *begin;
        order.push_back(&t);
    }
    std::sort(order.begin(), order.end(), [](auto* a, auto* b) { return a->offset < b->offset; });
    for (std::size_t i = 1; i < order.size(); ++i)
        if (order[i - 1]->offset + order[i - 1]->size > order[i]->offset)
            throw Error("tensors " + quote_text(order[i - 1]->name) + " and " + quote_text(order[i]->name) + " overlap");
}

Header parse(Reader& r, std::uint64_t file_size, const Options& opt) {
    Header h;
    h.file_size = file_size;
    char magic[4];
    r.read(magic, 4, "magic");
    if (std::memcmp(magic, "GGUF", 4) != 0) throw Error("not a GGUF file (bad magic)");
    h.version = r.get<std::uint32_t>("version");
    if (h.version != 3)
        throw Error(h.version == 0x03000000u ? "big-endian GGUF files are not supported"
                                             : "unsupported GGUF version " + std::to_string(h.version) + " (expected 3)");
    const auto n_tensors = r.get<std::uint64_t>("tensor count");
    const auto n_kv = r.get<std::uint64_t>("metadata count");
    // Smallest metadata entry: length 8 + key 1 + type 4 + value 1. Smallest tensor info: 8 + 1 + 4 + 8 + 4 + 8.
    if (n_kv > r.remaining() / 14) throw Error("metadata count " + std::to_string(n_kv) + " cannot fit in the header (truncated or corrupt file)");
    if (n_tensors > r.remaining() / 33) throw Error("tensor count " + std::to_string(n_tensors) + " cannot fit in the header (truncated or corrupt file)");

    for (std::uint64_t i = 0; i < n_kv; ++i) {
        std::string key = r.string(kMaxKeyBytes, "metadata key");
        if (key.empty()) throw Error("empty metadata key");
        try {
            h.metadata.add(key, read_value(r));
        } catch (const Error& e) {
            throw Error("metadata " + quote_text(key) + ": " + e.what());
        }
    }
    if (const Value* a = h.metadata.find("general.alignment")) {
        const std::uint64_t v = a->as_uint();
        if (v > (1u << 30) || !std::has_single_bit(v)) throw Error("general.alignment " + std::to_string(v) + " is not a valid power of two");
        h.alignment = static_cast<std::uint32_t>(v);
    }
    std::unordered_set<std::string> names;
    for (std::uint64_t i = 0; i < n_tensors; ++i) {
        h.tensors.push_back(read_tensor_info(r));
        if (!names.insert(h.tensors.back().name).second) throw Error("duplicate tensor name " + quote_text(h.tensors.back().name));
    }
    const std::uint64_t mask = h.alignment - 1;
    h.data_offset = (r.position() + mask) & ~mask;  // position is bounded by max_header_bytes or the file size
    place_tensors(h, opt.header_only);
    return h;
}

[[noreturn]] void bad_type(const Value& v, const char* wanted) {
    throw Error(std::string("metadata value is ") + value_type_name(v.type) + ", expected " + wanted);
}

template <class T>
const T& expect(const Value& v, const char* wanted) {
    if (const T* p = std::get_if<T>(&v.data)) return *p;
    bad_type(v, wanted);
}

std::int64_t to_signed(std::uint64_t u) {
    if (u > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) throw Error("integer " + std::to_string(u) + " exceeds the i64 range");
    return static_cast<std::int64_t>(u);
}

}  // namespace

const char* value_type_name(ValueType t) noexcept {
    static constexpr const char* names[] = {"u8", "i8", "u16", "i16", "u32", "i32", "f32", "bool", "string", "array", "u64", "i64", "f64"};
    const auto i = static_cast<std::uint32_t>(t);
    return i < std::size(names) ? names[i] : "unknown";
}

std::uint64_t Value::as_uint() const {
    if (const auto* u = std::get_if<std::uint64_t>(&data)) return *u;
    const std::int64_t i = expect<std::int64_t>(*this, "an integer");
    if (i < 0) throw Error("integer " + std::to_string(i) + " is negative");
    return static_cast<std::uint64_t>(i);
}
std::int64_t Value::as_int() const {
    if (const auto* u = std::get_if<std::uint64_t>(&data)) return to_signed(*u);
    return expect<std::int64_t>(*this, "an integer");
}
double Value::as_float() const { return expect<double>(*this, "a float"); }
bool Value::as_bool() const { return expect<bool>(*this, "a bool"); }
const std::string& Value::as_string() const { return expect<std::string>(*this, "a string"); }
std::vector<std::int64_t> Value::as_int_array() const {
    if (const auto* u = std::get_if<std::vector<std::uint64_t>>(&data)) {
        std::vector<std::int64_t> out;
        out.reserve(u->size());
        for (std::uint64_t x : *u) out.push_back(to_signed(x));
        return out;
    }
    return expect<std::vector<std::int64_t>>(*this, "an integer array");
}
const std::vector<double>& Value::as_float_array() const { return expect<std::vector<double>>(*this, "a float array"); }
const std::vector<bool>& Value::as_bool_array() const { return expect<std::vector<bool>>(*this, "a bool array"); }
const std::vector<std::string>& Value::as_string_array() const { return expect<std::vector<std::string>>(*this, "a string array"); }
std::size_t Value::array_size() const {
    if (type != ValueType::Array) bad_type(*this, "an array");
    return std::visit([](const auto& d) -> std::size_t {
        if constexpr (requires { d.size(); }) return d.size();
        else return 0;
    }, data);
}

const Value* Metadata::find(std::string_view key) const {
    const auto it = index_.find(std::string(key));
    return it == index_.end() ? nullptr : &entries_[it->second].second;
}
const Value& Metadata::at(std::string_view key) const {
    if (const Value* v = find(key)) return *v;
    throw Error("missing metadata key " + quote_text(key));
}
void Metadata::add(std::string key, Value v) {
    if (!index_.emplace(key, entries_.size()).second) throw Error("duplicate metadata key");
    entries_.emplace_back(std::move(key), std::move(v));
}

Header parse_header(std::span<const std::byte> bytes, const Options& opt) {
    MemoryReader r(bytes, opt.max_header_bytes);
    return parse(r, bytes.size(), opt);
}

std::string path_text(const std::filesystem::path& p) {
    const std::u8string s = p.u8string();
    return {s.begin(), s.end()};
}

Header read_header(const std::filesystem::path& file, const Options& opt) {
    try {
        std::error_code ec;
        const std::uint64_t size = std::filesystem::file_size(file, ec);
        if (ec) throw Error("cannot open file: " + ec.message());
        FileReader r(file, size, opt.max_header_bytes, opt.keep_cached);
        return parse(r, size, opt);
    } catch (const Error& e) {
        throw Error(path_text(file) + ": " + e.what());
    }
}

}  // namespace eng::gguf
