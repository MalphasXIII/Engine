// Writes GGUF bytes for tests, valid or deliberately wrong.
#pragma once
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>

#include "eng/gguf/header.h"

class GgufBuilder {
public:
    template <class T>
    static void put(std::string& s, T v) {
        s.append(reinterpret_cast<const char*>(&v), sizeof v);
    }
    static void put_string(std::string& s, std::string_view v) {
        put<std::uint64_t>(s, v.size());
        s += v;
    }

    template <class T>
    GgufBuilder& kv(std::string_view key, eng::gguf::ValueType t, T v) {
        begin(key, t);
        put(kv_, v);
        return *this;
    }
    GgufBuilder& u32(std::string_view key, std::uint32_t v) { return kv(key, eng::gguf::ValueType::U32, v); }
    GgufBuilder& str(std::string_view key, std::string_view v) {
        begin(key, eng::gguf::ValueType::String);
        put_string(kv_, v);
        return *this;
    }
    template <class T>
    GgufBuilder& array(std::string_view key, eng::gguf::ValueType elem, const std::vector<T>& v) {
        begin(key, eng::gguf::ValueType::Array);
        put(kv_, static_cast<std::uint32_t>(elem));
        put<std::uint64_t>(kv_, v.size());
        for (const T& x : v) put(kv_, x);
        return *this;
    }
    GgufBuilder& strings(std::string_view key, const std::vector<std::string>& v) {
        begin(key, eng::gguf::ValueType::Array);
        put(kv_, static_cast<std::uint32_t>(eng::gguf::ValueType::String));
        put<std::uint64_t>(kv_, v.size());
        for (const std::string& x : v) put_string(kv_, x);
        return *this;
    }
    GgufBuilder& tensor(std::string_view name, const std::vector<std::uint64_t>& dims, std::uint32_t type, std::uint64_t offset) {
        put_string(tensors_, name);
        put(tensors_, static_cast<std::uint32_t>(dims.size()));
        for (std::uint64_t d : dims) put(tensors_, d);
        put(tensors_, type);
        put(tensors_, offset);
        ++n_tensors_;
        return *this;
    }
    // Header, padding, then `data_bytes` zero bytes.
    std::string build(std::size_t data_bytes = 0, std::uint32_t alignment = 32) const {
        std::string s = "GGUF";
        put<std::uint32_t>(s, 3);
        put(s, n_tensors_);
        put(s, n_kv_);
        s += kv_ + tensors_;
        while (s.size() % alignment) s += '\0';
        s.append(data_bytes, '\0');
        return s;
    }

private:
    void begin(std::string_view key, eng::gguf::ValueType t) {
        put_string(kv_, key);
        put(kv_, static_cast<std::uint32_t>(t));
        ++n_kv_;
    }
    std::string kv_, tensors_;
    std::uint64_t n_kv_ = 0, n_tensors_ = 0;
};

inline eng::gguf::Header parse_bytes(const std::string& s, const eng::gguf::Options& opt = {}) {
    return eng::gguf::parse_header({reinterpret_cast<const std::byte*>(s.data()), s.size()}, opt);
}
