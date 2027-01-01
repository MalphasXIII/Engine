// Where the large weights come from. A RAM/VRAM/SSD cache replaces the file versions below by
// implementing the same interfaces.
#pragma once
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <vector>

#include "eng/gguf/model.h"
#include "quant/quant.h"

namespace eng::model {

struct WeightSlice {
    quant::Type type = quant::Type::F32;
    const std::uint8_t* data = nullptr;
};

// The three matrices of one expert, rows first: gate and up are [ffn_dim][dim], down is [dim][ffn_dim].
struct ExpertWeights {
    WeightSlice gate, up, down;
    std::shared_ptr<const void> hold;  // keeps the three slices valid while a copy exists
};

class ExpertProvider {
public:
    virtual ~ExpertProvider() = default;
    // Announces, before the get() calls, every expert the current pass uses in a layer: distinct, ascending.
    virtual void request(int layer, std::span<const std::int32_t> experts) { (void)layer, (void)experts; }
    virtual ExpertWeights get(int layer, int expert) = 0;
};

class EngramProvider {
public:
    virtual ~EngramProvider() = default;
    // Decoded table rows, in the order of `rows`, written one after the other.
    virtual void read(std::span<const std::uint64_t> rows, float* out) = 0;
};

struct FileRead {
    std::uint32_t file = 0;  // index into gguf::Model::files()
    std::uint64_t offset = 0;
    std::uint64_t size = 0;
    void* out = nullptr;
};

// The only way this library reads tensor data. The engine can implement it over eng_io.
class FileReader {
public:
    virtual ~FileReader() = default;
    // Fills all destinations, in any order. Thread-safe. Throws when a range cannot be read entirely.
    virtual void read(std::span<const FileRead> reads) = 0;
    void read(const FileRead& one) { read({&one, 1}); }
};

// Ordinary cached reads. The file is closed again when read() returns: an idle cached handle, or a
// mapping, makes the unbuffered reads of eng_io on the same file several times slower.
class CachedFileReader : public FileReader {
public:
    explicit CachedFileReader(const gguf::Model& model);
    using FileReader::read;
    void read(std::span<const FileRead> reads) override;

private:
    std::vector<std::filesystem::path> paths_;
};

// Reads an expert from its shard at each get(); keeps nothing.
class FileExpertProvider : public ExpertProvider {
public:
    // `model` must outlive the provider.
    FileExpertProvider(const gguf::Model& model, std::shared_ptr<FileReader> files) : model_(model), files_(std::move(files)) {}
    ExpertWeights get(int layer, int expert) override;

private:
    const gguf::Model& model_;
    std::shared_ptr<FileReader> files_;
};

// Reads the requested rows of per_layer_token_embd.weight; keeps nothing.
class FileEngramProvider : public EngramProvider {
public:
    FileEngramProvider(const gguf::Model& model, std::shared_ptr<FileReader> files);
    void read(std::span<const std::uint64_t> rows, float* out) override;

private:
    gguf::Tensor table_;
    std::int64_t row_bytes_ = 0;
    std::shared_ptr<FileReader> files_;
};

// The quant library's name for a GGUF type. Throws gguf::Error when it has no decoder.
quant::Type quant_type(const gguf::Tensor& t);

}  // namespace eng::model
