#include "eng/model/sources.h"

#include <windows.h>

#include <algorithm>
#include <string>

namespace eng::model {

CachedFileReader::CachedFileReader(const gguf::Model& model) {
    for (const auto& f : model.files()) paths_.push_back(f.path);
}

void CachedFileReader::read(std::span<const FileRead> reads) {
    std::unique_ptr<void, decltype(&CloseHandle)> file(nullptr, CloseHandle);
    std::uint32_t opened = 0;
    for (FileRead r : reads) {
        const std::filesystem::path& path = paths_.at(r.file);
        if (!file || opened != r.file) {
            const HANDLE h = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, 0, nullptr);
            if (h == INVALID_HANDLE_VALUE) throw gguf::Error("cannot open " + gguf::path_text(path));
            file.reset(h);
            opened = r.file;
        }
        auto* dst = static_cast<std::uint8_t*>(r.out);
        while (r.size > 0) {
            OVERLAPPED at{};
            at.Offset = static_cast<DWORD>(r.offset);
            at.OffsetHigh = static_cast<DWORD>(r.offset >> 32);
            const DWORD want = static_cast<DWORD>(std::min<std::uint64_t>(r.size, 1u << 26));
            DWORD got = 0;
            if (!ReadFile(file.get(), dst, want, &got, &at) || got == 0)
                throw gguf::Error("cannot read " + std::to_string(r.size) + " bytes at " + std::to_string(r.offset) + " in " +
                                  gguf::path_text(path));
            dst += got;
            r.offset += got;
            r.size -= got;
        }
    }
}

quant::Type quant_type(const gguf::Tensor& t) {
    const quant::TypeTraits* traits = quant::type_traits(static_cast<std::uint32_t>(t.type));
    if (!traits) throw gguf::Error(t.name + ": no decoder for type " + gguf::type_name(t.type));
    return traits->id;
}

ExpertWeights FileExpertProvider::get(int layer, int expert) {
    const std::string blk = "blk." + std::to_string(layer) + ".ffn_";
    const gguf::Tensor* parts[3] = {&model_.at(blk + "gate_exps.weight"), &model_.at(blk + "up_exps.weight"),
                                    &model_.at(blk + "down_exps.weight")};
    std::size_t total = 0;
    for (const gguf::Tensor* t : parts) total += t->expert_size;
    const auto bytes = std::make_shared<std::vector<std::uint8_t>>(total);
    ExpertWeights w;
    WeightSlice* slices[3] = {&w.gate, &w.up, &w.down};
    std::uint8_t* at = bytes->data();
    FileRead reads[3];
    for (int i = 0; i < 3; ++i) {
        const gguf::FileRange r = gguf::Model::expert(*parts[i], static_cast<std::uint32_t>(expert));
        reads[i] = {r.file, r.offset, r.size, at};
        *slices[i] = {quant_type(*parts[i]), at};
        at += r.size;
    }
    files_->read(reads);
    w.hold = bytes;
    return w;
}

FileEngramProvider::FileEngramProvider(const gguf::Model& model, std::shared_ptr<FileReader> files)
    : table_(model.at("per_layer_token_embd.weight")), files_(std::move(files)) {
    if (table_.dims.size() != 2) throw gguf::Error("the Engram table is not a matrix");
    row_bytes_ = quant::row_bytes(quant_type(table_), static_cast<std::int64_t>(table_.dims[0]));
}

void FileEngramProvider::read(std::span<const std::uint64_t> rows, float* out) {
    std::vector<std::uint8_t> raw(rows.size() * row_bytes_);
    std::vector<FileRead> reads;
    for (std::uint64_t row : rows) {
        if (row >= table_.dims[1]) throw gguf::Error("Engram row " + std::to_string(row) + " is out of range");
        const auto size = static_cast<std::uint64_t>(row_bytes_);
        reads.push_back({table_.file, table_.offset + row * size, size, raw.data() + reads.size() * size});
    }
    files_->read(reads);
    const std::size_t width = static_cast<std::size_t>(table_.dims[0]);
    for (std::size_t i = 0; i < rows.size(); ++i)
        quant::decode_row(quant_type(table_), raw.data() + i * row_bytes_, out + i * width, static_cast<std::int64_t>(width));
}

}  // namespace eng::model
