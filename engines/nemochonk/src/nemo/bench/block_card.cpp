// The products of the card for many positions at once (block.comp): right against decoded weights, then timed.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

#include "../src/columns.h"
#include "quant/quant.h"
#include "shaders_embedded.h"
#include "vk/device.h"
#include "vk/transfer.h"

using namespace eng;
using namespace eng::nemo;
using u32 = std::uint32_t;
using u64 = std::uint64_t;
namespace {
void must(const vk::Status& s) { if (!s.ok()) throw std::runtime_error(s.msg); }
template <class T> T must(vk::Result<T> r) { must(r.status()); return std::move(*r); }
struct Push { u64 w, x, y, use; u32 rows, cols, row_bytes, npos; float up; };
struct Kind { const char* name; u32 type; quant::Type q; u32 rows, cols; };
}  // namespace

int main() try {
    auto d = must(vk::Device::create());
    if (d->info().matrices.empty()) { std::printf("no cooperative matrices\n"); return 0; }
    auto copy = must(vk::Transfers::create(*d, 2, 16ull << 20));
    std::mt19937 r(1);
    std::normal_distribution<float> g;
    constexpr u32 kMost = 512, kCopies = 8;                // copies of the matrix, so that it comes from the VRAM
    bool bad = false;
    for (const Kind k : {Kind{"Q8_0 3072 -> 4096", 8, quant::Type::Q8_0, 4096, 3072}, {"MXFP4 768 -> 4096", 39, quant::Type::MXFP4, 4096, 768}, {"columns 4096 -> 768", 103, quant::Type::MXFP4, 768, 4096}, {"F32 3072 -> 512", 0, quant::Type::F32, 512, 3072}}) {
        const u64 row = k.type == 0 ? k.cols * 4 : k.type == 8 ? k.cols / 32 * 34 : k.cols / 32 * 17, bytes = row * k.rows;
        std::vector<std::uint8_t> w(bytes);
        for (u64 i = 0; i < bytes; ++i) w[i] = static_cast<std::uint8_t>(r());
        if (k.type == 0) for (u64 i = 0; i < bytes / 4; ++i) { const float v = g(r) * .02f; std::memcpy(&w[4 * i], &v, 4); }
        if (k.type == 8) for (u64 i = 0; i < bytes; i += 34) { const std::uint16_t v = static_cast<std::uint16_t>(0x0800 + r() % 0x400); std::memcpy(&w[i], &v, 2); }
        if (k.q == quant::Type::MXFP4) for (u64 i = 0; i < bytes; i += 17) w[i] = static_cast<std::uint8_t>(115 + r() % 6);
        std::vector<std::uint8_t> sent = w;
        if (k.type == 103) columns::from_rows(w.data(), sent.data());
        std::vector<float> x(u64{kMost} * k.cols);
        for (float& v : x) v = g(r);
        std::vector<std::uint16_t> xh(x.size());
        for (std::size_t i = 0; i < x.size(); ++i) {       // to F16 by way of the exact value of what is sent
            const float a = std::fabs(x[i]) * 4096;
            int e = 0;
            const float m = std::frexp(std::max(a, 1e-3f), &e);   // [0.5, 1)
            const int q = std::min(2047, static_cast<int>(std::lround(m * 2048)));
            const int expo = e - 12 + 14;
            if (expo <= 0) { xh[i] = 0, x[i] = 0; continue; }
            xh[i] = static_cast<std::uint16_t>((x[i] < 0 ? 0x8000 : 0) | expo << 10 | (q - 1024));
            x[i] = std::copysign(std::ldexp(static_cast<float>(q), e - 12 - 11), x[i]);
        }
        auto wb = must(d->buffer(bytes * kCopies, vk::Memory::Device)), xb = must(d->buffer(xh.size() * 2, vk::Memory::Device));
        auto yb = must(d->buffer(u64{kMost} * k.rows * 4, vk::Memory::Device)), back = must(d->buffer(yb.size(), vk::Memory::Readback));
        for (u32 i = 0; i < kCopies; ++i) must(copy.upload(wb, i * bytes, sent.data(), bytes));
        must(copy.upload(xb, 0, xh.data(), xh.size() * 2));
        must(d->wait(must(copy.flush())));
        auto cmd = must(d->cmd(0));
        for (u32 P : {16u, 32u, 64u}) {
            auto pipe = must(d->pipeline({spirv_block, sizeof(Push), {{0, k.type}, {1, P}, {2, 0}}, 64, "block"}));
            for (u32 n : {16u, 64u, 256u, 512u}) {
                if (n < P) continue;
                std::vector<double> t;
                for (int turn = 0; turn < 12; ++turn) {
                    must(cmd.begin());
                    cmd.timestamp(0);
                    for (u32 i = 0; i < kCopies; ++i) {
                        const Push p{wb.address() + (kCopies - 1 - i) * bytes, xb.address(), yb.address(), 0, k.rows, k.cols, static_cast<u32>(row), n, 1.0f};
                        cmd.dispatch(pipe, &p, sizeof p, k.rows / 64, (n + P - 1) / P);
                    }
                    cmd.barrier();
                    cmd.timestamp(1);
                    if (!turn) cmd.copy(yb, 0, back, 0, u64{n} * k.rows * 4);
                    must(cmd.end());
                    must(d->wait(must(d->submit(0, cmd))));
                    t.push_back(must(cmd.seconds(0, 1)));
                    if (!turn) {
                        const float* y = static_cast<const float*>(back.mapped());
                        std::vector<float> line(k.cols);
                        double worst = 0, size = 0;
                        for (u32 i = 0; i < k.rows; i += 61) {
                            if (k.type == 0) std::memcpy(line.data(), &w[i * row], row);
                            else quant::decode_row(k.q, &w[i * row], line.data(), k.cols);
                            for (u32 p = 0; p < n; p += 7) {
                                double s = 0;
                                for (u32 c = 0; c < k.cols; ++c) s += double{line[c]} * x[u64{p} * k.cols + c];
                                worst = std::max(worst, std::fabs(s - y[u64{p} * k.rows + i])), size = std::max(size, std::fabs(s));
                            }
                        }
                        if (!(worst / size < 2e-3)) bad = true, std::printf("WRONG %.2e: ", worst / size);
                    }
                }
                std::sort(t.begin(), t.end());
                const double s = t[t.size() / 2], mac = double{kCopies} * k.rows * k.cols * n;
                std::printf("%s, P %2u, %3u positions: %.2f TMAC/s, %.0f GB/s of weights\n", k.name, P, n, mac / s / 1e12, double(kCopies * bytes) / s / 1e9);
            }
        }
    }
    {   // weights already in F16: only the speed of the products
        auto wb = must(d->buffer(512ull << 20, vk::Memory::Device)), xb = must(d->buffer(16ull << 20, vk::Memory::Device)), yb = must(d->buffer(64ull << 20, vk::Memory::Device));
        auto cmd = must(d->cmd(0));
        must(cmd.begin()), cmd.fill(wb, 0, wb.size(), 0), cmd.fill(xb, 0, xb.size(), 0), must(cmd.end()), must(d->wait(must(d->submit(0, cmd))));
        for (auto [rows, cols] : {std::pair{4096u, 3072u}, {4096u, 768u}, {768u, 4096u}})
            for (auto [R, P] : {std::pair{64u, 16u}, {64u, 32u}, {64u, 64u}, {64u, 128u}, {32u, 256u}, {128u, 64u}, {128u, 128u}, {64u, 256u}}) for (u32 panels = 0; panels < 4; ++panels) {
                auto pipe = must(d->pipeline({spirv_product, 36, {{1, P}, {2, R}, {3, 0}, {4, panels}}, 64, "product"}));
                const u32 n = 512, copies = 12;
                std::vector<double> t;
                for (int turn = 0; turn < 12; ++turn) {
                    must(cmd.begin());
                    cmd.timestamp(0);
                    for (u32 i = 0; i < copies; ++i) {
                        const struct { u64 w, x, y; u32 rows, cols; float scale; } p{wb.address() + i * u64{rows} * cols * 2, xb.address(), yb.address(), rows, cols, 1.0f};
                        cmd.dispatch(pipe, &p, 36, rows / R, n / P);
                    }
                    cmd.barrier(), cmd.timestamp(1);
                    must(cmd.end()), must(d->wait(must(d->submit(0, cmd))));
                    t.push_back(must(cmd.seconds(0, 1)));
                }
                std::sort(t.begin(), t.end());
                std::printf("F16 %u -> %u, %u rows by %u positions, panels %u: %.2f TMAC/s\n", cols, rows, R, P, panels, double{copies} * rows * cols * n / t[t.size() / 2] / 1e12);
            }
    }
    std::printf(bad ? "FAILED\n" : "passed\n");
    return bad;
} catch (const std::exception& e) { std::printf("error: %s\n", e.what()); return 1; }
