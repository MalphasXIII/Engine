# Contrat de module : `gmodel`

Tu écris un module complet d'un moteur d'inférence local pour un grand modèle MoE (40 couches, 384 experts par couche, 6 actifs par token) sous Windows 11. Ce document contient tout ce qu'il te faut : le reste utile du projet est dans l'archive jointe.

## Règles générales

- Langage : C++20, MSVC 19.44 (Visual Studio Build Tools 2022), CMake 3.28 ou plus, Ninja. Doit compiler sans avertissement avec `/W4 /permissive- /utf-8 /EHsc`. Bibliothèque standard seulement, plus `<immintrin.h>` si utile. Tout usage d'AVX2 ou d'AVX-512 passe par une détection CPUID, avec une version scalaire qui donne le même résultat. API Win32 autorisée. Toute cible qui inclut `<windows.h>` définit elle-même `NOMINMAX` et `WIN32_LEAN_AND_MEAN` dans son CMakeLists.txt, en privé. Shaders en GLSL 4.60, compilés en SPIR-V pour Vulkan 1.3 par `glslc`, au moment de la compilation du projet, comme dans `src/vk/CMakeLists.txt`. API graphique : Vulkan seulement, à travers `eng_vk`. Aucun appel Vulkan direct.
- Code entièrement original. Ne copie et n'adapte aucun code venant d'un autre moteur d'inférence (llama.cpp, ggml, vLLM, Strata, etc.).
- Machine cible : Xeon W-2123 (4 cœurs, 8 threads, AVX2 et AVX-512F/BW/DQ/VL, pas de VNNI), 64 Go de RAM, Radeon RX 7600 XT 16 Go. Pas de CUDA, HIP ni Python.
- L'interface publique ci-dessous est figée : mêmes noms, mêmes types, mêmes signatures. Tu peux ajouter du privé, rien changer au public. Si un point te semble impossible ou ambigu, garde l'interface et signale-le dans le README.
- **Tu ne peux rien exécuter sur la machine cible. La compilation, les tests et les mesures seront faits ici, par nous.** Livre donc le code source de tous les tests avec le module, prêts à lancer. N'écris jamais qu'un test passe ou qu'une vitesse est atteinte.
- Livre tous les fichiers en entier, chacun précédé de son chemin, ou une archive zip. Aucun « reste inchangé », aucun TODO, aucune fonction vide, aucun résultat simulé présenté comme réel.
- Commentaires et identifiants en anglais, README en français. Le README contient : les choix de conception, les commandes de compilation et de test, la liste de tes hypothèses sur la machine ou l'interface, et les points dont tu doutes.

## 0. L'archive jointe

Ce contrat est accompagné de `kroll-engine-sources.zip`, les vraies sources du projet. Ouvre-la avant d'écrire. Elle fait foi pour tout ce qui existe déjà : utilise les vrais noms, les vraies signatures et les vraies unités, sans rien supposer.

Les fichiers à lire pour ce module :

- `src/model/src/transformer.cpp` et `src/model/README.md` : l'ordre exact des calculs. Ton graphe doit donner la même chose.
- `src/model/include/eng/model/{config,sources,transformer}.h` : la configuration, les crochets.
- `src/mem/include/eng/mem/expert_store.h` et `src/mem/src/expert_store.cpp` : l'ordre d'appel des fonctions.
- `src/vk/include/vk/*.h`, surtout `ExpertRunner` et `ExpertUse` dans `kernels.h`.
- `src/core/include/eng/core/backend.h` : la classe `Model` que tu implémentes, et `src/core/src/generator.cpp`, qui l'appelle.

Le module se compile dans l'arbre du projet, ajouté par `add_subdirectory` après les modules cités. Les cibles CMake existantes sont `eng_vk`, `eng_quant`, `eng_gguf`, `eng_io`, `eng_model`, `eng_tok`, `eng_cache`, `eng_mem`, `eng_spec`, `eng_par`, `eng_prof` et `eng_generate`. La compilation du module seul n'est pas demandée ici : cette règle remplace celle des contrats précédents. Les tests sont de simples exécutables qui renvoient 0 en cas de succès, enregistrés par `add_test`. Ceux qui ont besoin de la carte portent `LABELS gpu` et `RUN_SERIAL TRUE`. Ceux qui ont besoin du modèle complet portent `LABELS model`, reçoivent les chemins en arguments, et ne sont enregistrés que si la variable CMake `ENG_MODEL_DIR` est définie.

Ne livre que ton module, plus les fichiers existants que ce contrat te demande explicitement de modifier. Les modules des autres contrats dont tu as besoin sont donnés par leur interface figée : ils sont écrits en parallèle.

## 1. But

Le moteur rapide lui-même : les 40 couches enchaînées sur la carte, avec les experts répartis entre VRAM, RAM et SSD. Une passe traite 1 à 8 tokens.

## 2. Fichiers

```
src/gmodel/CMakeLists.txt                     -> bibliothèque statique eng_gmodel
src/gmodel/README.md
src/gmodel/include/eng/gmodel/gpu_model.h
src/gmodel/src/*.cpp
src/gmodel/tests/test_synthetic.cpp
src/gmodel/tools/gmodel_compare.cpp           -> exécutable gmodel_compare
src/gmodel/bench/gmodel_bench.cpp             -> exécutable gmodel_bench
```

## 3. Interfaces figées

### À écrire : `eng/gmodel/gpu_model.h`

```cpp
#pragma once
#include <cstdint>
#include <functional>
#include <memory>
#include <span>

#include "eng/approx/chooser.h"
#include "eng/core/backend.h"
#include "eng/cpuexp/cpu_experts.h"
#include "eng/gattn/attention.h"
#include "eng/gguf/model.h"
#include "eng/io/io.h"
#include "eng/memio/memio.h"

namespace eng::gmodel {

// Follows every pass; the draft model implements it.
class PassListener {
public:
    virtual ~PassListener() = default;
    // hidden: F32 [n][3][dim], the inputs of layers 37, 38, 39, copies averaged, visible to shaders.
    // Records its own work; `first` is the position of the first of the n rows.
    virtual vk::Status observe(vk::Cmd& c, std::int64_t first, std::uint32_t n, std::uint64_t hidden) = 0;
    virtual void truncated(std::int64_t size) = 0;
};

struct Parts {                                    // all must outlive the model
    vk::Device& device;
    vk::Kernels& kernels;
    gops::StreamOps& stream;
    gops::DenseRunner& dense;
    gattn::AttentionCore& core;
    const gguf::Model& file;
    io::IoEngine& io;
    mem::ExpertStore& store;
    memio::ExpertGpu& gpu;
    cpuexp::CpuExperts& cpu;
    memio::EngramReader& engram;
    approx::Chooser& chooser;
};

struct Options {
    std::uint32_t context_max = 131072;
    vk::Act exact_act = vk::Act::F32;             // shared matrices, Exact and Performance modes
    vk::Act fast_act = vk::Act::I8;               // shared matrices, Approx mode
    vk::Act expert_act = vk::Act::I8;
};

struct Timing {                                   // since the last reset, milliseconds
    std::uint64_t passes = 0, positions = 0, submissions = 0;
    double total = 0;
    double wait_route = 0;                        // CPU blocked on the attention and router results
    double wait_disk = 0, wait_cpu_experts = 0;   // CPU blocked on these
    double wait_logits = 0, record = 0;           // record: time spent recording and submitting
};

class GpuModel final : public core::Model {
public:
    // VRAM needed besides the expert slots: weights, state, scratch.
    static std::uint64_t vram_bytes(const gguf::Model& file, const Options& options);
    // Loads the shared weights. Throws core::Error; progress returning false cancels.
    GpuModel(const Parts& parts, const Options& options, const core::Progress& progress = {});
    ~GpuModel() override;

    std::size_t vocab() const override;
    std::int64_t context_max() const override;
    int max_batch() const override;               // 8
    std::int64_t size() const override;
    std::int64_t min_size() const override;
    void truncate(std::int64_t size) override;
    void set_mode(core::Mode mode, float max_skipped_weight) override;
    void forward(std::span<const core::Token> tokens, int rows, std::span<float> logits) override;

    void set_listener(PassListener* listener);    // may be null; between passes only
    void set_tap(gattn::Tap tap);                 // every step, names of src/model/README.md
    // For the draft model, which has no embedding and no output matrix of its own.
    void embedding(core::Token token, std::span<float> out) const;
    gops::Matrix output_matrix() const;
    Timing timing() const;
    void reset_timing();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace eng::gmodel
```

### Contrat 14 : briques de calcul

```cpp
#pragma once
#include <cstdint>

namespace eng::gops {

inline constexpr std::uint32_t kRouteTop = 16;    // candidates returned per position

struct RouteEntry {                               // by decreasing `biased`; equal values: lower expert first
    std::uint32_t expert = 0;
    float score = 0;                              // sqrt(softplus(logit)), without bias
    float biased = 0;                             // score + bias
};
static_assert(sizeof(RouteEntry) == 12);

}  // namespace eng::gops
```

```cpp
#pragma once
#include <cstdint>
#include <memory>

#include "eng/gops/route_entry.h"
#include "vk/kernels.h"

namespace eng::gops {

struct Shape {
    std::uint32_t dim = 5120, hc = 4, experts = 384, sinkhorn_iters = 20;
    float norm_eps = 1e-20f, hc_eps = 1e-6f;
};

// GPU addresses of F32 arrays.
struct HcWeights {
    std::uint64_t fn = 0;                         // [(2 + hc) * hc][hc * dim]
    std::uint64_t scale = 0;                      // [3]
    std::uint64_t base = 0;                       // [(2 + hc) * hc]
};

// Weight-free or small-weight steps on F32 arrays, for npos = 1..8 positions. Addresses are GPU
// addresses, multiples of 4; arrays are tightly packed, position first. Outputs never overlap inputs
// unless stated.
class StreamOps {
public:
    static vk::Result<std::unique_ptr<StreamOps>> create(vk::Kernels& kernels, const Shape& shape);
    ~StreamOps();

    // embedding [npos][dim] -> stream [npos][hc][dim], every copy equal.
    vk::Status init(vk::Cmd& c, std::uint64_t embedding, std::uint32_t npos, std::uint64_t stream);
    // [rows][width]; out may be x. rows is 1..64.
    vk::Status rms_norm(vk::Cmd& c, std::uint64_t x, std::uint64_t weight, std::uint32_t width, std::uint32_t rows, std::uint64_t out);
    // pre [npos][hc], post [npos][hc], comb [npos][hc][hc].
    vk::Status hc_coefficients(vk::Cmd& c, std::uint64_t stream, const HcWeights& w, std::uint32_t npos,
                               std::uint64_t pre, std::uint64_t post, std::uint64_t comb);
    // out [npos][dim]. pre == 0 means the weights (1, 0, 0, 0) for every position.
    vk::Status hc_collapse(vk::Cmd& c, std::uint64_t stream, std::uint64_t pre, std::uint32_t npos, std::uint64_t out);
    // In place on stream; y [npos][dim].
    vk::Status hc_expand(vk::Cmd& c, std::uint64_t stream, std::uint64_t y, std::uint64_t post, std::uint64_t comb, std::uint32_t npos);
    // Plain mean of the copies, [npos][dim]: what the draft model reads.
    vk::Status mean(vk::Cmd& c, std::uint64_t stream, std::uint32_t npos, std::uint64_t out);
    // kv [npos][hc + 1][dim]: hc keys, then the value. gate_weight [hc][dim]. In place on stream.
    vk::Status engram(vk::Cmd& c, std::uint64_t stream, std::uint64_t kv, std::uint64_t gate_weight, std::uint32_t npos);
    // logits [npos][experts], bias [experts] -> RouteEntry [npos][kRouteTop].
    vk::Status route(vk::Cmd& c, std::uint64_t logits, std::uint64_t bias, std::uint32_t experts, std::uint32_t npos, std::uint64_t top);
    // out = silu(min(gate, limit)) * clamp(up, -limit, limit); limit 0 = no clamp. [rows][width].
    vk::Status swiglu(vk::Cmd& c, std::uint64_t gate, std::uint64_t up, std::uint32_t width, std::uint32_t rows, float limit, std::uint64_t out);
    // y += x, count floats.
    vk::Status add(vk::Cmd& c, std::uint64_t x, std::uint32_t count, std::uint64_t y);

private:
    struct Impl;
    explicit StreamOps(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

}  // namespace eng::gops
```

```cpp
#pragma once
#include <cstdint>
#include <memory>
#include <span>

#include "vk/kernels.h"

namespace eng::gops {

struct Matrix {                                   // GGUF block layout, rows one after the other
    std::uint64_t address = 0;                    // GPU address, multiple of 4
    vk::WType type = vk::WType::Q8_0;
    std::uint32_t rows = 0, cols = 0;             // cols: multiple of 256, or of 64 for Q8_0 and BF16
};

// Products of matrices of any supported type with 1..8 vectors, on top of vk::Kernels.
class DenseRunner {
public:
    struct Limits {
        std::uint32_t steps = 256;                // products between two begin()
        std::uint64_t record_bytes = 64ull << 20; // activation records between two begin()
        std::uint32_t frames = 3;                 // independent sets of the above
    };
    struct Step {
        Matrix w;
        std::uint64_t x = 0;                      // F32 [npos], x_stride floats apart
        std::uint64_t y = 0;                      // F32 [npos][w.rows], tightly packed
        std::uint32_t x_stride = 0;               // 0 = w.cols
    };
    static vk::Result<std::unique_ptr<DenseRunner>> create(vk::Kernels& kernels, const Limits& limits);
    ~DenseRunner();

    // Takes the next frame. The submission that used it last, `frames` begin() ago, must be complete:
    // the caller guarantees it.
    void begin();
    // One wave: converts each distinct (x, stride, cols, representation) once, barrier, all products,
    // barrier. The steps of one call are independent of each other. BF16 always uses Act::F32.
    vk::Status record(vk::Cmd& c, vk::Act act, std::uint32_t npos, std::span<const Step> steps);

private:
    struct Impl;
    explicit DenseRunner(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

}  // namespace eng::gops
```

### Contrat 15 : attention

```cpp
#pragma once
#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

#include "eng/gops/dense.h"
#include "eng/gops/stream_ops.h"
#include "eng/model/config.h"
#include "eng/model/ops.h"

namespace eng::gattn {

using gops::Matrix;

// Matrices stay as in the file; the other fields are GPU addresses of F32 arrays. Absent ones are 0.
struct LayerWeights {
    Matrix q_a, q_b, kv, o_a, o_b;                // o_a: 8 * 1024 rows of 4096, group after group
    std::uint64_t q_norm = 0, kv_norm = 0, sink = 0;
    Matrix comp_kv, comp_gate, index_k;           // KV sources; comp_gate only when the ratio is 2
    std::uint64_t comp_norm = 0, index_k_norm = 0;
    Matrix index_q, index_weight;                 // index sources
};

// ---- Attention over a window, shared with the draft model ----

// Packed fp4 rows; see the contract. Selected rows of one position.
struct Selection {
    std::uint64_t groups = 0;                     // packed compressed KV, 288 bytes per group
    std::uint64_t ids = 0;                        // uint32 [npos][top_k], ascending
    std::uint64_t counts = 0;                     // uint32 [npos]
};

struct CoreCall {
    std::uint32_t npos = 1;
    std::uint64_t q = 0;                          // F32 [npos][64][512], NOT rotated yet; overwritten
    std::uint64_t rope = 0;                       // F32 [npos][32][2]: cos, sin of each query position
    std::uint64_t sink = 0;                       // F32 [64]
    std::uint64_t ring = 0;                       // F32 [ring_rows][512], position p in row p % ring_rows
    std::uint32_t ring_rows = 0;
    std::uint64_t ranges = 0;                     // uint32 [npos][2]: first position (low 32 bits) and row count, 0..128
    std::uint64_t extra = 0;                      // F32 [extra_rows][512], seen by every position; may be 0
    std::uint32_t extra_rows = 0;
    const Selection* selection = nullptr;         // may be null
    std::uint64_t out = 0;                        // F32 [npos][64][512], rotated back
};

class AttentionCore {
public:
    static vk::Result<std::unique_ptr<AttentionCore>> create(vk::Kernels& kernels);
    ~AttentionCore();
    // Rotates q, attends, rotates the result back.
    vk::Status record(vk::Cmd& c, const CoreCall& call);
    // Rotates the last 64 of each 512 (or 128) wide row, then rounds to fp8 per 32 (window KV rule).
    vk::Status rotate_fp8(vk::Cmd& c, std::uint64_t rows, std::uint32_t count, std::uint64_t rope);

private:
    struct Impl;
    explicit AttentionCore(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

// cos and sin of the 32 pairs for positions first .. first + n - 1, computed exactly as model::Rope does.
void rope_table(const model::Rope& rope, std::int64_t first, std::uint32_t n, float* out);

// ---- The whole attention sublayer, with its state in VRAM ----

struct Options {
    std::uint32_t context_max = 131072;           // tokens; a multiple of 16
    vk::Act act = vk::Act::F32;                   // for the large matrices
};

struct TapEvent {                                 // names of src/model/README.md
    const char* name;
    int layer;
    const vk::Buffer* buffer;
    std::uint64_t offset;                         // bytes
    std::uint32_t npos, width;                    // F32 [npos][width], or uint32 for "selection"
};
using Tap = std::function<void(vk::Cmd&, const TapEvent&)>;   // may record copies; the data is visible

class Attention {
public:
    static constexpr int kRewind = 16;
    static std::uint64_t state_bytes(const model::Config& cfg, std::uint32_t context_max);   // VRAM, scratch included

    // kernels, stream, dense and core must outlive the object.
    static vk::Result<std::unique_ptr<Attention>> create(vk::Kernels& kernels, gops::StreamOps& stream, gops::DenseRunner& dense,
                                                         AttentionCore& core, const model::Config& cfg,
                                                         std::vector<LayerWeights> layers, const Options& options);
    ~Attention();

    std::int64_t size() const;                    // positions of the finished passes
    std::int64_t min_size() const;                // lowest size truncate() accepts besides 0
    vk::Status truncate(std::int64_t size);       // no GPU work; no pass may be open

    // One pass of n = 1..8 new positions: begin, record for layers 0, 1, 2... in order, then end.
    // The caller guarantees that the submissions of the pass before the previous one are complete.
    vk::Status begin_pass(std::uint32_t n);
    // x, out: F32 [n][5120]. x is the normalised input ("attn_in"), out is "attn_out".
    vk::Status record(vk::Cmd& c, int layer, std::uint64_t x, std::uint64_t out);
    void end_pass(bool ok);                       // false: only truncate(0) is allowed next

    void set_tap(Tap tap);                        // empty = no cost

private:
    struct Impl;
    explicit Attention(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

}  // namespace eng::gattn
```

### Contrat 16 : liaisons

```cpp
#pragma once
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "eng/gguf/model.h"
#include "eng/io/io.h"
#include "eng/mem/expert_store.h"
#include "eng/model/sources.h"
#include "vk/transfer.h"

namespace eng::memio {

// RAM slot bytes that let the three matrices of any expert of a layer be read directly.
std::uint32_t expert_slot_bytes(const gguf::Model& model, int layer);

// mem::Disk over eng_io. Opens the shards itself, without a cached handle.
class ExpertDisk final : public mem::Disk {
public:
    ExpertDisk(io::IoEngine& engine, const gguf::Model& model);   // throws std::runtime_error
    ~ExpertDisk() override;                                       // cancels and waits
    void read(std::uint64_t id, cache::ExpertId expert, std::byte* slot, std::size_t capacity, mem::Urgency urgency) override;
    void set_urgency(std::uint64_t id, mem::Urgency urgency) override;
    void cancel(std::uint64_t id) override;
    bool next(mem::Completion& out, std::uint32_t timeout_ms) override;
    void wake() override;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// mem::Gpu over eng_vk. Owns the VRAM of the expert slots.
class ExpertGpu final : public mem::Gpu {
public:
    // Allocates every VRAM slot of `config`. Throws std::runtime_error, also when VRAM is short.
    ExpertGpu(vk::Device& device, const cache::Config& config, std::uint64_t staging_bytes = 64ull << 20);
    ~ExpertGpu() override;                                        // waits for its copies
    void copy(const cache::Slot& destination, const std::byte* source, const mem::Layout& from, const mem::Layout& to) override;
    mem::Fence flush() override;
    mem::Fence completed() override;
    void wait(mem::Fence fence) override;

    // Gives a compute submission a place in the same sequence of fences.
    mem::Fence note(vk::Ticket ticket);
    std::uint64_t address(const cache::Slot& slot) const;         // GPU address of a VRAM slot
    std::uint64_t vram_bytes() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Rows of the Engram table (per_layer_token_embd.weight, IQ4_NL, 256 values in 144 bytes per row).
class EngramReader final : public model::EngramProvider {
public:
    struct Stats { std::uint64_t rows = 0, ram_hits = 0, disk_reads = 0; double wait_ms = 0; };

    EngramReader(io::IoEngine& engine, const gguf::Model& model, std::uint64_t ram_bytes = 256ull << 20);
    ~EngramReader() override;
    // Starts reading rows that will probably be needed. Never blocks; may be ignored under load.
    void prefetch(std::span<const std::uint64_t> rows);
    // Decoded rows, in order, repeated ones included. Throws std::runtime_error on a read error.
    void read(std::span<const std::uint64_t> rows, float* out) override;
    Stats stats() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace eng::memio
```

### Contrat 17 : experts sur le processeur

```cpp
#pragma once
#include <cstdint>
#include <memory>
#include <span>

#include "eng/model/sources.h"
#include "eng/par/pool.h"
#include "quant/quant.h"

namespace eng::cpuexp {

// Fastest int8 kernel for a weight type on this CPU: those of eng_quant, plus IQ2_XXS, IQ2_XS and
// MXFP4 written here. nullptr if the type is unknown. Isa::Scalar is the reference.
quant::MatVecI8Fn kernel(quant::Type type, quant::Isa isa);

struct Shape {
    std::uint32_t dim = 5120, ffn = 2304;
    std::uint32_t max_jobs = 48;                  // experts of one start()
    float limit = 10.0f;                          // SwiGLU clamp, 0 = none
};

struct Job {
    model::WeightSlice gate, up, down;            // no alignment required
    std::uint8_t mask = 0;                        // bit p: position p uses this expert
    float weight[8] = {};                         // by position
};

// Runs experts on the processor. One layer at a time, driven by one thread.
class CpuExperts {
public:
    CpuExperts(par::Pool& pool, const Shape& shape);   // throws std::invalid_argument or std::bad_alloc
    ~CpuExperts();
    CpuExperts(const CpuExperts&) = delete;
    CpuExperts& operator=(const CpuExperts&) = delete;

    // Inputs of the layer: F32 [npos][dim], npos 1..8. Converted here once; x may be reused afterwards.
    void set_input(const float* x, std::uint32_t npos);
    // Starts the jobs on the pool and returns. The weights must stay valid until finish().
    // Several start()/finish() pairs may follow one set_input().
    void start(std::span<const Job> jobs);
    bool finished() const;                        // never blocks
    // The caller helps, waits, then adds the results: out[p] += sum over jobs of weight[p] * expert(x[p]).
    void finish(float* out);                      // F32 [npos][dim]

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace eng::cpuexp
```

### Contrat 18 : choix des experts

```cpp
#pragma once
#include <cstdint>
#include <span>
#include <vector>

#include "eng/cache/cache.h"
#include "eng/gops/route_entry.h"
#include "eng/mem/expert_store.h"

namespace eng::approx {

struct Config {
    std::uint8_t active = 6;                      // experts per position
    float route_scale = 1.5f;
    // Approximate mode only. All off by default: skipping alone is decided by the cache.
    float max_score_gap = 0;                      // replace when biased(absent) - biased(present) <= this; 0 = never
    std::uint8_t max_replaced = 2;                // per position
    bool renormalise = false;                     // give the weight of skipped experts to the others
};

struct Stats {
    std::uint64_t positions = 0, selected = 0, replaced = 0, skipped = 0;
    double replaced_weight = 0, skipped_weight = 0;   // shares of the total weight, summed over positions
};

// Turns the router's output into the experts to compute. One thread.
class Chooser {
public:
    explicit Chooser(const Config& config);       // throws std::invalid_argument
    void set_config(const Config& config);

    // top: npos rows of gops::kRouteTop entries. tiers: where each expert of the layer is now.
    // `out` is cleared, then filled position by position, by decreasing score.
    void choose(bool approximate, std::span<const gops::RouteEntry> top, std::uint32_t npos,
                std::span<const cache::Tier> tiers, std::vector<cache::Selection>& out);

    // After ExpertStore::begin: factor to apply to every remaining weight of each position.
    // 1 unless renormalise is on and something was skipped.
    void settle(std::span<const cache::Selection> chosen, std::span<const mem::Skipped> skipped,
                std::span<float, 8> factor);

    Stats stats() const;
    void reset_stats();

private:
    Config config_;
    Stats stats_;
    // private members as needed
};

}  // namespace eng::approx
```

`mem::ExpertStore` reçoit aussi `void tiers(std::uint16_t layer, std::span<cache::Tier> out) const;` par ce contrat.
## Règles de la carte graphique

Mesures faites sur la RX 7600 XT de la machine : lecture de la VRAM 281 Go/s ; un envoi vide suivi de son attente coûte 133 µs ; PCIe 6,4 à 7,1 Go/s ; 256 Mio seulement de VRAM visibles par le processeur ; un tampon fait au plus 2 Gio ; sous-groupes de 32 ou 64.

- Aucun descripteur : tout passe par des adresses (`GL_EXT_buffer_reference`, disposition `scalar`) et des constantes poussées, 128 octets au plus. Inclus `src/vk/shaders/common.glsl` plutôt que de recopier ses définitions.
- Les fonctions activées sont celles de `src/vk/src/device.cpp`, à partir de la ligne 317 : int8, int16, int64, float16, produit entier, taille de sous-groupe imposée, sous-groupes complets. **Pas de float64 ni d'atomiques sur float** : n'en utilise pas. Si une autre fonction te manque, dis-le dans le README.
- Une seule file de calcul enregistre à la fois. Une fonction `record` ajoute des commandes à un `vk::Cmd` ouvert. Sauf mention contraire, elle met les barrières nécessaires entre ses propres étapes **et une à la fin**, mais suppose que ses entrées sont déjà visibles.
- La mémoire écrite par le processeur pour une passe (paramètres, tables) ne peut être réécrite qu'une fois le ticket de cette passe atteint. Prévois au moins deux jeux, choisis en alternance.
- Rien n'est alloué, et aucun pipeline n'est compilé, après la création. Les pipelines sont tous créés au démarrage.
- Zéro message de la couche de validation, synchronisation comprise (`DeviceOptions::validation` et `validation_sync`). Chaque test de carte accepte `--validation`, comme ceux de `src/vk/tests`.
- Les erreurs sont rendues par `vk::Status` ou `vk::Result`, sans exception, sauf mention contraire.

## 4. Poids

- En VRAM : tout sauf les experts, `token_embd.weight` et la table Engram, soit environ 5,3 Gio. Un tampon fait au plus 2 Gio. Lecture par `eng_io`, copie par `vk::Transfers`, sans garder de copie en RAM.
- `token_embd.weight` (Q5_K, 434 Mio) reste en RAM. Une ligne est décodée par `quant::decode_row` pour chaque token, puis envoyée.
- Les noms, formes et types sont ceux de `load_layer` dans `transformer.cpp`. Vérifie chaque forme et chaque type, et nomme le tenseur fautif. `exp_probs_b_vl.bias` n'est jamais chargé.
- `attn_output_a` a trois dimensions : 8 groupes de 1024 lignes de 4096, à la suite.

| Tenseurs | Type |
|---|---|
| `attn_q_a`, `attn_kv` | Q8_0 |
| `attn_q_b`, `attn_output_a`, `attn_output_b`, `ffn_*_shexp`, `engram_kv`, `output`, `token_embd` | Q5_K |
| `ffn_gate_inp`, `attn_compressor_*`, `indexer.*` sauf les normes | BF16 |
| `hc_*`, normes, biais, `attn_sinks`, `engram_gate` | F32 |
| Experts, selon la couche | Q1_0, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS ; `gate` et `up` ont le même type, `down` peut différer |

## 5. Une passe

1. Calcul des lignes Engram des couches 1 et 14 avec `model::engram_rows`. `prefetch` pour les deux couches, puis `read` de la couche 1. Les tokens précédents nécessaires viennent d'un historique que tu gardes.
2. Tokens décodés, envoyés ; `StreamOps::init`. La première réduction utilise les poids (1, 0, 0, 0).
3. Pour chaque couche :
   - Engram (couches 1 et 14) : `engram_kv · lignes`, puis `StreamOps::engram`, **avant** tout le reste de la couche.
   - Aux couches 37, 38 et 39, moyenne des copies du flux à ce moment, gardée pour `PassListener`.
   - Attention : coefficients calculés sur le flux ; entrée = flux réduit avec le `pre` de la **sous-couche précédente**, normalisé par `attn_norm` ; `Attention::record` ; expansion avec les `post` et `comb` de cette sous-couche.
   - Experts : même schéma avec les poids `hc_ffn_*` et `ffn_norm`, en réduisant avec le `pre` calculé par l'attention.
   - Sortie des experts = experts choisis + expert partagé. L'expert partagé : `swiglu(gate·x, up·x, 10)`, puis `down`.
4. Après la couche 39 : réduction avec le dernier `pre`, `output_norm`, `output`. Seulement pour les `rows` dernières positions. Les logits reviennent en `Memory::Readback`.

### Répartition entre la carte et le processeur

Un aller-retour coûte 133 µs, 40 fois par passe. Schéma demandé pour une couche :

- **Envoi A** : fin de la couche précédente, attention, expansion, entrée des experts, logits du routeur, `StreamOps::route`, copie des 16 candidats et de l'entrée des experts vers une mémoire lisible.
- **Envoi A2**, juste après et sans attendre : expert partagé et coefficients de la sous-couche des experts. La carte travaille pendant que le processeur choisit.
- Le processeur attend **A seulement**, appelle `ExpertStore::tiers`, `Chooser::choose`, `ExpertStore::begin`, `Chooser::settle`, puis distribue chaque `Ready` : VRAM vers `vk::ExpertRunner`, RAM vers `CpuExperts`.
- **Envoi B** : les experts en VRAM, dès qu'ils sont connus. Les experts du processeur se calculent en même temps, ceux du SSD à leur arrivée.
- La contribution du processeur est envoyée puis ajoutée par `StreamOps::add` au début de l'envoi suivant. Quand la couche n'a aucun expert en RAM, B et le A de la couche suivante forment un seul envoi : c'est le cas à optimiser.
- `ExpertGpu::note` numérote chaque envoi. `ExpertStore::end` reçoit le numéro de l'envoi qui lit les emplacements ; `background(couche suivante)` est appelé quand le processeur n'a rien d'autre à faire.

Un `ExpertRunner` ne sert qu'à un envoi en vol à la fois : ses paramètres sont écrits par le processeur au moment de l'enregistrement.

### Modes

`Exact` et `Performance` : `cache::Mode::Exact`, choix exact, `exact_act`. `Approx` : cache approché, `Chooser` approché, `fast_act`. Aucun saut ni remplacement hors de `Approx`. Même en `Exact`, les experts ont des activations arrondies en int8, avec des groupes de 64 sur la carte et de 128 sur le processeur : le résultat peut dépendre très légèrement de l'endroit où se trouve un expert. Écris-le dans le README, ne le cache pas.

### Erreurs et retour arrière

Une erreur au milieu d'une passe ferme la couche par `ExpertStore::abort`, attend ce qui est en vol et lance `core::Error` avec `ENG_E_GPU`, `ENG_E_FILE` ou `ENG_E_INTERNAL`. Ensuite, seul `truncate(0)` est permis, et il remet tout en état. `truncate` agit sur l'attention, l'historique des tokens et le `PassListener`.

### Comparaison avec la référence

La référence est `eng_model`, écrit en double précision sur le processeur. La carte calcule en float : on ne demande pas l'égalité des bits. Pour deux tableaux `a` (carte) et `r` (référence) :

- erreur relative : `sqrt(sum((a-r)²) / sum(r²))`, calculée par position ;
- erreur maximale : `max|a-r| / rms(r)`.

Les seuils sont donnés étape par étape. Ils sont des **objectifs fixés d'avance** : si tu penses qu'un seuil est hors d'atteinte en float, explique-le dans le README, ne le desserre pas dans le test.

## 6. `gmodel_compare`

`gmodel_compare <premier shard> <engram> [--tokens n] [--batch n] [--layers a,b,c] <texte>`

Fait tourner `model::Transformer` et `GpuModel` sur les mêmes tokens et compare chaque étape nommée, par les crochets d'un côté et `set_tap` de l'autre. Deux façons :

- **Enchaîné** : chacun suit ses propres résultats. Montre l'écart qui s'accumule.
- **`--isolate`** : à chaque couche, le flux d'entrée et le `pre` de la référence sont injectés dans la carte. Montre quelle étape est fausse. Prévois une fonction interne pour cela, hors de l'interface publique.

Il affiche un tableau : couche, étape, erreur relative, erreur maximale, seuil, et la première étape hors seuil. Seuils en mode isolé avec `Act::F32` partout : 5e-5 sur `attn_out`, 1e-5 sur les autres étapes. Les sorties d'experts sont comparées à celles d'un calcul int8 équivalent, car la référence est exacte. En enchaîné, il affiche les cinq meilleurs tokens des deux côtés, leur accord et la divergence KL, sans décider seul si c'est bon.

La référence prend environ 10 s par token : écris les lignes au fur et à mesure.

### Valeurs de référence du vrai modèle

Modèle IQ1_S d'origine, `ActQuant::Cache`, trois passes de 8, 5 et 1 tokens (le dernier est le token le plus probable après les 13 premiers, " Berlin"). Chaque ligne donne la couche, l'étape, la forme, la valeur efficace et les quatre premières valeurs de la **dernière** position. `routing` donne les experts et leurs poids, `top` les cinq meilleurs tokens et leurs logits. Elles servent à repérer une erreur grossière, sans relancer la référence.

```text
tokens 0 671 6102 294 8760 344 11111 16 455 6102 294 10322 344
== pass first=0 n=8
0 layer_in 8x4x5120 rms=0.02330004 last=0.00779808,0.00779808,0.0042057,0.0185752
0 attn_in 8x5120 rms=0.01965505 last=0.00604648,0.00571964,0.00348136,0.0128458
0 window_kv 8x512 rms=0.2639405 last=-0.046875,0.0703125,0.28125,-0.234375
0 attn_q 8x64x512 rms=1.999003 last=-0.454344,0.318903,-0.587284,-0.95653
0 attn_values 8x64x512 rms=0.1905453 last=0.128755,0.218639,0.127411,-0.125708
0 attn_out 8x5120 rms=0.6090975 last=-0.336979,0.02214,-0.413839,-0.423281
0 hc_attn_pre 8x4 rms=0.487685 last=1.96399e-05,5.93226e-06,1.00438e-06,0.97537
0 hc_attn_comb 8x4x4 rms=0.4574096 last=0.860985,0.00335477,0.000515492,0.103217
0 ffn_in 8x5120 rms=0.1226849 last=-0.050318,0.0350349,-0.0799989,-0.0219807
0 gate_logits 8x384 rms=3.350954 last=-2.54011,-3.05346,-4.13344,-4.58211
0 routing 206:0.355139 203:0.373389 198:0.306829 152:0.20061 250:0.150696 231:0.113336
0 shared_expert 8x5120 rms=0.07634434 last=-0.027242,-0.046488,-0.0161812,-0.0719985
0 ffn_out 8x5120 rms=0.1122388 last=-0.0993428,-0.0632808,0.04498,-0.0582383
0 hc_ffn_pre 8x4 rms=0.4528235 last=0.905026,0.0100078,0.000496322,0.0319987
0 hc_ffn_comb 8x4x4 rms=0.433398 last=0.919619,0.0807722,0.00015126,0.00784495
0 layer_out 8x4x5120 rms=0.02529201 last=-0.00933662,-0.0029207,0.0114952,0.00834341
1 engram_rows 8x24x256 rms=0.7774758 last=0.00963593,0.00963593,0.366165,0.857597
1 engram_out 8x4x5120 rms=0.03616876 last=-0.00605624,-0.00767018,0.00767251,0.0063028
1 layer_in 8x4x5120 rms=0.03616876 last=-0.00605624,-0.00767018,0.00767251,0.0063028
1 attn_in 8x5120 rms=0.01785942 last=-0.00465772,-0.00588942,0.00463186,0.00437524
1 window_kv 8x512 rms=0.2830217 last=-0.203125,0.3125,-0.203125,-0.00219727
1 attn_q 8x64x512 rms=1.920348 last=-0.644542,-2.04403,-4.38783,-0.307659
1 attn_values 8x64x512 rms=0.1442853 last=0.0441838,0.144562,-0.130302,-0.0378742
1 attn_out 8x5120 rms=0.462465 last=-0.348648,0.460815,0.035354,-0.0998109
1 hc_attn_pre 8x4 rms=0.5297176 last=0.946227,0.476439,0.00731901,0.00311988
1 hc_attn_comb 8x4x4 rms=0.4852638 last=0.942066,0.0170007,0.000413158,0.0448432
1 ffn_in 8x5120 rms=0.1258015 last=-0.0635437,0.0559109,-0.00470038,-0.0158662
1 gate_logits 8x384 rms=3.636539 last=-5.17479,-3.33142,-2.73036,-3.88295
1 routing 270:0.332794 225:0.278326 124:0.33257 198:0.166603 145:0.173056 214:0.216651
1 shared_expert 8x5120 rms=0.03039433 last=0.0271406,0.0361507,0.0118785,-0.0187772
1 ffn_out 8x5120 rms=0.05009332 last=0.0158591,0.0539419,0.0546564,-0.0201594
1 hc_ffn_pre 8x4 rms=0.4103708 last=0.622502,0.524269,0.106068,0.000214801
1 hc_ffn_comb 8x4x4 rms=0.4080408 last=0.626702,0.00721895,0.00441649,0.370341
1 layer_out 8x4x5120 rms=0.04309235 last=-0.0192307,0.0693564,0.0464452,-0.0156115
2 layer_in 8x4x5120 rms=0.04309235 last=-0.0192307,0.0693564,0.0464452,-0.0156115
2 attn_in 8x5120 rms=0.03508061 last=0.000272959,0.0188126,0.0109083,-0.00772424
2 window_kv 8x512 rms=0.3474671 last=-0.125,0.34375,0.00439453,0.28125
2 compressed_latent 4x512 rms=0.3852336 last=-0.385443,0.240571,-0.0135112,-0.185313
2 compressed_kv 4x512 rms=0.3889022 last=-0.351562,0.234375,-0,-0.175781
2 index_k 4x128 rms=0.3902733 last=-0.5,0,-0.125,0
2 index_q 8x32x128 rms=2.356988 last=-1.5,3,-1,2
2 attn_q 8x64x512 rms=1.502097 last=0.87979,0.267359,0.538363,-0.402494
2 attn_values 8x64x512 rms=0.1311383 last=0.0945368,-0.0423592,-0.0756622,-0.0873193
2 attn_out 8x5120 rms=0.398037 last=-0.242282,0.0378333,-0.0436134,0.380016
2 hc_attn_pre 8x4 rms=0.4729923 last=0.912899,0.0830822,0.0145583,0.233212
2 hc_attn_comb 8x4x4 rms=0.4771947 last=0.921273,0.0352646,0.000956408,0.0171054
2 ffn_in 8x5120 rms=0.139109 last=-0.0864049,0.129709,0.0624697,0.0570262
2 gate_logits 8x384 rms=3.541246 last=-4.13943,-3.37971,-3.17661,-4.4605
2 routing 303:0.409131 249:0.232366 236:0.251021 295:0.201696 168:0.199064 160:0.206721
2 shared_expert 8x5120 rms=0.02939516 last=0.0301031,-0.0252408,0.0379126,-0.0425542
2 ffn_out 8x5120 rms=0.04499129 last=0.0106616,-0.00822027,0.0458266,-0.0363597
2 hc_ffn_pre 8x4 rms=0.4445306 last=0.000958222,0.889027,0.00765476,0.000905876
2 hc_ffn_comb 8x4x4 rms=0.4448476 last=0.785764,0.202333,9.06992e-05,0.00374958
2 layer_out 8x4x5120 rms=0.04646551 last=-0.0438494,0.0581791,0.0317293,0.0222826
20 layer_in 8x4x5120 rms=0.773477 last=-0.145395,-0.0272041,0.0549313,-0.152148
20 attn_in 8x5120 rms=0.02262082 last=-0.0163679,0.0153843,-0.00269554,-0.0312398
20 window_kv 8x512 rms=0.6412245 last=-0.875,0.140625,1.125,-0.117188
20 compressed_latent 8x512 rms=0.832593 last=-0.77983,-0.768581,-0.246826,0.307821
20 compressed_kv 8x512 rms=0.8290367 last=-0.75,-0.75,-0.25,0.25
20 index_k 8x128 rms=0.7152599 last=-0,0.25,-0.75,0.5
20 index_q 8x32x128 rms=2.589914 last=-2,1,1,-1
20 attn_q 8x64x512 rms=1.284328 last=-1.65216,1.4121,-1.31856,1.10201
20 attn_values 8x64x512 rms=0.3091975 last=-0.297889,-0.0859751,0.0264189,0.245017
20 attn_out 8x5120 rms=0.8429195 last=-0.369117,0.948344,0.876779,0.138021
20 hc_attn_pre 8x4 rms=0.4594322 last=0.87621,0.19855,0.147552,0.123994
20 hc_attn_comb 8x4x4 rms=0.4912014 last=0.975327,0.0257822,0.0159028,2.8261e-05
20 ffn_in 8x5120 rms=0.3077661 last=-0.168447,0.220345,0.132782,-0.143988
20 gate_logits 8x384 rms=5.486751 last=-7.35356,-6.85792,-4.29058,-0.175691
20 routing 340:0.443631 3:0.298963 307:0.25376 56:0.209164 369:0.154251 249:0.140231
20 shared_expert 8x5120 rms=0.08257472 last=0.00283642,0.11903,0.00160496,-0.207777
20 ffn_out 8x5120 rms=0.1349561 last=0.081961,0.305737,-0.000117801,-0.21532
20 hc_ffn_pre 8x4 rms=0.3977351 last=0.251137,0.751286,0.061018,0.0393556
20 hc_ffn_comb 8x4x4 rms=0.4966055 last=0.979964,0.000102949,0.00196595,0.000940531
20 layer_out 8x4x5120 rms=0.7811727 last=-0.155691,0.647534,0.315118,-0.379352
39 layer_in 8x4x5120 rms=2.369386 last=-0.817894,0.726063,-0.599868,-1.79263
39 attn_in 8x5120 rms=0.02646783 last=-0.00815961,0.00108197,0.0181036,-0.0239116
39 window_kv 8x512 rms=0.4836384 last=-0.3125,-1.125,-0.5625,0.28125
39 attn_q 8x64x512 rms=1.203231 last=-0.263564,0.668758,0.237356,0.879013
39 attn_values 8x64x512 rms=0.2778854 last=-0.164913,-0.146763,-0.291196,0.442317
39 attn_out 8x5120 rms=1.676532 last=0.197583,-0.982793,2.11021,-1.04754
39 hc_attn_pre 8x4 rms=0.4751118 last=0.0150029,0.414096,0.00194097,0.855115
39 hc_attn_comb 8x4x4 rms=0.4783121 last=0.949409,0.0097316,0.00668977,0.0123175
39 ffn_in 8x5120 rms=0.4872568 last=-0.143559,-0.0276306,0.54499,-0.43184
39 gate_logits 8x384 rms=6.886227 last=-6.60446,-9.22979,-5.27244,-6.32428
39 routing 149:0.434212 121:0.28531 167:0.27318 118:0.18085 268:0.182431 79:0.144017
39 shared_expert 8x5120 rms=5.827147 last=-2.32171,2.15471,5.64982,0.725228
39 ffn_out 8x5120 rms=6.003872 last=-2.80916,2.30686,6.56619,1.16125
39 hc_ffn_pre 8x4 rms=0.5061293 last=0.00272198,0.178401,0.0225708,0.996155
39 hc_ffn_comb 8x4x4 rms=0.4205857 last=0.521367,0.0233829,0.461481,0.00925255
39 layer_out 8x4x5120 rms=7.360625 last=-4.80516,2.9756,12.5356,-1.15272
-1 final_norm 1x5120 rms=0.1776215 last=-0.137094,0.0608964,0.336281,-0.117425
captured 37 -1.27183,0.410994,0.454767,-1.06349
captured 38 -0.982426,-0.00298981,0.588012,-1.39091
captured 39 -0.586461,0.282506,0.894257,-1.64505
top 11111:17.6542 983:16.9353 455:16.893 660:15.2116 9182:14.7633
== pass first=8 n=5
0 layer_in 5x4x5120 rms=0.03436842 last=0.0123868,-0.047965,0.0468736,0.0382519
0 attn_in 5x5120 rms=0.01954468 last=0.00651135,-0.0238508,0.0263048,0.017934
0 window_kv 5x512 rms=0.2843092 last=-0.0234375,0.21875,-0.25,-0.09375
0 attn_q 5x64x512 rms=1.971242 last=0.132005,-0.0956366,-0.000104604,-1.02336
0 attn_values 5x64x512 rms=0.1865663 last=0.175081,0.0913298,0.163113,-0.146211
0 attn_out 5x5120 rms=0.621589 last=-0.0778669,0.141092,-0.197645,-0.101698
0 hc_attn_pre 5x4 rms=0.4964896 last=9.7185e-05,2.77916e-06,1.27871e-06,0.992979
0 hc_attn_comb 5x4x4 rms=0.4615942 last=0.871921,0.0010251,0.000550481,0.0939162
0 ffn_in 5x5120 rms=0.1215946 last=0.0163296,-0.0879941,0.0786473,0.0729186
0 gate_logits 5x384 rms=3.608535 last=-2.58767,-2.8601,-4.94117,-4.71294
0 routing 201:0.496789 61:0.46274 345:0.156242 280:0.131819 209:0.129365 250:0.123045
0 shared_expert 5x5120 rms=0.09377479 last=-0.0965946,0.0551119,-0.0266325,-0.0227959
0 ffn_out 5x5120 rms=0.1145393 last=-0.099748,0.103792,-0.0735778,-0.0732858
0 hc_ffn_pre 5x4 rms=0.4603739 last=0.918934,0.0526899,8.11709e-05,0.0236826
0 hc_ffn_comb 5x4x4 rms=0.431053 last=0.908059,0.0881811,0.000420826,0.0105899
0 layer_out 5x4x5120 rms=0.03663025 last=-0.00920628,-0.0253841,0.0306835,0.022304
1 engram_rows 5x24x256 rms=0.7714253 last=0.299606,0.476646,-0.0136185,-0.340462
1 engram_out 5x4x5120 rms=0.04980934 last=-0.00196871,-0.0219563,0.0120176,0.0196192
1 layer_in 5x4x5120 rms=0.04980934 last=-0.00196871,-0.0219563,0.0120176,0.0196192
1 attn_in 5x5120 rms=0.01824021 last=0.000796666,-0.0118483,0.00289509,0.0104456
1 window_kv 5x512 rms=0.2984874 last=0.0585938,0.0351562,-0.34375,0.0429688
1 attn_q 5x64x512 rms=1.97536 last=-0.285263,-3.00733,-2.82716,-0.667609
1 attn_values 5x64x512 rms=0.1677485 last=0.0199245,0.143031,-0.0315284,-0.037012
1 attn_out 5x5120 rms=0.5616957 last=0.0079609,0.316814,0.0408271,-0.564171
1 hc_attn_pre 5x4 rms=0.5470592 last=0.94924,0.544093,0.000836667,0.000305466
1 hc_attn_comb 5x4x4 rms=0.4832976 last=0.936239,0.0353598,5.25628e-05,0.0380861
1 ffn_in 5x5120 rms=0.1260408 last=0.0464635,0.0101102,-0.0577362,-0.0596888
1 gate_logits 5x384 rms=3.297383 last=-3.29437,-2.45622,-2.03775,-2.88617
1 routing 56:0.471226 68:0.321397 124:0.271609 225:0.181788 184:0.124818 374:0.129162
1 shared_expert 5x5120 rms=0.08246168 last=0.120312,0.0935407,0.115867,0.0694957
1 ffn_out 5x5120 rms=0.09518094 last=0.15264,0.0918801,0.236491,0.0223776
1 hc_ffn_pre 5x4 rms=0.5178441 last=0.514286,0.892902,0.104334,3.58457e-05
1 hc_ffn_comb 5x4x4 rms=0.4497922 last=0.790669,0.000471903,0.0035659,0.196924
1 layer_out 5x4x5120 rms=0.05886332 last=0.081953,0.0527609,0.14825,-0.018316
2 layer_in 5x4x5120 rms=0.05886332 last=0.081953,0.0527609,0.14825,-0.018316
2 attn_in 5x5120 rms=0.03988709 last=0.0383001,0.00836619,0.00604623,0.00222401
2 window_kv 5x512 rms=0.3644976 last=-0.015625,-0.4375,0.25,0.46875
2 compressed_latent 2x512 rms=0.3856956 last=-0.19207,-0.569091,0.493455,0.369745
2 compressed_kv 2x512 rms=0.3877157 last=-0.21875,-0.65625,0.4375,0.328125
2 index_k 2x128 rms=0.4047448 last=-0.5,0.25,-0.125,0.125
2 index_q 5x32x128 rms=2.279882 last=2,2,1,0.5
2 attn_q 5x64x512 rms=1.45012 last=-0.231143,2.07096,-1.81805,-1.07036
2 attn_values 5x64x512 rms=0.1335981 last=0.0145855,-0.0967319,0.0137878,0.0836054
2 attn_out 5x5120 rms=0.420755 last=0.0147798,0.880834,0.381519,0.499444
2 hc_attn_pre 5x4 rms=0.4788257 last=0.912093,0.119309,0.0178932,0.265757
2 hc_attn_comb 5x4x4 rms=0.4817148 last=0.933127,0.0132728,0.0026324,0.0109832
2 ffn_in 5x5120 rms=0.1387093 last=0.107662,0.23555,0.261239,0.0914931
2 gate_logits 5x384 rms=3.020738 last=-3.08144,-2.84068,-2.68855,-4.22485
2 routing 279:0.512509 303:0.360569 249:0.175158 157:0.155603 122:0.148665 378:0.147497
2 shared_expert 5x5120 rms=0.0415542 last=0.0599653,0.0131225,-0.042387,-0.0196463
2 ffn_out 5x5120 rms=0.05648132 last=0.0142197,0.025124,-0.010877,0.0222626
2 hc_ffn_pre 5x4 rms=0.4414564 last=0.00522036,0.882877,0.00598284,0.0010468
2 hc_ffn_comb 5x4x4 rms=0.4428773 last=0.744315,0.240951,9.27382e-05,0.000719542
2 layer_out 5x4x5120 rms=0.0609983 last=0.0603936,0.129445,0.15229,0.0484402
20 layer_in 5x4x5120 rms=2.00978 last=0.225151,-0.246481,0.411533,-0.237216
20 attn_in 5x5120 rms=0.02286648 last=0.00497786,-0.0114668,-0.0143562,-0.00939262
20 window_kv 5x512 rms=0.6378054 last=-0.875,-0.375,-0.09375,0.34375
20 compressed_latent 5x512 rms=0.3604582 last=0.123961,0.181921,-0.0998973,0.474641
20 compressed_kv 5x512 rms=0.3536835 last=0.117188,0.15625,-0.117188,0.46875
20 index_k 5x128 rms=0.6572723 last=-1,-0.5,0.75,-0.75
20 index_q 5x32x128 rms=2.65195 last=3,2,-2,3
20 attn_q 5x64x512 rms=1.03059 last=0.630231,-0.28241,-1.07666,0.00556121
20 attn_values 5x64x512 rms=0.2335141 last=-0.301867,-0.20886,-0.0105989,0.139855
20 attn_out 5x5120 rms=0.6962396 last=-0.730152,0.853507,-0.547681,1.12199
20 hc_attn_pre 5x4 rms=0.3982387 last=0.785866,0.000527626,0.0934163,0.0898
20 hc_attn_comb 5x4x4 rms=0.481766 last=0.989163,0.0488842,2.99938e-07,0.00263314
20 ffn_in 5x5120 rms=0.3075498 last=-0.00636663,-0.287317,0.0594432,-0.0477573
20 gate_logits 5x384 rms=4.440675 last=-5.77517,-4.33104,-3.20804,-1.92558
20 routing 355:0.35459 301:0.298526 278:0.232962 358:0.225474 307:0.209095 56:0.179354
20 shared_expert 5x5120 rms=0.08883459 last=0.167738,0.062301,-0.000657669,-0.214837
20 ffn_out 5x5120 rms=0.1345533 last=0.234553,-0.107936,0.015217,-0.302031
20 hc_ffn_pre 5x4 rms=0.2590744 last=0.416258,0.273077,0.0847237,0.11601
20 hc_ffn_comb 5x4x4 rms=0.4790209 last=0.972436,0.0643644,0.000227295,0.000658052
20 layer_out 5x4x5120 rms=1.844764 last=0.179625,-0.0309382,0.124161,-0.100534
39 layer_in 5x4x5120 rms=2.80686 last=1.06605,-0.392605,2.81327,-4.32338
39 attn_in 5x5120 rms=0.02656028 last=0.0120582,-0.0267857,0.0286329,-0.0383977
39 window_kv 5x512 rms=0.4951726 last=0.6875,-0.6875,-0.4375,0.40625
39 attn_q 5x64x512 rms=1.283985 last=-0.247647,-0.24873,0.345091,2.11462
39 attn_values 5x64x512 rms=0.2556487 last=0.0684916,-0.222016,-0.10972,0.41235
39 attn_out 5x5120 rms=1.601877 last=-0.151107,-1.18688,1.29676,-0.639294
39 hc_attn_pre 5x4 rms=0.5192353 last=0.00978943,0.54153,0.000601207,0.886042
39 hc_attn_comb 5x4x4 rms=0.476947 last=0.947328,0.00316396,0.00941958,0.012254
39 ffn_in 5x5120 rms=0.4907812 last=0.132036,-0.733759,0.595853,-0.60442
39 gate_logits 5x384 rms=6.398394 last=-2.10675,-9.69436,-5.17278,-4.70514
39 routing 164:0.636726 130:0.200751 121:0.193021 122:0.182128 282:0.143811 194:0.143561
39 shared_expert 5x5120 rms=7.7747 last=-2.17223,2.86768,4.48172,-0.475389
39 ffn_out 5x5120 rms=7.901991 last=-2.36977,2.70769,3.53774,0.287582
39 hc_ffn_pre 5x4 rms=0.5138356 last=0.00454575,0.248645,0.0388258,0.996371
39 hc_ffn_comb 5x4x4 rms=0.4377941 last=0.215378,0.0433834,0.742089,0.0064116
39 layer_out 5x4x5120 rms=7.599592 last=-1.34258,0.673244,7.19248,-3.42799
-1 final_norm 1x5120 rms=0.136342 last=-0.0258837,-0.105443,0.235983,-0.195499
captured 37 0.633248,-1.22179,2.91175,-3.92458
captured 38 0.528922,-1.42213,2.62317,-3.51142
captured 39 0.998494,-2.11221,2.51014,-3.31195
top 17575:23.2307 58894:16.9348 51932:16.1602 554:15.7975 93689:15.3162
== pass first=13 n=1
0 layer_in 1x4x5120 rms=0.1008012 last=-0.080101,0.0115166,0.0769577,-0.00157166
0 attn_in 1x5120 rms=0.01923056 last=-0.0143564,0.00195252,0.0147249,-0.000251232
0 window_kv 1x512 rms=0.2857459 last=-0.0273438,-0.00390625,0.3125,-0.15625
0 attn_q 1x64x512 rms=1.937504 last=-0.213693,-0.485429,-0.542815,-1.33356
0 attn_values 1x64x512 rms=0.1769565 last=0.165694,-0.0122989,0.171764,-0.173964
0 attn_out 1x5120 rms=0.6248438 last=-0.845503,-0.365645,0.084342,-0.36708
0 hc_attn_pre 1x4 rms=0.4974405 last=0.118311,0.000263877,0.00115387,0.987821
0 hc_attn_comb 1x4x4 rms=0.4597018 last=0.865747,0.00130659,0.000743912,0.0986125
0 ffn_in 1x5120 rms=0.1221774 last=-0.229742,-0.0505665,0.0803453,-0.0617921
0 gate_logits 1x384 rms=3.386788 last=-2.51547,-3.22332,-3.39591,-4.42114
0 routing 137:0.388227 340:0.308397 76:0.28816 280:0.197264 146:0.173854 204:0.144099
0 shared_expert 1x5120 rms=0.08083766 last=-0.0458133,-0.0138773,-0.078259,-0.0119406
0 ffn_out 1x5120 rms=0.09915062 last=-0.0374424,0.020649,-0.102659,-0.02352
0 hc_ffn_pre 1x4 rms=0.4335888 last=0.844846,0.192017,0.000442889,0.0369039
0 hc_ffn_comb 1x4x4 rms=0.439081 last=0.947475,0.034484,0.00136973,0.00631206
0 layer_out 1x4x5120 rms=0.1218603 last=-0.119561,0.0235592,-0.00316627,-0.024443
1 engram_rows 1x24x256 rms=0.8331252 last=-0.231293,-0.367966,0.935684,-0.105133
1 engram_out 1x4x5120 rms=0.1546421 last=-0.122426,0.0221743,0.00928837,-0.0244477
1 layer_in 1x4x5120 rms=0.1546421 last=-0.122426,0.0221743,0.00928837,-0.0244477
1 attn_in 1x5120 rms=0.02000561 last=-0.0219213,0.0018824,0.00714021,-0.00436105
1 window_kv 1x512 rms=0.2953046 last=0.140625,-0.0546875,0.5625,0.28125
1 attn_q 1x64x512 rms=2.02879 last=-0.682071,-1.00714,-1.27692,-0.744936
1 attn_values 1x64x512 rms=0.1446602 last=0.0340692,0.128233,0.0503348,-0.0142255
1 attn_out 1x5120 rms=0.4853781 last=0.808592,-0.0497956,0.493409,-0.736972
1 hc_attn_pre 1x4 rms=0.5220306 last=0.843343,0.615496,1.0218e-05,2.2232e-05
1 hc_attn_comb 1x4x4 rms=0.4862508 last=0.943151,0.0450073,7.46909e-05,0.0019447
1 ffn_in 1x5120 rms=0.1257847 last=0.00275502,-0.00531376,0.141485,-0.130784
1 gate_logits 1x384 rms=3.570035 last=-3.99378,-3.50732,-2.66699,-3.35211
1 routing 16:0.439201 374:0.251653 218:0.262017 34:0.15066 124:0.250912 362:0.145557
1 shared_expert 1x5120 rms=0.03857743 last=-0.0109967,-0.0404739,0.0127364,0.0146643
1 ffn_out 1x5120 rms=0.05022772 last=0.0477092,-0.100784,0.0288505,-0.000924334
1 hc_ffn_pre 1x4 rms=0.3746167 last=0.399504,0.629153,0.0768678,0.00231233
1 hc_ffn_comb 1x4x4 rms=0.4686801 last=0.859083,0.00171682,0.000261243,0.123384
1 layer_out 1x4x5120 rms=0.162565 last=0.143896,-0.12979,0.186641,-0.22458
2 layer_in 1x4x5120 rms=0.162565 last=0.143896,-0.12979,0.186641,-0.22458
2 attn_in 1x5120 rms=0.03061151 last=-0.00660205,-0.016744,0.0385237,-0.0199462
2 window_kv 1x512 rms=0.3657771 last=0.0585938,0.203125,0.0146484,0.46875
2 compressed_latent 1x512 rms=0.3866629 last=-0.238532,-0.614761,0.301725,0.180447
2 compressed_kv 1x512 rms=0.387526 last=-0.234375,-0.703125,0.351562,0.175781
2 index_k 1x128 rms=0.4167074 last=-0.75,-0,0.25,0.5
2 index_q 1x32x128 rms=2.739001 last=1.5,3,1,1
2 attn_q 1x64x512 rms=1.465426 last=2.61317,0.676534,-0.568553,0.225615
2 attn_values 1x64x512 rms=0.1349158 last=0.145917,-0.0908516,-0.0295732,0.163613
2 attn_out 1x5120 rms=0.3942551 last=0.16177,-0.153218,0.120112,0.512072
2 hc_attn_pre 1x4 rms=0.4981068 last=0.986784,0.1358,0.0157744,0.00296488
2 hc_attn_comb 1x4x4 rms=0.4791679 last=0.929776,0.0412846,0.000543976,0.000498947
2 ffn_in 1x5120 rms=0.1390168 last=0.0846966,-0.116523,0.159511,-0.0655744
2 gate_logits 1x384 rms=3.152264 last=-3.2641,-2.87227,-2.75513,-3.64246
2 routing 15:0.334818 343:0.312558 303:0.282067 59:0.204843 255:0.194811 291:0.170903
2 shared_expert 1x5120 rms=0.04184153 last=0.00927698,0.0117339,-0.0203015,0.00983465
2 ffn_out 1x5120 rms=0.05470403 last=-0.0464425,0.0297423,0.0291372,-0.00904555
2 hc_ffn_pre 1x4 rms=0.4848755 last=0.00163669,0.969655,0.0129314,0.00414537
2 hc_ffn_comb 1x4x4 rms=0.4145314 last=0.515426,0.463695,0.000170552,0.0102449
2 layer_out 1x4x5120 rms=0.1543885 last=-0.0100592,-0.0979896,0.144564,-0.0887507
20 layer_in 1x4x5120 rms=1.124587 last=0.37137,-0.1923,0.519634,-0.624631
20 attn_in 1x5120 rms=0.0226135 last=0.021392,0.0261913,0.0040367,-0.0333257
20 window_kv 1x512 rms=0.6474404 last=0.21875,-0.46875,-0.375,0.28125
20 compressed_latent 1x512 rms=0.8850198 last=0.214424,-1.1503,-0.0551854,0.0843578
20 compressed_kv 1x512 rms=0.880977 last=0.15625,-1.25,-0,0.15625
20 index_k 1x128 rms=0.7388081 last=0,0.75,-0.75,1
20 index_q 1x32x128 rms=2.767114 last=-2,-2,1,-1
20 attn_q 1x64x512 rms=1.144753 last=-0.428048,1.18531,-0.326016,0.226699
20 attn_values 1x64x512 rms=0.2617281 last=-0.179671,-0.0818831,-0.0168179,0.249911
20 attn_out 1x5120 rms=0.5599253 last=-1.02521,0.355841,0.14777,0.674016
20 hc_attn_pre 1x4 rms=0.4303887 last=0.813467,0.0735039,0.263353,0.0667221
20 hc_attn_comb 1x4x4 rms=0.4724186 last=0.887187,0.085883,0.0344379,0.000353205
20 ffn_in 1x5120 rms=0.3076531 last=0.139522,-0.158619,0.432115,-0.339183
20 gate_logits 1x384 rms=4.879999 last=-6.5138,-5.21487,-3.53841,-3.87976
20 routing 278:0.338012 307:0.268079 33:0.249999 56:0.239843 249:0.220033 13:0.184035
20 shared_expert 1x5120 rms=0.1150838 last=0.10148,0.101402,-0.0534314,-0.0100415
20 ffn_out 1x5120 rms=0.1511556 last=0.14924,0.228723,0.0947816,-0.00174846
20 hc_ffn_pre 1x4 rms=0.4594572 last=0.383793,0.817822,0.1637,0.0384308
20 hc_ffn_comb 1x4x4 rms=0.494527 last=0.97542,5.43515e-05,0.0125923,0.0036794
20 layer_out 1x4x5120 rms=1.121649 last=-0.0923779,0.485063,0.752456,-0.168249
39 layer_in 1x4x5120 rms=7.399954 last=10.322,1.29586,1.47067,-4.87959
39 attn_in 1x5120 rms=0.02622892 last=0.0414117,0.0409364,0.0158929,0.0258291
39 window_kv 1x512 rms=1.562825 last=0.5625,-0.5,-0.5625,-0.46875
39 attn_q 1x64x512 rms=1.476556 last=0.601103,0.351142,0.0657928,3.19792
39 attn_values 1x64x512 rms=0.7902204 last=0.0816772,-0.234849,-0.15192,0.405602
39 attn_out 1x5120 rms=3.926052 last=-7.26152,-7.33473,4.03785,-0.262738
39 hc_attn_pre 1x4 rms=0.2428982 last=0.159271,0.408082,0.20875,0.0228803
39 hc_attn_comb 1x4x4 rms=0.4215833 last=0.871045,0.000400532,0.0768664,0.0401368
39 ffn_in 1x5120 rms=0.497372 last=-0.0677223,-0.142355,0.655783,0.174968
39 gate_logits 1x384 rms=15.46693 last=-14.3487,-19.8124,-12.4598,-13.2057
39 routing 188:1.4984 83:0.000954656 119:0.000226058 121:0.000171911 231:0.000126078 203:0.000117915
39 shared_expert 1x5120 rms=60.5519 last=-39.7868,-3.60528,24.4878,16.8032
39 ffn_out 1x5120 rms=127.1484 last=-98.1499,70.4783,45.8993,7.61174
39 hc_ffn_pre 1x4 rms=0.3706844 last=8.0287e-05,0.00239349,0.016233,0.741187
39 hc_ffn_comb 1x4x4 rms=0.3793065 last=0.135534,0.00477671,0.835298,0.0245009
39 layer_out 1x4x5120 rms=151.4922 last=-197.712,136.674,102.272,17.2494
-1 final_norm 1x5120 rms=0.2333284 last=0.230468,0.304822,0.192917,0.172212
captured 37 6.86015,0.113953,2.33013,-5.21796
captured 38 8.49405,1.7862,1.74882,-5.06682
captured 39 11.6846,8.88508,3.18569,2.4859
top 16:24.0717 603:21.8841 339:21.6711 14:19.3717 305:17.3768
```

## 7. Performance

Objectifs, tous les experts en VRAM, mode `Approx`, mesurés par `gmodel_bench` : une passe de 1 token en 45 ms, de 4 tokens en 75 ms. Au plus 2 envois par couche sans expert en RAM (A avec le B précédent, puis A2). Le processeur passe moins de 100 µs par couche hors attente. `gmodel_bench` affiche `Timing`, le temps de chaque partie d'une couche par les horodatages, et ne donne jamais une vitesse calculée autrement que par une vraie génération.

Utilise `eng_prof` (`prof::Scope`, `prof::track`) pour que ces temps apparaissent dans la chronologie.

## 8. Tests à livrer

1. Petit modèle synthétique complet, construit comme dans `src/model/tests/synthetic.h`, avec Engram et des tailles permises par les noyaux : comparaison étape par étape avec `model::Transformer`, sans fichier réel.
2. Le même avec trop peu de VRAM, puis trop peu de RAM : experts en VRAM, RAM et SSD mélangés, mêmes résultats aux seuils près.
3. Passes découpées au hasard de 1 à 8, retours arrière, nouvelles conversations : comparés à un modèle neuf.
4. Mode approché avec un disque lent simulé : les poids appliqués correspondent à `Chooser::Stats`.
5. Erreurs injectées : lecture refusée, `Device::inject_submit_error`, annulation du chargement. Pas de blocage, puis `truncate(0)` et une passe juste.
6. Aucune allocation du module après la dixième passe.
