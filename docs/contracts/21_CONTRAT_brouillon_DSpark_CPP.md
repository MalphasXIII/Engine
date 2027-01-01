# Contrat de module : `dspark`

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

- `src/core/include/eng/core/backend.h` et `src/core/src/generator.cpp` : qui appelle `propose`, et comment.
- `src/spec/include/eng/spec/spec.h` et `src/spec/src/*.cpp` : `Draft`, `Sampler`, `verify`. La règle sur `q` est essentielle.
- `src/model/src/ops.cpp` et `transformer.cpp` : les mêmes Hyper-Connections et experts que le grand modèle.
- `src/quant/include/quant/quant.h` : MXFP4 et BF16.

Le module se compile dans l'arbre du projet, ajouté par `add_subdirectory` après les modules cités. Les cibles CMake existantes sont `eng_vk`, `eng_quant`, `eng_gguf`, `eng_io`, `eng_model`, `eng_tok`, `eng_cache`, `eng_mem`, `eng_spec`, `eng_par`, `eng_prof` et `eng_generate`. La compilation du module seul n'est pas demandée ici : cette règle remplace celle des contrats précédents. Les tests sont de simples exécutables qui renvoient 0 en cas de succès, enregistrés par `add_test`. Ceux qui ont besoin de la carte portent `LABELS gpu` et `RUN_SERIAL TRUE`. Ceux qui ont besoin du modèle complet portent `LABELS model`, reçoivent les chemins en arguments, et ne sont enregistrés que si la variable CMake `ENG_MODEL_DIR` est définie.

Ne livre que ton module, plus les fichiers existants que ce contrat te demande explicitement de modifier. Les modules des autres contrats dont tu as besoin sont donnés par leur interface figée : ils sont écrits en parallèle.

## 1. But

DSpark est un petit réseau livré avec le modèle. Il lit ce que le grand modèle vient de calculer et propose 5 tokens d'un coup. Le grand modèle les vérifie ensuite en une seule passe.

## 2. Fichiers

```
src/dspark/CMakeLists.txt                     -> bibliothèque statique eng_dspark
src/dspark/README.md
src/dspark/include/eng/dspark/drafter.h
src/dspark/include/eng/dspark/reference.h     version lente et exacte, sur le processeur
src/dspark/src/*.cpp
src/dspark/shaders/*                          si nécessaire
src/dspark/tests/test_reference.cpp, test_drafter.cpp
src/dspark/tools/dspark_compare.cpp           -> exécutable dspark_compare
```

## 3. Interfaces figées

### À écrire

```cpp
#pragma once
// eng/dspark/drafter.h
#include "eng/core/backend.h"
#include "eng/cpuexp/cpu_experts.h"
#include "eng/gattn/attention.h"
#include "eng/gmodel/gpu_model.h"
#include "eng/io/io.h"

namespace eng::dspark {

struct Options {
    bool compact_weights = true;                  // large BF16 matrices become Q8_0 when loaded
};

class Drafter final : public core::Drafter, public gmodel::PassListener {
public:
    static std::uint64_t vram_bytes(const gguf::Model& file, const Options& options);
    static std::uint64_t ram_bytes(const gguf::Model& file, const Options& options);
    // `file` is the DSpark GGUF. The caller registers the object with target.set_listener().
    // Everything must outlive the object. Throws core::Error.
    Drafter(vk::Device& device, vk::Kernels& kernels, gops::StreamOps& stream, gops::DenseRunner& dense, gattn::AttentionCore& core,
            io::IoEngine& io, par::Pool& pool, const gguf::Model& file, gmodel::GpuModel& target, const Options& options,
            const core::Progress& progress = {});
    ~Drafter() override;

    int max_tokens() const override;              // 5
    void propose(core::Token last, int max_tokens, const spec::SamplingParams& params, spec::Rng& rng, spec::Draft& out) override;
    vk::Status observe(vk::Cmd& c, std::int64_t first, std::uint32_t n, std::uint64_t hidden) override;
    void truncated(std::int64_t size) override;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace eng::dspark
```

```cpp
#pragma once
// eng/dspark/reference.h: plain loops in double on the processor. Slow; for tests and dspark_compare.
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <vector>

#include "eng/gguf/model.h"

namespace eng::dspark {

struct BlockOutput {
    std::vector<float> hidden;                    // [5][5120], collapsed stream before output_norm
    std::vector<float> logits;                    // [5][vocab], without the Markov bias
};
class Reference {
public:
    // embedding(token, out) and head(x, out) come from the large model.
    Reference(const gguf::Model& file, std::function<void(std::int32_t, float*)> embedding,
              std::function<void(const float*, float*)> head);
    ~Reference();
    void observe(std::int64_t first, std::span<const float> hidden);   // [n][3][5120]
    void truncate(std::int64_t size);
    BlockOutput block(std::int32_t last);         // position of `last` = positions observed so far
    void markov(std::int32_t previous, std::span<float> bias) const;   // [vocab]
    float confidence(std::span<const float> hidden, std::int32_t previous) const;   // after the sigmoid

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace eng::dspark
```

### Fournies par les autres contrats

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
## Règles de la carte graphique

Mesures faites sur la RX 7600 XT de la machine : lecture de la VRAM 281 Go/s ; un envoi vide suivi de son attente coûte 133 µs ; PCIe 6,4 à 7,1 Go/s ; 256 Mio seulement de VRAM visibles par le processeur ; un tampon fait au plus 2 Gio ; sous-groupes de 32 ou 64.

- Aucun descripteur : tout passe par des adresses (`GL_EXT_buffer_reference`, disposition `scalar`) et des constantes poussées, 128 octets au plus. Inclus `src/vk/shaders/common.glsl` plutôt que de recopier ses définitions.
- Les fonctions activées sont celles de `src/vk/src/device.cpp`, à partir de la ligne 317 : int8, int16, int64, float16, produit entier, taille de sous-groupe imposée, sous-groupes complets. **Pas de float64 ni d'atomiques sur float** : n'en utilise pas. Si une autre fonction te manque, dis-le dans le README.
- Une seule file de calcul enregistre à la fois. Une fonction `record` ajoute des commandes à un `vk::Cmd` ouvert. Sauf mention contraire, elle met les barrières nécessaires entre ses propres étapes **et une à la fin**, mais suppose que ses entrées sont déjà visibles.
- La mémoire écrite par le processeur pour une passe (paramètres, tables) ne peut être réécrite qu'une fois le ticket de cette passe atteint. Prévois au moins deux jeux, choisis en alternance.
- Rien n'est alloué, et aucun pipeline n'est compilé, après la création. Les pipelines sont tous créés au démarrage.
- Zéro message de la couche de validation, synchronisation comprise (`DeviceOptions::validation` et `validation_sync`). Chaque test de carte accepte `--validation`, comme ceux de `src/vk/tests`.
- Les erreurs sont rendues par `vk::Status` ou `vk::Result`, sans exception, sauf mention contraire.

## 4. Le fichier

`dspark-DeepSeek-V4.1-Flash-1214-MXFP4.gguf`, 8,5 Go, architecture `dflash`. Lis ces valeurs dans les métadonnées et refuse un fichier différent : 3 couches, dimension 5120, 64 têtes de 512, 64 valeurs tournées, base 10 000, fenêtre 128, 128 experts dont 3 actifs, échelle 1,5, 4 copies, 20 tours de Sinkhorn, `block_size` 5, `target_layers` [37, 38, 39], `tokenizer.ggml.mask_token_id` 128799.

Dimensions dans l'ordre GGUF, colonnes d'abord.

| Tenseur | Dimensions | Type | Rôle |
|---|---|---|---|
| `fc.weight` | 15360, 5120 | BF16 | Réunit les 3 états du grand modèle |
| `enc.output_norm.weight` | 5120 | F32 | Norme après `fc` |
| `blk.0-2.attn_q_a`, `attn_q_b`, `attn_kv` | 5120×1280, 1280×32768, 5120×512 | BF16 | Attention |
| `blk.0-2.attn_output_a` | 4096, 8192 | BF16 | 8 groupes de 1024 lignes |
| `blk.0-2.attn_output_b` | 8192, 5120 | BF16 | |
| `blk.0-2.attn_q_a_norm`, `attn_kv_a_norm`, `attn_norm`, `ffn_norm` | 1280, 512, 5120, 5120 | F32 | |
| `blk.0-2.attn_sinks` | 64 | F32 | |
| `blk.0-2.hc_{attn,ffn}_{fn,base,scale}` | 20480×24, 24, 3 | F32 | Comme le grand modèle |
| `blk.0-2.ffn_gate_inp` | 5120, 128 | F32 | Routeur |
| `blk.0-2.exp_probs_b.bias` | 128 | F32 | |
| `blk.0-2.ffn_{gate,up,down}_exps` | 5120×2304×128, ou 2304×5120×128 | MXFP4 | 18,8 Mo par expert |
| `blk.0-2.ffn_{gate,up,down}_shexp` | | BF16 | Expert partagé |
| `output_norm.weight` | 5120 | F32 | |
| `markov_w1.weight`, `markov_w2.weight` | 256, 129280 | BF16 | Tête Markov |
| `conf_proj.weight` | 5376, 1 | F32 | Confiance |

Ni table de tokens, ni matrice de sortie : celles du grand modèle servent, par `GpuModel::embedding` et `output_matrix`.

## 5. Calcul

**Suivi du grand modèle (`observe`).** Pour chaque position `p` traitée : `m = norme(fc · [h37, h38, h39])` avec `enc.output_norm`. Puis, pour chaque couche du brouillon, `kv = kv_norm(attn_kv · m)`, tourné à la position `p`, arrondi en fp8 par 32 (`AttentionCore::rotate_fp8`), rangé dans l'anneau de cette couche. `m` va **directement** dans `attn_kv`, sans `attn_norm`. Un anneau de 160 positions permet de reprendre 16 positions.

**Proposition (`propose`).** `S` = taille du grand modèle. `last` est connu mais pas encore traité : sa position est `S`.

1. Bloc de 5 tokens : `last`, puis 4 fois 128799. Positions `S` à `S+4`. Tokens décodés, recopiés dans les 4 copies.
2. Trois couches, avec le même schéma d'Hyper-Connections que le grand modèle : première réduction (1, 0, 0, 0), et chaque sous-couche se réduit avec le `pre` de la précédente.
3. Attention : `q` et `kv` du bloc à partir de l'entrée normalisée. Chaque requête voit les 128 dernières positions de l'anneau (`S-128` à `S-1`) **et les 5 lignes du bloc, y compris celles qui la suivent** : l'attention n'est pas causale dans le bloc. `CoreCall::extra` sert à cela. Pas de KV compressé.
4. Experts : 3 sur 128, mêmes formules de score et de poids, échelle 1,5. Plus l'expert partagé. SwiGLU borné à 10 (`swiglu_clamp_exp` et `swiglu_clamp_shexp` du fichier).
5. `x` = flux réduit avec le dernier `pre`. `base = sortie · output_norm(x)`, 5 lignes de logits.
6. De `i = 0` à 4, avec `prev` = `last`, puis le token précédent : `logits = base[i] + markov_w2 · markov_w1[prev]` ; tirage ; `confiance = sigmoid(conf_proj · [x[i], markov_w1[prev]])`, avec `x` **avant** `output_norm`.

Un `observe` n'a pas eu lieu, ou `S` vaut 0 : ne propose rien.

**Tirage.** `Sampler::probabilities` avec les paramètres de la demande, et la ligne obtenue va dans `out.q`. Le token est tiré **de cette même ligne**. C'est la condition pour que la vérification ne change pas la loi du modèle. En glouton : le plus grand logit, `q` vide. `out` peut déjà contenir quelque chose : n'ajoute qu'à la suite, tokens `Source::Model`.

`max_tokens` plus petit que 5 : le bloc garde ses 5 positions, car le réseau a été entraîné ainsi, mais la boucle de l'étape 6 s'arrête plus tôt.

## 6. Mémoire

- Les 384 experts pèsent environ 7,2 Go. Ils vont en RAM, chargés au démarrage, et sont calculés par `CpuExperts`. Une proposition lit au plus 45 experts, 846 Mo : au moins 18 ms à 47 Go/s. C'est le coût principal. Affiche combien d'experts distincts sont vraiment lus.
- Les autres poids vont en VRAM, environ 1,2 Go en BF16. `compact_weights` les convertit en Q8_0 au chargement (blocs de 32 valeurs : un float16 `d`, puis 32 int8 ; `d` = plus grande valeur absolue / 127), sauf les plus petits. Annonce l'erreur de conversion, ne la suppose pas.
- `ffn_gate_inp` est en F32, sans noyau : convertis en BF16 si c'est sans perte, sinon calcule-le sur le processeur.
- La carte ne doit pas attendre le brouillon entre deux `observe` : son enregistrement fait partie de la passe du grand modèle.

## 7. Performance

Objectifs : `observe` ajoute moins de 1 ms à une passe ; `propose` en 30 ms pour 5 tokens, dont moins de 5 ms pour l'étape 6. Le contrôleur de spéculation mesure le gain réel et coupe le brouillon s'il fait perdre du temps.

### Comparaison avec la référence

La référence est `eng_model`, écrit en double précision sur le processeur. La carte calcule en float : on ne demande pas l'égalité des bits. Pour deux tableaux `a` (carte) et `r` (référence) :

- erreur relative : `sqrt(sum((a-r)²) / sum(r²))`, calculée par position ;
- erreur maximale : `max|a-r| / rms(r)`.

Les seuils sont donnés étape par étape. Ils sont des **objectifs fixés d'avance** : si tu penses qu'un seuil est hors d'atteinte en float, explique-le dans le README, ne le desserre pas dans le test.

Seuils contre `Reference`, en BF16 et avec les experts calculés en scalaire : 1e-4 sur `hidden`, 2e-4 sur les logits. Avec les réglages rapides : affiche l'écart et l'accord des tokens.

### `dspark_compare`

`dspark_compare <premier shard> <engram> <dspark> <texte>` : lance le grand modèle de référence avec `capture` = {37, 38, 39}, donne ses états à `Reference` et à `Drafter`, compare, puis affiche les tokens proposés à côté de ceux que le grand modèle écrit vraiment. C'est la preuve que le brouillon est bien branché : sur un texte ordinaire, une bonne part des premiers tokens doit coïncider. Affiche la part mesurée, sans l'annoncer d'avance.

## 8. Tests à livrer

1. `Reference` sur un petit fichier synthétique contre des valeurs calculées à la main pour l'attention du bloc : masque non causal, positions, fenêtre de moins de 128.
2. `Drafter` contre `Reference` sur ce même fichier, étape par étape.
3. Retours arrière au hasard : mêmes propositions qu'un brouillon neuf.
4. Loi des tokens : 200 000 tirages comparés à `q`, puis `verify` avec ces brouillons redonne la loi du modèle cible sur un petit vocabulaire.
5. Confiance entre 0 et 1, `max_tokens` de 0 à 7, `out` déjà rempli.
6. Fichier d'une autre architecture, tenseur manquant ou de mauvaise forme : erreur claire.
