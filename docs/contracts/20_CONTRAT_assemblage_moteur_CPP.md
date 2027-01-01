# Contrat de module : `backend`

Tu écris un module complet d'un moteur d'inférence local pour un grand modèle MoE (40 couches, 384 experts par couche, 6 actifs par token) sous Windows 11. Ce document contient tout ce qu'il te faut : le reste utile du projet est dans l'archive jointe.

## Règles générales

- Langage : C++20, MSVC 19.44 (Visual Studio Build Tools 2022), CMake 3.28 ou plus, Ninja. Doit compiler sans avertissement avec `/W4 /permissive- /utf-8 /EHsc`. Bibliothèque standard seulement, plus `<immintrin.h>` si utile. Tout usage d'AVX2 ou d'AVX-512 passe par une détection CPUID, avec une version scalaire qui donne le même résultat. API Win32 autorisée. Toute cible qui inclut `<windows.h>` définit elle-même `NOMINMAX` et `WIN32_LEAN_AND_MEAN` dans son CMakeLists.txt, en privé.
- Code entièrement original. Ne copie et n'adapte aucun code venant d'un autre moteur d'inférence (llama.cpp, ggml, vLLM, Strata, etc.).
- Machine cible : Xeon W-2123 (4 cœurs, 8 threads, AVX2 et AVX-512F/BW/DQ/VL, pas de VNNI), 64 Go de RAM, Radeon RX 7600 XT 16 Go. Pas de CUDA, HIP ni Python.
- L'interface publique ci-dessous est figée : mêmes noms, mêmes types, mêmes signatures. Tu peux ajouter du privé, rien changer au public. Si un point te semble impossible ou ambigu, garde l'interface et signale-le dans le README.
- **Tu ne peux rien exécuter sur la machine cible. La compilation, les tests et les mesures seront faits ici, par nous.** Livre donc le code source de tous les tests avec le module, prêts à lancer. N'écris jamais qu'un test passe ou qu'une vitesse est atteinte.
- Livre tous les fichiers en entier, chacun précédé de son chemin, ou une archive zip. Aucun « reste inchangé », aucun TODO, aucune fonction vide, aucun résultat simulé présenté comme réel.
- Commentaires et identifiants en anglais, README en français. Le README contient : les choix de conception, les commandes de compilation et de test, la liste de tes hypothèses sur la machine ou l'interface, et les points dont tu doutes.

## 0. L'archive jointe

Ce contrat est accompagné de `kroll-engine-sources.zip`, les vraies sources du projet. Ouvre-la avant d'écrire. Elle fait foi pour tout ce qui existe déjà : utilise les vrais noms, les vraies signatures et les vraies unités, sans rien supposer.

Les fichiers à lire pour ce module :

- `src/core/include/eng/core/{backend,generator}.h`, `src/core/include/eng_core.h`, `src/core/src/abi.cpp`, `src/core/CMakeLists.txt` : ce que tu dois fournir et qui l'appelle.
- `src/tok/include/eng/tok/{tokenizer,chat}.h` : le texte.
- `src/mem`, `src/cache`, `src/io`, `src/vk`, `src/par`, `src/prof` : les pièces à assembler, par leurs en-têtes.
- `src/model/tools/model_run.cpp` : un exemple d'ouverture du modèle.

Le module se compile dans l'arbre du projet, ajouté par `add_subdirectory` après les modules cités. Les cibles CMake existantes sont `eng_vk`, `eng_quant`, `eng_gguf`, `eng_io`, `eng_model`, `eng_tok`, `eng_cache`, `eng_mem`, `eng_spec`, `eng_par`, `eng_prof` et `eng_generate`. La compilation du module seul n'est pas demandée ici : cette règle remplace celle des contrats précédents. Les tests sont de simples exécutables qui renvoient 0 en cas de succès, enregistrés par `add_test`. Ceux qui ont besoin de la carte portent `LABELS gpu` et `RUN_SERIAL TRUE`. Ceux qui ont besoin du modèle complet portent `LABELS model`, reçoivent les chemins en arguments, et ne sont enregistrés que si la variable CMake `ENG_MODEL_DIR` est définie.

Ne livre que ton module, plus les fichiers existants que ce contrat te demande explicitement de modifier. Les modules des autres contrats dont tu as besoin sont donnés par leur interface figée : ils sont écrits en parallèle.

## 1. But

Assembler toutes les pièces en un moteur utilisable. Ce module définit `core::make_backend`. Dès que la cible `eng_backend` existe, `src/core` construit `eng_core.dll`, que le serveur charge déjà. C'est la pièce qui fait répondre le vrai DeepSeek dans l'interface.

## 2. Fichiers

```
src/backend/CMakeLists.txt                    -> bibliothèque statique eng_backend
src/backend/README.md
src/backend/include/eng/backend/budget.h
src/backend/src/*.cpp
src/backend/tests/test_budget.cpp, test_text.cpp, test_model.cpp
src/backend/tools/engine_run.cpp              -> exécutable engine_run
src/backend/tools/quality.cpp                 -> exécutable quality
CMakeLists.txt                                (racine, modifié : ajoute les modules dans le bon ordre)
src/core/CMakeLists.txt                       (modifié si nécessaire)
```

`src/core` teste `if(TARGET eng_backend)` : ton module doit donc être ajouté avant lui, alors qu'il utilise ses en-têtes. Règle ce point proprement, par exemple avec une cible d'interface `eng_core_api`. Le test `core_abi_smoke` doit continuer à passer.

## 3. Interfaces

### Figée, à écrire : `eng/backend/budget.h`

```cpp
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace eng::backend {

struct Machine {
    std::uint64_t vram_budget = 0;                // what the OS lets this process use now
    std::uint64_t ram_available = 0;              // physical memory free now
    std::uint32_t physical_cores = 0;
};
struct Needs {
    std::uint64_t vram_fixed_model = 0;           // GpuModel::vram_bytes for `context`
    std::uint64_t vram_per_token = 0;             // state growth with the context
    std::uint64_t vram_draft = 0, ram_draft = 0;  // 0 without a draft model
    std::uint64_t ram_fixed = 0;                  // embeddings, staging, Engram rows
    std::uint64_t experts_total = 0;              // bytes of all experts
};
struct Limits { std::uint64_t vram = 0, ram = 0; std::uint32_t context = 0, threads = 0; };   // 0 = automatic
struct Budget {
    std::uint64_t vram_experts = 0, ram_experts = 0;
    std::uint32_t context = 0, threads = 0;
    bool draft = false;
    std::vector<std::string> notes;               // choices worth showing, in plain words
};
// Pure function. Throws core::Error(ENG_E_MEMORY) with the missing amount when the model cannot run.
Budget plan(const Machine& machine, const Needs& needs, const Limits& limits);

}  // namespace eng::backend
```

### Fournies par les autres contrats

`make_backend`, `Backend`, `Model`, `Drafter` et `Text` sont dans `src/core/include/eng/core/backend.h`.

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
namespace eng::dspark {                           // contract 21, eng/dspark/drafter.h
struct Options { bool compact_weights = true; };
class Drafter final : public core::Drafter, public gmodel::PassListener {
public:
    static std::uint64_t vram_bytes(const gguf::Model& file, const Options& options);
    static std::uint64_t ram_bytes(const gguf::Model& file, const Options& options);
    Drafter(vk::Device& device, vk::Kernels& kernels, gops::StreamOps& stream, gops::DenseRunner& dense, gattn::AttentionCore& core,
            io::IoEngine& io, par::Pool& pool, const gguf::Model& file, gmodel::GpuModel& target, const Options& options,
            const core::Progress& progress = {});
    ~Drafter() override;
    int max_tokens() const override;
    void propose(core::Token last, int max_tokens, const spec::SamplingParams& params, spec::Rng& rng, spec::Draft& out) override;
    vk::Status observe(vk::Cmd& c, std::int64_t first, std::uint32_t n, std::uint64_t hidden) override;
    void truncated(std::int64_t size) override;
};
}
```

Le brouillon arrivera plus tard : une option CMake `ENG_WITH_DSPARK`, désactivée par défaut, compile son branchement. Sans elle, `drafter()` rend `nullptr` et le moteur marche avec le brouillon par n-grammes.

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

## 4. `make_backend`

1. Ouvre le modèle (`gguf::Model::open` avec `search_dirs` et `engram`), le tokenizer, puis la carte. Une table Engram absente est une erreur `ENG_E_FILE` claire : le modèle ne marche pas sans elle.
2. Mesure la machine, appelle `plan`, crée dans l'ordre : carte, noyaux, lectures SSD, threads, liaisons, gestion de la mémoire, modèle, brouillon.
3. `ExpertStore::warm_up`, en ayant d'abord relu l'usage appris. La progression couvre tout le chargement, en octets, sans reculer.
4. Annulation ou erreur : tout est libéré, dans l'ordre inverse, et l'erreur garde un message utile avec le fichier ou la quantité en cause.

**Budget automatique.** VRAM : le budget donné par Windows, moins 512 Mio, moins les besoins fixes ; le reste va aux experts. RAM : la mémoire libre moins 6 Gio laissés au système, moins les besoins fixes ; le reste aux experts, sans dépasser leur total. Contexte : 131 072 tokens, réduit par moitiés jusqu'à 8 192 s'il ne reste pas 4 Gio de VRAM aux experts. Threads : un par cœur physique. Le brouillon est abandonné, avec une note, s'il fait descendre les experts en RAM sous 16 Gio. Une limite donnée par l'utilisateur est toujours respectée. Un minimum physique existe : une couche doit pouvoir tenir ses 48 experts au pire en RAM.

**Mémoire de travail.** Utilise `cache::Policy::Adaptive`, `max_open_tickets` à 2, et `expert_slot_bytes` par couche.

**Usage appris.** `save_usage` toutes les 10 minutes de travail et à la fermeture, dans `%LOCALAPPDATA%\KrollEngine\usage-<empreinte>.bin`, écrit dans un fichier temporaire puis renommé. L'empreinte dépend du modèle. Un fichier abîmé est ignoré.

## 5. `Text` et les mesures

- `encode_chat` : `tok::render_chat` puis `tok::tokenize`. Effort 0 = réflexion coupée. Un texte qui contient l'écriture d'un token spécial reste du texte. `std::invalid_argument` devient `ENG_E_INVALID`.
- `is_control` : `Tokenizer::is_special`. `end_of_turn` : `eos()`. `end_of_thinking` : `</think>`.
- `model_id` : le nom du modèle dans ses métadonnées, en minuscules, avec des tirets.
- `fill_metrics` : appelable à tout moment depuis un autre thread, sans attendre une passe. `ExpertStore` n'est pas prévu pour plusieurs threads : publie une copie des chiffres à la fin de chaque passe. VRAM, RAM, processeur et carte viennent de `prof::Monitor`. Une valeur non mesurée reste `NaN` ou `ENG_U64_UNKNOWN`, jamais 0. `cache_hit_rate` = paires servies par la VRAM ou la RAM sur les paires demandées. `ssd_read_bytes_per_s` porte sur les 2 dernières secondes.

## 6. Outils

**`engine_run`** `<premier shard> --engram <fichier> [--draft <fichier>] [--mode exact|performance|approx] [--max-tokens n] [--effort n] [--seed n] [--vram-gib x] [--ram-gib x] <question>` : répond dans la console, au fil de l'eau, puis affiche les vraies mesures : premier token, tokens par seconde, taux de présence des experts, octets lus, part de poids sautée, taux d'acceptation. Arguments lus en UTF-16 (`wmain`), sortie en UTF-8. `--trace <fichier>` exporte la chronologie d'`eng_prof`. Ctrl+C arrête proprement la génération, puis le programme.

**`quality`** `<premier shard> --engram <fichier> --text <fichier> [--tokens n] [--skip a,b] [--gap a,b] [--renormalise]` : mesure la perte du mode rapide. Il fait lire le même texte en mode exact, puis dans chaque réglage approché, les tokens étant imposés. Il compare les logits à chaque position et donne : perplexité, divergence KL moyenne et au pire centile, accord du premier token, part de poids sautée et remplacée, temps. Les deux lectures se font l'une après l'autre avec le même moteur ; les logits exacts vont dans un fichier temporaire, 517 Ko par position, supprimé à la fin. Résultat en tableau et en JSON. Il donne des chiffres, pas de jugement.

## 7. Tests à livrer

1. `plan` : au moins 15 cas écrits à la main, dont la machine cible (budget VRAM de 15,2 Gio, 55 Gio de RAM libres), trop peu de VRAM, trop peu de RAM, limites imposées, brouillon abandonné.
2. `Text` sur le tokenizer du petit modèle synthétique, ou avec `ENG_MODEL_DIR` sur le vrai : tokens spéciaux dans un message, effort, conversation à plusieurs tours.
3. `make_backend` sur un petit modèle synthétique : progression, annulation à chaque étape, fichier manquant, erreur de carte injectée, aucune fuite de VRAM (`Device::budget`).
4. `eng_core.dll` chargée par un programme C, avec ce petit modèle : création, génération, annulation, mesures pendant la génération, destruction, trois fois de suite.
5. Avec le modèle réel : « The capital of France is » en mode exact, comparé à la référence `model::Transformer` pour 4 tokens.
