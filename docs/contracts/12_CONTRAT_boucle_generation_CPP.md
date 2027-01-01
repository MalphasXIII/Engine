# Contrat de module : `core`

Tu écris un module complet d'un moteur d'inférence local pour un grand modèle MoE (40 couches, 384 experts par couche, 6 actifs par token) sous Windows 11. Ce document contient tout ce qu'il te faut : tu n'as pas accès au reste du projet.

## Règles générales

- Langage : C++20, MSVC 19.44 (Visual Studio Build Tools 2022), CMake 3.28 ou plus, Ninja. Doit compiler sans avertissement avec `/W4 /permissive- /utf-8 /EHsc`. Bibliothèque standard seulement, plus `<immintrin.h>` si utile. Tout usage d'AVX2 ou d'AVX-512 passe par une détection CPUID, avec une version scalaire qui donne le même résultat. API Win32 autorisée. Toute cible qui inclut `<windows.h>` définit elle-même `NOMINMAX` et `WIN32_LEAN_AND_MEAN` dans son CMakeLists.txt, en privé.
- Code entièrement original. Ne copie et n'adapte aucun code venant d'un autre moteur d'inférence (llama.cpp, ggml, vLLM, Strata, etc.).
- Machine cible : Xeon W-2123 (4 cœurs, 8 threads, AVX2 et AVX-512F/BW/DQ/VL, pas de VNNI), 64 Go de RAM, Radeon RX 7600 XT 16 Go. Pas de CUDA, HIP ni Python.
- L'interface publique ci-dessous est figée : mêmes noms, mêmes types, mêmes signatures. Tu peux ajouter du privé, rien changer au public. Si un point te semble impossible ou ambigu, garde l'interface et signale-le dans le README.
- **Tu ne peux rien exécuter sur la machine cible. La compilation, les tests et les mesures seront faits ici, par nous.** Livre donc le code source de tous les tests avec le module, prêts à lancer. N'écris jamais qu'un test passe ou qu'une vitesse est atteinte.
- Livre tous les fichiers en entier, chacun précédé de son chemin, ou une archive zip. Aucun « reste inchangé », aucun TODO, aucune fonction vide, aucun résultat simulé présenté comme réel.
- Commentaires et identifiants en anglais, README en français. Le README contient : les choix de conception, les commandes de compilation et de test, la liste de tes hypothèses sur la machine ou l'interface, et les points dont tu doutes.

## 1. But

La boucle de génération : transformer une conversation en texte, token par token, le plus vite possible et sans erreur. Ce module relie le modèle, le tokenizer et la spéculation, et les expose par une interface C utilisée par le programme principal, écrit en Rust. Il produit `eng_core.dll`.

Le modèle et le tokenizer sont vus à travers des interfaces abstraites. Les vraies versions sont écrites chez nous ; tu écris des versions factices pour les tests.

## 2. Fichiers

```
src/core/CMakeLists.txt
src/core/README.md
src/core/include/eng_core.h          (copie exacte de l'en-tête C ci-dessous)
src/core/include/eng/core/backend.h
src/core/include/eng/core/generator.h
src/core/src/*.cpp
src/core/tests/*.cpp                 (avec un modèle factice, annoncé comme tel)
```

Le module est ajouté par `add_subdirectory` depuis un projet parent. Son CMakeLists.txt définit la bibliothèque statique `eng_generate` avec `include/` en répertoire public et enregistre les tests par `add_test`. Il doit aussi se compiler seul :

```cmake
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  cmake_minimum_required(VERSION 3.28)
  project(eng_generate LANGUAGES CXX)
  set(CMAKE_CXX_STANDARD 20)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  enable_testing()
endif()
```

Les tests sont de simples exécutables qui renvoient 0 en cas de succès, sans framework.

Cibles : la bibliothèque statique `eng_generate` (toute la logique), et la DLL `eng_core` (l'interface C seulement). La DLL utilise une cible `eng_backend`, fournie par le projet parent, qui définit `make_backend`. Si cette cible n'existe pas, la DLL n'est pas construite et un message l'indique. Le module utilise `eng_spec`, fourni par le parent ou par `-DENG_SPEC_DIR=<dossier>`. Tu n'as pas à livrer ce module : pour tes tests, écris une version minimale marquée comme factice, choisie quand `ENG_SPEC_DIR` est absent.

## 3. Interfaces figées

### Fournie par le module spéculation : `eng/spec/spec.h`

```cpp
#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace eng::spec {

using Token = std::int32_t;
inline constexpr int kMinWindow = 4;
inline constexpr int kMaxWindow = 7;

// xoshiro256++ seeded through splitmix64: same seed, same sequence on every machine.
class Rng {
public:
    explicit Rng(std::uint64_t seed);
    std::uint64_t next();
    double uniform();                             // [0, 1), 53 bits

private:
    std::array<std::uint64_t, 4> s_{};
};

struct SamplingParams {
    float temperature = 1.0f;                     // 0 = greedy
    float top_p = 1.0f;                           // (0, 1]
    float min_p = 0.0f;                           // [0, 1)
    std::int32_t top_k = 0;                       // 0 = off
};

class Sampler {
public:
    explicit Sampler(std::size_t vocab);          // throws std::invalid_argument on 0
    std::size_t vocab() const;
    // Final distribution after temperature, top_k, top_p, min_p; sums to 1. Greedy: 1 on the argmax.
    void probabilities(std::span<const float> logits, const SamplingParams& p, std::span<float> out);
    Token sample(std::span<const float> logits, const SamplingParams& p, Rng& rng);

private:
    std::size_t vocab_;
    std::vector<float> scratch_;
    std::vector<std::int32_t> order_;
};

enum class Source : std::uint8_t { Model, Ngram };

struct DraftToken {
    Token id = 0;
    float confidence = 0;                         // estimated chance of acceptance, 0..1
    Source source = Source::Model;
};

struct Draft {
    std::vector<DraftToken> tokens;               // 0..kMaxWindow; Model tokens come before Ngram tokens
    // One row of `vocab` probabilities per Model token: the distribution that token was SAMPLED from.
    // May be empty: then every token is treated as deterministic.
    std::vector<float> q;
};

struct NgramConfig {
    int min_match = 2;
    int max_match = 8;
    std::size_t max_history = std::size_t{1} << 20;   // tokens searched; older ones are forgotten
};

class NgramDrafter {
public:
    explicit NgramDrafter(const NgramConfig& config);
    ~NgramDrafter();
    NgramDrafter(const NgramDrafter&) = delete;
    NgramDrafter& operator=(const NgramDrafter&) = delete;

    void append(std::span<const Token> tokens);
    void truncate(std::size_t length);            // undo; length <= size(), else std::invalid_argument
    std::size_t size() const;                     // tokens appended and not undone, forgotten ones included
    void clear();
    // Continue history + prefix with up to max_tokens tokens (Source::Ngram), appended to `out`.
    void draft(std::span<const Token> prefix, int max_tokens, std::vector<DraftToken>& out) const;

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

struct Verdict {
    int accepted = 0;                             // drafted tokens kept, 0..n
    Token next = 0;                               // token chosen by the target model right after them
};

// logits: (n + 1) rows of vocab. Row i is the target's output after the last known token and i drafted tokens.
Verdict verify(Sampler& sampler, std::span<const float> logits, const Draft& draft,
               const SamplingParams& p, Rng& rng);

struct ControllerConfig {
    double half_life_passes = 32;
    double min_gain = 1.03;                       // speculation must beat plain decoding by this factor
    int probe_interval = 64;                      // passes between two trials of a disabled or rarely used window
};

struct PassReport {
    int window = 0;                               // drafted tokens verified: 0 or 4..7
    int accepted = 0;
    double draft_ms = 0;
    double verify_ms = 0;                         // whole target pass, expert loading included
};

class Controller {
public:
    explicit Controller(const ControllerConfig& config);
    // Largest window worth drafting now: 0 (plain decoding) or 4..7.
    int next_window() const;
    // After drafting: how many of these tokens to verify, 0 or 4..min(7, size).
    int trim(std::span<const DraftToken> draft) const;
    void report(const PassReport& pass);
    double acceptance_rate() const;               // recent accepted / drafted, 0 when unknown
    double expected_tokens_per_second(int window) const;   // 0 when unknown
    void reset();

private:
    ControllerConfig config_;
    std::vector<double> state_;
};

}  // namespace eng::spec
```

Rappels : `verify` reçoit `n + 1` lignes de logits pour `n` tokens proposés et garantit la même loi que sans spéculation. `Controller::next_window` renvoie 0 ou 4 à 7 ; `trim` renvoie 0 ou au moins 4.

### Interface C exportée : `eng_core.h`

```c
#ifndef ENG_CORE_H
#define ENG_CORE_H
#include <stddef.h>
#include <stdint.h>

#if defined(ENG_CORE_BUILD)
#define ENG_API __declspec(dllexport)
#else
#define ENG_API __declspec(dllimport)
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* All strings are UTF-8 with an explicit length and may contain any byte except NUL.
   struct_size is set by the caller to sizeof the structure. */
#define ENG_ABI_VERSION 1u
#define ENG_U64_UNKNOWN UINT64_MAX     /* not measured; an unknown double is NaN */

typedef struct eng_engine eng_engine;
typedef struct { const char* data; size_t size; } eng_str;

enum { ENG_MODE_DEFAULT = 0, ENG_MODE_EXACT = 1, ENG_MODE_PERFORMANCE = 2, ENG_MODE_APPROX = 3 };
enum { ENG_STATE_LOADING = 0, ENG_STATE_IDLE = 1, ENG_STATE_PREFILL = 2, ENG_STATE_DECODE = 3, ENG_STATE_ERROR = 4 };
enum { ENG_ROLE_SYSTEM = 0, ENG_ROLE_USER = 1, ENG_ROLE_ASSISTANT = 2 };
enum { ENG_TEXT_REASONING = 0, ENG_TEXT_CONTENT = 1 };
enum { ENG_FINISH_STOP = 0, ENG_FINISH_LENGTH = 1, ENG_FINISH_CANCELLED = 2 };
enum {
    ENG_OK = 0, ENG_E_INVALID = 1, ENG_E_NOT_READY = 2, ENG_E_CONTEXT = 3, ENG_E_FILE = 4,
    ENG_E_MEMORY = 5, ENG_E_GPU = 6, ENG_E_CANCELLED = 7, ENG_E_INTERNAL = 8
};

typedef struct {
    uint32_t struct_size;
    int32_t default_mode;              /* ENG_MODE_*, not DEFAULT */
    eng_str model;                     /* first shard */
    eng_str engram;                    /* may be empty */
    eng_str draft;                     /* DSpark file, may be empty */
    const eng_str* search_dirs;        /* where the other shards may be */
    size_t search_dir_count;
    uint64_t vram_limit_bytes;         /* 0 = automatic */
    uint64_t ram_limit_bytes;          /* 0 = automatic */
    uint32_t context_max;              /* 0 = automatic */
    uint32_t cpu_threads;              /* 0 = automatic */
    float max_skipped_weight;          /* approximate mode, 0..1 */
    uint32_t speculation;              /* 0 = off, 1 = on */
} eng_options;

typedef struct {
    int32_t role;
    uint32_t has_reasoning;
    eng_str content;
    eng_str reasoning;
} eng_message;

typedef struct {
    uint32_t struct_size;
    int32_t mode;
    const eng_message* messages;
    size_t message_count;
    float temperature;
    float top_p;
    uint32_t max_tokens;               /* 0 = engine limit */
    uint32_t reasoning_effort;         /* 0 = thinking off, else 1..100 */
    uint32_t has_seed;
    uint32_t reserved;                 /* 0 */
    uint64_t seed;
} eng_request;

typedef struct {
    uint32_t struct_size;
    int32_t reason;                    /* ENG_FINISH_* */
    uint32_t prompt_tokens;
    uint32_t completion_tokens;
    uint32_t context_max;              /* also set with ENG_E_CONTEXT; prompt_tokens too */
} eng_finish;

typedef struct {
    uint32_t struct_size;
    int32_t state;
    int32_t mode;
    uint32_t context_tokens;
    uint32_t context_max;
    uint32_t reserved;
    double ttft_ms, prefill_tps, decode_tps, average_tps;
    double ssd_read_bytes_per_s, cache_hit_rate, speculative_accept_rate, skipped_weight;
    double cpu_percent, gpu_percent;
    uint64_t vram_used, vram_total, ram_used, ram_total;
    uint64_t experts_vram, experts_ram, experts_loaded_from_ssd;
} eng_metrics;

/* Whole UTF-8 characters only. Called on the thread of eng_generate. Return 0 to go on, else stop. */
typedef int32_t (*eng_text_fn)(void* user, int32_t kind, const char* text, size_t size);
/* Loading progress, on the thread of eng_create. Return 0 to go on, else cancel. */
typedef int32_t (*eng_progress_fn)(void* user, uint64_t done_bytes, uint64_t total_bytes);

ENG_API uint32_t eng_abi_version(void);

/* Blocking, may take a minute. On failure *out is NULL. `error` receives a NUL-terminated message,
   cut to error_size; it may be NULL when error_size is 0. */
ENG_API int32_t eng_create(const eng_options* options, eng_progress_fn progress, void* user,
                           eng_engine** out, char* error, size_t error_size);
/* No other call may be running. NULL is allowed. */
ENG_API void eng_destroy(eng_engine* engine);

/* Blocking. One generation at a time: ENG_E_INVALID otherwise. */
ENG_API int32_t eng_generate(eng_engine* engine, const eng_request* request, eng_text_fn text, void* user,
                             eng_finish* finish, char* error, size_t error_size);
/* From any thread; stops the running generation, does nothing otherwise. */
ENG_API void eng_cancel(eng_engine* engine);
/* From any thread, also during a generation. Cheap. */
ENG_API int32_t eng_get_metrics(eng_engine* engine, eng_metrics* out);
/* Returns the length without NUL; copies at most size - 1 bytes and a NUL. */
ENG_API size_t eng_model_id(eng_engine* engine, char* buffer, size_t size);

#ifdef __cplusplus
}
#endif
#endif
```

### Côté modèle : `eng/core/backend.h`

```cpp
#pragma once
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "eng/spec/spec.h"
#include "eng_core.h"

namespace eng::core {

using spec::Token;
enum class Mode : std::uint8_t { Exact, Performance, Approx };

// Carries an ENG_E_* code.
class Error : public std::runtime_error {
public:
    Error(std::int32_t code, const std::string& message) : std::runtime_error(message), code_(code) {}
    std::int32_t code() const { return code_; }

private:
    std::int32_t code_;
};

// One sequence. Called by one thread at a time.
class Model {
public:
    virtual ~Model() = default;
    virtual std::size_t vocab() const = 0;
    virtual std::int64_t context_max() const = 0;
    virtual int max_batch() const = 0;                    // tokens per forward(), at least 8
    virtual std::int64_t size() const = 0;                // tokens already processed
    // Lowest size truncate() accepts besides 0; only the last few tokens can be taken back.
    virtual std::int64_t min_size() const = 0;
    virtual void truncate(std::int64_t size) = 0;         // 0 starts a new sequence
    virtual void set_mode(Mode mode, float max_skipped_weight) = 0;
    // Appends 1..max_batch() tokens. Writes the logits of the last `rows` of them (0..8), in order,
    // rows * vocab() floats. After an exception only truncate(0) is allowed.
    virtual void forward(std::span<const Token> tokens, int rows, std::span<float> logits) = 0;
};

// Neural drafter. It follows the model by itself, truncations included.
class Drafter {
public:
    virtual ~Drafter() = default;
    virtual int max_tokens() const = 0;                   // 1..7
    // `last` is known but not yet processed by the model. Appends Source::Model tokens to `out`, and
    // their distributions to out.q unless greedy.
    virtual void propose(Token last, int max_tokens, const spec::SamplingParams& params, spec::Rng& rng, spec::Draft& out) = 0;
};

struct ChatMessage {
    std::int32_t role = ENG_ROLE_USER;
    std::string content;
    std::string reasoning;
};

class Text {
public:
    virtual ~Text() = default;
    // Whole prompt, start of the answer included. effort 0 = thinking off, else 1..100.
    virtual std::vector<Token> encode_chat(std::span<const ChatMessage> messages, int effort) const = 0;
    virtual const std::string& bytes(Token id) const = 0;  // may be a part of a UTF-8 character
    virtual bool is_control(Token id) const = 0;           // never shown
    virtual Token end_of_turn() const = 0;
    virtual Token end_of_thinking() const = 0;
};

struct Backend {
    virtual ~Backend() = default;
    virtual Model& model() = 0;
    virtual Drafter* drafter() = 0;                        // may be null
    virtual const Text& text() const = 0;
    virtual std::string model_id() const = 0;
    // Fills what it measures itself: VRAM, RAM, SSD, experts, hit rate, CPU and GPU load.
    // Any thread, at any time, cheap.
    virtual void fill_metrics(eng_metrics& m) const = 0;
};

using Progress = std::function<bool(std::uint64_t done, std::uint64_t total)>;   // false = cancel

// Defined by the real engine, and by the tests. Throws Error.
std::unique_ptr<Backend> make_backend(const eng_options& options, const Progress& progress);

}  // namespace eng::core
```

### Boucle : `eng/core/generator.h`

```cpp
#pragma once
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string_view>
#include <vector>

#include "eng/core/backend.h"

namespace eng::core {

struct Request {
    std::vector<ChatMessage> messages;
    std::optional<Mode> mode;                              // empty = default mode
    float temperature = 1.0f;
    float top_p = 1.0f;
    std::uint32_t max_tokens = 0;                          // 0 = up to the context limit
    int effort = 75;                                       // 0 = thinking off
    std::optional<std::uint64_t> seed;
};

struct Finish {
    std::int32_t reason = ENG_FINISH_STOP;
    std::uint32_t prompt_tokens = 0;
    std::uint32_t completion_tokens = 0;
};

struct GeneratorOptions {
    Mode default_mode = Mode::Approx;
    float max_skipped_weight = 0.35f;
    bool speculation = true;
};

// kind is ENG_TEXT_*; whole UTF-8 characters. False = stop.
using Sink = std::function<bool(std::int32_t kind, std::string_view text)>;
using Clock = std::function<std::int64_t()>;               // nanoseconds; empty = QueryPerformanceCounter

class Generator {
public:
    Generator(Backend& backend, const GeneratorOptions& options, Clock clock = {});
    ~Generator();
    Generator(const Generator&) = delete;
    Generator& operator=(const Generator&) = delete;

    // One call at a time. Throws Error; for ENG_E_CONTEXT, `finish` holds the prompt size.
    void generate(const Request& request, const Sink& sink, Finish& finish);
    void cancel();                                         // any thread
    void metrics(eng_metrics& out) const;                  // any thread, never waits for a forward()

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace eng::core
```

## 4. Comportement

**Lecture de la question.** Encode la conversation, puis réutilise ce que le modèle a déjà traité : si le début commun entre ses tokens et la nouvelle question va au moins jusqu'à `min_size()`, tronque et continue de là ; sinon, repart de 0. Garde toujours au moins un token à traiter, pour avoir des logits. Un changement de mode oblige à repartir de 0, car l'état dépend du mode. La question est traitée par blocs de `max_batch()`, avec logits pour le dernier token seulement. Une question qui ne laisse pas la place d'un token de réponse : `ENG_E_CONTEXT`.

**Boucle.** Invariant : le dernier token choisi est connu, mais pas encore traité par le modèle.
1. `Controller::next_window` donne la fenêtre, réduite par la place restante dans le contexte et par `max_tokens`. Une fenêtre réduite à 1, 2 ou 3 devient 0.
2. Le brouillon neuronal propose d'abord, puis les n-grammes complètent. `trim` décide combien garder. Les lignes de `q` doivent rester alignées avec les tokens gardés.
3. Un seul appel : `forward([dernier, d1 .. dn], n + 1 lignes)`.
4. `verify`, puis `truncate` pour enlever exactement les tokens refusés. Fenêtre 0 : `forward` d'un token et tirage simple.
5. `report` au contrôleur, avec les temps mesurés.

**Fin.** Le token de fin de tour arrête la réponse, même au milieu d'un groupe accepté : rien de ce qui suit n'est envoyé ni compté. `max_tokens` compte les tokens produits, réflexion comprise, token de fin exclu, et n'est jamais dépassé. L'état gardé doit permettre de réutiliser la conversation au tour suivant.

**Texte.** Avec la réflexion active, la réponse commence dans la réflexion et passe au contenu après `end_of_thinking`. Les tokens de contrôle ne sont jamais montrés. Les caractères UTF-8 coupés entre deux tokens sont retenus jusqu'à être complets. Des octets invalides deviennent U+FFFD, et un caractère inachevé à la fin aussi. Un envoi par passe et par type de texte au plus.

**Exactitude.** À température 0, le résultat est identique avec et sans spéculation. Avec une graine, deux exécutions identiques donnent le même texte si le contrôleur reçoit les mêmes temps ; explique dans le README pourquoi des temps réels peuvent changer le découpage, et ce que cela implique pour la reproductibilité. Sans graine, elle vient de `BCryptGenRandom`.

**Annulation.** Contrôlée avant chaque `forward`, et par la réponse du récepteur. Une annulation reçue sans génération en cours n'a aucun effet sur la suivante.

**Mesures.** `ttft_ms` : du début de `generate` au premier texte. `prefill_tps` : seulement les tokens vraiment traités. `decode_tps` : tokens produits après le premier, sur leur durée. `average_tps` : tokens produits sur la durée totale. `speculative_accept_rate` : acceptés sur proposés, pour la dernière génération. Avant toute mesure : `NaN`.

**Interface C.** Aucune exception ne sort de la DLL, y compris `std::bad_alloc` et une exception inconnue. Tous les pointeurs, tailles, énumérations et nombres reçus sont contrôlés, avec `struct_size` au moins égal à la taille connue. Le message d'erreur est toujours terminé par NUL et n'est jamais coupé au milieu d'un caractère. Les textes reçus doivent être de l'UTF-8 valide : sinon `ENG_E_INVALID`. Une deuxième génération simultanée est refusée sans déranger la première. `eng_core.h` est inclus avec `ENG_CORE_BUILD` défini dans la DLL ; les tests lient `eng_generate` sans avertissement de liaison.

## 5. Performance

Objectif : moins de 0,3 ms de travail propre par passe, hors modèle, brouillon et `verify`. Aucune copie des logits. Pas d'allocation par passe après les 100 premières, hors historique des tokens.

## 6. Tests à livrer

Modèle factice : ses logits dépendent d'une fonction de hachage de toute la suite de tokens, il vérifie chaque règle d'appel, et fait échouer le test si elle est violée.
1. Température 0 : même texte avec et sans spéculation, avec des brouillons parfaits, mauvais, vides ou de longueur variable, sur 2 000 conversations.
2. Fin de tour et `max_tokens` à chaque position possible d'un groupe accepté.
3. Réutilisation : conversation qui continue, dernière question modifiée, changement de mode, retour impossible.
4. Limite du contexte, au token près.
5. UTF-8 : émojis coupés à chaque octet, octets invalides, réflexion absente ou jamais fermée.
6. Annulation à chaque étape, et exception du modèle, puis génération suivante correcte.
7. Mesures avec une horloge injectée, comparées à des valeurs calculées à la main, et lues par un autre thread en continu.
8. Interface C : chaque code d'erreur, pointeurs nuls, tailles fausses, petits tampons, UTF-8 invalide.
9. Un petit programme en C pur qui inclut `eng_core.h` et fait une génération complète.
