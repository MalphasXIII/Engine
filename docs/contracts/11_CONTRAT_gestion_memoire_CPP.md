# Contrat de module : `mem`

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

Garder les experts du modèle au bon endroit pendant la génération. Un autre module, le cache, **décide** : quel expert va en VRAM, en RAM, ou reste sur le SSD. Ce module-ci **exécute** : il possède la mémoire, lance les lectures et les copies, attend leur fin et dit au calcul quels experts sont prêts. C'est la pièce qui permet à un modèle de 91 Gio d'experts de tourner avec 16 Go de VRAM et 64 Go de RAM.

Le disque et la carte graphique sont vus à travers deux interfaces abstraites. Les vraies versions sont écrites chez nous ; tu écris des versions simulées pour les tests.

Ordres de grandeur : un expert fait 4,7 à 9,8 Mio en trois morceaux. Le SSD lit 2,4 Go/s, la copie vers la carte fait environ 6,5 Go/s, une couche dure environ 1 ms, et il y a 40 couches par passe.

## 2. Fichiers

```
src/mem/CMakeLists.txt
src/mem/README.md
src/mem/include/eng/mem/expert_store.h
src/mem/src/*.cpp
src/mem/tests/*.cpp
src/mem/tools/store_sim.cpp          -> exécutable store_sim
```

Le module est ajouté par `add_subdirectory` depuis un projet parent. Son CMakeLists.txt définit la bibliothèque statique `eng_mem` avec `include/` en répertoire public et enregistre les tests par `add_test`. Il doit aussi se compiler seul :

```cmake
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  cmake_minimum_required(VERSION 3.28)
  project(eng_mem LANGUAGES CXX)
  set(CMAKE_CXX_STANDARD 20)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  enable_testing()
endif()
```

Les tests sont de simples exécutables qui renvoient 0 en cas de succès, sans framework.

La cible utilise `eng_cache`, que le projet parent fournit. Pour compiler seule, elle accepte `-DENG_CACHE_DIR=<dossier du module cache>`. Tu n'as pas à livrer ce module : tes tests peuvent contenir une version minimale de `Cache`, clairement marquée comme factice, choisie quand `ENG_CACHE_DIR` est absent.

## 3. Interfaces figées

### Fournie par le module cache : `eng/cache/cache.h`

```cpp
#pragma once
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace eng::cache {

struct ExpertId {
    std::uint16_t layer = 0;
    std::uint16_t expert = 0;
    friend bool operator==(const ExpertId&, const ExpertId&) = default;
};

enum class Tier : std::uint8_t { Disk = 0, Ram = 1, Vram = 2 };
enum class Policy : std::uint8_t { Lru, Lfu, Adaptive, Predictive };
enum class Mode : std::uint8_t { Exact, Approximate };

// A physical place, managed by the caller. index is below slot_count(tier, size_class).
struct Slot {
    Tier tier = Tier::Disk;          // Ram or Vram once valid
    std::uint16_t size_class = 0;
    std::uint32_t index = 0;
    friend bool operator==(const Slot&, const Slot&) = default;
};

struct Config {
    std::uint16_t layers = 40;
    std::uint16_t experts = 384;                  // per layer
    std::uint16_t max_open_tickets = 2;           // begin() calls not yet ended
    std::vector<std::uint32_t> expert_bytes;      // one entry per layer
    std::uint64_t vram_bytes = 0;                 // may be 0
    std::uint64_t ram_bytes = 0;
    Policy policy = Policy::Adaptive;
    Mode mode = Mode::Exact;
    double half_life_passes = 512;                // decay of the frequency estimate
    float max_skipped_weight = 0.35f;             // Approximate: per position, share of the weight sum
    std::uint8_t min_experts_per_position = 3;    // Approximate: never compute fewer
};

// One selected expert of one position. weight >= 0, as produced by the router.
struct Selection {
    std::uint16_t expert = 0;
    std::uint8_t position = 0;                    // 0..7
    float weight = 0;
};

enum class Action : std::uint8_t {
    Gpu,        // resident in VRAM: compute there
    Cpu,        // resident in RAM: compute there
    LoadCpu,    // a transfer Disk -> RAM must finish first, then compute from RAM
    Skip,       // Approximate only: no position computes this expert
};

struct Item {
    std::uint16_t expert = 0;
    Action action = Action::Skip;
    std::uint8_t compute_mask = 0;                // bit p: position p computes this expert
    std::uint8_t skip_mask = 0;                   // bit p: position p selected it but skips it
    Slot slot;                                    // valid unless action == Skip
    std::uint64_t transfer = 0;                   // id of the transfer to wait for, 0 if none
};

struct Transfer {
    std::uint64_t id = 0;                         // never 0
    ExpertId expert;
    Tier from = Tier::Disk;                       // Disk, or Ram for a promotion
    std::optional<Slot> source;                   // set when from == Ram
    Slot destination;
    std::uint32_t bytes = 0;
};

struct Plan {
    std::uint64_t ticket = 0;
    std::vector<Item> items;                      // one per distinct expert: Gpu, then Cpu, LoadCpu, Skip
    std::vector<Transfer> transfers;              // demand loads to start now, most useful first
};

struct Stats {
    std::uint64_t passes = 0;                     // calls of begin()
    std::uint64_t selections = 0;                 // (position, expert) pairs
    std::uint64_t vram_hits = 0, ram_hits = 0;    // pairs
    std::uint64_t misses = 0;                     // pairs that waited for the disk
    std::uint64_t skipped = 0;                    // pairs
    double selected_weight = 0, skipped_weight = 0;
    std::uint64_t demand_bytes = 0, prefetch_bytes = 0, promoted_bytes = 0;
    std::uint64_t evictions_vram = 0, evictions_ram = 0;
    std::uint64_t failed_transfers = 0;
};

class Cache {
public:
    explicit Cache(const Config& config);         // throws std::invalid_argument
    ~Cache();
    Cache(Cache&&) noexcept;
    Cache& operator=(Cache&&) noexcept;

    std::uint16_t size_class(std::uint16_t layer) const;
    std::uint16_t size_class_count() const;
    std::uint32_t slot_bytes(std::uint16_t size_class) const;
    std::uint32_t slot_count(Tier tier, std::uint16_t size_class) const;

    // Initial fill, best experts first: transfers Disk -> Vram and Disk -> Ram.
    void warm_up(std::vector<Transfer>& out);

    // The router chose these experts for one layer. `plan` is reused between calls.
    void begin(std::uint16_t layer, std::span<const Selection> selections, Plan& plan);

    // The transfer finished (or failed). A failed one frees its destination.
    void finish_transfer(std::uint64_t id, bool ok);

    // The layer has been computed: its slots may be evicted again.
    void end(std::uint64_t ticket);

    // Idle work within a byte budget: promotions Ram -> Vram and prefetches Disk -> Ram.
    // `next_layer` is the layer that will run next.
    void background(std::uint16_t next_layer, std::uint64_t max_bytes, std::vector<Transfer>& out);

    std::optional<Slot> where(ExpertId id) const; // best tier; empty when on disk or still loading
    void set_mode(Mode mode, float max_skipped_weight);
    Stats stats() const;
    void reset_stats();

    // Learned usage, to start well next time. load returns false and changes nothing on bad data.
    std::vector<std::uint8_t> save_usage() const;
    bool load_usage(std::span<const std::uint8_t> data);

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

}  // namespace eng::cache
```

Rappels sur `Cache` : un seul thread l'appelle. Les emplacements d'un plan sont protégés entre `begin` et `end`. Un expert n'est utilisable qu'après `finish_transfer(id, true)`. Une promotion garde sa source en RAM jusqu'à `finish_transfer`. `warm_up` peut demander des transferts du disque directement vers la VRAM. Un échec libère la destination.

### À écrire : `eng/mem/expert_store.h`

```cpp
#pragma once
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "eng/cache/cache.h"

namespace eng::mem {

// Where the three matrices of an expert start inside its slot.
struct Layout {
    std::uint32_t gate = 0, up = 0, down = 0;                 // byte offsets, multiples of 4
    std::uint32_t gate_bytes = 0, up_bytes = 0, down_bytes = 0;
};

struct Completion {
    std::uint64_t id = 0;
    bool ok = false;
    Layout layout;               // Disk only, when ok
    std::string error;           // when not ok
};

enum class Urgency : std::uint8_t { Demand = 0, Prefetch = 1, Background = 2 };

// Asynchronous reads. Called by one thread, except wake().
class Disk {
public:
    virtual ~Disk() = default;
    // Reads one expert into `slot` (4096-aligned, `capacity` bytes), which must stay valid until the
    // completion is returned. The layout is chosen by the implementation.
    virtual void read(std::uint64_t id, cache::ExpertId expert, std::byte* slot, std::size_t capacity, Urgency urgency) = 0;
    virtual void set_urgency(std::uint64_t id, Urgency urgency) = 0;      // unknown or finished id: ignored
    virtual void cancel(std::uint64_t id) = 0;                             // it still completes, possibly with ok
    // Waits up to timeout_ms (0 = poll) for one completion. False: nothing yet, or woken.
    virtual bool next(Completion& out, std::uint32_t timeout_ms) = 0;
    virtual void wake() = 0;                                               // any thread: ends a waiting next()
};

using Fence = std::uint64_t;     // grows with each GPU submission; 0 = nothing to wait for

// Copies to VRAM and progress of the GPU. Called by one thread.
class Gpu {
public:
    virtual ~Gpu() = default;
    // Starts copying the three matrices to consecutive places of the VRAM slot, each at the same 4-byte
    // alignment rules as Layout. `source` stays valid until the returned fence is reached.
    // Copies issued before the next flush() may be grouped.
    virtual void copy(const cache::Slot& destination, const std::byte* source, const Layout& from, const Layout& to) = 0;
    virtual Fence flush() = 0;                                             // submits the copies issued so far
    virtual Fence completed() = 0;                                         // every fence up to this one is reached
    virtual void wait(Fence fence) = 0;                                    // throws std::runtime_error if the device is lost
};

struct Config {
    cache::Config cache;                       // expert_bytes = slot capacity per layer, padding included
    std::uint32_t warm_up_buffers = 8;         // RAM buffers for direct disk to VRAM loads, freed after warm-up
    std::uint32_t max_prefetch_reads = 8;      // at most this many low-priority reads at once
    std::uint64_t background_bytes_per_layer = std::uint64_t{32} << 20;
    std::uint32_t read_retries = 2;            // for a failed demand read
};

// One expert to compute now.
struct Ready {
    std::uint16_t expert = 0;
    std::uint8_t compute_mask = 0;             // bit p: position p uses it
    bool on_gpu = false;
    cache::Slot slot;                          // Vram slot when on_gpu
    const std::byte* data = nullptr;           // RAM address of the slot otherwise
    Layout layout;                             // inside the slot
};

struct Skipped {
    std::uint16_t expert = 0;
    std::uint8_t skip_mask = 0;
};

struct Timing {                                // since the last reset
    std::uint64_t layers = 0;
    double demand_wait_ms = 0;                 // time next() really blocked on the disk
    double ticket_wait_ms = 0;                 // time begin() blocked on the GPU
    double bookkeeping_ms = 0;                 // everything else in begin, next, end and background
    std::uint64_t demand_reads = 0, prefetch_reads = 0, promotions = 0, retries = 0, failed = 0;
};

class ExpertStore {
public:
    // `disk` and `gpu` must outlive the store. Throws std::invalid_argument or std::bad_alloc.
    ExpertStore(const Config& config, Disk& disk, Gpu& gpu);
    ~ExpertStore();                            // waits until no buffer is in use
    ExpertStore(const ExpertStore&) = delete;
    ExpertStore& operator=(const ExpertStore&) = delete;

    // Initial fill, blocking. progress(done, total) in bytes; returning false stops the fill cleanly.
    void warm_up(const std::function<bool(std::uint64_t, std::uint64_t)>& progress = {});

    // One layer: begin, then next() until it returns false, then end().
    void begin(std::uint16_t layer, std::span<const cache::Selection> selections);
    // Experts by the order in which they can be computed: GPU, then RAM, then disk as reads finish.
    // Blocks only when everything left is still being read. Throws std::runtime_error when a demand
    // read failed for good: the layer must then be closed with abort().
    bool next(Ready& out);
    bool next_would_block();                   // true: do other work first
    std::span<const Skipped> skipped() const;  // valid until end()
    // `last_use`: fence after which the GPU no longer reads the slots of this layer.
    void end(Fence last_use);
    void abort(Fence last_use);

    // Between layers: handles finished work, starts promotions and prefetches. Never blocks.
    void background(std::uint16_t next_layer);

    void set_mode(cache::Mode mode, float max_skipped_weight);
    // Bytes of VRAM slot `slot`, from the start of the memory of its size class.
    std::uint64_t vram_offset(const cache::Slot& slot) const;
    std::uint64_t ram_reserved_bytes() const;
    cache::Stats cache_stats() const;
    Timing timing() const;
    void reset_stats();
    std::vector<std::uint8_t> save_usage() const;
    bool load_usage(std::span<const std::uint8_t> data);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace eng::mem
```

## 4. Comportement

- **Un seul thread** appelle `ExpertStore`. Le module ne crée aucun thread.
- **Mémoire RAM** : réservée à la construction par `VirtualAlloc`, une zone par classe de taille, emplacements alignés sur 4096. Pas de droits particuliers, pas de grandes pages obligatoires. Si l'allocation échoue, tout est rendu et l'erreur indique la taille demandée.
- **Disposition** : l'implémentation du disque choisit où commencent les trois matrices dans l'emplacement RAM, à cause de l'alignement des lectures. Garde cette disposition par emplacement. En VRAM, la disposition est compacte, chaque matrice commençant à un multiple de 256.
- **Plusieurs couches ouvertes** : `end` rend la main tout de suite. Les emplacements ne redeviennent évinçables (`Cache::end`) que lorsque `last_use` est atteint. S'il n'y a plus de ticket libre, `begin` attend la plus ancienne couche.
- **Lecture demandée deux fois** : quand un calcul attend un expert déjà en préchargement, son urgence passe à `Demand`.
- **Priorité absolue aux demandes** : promotions et préchargements ne retardent jamais une lecture demandée. `background` traite d'abord les fins de transfert, respecte `background_bytes_per_layer` et `max_prefetch_reads`.
- **Transferts et cache** : chaque `Transfer` donné par le cache reçoit exactement un `finish_transfer`, y compris en cas d'échec, d'annulation, d'exception ou de destruction. Une promotion est finie quand sa copie a atteint sa barrière, pas avant.
- **Échec d'une lecture demandée** : nouvelle tentative, jusqu'à `read_retries`, dans le même emplacement. Un préchargement raté est abandonné sans erreur visible.
- **Mode exact** : `skipped` est toujours vide. En mode approximatif, le module transmet les choix du cache sans en ajouter.
- **`abort`** ferme la couche proprement ; le magasin reste utilisable.
- Un usage dans le mauvais ordre (`next` sans `begin`, deux `begin` sans `end`) : `std::logic_error`, état inchangé.
- Aucune allocation dans `begin`, `next`, `end` et `background` après la première centaine de couches, hors messages d'erreur.

## 5. Performance

Objectif : moins de 40 µs de travail propre par couche avec 24 experts tous présents, hors attente. Jamais d'attente active de plus de 20 µs.

## 6. Simulateur `store_sim`

Rejoue une trace de routage au format décrit ci-dessous avec un disque et une carte simulés, en temps **virtuel** : débits, latences et durée d'une couche sont des options. Affiche tokens par seconde estimés, temps d'attente et octets par source. Chaque sortie commence par « SIMULATION, pas une mesure ».

Format de trace, binaire petit-boutiste sans remplissage : 4 octets `ERT1`, `u32 layers`, `u32 experts`, `u32 k`, puis des enregistrements : `u32 pass`, `u16 layer`, `u16 positions` (1 à 8), et `positions * k` fois `u16 expert, f32 weight`, position par position.

## 7. Tests à livrer

1. Contenu : chaque emplacement est rempli d'un motif propre à l'expert ; chaque `Ready` est vérifié octet par octet, en RAM et en VRAM simulée.
2. Test aléatoire d'au moins 200 000 couches, avec des fins de lecture dans le désordre, des barrières en retard et 1 % d'erreurs : jamais un emplacement réécrit alors qu'il est lu par une copie, par le calcul ou par la carte simulée. Les simulateurs vérifient eux-mêmes ces règles.
3. Compte exact des `finish_transfer`, dans tous les cas de fin.
4. Ordre des experts, `next_would_block`, élévation de priorité d'un préchargement.
5. Erreur définitive, `abort`, puis couche suivante correcte.
6. Attente quand tous les tickets sont pris.
7. `warm_up` complet, interrompu, sans VRAM, et direct du disque vers la VRAM.
8. Destruction pendant des lectures et des copies.
9. Aucune allocation après le démarrage, et mesure du travail propre par couche.
