# Contrat de module : `cache`

Tu écris un module complet d'un moteur d'inférence local pour un grand modèle MoE (40 couches, 384 experts par couche, 6 actifs par token) sous Windows 11. Ce document contient tout ce qu'il te faut : tu n'as pas accès au reste du projet.

## Règles générales

- Langage : C++20, MSVC 19.44 (Visual Studio Build Tools 2022), CMake 3.28 ou plus, Ninja. Doit compiler sans avertissement avec `/W4 /permissive- /utf-8 /EHsc`. Bibliothèque standard seulement, plus `<immintrin.h>` si utile. Tout usage d'AVX2 ou d'AVX-512 passe par une détection CPUID, avec une version scalaire qui donne le même résultat.
- Code entièrement original. Ne copie et n'adapte aucun code venant d'un autre moteur d'inférence (llama.cpp, ggml, vLLM, Strata, etc.).
- Machine cible : Xeon W-2123 (4 cœurs, 8 threads, AVX2 et AVX-512F/BW/DQ/VL, pas de VNNI), 64 Go de RAM, Radeon RX 7600 XT 16 Go. Pas de CUDA, HIP ni Python.
- L'interface publique ci-dessous est figée : mêmes noms, mêmes types, mêmes signatures. Tu peux ajouter du privé, rien changer au public. Si un point te semble impossible ou ambigu, garde l'interface et signale-le dans le README.
- **Tu ne peux rien exécuter sur la machine cible. La compilation, les tests et les mesures seront faits ici, par nous.** Livre donc le code source de tous les tests avec le module, prêts à lancer. N'écris jamais qu'un test passe ou qu'une vitesse est atteinte.
- Livre tous les fichiers en entier, chacun précédé de son chemin, ou une archive zip. Aucun « reste inchangé », aucun TODO, aucune fonction vide, aucun résultat simulé présenté comme réel.
- Commentaires et identifiants en anglais, README en français. Le README contient : les choix de conception, les commandes de compilation et de test, la liste de tes hypothèses sur la machine ou l'interface, et les points dont tu doutes.

## 1. But

Décider où réside chaque expert (VRAM, RAM ou disque), lesquels charger, évincer, précharger ou ignorer. Le module est de la **logique pure** : il ne lit aucun poids, n'alloue pas de VRAM et ne copie rien. L'appelant exécute les transferts et rend compte. Il contient aussi un simulateur qui rejoue des traces de routage pour comparer les stratégies.

Ordres de grandeur : 15 360 experts de 4,7 à 9,8 Mio, 91 Gio au total, environ 8 Gio de VRAM et 44 Gio de RAM pour eux.

## 2. Fichiers

```
src/cache/CMakeLists.txt
src/cache/README.md
src/cache/include/eng/cache/cache.h
src/cache/include/eng/cache/trace.h
src/cache/src/*.cpp
src/cache/tools/cache_sim.cpp        -> exécutable cache_sim
src/cache/tests/*.cpp
```

Le module est ajouté par `add_subdirectory` depuis un projet parent. Son CMakeLists.txt définit la bibliothèque statique `eng_cache` avec `include/` en répertoire public et enregistre les tests par `add_test`. Il doit aussi se compiler seul :

```cmake
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  cmake_minimum_required(VERSION 3.28)
  project(eng_cache LANGUAGES CXX)
  set(CMAKE_CXX_STANDARD 20)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  enable_testing()
endif()
```

Les tests sont de simples exécutables qui renvoient 0 en cas de succès, sans framework.

## 3. Interface figée : `eng/cache/cache.h`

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

## 4. Comportement

**Classes de taille.** Les couches qui ont la même valeur `expert_bytes` partagent une classe. À la construction, chaque niveau est découpé une fois pour toutes en emplacements par classe, de façon que chaque classe puisse garder à peu près la même fraction de ses experts. Un expert ne va que dans un emplacement de sa classe : aucune fragmentation.

**Constructeur.** Refuse, par `std::invalid_argument` et un message précis : 0 couche ou 0 expert, `expert_bytes` de mauvaise longueur ou contenant 0, une classe avec moins de `48 * max_open_tickets` emplacements RAM (ou moins que le nombre total d'experts de la classe s'il est plus petit), des paramètres hors limites.

**`begin`.** Au plus 48 sélections, 1 à 8 positions. Un expert demandé par plusieurs positions donne un seul `Item`. Une paire (position, expert) en double, une position supérieure à 7, un poids négatif ou non fini, un numéro hors limites, ou trop de tickets ouverts : `std::invalid_argument`, état inchangé.
- Un expert présent en VRAM et en RAM est calculé en VRAM.
- Un chargement à la demande va toujours en RAM. Si un transfert du même expert est déjà en cours vers la RAM, il est réutilisé : même `transfer`, pas de nouveau `Transfer`.
- Les emplacements d'un plan sont protégés jusqu'à `end`. Un emplacement en cours de chargement, ou source d'une promotion, n'est jamais évincé.
- `warm_up` et `background` laissent toujours assez d'emplacements RAM évinçables pour les demandes : au moins 48 par ticket encore disponible et par classe, ou tous les experts de la classe s'ils sont moins nombreux.

**Mode exact.** `Skip` est interdit, sans exception. Toutes les sélections sont calculées.

**Mode approximatif.** Une position peut ignorer un expert absent de la mémoire, en commençant par les poids les plus faibles, tant que la part de poids ignorée pour cette position reste inférieure ou égale à `max_skipped_weight` et qu'elle calcule encore au moins `min_experts_per_position` experts. Au-delà, l'expert est chargé. Si une autre position doit le charger de toute façon, personne ne l'ignore. Un expert ignoré compte quand même dans l'usage appris, pour pouvoir être préchargé ensuite. Le module ne modifie pas les poids : la renormalisation est faite par l'appelant.

**Transferts.** Un expert n'est utilisable qu'après `finish_transfer(id, true)`. `end` peut précéder la fin d'un préchargement. Un identifiant inconnu ou déjà terminé : `std::invalid_argument`. Une promotion garde la copie RAM jusqu'à sa réussite, puis libère la RAM dès qu'aucun plan ne l'utilise. Un expert évincé de la VRAM retourne au disque, sans copie.

**Stratégies.** `Lru` : récence. `Lfu` : fréquence avec oubli (`half_life_passes`). `Adaptive` : combine fréquence, récence, poids du routeur et coût de rechargement en octets. `Predictive` : `Adaptive` plus les transitions observées entre les experts d'une couche et ceux de la suivante, avec une mémoire bornée à 64 Mio. Documente chaque formule. Une promotion doit rapporter plus que son coût : évite les allers-retours entre niveaux.

**Déterminisme.** Mêmes appels, mêmes résultats. Aucune horloge, aucun hasard.

## 5. Performance

Un seul thread appelle le module, sans verrou interne. Objectif pour `begin` avec 48 sélections : médiane sous 10 µs, 99e centile sous 50 µs. Après la première centaine d'appels, `begin`, `end` et `finish_transfer` n'allouent plus de mémoire. Pas de parcours des 15 360 experts dans `begin`.

## 6. Format de trace : `eng/cache/trace.h`

Binaire, petit-boutiste, sans remplissage. En-tête : 4 octets `ERT1`, puis `u32 layers`, `u32 experts`, `u32 k` (experts par position). Ensuite, des enregistrements jusqu'à la fin du fichier : `u32 pass`, `u16 layer`, `u16 positions` (1 à 8), puis `positions * k` fois `u16 expert, f32 weight`, position par position.

```cpp
#pragma once
#include <cstdint>
#include <filesystem>
#include <vector>

#include "eng/cache/cache.h"

namespace eng::cache {

struct TraceRecord {
    std::uint32_t pass = 0;
    std::uint16_t layer = 0;
    std::uint16_t positions = 0;
    std::vector<Selection> selections;
};

struct Trace {
    std::uint32_t layers = 0, experts = 0, k = 0;
    std::vector<TraceRecord> records;
};

Trace read_trace(const std::filesystem::path& path);   // throws std::runtime_error on any malformed file
void write_trace(const std::filesystem::path& path, const Trace& trace);

}  // namespace eng::cache
```

## 7. Simulateur `cache_sim`

- Rejoue une trace (`--trace fichier`) ou en fabrique une (`--synthetic graine`) : popularité de type Zipf propre à chaque couche, avec des changements de sujet progressifs. Une trace synthétique est toujours signalée comme telle dans la sortie.
- Options : `--vram-gib`, `--ram-gib`, `--mode exact|approx`, `--max-skipped`, `--policy lru|lfu|adaptive|predictive|all`, `--expert-bytes fichier` (une valeur par ligne, une ligne par couche), `--ssd-mb-s` (2484 par défaut), `--background-mib` par couche.
- Affiche par stratégie : part des sélections servies par la VRAM, la RAM et le disque, part ignorée en nombre et en poids, Gio lus à la demande et préchargés, temps d'attente disque estimé par passe. Ajoute l'optimum théorique de Belady (politique qui connaît l'avenir), calculé en mode exact avec un seul niveau de la taille VRAM + RAM, comme borne.
- `--csv` pour une sortie exploitable.

## 8. Tests à livrer

1. Découpage : les emplacements d'un niveau ne dépassent jamais son budget ; chaque erreur du constructeur.
2. Test aléatoire d'au moins un million d'opérations comparé à un modèle naïf : jamais deux experts dans un emplacement, jamais d'éviction d'un emplacement protégé ou en transfert, `where` toujours cohérent, compteurs exacts.
3. Mode exact : aucun `Skip`, même avec une mémoire minimale.
4. Mode approximatif : les deux limites sont respectées pour chaque position, y compris avec des poids nuls ou égaux.
5. Transferts : réutilisation d'un transfert en cours, échec, fin après `end`, identifiant inconnu.
6. LRU et LFU : petites séquences dont le résultat est écrit à la main.
7. `save_usage` puis `load_usage` donne les mêmes décisions ; données tronquées ou corrompues refusées.
8. Aucune allocation après le démarrage (compteur dans `operator new`), et un programme de mesure de la durée de `begin`.
9. Aller-retour du format de trace et fichiers malformés.
