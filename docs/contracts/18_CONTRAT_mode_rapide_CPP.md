# Contrat de module : `approx`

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

- `src/cache/include/eng/cache/cache.h` et `src/cache/src/cache.cpp` : le cache décide déjà des sauts en mode approché.
- `src/mem/include/eng/mem/expert_store.h` et `src/mem/src/expert_store.cpp` : tu y ajoutes une fonction.
- `route` dans `src/model/src/ops.cpp` : le choix exact.
- `src/model/include/eng/model/trace.h` : le format ERT1 des traces de routage.

Le module se compile dans l'arbre du projet, ajouté par `add_subdirectory` après les modules cités. Les cibles CMake existantes sont `eng_vk`, `eng_quant`, `eng_gguf`, `eng_io`, `eng_model`, `eng_tok`, `eng_cache`, `eng_mem`, `eng_spec`, `eng_par`, `eng_prof` et `eng_generate`. La compilation du module seul n'est pas demandée ici : cette règle remplace celle des contrats précédents. Les tests sont de simples exécutables qui renvoient 0 en cas de succès, enregistrés par `add_test`. Ceux qui ont besoin de la carte portent `LABELS gpu` et `RUN_SERIAL TRUE`. Ceux qui ont besoin du modèle complet portent `LABELS model`, reçoivent les chemins en arguments, et ne sont enregistrés que si la variable CMake `ENG_MODEL_DIR` est définie.

Ne livre que ton module, plus les fichiers existants que ce contrat te demande explicitement de modifier. Les modules des autres contrats dont tu as besoin sont donnés par leur interface figée : ils sont écrits en parallèle.

## 1. But

Le mode rapide avec perte. Quand un expert demandé est encore sur le SSD, on peut soit l'attendre, soit le sauter, soit le remplacer par un expert proche déjà en mémoire. Le cache sait sauter. Ce module ajoute le remplacement et la correction des poids. Chaque approximation est explicite, réglable, comptée, et éteinte par défaut. En mode exact, le module rend exactement le choix du modèle.

C'est un module de décision pur : ni carte graphique, ni disque.

## 2. Fichiers

```
src/approx/CMakeLists.txt                     -> bibliothèque statique eng_approx
src/approx/README.md
src/approx/include/eng/approx/chooser.h
src/approx/src/*.cpp
src/approx/tests/test.cpp
src/approx/tools/approx_sim.cpp               -> exécutable approx_sim
src/mem/include/eng/mem/expert_store.h        (modifié)
src/mem/src/expert_store.cpp                  (modifié)
```

## 3. Interfaces

### Figée, à écrire : `eng/approx/chooser.h`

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

### Fournie par le contrat 14 : `eng/gops/route_entry.h`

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

### Ajout à `mem::ExpertStore`

Livre les deux fichiers entiers, avec cette seule fonction en plus, à la suite de `skipped()` :

```cpp
    // Best tier of every expert of a layer; an expert still being loaded counts as Disk.
    // out has one entry per expert. Never blocks. Any time outside another call.
    void tiers(std::uint16_t layer, std::span<cache::Tier> out) const;
```

Elle est appelée à chaque couche : moins de 3 µs pour 384 experts. Ne change rien d'autre au comportement de ce module.

## 4. Règles

**Exact.** Les 6 premières entrées de chaque position. Poids : `score / (somme des 6 score + 1e-20) * 1,5`, somme en double. Avec `active` à 1, pas de division. Mêmes experts et mêmes poids que `model::route`.

**Remplacement**, si `approximate` et `max_score_gap > 0` :

1. Une position part des mêmes 6 experts. Un expert est absent si son niveau est `Disk`.
2. Les absents sont examinés du plus petit `score` au plus grand. Le candidat est l'entrée suivante de `top` avec le plus grand `biased`, présente en VRAM ou en RAM, pas déjà choisie par cette position. Un présent en VRAM n'est pas préféré à un présent en RAM.
3. Le remplacement est retenu si `biased(absent) - biased(candidat) <= max_score_gap`, dans la limite de `max_replaced` par position.
4. Un absent encore demandé par une autre position du lot sera lu de toute façon : annule alors ses remplacements dans tout le lot. Le résultat ne doit pas dépendre de l'ordre des positions.
5. Les poids sont recalculés sur les 6 experts retenus, avec leurs propres `score`.

**Saut.** Le cache décide dans `ExpertStore::begin`. `settle` lit ce qu'il a sauté. Avec `renormalise`, le facteur d'une position vaut `somme des poids choisis / somme des poids gardés`. Si tout est sauté, le facteur vaut 1.

**Mesures.** Les parts de poids sont rapportées au total de la position. Un expert remplacé compte pour le poids qu'il aurait eu dans le choix exact.

Déterministe, sans allocation après les premiers appels, moins de 5 µs pour 4 positions.

## 5. `approx_sim`

`approx_sim <trace.ert1> [--vram-gib x] [--ram-gib x] [--gap a,b,c] [--max-skipped a,b,c] [--renormalise]`

Rejoue une trace réelle de routage à travers `cache::Cache` et compare les réglages : part de poids sautée, remplacée, lectures évitées, octets lus par passe. Une trace ERT1 ne contient que les experts choisis, pas les 16 candidats : pour elle, seul le saut peut être simulé fidèlement. Dis-le à l'écran et n'invente pas de candidats. Accepte aussi `--synthetic <graine>`, clairement étiqueté comme synthétique. L'outil parle de quantité de travail et de poids, jamais de qualité du texte ni de vitesse du moteur.

## 6. Tests à livrer

1. Mode exact contre `model::route` sur 100 000 lignes au hasard, égalités comprises : mêmes experts, mêmes bits pour les poids.
2. Chaque règle de la section 4 sur un exemple écrit à la main.
3. Permutation des positions : même résultat pour chacune.
4. `max_score_gap` à 0 en mode approché : identique au mode exact.
5. Propriétés au hasard : jamais deux fois le même expert, toujours 6, un remplaçant toujours présent, les limites toujours respectées.
6. `settle` : sauts partiels, total, position sans saut.
7. `ExpertStore::tiers` contre un modèle simple, dans la simulation existante de `src/mem/tests`, pendant des lectures et des promotions.
