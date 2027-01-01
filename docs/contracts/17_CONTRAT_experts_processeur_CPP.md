# Contrat de module : `cpuexp`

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

- `src/quant/include/quant/quant.h`, `src/quant/src/decode.cpp`, `src/quant/src/kernels.h`, `kernels_avx2.cpp`, `kernels_avx512.cpp`, `dispatch.cpp` : les formats et nos noyaux existants pour Q1_0, IQ1_S et IQ1_M. Suis le même schéma.
- `src/par/include/eng/par/pool.h` : les threads.
- `src/model/src/transformer.cpp`, `feed_forward` et `moe`, et `swiglu` dans `ops.cpp` : le calcul de référence.

Le module se compile dans l'arbre du projet, ajouté par `add_subdirectory` après les modules cités. Les cibles CMake existantes sont `eng_vk`, `eng_quant`, `eng_gguf`, `eng_io`, `eng_model`, `eng_tok`, `eng_cache`, `eng_mem`, `eng_spec`, `eng_par`, `eng_prof` et `eng_generate`. La compilation du module seul n'est pas demandée ici : cette règle remplace celle des contrats précédents. Les tests sont de simples exécutables qui renvoient 0 en cas de succès, enregistrés par `add_test`. Ceux qui ont besoin de la carte portent `LABELS gpu` et `RUN_SERIAL TRUE`. Ceux qui ont besoin du modèle complet portent `LABELS model`, reçoivent les chemins en arguments, et ne sont enregistrés que si la variable CMake `ENG_MODEL_DIR` est définie.

Ne livre que ton module, plus les fichiers existants que ce contrat te demande explicitement de modifier. Les modules des autres contrats dont tu as besoin sont donnés par leur interface figée : ils sont écrits en parallèle.

## 1. But

Calculer sur le Xeon les experts qui sont en RAM, pendant que la carte calcule ceux qui sont en VRAM. Le copier vers la carte coûterait plus cher que de le calculer sur place. Ce module servira aussi aux experts du brouillon DSpark.

## 2. Fichiers

```
src/cpuexp/CMakeLists.txt                     -> bibliothèque statique eng_cpuexp
src/cpuexp/README.md
src/cpuexp/include/eng/cpuexp/cpu_experts.h
src/cpuexp/src/*.cpp                          (AVX2 et AVX-512 dans des fichiers séparés)
src/cpuexp/tests/test_kernels.cpp, test_experts.cpp
src/cpuexp/bench/cpuexp_bench.cpp             -> exécutable cpuexp_bench
```

## 3. Interface figée : `eng/cpuexp/cpu_experts.h`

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

## 4. Calcul

Pour un expert et une position : `h = silu(min(gate·x, 10)) * clamp(up·x, -10, 10)`, puis `out += weight * (down · h)`. `gate` et `up` ont 2304 lignes de 5120, `down` a 5120 lignes de 2304.

- Activations en int8 par groupes de 128, comme dans `quant::Activation` : `x` converti une fois par couche, `h` une fois par expert et par position. `Activation::quantize(x, n, type)` prépare en plus les tables de Q1_0 : ne les fabrique que si le type en a besoin.
- Types possibles : `gate` et `up` en Q1_0, IQ1_S ou IQ2_XS ; `down` en Q1_0, IQ1_S, IQ1_M, IQ2_XXS ou IQ2_XS. Pour DSpark, les trois en MXFP4. `gate` et `up` d'un même expert peuvent en théorie différer.
- Les résultats de chaque tâche sont additionnés dans l'ordre des tâches : le résultat ne dépend ni du nombre de threads, ni de leur ordre. Bits égaux d'une exécution à l'autre.
- Découpe chaque matrice en bandes de lignes. Tous les cœurs doivent finir presque ensemble, avec 1 expert comme avec 20. Les étapes d'un expert (`gate` et `up`, puis `h`, puis `down`) s'enchaînent sans attente générale entre experts. `par::Pool` lance un seul travail à la fois : une seule file de tâches avec compteurs de dépendances est une solution possible.
- `start` ne doit pas être bloqué par le calcul : le thread appelant pilote aussi la carte et le disque.

## 5. Noyaux à écrire

Trois formats n'ont que le décodage simple. Écris-les pour AVX2 et AVX-512 (F, BW, DQ, VL, CD ; **pas de VNNI**), avec la même signature `MatVecI8Fn` : une à 8 colonnes, les poids lus une seule fois. Définitions exactes dans `decode.cpp`.

- **IQ2_XXS**, 66 octets pour 256 valeurs : `[f16 d]`, puis par 32 valeurs 4 index d'un octet et un u32 qui contient 4 × 7 bits de signe et, en haut, l'échelle `k` sur 4 bits. Valeur `± d (2k+1)/8 × g`, avec `g` pris dans `iq2xxs_grid`.
- **IQ2_XS**, 74 octets pour 256 : `[f16 d]`, 32 u16 (9 bits d'index, 7 bits de signe), 16 quartets d'échelle. Même formule, `iq2xs_grid`.
- Dans les deux, le 8e signe rend pair le nombre de signes moins.
- **MXFP4**, 17 octets pour 32 : un octet d'exposant `e`, puis 16 octets de quartets ; éléments 0 à 15 dans les quartets bas, 16 à 31 dans les hauts. Bit 3 le signe, bits 0 à 2 le rang dans {0, 0,5, 1, 1,5, 2, 3, 4, 6}. Échelle `2^(e-127)`. Travaille avec les valeurs doublées {0, 1, 2, 3, 4, 6, 8, 12}, qui tiennent en int8 et se lisent avec un seul `pshufb`.

Les valeurs `g` vont jusqu'à 43 et les activations jusqu'à 127 : vérifie qu'aucune somme en int16 ne déborde, et écris la borne en commentaire.

## 6. Précision

- Les noyaux AVX2 et AVX-512 comparés au noyau `Isa::Scalar` du même type : erreur relative de 2e-6 au plus. Le noyau scalaire évalue le même schéma int8, en décodant les poids.
- `CpuExperts` comparé au même calcul fait avec les noyaux scalaires : 2e-6. L'écart avec le calcul exact en F32 vient de l'arrondi des activations : affiche-le, ne le teste pas.

## 7. Performance

Repères déjà mesurés ici avec 4 threads et 1 position, pour un expert complet : Q1_0 0,24 ms, IQ1_S 0,70 ms, IQ1_M 0,71 ms. La RAM lit 47 Go/s. Objectifs : IQ2_XXS et IQ2_XS en 0,8 ms ; MXFP4 en 0,6 ms, soit 18,8 Mo lus à 31 Go/s ou plus ; 4 positions en moins de 2,5 fois le temps d'une seule. Coût fixe de `start` plus `finish` sous 15 µs. `cpuexp_bench` affiche chaque type avec 1, 2, 4 et 8 positions, 1, 4 et 8 threads, 1, 6 et 20 experts, et le débit de lecture de la RAM.

## 8. Tests à livrer

1. Chaque noyau contre la version scalaire, 1 à 8 colonnes, 1, 3, 64 et 2304 lignes, poids au hasard sur tous les octets possibles sauf les `d` non finis.
2. Valeurs extrêmes : activations toutes à ±127, `g` maximal, tous les signes moins.
3. Décodage de MXFP4 écrit à la main sur trois blocs, comparé à `quant::decode_row`.
4. `CpuExperts` contre une version simple : types mélangés, masques au hasard, 1 à 48 experts, 1 à 8 positions, plusieurs `start` par couche.
5. Mêmes bits avec 1, 2, 4 et 8 threads, 1 000 répétitions.
6. Destruction après `start` sans `finish` ; `finished` pendant le calcul ; zéro tâche.
7. Poids à des adresses non alignées, et lus jusqu'au dernier octet d'une page suivie d'une page interdite.
