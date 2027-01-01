# Contrat de module : `par`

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

Répartir les calculs du processeur entre des threads fixes, avec un délai de réveil minimal. Le moteur lance des milliers de petits travaux par seconde (multiplications de matrices de 50 µs à 5 ms) : un réveil lent coûte directement des tokens par seconde. La machine a 4 cœurs et 8 threads ; d'autres threads (lectures SSD, carte graphique) tournent en même temps.

## 2. Fichiers

```
src/par/CMakeLists.txt
src/par/README.md
src/par/include/eng/par/pool.h
src/par/src/*.cpp
src/par/tests/*.cpp
src/par/bench/par_bench.cpp          -> exécutable par_bench
```

Le module est ajouté par `add_subdirectory` depuis un projet parent. Son CMakeLists.txt définit la bibliothèque statique `eng_par` avec `include/` en répertoire public et enregistre les tests par `add_test`. Il doit aussi se compiler seul :

```cmake
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  cmake_minimum_required(VERSION 3.28)
  project(eng_par LANGUAGES CXX)
  set(CMAKE_CXX_STANDARD 20)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  enable_testing()
endif()
```

Les tests sont de simples exécutables qui renvoient 0 en cas de succès, sans framework.

## 3. Interface figée : `eng/par/pool.h`

```cpp
#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <type_traits>
#include <vector>

namespace eng::par {

struct LogicalCpu {
    std::uint16_t group = 0;         // Windows processor group
    std::uint8_t number = 0;         // inside the group
    std::uint16_t core = 0;          // physical core, 0-based
    std::uint8_t smt = 0;            // 0 = first logical processor of its core
};
std::vector<LogicalCpu> topology();  // sorted by smt, then core

enum class Pin : std::uint8_t { None, Cores };   // Cores: one logical processor per thread, in topology() order

struct Config {
    int threads = 0;                 // caller included; 0 = one per physical core
    Pin pin = Pin::Cores;            // never applied to the calling thread
    std::uint32_t spin_us = 50;      // active wait before a worker sleeps
};

// f(context, task, worker): task in [0, tasks), worker in [0, size()); the caller is worker 0.
using TaskFn = void (*)(void* context, std::int64_t task, int worker);

class Pool {
public:
    explicit Pool(const Config& config = {});    // throws std::invalid_argument or std::system_error
    ~Pool();                                     // waits for the running job
    Pool(const Pool&) = delete;
    Pool& operator=(const Pool&) = delete;

    int size() const;

    // Runs every task once and returns when all are finished. Tasks are taken in blocks of `grain`.
    void run(std::int64_t tasks, TaskFn fn, void* context, std::int64_t grain = 1);

    // The same in two halves: workers start at once, the caller may do something else, then finish()
    // helps with what is left and waits. Exactly one finish() per start().
    void start(std::int64_t tasks, TaskFn fn, void* context, std::int64_t grain = 1);
    void finish();
    bool finished() const;                       // all tasks of the started job are done; never blocks

    // Workers sleep at once instead of spinning, until the next job.
    void rest();

    template <class F>
    void for_each(std::int64_t tasks, F&& f, std::int64_t grain = 1) {
        using Fn = std::remove_reference_t<F>;
        run(tasks, [](void* c, std::int64_t t, int w) { (*static_cast<Fn*>(c))(t, w); },
            const_cast<void*>(static_cast<const void*>(std::addressof(f))), grain);
    }

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace eng::par
```

## 4. Comportement

- Le travail est partagé dynamiquement par un compteur atomique, sans verrou sur le chemin rapide. Un thread rapide ne doit jamais attendre un bloc réservé par un thread endormi.
- Le nombre de tâches est petit (4 à 500) et leurs durées inégales. `tasks` égal à 0 : retour immédiat. `tasks` négatif, `grain` inférieur à 1 ou `fn` nul : `std::invalid_argument`.
- Attente active avec `_mm_pause`, puis sommeil par `WaitOnAddress` et réveil par `WakeByAddressAll`. Aucun réveil système si tous les threads tournent encore. Aucun réveil perdu : explique le protocole et l'ordre mémoire choisi dans le README.
- Tout ce que l'appelant a écrit avant `start` est visible par les tâches ; tout ce qu'elles ont écrit est visible après `finish`.
- Une exception dans une tâche : les tâches non commencées sont abandonnées, la première exception est relancée par `run` ou `finish`, et le pool reste utilisable.
- `run` ou `start` appelé depuis une tâche, ou pendant un travail non terminé : `std::logic_error`. Un seul thread à la fois utilise le pool, pas forcément toujours le même.
- La topologie vient de `GetLogicalProcessorInformationEx`. L'épinglage utilise `SetThreadGroupAffinity` et respecte l'affinité du processus. Si l'épinglage est impossible, le pool fonctionne sans.
- Les threads portent un nom (`SetThreadDescription`) et gardent la priorité normale.
- Les données partagées entre threads sont séparées par lignes de cache. Aucune allocation après la construction.

## 5. Performance

Objectifs, mesurés chez nous : travail vide avec 4 threads éveillés, médiane sous 3 µs ; après un sommeil, médiane sous 60 µs. Au repos, le pool ne consomme aucun processeur.

`par_bench` affiche la médiane et le 99e centile du travail vide, éveillé et endormi, pour 1 à 8 threads, puis l'accélération d'un calcul réel découpé en 8, 32 et 128 tâches, avec et sans déséquilibre. Il affiche la topologie détectée.

## 6. Tests à livrer

1. Chaque tâche est exécutée une seule fois, pour 1 à 8 threads, 0 à 1 000 tâches et plusieurs `grain`.
2. Au moins un million de petits travaux enchaînés, avec des pauses aléatoires autour de `spin_us` pour chercher un réveil perdu. Un délai de garde fait échouer le test au lieu de le bloquer.
3. Visibilité mémoire : chaque travail lit des données non atomiques écrites par le précédent.
4. `start`, `finished` et `finish`, y compris un appelant très lent ou très rapide.
5. Exceptions dans une ou plusieurs tâches, puis travail suivant correct.
6. Appels interdits et paramètres invalides.
7. Plusieurs pools en même temps, construction et destruction répétées, `rest` à tout moment.
8. Aucune allocation après la construction (compteur dans `operator new`).
