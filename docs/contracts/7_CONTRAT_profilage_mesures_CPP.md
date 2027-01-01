# Contrat de module : `prof`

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

Deux pièces indépendantes dans une bibliothèque : un enregistreur d'événements presque gratuit, pour savoir où passe chaque milliseconde d'un token, et un relevé de l'état de la machine (processeur, RAM, VRAM, carte graphique, disques).

## 2. Fichiers

```
src/prof/CMakeLists.txt
src/prof/README.md
src/prof/include/eng/prof/timeline.h
src/prof/include/eng/prof/monitor.h
src/prof/src/*.cpp
src/prof/tests/*.cpp
src/prof/tools/monitor_print.cpp     -> exécutable monitor_print, une ligne par seconde
src/prof/bench/prof_bench.cpp        -> exécutable prof_bench
```

Le module est ajouté par `add_subdirectory` depuis un projet parent. Son CMakeLists.txt définit la bibliothèque statique `eng_prof` avec `include/` en répertoire public et enregistre les tests par `add_test`. Il doit aussi se compiler seul :

```cmake
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  cmake_minimum_required(VERSION 3.28)
  project(eng_prof LANGUAGES CXX)
  set(CMAKE_CXX_STANDARD 20)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  enable_testing()
endif()
```

Les tests sont de simples exécutables qui renvoient 0 en cas de succès, sans framework.

La cible lie elle-même `pdh`, `dxgi` et ce dont elle a besoin d'autre dans Windows.

## 3. Interfaces figées

### `eng/prof/timeline.h`

```cpp
#pragma once
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace eng::prof {

std::int64_t now_ns();                           // QueryPerformanceCounter, in nanoseconds

using NameId = std::uint32_t;                    // 0 is never returned
using TrackId = std::uint32_t;                   // 0 = the calling thread

struct Summary {
    std::string name;
    std::uint64_t count = 0;
    double total_ms = 0, mean_us = 0, p50_us = 0, p99_us = 0, max_us = 0;
};

// One global recorder. Everything may be called from any thread.
void start(std::size_t events_per_thread = 1u << 18);   // clears previous events
void stop();                                             // keeps the events for export
bool recording();

NameId name(const char* text);                   // interned; same text, same id. Slow: call it once.
TrackId track(const char* text);                 // an extra line, for the GPU queues or the disk

// Finished interval. `value` is free: layer, bytes, expert count...
void span(NameId id, std::int64_t begin_ns, std::int64_t end_ns, std::uint64_t value = 0, TrackId track = 0);
void counter(NameId id, double value);           // at the current time
void mark(NameId id, std::uint64_t value = 0);

class Scope {
public:
    explicit Scope(NameId id, std::uint64_t value = 0)
        : id_(id), value_(value), begin_(recording() ? now_ns() : -1) {}
    ~Scope() { if (begin_ >= 0) span(id_, begin_, now_ns(), value_); }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;
    void set_value(std::uint64_t v) { value_ = v; }

private:
    NameId id_;
    std::uint64_t value_;
    std::int64_t begin_;
};

std::uint64_t dropped();                         // events lost because a buffer was full
std::vector<Summary> summarize();                // spans, by decreasing total time
// Chrome trace event format (JSON), readable by Perfetto. Throws std::runtime_error on a write error.
void export_trace(const std::filesystem::path& path);

}  // namespace eng::prof
```

### `eng/prof/monitor.h`

```cpp
#pragma once
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace eng::prof {

struct Luid {                                    // adapter identity, as given by Vulkan and DXGI
    std::uint32_t low = 0;
    std::int32_t high = 0;
    friend bool operator==(const Luid&, const Luid&) = default;
};

struct Sample {                                  // empty = not measured
    std::int64_t time_ns = 0;
    std::optional<double> cpu_percent;           // whole machine, 0..100
    std::optional<double> process_cpu_percent;   // this process, 100 = every logical processor busy
    std::optional<std::uint64_t> ram_used, ram_total, process_private_bytes;
    std::optional<std::uint64_t> vram_used, vram_total;           // dedicated, all processes
    std::optional<std::uint64_t> process_vram_used, process_vram_budget;
    std::optional<double> gpu_percent;           // busiest engine of the adapter, 0..100
    std::optional<double> gpu_compute_percent, gpu_copy_percent;
    std::optional<double> process_read_bytes_per_s;   // file reads of this process
};

struct Adapter {
    Luid luid;
    std::string name;
    std::uint64_t vram_total = 0;
};
std::vector<Adapter> adapters();                 // hardware adapters only

class Monitor {
public:
    // Samples on its own low-cost thread. period_ms in 100..10000.
    explicit Monitor(Luid adapter, std::uint32_t period_ms = 500);
    ~Monitor();
    Monitor(const Monitor&) = delete;
    Monitor& operator=(const Monitor&) = delete;
    Sample latest() const;                       // any thread, never waits for a measurement
    std::vector<std::string> problems() const;   // what cannot be measured, and why

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace eng::prof
```

## 4. Comportement

**Enregistreur.**
- Un tampon par thread, alloué au premier événement après `start`, sans verrou partagé sur le chemin rapide. Tampon plein : l'événement est perdu et compté, jamais d'attente ni d'agrandissement.
- Arrêté, un `Scope` coûte une lecture atomique. Un thread qui se termine garde ses événements jusqu'au prochain `start`.
- `start`, `stop`, `summarize` et `export_trace` peuvent être appelés pendant que d'autres threads enregistrent, sans course ni événement à moitié écrit.
- L'export affiche les threads par leur nom, les pistes ajoutées, les compteurs et les marques. Les textes sont échappés correctement. Le fichier est écrit au fur et à mesure, sans tout garder en mémoire.

**Relevé.**
- Processeur : `GetSystemTimes` et `GetProcessTimes`. RAM : `GlobalMemoryStatusEx`. Lectures : `GetProcessIoCounters`.
- Carte graphique : compteurs PDH `GPU Engine` et `GPU Adapter Memory`, ajoutés avec `PdhAddEnglishCounterW` pour marcher sur un Windows français. Les instances sont filtrées par le LUID et relues régulièrement, car elles changent avec les processus. Budget du processus : `IDXGIAdapter3::QueryVideoMemoryInfo`.
- Pour chaque moteur de la carte, additionne les processus, plafonne à 100, puis prends le plus occupé pour `gpu_percent`.
- Une valeur impossible à mesurer reste vide, avec une explication dans `problems`. Jamais 0 à la place.
- La première valeur d'un taux n'existe qu'après deux relevés.

## 5. Performance

Objectifs, mesurés chez nous : `span` sous 40 ns, `Scope` arrêté sous 2 ns, relevé sous 0,2 % d'un cœur avec la période par défaut. `prof_bench` affiche les vraies valeurs.

## 6. Tests à livrer

1. 8 threads enregistrent chacun 100 000 événements connus : tous retrouvés, dans l'ordre, avec leurs valeurs.
2. Tampon plein : nombre perdu exact, reste intact.
3. `start`, `stop` et `summarize` appelés au hasard pendant l'enregistrement.
4. Statistiques comparées à un calcul naïf.
5. Export relu par un petit analyseur JSON écrit pour le test, avec guillemets, barres obliques inverses, accents et caractères de contrôle dans les noms.
6. Relevé : bornes plausibles, RAM totale égale à celle de Windows, LUID inconnu qui donne des valeurs vides et une explication, une charge processeur connue qui fait monter `process_cpu_percent`.
7. 100 créations et destructions de `Monitor`, sans fuite de poignée (`GetProcessHandleCount`).
