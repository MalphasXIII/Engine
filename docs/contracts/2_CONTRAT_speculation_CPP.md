# Contrat de module : `spec`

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

Accélérer la génération par spéculation. Un brouillon propose des tokens, le grand modèle les vérifie **4 à 7 à la fois en une seule passe**, et on garde le plus long préfixe accepté plus un token du grand modèle. Le module contient quatre pièces indépendantes : l'échantillonneur, le brouillon par n-grammes, la vérification et le contrôleur qui choisit la fenêtre. Il n'exécute aucun modèle : il reçoit des logits et des tokens.

Vocabulaire : 129 280 tokens. Un premier brouillon neuronal, fourni par ailleurs, propose au plus 5 tokens avec leurs probabilités. Les n-grammes complètent jusqu'à 7, ou le remplacent.

## 2. Fichiers

```
src/spec/CMakeLists.txt
src/spec/README.md
src/spec/include/eng/spec/spec.h
src/spec/src/*.cpp
src/spec/tests/*.cpp
src/spec/bench/spec_bench.cpp        -> exécutable spec_bench
```

Le module est ajouté par `add_subdirectory` depuis un projet parent. Son CMakeLists.txt définit la bibliothèque statique `eng_spec` avec `include/` en répertoire public et enregistre les tests par `add_test`. Il doit aussi se compiler seul :

```cmake
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  cmake_minimum_required(VERSION 3.28)
  project(eng_spec LANGUAGES CXX)
  set(CMAKE_CXX_STANDARD 20)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  enable_testing()
endif()
```

Les tests sont de simples exécutables qui renvoient 0 en cas de succès, sans framework.

## 3. Interface figée : `eng/spec/spec.h`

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

## 4. Comportement

**Échantillonneur.** Ordre : température, `top_k`, `top_p`, `min_p`, normalisation. `top_p` garde le plus petit ensemble dont la somme atteint le seuil, token qui franchit le seuil compris. `min_p` se compare à la probabilité maximale. En cas d'égalité, le plus petit id gagne. Un logit `NaN` vaut moins l'infini ; si aucun logit n'est fini, `std::invalid_argument`. Attention aux débordements : soustraire le maximum avant l'exponentielle. Le cas par défaut (température 1, `top_p` 1, sans `top_k` ni `min_p`) ne doit faire aucun tri. Paramètres hors limites ou tailles incohérentes : `std::invalid_argument`.

**Vérification exacte.** C'est la propriété centrale : la suite produite doit avoir exactement la même loi que sans spéculation.
- Température 0 : un token est accepté s'il est l'argmax de sa ligne. Le résultat est identique, token pour token, au décodage glouton.
- Token avec une ligne `q` : accepté avec la probabilité `min(1, p(x) / q(x))`. En cas de refus, `next` est tiré de `max(p - q, 0)` renormalisé.
- Token sans ligne `q` (n-gramme, ou `q` vide) : proposition déterministe, acceptée avec la probabilité `p(x)`. En cas de refus, `next` est tiré de `p` privé de `x`, renormalisé.
- Tout accepté : `next` est tiré de la dernière ligne.
- Un résidu de somme nulle à cause des arrondis : tirer dans `p`. Une ligne `q` non valide (somme trop loin de 1, valeur négative, ou `q(x) = 0` pour le token proposé) : `std::invalid_argument`.

**Brouillon par n-grammes.** Cherche dans l'historique la plus longue suite (de `max_match` à `min_match` tokens) qui précède la position courante, et propose ce qui l'a suivie, en préférant l'occurrence la plus récente. La confiance vient du taux de réussite observé entre occurrences, avec une formule documentée. Objectifs : `append` en temps amorti constant par token, `draft` sous 20 µs avec un million de tokens d'historique, `truncate` d'au plus 8 tokens sous 5 µs. Ne propose rien plutôt qu'un token sans correspondance.

**Contrôleur.** Maximise `(1 + tokens acceptés attendus) / (temps du brouillon + temps de vérification)`. Le temps est estimé séparément pour chaque fenêtre à partir des mesures, avec oubli ; une fenêtre jamais essayée est estimée à partir de ses voisines. Revient à 0 quand la spéculation ne fait pas gagner `min_gain`, puis réessaie à chaque `probe_interval`. Il ne doit pas osciller entre deux fenêtres presque équivalentes. Au départ, sans mesure : fenêtre 5. `trim` coupe les derniers tokens peu sûrs, mais ne renvoie jamais 1, 2 ou 3 : si moins de 4 tokens valent la peine, il renvoie 0. Aucune horloge interne, comportement déterministe.

## 5. Performance

- Objectif pour `verify` avec 7 tokens et 129 280 logits par ligne, paramètres par défaut : moins de 2 ms sur un cœur. Ne traite que les lignes nécessaires et s'arrête au premier refus.
- Aucune allocation après le premier appel dans `sample`, `verify` et `report`.
- Pas de variable globale modifiable : deux instances fonctionnent en parallèle dans deux threads.

## 6. Tests à livrer

1. `Rng` : valeurs attendues calculées à partir de la définition publique de xoshiro256++ et de splitmix64. Indique d'où viennent ces valeurs.
2. Échantillonneur : petits vocabulaires avec résultats écrits à la main, égalités, NaN, logits de ±1e30, comparaison avec une version naïve triée sur 1 000 cas aléatoires.
3. Glouton : 10 000 suites avec un modèle jouet (une table de transition), résultat identique avec et sans spéculation, pour toutes les fenêtres et des brouillons bons, mauvais et vides.
4. Loi exacte : modèle jouet de 8 tokens, au moins un million de suites, avec et sans spéculation. Test du khi-deux sur les paires de tokens consécutifs, graine fixe, seuil 0,001. À faire avec `q`, sans `q`, avec un mélange des deux, et avec `top_p` 0,8.
5. N-grammes : cas écrits à la main, `append` et `truncate` aléatoires comparés à une recherche naïve.
6. Contrôleur : converge vers la meilleure fenêtre sur des coûts simulés, s'adapte quand ils changent, revient à 0 si tout est refusé, puis repart quand l'acceptation remonte.
7. Vérification du nombre d'allocations, et `spec_bench` qui affiche les durées réelles.
