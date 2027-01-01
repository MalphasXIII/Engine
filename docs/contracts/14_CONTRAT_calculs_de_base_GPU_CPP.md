# Contrat de module : `gops`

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

- `src/vk/include/vk/*.h`, `src/vk/src/kernels.cpp`, `src/vk/shaders/*`, `src/vk/tests/util.h` : la couche Vulkan.
- `src/model/include/eng/model/ops.h` et `src/model/src/ops.cpp` : la version de référence de chaque calcul de ce module.
- `src/model/src/transformer.cpp` : `sublayer`, `add_engram`, `moe`, pour voir comment ces calculs s'enchaînent.

Le module se compile dans l'arbre du projet, ajouté par `add_subdirectory` après les modules cités. Les cibles CMake existantes sont `eng_vk`, `eng_quant`, `eng_gguf`, `eng_io`, `eng_model`, `eng_tok`, `eng_cache`, `eng_mem`, `eng_spec`, `eng_par`, `eng_prof` et `eng_generate`. La compilation du module seul n'est pas demandée ici : cette règle remplace celle des contrats précédents. Les tests sont de simples exécutables qui renvoient 0 en cas de succès, enregistrés par `add_test`. Ceux qui ont besoin de la carte portent `LABELS gpu` et `RUN_SERIAL TRUE`. Ceux qui ont besoin du modèle complet portent `LABELS model`, reçoivent les chemins en arguments, et ne sont enregistrés que si la variable CMake `ENG_MODEL_DIR` est définie.

Ne livre que ton module, plus les fichiers existants que ce contrat te demande explicitement de modifier. Les modules des autres contrats dont tu as besoin sont donnés par leur interface figée : ils sont écrits en parallèle.

## 1. But

Fournir les briques de calcul simples du modèle sur la carte graphique : normalisation, Hyper-Connections, Engram, choix des experts, et un lanceur commun pour les produits de matrices. Les contrats de l'attention, du graphe complet et du brouillon DSpark les assemblent.

## 2. Fichiers

```
src/gops/CMakeLists.txt                       -> bibliothèque statique eng_gops
src/gops/README.md
src/gops/include/eng/gops/route_entry.h
src/gops/include/eng/gops/stream_ops.h
src/gops/include/eng/gops/dense.h
src/gops/shaders/*.comp, *.glsl
src/gops/src/*.cpp
src/gops/tests/test_stream.cpp, test_dense.cpp
src/gops/bench/gops_bench.cpp                 -> exécutable gops_bench
```

## 3. Interfaces figées

### `eng/gops/route_entry.h`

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

### `eng/gops/stream_ops.h`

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

### `eng/gops/dense.h`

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
## Règles de la carte graphique

Mesures faites sur la RX 7600 XT de la machine : lecture de la VRAM 281 Go/s ; un envoi vide suivi de son attente coûte 133 µs ; PCIe 6,4 à 7,1 Go/s ; 256 Mio seulement de VRAM visibles par le processeur ; un tampon fait au plus 2 Gio ; sous-groupes de 32 ou 64.

- Aucun descripteur : tout passe par des adresses (`GL_EXT_buffer_reference`, disposition `scalar`) et des constantes poussées, 128 octets au plus. Inclus `src/vk/shaders/common.glsl` plutôt que de recopier ses définitions.
- Les fonctions activées sont celles de `src/vk/src/device.cpp`, à partir de la ligne 317 : int8, int16, int64, float16, produit entier, taille de sous-groupe imposée, sous-groupes complets. **Pas de float64 ni d'atomiques sur float** : n'en utilise pas. Si une autre fonction te manque, dis-le dans le README.
- Une seule file de calcul enregistre à la fois. Une fonction `record` ajoute des commandes à un `vk::Cmd` ouvert. Sauf mention contraire, elle met les barrières nécessaires entre ses propres étapes **et une à la fin**, mais suppose que ses entrées sont déjà visibles.
- La mémoire écrite par le processeur pour une passe (paramètres, tables) ne peut être réécrite qu'une fois le ticket de cette passe atteint. Prévois au moins deux jeux, choisis en alternance.
- Rien n'est alloué, et aucun pipeline n'est compilé, après la création. Les pipelines sont tous créés au démarrage.
- Zéro message de la couche de validation, synchronisation comprise (`DeviceOptions::validation` et `validation_sync`). Chaque test de carte accepte `--validation`, comme ceux de `src/vk/tests`.
- Les erreurs sont rendues par `vk::Status` ou `vk::Result`, sans exception, sauf mention contraire.

## 4. Équations

`x` est une ligne de `n` valeurs. Tout est en float.

**Normalisation.** `out[i] = weight[i] * x[i] / sqrt(sum(x²)/n + eps)`. `eps` vaut 1e-20 : c'est une valeur normale en float, ne l'ajoute pas à une valeur déjà arrondie à zéro par erreur d'ordre.

**Coefficients des Hyper-Connections.** Pour chaque position, `s` est le flux entier, 4 × 5120 = 20 480 valeurs.

1. `m = fn · s`, 24 valeurs, multipliées par `1/sqrt(sum(s²)/20480 + eps)`. `fn` est en F32 et n'a pas de noyau existant : écris-le. Il lit 1,9 Mio par appel, partagé par les 8 positions.
2. `l[i] = m[i] * scale[p] + base[i]`, où `p` vaut 0 pour les indices 0 à 3, 1 pour 4 à 7, 2 pour 8 à 23.
3. `pre[j] = sigmoid(l[j]) + hc_eps`. `post[j] = 2 * sigmoid(l[4+j])`.
4. `M[j][k] = l[8 + 4j + k]`. Softmax par ligne, puis `+ hc_eps` sur chaque élément.
5. Normalise les colonnes, chacune divisée par sa somme `+ hc_eps`. Ensuite, 19 fois : lignes, puis colonnes, avec la même règle. Le softmax compte comme la première passe sur les lignes. `comb = M`.

**Réduction.** `out[d] = sum_j pre[j] * stream[j][d]`.

**Expansion.** `new[k][d] = post[k] * y[d] + sum_j comb[j][k] * stream[j][d]`. **L'ancienne copie est la ligne de `comb`**, la nouvelle est la colonne. Une erreur ici donne un modèle qui semble presque marcher.

**Engram.** Pour chaque copie `j`, `h = stream[j]`, `k = kv[j]`, `w = gate_weight[j]`, `v = kv[4]` :
`match = sum(h*w*k) / (rms(h) * rms(k) * sqrt(5120))`, avec `rms(a) = sqrt(sum(a²)/5120 + eps)` ;
`root = signe(match) * sqrt(max(|match|, 1e-6))` ; `g = sigmoid(root)` ; `h += g * v`.
La porte se calcule avec `h` avant modification.

**Choix des experts.** `score = sqrt(softplus(logit))`, écrit `sqrt(max(x,0) + log1p(exp(-|x|)))` pour ne pas déborder. GLSL n'a pas `log1p` : pour les logits très négatifs, `log(1 + e)` perd toute précision. Traite ce cas, le test le couvre jusqu'à -80. `biased = score + bias`. Rends les 16 plus grands `biased`, égalité tranchée par le plus petit numéro.

**SwiGLU.** Voir l'interface. `silu(g) = g / (1 + exp(-g))`.

### Seuils

| Calcul | Erreur relative | Erreur maximale |
|---|---|---|
| `rms_norm`, `mean`, `hc_collapse`, `hc_expand`, `swiglu` | 1e-6 | 1e-5 |
| `hc_coefficients` | 2e-6 sur `pre` et `post` | 1e-5 en absolu sur `comb` |
| `engram` | 2e-6 | 1e-5 |
| `route` | 1e-6 sur `score` | Mêmes experts dans le même ordre, sauf deux `biased` écartés de moins de 1e-6 |
| `DenseRunner` avec `Act::F32` | 2e-6 contre `quant::matvec_ref` | 2e-5 |

### Comparaison avec la référence

La référence est `eng_model`, écrit en double précision sur le processeur. La carte calcule en float : on ne demande pas l'égalité des bits. Pour deux tableaux `a` (carte) et `r` (référence) :

- erreur relative : `sqrt(sum((a-r)²) / sum(r²))`, calculée par position ;
- erreur maximale : `max|a-r| / rms(r)`.

Les seuils sont donnés étape par étape. Ils sont des **objectifs fixés d'avance** : si tu penses qu'un seuil est hors d'atteinte en float, explique-le dans le README, ne le desserre pas dans le test.

### Valeurs de référence

Produites par `src/model/src/ops.cpp` sur la machine. Recopie-les dans un test, en plus des comparaisons au hasard. `route` montre 3 experts et une échelle de 1,5 : vérifie les mêmes experts, puis que `1,5 * score / sum(score)` donne ces poids.

```text
mixes: 1 0.453596115 -0.588501096 -0.987479746 -0.307332873 0.708669782 0.950232565 0.153373867 -0.811093032 -0.889191151 0.00442569796 0.89320612 0.805883944 -0.162114441 -0.952952921 -0.702397048 0.315743744 0.988837361 0.581321836 -0.4614667 -0.99996084 -0.445690006 0.595634341 0.986044824
base: -0.300000012 -0.200000018 -0.100000009 0 0.099999994 0.199999988 0.300000012 -0.300000012 -0.200000018 -0.100000009 0 0.099999994 0.199999988 0.300000012 -0.300000012 -0.200000018 -0.100000009 0 0.099999994 0.199999988 0.300000012 -0.300000012 -0.200000018 -0.100000009
pre: 0.549834967 0.506700099 0.402695477 0.379013956
post: 0.927195907 1.36571538 1.48545218 0.911581039
comb: 0.0827037171 0.100879684 0.284515053 0.531900525 0.669899642 0.256961137 0.0402867496 0.032851465 0.161882356 0.524308085 0.272456527 0.0413520485 0.0855132714 0.117850088 0.402740657 0.39389497
route 0 0.10294123
route 3 0.460918754
route 6 0.936140001
```

## 5. `DenseRunner`

- Les fonctions existantes de `vk::Kernels` font le travail : `record_act`, `matvec_job`, `record_matvec`. Lis leurs commentaires : `record_matvec` traite des tâches de même `MatvecKind`, avec au plus `max_rows` lignes chacune.
- Dans une vague, regroupe les tâches de même type et de nombre de lignes voisin dans un seul `dispatch`. Le nombre de groupes de travail suit la plus grande matrice du lot : ne mélange pas une matrice de 129 280 lignes et une de 512.
- `MatvecKind::batch` est le nombre de vecteurs. `slots` reste l'identité.
- `limits` dépassé : `InvalidArgument`, sans rien enregistrer de la vague.
- Les matrices réelles : Q8_0 5120→1280 et 5120→512 ; Q5_K 1280→32768, 4096→1024 (huit fois, entrées différentes), 8192→5120, 5120→2304, 2304→5120, 6144→25600, 5120→129280 ; BF16 5120→384, 5120→512, 512→128, 1280→4096, 5120→32.

## 6. Performance

Objectifs pour 4 positions, mesurés sur la carte par `gops_bench`, sans l'attente : `hc_coefficients` 60 µs, `hc_expand` 15 µs, `hc_collapse` et `rms_norm` 10 µs, `route` 30 µs, `engram` 30 µs. `DenseRunner` ajoute moins de 5 % au temps des noyaux, et moins de 20 µs de processeur par vague de 8 matrices. `gops_bench` affiche le temps de chaque brique pour 1, 4 et 8 positions, avec les horodatages de `vk::Cmd`.

## 7. Tests à livrer

1. Chaque fonction de `StreamOps` contre la fonction de `eng/model/ops.h` du même nom, pour 1, 3, 4 et 8 positions, 20 tirages chacune, avec des valeurs d'échelles très différentes d'une position à l'autre.
2. Les valeurs de référence ci-dessus.
3. Une position donne le même résultat, aux seuils près, seule ou au milieu de 8.
4. `comb` non symétrique : un test qui échoue si `comb` est transposée.
5. `route` : égalités exactes de `biased`, logits de -80 à 80, biais négatifs.
6. `DenseRunner` : chaque type et chaque taille réelle, entrées partagées et distinctes, `x_stride` non nul, limites dépassées, plusieurs `begin` avec des envois en vol.
7. Écriture hors des sorties : entoure chaque sortie de zones de garde et vérifie-les.
