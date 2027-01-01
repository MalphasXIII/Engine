# Contrat de module : `gattn`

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

- `src/vk/include/vk/*.h`, `src/vk/src/kernels.cpp`, `src/vk/shaders/*` : la couche Vulkan.
- `src/model/src/transformer.cpp`, de `attention` à `select`, et `src/model/src/ops.cpp` : **la définition exacte de tout ce que tu écris ici**.
- `src/model/README.md` : l'ordre des calculs et le nom des étapes.
- `src/model/include/eng/model/{config,transformer}.h` : la configuration et la règle de retour arrière.

Le module se compile dans l'arbre du projet, ajouté par `add_subdirectory` après les modules cités. Les cibles CMake existantes sont `eng_vk`, `eng_quant`, `eng_gguf`, `eng_io`, `eng_model`, `eng_tok`, `eng_cache`, `eng_mem`, `eng_spec`, `eng_par`, `eng_prof` et `eng_generate`. La compilation du module seul n'est pas demandée ici : cette règle remplace celle des contrats précédents. Les tests sont de simples exécutables qui renvoient 0 en cas de succès, enregistrés par `add_test`. Ceux qui ont besoin de la carte portent `LABELS gpu` et `RUN_SERIAL TRUE`. Ceux qui ont besoin du modèle complet portent `LABELS model`, reçoivent les chemins en arguments, et ne sont enregistrés que si la variable CMake `ENG_MODEL_DIR` est définie.

Ne livre que ton module, plus les fichiers existants que ce contrat te demande explicitement de modifier. Les modules des autres contrats dont tu as besoin sont donnés par leur interface figée : ils sont écrits en parallèle.

## 1. But

Calculer l'attention des 40 couches sur la carte et garder l'état de la conversation en VRAM. C'est le calcul le plus particulier du modèle : une fenêtre de 128 positions, plus 512 groupes choisis dans tout le passé compressé.

## 2. Fichiers

```
src/gattn/CMakeLists.txt                      -> bibliothèque statique eng_gattn
src/gattn/README.md
src/gattn/include/eng/gattn/attention.h
src/gattn/shaders/*.comp, *.glsl
src/gattn/src/*.cpp
src/gattn/tests/test_core.cpp, test_attention.cpp
src/gattn/bench/gattn_bench.cpp               -> exécutable gattn_bench
```

## 3. Interfaces figées

### À écrire : `eng/gattn/attention.h`

```cpp
#pragma once
#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

#include "eng/gops/dense.h"
#include "eng/gops/stream_ops.h"
#include "eng/model/config.h"
#include "eng/model/ops.h"

namespace eng::gattn {

using gops::Matrix;

// Matrices stay as in the file; the other fields are GPU addresses of F32 arrays. Absent ones are 0.
struct LayerWeights {
    Matrix q_a, q_b, kv, o_a, o_b;                // o_a: 8 * 1024 rows of 4096, group after group
    std::uint64_t q_norm = 0, kv_norm = 0, sink = 0;
    Matrix comp_kv, comp_gate, index_k;           // KV sources; comp_gate only when the ratio is 2
    std::uint64_t comp_norm = 0, index_k_norm = 0;
    Matrix index_q, index_weight;                 // index sources
};

// ---- Attention over a window, shared with the draft model ----

// Packed fp4 rows; see the contract. Selected rows of one position.
struct Selection {
    std::uint64_t groups = 0;                     // packed compressed KV, 288 bytes per group
    std::uint64_t ids = 0;                        // uint32 [npos][top_k], ascending
    std::uint64_t counts = 0;                     // uint32 [npos]
};

struct CoreCall {
    std::uint32_t npos = 1;
    std::uint64_t q = 0;                          // F32 [npos][64][512], NOT rotated yet; overwritten
    std::uint64_t rope = 0;                       // F32 [npos][32][2]: cos, sin of each query position
    std::uint64_t sink = 0;                       // F32 [64]
    std::uint64_t ring = 0;                       // F32 [ring_rows][512], position p in row p % ring_rows
    std::uint32_t ring_rows = 0;
    std::uint64_t ranges = 0;                     // uint32 [npos][2]: first position (low 32 bits) and row count, 0..128
    std::uint64_t extra = 0;                      // F32 [extra_rows][512], seen by every position; may be 0
    std::uint32_t extra_rows = 0;
    const Selection* selection = nullptr;         // may be null
    std::uint64_t out = 0;                        // F32 [npos][64][512], rotated back
};

class AttentionCore {
public:
    static vk::Result<std::unique_ptr<AttentionCore>> create(vk::Kernels& kernels);
    ~AttentionCore();
    // Rotates q, attends, rotates the result back.
    vk::Status record(vk::Cmd& c, const CoreCall& call);
    // Rotates the last 64 of each 512 (or 128) wide row, then rounds to fp8 per 32 (window KV rule).
    vk::Status rotate_fp8(vk::Cmd& c, std::uint64_t rows, std::uint32_t count, std::uint64_t rope);

private:
    struct Impl;
    explicit AttentionCore(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

// cos and sin of the 32 pairs for positions first .. first + n - 1, computed exactly as model::Rope does.
void rope_table(const model::Rope& rope, std::int64_t first, std::uint32_t n, float* out);

// ---- The whole attention sublayer, with its state in VRAM ----

struct Options {
    std::uint32_t context_max = 131072;           // tokens; a multiple of 16
    vk::Act act = vk::Act::F32;                   // for the large matrices
};

struct TapEvent {                                 // names of src/model/README.md
    const char* name;
    int layer;
    const vk::Buffer* buffer;
    std::uint64_t offset;                         // bytes
    std::uint32_t npos, width;                    // F32 [npos][width], or uint32 for "selection"
};
using Tap = std::function<void(vk::Cmd&, const TapEvent&)>;   // may record copies; the data is visible

class Attention {
public:
    static constexpr int kRewind = 16;
    static std::uint64_t state_bytes(const model::Config& cfg, std::uint32_t context_max);   // VRAM, scratch included

    // kernels, stream, dense and core must outlive the object.
    static vk::Result<std::unique_ptr<Attention>> create(vk::Kernels& kernels, gops::StreamOps& stream, gops::DenseRunner& dense,
                                                         AttentionCore& core, const model::Config& cfg,
                                                         std::vector<LayerWeights> layers, const Options& options);
    ~Attention();

    std::int64_t size() const;                    // positions of the finished passes
    std::int64_t min_size() const;                // lowest size truncate() accepts besides 0
    vk::Status truncate(std::int64_t size);       // no GPU work; no pass may be open

    // One pass of n = 1..8 new positions: begin, record for layers 0, 1, 2... in order, then end.
    // The caller guarantees that the submissions of the pass before the previous one are complete.
    vk::Status begin_pass(std::uint32_t n);
    // x, out: F32 [n][5120]. x is the normalised input ("attn_in"), out is "attn_out".
    vk::Status record(vk::Cmd& c, int layer, std::uint64_t x, std::uint64_t out);
    void end_pass(bool ok);                       // false: only truncate(0) is allowed next

    void set_tap(Tap tap);                        // empty = no cost

private:
    struct Impl;
    explicit Attention(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

}  // namespace eng::gattn
```

### Fournies par le contrat 14 : `eng/gops/stream_ops.h` et `eng/gops/dense.h`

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

## 4. Étapes d'une couche

`n` positions, `first` = taille avant la passe. Têtes : 64, largeur 512, les 64 dernières valeurs tournées. La rotation `Rope` dépend de la couche : base 10 000 simple pour les couches 0 et 1 (`ratio` 0), base 160 000 avec YaRN pour les autres. `model::Rope` la construit.

1. `qr = q_a · x`, normalisé par `q_norm` ; `q = q_b · qr`, soit [n][64][512]. La norme se fait sur les 1280 valeurs.
2. **KV de fenêtre** : `kv · x`, normalisé par `kv_norm`, tourné à sa position, puis arrondi en fp8 par blocs de 32. Il entre dans l'anneau de sa couche. Un seul vecteur sert de clé et de valeur aux 64 têtes.
3. **Compression**, couches 2, 8, 14 (2 tokens par groupe) et 20 (1 token) : `v = comp_kv · x`. Avec un ratio de 2, `g = comp_gate · x`, et le groupe vaut, pour chaque élément séparément, `sum(softmax(g) * v)` sur ses 2 membres. Avec un ratio de 1, le groupe vaut `v`. Normalisé par `comp_norm` : c'est `compressed_latent`. Un groupe n'existe que quand son dernier token est là.
4. **Clés d'index** : `index_k · latent` **avant rotation**, normalisé par `index_k_norm`, tourné, arrondi en fp4 avec une puissance de deux par 32. Le latent est ensuite tourné et arrondi en fp4 avec une échelle e4m3 par 16. Un groupe prend la position de son premier token.
5. **Choix des groupes**, couches 2, 8, 14, 20, 24, 28, 32, 36 : `iq = index_q · qr` (le `qr` normalisé), 32 têtes de 128, tourné, arrondi comme les clés. `w = index_weight · x`, 32 valeurs. Pour chaque groupe visible `g < (position+1)/ratio` : `score = sum_h max(iq_h · key_g, 0) * w_h / sqrt(128*32)`. Les 512 meilleurs, égalité vers le plus petit numéro, rangés par numéro croissant.
6. **Deux niveaux** : à la couche 20, chaque bloc de 8 groupes reçoit son meilleur score, le dernier bloc visible reçoit +infini, et les 2048 meilleurs blocs sont gardés pour cette position. Les couches 24, 28, 32 et 36 ne regardent que ces blocs. La couche 20 choisit ses propres 512 groupes parmi tous.
7. **Attention** : pour chaque tête, `a = q · ligne / sqrt(512)` sur les lignes de la fenêtre (positions `p-127` à `p`) et sur les groupes choisis. Les couches sans choix propre reprennent le dernier choix fait. Softmax sur ces scores **plus `sink[tête]`**, qui prend du poids mais n'apporte aucune valeur. La somme des valeurs est tournée en arrière par la position de la requête.
8. **Sortie** : chaque groupe de 8 têtes, 4096 valeurs, passe par ses 1024 lignes de `o_a` ; les 8 résultats bout à bout, 8192 valeurs, passent par `o_b`.

Les arrondis suivent le mode `ActQuant::Cache` de la référence : fenêtre, KV compressé, clés et requêtes d'index. Les entrées des matrices ne sont pas arrondies.

### Arrondis

Lis `act_quant_fp8`, `act_quant_fp4_pow2` et `act_quant_fp4_e4m3` dans `ops.cpp`. Arrondi au plus proche, égalité vers le pair. `roundEven` existe en GLSL. Les puissances de deux doivent être exactes : manipule les bits de l'exposant, n'utilise ni `exp2` ni `log2`.

## 5. État en VRAM

- **Fenêtres** : un anneau de 160 positions par couche, F32. 127 positions d'histoire, 16 de retour arrière et 8 nouvelles tiennent ensemble : une passe peut écrire ses lignes avant de lire.
- **KV compressé**, sans perte supplémentaire : 288 octets par groupe. D'abord 256 octets, un quartet par valeur, l'élément pair dans les bits bas ; puis 32 octets, une échelle par 16 éléments. Quartet : bit 3 le signe, bits 0 à 2 le rang dans {0, 0,5, 1, 1,5, 2, 3, 4, 6}. Échelle : `(e+7) << 3 | m` pour `(1 + m/8) * 2^e`, ou `m` seul pour `m * 2^-9`. Le signe d'un zéro peut se perdre.
- **Clés d'index** : 68 octets par groupe. 64 octets de quartets identiques, puis 4 octets signés, l'exposant de chaque puissance de deux. Vérifie que l'exposant tient dans [-128, 127] et borne-le.
- **Entrées du compresseur** (ratio 2) : anneaux F32 de `v` et de `g`, pour reconstruire un groupe après un retour arrière.
- À 131 072 tokens, le KV compressé et les clés occupent environ 117 Mo. Un tampon fait au plus 2 Gio : à un million de tokens, chaque source tient encore dans un seul.

`truncate` ne fait que changer la taille. Même règle que `model::State` : jamais plus de 16 positions sous la plus grande taille atteinte, sauf 0. Un groupe dont le deuxième token est retiré n'existe plus ; il est recalculé quand un nouveau token le complète.

## 6. Le choix des 512 groupes

C'est la seule étape dont le coût grandit avec le texte. À 131 072 tokens, la couche 20 note 131 072 groupes pour chaque position, avec 32 requêtes. Le résultat doit être **exact**, égalités comprises : ni échantillon, ni seuil approché. Une méthode possible : chercher la 512e valeur par histogrammes successifs sur les bits du score, puis compacter en ordre croissant, en ne gardant parmi les égaux que les premiers. Un score de -infini n'est jamais choisi. S'il y a moins de 512 groupes visibles, tous sont pris et `counts` le dit.

### Seuils

| Étape | Erreur relative | Remarque |
|---|---|---|
| `window_kv`, `compressed_kv`, `index_k` | | Mêmes entrées : au plus 1 valeur arrondie sur 2 000 diffère, d'un seul cran |
| `compressed_latent`, `attn_q` | 5e-6 | |
| Choix des groupes | | Mêmes scores en entrée : identique. Dans la chaîne complète : au moins 508 communs sur 512 |
| `attn_values`, à état identique | 1e-5 | |
| `attn_out`, à état identique, `Act::F32` | 2e-5 | |

### Comparaison avec la référence

La référence est `eng_model`, écrit en double précision sur le processeur. La carte calcule en float : on ne demande pas l'égalité des bits. Pour deux tableaux `a` (carte) et `r` (référence) :

- erreur relative : `sqrt(sum((a-r)²) / sum(r²))`, calculée par position ;
- erreur maximale : `max|a-r| / rms(r)`.

Les seuils sont donnés étape par étape. Ils sont des **objectifs fixés d'avance** : si tu penses qu'un seuil est hors d'atteinte en float, explique-le dans le README, ne le desserre pas dans le test.

### Valeurs de référence

```text
in: 0.109342478 0.622688532 1.10074794 0.999685526 0.0769242272 -0.226387426 -0.723372281 -0.980634689 -0.553337455 0.576351523 0.314661562 0.732125103 0.735895872 0.0366676301 -1.15638065 -0.362946391 -0.647834599 -0.397634506 0.484662175 1.58944941 0.365105629 0.481213003 0.00883913413 -0.944397867 -1.82052028 -0.320864797 -0.253435671 0.381079584 1.28411329 1.82022738 0.235846356 -0.00654996885
fp8/32: 0.109375 0.625 1.125 1 0.078125 -0.21875 -0.75 -1 -0.5625 0.5625 0.3125 0.75 0.75 0.03515625 -1.125 -0.375 -0.625 -0.40625 0.5 1.625 0.375 0.46875 0.0087890625 -0.9375 -1.875 -0.3125 -0.25 0.375 1.25 1.875 0.234375 -0.00634765625
fp4_pow2/32: 0 0.5 1 1 0 -0.25 -0.75 -1 -0.5 0.5 0.25 0.75 0.75 0 -1 -0.25 -0.75 -0.5 0.5 1.5 0.25 0.5 0 -1 -2 -0.25 -0.25 0.5 1.5 2 0.25 -0
fp4_e4m3/16: 0.09375 0.5625 1.125 1.125 0.09375 -0.1875 -0.75 -1.125 -0.5625 0.5625 0.28125 0.75 0.75 0 -1.125 -0.375 -0.625 -0.46875 0.46875 1.875 0.3125 0.46875 0 -0.9375 -1.875 -0.3125 -0.3125 0.3125 1.25 1.875 0.3125 -0
rope10000 p=5 pairs 0,1,16,31: 0.2836622 -0.958924294 -0.820861638 -0.571127117 0.998750269 0.0499791652 0.999999762 0.000666760665
rope10000 p=100000 pairs 0,1,16,31: -0.9993608 0.0357487984 0.923086524 -0.384592384 0.562379062 0.826879561 0.718714893 0.695304871
rope160000yarn p=5 pairs 0,1,16,31: 0.2836622 -0.958924294 -0.956310153 -0.292353988 0.999935865 0.0113278823 1 2.84026441e-06
rope160000yarn p=100000 pairs 0,1,16,31: -0.9993608 0.0357487984 -0.751784682 0.659408689 0.933110237 0.359590441 0.998387039 0.0567747429
```

## 7. Performance

Objectifs sur la carte, `Act::I8`, mesurés par `gattn_bench` : une couche sans choix de groupes en 0,5 ms pour 1 position et 1,1 ms pour 4 ; `AttentionCore` avec 128 + 512 lignes en 60 µs pour 1 position et 200 µs pour 4 ; un choix complet sur 131 072 groupes en 0,4 ms pour 4 positions. Les matrices lisent 90 Mio par couche : c'est la limite, évite toute autre lecture inutile. Le processeur passe moins de 40 µs par couche à enregistrer.

## 8. Tests à livrer

1. Les trois arrondis et l'emballage en 4 bits contre `ops.cpp`, sur 100 000 valeurs, avec les cas d'égalité, zéro, très petit et très grand.
2. `rope_table` contre `model::Rope::apply`, jusqu'à la position 1 000 000 : bits égaux.
3. `AttentionCore` contre une version simple en double : fenêtre de 1, 5 et 128 lignes, à cheval sur la fin de l'anneau, avec et sans groupes, avec et sans lignes supplémentaires, `sink` dominant.
4. Choix des groupes contre `model::select_top_k` et `model::select_blocks` : 0, 1, 511, 512, 513 et 200 000 groupes, scores tous égaux, beaucoup d'égalités à la 512e place, valeurs négatives.
5. Toute la couche, sur un petit modèle synthétique construit comme dans `src/model/tests/synthetic.h`, contre `model::Transformer` et ses crochets : 300 tokens, passes de 1 à 8 positions au hasard.
6. Découpage : la même suite de tokens en passes différentes donne les mêmes résultats, aux seuils près.
7. Retour arrière : 200 séquences au hasard de passes et de `truncate`, comparées à un état neuf ; refus au-delà de 16 ; groupe à moitié rempli ; `truncate(0)`.
