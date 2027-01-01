# Contrat de module : `memio`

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

- `src/mem/include/eng/mem/expert_store.h`, `src/mem/src/expert_store.cpp` et `src/mem/tests/simulation.h` : le module qui t'appelle, et des versions simulées de `Disk` et `Gpu`. Les règles d'appel exactes sont là.
- `src/io/include/eng/io/io.h` : les lectures SSD. Lis tout le commentaire de tête.
- `src/vk/include/vk/{device,transfer}.h` et `src/vk/src/transfer.cpp` : les copies vers la carte.
- `src/gguf/include/eng/gguf/model.h` : `Model::expert`, `Tensor`, `FileRange`.
- `src/model/include/eng/model/sources.h` et `src/model/src/sources.cpp` : le fournisseur Engram de référence.

Le module se compile dans l'arbre du projet, ajouté par `add_subdirectory` après les modules cités. Les cibles CMake existantes sont `eng_vk`, `eng_quant`, `eng_gguf`, `eng_io`, `eng_model`, `eng_tok`, `eng_cache`, `eng_mem`, `eng_spec`, `eng_par`, `eng_prof` et `eng_generate`. La compilation du module seul n'est pas demandée ici : cette règle remplace celle des contrats précédents. Les tests sont de simples exécutables qui renvoient 0 en cas de succès, enregistrés par `add_test`. Ceux qui ont besoin de la carte portent `LABELS gpu` et `RUN_SERIAL TRUE`. Ceux qui ont besoin du modèle complet portent `LABELS model`, reçoivent les chemins en arguments, et ne sont enregistrés que si la variable CMake `ENG_MODEL_DIR` est définie.

Ne livre que ton module, plus les fichiers existants que ce contrat te demande explicitement de modifier. Les modules des autres contrats dont tu as besoin sont donnés par leur interface figée : ils sont écrits en parallèle.

## 1. But

Relier la gestion de la mémoire au vrai matériel : lire les experts sur le SSD, les copier en VRAM, et lire la table Engram. La gestion de la mémoire est écrite et testée avec des versions simulées ; ce module fournit les vraies.

## 2. Fichiers

```
src/memio/CMakeLists.txt                      -> bibliothèque statique eng_memio
src/memio/README.md
src/memio/include/eng/memio/memio.h
src/memio/src/*.cpp
src/memio/tests/test_disk.cpp, test_gpu.cpp, test_engram.cpp
src/memio/bench/memio_bench.cpp               -> exécutable memio_bench
```

## 3. Interface figée : `eng/memio/memio.h`

```cpp
#pragma once
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "eng/gguf/model.h"
#include "eng/io/io.h"
#include "eng/mem/expert_store.h"
#include "eng/model/sources.h"
#include "vk/transfer.h"

namespace eng::memio {

// RAM slot bytes that let the three matrices of any expert of a layer be read directly.
std::uint32_t expert_slot_bytes(const gguf::Model& model, int layer);

// mem::Disk over eng_io. Opens the shards itself, without a cached handle.
class ExpertDisk final : public mem::Disk {
public:
    ExpertDisk(io::IoEngine& engine, const gguf::Model& model);   // throws std::runtime_error
    ~ExpertDisk() override;                                       // cancels and waits
    void read(std::uint64_t id, cache::ExpertId expert, std::byte* slot, std::size_t capacity, mem::Urgency urgency) override;
    void set_urgency(std::uint64_t id, mem::Urgency urgency) override;
    void cancel(std::uint64_t id) override;
    bool next(mem::Completion& out, std::uint32_t timeout_ms) override;
    void wake() override;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// mem::Gpu over eng_vk. Owns the VRAM of the expert slots.
class ExpertGpu final : public mem::Gpu {
public:
    // Allocates every VRAM slot of `config`. Throws std::runtime_error, also when VRAM is short.
    ExpertGpu(vk::Device& device, const cache::Config& config, std::uint64_t staging_bytes = 64ull << 20);
    ~ExpertGpu() override;                                        // waits for its copies
    void copy(const cache::Slot& destination, const std::byte* source, const mem::Layout& from, const mem::Layout& to) override;
    mem::Fence flush() override;
    mem::Fence completed() override;
    void wait(mem::Fence fence) override;

    // Gives a compute submission a place in the same sequence of fences.
    mem::Fence note(vk::Ticket ticket);
    std::uint64_t address(const cache::Slot& slot) const;         // GPU address of a VRAM slot
    std::uint64_t vram_bytes() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Rows of the Engram table (per_layer_token_embd.weight, IQ4_NL, 256 values in 144 bytes per row).
class EngramReader final : public model::EngramProvider {
public:
    struct Stats { std::uint64_t rows = 0, ram_hits = 0, disk_reads = 0; double wait_ms = 0; };

    EngramReader(io::IoEngine& engine, const gguf::Model& model, std::uint64_t ram_bytes = 256ull << 20);
    ~EngramReader() override;
    // Starts reading rows that will probably be needed. Never blocks; may be ignored under load.
    void prefetch(std::span<const std::uint64_t> rows);
    // Decoded rows, in order, repeated ones included. Throws std::runtime_error on a read error.
    void read(std::span<const std::uint64_t> rows, float* out) override;
    Stats stats() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace eng::memio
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

## 4. `ExpertDisk`

- Un expert est fait de trois tenseurs du même shard ou de shards différents : `blk.N.ffn_{gate,up,down}_exps.weight`. `Model::expert(tensor, index)` donne sa plage dans le fichier.
- Les trois lectures partent ensemble comme une unité (`reads_per_unit = 3`). Dans l'emplacement, chacune reçoit une zone alignée sur 4096 et assez grande pour une lecture directe (`io::slot_size`). `Layout` donne ensuite les vrais débuts, d'après `Result::payload`. `expert_slot_bytes` est la somme de ces trois zones, la même pour tous les experts d'une couche.
- `Urgency` correspond à `io::Priority`. Une lecture annulée se termine quand même par un `Completion` ; si elle avait fini, il porte `ok`.
- `next` attend la première unité finie parmi toutes les lectures en cours, chacune soumise par un appel différent. `io::Group` ne sait attendre que lui-même : trouve un moyen sans boucle active ni délai fixe, et explique-le. `wake` interrompt l'attente, même appelé juste avant.
- Un fichier qui ne s'ouvre pas fait échouer le constructeur, avec son nom. Une lecture trop courte ou refusée donne `ok = false` et un message.

## 5. `ExpertGpu`

- Pour chaque classe de taille, `slot_count(Vram, classe)` emplacements de `slot_bytes(classe)` octets. Obtiens ces nombres en construisant un `cache::Cache` temporaire avec la même configuration. Un tampon fait au plus 2 Gio : une classe peut en occuper plusieurs, un emplacement n'est jamais coupé en deux.
- `source` est en mémoire ordinaire, pas importée. La copie vers le tampon de transit prend environ 1 ms par expert : elle ne doit **pas** bloquer le thread appelant, qui pilote aussi la carte. `copy` met la demande en file, un thread à toi copie et envoie. `flush` donne une barrière qui couvre les copies demandées jusque-là, même si elles ne sont pas encore parties. Ne garde pas plus de `staging_bytes` de tampons.
- `note(ticket)` donne le numéro suivant de la même suite à un envoi de calcul. `completed()` rend le plus grand numéro tel que **tous** les précédents sont finis. Un numéro ne recule jamais. `wait` lance `std::runtime_error` si la carte est perdue, sans se bloquer.
- `note`, `copy`, `flush`, `completed` et `wait` viennent du même thread.
- Après une copie finie, un envoi de calcul doit voir les octets sans précaution supplémentaire de l'appelant. Vérifie ce que `eng_vk` garantit entre deux files et ajoute ce qui manque de ton côté.

## 6. `EngramReader`

- La table fait 110,6 Go sur un SSD SATA : 24 lignes par position et par couche Engram, soit 48 par token et 384 pour 8 positions. Les lignes sont dispersées au hasard.
- Une ligne à cheval sur deux secteurs de 4096 octets demande 8 Kio. Deux lignes du même secteur demandent une seule lecture.
- `read` prend d'abord dans la RAM, puis attend les lectures déjà lancées par `prefetch`, puis lit le reste en priorité `demand`.
- La mémoire garde des lignes encore emballées (144 octets), pas décodées. Politique simple, sans allocation par ligne après le démarrage.
- `prefetch` part en priorité `prefetch`. Il sert aux tokens du brouillon et aux premières couches : les lignes de la couche 14 peuvent être lues dès le début de la passe.
- Décodage : `quant::decode_row(Type::IQ4_NL, ...)`.
- `read` et `prefetch` peuvent venir de threads différents.

## 7. Performance

Objectifs, mesurés par `memio_bench` : lecture d'experts à au moins 90 % du débit d'`eng_io` seul, avec 8 experts en vol ; moins de 30 µs de processeur par expert lu ; `copy` rend la main en moins de 5 µs ; copies soutenues à au moins 5,5 Go/s ; `EngramReader::read` de 384 lignes nouvelles en 5 ms ou moins, et de 384 lignes en RAM en 100 µs.

## 8. Tests à livrer

1. `ExpertDisk` sur un petit modèle GGUF fabriqué par le test, réparti sur 3 fichiers : octets justes pour chaque matrice, débuts de plage non alignés, dernier expert en fin de fichier.
2. Annulations, changements d'urgence et `wake` au hasard, 10 000 lectures ; erreurs injectées par `io::Config::fault_hook` ; destruction pendant des lectures.
3. `ExpertGpu` : 2 000 copies au hasard, relues et comparées ; emplacements au bord d'un tampon ; ordre des barrières avec `note` ; plus de copies en attente que de tampons de transit.
4. Les deux derrière un vrai `mem::ExpertStore`, 5 000 couches au hasard en mode exact et approché : le contenu de chaque emplacement prêt est vérifié, en RAM et en VRAM.
5. `EngramReader` contre `model::FileEngramProvider` sur une petite table : lignes répétées, voisines, à cheval sur deux secteurs, RAM minuscule, `prefetch` concurrent.
6. Avec le modèle réel (`LABELS model`) : 200 experts et 1 000 lignes Engram, comparés à une lecture simple.
