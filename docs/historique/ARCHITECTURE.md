# Architecture

C++20 (MSVC, CMake) et Rust stable (Cargo). Aucune dépendance de moteur d'inférence. Vulkan chargé dynamiquement depuis `vulkan-1.dll`.

## Langages

| Partie | Langage | Raison |
|---|---|---|
| Calcul CPU (AVX2, AVX-512), couche Vulkan, lectures SSD, mémoire, lecture GGUF, tokenizer, graphe du modèle, spéculation | C++ | Accès direct aux instructions du CPU, à Vulkan et à IOCP ; déjà commencé |
| Programme principal, serveur HTTP, conversations, configuration, métriques, outils de diagnostic et de mesure à venir | Rust | Sûreté mémoire pour ce qui reçoit des données de l'extérieur, sans coût à l'exécution |
| Interface graphique | Rust | Fenêtre Windows native, dessin par Direct2D et DirectWrite ; ni page web, ni webview, ni Electron |
| Noyaux GPU | GLSL compilé d'avance en SPIR-V | Imposé par Vulkan ; livré compilé dans le programme |
| Installation seulement | PowerShell | Demandé par la mission |

Le cœur C++ expose une interface C étroite, appelée par Rust. L'interface graphique est un programme séparé, pour ne jamais ralentir la génération.
Les scripts Python et Bash de `tools/` et `src/tok/tools` sont des outils de développement provisoires : ils ne font pas partie du moteur et seront remplacés par des outils Rust.

| Module | Rôle | Dépend de |
|---|---|---|
| `gguf` | En-têtes, métadonnées, shards répartis sur plusieurs dossiers ou disques | |
| `quant` | Décodage de référence CPU de chaque type, puis versions AVX2/AVX-512 | `gguf` |
| `tok` | Tokenizer BPE, modèle de conversation | `gguf` |
| `io` | Lectures IOCP sans cache système, priorités | |
| `mem` | Budgets VRAM/RAM, emplacements d'experts, éviction | `io`, `vk` |
| `vk` | Périphérique, tampons, files, noyaux | |
| `model` | Graphe : attention, Hyper-Connections, Engram, MoE, logits | `quant`, `vk`, `mem` |
| `spec` | Brouillons, vérification de 4 à 7 tokens, fenêtre adaptative | `model` |
| `server` (Rust) | API HTTP, streaming, métriques | `model`, `tok` |
| `ui` (Rust) | Interface native : conversation, réglages, métriques en direct | `server` |

## Règles de conception

- Le graphe traite toujours un lot de 1 à 8 positions en décodage ; un token seul est le cas B = 1.
- Le KV se tronque à une position donnée, y compris le groupe de compression incomplet (retour arrière spéculatif).
- Le routage produit l'union des experts du lot ; les experts résidents partent au GPU pendant la lecture des autres.
- En mode exact, un expert absent est attendu, jamais remplacé.
- Chaque noyau Vulkan a un test contre la référence CPU.

## Registre des décisions

| N° | Décision | Raison |
|---|---|---|
| D1 | Runtime dédié sans code réemployé | Décision de Kroll |
| D2 | llama.cpp comme référence de comparaison seulement | Vérifier la justesse |
| D3 | IQ1_S comme première cible | Plus petite version, seule à laisser un taux de résidence de 57 % |
| D4 | Vérification spéculative de 4 à 7 tokens | Décision de Kroll, remplace 2 à 4 |
| D5 | Lectures sans cache système pour les experts | Garder la RAM sous notre contrôle |
| D6 | Mode 3 (rapide, avec perte) développé en priorité, mode exact gardé comme référence | Décision de Kroll |
| D7 | C: (NVMe) sert les shards et DSpark, G: la table Engram, F: garde une archive complète | Kroll a libéré C: pour la vitesse ; remplace la répartition F: statique / G: dynamique |
| D8 | Modèle original d'abord ; mélange IQ1_M/IQ1_S et version non censurée plus tard | Accord de Kroll sur la suite proposée |
| D9 | Tout en Rust et C++ compilés, y compris l'interface ; scripts pour l'installation seulement | Décision de Kroll. Choix des méthodes par la mesure |
| D10 | Treize modules écrits par ChatGPT à partir de contrats figés (`docs/contracts`, liste et ordre dans ROADMAP.md) ; aucun nouveau module commencé ici avant leur livraison | Décision de Kroll. ChatGPT n'exécute rien : le code arrive dans `incoming/`, puis il est relu, compilé, testé et mesuré ici avant d'entrer dans `src/` ou `rust/` |

## Problèmes connus

| N° | Problème | État |
|---|---|---|
| P1 | Resizable BAR inactif (256 Mio visibles) | Contourné par des tampons de transit |
| P2 | Compilateur de shaders | Résolu : `Bin\glslc.exe` du SDK Vulkan 1.4.370.0 |
| P3 | Shards et Engram ne tiennent pas sur un même SSD | Résolu par D7 |

Les formats IQ1_S, IQ1_M, IQ2_XXS et IQ2_XS reposent sur des tables de valeurs fixes, définies par le format GGUF lui-même. Ces constantes sont reprises comme données (origine ggml, licence MIT, citée dans le fichier) ; le code qui les utilise est le nôtre.
