# Faisabilité : DeepSeek-V4.1-Flash-1214 sur la machine de référence

Légende : **[mesuré]** sur la machine, **[source]** lu dans les fichiers du modèle ou du dépôt cité, **[calculé]** à partir des deux.

## Décision

Runtime dédié, code entièrement à nous, sans intégrer llama.cpp, ggml ni Strata (décision de Kroll, 2026-12-30).
llama.cpp sert seulement de référence pour comparer les résultats numériques et les vitesses.

Faisable : oui, avec une partie des experts lue sur SSD à chaque token. Le débit final dépend surtout du taux de réussite du cache d'experts, qui reste à mesurer.

## Le modèle [source]

- 40 couches, dimension 5120, 384 experts par couche dont 6 actifs, 1 expert partagé, contexte maximal 1M.
- Attention : fenêtre glissante de 128 tokens, plus un KV compressé et partagé. 4 couches sources KV (2, 8, 14, 20) et 8 couches d'index (2, 8, 14, 20, 24, 28, 32, 36) choisissent 512 positions.
- Hyper-Connections : 4 copies du flux résiduel, mélange normalisé par Sinkhorn (20 itérations).
- Engram : couches 1 et 14, 24 lignes chacune, soit 48 lectures de 144 octets par token.
- DSpark : 3 couches de brouillon natives, bloc de 5 tokens, 128 experts dont 3 actifs.

### Fichiers GSQ-RCO IQ1_S

| Fichier | Taille |
|---|---|
| 5 shards | 103,84 Go (96,7 Gio) |
| Engram IQ4_NL | 110,60 Go (103,0 Gio) |
| DSpark MXFP4 | 8,51 Go (7,9 Gio) |

Types : Q1_0 (52 tenseurs), IQ1_S (54), IQ1_M (4), IQ2_XXS (2), IQ2_XS (8), Q5_K (244), Q8_0 (80), BF16 (67), F32 (531), IQ4_NL (Engram).
Les experts utilisent surtout **Q1_0 et IQ1_S** ; Q1_0 et IQ2_XS manquaient à la liste de la mission et sont indispensables.
Les fiches du dépôt annoncent 98,9 % de la qualité d'origine pour IQ1_S ; nous ne l'avons pas vérifié.

## Budget mémoire [calculé]

- Experts : 90,97 Gio au total, 6,06 Mio en moyenne par expert (4,75 à 9,76 selon la couche).
- Reste du modèle : 5,74 Gio, tient entièrement en VRAM.
- VRAM : 14,96 Gio de budget, moins 5,74 et environ 1,2 de tampons, laisse environ 8 Gio d'experts.
- RAM : environ 44 Gio d'experts en gardant une marge pour Windows.
- Résident au total : environ 52 Gio, soit 57 % des experts. DSpark, s'il est actif, en retire jusqu'à 7,9 Gio.
- Le KV compressé est très petit : ce n'est pas lui qui limite le contexte.

## Débit attendu [calculé, ce n'est pas un benchmark]

Un token utilise 240 experts, soit 1,42 Gio de poids. Limite imposée par le SSD seul, sans compter les calculs :

| Experts trouvés en VRAM ou RAM | Backbone sur NVMe | Backbone sur SATA |
|---|---|---|
| 57 % (routage uniforme, pire cas) | 3,8 tok/s | 0,9 tok/s |
| 80 % | 8,1 tok/s | 1,8 tok/s |
| 90 % | 16 tok/s | 3,7 tok/s |
| 95 % | 33 tok/s | 7,4 tok/s |

Même sans SSD, lire ces poids en RAM à 47,1 Go/s plafonne vers 34 tok/s sans spéculation. 50 tok/s paraît donc hors de portée sans une spéculation très efficace. Seules les mesures trancheront.

### Limite de la VRAM, valable dans tous les modes [calculé]

Chaque passe lit aussi 5,70 Go de poids communs (attention, expert partagé, sortie). À 288 Go/s, débit nominal de la carte et non mesuré, cela prend environ 20 ms : au plus 50 passes/s, donc 50 tok/s sans spéculation. Avec ces poids en IQ2_XXS au lieu de Q5_K, 2,66 Go et environ 9 ms, au prix d'une perte de qualité non mesurée. La spéculation répartit ce coût sur plusieurs tokens.

### Mode 3 (approximatif) [calculé]

Hypothèse : 40 % des experts choisis sont ignorés ou remplacés et aucun n'est attendu depuis le SSD. Il reste 0,92 Go d'experts par token. Plafond selon la part servie par la VRAM et la vitesse réelle du CPU sur ces formats :

| Part des lectures servie par la VRAM | CPU à 47 Go/s (débit RAM mesuré, idéal) | CPU à 25 Go/s | CPU à 15 Go/s | Tout envoyer au GPU (6,5 Go/s supposés) |
|---|---|---|---|---|
| 10 % | 57 | 30 | 18 | 8 |
| 30 % | 73 | 39 | 23 | 10 |
| 50 % | 103 | 55 | 33 | 14 |

En tok/s, avant la limite VRAM ci-dessus. Les 47 Go/s sont une lecture simple ; le calcul réel sera plus lent. La vitesse des noyaux CPU Q1_0 et IQ1_S devient donc la mesure décisive, et les experts en RAM doivent être calculés sur place plutôt qu'envoyés au GPU.

## Répartition sur les disques

Kroll a libéré de la place sur C: (140,3 Gio libres [mesuré]) pour gagner en vitesse. Cela remplace la copie partielle des experts sur G:.

| Disque | Contenu | Usage | Libre ensuite [calculé] |
|---|---|---|---|
| C: NVMe, 2 484 Mo/s [mesuré] | Cinq shards (96,7 Gio) et DSpark (7,9 Gio) | Démarrage et lecture des experts pendant la génération | 35,7 Gio |
| G: SATA, 560 Mo/s [mesuré] | Table Engram (103,0 Gio) | Lue pendant la génération | 61,7 Gio |
| F: disque dur, 147 Mo/s [mesuré] | Copie complète des shards et de DSpark | Archive, non lue par le moteur | environ 1 675 Gio |

- Remplir environ 52 Gio de VRAM et RAM depuis C: prend au moins 22 secondes [calculé], contre environ 6 minutes depuis F:.
- En mode exact, c'est la colonne NVMe du tableau ci-dessus qui s'applique : 3,8 à 16 tok/s de 57 à 90 % de réussite.
- Engram et les experts sont sur deux SSD différents, leurs lectures ne se gênent pas.

## Vérifier 4 à 7 tokens en une passe

- La référence publiée ne décode qu'un token à la fois ; notre attention, le KV compressé (groupes de 2) et son retour arrière doivent gérer un lot dès le départ.
- DSpark propose 5 tokens par bloc. Pour 6 ou 7, il faudra enchaîner deux blocs ou ajouter un brouillon par n-grammes.
- Une passe de 7 tokens peut demander jusqu'à 42 experts par couche au lieu de 6. Le gain dépend de leur recouvrement : à mesurer.
- La fiche GSQ-RCO annonce 44 à 52 % de tokens acceptés et un gain de 1,17 à 1,51 sur H200. Ce n'est pas transposable à cette machine.

## Moteurs examinés [source]

| Moteur | Constat |
|---|---|
| llama.cpp (68ce801) | Architecture `deepseek41`, Engram, DSpark, types ci-dessus sur Vulkan, et cache d'experts VRAM/RAM/disque. Utilisable comme référence |
| Strata (60ae5d1) | Le README cite le modèle, mais `docs/DEEPSEEK41.md` dit que son support est retiré depuis la version 0.2.13. AMD passe par HIP, exclu par la mission. Pas de comparaison possible en Vulkan |

## Risques

1. Taux de réussite du cache inconnu : première mesure à faire dès que le routage fonctionne.
2. Le calcul Q1_0 et IQ1_S sur 4 cœurs peut limiter avant le SSD.
3. Écarts numériques : la référence quantifie aussi les activations ; chaque opération sera comparée séparément.
4. C: est aussi le disque de Windows : garder au moins 30 Gio libres.
