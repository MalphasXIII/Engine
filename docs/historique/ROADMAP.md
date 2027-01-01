# Feuille de route

Mise à jour : 30 décembre 2026.

But : un moteur d'inférence écrit par nous pour DeepSeek-V4.1-Flash-1214 sous Windows, avec Vulkan, sur un Xeon W-2123, 64 Go de RAM et une Radeon RX 7600 XT 16 Go.

## Qui fait quoi

- **ChatGPT** écrit des modules entiers à partir des contrats de `docs/contracts`. Il n'exécute rien.
- **Claude** relit, compile, teste et mesure ici tout ce qui arrive, puis assemble. Il n'écrit plus de nouveau module.
- **Kroll** transmet les contrats et dépose le code reçu dans `incoming`, un dossier par module.

À partir du 30 décembre 2026, Claude finit les trois modules en cours, puis n'en commence pas d'autre avant la livraison du travail de ChatGPT.

## Phases

| Phase | Contenu | État |
|---|---|---|
| A | Audit de la machine et du modèle, faisabilité | Fait |
| B | Lecture du modèle, tokenizer, décodage des poids, lectures SSD, modèle de référence sur processeur | Fait. Le modèle de référence répond juste sur un texte court avec les vrais poids. Le modèle complet avec la table Engram locale écrit un texte juste (8 tokens, 10 s par token). Reste à le contrôler sur des textes plus longs |
| C | Calculs sur la carte graphique, chacun comparé à la référence | Commencé : couche Vulkan et calcul des experts testés. Reste le graphe complet |
| D | Hiérarchie VRAM, RAM et SSD | Lectures SSD et cache faits. Reste la gestion de la mémoire (contrat 11) |
| E | Spéculation de 4 à 7 tokens, mode rapide avec perte | Spéculation juste et rapide. Restent le contrat 12 et le brouillon DSpark |
| F | Mesures et optimisation | Banc de mesure (contrat 8) intégré. Reste le contrat 7, puis les réglages sur la machine |
| G | Serveur, interface, installation, validation, rapport final | Serveur, programme principal, téléchargement et installation intégrés. Interface intégrée, à reprendre par ChatGPT |

## Ordre pour donner les contrats à ChatGPT

Une conversation neuve par contrat. L'ordre suit ce qui débloque le reste du moteur.

| Ordre | Contrat | Module | Langage | Ce qu'il apporte | Dépend de |
|---|---|---|---|---|---|
| 1 | 1 | Cache des experts | C++ | Choix des experts gardés en VRAM et en RAM | rien |
| 2 | 11 | Gestion de la mémoire | C++ | Exécute les décisions du cache : lectures, copies vers la carte | interface du 1, incluse |
| 3 | 2 | Spéculation | C++ | Plusieurs tokens par passe | rien |
| 4 | 12 | Boucle de génération | C++ | Relie modèle, tokenizer et spéculation à l'interface C | interfaces du 2 et du 6, incluses |
| 5 | 5 | Threads du processeur | C++ | Réveil rapide des calculs sur le Xeon | rien |
| 6 | 3 | Serveur HTTP | Rust | API locale avec streaming | rien |
| 7 | 6 | Programme principal | Rust | Relie le moteur C++ au serveur | interface du 3, incluse |
| 8 | 7 | Profilage et relevés | C++ | Savoir où passe le temps | rien |
| 9 | 8 | Banc de mesure | Rust | Vitesse et qualité, rapport final | rien |
| 10 | 4 | Interface graphique | Rust | Application Windows native | rien |
| 11 | 9 | Téléchargement | Rust | Remplace les scripts provisoires | rien |
| 12 | 10 | Installation | PowerShell | Vérifier, compiler, installer, lancer, retirer | noms des programmes, inclus |
| 13 | 13 | Appels d'outils | Rust | Fonctions et outils au format du modèle | rien |

« Dépend de » ne bloque pas l'écriture : chaque contrat contient les interfaces dont il a besoin. Les contrats peuvent donc partir en parallèle.

## Livraisons de ChatGPT, contrôlées le 30 décembre 2026

| Contrat | Résultat sur la machine | Corrigé ici | À reprendre par ChatGPT |
|---|---|---|---|
| 1 Cache | 1,2 million d'opérations au hasard justes ; `begin` 12 à 14 µs, 55 µs en politique prédictive | Réserve de places RAM non respectée pendant les promotions | rien |
| 2 Spéculation | Lois exactes ; deuxième version : `verify` de 7 tokens en 0,2 ms glouton, 0,9 ms par défaut, 1,6 ms avec `top_p` 0,95, 1,0 ms avec `top_k` 40 (première version : 1,2, 6,8, 256 et 241 ms) | Retours à la ligne cassés dans `spec_bench.cpp` | rien |
| 3 Serveur | 6 tests sur 6 | rien | rien |
| 4 Interface | Fonctionne ; fenêtre bloquée pendant une réponse très longue | Test instable | Affichage, réglages, thème |
| 5 Threads | 0,1 µs éveillé, 32 µs après sommeil, 4 threads | Bibliothèque manquante à l'édition de liens | rien |
| 6 Programme principal | Essayé avec un faux moteur | rien | rien |
| 7 Profilage | Un intervalle enregistré coûte 19 ns, 2,4 ns à l'arrêt ; relevés CPU, RAM, VRAM et SSD lus sur la machine | Un en-tête Windows manquant | rien |
| 8 Banc de mesure | Essayé avec un faux moteur | rien | rien |
| 9 Téléchargement | Coupures, erreurs 503 et reprises : fichiers identiques | rien | rien |
| 10 Installation | Ses tests passent, `Check` complet | Apostrophes typographiques, remplacement de fichier, Rust local | rien |
| 11 Mémoire | 216 000 couches au hasard justes, erreurs et annulations comprises ; 21 µs par couche quand les experts sont en mémoire, 40 µs avec 42 % d'absents, 273 µs en politique prédictive | 16 réservations de mémoire par couche, venues du cache (contrat 1) | rien |
| 12 Boucle de génération | 3 000 échanges identiques avec et sans brouillon ; loi des textes tirés au hasard conforme sur 7 séries de 200 000 | Vitesse affichée seulement à la fin de la réponse ; test de l'interface C jamais construit | rien |
| 13 Outils | Ses 5 tests passent | rien | Deux défauts confirmés : caractères accentués échappés dans les valeurs imbriquées, clé en double écrite deux fois. Repris dans le contrat 22 |

## Deuxième série : contrats 14 à 22

Demandés par Kroll le 30 décembre 2026 (« écris tous les contrats manquants »). Ils couvrent tout ce qui sépare les modules existants du moteur rapide complet. Chaque contrat part avec `docs/contracts/kroll-engine-sources.zip`, les vraies sources. Une conversation neuve par contrat. Ils peuvent partir en parallèle ; l'ordre dit ce qui bloque le plus.

| Ordre | Contrat | Module | Ce qu'il apporte | Son intégration attend |
|---|---|---|---|---|
| 1 | 14 | Calculs de base sur la carte (`gops`) | Normes, Hyper-Connections, Engram, choix des experts | rien |
| 2 | 15 | Attention sur la carte (`gattn`) | Attention et état de la conversation en VRAM | 14 |
| 3 | 16 | Liaisons (`memio`) | Vrais SSD et VRAM derrière la gestion de la mémoire, lecture Engram | 11 |
| 4 | 17 | Experts sur le Xeon (`cpuexp`) | Calcul des experts restés en RAM | rien |
| 5 | 18 | Mode rapide (`approx`) | Remplacement et saut d'experts, réglables et mesurés | 14, 11 |
| 6 | 19 | Graphe complet (`gmodel`) | Les 40 couches enchaînées | 14 à 18 |
| 7 | 20 | Assemblage (`backend`) | `eng_core.dll`, le vrai moteur derrière l'interface, mesure de qualité | 19, 12 |
| 8 | 21 | Brouillon DSpark (`dspark`) | 5 tokens proposés par passe | 19, 17 |
| 9 | 22 | Outils de bout en bout | `tools` dans l'API du serveur | 12, 13 |

Le premier vrai moteur rapide demande 14 à 20. Les contrats 21 et 22 l'améliorent ensuite.

Les seuils et objectifs de vitesse de ces contrats sont fixés d'avance, pas mesurés. `docs/contracts/reference_values.txt` contient les valeurs produites par le modèle de référence sur la machine.

## Ce qui reste ici

| Travail | Pourquoi |
|---|---|
| Relecture, compilation, tests et mesures de chaque livraison | Demande la machine |
| Comparaison de la carte avec le modèle de référence | Outils livrés par 19 et 21, lancés ici |
| Répartition Xeon et carte, réglages finaux | Demande la machine |
| Rapport final | Demande des mesures réelles |

## Contrats qui doivent attendre

| Sujet | Ce qui manque |
|---|---|
| Sauvegarde d'une conversation déjà calculée | Le contrat 15 fixe le format de l'état ; à écrire une fois ce module validé |
| Mélange IQ1_M et IQ1_S (3 000 experts sensibles) | Il faut d'abord choisir ces experts avec des traces réelles du modèle |
| Images | Le moteur ne traite que le texte pour l'instant |

## Contrôle de chaque livraison

1. Lecture du code, recherche de code copié et de résultats inventés.
2. Compilation sans avertissement, avec l'interface figée du contrat.
3. Tests livrés, plus des tests écrits ici.
4. Mesures sur la machine, comparées aux objectifs du contrat.
5. Corrections : les petites sont faites ici, les grosses repartent vers ChatGPT avec un rapport d'erreurs à coller.
6. Entrée dans le projet et mise à jour de ce document.

## Nuit du 31 décembre 2026 : vitesse d'écriture

Installé (`app/eng_core.dll` ; version précédente dans `app/eng_core.dll.old`, commit 404f572). Vrai serveur, huit questions,
ABBAABBAABBA : moyenne des vitesses de décodage 13,16 puis 13,83 tokens/s, +5,2 % (erreur type 1,5). Tokens divisés par la durée
totale des demandes : +1,7 % (erreur type 2,6 ; les longueurs de réponse varient d'un essai à l'autre).

| Essai (ABBAABBAABBA, erreur type) | Code | Résumé | Décision |
|---|---|---|---|
| Copies en avance choisies par régression | +9,3 % (1,5) | +4,8 % (3,2) | gardé |
| Commandes enregistrées pendant le calcul du Xeon | +2,9 % (2,1) | +4,6 % (2,2) | gardé |
| Experts préparés pour le Xeon, calibrés | -4,7 % (2,9) | -8,5 % (1,3) | éteint |
| Xeon lancé d'abord et réveil en cascade, ensemble | -7,5 % (2,7) | -0,6 % (3,0) | éteint |
| Copies en avance envoyées en un appel | +1,3 % (2,4) | -2,4 % (1,4) | éteint |

Gardés aussi, sans ABBA propre : `route.comp` (57 à 13 µs) et `rms_norm.comp` (14,7 à 6,4 µs).

Reste à étudier ou à faire :
- **Matrices partagées de la carte** : l'écart de 204 à 283 µs venait de la fréquence, pas de l'emplacement en VRAM. Le pilote baisse la
  fréquence dès que la carte attend (786 MHz lue dans l'outil, environ 2 700 en charge). `vk::KeepAwake` est maintenant actif par défaut :
  2 800 MHz au lieu de 2 650 en moyenne pendant l'écriture (résumé). ABBAABBAABBA : code +2,8 % (2,3), résumé +6,1 % (3,0) ; première
  série : +0,9 % (2,9) et -2,5 % (5,9) ; vrai serveur : +3,0 % (1,1), 13,38 puis 13,77 tokens/s. Installé.
  À fréquence tenue, les mesures se répètent à 1 % près : 594 µs par couche pour 4 tokens, contre 422 µs à la limite de lecture de la
  VRAM (281 GB/s). Reste au plus 7 ms par passe d'environ 130. `ENG_WAVES=320` : 580 µs, soit moins de 1 % d'une passe, non retenu.
  Toutes les mesures de `dense_bench` antérieures (sans fréquence tenue) sont à ignorer.
- **Temps de la carte par passe, hors experts, DSpark compris** (`--parts`, court contexte) : matrices Q5_K 28 à 29 ms ; petites opérations 12 ms en
  1 240 étapes ; matrices Q8 et BF16 8 ms ; lecture et calcul sur le KV 5 ms ; choix des blocs du KV 1,5 ms. Le temps des lancements
  eux-mêmes n'est pas isolé.
- **Experts lancés par la carte elle-même** (dispatch indirect) : non essayé. L'envoi des experts de la carte coûte 4 à 5 ms de
  processeur par passe d'environ 130 ms : c'est à peu près le plafond, soit 3 à 4 %. Le Xeon doit de toute façon recevoir la liste.
- **Commandes réutilisées d'une passe à l'autre** : enregistrement d'environ 12 ms par passe, déjà en partie recouvert par le Xeon ;
  gain restant non mesuré.
- **Longues conversations** : le début commun d'une conversation est déjà réutilisé (`src/core`). Restent à faire : mesurer la vitesse
  d'écriture selon la longueur du contexte, et garder sur disque l'état des conversations quittées.

## Attente du Xeon et objectif de 20 tokens/s (31 décembre 2026, matin)

Journal par couche (`ENG_LAYER_LOG`, `build/lay_an.py`) sur les huit questions, serveur, température 1. Six réponses en mode approché :
140 ms par passe et environ 20 ms entre deux passes (proposition de DSpark surtout), pour 2,64 tokens. Attente du routeur 49,5 ms, du
Xeon 43 (il en travaille 67), du disque 7. Le Xeon calcule 122 experts par passe, répartis sur presque toutes les couches.

| Essai (ABBAABBAABBA, erreur type) | Résultat |
|---|---|
| Température 0,5 au lieu de 1, six questions approchées | +4,0 % (1,1) |
| `ram_skip` 0,25 au lieu de 0,15, texte imposé | code +15,8 % (2,6), résumé +16,2 % (2,5) |
| Le même, huit questions, serveur | +10,8 % (1,4) ; réponses approchées 16,5 puis 18,5 tokens/s |

Qualité de `ram_skip` face à une lecture exacte (`dspark_bench --quality`, 896 tokens ; perte moyenne code / résumé) : exact 1,512 et 1,507 /
2,179 et 2,182 ; 0,15 : 1,518 et 1,507 / 2,193 et 2,190 ; 0,20 : 1,521 / 2,195 ; 0,25 : 1,542 et 1,522 / 2,208 et 2,213 ; 0,30 : 1,566 / 2,244.
Reste à 0,15 tant que Kroll n'a pas choisi (`ENG_RAM_SKIP` pour les essais).

À éclaircir : deux lectures exactes du même texte ne donnent pas le même token le plus probable dans 5 à 7 % des cas (perte moyenne égale).
Supposition : un expert est arrondi autrement selon qu'il est calculé par le Xeon ou par la carte.
Bornes, à tokens par passe égaux : sans aucune attente du Xeon, 22 tokens/s en mode approché ; en mode exact, sans attente du Xeon, ni disque, ni
temps entre passes, 14 à 16. Pour 45 tokens/s il faudrait 59 ms par passe, alors que l'attente du routeur en prend 49,5 à elle seule.

## Temps de DSpark (31 décembre 2026, matin)

Une proposition prend 16 à 19 ms : experts sur le Xeon environ 8, choix des tokens 4 à 6 (dont 3 pour la grande matrice de sortie), carte 3.
Ses experts font 18,8 Mo chacun : le débit de la RAM les limite, pas le noyau.
Limite de poids qui monte avec le rang du token (`Drafter::set_skip(0,33 ; 0,1)`), choisie sur neuf réglages : proposition raccourcie de 2 à 5 ms,
mais un peu moins de tokens acceptés. ABBAABBAABBA : code +2,7 % (2,7), résumé -1,9 % (3,0) ; huit questions, avec un tirage
des tokens réécrit : -0,2 % (1,2). Laissé éteint, et le tirage est revenu à l'ancien. Les textes imposés sont écrits sans hasard : ils
ne suffisent pas à juger un réglage de DSpark, il faut les vraies questions.
Borne : une proposition gratuite, à acceptation égale, donnerait environ +14 %.

## Petites opérations de la carte côte à côte (31 décembre 2026)

Environ 240 attentes sur 1 240 par passe séparaient des étapes indépendantes (`StreamOps::set_overlap`). Résultats identiques au bit près
sur le petit modèle d'essai (90 lignes de logits). ABBAABBAABBA : code +2,8 % (2,7), résumé +3,6 % (2,7) ; huit vraies questions
-1,5 % (1,7). L'attente du routeur ne baisse que de 0,5 ms (code) à 2 ms (résumé) par passe : moins que ce que ces séries savent voir.
Les +3 % viennent donc surtout de quelques passages A lents. Pas confirmé : éteint par défaut, non installé.

## CASPEeR : gain maximal mesuré avant d'écrire le code (31 décembre 2026)

Matrice de sortie : 455 Mo en Q5_K. Horloge tenue (`dense_bench`, ligne `output`) : 1,87 ms pour 4 tokens, 2,23 ms pour 5.
La même taille en 2 bits (171 Mo, noyau IQ2_XXS) : 0,79 et 0,83 ms. Elle sert deux fois par passe d'environ 160 ms.
- Côté DSpark : au plus 1,4 ms, soit 0,9 %, avant le recalcul des candidats. La loi finale resterait exacte.
- Côté grand modèle : au plus 1,1 ms, soit 0,7 %. L'article contourne le tri quand le tirage n'a pas de top-k entre 1 et 20 ;
  les réglages actuels de l'application (température 1, top-p 1, sans top-k) sont dans ce cas.
- Coût : 171 Mo de VRAM, la place d'environ 26 experts.
Ces gains sont sous l'incertitude de nos séries sur les vraies questions (1,2 à 1,8 %). Rien n'est programmé : choix à Kroll.
