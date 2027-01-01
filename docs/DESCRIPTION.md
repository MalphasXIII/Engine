# Kroll Engine : description complète

État au 1er janvier 2027, écrit à partir du code et des mesures du projet.

**Comment lire ce document**

- **[En service]** : actif dans la version qui tourne.
- **[Éteint]** : écrit et présent dans le code, mais désactivé, avec la raison.
- **[Écarté]** : essayé ou étudié, puis abandonné.
- **[Prévu]** : décidé, pas encore fait.
- Une vitesse est **mesurée** sauf si le texte dit « estimé » ou « déduit ».

## Sommaire

1. Vue d'ensemble
2. La machine et ses limites
3. Organisation du code
4. Les techniques communes aux deux moteurs
5. Le moteur NemoChonk
6. Le moteur DeepSeek
7. L'application, le serveur et l'interface
8. Ce qui est en service, éteint ou écarté
9. Toutes les vitesses
10. Méthode de mesure et de contrôle
11. Limites connues et suite prévue
12. Lexique

---

## 1. Vue d'ensemble

Kroll Engine fait tourner sur un seul PC des modèles à experts (MoE) bien plus gros que la mémoire de la carte graphique. Il sert une seule réponse à la fois et vise la vitesse d'écriture.

Il est écrit pour ce projet en C++ et en Rust, avec des calculs sur la carte en Vulkan. Il n'embarque aucun autre moteur d'inférence. llama.cpp n'a servi que de point de comparaison pour vérifier la justesse. CUDA et HIP sont exclus.

Il contient deux moteurs séparés, qui partagent les mêmes briques :

| | NemoChonk | DeepSeek |
|---|---|---|
| Modèle | NemoChonk Nano 95B-A7B | DeepSeek-V4.1-Flash |
| État | En service | Travail arrêté le 31 décembre 2026, version installée conservée |
| Experts | 14 336, de 3,34 Mo | 15 360, d'environ 6,4 Mo |
| Où ils sont | VRAM et RAM | VRAM, RAM et SSD |
| Modèle brouillon | DFlash 2 | DSpark |
| Écriture | environ 30 tokens/s en usage réel, 35 à 43 en banc | 16 à 16,5 tokens/s en mode rapide, 7 à 9 en mode exact |
| Lecture | jusqu'à 643 tokens/s | 8 tokens par passe au plus |

### L'idée centrale

Un modèle à experts n'utilise qu'une petite partie de ses poids pour chaque token. Le moteur s'appuie là-dessus :

1. **Les parties toujours utilisées restent sur la carte** : attention, récurrence, routeurs, expert partagé, sortie.
2. **Les experts les plus demandés du moment sont aussi sur la carte**, et ce choix change pendant l'écriture.
3. **Le Xeon calcule les autres là où ils sont**, en RAM. Calculer un expert sur place coûte moins cher que le copier puis le calculer.
4. **La carte et le Xeon travaillent en même temps** autant que l'ordre des calculs le permet.
5. **Un petit modèle brouillon propose plusieurs tokens**, que le grand modèle vérifie en une seule passe.

---

## 2. La machine et ses limites

| Élément | Mesure |
|---|---|
| Processeur | Xeon W-2123, 4 cœurs, 8 fils, AVX-512 sans VNNI, 8,25 Mo de cache L3 |
| RAM | 64 Go, 47 Go/s |
| Carte | Radeon RX 7600 XT, 16 Go, 281 Go/s en lecture |
| Liaison PCIe | 6,4 à 7,1 Go/s |
| SSD NVMe (C:) | 2,35 à 2,5 Go/s |
| SSD SATA (G:) | 0,56 Go/s |
| Resizable BAR | inactif : le processeur ne voit que 256 Mio de la VRAM |
| Aller-retour à vide avec la carte | 133 µs (médiane) |

Ce qu'on en tire :

- La VRAM lit 6 fois plus vite que la RAM, et la RAM environ 7 fois plus vite que la liaison PCIe. **Placer le bon expert au bon endroit compte plus que tout le reste.**
- Chaque aller-retour entre la carte et le Xeon coûte. Il y en a au moins un par couche à experts, car le routeur tourne sur la carte et le Xeon doit connaître son choix.
- Sans Resizable BAR, toute copie vers la VRAM passe par un tampon de transit.

Vulkan 1.4 donne accès aux matrices coopératives (sauf en BF16), aux produits scalaires entiers sur 8 bits et aux groupes de 32 ou 64 fils.

---

## 3. Organisation du code

### Langages

| Partie | Langage |
|---|---|
| Calcul, mémoire, lectures, fichiers du modèle | C++20 |
| Serveur, programme principal, outils, interface, bancs, téléchargement | Rust |
| Noyaux de la carte | GLSL, compilé d'avance en SPIR-V et inclus dans le programme |

### Modules C++

| Module | Rôle |
|---|---|
| `vk` | Carte, files, tampons, copies, noyaux de matrices, maintien de l'horloge |
| `par` | Groupe de fils du processeur |
| `quant` | Formats de poids compressés, décodage, noyaux AVX2 et AVX-512 |
| `gguf` | Lecture des fichiers GGUF, même répartis sur plusieurs disques |
| `tok` | Découpage du texte : `joyai-llm` pour DeepSeek, `tekken-num3` pour NemoChonk |
| `io`, `memio` | Lectures SSD asynchrones, copies vers la VRAM, table Engram |
| `cache`, `mem` | Choix de l'étage de chaque expert, puis exécution de ce choix |
| `cpuexp` | Experts DeepSeek sur le Xeon |
| `gops` | Produits de matrices groupés, normes, routeur, hyper-connexions |
| `gattn` | Attention de DeepSeek, sélection des meilleurs éléments sur la carte |
| `spec` | Tirage, vérification, propositions par répétition de texte |
| `core` | Boucle d'écriture de DeepSeek, interface C |
| `gmodel`, `dspark`, `approx`, `backend`, `model` | Propres à DeepSeek : graphe, brouillon, saut d'experts, budget mémoire, référence |
| `nemo` | Tout le moteur NemoChonk |
| `prof` | Mesures et moniteur de la machine |

### Modules Rust

`host` (programme principal, charge la DLL), `server` (HTTP), `tools` (appels d'outils), `ui` (fenêtre), `bench`, `fetch` (téléchargement avec reprise), `common`.

Le calcul est dans une DLL à interface C étroite. L'interface graphique est un programme séparé, pour ne pas ralentir l'écriture.

---

## 4. Les techniques communes aux deux moteurs

### 4.1 Produits de matrices sur la carte [En service]

- **Un noyau par format** : F32, BF16, Q8_0, Q5_K, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, Q1_0, MXFP4 et S2 (notre format à 2 bits, section 5.8). Chaque noyau est spécialisé à la création selon le format, le type d'entrée et le nombre de positions, de 1 à 8.
- **Entrées converties une seule fois.** Si plusieurs matrices lisent le même vecteur, il n'est préparé qu'une fois. L'entrée est en entiers 8 bits ou en flottants selon le mode.
- **Produits regroupés.** Les produits indépendants partent ensemble, avec une seule barrière d'attente à la fin.
- **Matrices étroites découpées en colonnes.** Un fil de la carte calcule une ligne. Une matrice avec peu de lignes n'occuperait donc qu'une partie de la carte. Elle est coupée en 20 morceaux de colonnes au plus, calculés séparément puis additionnés, tant que le total reste sous 160 groupes de travail.
- **Experts regroupés** par nombre de positions, pour partager un même envoi.

### 4.2 Horloge de la carte maintenue [En service]

La carte baisse sa fréquence dès qu'elle attend. Nous avons lu 786 MHz au repos contre 2 700 à 2 800 MHz en charge. Comme elle attend le Xeon à chaque couche, elle ralentissait sans cesse.

Le moteur garde toujours deux petits calculs d'environ 10 ms sur une deuxième file pendant l'écriture. Le gain mesuré sur DeepSeek est de **3,0 % (± 1,1)** avec le vrai serveur.

### 4.3 Groupe de fils du Xeon [En service]

- Chaque fil est attaché à un processeur logique, les cœurs physiques d'abord.
- Les tâches sont prises dans une file à compteur atomique, sans verrou.
- Les fils attendent activement entre deux travaux, puis s'endorment. Éveillé, un fil démarre en 0,1 µs ; endormi, il lui faut environ 32 µs. NemoChonk garde une attente active de 2 ms.
- Le travail se lance en deux temps : `start` démarre les fils, `finish` fait participer le fil principal. Entre les deux, celui-ci peut piloter la carte.

### 4.4 Formats et noyaux du Xeon [En service]

Les noyaux AVX2 et AVX-512 sont vérifiés contre une version simple. L'écart maximal relevé est de 5,3 × 10⁻⁷. L'entrée est arrondie en entiers 8 bits une seule fois pour tous les experts d'une couche.

### 4.5 Propositions vérifiées (décodage spéculatif) [En service]

1. Le brouillon propose quelques tokens.
2. Le grand modèle lit en une passe le dernier token connu et toutes les propositions.
3. On garde les propositions tant qu'elles sont acceptées.
4. Au premier refus, le moteur tire un autre token et oublie les positions en trop.

La règle d'acceptation conserve la loi du grand modèle : **le brouillon change la vitesse, pas les probabilités des réponses.** Une proposition `x` tirée avec la probabilité `q(x)` est gardée avec la probabilité `min(1, p(x)/q(x))`. En cas de refus, le nouveau token est tiré dans ce que `p` a de plus que `q`. Une proposition non tirée au sort compte comme `q = 1`.

**Arrêt selon la confiance.** Les chances des propositions sont multipliées entre elles. Dès que le produit passe sous un seuil, la liste est coupée. Il n'y a pas d'arbre de propositions.

### 4.6 Commandes, files et copies [En service]

La carte reçoit ses calculs sur une file et les copies d'experts sur une file de transfert dédiée. Des compteurs partagés indiquent ce qui est terminé. Un emplacement de VRAM n'est donné à un nouvel expert que lorsque la carte ne lit plus l'ancien.

---

## 5. Le moteur NemoChonk

### 5.1 Le modèle

| Élément | Valeur |
|---|---|
| Fichier | 55,2 Go, experts en MXFP4 (4 bits), autres matrices surtout en Q8_0 |
| Couches | 40, plus une couche brouillon MTP que nous n'utilisons pas |
| Types de couches | 32 récurrentes, 8 d'attention |
| Couches avec experts | 28 |
| Experts | 512 par couche, 10 actifs par token |
| Dimension | 3 072, en 3 flux parallèles |
| Vocabulaire | 262 144 tokens |
| Contexte ouvert | 131 072 tokens |

**Les 3 flux (hyper-connexions).** Chaque couche lit un mélange des trois flux, calcule, puis mélange et réécrit les trois. Les coefficients sont fixes.

**Couche récurrente.** Elle n'a pas besoin de relire tout le passé :

1. Le vecteur d'entrée donne une requête, une clé, une valeur et des portes.
2. Une convolution sur les 4 dernières positions les lisse.
3. Une mémoire de 24 groupes de 128 × 64 nombres s'efface un peu, puis se corrige en 3 pas avec la règle delta : elle ajoute l'écart entre la valeur voulue et celle déjà mémorisée.
4. La requête lit cette mémoire, et une porte module le résultat.

Le moteur garde 9 états successifs de chaque mémoire. Revenir en arrière après un refus ne demande donc aucun calcul.

**Couche d'attention.** 16 têtes de requêtes partagent une seule clé et une seule valeur par position. L'historique tient ainsi en 10 Ko environ par position pour les 8 couches, soit 1,3 Go pour 131 072 tokens. Au-delà de 2 048 positions, un index appris note tout le passé et l'attention ne lit que les **2 048 meilleures**. La sélection se fait entièrement sur la carte.

**Couche à experts.** Le routeur choisit 10 experts sur 512. L'entrée est réduite de 3 072 à 768 nombres. Chaque expert la fait passer à 4 096, applique une activation nulle pour les valeurs négatives, puis revient à 768. La somme pondérée remonte à 3 072 et s'ajoute au résultat d'un expert partagé, toujours calculé.

### 5.2 Où sont les données

| VRAM | RAM |
|---|---|
| Toutes les matrices hors experts | Tous les experts, par les fichiers projetés en mémoire |
| Historique et mémoires des couches | Deuxième matrice des experts, rangée par colonnes |
| Copie 2 bits de la matrice de sortie | Poids exacts de la matrice de sortie |
| DFlash 2 (553 Mo) | Conversations mises de côté |
| 2 560 à 2 880 experts, soit 18 à 20 % | |

Il n'y a pas de lecture SSD prévue pendant l'écriture : tous les experts tiennent en RAM.

### 5.3 Un cycle d'écriture, dans l'ordre

1. **DFlash 2 propose** jusqu'à 7 tokens, puis la liste est coupée selon la confiance (environ 4,4 ms).
2. **Les experts sont réévalués** : on compte ceux des derniers tokens acceptés et on décide de 8 échanges au plus par token.
3. **La passe du grand modèle** traite 1 à 8 positions à travers les 40 couches.
4. **La sortie est calculée** avec la copie 2 bits, puis corrigée par le Xeon.
5. **Les propositions sont vérifiées**, le token suivant est tiré et les positions refusées sont oubliées.
6. **Le texte part** vers le client.

### 5.4 L'ordre des calculs dans une passe

C'est le cœur du moteur. NemoChonk a une propriété utile : **le routeur lit les flux avant que le reste de la même couche les modifie.** On peut donc choisir les experts en avance et recouvrir les travaux.

Pour chaque couche à experts, la carte reçoit deux blocs de commandes en un seul envoi :

| Bloc | Contenu |
|---|---|
| `head` | Somme des experts de la couche précédente, retour à 3 072, ajout de l'expert partagé, écriture des flux. Couches sans experts, s'il y en a. Routeur et réduction à 768, copiés vers la RAM |
| `side` | Récurrence ou attention de la couche, puis expert partagé |

Déroulement :

```text
Carte : [ head ][ side : récurrence, expert partagé ][ experts en VRAM ][ head suivant ]
Xeon  :         [ choix ][ experts en RAM .......................... ]
Copies : morceaux transportés pendant les attentes du fil principal
```

1. Le fil principal attend la fin de `head`.
2. Il applique la sigmoïde et les biais, choisit les 10 meilleurs experts de chaque position et calcule leurs poids.
3. Les experts présents en VRAM partent vers la carte, à la suite de `side`. Les autres partent vers le Xeon.
4. Pendant que les deux calculent, le fil principal prépare les commandes de la couche suivante.
5. Il aide le Xeon à finir, dépose la somme dans un tampon, puis envoie la suite.

Autres détails :

- Huit jeux de commandes tournent en anneau, ce qui permet de préparer l'un pendant que l'autre s'exécute.
- Pendant qu'il attend la carte, le fil principal transporte de petits morceaux d'experts vers le tampon de transit.
- **Aucun expert n'est sauté.** Le choix est celui du modèle, dans la précision de calcul utilisée.

### 5.5 Le placement des experts

**Compteur roulant [En service].** Le moteur garde les experts utilisés par les **200 derniers tokens acceptés**. Le score d'un expert est sa part d'utilisation dans cette fenêtre, plus un dixième de sa fréquence générale, lue dans un relevé posé à côté du modèle.

Entre deux passes, les experts absents les mieux notés remplacent les présents les moins utiles :

| Réglage | Valeur | Rôle |
|---|---|---|
| Fenêtre | 200 tokens | Suivre le sujet du moment |
| Échanges | 8 par token au plus | Ne pas saturer la liaison |
| Marge | 0,01 | Éviter les allers-retours inutiles |
| Poids des 3 premières couches à experts | × 1,3 | Ce sont celles où la carte attend le plus |
| Places de transit | 16 | Copies en cours en même temps |

La copie se fait en arrière-plan. L'expert reste calculé par le Xeon jusqu'à son arrivée.

**Effet mesuré :** à froid, 44 % des utilisations tombent sur la carte ; ensuite 70 à 80 %, alors que la carte ne contient qu'un cinquième des experts.

**Est-ce que la copie vaut son coût ?** Nous avons rejoué les choix de vraies conversations. Un expert de moins sur le Xeon évite 154 µs d'attente. Le réglage retenu fait 7,5 copies par token et gagne 8,4 ms, pour environ 1 ms dépensée.

**Variantes**

- Fenêtre adaptative **[Écarté]** : même idéale, elle ne gagnerait que 0,2 ms par token.
- Fenêtre de 128 tokens, ou 16 échanges par token **[Écarté]** : aucun gain.
- Parts calculées sur les seuls tokens déjà vus au démarrage (`early`) **[Éteint]** : doit accélérer le début, à mesurer.
- Placement fixe **[Éteint]** : reste possible avec 0 échange.

### 5.6 Les experts sur le Xeon

**Ordre des tâches [En service].** La première matrice de chaque expert est coupée en 16 tâches, la deuxième en 4. Toutes les premières matrices passent d'abord. Le premier fil libre prend la tâche suivante.

**Zéros ignorés [En service].** L'activation annule environ **85 %** des 4 096 valeurs intermédiaires. La deuxième matrice est donc rangée par colonnes : une colonne dont l'entrée est nulle n'est ni lue ni multipliée. Le processeur précharge les colonnes deux blocs à l'avance. Ce rangement occupe la même place que l'original et se reconvertit en lignes quand l'expert part vers la carte.

| Coût d'un expert | Mesure |
|---|---|
| Xeon, 4 fils | 0,127 ms |
| Xeon, 8 fils | 0,100 ms |
| Carte, 1, 3 ou 10 par envoi | 0,113, 0,047 ou 0,017 ms |
| Copie par PCIe | 0,51 ms (déduit du débit) |

Ce tableau explique la stratégie : copier un expert pour un seul usage coûte cinq fois plus que le calculer en RAM.

### 5.7 Le brouillon DFlash 2

DFlash 2 est un petit modèle séparé. Il ne relit pas le texte : il lit **des résultats internes du grand modèle**, pris à quelques couches, et propose un bloc entier en une passe.

Étapes :

1. Il reçoit les lignes internes des derniers tokens acceptés.
2. Il traite un bloc fait du dernier token et de places masquées. Ses couches enchaînent des convolutions courtes, une attention sur les 2 048 dernières positions et un réseau à porte.
3. La matrice de sortie donne 32 candidats par place.
4. Le choix se fait ensuite de gauche à droite : un petit dictionnaire de paires corrige le score de chaque candidat selon le token choisi juste avant.
5. La chance du meilleur candidat sert à couper la liste.

**Le moteur accepte plusieurs formes de DFlash 2.** Il lit dans `config.json` le nombre de couches, les têtes, la taille du bloc, les couches écoutées et le type de masque. Chaque forme a son seuil de coupe : 0,50 pour celles qui lisent des lignes brutes, 0,35 pour les autres.

**Banc des huit brouillons** : 10 questions en français, 3 000 tokens, température 1, contexte 7 200.

| Brouillon | Tokens/s | Tokens par passe | Brouillon, ms | VRAM |
|---|---|---|---|---|
| **RedHatAI** (en service) | **39,9** | 2,02 | 4,4 | 553 Mo |
| tlwu | 37,0 | 1,80 | 5,1 | 550 Mo |
| andginja | 36,5 | 1,78 | | |
| TensorFold | 29,4 | 1,65 | 13,3 | 1 035 Mo |
| SWIM-S | 28,9 | 1,63 | | |
| SWIM-L | 28,7 | 1,61 | | |
| sh0wie | 28,3 | 1,59 | | |
| DominicVonk | 28,1 | 1,28 | | |

« Tokens par passe » compte aussi le token toujours obtenu par le grand modèle. RedHatAI dépasse tlwu de 7,9 % (intervalle de 4,9 à 11,0).

**Liste de mots réduite [En service].** Le brouillon ne cherche que parmi environ 130 000 tokens français, anglais et de code. Gain mesuré : 1,9 %. Si plus de 2 % de la conversation utilise un autre alphabet, la liste complète revient. Le grand modèle, lui, garde toujours tout son vocabulaire.

**Variantes**

- Propositions tirées au sort, avec la règle `min(1, p/q)` **[Éteint]** : 67 à 68 % des propositions gardées contre 62 %, mais plus de lignes à lire, donc pas de gain.
- Poids du brouillon en BF16 (`dflash_exact`) ou entrées exactes (`NEMO_DRAFT_EXACT`) **[Éteint]**. Pour les entrées exactes : 2,35 contre 2,33 tokens gardés, et plus lent.
- Arbre de propositions **[Écarté]** (décision du projet).
- Couche MTP fournie avec le modèle **[Éteint]** : 4,6 ms par proposition.
- Graine commune au brouillon et au modèle **[Écarté]**.

### 5.8 La sortie en deux temps, CASPEeR [En service]

La matrice de sortie compare le résultat à 262 144 tokens. La lire en entier à chaque position coûte cher, alors que presque tous les tokens n'ont aucune chance.

1. **Une copie à 2 bits par poids** reste sur la carte. Chaque ligne a sa propre échelle.
2. **La carte calcule un score approché** pour tout le vocabulaire.
3. **Une marge est calculée pour chaque token**, d'après ce que sa ligne a perdu dans la copie. Elle est fixée à 12 erreurs types.
4. **Le Xeon recalcule avec les vrais poids** les 16 meilleurs et tous les tokens qui, marge comprise, peuvent encore gagner ou être tirés.
5. Les autres sont plafonnés sous le seuil de tirage.

Lors d'un tirage, le moteur suit la recommandation du modèle : un token 200 fois moins probable que le meilleur n'est jamais tiré (`min_p` 0,005). Les tokens utiles au tirage ont donc leur score recalculé, dans la limite de cette marge statistique.

Un mode de contrôle recalcule tout et compte les erreurs **[Éteint]**, car il est lent. Le brouillon utilise le même principe avec 96 candidats recalculés.

### 5.9 La lecture des longs textes [En service]

L'écriture avance de 8 positions au plus. Pour lire une question ou un document, une autre méthode prend le relais **dès 128 tokens** :

1. **Jusqu'à 4 096 tokens traversent ensemble la même couche**, par tranches de 256.
2. **Les matrices de la couche sont décompressées une seule fois** en F16, puis multipliées avec les matrices coopératives de la carte.
3. **La place vient des experts** : le moteur emprunte des pages de VRAM, puis y remet à la fin les experts les mieux classés.
4. **Les tokens sont triés par expert.** Chaque expert est chargé une fois et sert à tous les tokens qui l'ont choisi.

Les experts se répartissent en trois groupes :

| Groupe | Traitement |
|---|---|
| Déjà en VRAM | Calculés par la carte, par paquets de 16 |
| Absents, très demandés | Copiés par PCIe pour l'occasion, par vagues de 8 |
| Absents, rares | Calculés par le Xeon, jusqu'à 32 positions à la fois |

**L'équilibre est calculé à chaque couche.** Le moteur ajoute des copies, en commençant par les experts les plus utilisés, tant que le plus long des deux chemins raccourcit. Il compte 0,8 ms par copie et `0,08 + 0,032 × n` ms par expert sur le Xeon pour `n` tokens. Trois fils remplissent 32 places d'arrivée.

| Longueur lue | Tokens/s mesurés |
|---|---|
| 8 par 8, ancienne méthode | environ 100 |
| 256 | 182 |
| 512 | 289 |
| 1 024 | 431 |
| 4 096 | **643** |
| 16 384 | 624 |

L'objectif de 15 fois la vitesse d'écriture est atteint sur les longs textes, pas sur les courts.

Utiliser une deuxième file de la carte pour les experts **[Éteint]** est plus lent : les deux travaux se disputent les mêmes caches.

### 5.10 La reprise des conversations [En service]

- **Début commun conservé.** Seuls les tokens nouveaux sont lus.
- **Six états** d'environ 45 Mo sont gardés pour la conversation en cours : au début commun, à intervalles réguliers et à la fin de la lecture.
- **Jusqu'à cinq conversations mises de côté** en RAM, dans la limite de 1 500 Mio, avec leur historique d'attention. Revenir à l'une d'elles évite de tout relire.
- En dessous de 256 tokens, une conversation n'est pas mise de côté, car la relire va plus vite.

Une ligne de journal résume chaque réponse : vitesse, tokens par passe, temps, part d'experts sur la carte. Elle ne contient jamais le texte.

### 5.11 Le chargement [En service]

1. Les fichiers sont projetés en mémoire.
2. Les parties déjà gardées par Windows sont prises en premier, pour qu'il ne les jette pas.
3. Le reste est lu par plusieurs fils à la fois.
4. Les experts les plus utilisés selon le relevé vont en VRAM.

La durée observée en service est d'environ 40 s. La progression est suivie couche par couche, en octets réellement lus.

### 5.12 Autres variantes de NemoChonk

- Commandes enregistrées une fois puis renvoyées (`reuse`) **[Éteint]** : aucun gain.
- Un expert lu une seule fois pour plusieurs positions (`share`) **[Éteint]** : plus lent jusqu'ici.
- Entrées en flottants au lieu d'entiers 8 bits (`exact_inputs`) **[Éteint]** : sert au contrôle.
- Décompression pendant la multiplication en lecture (`block.comp`) **[Écarté]** : ne sert plus que dans un banc, la décompression préalable l'a remplacée.
- Expert lu directement en RAM par la carte à travers le PCIe : mesuré au banc, pas utilisé pendant l'écriture.

### 5.13 Réglages en service

| Réglage | Valeur |
|---|---|
| Contexte | 131 072 |
| Fils du Xeon | 8 |
| Brouillon | DFlash 2 RedHatAI, 7 propositions au plus, coupe à 0,50 |
| Écran 2 bits | marge 12 |
| Placement | fenêtre 200, 8 échanges par token |
| Lecture par groupes | dès 128 tokens, groupes de 4 096 |
| Tirage | température demandée par le client, `min_p` 0,005 |

---

## 6. Le moteur DeepSeek

Le travail est arrêté depuis le 31 décembre 2026, car le modèle reste sous les 20 tokens/s demandés sur les vraies questions. La version installée fonctionne et rien n'a été supprimé. Dans cette partie, **[En service]** veut dire « actif par défaut dans ce moteur ». Les sources contiennent quelques essais plus récents que la version installée, tous éteints.

### 6.1 Le modèle

| Élément | Valeur |
|---|---|
| Couches | 40, dimension 5 120, 4 flux |
| Experts | 384 par couche, 6 actifs, environ 6,4 Mo pièce, 97,9 Go au total |
| Format des experts | surtout IQ1_S, environ 1,5 bit par poids |
| Matrices communes | Q5_K et Q8_0 |
| Vocabulaire | 129 280 |
| Table Engram | grande table de suites de tokens, sur le SSD SATA |

**Les 4 flux** sont mélangés par des coefficients recalculés à chaque sous-couche, puis équilibrés par 20 tours de normalisation (Sinkhorn).

**L'attention** combine, pour chacune des 64 têtes :

- les 128 dernières positions ;
- jusqu'à 512 groupes de positions anciennes, compressés en 4 bits et choisis par un index ;
- un puits qui absorbe une part du poids sans rien apporter.

Les couches 0 et 1 n'ont que la fenêtre. Certaines couches calculent la sélection et d'autres la réutilisent. Les couches 24 à 36 ne cherchent que dans des blocs présélectionnés par la couche 20. Le choix des 512 groupes est exact : quatre histogrammes sur la carte, puis un tassement dans l'ordre.

**Engram** ajoute aux couches 1 et 14 des valeurs lues dans une table selon les derniers tokens. Ces lectures sont lancées en avance et passent par un cache de 256 Mio.

### 6.2 L'ordre des calculs dans une passe

Pour chaque couche :

1. **Bloc `a` sur la carte** : fin des experts de la couche précédente, mélange des flux, Engram, attention, routeur. Le routeur de la **couche suivante** est aussi appliqué en avance, pour deviner ses experts.
2. **Bloc `b` sur la carte** : expert partagé et coefficients des flux, pendant que le Xeon réfléchit.
3. **Le Xeon lit le routeur**, choisit les experts, en saute éventuellement et répartit les autres.
4. **Les experts en VRAM** partent sur la carte, **ceux en RAM** sur le Xeon. Ceux du SSD sont lus et traités dans leur ordre d'arrivée.
5. **Des copies en avance** partent pour la couche suivante.
6. **Les commandes de la couche suivante** sont préparées pendant que le Xeon calcule. Gain : 2,9 et 4,6 % selon le texte.
7. Le moteur attend le Xeon au dernier moment, juste avant l'envoi.

À la sortie, seules les lignes demandées passent par la matrice du vocabulaire.

### 6.3 Trois étages pour les experts [En service]

| Étage | Experts | Coût d'usage |
|---|---|---|
| VRAM | environ 1 300 | 0,04 à 0,07 ms |
| RAM | environ 7 400 | 0,5 à 0,6 ms par le Xeon |
| SSD | le reste | lecture à 2,4 Go/s environ, puis calcul |

- **Score** : fréquence récente et poids dans les réponses, qui diminuent avec le temps. La moitié de l'effet disparaît en 5 120 appels de couche, soit 128 passages dans les 40 couches. Une valeur dix fois plus courte relisait 257 Mo par token contre 40.
- **Échanges** : un expert ne monte en VRAM que si son score dépasse de 25 % celui qu'il remplace. Pour entrer en RAM depuis le SSD, l'écart est de 10 %.
- **Protection** : un expert en cours d'usage ou de copie ne peut pas être effacé.
- **Mémoire entre deux lancements** : l'usage est enregistré et sert au chargement suivant.

Quatre politiques existent : le plus ancien (LRU), le moins fréquent (LFU), **l'adaptative (en service)** et une prédictive, qui apprend les enchaînements d'experts d'une couche à l'autre **[Éteint]**.

Les lectures SSD contournent le cache de Windows, avec trois priorités : besoin immédiat, avance, fond. Une lecture urgente peut dépasser les autres.

### 6.4 Partage dynamique entre le Xeon et la carte [En service]

Certains experts de la RAM peuvent être calculés par la carte, qui les lit **en place à travers le PCIe**, sans les copier en VRAM. Le moteur en déplace tant que le plus lent des deux, carte ou Xeon, finit plus tôt.

Les coûts sont appris pendant l'écriture, avec l'horloge de la carte. Un essai volontaire sur 97 garde les estimations à jour.

### 6.5 Copies en avance d'une couche [En service]

Une petite régression logistique, entraînée en continu, estime la chance que chaque expert deviné serve vraiment. Elle regarde le score du routeur, l'écart avec le seuil, l'usage récent et la dernière utilisation.

Les copies sont classées par temps de Xeon évité. Leur budget est la durée d'une couche. Elles arrivent dans une zone séparée, en alternance entre couches paires et impaires. **Une erreur coûte une copie, jamais une faute de calcul.**

- Gain : **9,3 %** sur du code, **4,8 %** sur un résumé.
- Environ 95 copies par passe, dont la moitié sert.
- Prévision juste à 70 % pour la couche suivante, 49 % à deux couches. La version à deux couches est **[Écarté]**.

### 6.6 Modes de précision

| Mode | Effet |
|---|---|
| Exact | Tous les experts sont calculés, entrées en flottants |
| Performance | Tous les experts sont calculés, entrées en flottants |
| Rapide (`approx`) | Entrées en entiers 8 bits, et experts légers absents de la carte sautés |

En mode rapide, les experts à lire sur le SSD peuvent être sautés jusqu'à 35 % du poids, réglage de la configuration. Ceux de la RAM le peuvent jusqu'à 15 %. Au moins 3 experts par position restent calculés.

- Sauter jusqu'à 25 % en RAM **[Éteint]** : 18,5 tokens/s, mais environ 2 % de perplexité en plus.
- Remplacer un expert absent par un voisin présent, ou redistribuer son poids **[Éteint]**.

### 6.7 Le brouillon DSpark [En service]

- 3 couches, qui suivent les résultats des couches 37 à 39 du grand modèle.
- Un bloc de 5 tokens en une passe, puis un choix token par token avec un biais selon le token précédent.
- Une confiance apprise par le modèle. Arrêt quand la chance cumulée passe sous 25 %. La décision est prise avant le tirage, ce qui conserve la loi du grand modèle.
- Ses experts sont calculés par le Xeon, et les plus légers sont sautés. Cela a ramené une proposition de 28 à 16–19 ms.
- 0,69 Go de VRAM et 7,3 Go de RAM.

Si DSpark va au bout de ses 5 propositions, le moteur peut ajouter jusqu'à 2 tokens **déjà vus dans le texte** après la même suite. Sans DSpark, un contrôleur choisit une fenêtre de 4 à 7 selon les temps mesurés et ces répétitions servent seules.

### 6.8 Budget mémoire automatique [En service]

Au démarrage, le moteur mesure la place libre et garde 256 Mio de VRAM et 4 Gio de RAM pour le système. Il réduit le contexte si moins de 4 Gio de VRAM restent aux experts. Il retire DSpark si les experts ont moins de 16 Gio de RAM.

### 6.9 Essais sans gain

| Essai | Résultat | État |
|---|---|---|
| Experts préparés dans un format plus rapide pour le Xeon | −4,7 et −8,5 % | Éteint |
| Xeon lancé avant la carte, réveil des fils en cascade | −7,5 et −0,6 % | Éteint |
| Copies groupées | +1,3 et −2,4 % | Éteint |
| Petites étapes côte à côte sur la carte | −1,5 % ± 1,7 sur vraies questions | Éteint |
| Saut croissant des experts de DSpark | −0,2 % | Éteint |
| Découpage plus fin des matrices (320 groupes) | pas de gain retenu | Éteint |
| Matrices communes en BF16 | trois fois plus de VRAM | Écarté |
| Sortie 2 bits (CASPEeR) | 0,9 % au plus, la sortie pèse peu ici | Non programmé |

Deux noyaux réécrits ont été gardés : le tri du routeur est passé de 57 à 13 µs, la normalisation de 14,7 à 6,4 µs.

### 6.10 Ce qui limite DeepSeek

Une passe typique dure environ 140 ms. Le fil principal attend le routeur pendant 49,5 ms et le Xeon pendant 43 ms. Le disque prend 7 ms, et il se passe environ 20 ms entre deux passes. Environ 122 experts par passe restent à la charge du Xeon.

**Estimation :** même sans aucune attente du Xeon, le moteur plafonnerait vers 22 tokens/s.

---

## 7. L'application, le serveur et l'interface

### 7.1 Serveur [En service]

- Format compatible OpenAI : `/v1/chat/completions`, réponse envoyée au fil de l'eau, `/v1/models`, `/health` et `/metrics`.
- Une génération à la fois ; les autres demandes attendent leur tour.
- Si le client se déconnecte, le calcul s'arrête.
- Le contenu des demandes n'est pas écrit dans le journal.

### 7.2 Accès par Tailscale [En service]

Une deuxième écoute s'ouvre sur l'adresse Tailscale du PC, port 8080, et jamais sur le réseau local. Seuls les appareils listés sont acceptés. Les mesures et les réglages restent réservés au PC. Si Tailscale s'arrête, l'écoute revient avec lui.

### 7.3 Appels d'outils [En service]

Le serveur convertit les outils du format OpenAI vers le format propre à NemoChonk, et inversement. Rien ne force le modèle à appeler un outil : un choix obligatoire est donc refusé.

### 7.4 Les deux moteurs dans une application

**[Écrit et testé avec un moteur factice, pas installé]**

- Une application, une DLL par moteur, un seul modèle en mémoire à la fois.
- Mêmes commandes et mêmes sondes des deux côtés.
- Une sonde absente est annoncée absente, jamais affichée à zéro.
- Un dossier réglable par modèle.

### 7.5 Interface

**[Nouvelle version écrite dans une copie séparée, pas encore installée]**

Fenêtre Windows native en Rust, noir et or, avec quatre pages : Discussion, Live, Modèles et Réglages.

- **Page Live** : activité du processeur, de la carte, des mémoires et de la liaison pendant un cycle, avec les étapes en dessous. Une mesure toutes les 0,5 s environ, lissée sur 2 s. Elle n'a lieu que si la page est ouverte, car elle ralentit l'écriture d'environ 10 % pendant la mesure.
- **Écran de chargement** : une barre par couche, qui suit les octets réellement lus.
- La fenêtre peut rejoindre un serveur déjà lancé, et ne l'arrête pas en fermant.
- Deux boutons, « Charger » et « Décharger », mettent le modèle en mémoire ou libèrent la RAM et la carte.

---

## 8. Ce qui est en service, éteint ou écarté

### NemoChonk

| En service | Éteint | Écarté |
|---|---|---|
| Blocs `head` et `side` recouvrant carte et Xeon | Commandes réutilisées | Arbre de propositions |
| Placement par compteur de 200 tokens | Expert partagé entre positions | Fenêtre adaptative |
| Experts par colonnes, zéros ignorés | Démarrage rapide du compteur (`early`) | Plus de 8 échanges par token |
| DFlash 2 RedHatAI, coupe par confiance | Propositions tirées au sort | Graine commune |
| Liste de mots réduite du brouillon | Brouillon en précision exacte | |
| Sortie 2 bits CASPEeR | Contrôle complet de CASPEeR | |
| Lecture par groupes de 4 096 | Deuxième file pour les experts | |
| Conversations mises de côté | Couche MTP | |
| Horloge maintenue | Entrées flottantes | |

### DeepSeek

| Actif par défaut | Éteint | Écarté |
|---|---|---|
| Cache adaptatif sur trois étages | Cache prédictif, LRU, LFU | Prévision à deux couches |
| Partage appris entre carte et Xeon | Experts préparés pour le Xeon | Matrices communes en BF16 |
| Copies en avance d'une couche | Xeon d'abord, réveil en cascade | CASPEeR, non programmé |
| Saut d'experts légers en mode rapide | Saut jusqu'à 25 % en RAM | |
| DSpark et répétitions de texte | Voisin de remplacement | |
| Commandes préparées en avance | Étapes côte à côte | |
| Horloge maintenue | Copies groupées | |

---

## 9. Toutes les vitesses

### NemoChonk, écriture

| Situation | Tokens/s |
|---|---|
| **Hermes, usage réel**, 4 475 tokens (version précédente, essai 3) | **30,7 à 30,8** |
| Hermes, première réponse à froid, version en service | 29,65, dont 19,3 sur les 200 premiers tokens |
| Hermes, appel d'outil, version en service | 37,3 |
| Questions muons et baryons, contexte de 8 180, RedHatAI | 37,7 |
| Même essai, tlwu | 36,1 (écart non certain : de −1,4 à +4,7) |
| Banc des brouillons, RedHatAI | 39,9 |
| Étendue des bancs | 35 à 43 |
| À température 0 | 13 à 15 % de plus |

**Écart non expliqué :** en usage réel, une passe a pris 61 ms, contre 47 à 53 ms dans les essais. Nous n'avons pas trouvé la cause et ne l'avons pas revue depuis.

Premier mot pour Hermes : 14,5 s après une demande de 7 785 tokens, sur une version antérieure.

7 fils ont donné 38,5 et 38,0 contre 37,1 et 37,1 avec 8. C'est trop peu d'essais pour trancher.

### DeepSeek, écriture

| Situation | Tokens/s |
|---|---|
| Mode exact, vraies questions | 7 à 9 |
| Mode rapide, vraies questions | 16 à 16,5 |
| Conversation longue | 16,8 vers 1 000 tokens, 11,4 vers 9 000 (un seul passage) |
| Plafond sans attente du Xeon | 22 (estimé) |

---

## 10. Méthode de mesure et de contrôle

**Justesse**

- Chaque modèle a une version de référence lente, sur le processeur. La version rapide est comparée à elle.
- Chaque noyau de la carte est testé contre un calcul de référence.
- Pour NemoChonk, la lecture par groupes a été comparée à la référence : 2 300 tokens lus, puis le même meilleur token aux 24 positions suivantes.
- Avec les entrées arrondies à 8 bits, comme en service, de petits écarts avec la référence sont normaux.
- Les 54 tests C++ et les tests Rust de la base DeepSeek sont passés, sauf deux tests Rust ignorés.

**Vitesse**

- Deux versions sont comparées en alternance, dans l'ordre ABBAABBAABBA, et l'incertitude est donnée.
- Lecture, écriture et attente du premier mot sont séparées, tout comme le démarrage à froid et à chaud.
- Les vraies questions ont le dernier mot : un gain de 3 % sur des textes imposés est devenu −1,5 % sur de vraies questions.
- La référence est l'usage réel : température 1, français, contexte long, sans échauffement.

**Outils principaux** : `nemo_check` (justesse), `nemo_real` (usage réel), `nemo_drafts` (brouillons), `nemo_window` (rejeu du placement), `nemo_pace` (réglages), `nemo_read` (lecture), `nemo_bench` (coûts de base), `dspark_bench` et `dense_bench` (DeepSeek).

---

## 11. Limites connues et suite prévue

**Limites**

1. **L'attente à chaque couche.** NemoChonk fait 28 allers-retours par passe entre la carte et le Xeon.
2. **Le démarrage à froid.** Les 200 premiers tokens sont plus lents, car le placement n'a pas encore appris le sujet.
3. **Les propositions du brouillon.** Environ un token proposé est gardé par passe à température 1.
4. **Les textes courts** se lisent moins vite que les longs.
5. **Une seule réponse à la fois**, par choix.

**Prévu, pas encore fait**

- Accélérer le début de réponse.
- Comprendre l'écart entre usage réel et essais.
- Lecture plus rapide des textes courts, et coûts de copie mesurés en continu.
- Partage dynamique entre la carte et le Xeon pour NemoChonk, comme dans DeepSeek.
- Noyaux compilés à la demande selon la taille du modèle et du contexte.
- Prévision des experts 3 tokens à l'avance.
- Regroupement des petites opérations de la carte.
- Chargement plus court.
- Réunion des deux vrais moteurs dans l'application, après contrôle complet de DeepSeek.

---

## 12. Lexique

| Terme | Sens |
|---|---|
| Token | Morceau de mot, unité lue et écrite par le modèle |
| Expert | Petit réseau spécialisé, utilisé seulement pour certains tokens |
| Routeur | Calcul qui choisit les experts d'un token |
| Expert partagé | Réseau calculé pour tous les tokens, en plus des experts choisis |
| Passe | Traversée complète du modèle, pour 1 à 8 positions en écriture |
| Brouillon | Petit modèle qui propose des tokens à vérifier |
| VRAM | Mémoire de la carte graphique |
| PCIe | Liaison entre la RAM et la carte |
| Noyau | Programme exécuté par la carte |
| Quantification | Compression des poids sur peu de bits |
| MXFP4, Q8_0, IQ1_S | Formats de poids à environ 4, 8 et 1,5 bits |
| `min_p` | Seuil sous lequel un token trop improbable n'est jamais tiré |
| Perplexité | Mesure de l'incertitude du modèle sur un texte ; plus basse, mieux c'est |
