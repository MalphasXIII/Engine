# Moteur d'inférence local : état actuel (31 décembre 2026)

But : faire écrire DeepSeek-V4.1-Flash (384 experts par couche) le plus vite possible sur un seul PC, pour une seule conversation à la fois. Minimum visé 20 tokens/s, confort 40 à 50. La lecture des longs textes est mise de côté pour l'instant.
Moteur entièrement écrit pour ce projet, en C++ et Rust, avec calcul sur la carte en Vulkan (SPIR-V). CUDA et HIP sont exclus.

## Matériel

| | Mesuré |
|---|---|
| Processeur | Xeon W-2123, 4 cœurs / 8 fils, AVX-512 sans VNNI |
| RAM | 64 Go, 47 Go/s |
| Carte | Radeon RX 7600 XT, 16 Go, lecture VRAM 281 Go/s |
| Liaison vers la carte | 6,4 à 7,1 Go/s |
| SSD NVMe (experts) | 2,35 à 2,5 Go/s |

## Modèle

- 40 couches, dimension 5 120, 384 experts par couche, 6 actifs par token, vocabulaire de 129 280.
- Experts : 97,9 Go, surtout en IQ1_S (environ 1,5 bit), environ 6,4 Mo pièce. Quelques couches en IQ1_M, IQ2 ou Q1_0.
- Matrices communes (attention, expert partagé) en Q5_K et Q8_0, toujours dans la carte. Table Engram sur un second SSD.
- DSpark, petit modèle brouillon de 3 couches : 0,69 Go en VRAM, 7,3 Go en RAM.
- Contexte ouvert : 131 072 tokens.

## Un cycle d'écriture

1. **DSpark propose** jusqu'à 5 tokens et s'arrête dès que la chance cumulée d'acceptation tombe sous 25 % (seuil fixe). Ses experts sont calculés par le Xeon, le reste par la carte.
2. **Le grand modèle vérifie** ces tokens et le dernier token connu en une seule passe. Pour chaque couche :
   - la carte calcule l'attention puis le routeur, et renvoie les experts choisis ;
   - le Xeon attend ce résultat, car il doit savoir quels experts calculer ;
   - la carte calcule les experts présents en VRAM et l'expert partagé, pendant que le Xeon calcule ceux qui sont en RAM ;
   - un partage auto-adaptatif confie quelques experts de RAM à la carte (lus par la liaison) pour que les deux finissent ensemble ;
   - le routeur de la couche suivante est appliqué en avance, et jusqu'à 6 experts probables sont copiés de la RAM vers la carte.
3. **Le résultat est échantillonné** ; le cache d'attention est tronqué après le dernier token accepté.

Rangement : environ 1 300 experts en VRAM, 7 400 en RAM, le reste sur SSD, réordonnés selon les 128 derniers tokens environ. En mode rapide, les experts légers absents de la carte peuvent être sautés, dans la limite de 15 % du poids. Le mode exact calcule toujours les 6.

## Temps mesurés

Écriture de code et résumé technique, mémoire déjà chargée. Valeurs typiques, elles varient d'un essai à l'autre.

| Par passe (environ 145 à 165 ms) | ms |
|---|---|
| Attente de la carte : attention, routeur | 54 à 65 |
| Attente des experts du Xeon | 48 à 56 |
| Préparation et envoi des commandes par le Xeon | 10 à 11 |
| Sortie (vocabulaire) | 3,3 |
| SSD | 2 à 3 |

| Autres mesures | |
|---|---|
| Proposition DSpark | 18 ms (28 avant de sauter ses experts légers) |
| Tokens produits par passe | 3 à 4 |
| Experts trouvés | 66 % VRAM, 22 % RAM, 0,4 % SSD, 12 % sautés |
| Coût d'un expert | 0,04 à 0,07 ms en VRAM, 0,5 à 0,6 ms par le Xeon, environ 1 ms à transférer |
| Experts calculés par le Xeon | environ 100 par passe |
| Copies en avance | environ 95 par passe, la moitié sert |
| Grandes matrices Q5_K sur la carte | environ 29 ms par passe, DSpark compris |

**Vitesse :** 17 à 24 tokens/s dans les essais ; 8 à 18,5 sur huit vraies questions dans l'application, avant l'allègement de DSpark.

## Déjà fait

Vérification de plusieurs tokens par passe, regroupement par expert de tous les tokens de la passe, conversion unique des activations partagées, noyaux regroupés par format, matrices découpées par colonnes puis sommées, index du passé calculé sur la longueur réelle, cache adaptatif sur trois niveaux, préfixe commun réutilisé dans une conversation.

## Essayé ou étudié, et écarté

| Idée | Raison |
|---|---|
| Écran 2 bits de la projection du vocabulaire | Reporté : 1 à 2 % de gain estimé, car la projection pèse peu ici |
| Sauter plus d'experts | Accord avec le mode exact : 93 % au réglage actuel, 85 % en sautant deux fois plus |
| Garder la carte à pleine fréquence par un calcul de fond | Double l'horloge sur un test isolé, mais aucun gain net dans le moteur (+0,9 % ± 2,9) sur le code |
| Matrices communes en BF16 | Trois fois plus de VRAM, donc moins d'experts dans la carte |
| Prédire deux couches à l'avance | 49 % de justes, contre 70 % pour une couche |

## Freins restants

1. **La carte et le Xeon s'attendent à chaque couche** (41 allers-retours par passe, environ 0,13 ms chacun à vide).
2. **La VRAM** ne contient que 8 à 9 % des experts, et la liaison est occupée environ deux tiers du temps (estimation d'après les volumes).
3. **Les calculs communs de la carte**, dont les grandes matrices Q5_K et une vingtaine de millisecondes de petites opérations.
4. **La qualité des propositions** : hors code, moins de tokens sont acceptés.

## Questions utiles à creuser

- Prédire plus justement les experts de la couche suivante, avec un coût très faible.
- Produits Q5_K plus rapides en Vulkan sur RDNA 3, pour 2 à 6 vecteurs à la fois.
- Calculer sur Xeon AVX-512 sans VNNI des experts à 1,5 bit plus vite que 0,5 ms.
- Choisir à chaque passe le nombre de tokens à vérifier, selon la confiance et le coût mesuré.
- Réduire les allers-retours entre la carte et le processeur.
