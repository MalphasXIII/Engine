# État du code au 31 décembre 2026

Le travail sur DeepSeek-V4.1-Flash est arrêté : le modèle reste sous les 20 tokens/s demandés sur les vraies questions. Rien n'a été supprimé.

## Où en est le moteur

- **Installé** dans `app/` : `eng_core.dll` (empreinte e1eed6e8bc9b), version précédente dans `eng_core.dll.old`. L'application et le serveur local (127.0.0.1:18080) fonctionnent.
- **Sources** : dépôt git local, plus récent que la DLL installée. Les ajouts sont éteints par défaut (`StreamOps::set_overlap`, pente de `Drafter::set_skip`, `ENG_RAM_SKIP`, `ENG_LAYER_LOG`).
- **Vitesse** (vraies questions) : mode exact 7 à 9 tokens/s, mode rapide 16 à 16,5. À 25 % d'experts légers sautés : 18,5, avec environ 2 % de perplexité en plus.
- **Conversation longue** : de 16,8 tokens/s vers 1 000 tokens à 11,4 vers 9 000. Un seul passage, arrêté avant la fin, avec des questions différentes : à confirmer. Une réponse sans nouveau texte a pris jusqu'à 241 s : la conversation semble parfois relue en entier, cause non cherchée.
- **Tests** : 54 tests C++ (52 au premier passage, 2 après correction des tests eux-mêmes) et tous les tests Rust, sauf deux ignorés sur les appels d'outils (`rust/tools/tests/review.rs`). Les tests ont été compilés depuis les sources, pas passés sur la DLL installée.
- **Non terminé** : courbe vitesse contre qualité au-delà de 25 %, estimation d'une deuxième carte, CASPEeR (au plus 0,9 %), rapport final.

## Réutilisable pour un autre modèle

| Partie | Rôle | À adapter |
|---|---|---|
| `src/vk` | Vulkan, noyaux de matrices, maintien de l'horloge (`KeepAwake`) | Un noyau par format absent, dont MXFP4 |
| `src/par`, `src/prof` | Fils d'exécution, mesure | rien |
| `src/io`, `src/memio`, `src/mem`, `src/cache` | Lecture SSD, place des experts entre VRAM, RAM et SSD | Tailles et nombre d'experts (384 par couche par défaut, réglable) ; 8 positions au plus par passe |
| `src/cpuexp` | Experts sur le Xeon, MXFP4 compris | Suppose trois matrices par expert (gate, up, down) |
| `src/quant`, `src/gguf`, `src/spec` | Formats, lecture des fichiers, tirage et vérification des tokens | peu |
| `src/gops` | Produits de matrices groupés, normes, routeur | Hyper-connexions prévues pour 4 flux ; le routeur accepte 512 experts au plus |
| `src/core`, `rust/*` | Interface C, serveur, fenêtre, bancs, téléchargement | Format des messages et des outils |

Propres à DeepSeek : `src/model` (référence sur processeur et `Config::from_gguf`), `src/gattn`, `src/gmodel`, `src/dspark`, le découpage du texte `joyai-llm` dans `src/tok`, la table Engram. `src/backend` les relie et porte le partage de la mémoire (`plan`).

## Outils de mesure

Exécutables dans `build/verify_all/src/...`. Les scripts de `build/` ne sont pas suivis par git.

- `gops/dense_bench` : matrices sur la carte, horloge tenue. `--no-awake` montre l'effet de l'horloge.
- `cpuexp/cpuexp_bench` : experts sur le Xeon par format.
- `dspark/dspark_bench` : modèle entier, `--abba RÉGLAGE`, `--quality`, `--parts` (temps de chaque étape). Propre à DeepSeek, mais la méthode se reprend.
- `build/versus.sh` et `versus.py` : deux DLL (`build/cmp/a` et `b`), vraies questions, ABBAABBAABBA, environ 25 min.
- `build/fast.py` (dix questions), `build/curve.sh` (plusieurs réglages), `build/length.sh` (conversation qui s'allonge).
- `build/clock.py` : horloge de la carte.

## Leçons

1. La carte baisse son horloge dès qu'elle attend : toute mesure hors du moteur doit la tenir éveillée.
2. Comparer en ABBAABBAABBA, puis finir par les vraies questions : un gain de 3 % sur textes imposés a donné -1,5 % sur les vraies questions, dont l'incertitude est de 1,2 à 1,8 %.
3. Le frein était le va-et-vient par couche : le routeur attend la carte, puis le Xeon calcule les experts absents de la VRAM. Avant d'écrire un modèle, compter les octets d'experts lus par token et la part qui tient en VRAM.
4. Ne jamais ouvrir un fichier du modèle par le cache de Windows pendant que le moteur tourne.

Détail des mesures : `ROADMAP.md`.
