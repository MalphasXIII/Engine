# deepseek-tools(1) - outils de contrôle et de mesure du moteur DeepSeek

## Description

Programmes de développement, compilés avec `engines/deepseek`. Ceux qui prennent *MODELE* (premier fichier GGUF) et *ENGRAM* (table Engram) chargent le modèle : ne pas les lancer pendant que le serveur tourne. L'en-tête de chaque fichier source donne le détail.

## Modèle entier

`engine_run` *MODELE* `--engram` *ENGRAM* [`--draft` *DSPARK*] [`--mode` *MODE*] [`--max-tokens` *N*] [`--effort` *N*] [`--temperature` *X*] [`--seed` *N*] [`--vram-gib` *X*] [`--ram-gib` *X*] [`--context` *N*] [`--trace` *F*] *QUESTION*
: Une réponse dans la console, puis les mesures.

`quality` *MODELE* `--engram` *ENGRAM* `--text` *F* [`--tokens` *N*] [`--skip` *A,B*] [`--ram-skip` *A,B*] [`--gap` *A,B*] [`--renormalise`] [`--batch` *N*] [`--json` *F*]
: Ce que le mode rapide perd par rapport au mode exact, sur le même texte.

`dspark_bench` *MODELE* *ENGRAM* *DSPARK* [`--tokens` *N*] [`--new` *N*] [`--window` *4..7*] [`--skip` *X*] [`--ram-skip` *X*] *INVITE*
: La même réponse sans et avec le brouillon DSpark.

`gmodel_bench` *MODELE* *ENGRAM* [`--context` *N*] [`--new` *N*] [`--skip` *X*] [`--gap` *X*] [`--parts`] *INVITE*
: Vitesse d'écriture et répartition du temps.

`gmodel_compare` *MODELE* *ENGRAM* [`--tokens` *N*] [`--batch` *N*] [`--layers` *A,B*] [`--isolate`] *TEXTE*
: Compare la carte à la référence, étape par étape.

`gmodel_trace` *MODELE* *ENGRAM* *DOSSIER* [`--new` *N*] *QUESTION.txt*...
: Enregistre les experts demandés par de vraies réponses.

`gmodel_lost` *MODELE* *ENGRAM* *ECHANGES* [`--prefix` *F*]...
: Compte les tokens perdus par le modèle.

`model_run` *DOSSIER* *ENGRAM* `off`|`cache`|`full` *N* *INVITE* [`--trace` *F*]
: Modèle de référence, lent, sur le processeur.

## Composants

`vk_bench` [`transfer`] [`busy`] [`latency`] [`vram`] [`kernels`] [`expert`] [`--quick`] [`--reps` *N*]
: Carte graphique : copies, attente, lecture de la VRAM, noyaux.

`dense_bench` [`--no-awake`] [`--placement`]
: Matrices communes sur la carte.

`quant_bench` [`--type` *T*] [`--isa` `scalar`|`avx2`|`avx512`] [`--threads` *N*]
: Noyaux du processeur.

`cpuexp_bench` [`quick`]
: Un expert entier sur le processeur.

`io_bench` *DOSSIER* [*GIO*] [*REPETITIONS*]
: Lecture d'un disque. Crée un fichier temporaire, 8 Gio par défaut, puis l'efface.

`memio_bench` *MODELE* *ENGRAM*
: Lecture réelle du modèle et copies vers la VRAM.

`cache_sim`, `store_sim`, `approx_sim`
: Rejouent une trace avec d'autres réglages de cache. Sans carte ni modèle.

## Voir aussi

`kroll-engine`(1), `eng-bench`(1), `nemo-tools`(1)
