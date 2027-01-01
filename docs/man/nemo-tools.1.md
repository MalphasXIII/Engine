# nemo-tools(1) - outils de contrôle et de mesure du moteur NemoChonk

## Description

Programmes de développement, compilés avec `engines/nemochonk`. Sauf mention contraire, ils chargent le modèle entier : ne pas les lancer pendant que le serveur tourne. *MODELE* est le premier fichier GGUF, *BROUILLON* le fichier `model.safetensors` de DFlash 2, *RELEVE* un relevé d'usage `.nc_eprof`.

## Justesse

`nemo_run` *MODELE* [`--chat`] [`--tokens` *N*] [`--draft` *N*] *TEXTE*
: Texte écrit par le modèle de référence, lent, sur le processeur.

`nemo_check` *MODELE* [`--usage` *RELEVE*] [`--exact`] [`--mtp`] [`--validation`] [`--tokens` *N*] [`--text` *FICHIER* `--from` *N*] [`--groups`]
: Compare la version rapide à la référence. Utiliser `--exact` pour une comparaison stricte : sans lui, l'arrondi des entrées crée de petits écarts.

`nemo_read` *MODELE* *BROUILLON* *TEXTE* [`--usage` *RELEVE*] [`--from` *N*] [`--speed` *A,B*] [`--group` *G*]
: Compare la lecture par groupes à la lecture par 8 tokens, ou mesure sa vitesse.

`nemo_saved` *MODELE* *BROUILLON* *TEXTE* [`--usage` *RELEVE*] [`--from` *N*]
: Contrôle la reprise d'un état gardé.

`nemo_columns`, `nemo_block`, `nemo_block_card`
: Contrôlent et mesurent des noyaux du processeur et de la carte. Sans modèle.

## Vitesse

`nemo_chat` *MODELE* [`--dflash` *BROUILLON*] [`--usage` *RELEVE*] [`--draft` *N*] [`--floor` *P*] [`--tokens` *N*] [`--trace` *F*] [`--record` *F*] [`--timeline` *F*] [`--quiet`] *TEXTE*...
: Une réponse par texte, sans hasard, avec les vitesses de lecture et d'écriture. Enregistre aussi les traces dont se servent les autres outils.

`nemo_real` *MODELE* *BROUILLON* *TEXTE* [`--length` *N,N*] [`--tokens` *N*] [`--rounds` *N*] [`--talk` *FICHIER*] [`--context` *N*] [`--threads` *N*] `--try` *NOM:CLE=V,CLE=V*...
: Vitesse en usage réel, avec tirage. Chaque `--try` est un réglage ; ils passent à tour de rôle. Au moins un est obligatoire.

`nemo_pace` *MODELE* *APPELS* [`--usage` *RELEVE*] [`--dflash` *BROUILLON*] [`--screen` *S*] [`--rounds` *N*] [`--try` *CLE=V*]...
: Rejoue les appels enregistrés par `nemo_chat --record` et compare des réglages.

`nemo_drafts` *MODELE* *BROUILLON* *TEXTE* *QUESTIONS* *REPONSES* [`--record`] [`--tokens` *N*] [`--effort` *E*] [`--floor` *X*] [`--passes` *CSV*] [`--only` *N*]
: Compare des brouillons sur les mêmes réponses. Questions et réponses fournies : `engines/nemochonk/src/nemo/bench`.

`nemo_bench` `cpu`|`gpu`|`pcie`|`token` *RELEVE* [`--vram` *GIB*] [`--ram` *GIB*] [`--passes` *N*] [`--threads` *N*]
: Coûts de base, avec des poids au hasard. *RELEVE* ne sert qu'à `token`.

## Étude, sans modèle chargé

`nemo_replay` *TRACE* *RELEVE* [`--slots` *N*]
: Rejoue les choix d'experts avec plusieurs façons de les placer.

`nemo_window` *TRACE* *RELEVE* [`--slots` *N*] [`--wait` *US*] [`--cold` [`--learn` *TRACE2*]]
: Pèse le coût des copies contre le temps gagné, selon la fenêtre.

`nemo_live` *TIMELINE.csv* [*CYCLE*]
: Contrôle le JSON de la page Live sur des cycles enregistrés.

`nemo_words` *MODELE* *TEXTE*...
: Part des tokens d'un texte couverte par le début du vocabulaire. Lit seulement le vocabulaire.

`draft_gguf` *ENTREE.gguf* *ORIGINAL.safetensors* *SORTIE.safetensors*
: Remet en BF16 un DFlash 2 compressé.

## Voir aussi

`kroll-engine`(1), `eng-bench`(1), `deepseek-tools`(1)
